"""
spatial_validation.py -- audit the nearside 80/20 spatial-block split and
compare it with repeated, buffered spatial-block cross-validation.

What it does
  1. AUDIT the original split from lunar_thorium.py (20 x 20 deg blocks,
     GroupShuffleSplit, seed 42): block sizes, where the test blocks are,
     how close test regions are to training regions, and how many test
     regions have Lunar Prospector (LP) footprints that overlap training ones.
  2. Measure SPATIAL AUTOCORRELATION (nearside thorium and model residuals).
  3. Choose a block size and buffer with fixed rules from (1) and (2), then run
     REPEATED spatial-block CV with that buffer, plus a sensitivity sweep.
  4. Compare original vs improved nearside RMSE and R^2, with fold variation.

What it does NOT do
  * It does not change the model (RandomForest, 300 trees, min_samples_leaf=5,
    seed 42) or the inputs (elevation, slope, 643 nm reflectance).
  * It never loads farside thorium. Farside lat/lon are used only to measure
    how far the farside is from the nearside (pure geometry).
  * Block size and buffer are chosen by the rules below, NOT by which setting
    gives the best or worst CV score. The sweep is reported for transparency.

Writes only to output/spatial_validation/; all earlier outputs are untouched.
Run:  python spatial_validation.py      (~10 min; needs the data/ cache)
"""

import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree

import lunar_thorium as lt
import compare_models as cm  # build_data(): identical data and 80/20 split

OUT = lt.OUT / "spatial_validation"
SEED = lt.SEED
FEATURES = cm.FEATURES
R_KM = lt.MOON_R / 1000.0
KM_PER_DEG = 2 * np.pi * R_KM / 360.0          # 30.3 km per degree of latitude
REGION_KM = lt.REGION_DEG * KM_PER_DEG          # 60.6 km region width

# Lunar Prospector thorium map resolution. The 0.5-deg map has an effective
# resolution of ~80 km FWHM (Lawrence et al. 2003, JGR 108(E9)); the
# instantaneous low-altitude footprint is ~45 km FWHM. We use the larger value.
LP_FWHM_KM = 80.0
# Each 2-deg region "sees" thorium up to ~FWHM/2 outside its own edges, so two
# regions' measurements physically overlap when their centres are closer than
# one region width + one FWHM.
FOOTPRINT_OVERLAP_KM = REGION_KM + LP_FWHM_KM   # ~141 km

N_FOLDS = 5
N_REPEATS = 10
BLOCK_CANDIDATES = [10, 20, 30, 40]   # degrees (all tile the 160-deg-wide nearside)
BUFFER_SWEEP_KM = [0, 150, 300, 600]
RANGE_THRESHOLD = 0.1                 # "range" = residual correlation drops below 0.1

COL_TRAIN, COL_TEST_NEAR, COL_BUF = "#2a78d6", "#eb6834", "#b9b7b0"
INK, MUTED = "#222222", "#666666"


class Tee:
    """Print to the console and to run_log.txt at the same time."""

    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def make_rf():
    """Exactly the model in lunar_thorium.py."""
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                 random_state=SEED, n_jobs=-1)


def radians(df):
    return np.deg2rad(df[["lat", "lon"]].to_numpy())


def nearest_km(from_df, to_df):
    """Great-circle distance (km) from each region in from_df to the nearest region in to_df."""
    d, _ = BallTree(radians(to_df), metric="haversine").query(radians(from_df), k=1)
    return d[:, 0] * R_KM


def block_ids(df, size_deg, lat0=0.0, lon0=0.0):
    """Block label for each region; (lat0, lon0) shifts the block grid."""
    bi = np.floor((df.lat - lat0) / size_deg).astype(int)
    bj = np.floor((df.lon - lon0) / size_deg).astype(int)
    return bi.astype(str) + "_" + bj.astype(str)


# ----------------------------------------------------------------------------
# Spatial autocorrelation (correlogram)
# ----------------------------------------------------------------------------
def correlogram(df, values, max_km=3000, step_km=60):
    """Correlation between values at pairs of regions, binned by their distance.
    1 = neighbours have identical (standardized) values, 0 = unrelated."""
    z = (values - values.mean()) / values.std()
    p = radians(df)
    edges = np.arange(0, max_km + step_km, step_km)
    num, cnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for i in range(0, len(z), 400):  # chunks keep memory small
        la, lo = p[i:i + 400, :1], p[i:i + 400, 1:]
        h = 2 * np.arcsin(np.sqrt(np.sin((p[:, 0] - la) / 2) ** 2 +
                                  np.cos(la) * np.cos(p[:, 0]) * np.sin((p[:, 1] - lo) / 2) ** 2)) * R_KM
        k = np.digitize(h, edges) - 1
        ok = (k >= 0) & (k < len(cnt)) & (h > 0)
        num += np.bincount(k[ok], (z[i:i + 400, None] * z[None, :])[ok], len(cnt))
        cnt += np.bincount(k[ok], minlength=len(cnt))
    return (edges[:-1] + edges[1:]) / 2, num / cnt


def first_below(dist, corr, thr):
    i = np.argmax(corr < thr)
    return float(dist[i]) if corr[i] < thr else float("nan")


# ----------------------------------------------------------------------------
# Repeated, buffered spatial-block CV
# ----------------------------------------------------------------------------
def assign_folds(blocks, rng):
    """Shuffle the blocks, then give each block to the fold with the fewest
    regions so far (keeps the folds roughly equal in size)."""
    sizes = blocks.value_counts()
    order = rng.permutation(sizes.index.to_numpy())
    fold_n, fold_of = np.zeros(N_FOLDS), {}
    for b in order:
        f = int(np.argmin(fold_n))
        fold_of[b] = f
        fold_n[f] += sizes[b]
    return blocks.map(fold_of).to_numpy()


def run_cv(near, block_deg, buffer_km, label):
    X, y = near[FEATURES].to_numpy(), near.thorium_ppm.to_numpy()
    rows, pooled = [], []
    for rep in range(N_REPEATS):
        rng = np.random.default_rng(SEED + rep)
        # A new random origin for the block grid each repeat, so block edges move.
        lat0, lon0 = rng.uniform(0, block_deg, 2)
        fold = assign_folds(block_ids(near, block_deg, lat0, lon0), rng)
        oof = np.full(len(y), np.nan)
        for f in range(N_FOLDS):
            te = fold == f
            tr = ~te
            if buffer_km > 0:  # drop training regions within the buffer of any test region
                tr &= nearest_km(near, near[te]) >= buffer_km
            p = make_rf().fit(X[tr], y[tr]).predict(X[te])
            oof[te] = p
            rows.append({"scheme": label, "block_deg": block_deg, "buffer_km": buffer_km,
                         "repeat": rep, "fold": f, "n_train": int(tr.sum()), "n_test": int(te.sum()),
                         "n_removed_by_buffer": int((~te).sum() - tr.sum()),
                         "test_mean_th": y[te].mean(),
                         "RMSE_ppm": np.sqrt(mean_squared_error(y[te], p)),
                         "R2": r2_score(y[te], p),
                         "baseline_RMSE_ppm": np.sqrt(mean_squared_error(y[te], np.full(te.sum(), y[tr].mean())))})
        pooled.append({"scheme": label, "repeat": rep,
                       "pooled_RMSE_ppm": np.sqrt(mean_squared_error(y, oof)),
                       "pooled_R2": r2_score(y, oof)})
    return pd.DataFrame(rows), pd.DataFrame(pooled)


def summarize(folds, pooled):
    g = folds.groupby("scheme", sort=False)
    s = pd.DataFrame({
        "block_deg": g.block_deg.first(), "buffer_km": g.buffer_km.first(),
        "n_folds": g.size(),
        "RMSE_mean": g.RMSE_ppm.mean(), "RMSE_sd": g.RMSE_ppm.std(),
        "RMSE_min": g.RMSE_ppm.min(), "RMSE_max": g.RMSE_ppm.max(),
        "R2_mean": g.R2.mean(), "R2_sd": g.R2.std(),
        "R2_min": g.R2.min(), "R2_max": g.R2.max(),
        "baseline_RMSE_mean": g.baseline_RMSE_ppm.mean(),
        "mean_n_train": g.n_train.mean(),
    })
    gp = pooled.groupby("scheme", sort=False)
    s["pooled_RMSE_mean"] = gp.pooled_RMSE_ppm.mean()
    s["pooled_RMSE_sd_across_repeats"] = gp.pooled_RMSE_ppm.std()
    s["pooled_R2_mean"] = gp.pooled_R2.mean()
    s["pooled_R2_sd_across_repeats"] = gp.pooled_R2.std()
    return s


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def category_map(ax, near, cat, colors, block_deg, lat0, lon0, title):
    """Nearside hemisphere (orthographic, centred on 0E) coloured by category,
    with the block grid drawn on top."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(plt.Circle((0, 0), 1, color="#e4e3df", zorder=0))
    half = lt.REGION_DEG / 2
    lat_e = np.arange(lt.MAX_ABS_LAT, -lt.MAX_ABS_LAT - 1e-9, -lt.REGION_DEG)
    lon_e = np.arange(-lt.NEAR_MAX_LON, lt.NEAR_MAX_LON + 1e-9, lt.REGION_DEG)
    grid = np.full((len(lat_e) - 1, len(lon_e) - 1), np.nan)
    i = np.round((lt.MAX_ABS_LAT - (near.lat + half)) / lt.REGION_DEG).astype(int)
    j = np.round((near.lon - half + lt.NEAR_MAX_LON) / lt.REGION_DEG).astype(int)
    grid[i, j] = cat
    LON, LAT = np.meshgrid(lon_e, lat_e)
    X, Y = lt.ortho(LAT, LON, 0)
    ax.pcolormesh(X, Y, np.ma.masked_invalid(grid), cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors)),
                  shading="flat", rasterized=True, zorder=1)
    # Block boundaries, clipped to the nearside study area
    t = np.linspace(-lt.MAX_ABS_LAT, lt.MAX_ABS_LAT, 141)
    s = np.linspace(-lt.NEAR_MAX_LON, lt.NEAR_MAX_LON, 161)
    for lo in np.arange(lon0 - 200, 200, block_deg):
        if -lt.NEAR_MAX_LON < lo < lt.NEAR_MAX_LON:
            ax.plot(*lt.ortho(t, np.full_like(t, lo), 0), color=INK, lw=0.6, zorder=2)
    for la in np.arange(lat0 - 200, 200, block_deg):
        if -lt.MAX_ABS_LAT < la < lt.MAX_ABS_LAT:
            ax.plot(*lt.ortho(np.full_like(s, la), s, 0), color=INK, lw=0.6, zorder=2)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#444444", lw=0.8, zorder=3))
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.08)


def split_map(near, is_test, d_test, example, fname):
    """(a) original train/test blocks; (b) one fold of the improved design."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.0))
    fig.subplots_adjust(top=0.86, bottom=0.2, wspace=0.05)
    category_map(axes[0], near, np.where(is_test, 1, 0), [COL_TRAIN, COL_TEST_NEAR], lt.BLOCK_DEG, 0, 0,
                 "(a) Original design\n20° blocks, no gap")
    axes[0].legend(handles=[Patch(color=COL_TRAIN, label=f"Training ({(~is_test).sum():,} regions)"),
                            Patch(color=COL_TEST_NEAR, label=f"Test ({is_test.sum():,} regions)")],
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8, frameon=False)
    cat_b, bdeg, lat0, lon0, buf = example
    category_map(axes[1], near, cat_b, [COL_TRAIN, COL_TEST_NEAR, COL_BUF], bdeg, lat0, lon0,
                 f"(b) Improved design, one of 50 tests\n{bdeg:.0f}° blocks, {buf:.0f} km gap")
    axes[1].legend(handles=[Patch(color=COL_TRAIN, label=f"Training ({(cat_b == 0).sum():,} regions)"),
                            Patch(color=COL_TEST_NEAR, label=f"Test ({(cat_b == 1).sum():,} regions)"),
                            Patch(color=COL_BUF, label=f"Left out: within {buf:.0f} km of test ({(cat_b == 2).sum():,})")],
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8, frameon=False)
    fig.suptitle("Nearside regions used for training and for testing", fontsize=13, y=0.97)
    fig.text(0.5, 0.015, "The Moon's nearside as seen from Earth (north up). Each small square is one 2° region "
             "(about 60 km); black lines are block edges.", ha="center", fontsize=7.5, color="#444444")
    fig.savefig(OUT / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {OUT.name}/{fname}")


def autocorr_figure(dist, c_th, c_res, res_range, block_km, fname):
    """Correlation of model errors vs. distance (one line)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(0, color="#999999", lw=0.8)
    ax.plot(dist, c_res, color=COL_TEST_NEAR, lw=2.2)
    orig_km = lt.BLOCK_DEG * KM_PER_DEG
    for x, txt in [(orig_km, f"Original block size\n{orig_km:,.0f} km"),
                   (block_km, f"New block size\n{block_km:,.0f} km")]:
        ax.axvline(x, color=MUTED, lw=0.9, ls="--")
        ax.text(x + 30, 0.97, txt, fontsize=7.5, color=MUTED, va="top")
    y_o = np.interp(orig_km, dist, c_res)
    ax.plot(orig_km, y_o, "o", color=INK, ms=5, zorder=3)
    ax.annotate(f"still {y_o:.2f}", (orig_km, y_o), xytext=(8, 8), textcoords="offset points", fontsize=8)
    y_r = np.interp(res_range, dist, c_res)
    ax.plot(res_range, y_r, "o", color=INK, ms=5, zorder=3)
    ax.annotate(f"falls below 0.1\nat about {res_range:,.0f} km", (res_range, y_r), xytext=(10, 10),
                textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 3000)
    ax.set_ylim(-0.3, 1.0)
    ax.set_xlabel("Distance between two nearside regions (km)")
    ax.set_ylabel("Similarity of the model's errors\n(correlation: 1 = same, 0 = unrelated)", fontsize=9)
    ax.set_title("Model errors stay related over long distances", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(OUT / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {OUT.name}/{fname}")


def comparison_figure(orig, folds, summ, orig_label, impr_label, block_star, buffer_km, fname):
    """(a) RMSE of each of the 50 tests, original vs improved; (b) RMSE vs gap size."""
    from matplotlib.lines import Line2D
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(wspace=0.32)
    rng = np.random.default_rng(0)
    groups = [(orig_label, COL_TRAIN, "Original design\n20° blocks, no gap"),
              (impr_label, COL_TEST_NEAR, f"Improved design\n{block_star:.0f}° blocks, {buffer_km:.0f} km gap")]
    for k, (lab, color, _) in enumerate(groups):
        v = folds.loc[folds.scheme == lab, "RMSE_ppm"].to_numpy()
        ax1.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=color, alpha=0.6,
                    edgecolor="white", linewidth=0.4, zorder=2)
        p = summ.loc[lab, "pooled_RMSE_mean"]
        ax1.hlines(p, k - 0.22, k + 0.22, color=INK, lw=2.4, zorder=3)
        ax1.text(k + 0.27, p, f"{p:.2f}", va="center", fontsize=9, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
    ax1.axhline(orig["RMSE"], color=MUTED, ls="--", lw=1, zorder=1)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.5)
    ax1.set_xlim(-0.55, 1.6)
    ax1.set_ylabel("Typical error, RMSE (ppm)\nlower is better", fontsize=9)
    ax1.set_title("(a) Error in each of the 50 tests", fontsize=10, fontweight="bold")
    ax1.legend(handles=[Line2D([], [], marker="o", ls="none", color="#888888", label="one test"),
                        Line2D([], [], color=INK, lw=2.4, label="all 50 tests combined"),
                        Line2D([], [], color=MUTED, ls="--", lw=1,
                               label=f"original single 20% test ({orig['RMSE']:.2f})")],
               loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.5, frameon=False)
    s = summ[summ.block_deg == block_star].sort_values("buffer_km")
    ax2.errorbar(s.buffer_km, s.pooled_RMSE_mean, yerr=s.pooled_RMSE_sd_across_repeats, color=COL_TEST_NEAR,
                 marker="o", ms=6, lw=2, capsize=3)
    for xb, yb in zip(s.buffer_km, s.pooled_RMSE_mean):
        ax2.annotate(f"{yb:.2f}", (xb, yb), xytext=(9, -3), textcoords="offset points", ha="left", fontsize=8.5)
    ax2.set_xticks(s.buffer_km)
    ax2.set_xlabel("Gap between training and test regions (km)", fontsize=9)
    ax2.set_ylabel("Typical error, RMSE (ppm)", fontsize=9)
    ax2.set_title(f"(b) Error grows with the gap ({block_star:.0f}° blocks)", fontsize=10, fontweight="bold")
    ax2.margins(y=0.25)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Nearside test error: original vs. improved test design (Random Forest)", fontsize=12, y=1.0)
    fig.savefig(OUT / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {OUT.name}/{fname}")


# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT / "run_log.txt")
    t0 = time.time()
    near, train, test, far = cm.build_data()   # far has NO thorium column
    assert "thorium_ppm" not in far.columns
    y = near.thorium_ppm.to_numpy()
    is_test = near.block.isin(test.block.unique()).to_numpy()

    # ------------------------------------------------------------------ 1. AUDIT
    print("\n=== 1. Audit of the original nearside 80/20 split ===")
    blk = near.groupby("block").agg(n=("lat", "size"), lat_min=("lat", "min"), lat_max=("lat", "max"),
                                    lon_min=("lon", "min"), lon_max=("lon", "max"),
                                    mean_th=("thorium_ppm", "mean"))
    blk[["lat_min", "lon_min"]] -= lt.REGION_DEG / 2
    blk[["lat_max", "lon_max"]] += lt.REGION_DEG / 2
    blk["role"] = np.where(blk.index.isin(test.block.unique()), "test", "train")
    blk.sort_values(["role", "lat_min", "lon_min"]).to_csv(OUT / "original_split_blocks.csv", float_format="%.3f")
    print(f"Block size: {lt.BLOCK_DEG:.0f}° lat × {lt.BLOCK_DEG:.0f}° lon = {lt.BLOCK_DEG * KM_PER_DEG:.0f} km "
          f"north-south; east-west {lt.BLOCK_DEG * KM_PER_DEG:.0f} km at the equator, "
          f"{lt.BLOCK_DEG * KM_PER_DEG * np.cos(np.deg2rad(50)):.0f} km at 50°.")
    print(f"Blocks: {len(blk)} total ({(blk.n == 100).sum()} full blocks of 100 regions, "
          f"{(blk.n < 100).sum()} partial blocks of {int(blk.n.min())} regions at the ±60–70° edges).")
    print(f"Split: {len(train)} train regions in {(blk.role == 'train').sum()} blocks, "
          f"{len(test)} test regions in {(blk.role == 'test').sum()} blocks "
          f"(one random split, GroupShuffleSplit seed {SEED}).")
    print("Test blocks (lat range, lon range, mean Th):")
    for b, r in blk[blk.role == "test"].sort_values(["lat_min", "lon_min"]).iterrows():
        print(f"  {r.lat_min:+4.0f}..{r.lat_max:+3.0f}°N  {r.lon_min:+4.0f}..{r.lon_max:+3.0f}°E  "
              f"{int(r.n):3d} regions  {r.mean_th:4.2f} ppm")
    # Do test blocks touch training blocks (8-neighbour adjacency)?
    ij = {b: tuple(map(int, b.split("_"))) for b in blk.index}
    train_ij = {ij[b] for b in blk.index[blk.role == "train"]}
    touching = sum(any((ij[b][0] + a, ij[b][1] + c) in train_ij for a in (-1, 0, 1) for c in (-1, 0, 1))
                   for b in blk.index[blk.role == "test"])
    print(f"Test blocks sharing an edge or corner with a training block: {touching} of {(blk.role == 'test').sum()}")
    hi = y >= lt.TH_CLASS_EDGES[1]
    print(f"Mean Th: train {train.thorium_ppm.mean():.2f} ppm, test {test.thorium_ppm.mean():.2f} ppm. "
          f"High-Th (≥{lt.TH_CLASS_EDGES[1]} ppm, PKT-like) regions: {hi[~is_test].mean():.0%} of train, "
          f"{hi[is_test].mean():.0%} of test.")

    d_test = nearest_km(near[is_test], near[~is_test])
    d_full = np.full(len(near), np.nan)
    d_full[is_test] = d_test
    print(f"\nDistance from each test region to the nearest training region (centre to centre):")
    print(f"  min {d_test.min():.0f} km, median {np.median(d_test):.0f} km, max {d_test.max():.0f} km")
    print(f"  (min is below one region width because east-west spacing shrinks with latitude:"
          f" 2° × cos(69°) = {REGION_KM * np.cos(np.deg2rad(69)):.0f} km)")
    for lim, why in [(REGION_KM + 1, "directly adjacent (shares an edge)"),
                     (FOOTPRINT_OVERLAP_KM, f"LP footprints overlap (< region width {REGION_KM:.0f} + FWHM {LP_FWHM_KM:.0f} km)"),
                     (300, "within 300 km")]:
        print(f"  ≤ {lim:4.0f} km: {(d_test <= lim).mean():5.1%} of test regions  -- {why}")

    d_far = nearest_km(far, near)  # geometry only
    print(f"\nFor comparison, farside regions to the nearest nearside region (lat/lon only, no thorium):")
    print(f"  min {d_far.min():.0f} km, median {np.median(d_far):.0f} km, max {d_far.max():.0f} km")

    # Reproduce the original single-split score (sanity check: 2.115 ppm, R2 0.216)
    p0 = make_rf().fit(train[FEATURES].to_numpy(), train.thorium_ppm).predict(test[FEATURES].to_numpy())
    orig = {"RMSE": np.sqrt(mean_squared_error(test.thorium_ppm, p0)), "R2": r2_score(test.thorium_ppm, p0)}
    print(f"\nOriginal single split, reproduced: RMSE {orig['RMSE']:.3f} ppm, R² {orig['R2']:.3f}")

    # -------------------------------------------------------- 2. AUTOCORRELATION
    print("\n=== 2. Spatial autocorrelation (nearside only) ===")
    oof = np.zeros(len(y))   # out-of-fold residuals with the original 20-deg blocks
    for a, b in GroupKFold(N_FOLDS).split(near, y, near.block):
        oof[b] = make_rf().fit(near[FEATURES].to_numpy()[a], y[a]).predict(near[FEATURES].to_numpy()[b])
    dist, c_th = correlogram(near, y)
    _, c_res = correlogram(near, y - oof)
    th_range, res_range = first_below(dist, c_th, RANGE_THRESHOLD), first_below(dist, c_res, RANGE_THRESHOLD)
    pd.DataFrame({"distance_km": dist, "corr_thorium": c_th, "corr_residual": c_res}).to_csv(
        OUT / "correlogram.csv", index=False, float_format="%.4f")
    print(f"Correlation of neighbouring regions (~{dist[0]:.0f} km apart): thorium {c_th[0]:.2f}, residual {c_res[0]:.2f}")
    print(f"Residual correlation at {FOOTPRINT_OVERLAP_KM:.0f} km: {np.interp(FOOTPRINT_OVERLAP_KM, dist, c_res):.2f}; "
          f"at {lt.BLOCK_DEG * KM_PER_DEG:.0f} km (original block width): "
          f"{np.interp(lt.BLOCK_DEG * KM_PER_DEG, dist, c_res):.2f}")
    print(f"Range (correlation first < {RANGE_THRESHOLD}): thorium {th_range:.0f} km, residual {res_range:.0f} km")

    # ------------------------------------------------------------- 3. RULES
    # Buffer: remove every training region whose LP measurement overlaps a test
    # region (footprint-overlap distance, rounded up to 50 km).
    buffer_km = float(np.ceil(FOOTPRINT_OVERLAP_KM / 50) * 50)
    # Block size: the candidate whose width is closest to the residual
    # autocorrelation range, as long as there are >= 3 blocks per fold.
    ok = [b for b in BLOCK_CANDIDATES if block_ids(near, b).nunique() >= 3 * N_FOLDS]
    block_star = float(min(ok, key=lambda b: abs(b * KM_PER_DEG - res_range)))
    print("\n=== 3. Improved validation design (fixed by rule, before any CV scores) ===")
    print(f"Buffer = footprint-overlap distance {FOOTPRINT_OVERLAP_KM:.0f} km, rounded up -> {buffer_km:.0f} km")
    print(f"Block size = candidate closest to the residual range {res_range:.0f} km "
          f"(with ≥ {3 * N_FOLDS} blocks) -> {block_star:.0f}° ({block_star * KM_PER_DEG:.0f} km)")
    print(f"Repeated CV: {N_FOLDS} folds × {N_REPEATS} repeats; block grid origin and block-to-fold "
          f"assignment re-randomized each repeat.")
    print(f"Note: a buffer equal to the full residual range (~{res_range:.0f} km) is not usable here; "
          f"the nearside is only ~{160 * KM_PER_DEG:.0f} km wide, so it would remove most training data.")

    # ----------------------------------------------------------------- 4. CV
    orig_label = "Original blocks, repeated (20°, 0 km)"
    impr_label = f"Improved ({block_star:.0f}°, {buffer_km:.0f} km)"
    configs = [(orig_label, lt.BLOCK_DEG, 0.0), (impr_label, block_star, buffer_km)]
    configs += [(f"Sweep: {b}°, {buffer_km:.0f} km", float(b), buffer_km) for b in BLOCK_CANDIDATES if b != block_star]
    configs += [(f"Sweep: {block_star:.0f}°, {k} km", block_star, float(k))
                for k in BUFFER_SWEEP_KM if k != buffer_km]
    print("\n=== 4. Repeated spatial-block cross-validation ===")
    all_f, all_p = [], []
    for lab, b, k in configs:
        t1 = time.time()
        f, p = run_cv(near, b, k, lab)
        all_f.append(f)
        all_p.append(p)
        print(f"  {lab:38s} RMSE {f.RMSE_ppm.mean():.3f} ± {f.RMSE_ppm.std():.3f}  "
              f"R² {f.R2.mean():+.3f} ± {f.R2.std():.3f}  ({time.time() - t1:.0f} s)")
    folds, pooled = pd.concat(all_f, ignore_index=True), pd.concat(all_p, ignore_index=True)
    folds.to_csv(OUT / "cv_folds.csv", index=False, float_format="%.4f")
    summ = summarize(folds, pooled)
    summ.to_csv(OUT / "cv_summary.csv", float_format="%.4f")

    tbl = pd.DataFrame([
        {"Validation": "Original single 80/20 split (20° blocks)", "RMSE (ppm)": f"{orig['RMSE']:.2f}",
         "R²": f"{orig['R2']:.2f}", "Fold RMSE range": "one split only", "Fold R² range": "one split only",
         "Pooled RMSE": "n/a", "Pooled R²": "n/a"}] + [
        {"Validation": lab, "RMSE (ppm)": f"{summ.loc[lab, 'RMSE_mean']:.2f} ± {summ.loc[lab, 'RMSE_sd']:.2f}",
         "R²": f"{summ.loc[lab, 'R2_mean']:.2f} ± {summ.loc[lab, 'R2_sd']:.2f}",
         "Fold RMSE range": f"{summ.loc[lab, 'RMSE_min']:.2f}–{summ.loc[lab, 'RMSE_max']:.2f}",
         "Fold R² range": f"{summ.loc[lab, 'R2_min']:.2f}–{summ.loc[lab, 'R2_max']:.2f}",
         "Pooled RMSE": f"{summ.loc[lab, 'pooled_RMSE_mean']:.2f} ± {summ.loc[lab, 'pooled_RMSE_sd_across_repeats']:.2f}",
         "Pooled R²": f"{summ.loc[lab, 'pooled_R2_mean']:.2f} ± {summ.loc[lab, 'pooled_R2_sd_across_repeats']:.2f}"}
        for lab in (orig_label, impr_label)])
    tbl.to_csv(OUT / "original_vs_improved.csv", index=False)
    print("\nOriginal vs improved (mean ± SD across folds):")
    print(tbl.to_string(index=False))
    print("\nPooled out-of-fold scores (all nearside regions predicted once per repeat; SD across repeats):")
    for lab in (orig_label, impr_label):
        r = summ.loc[lab]
        print(f"  {lab:38s} RMSE {r.pooled_RMSE_mean:.3f} ± {r.pooled_RMSE_sd_across_repeats:.3f}   "
              f"R² {r.pooled_R2_mean:.3f} ± {r.pooled_R2_sd_across_repeats:.3f}   "
              f"mean training size {r.mean_n_train:.0f}")

    # ------------------------------------------------------------- figures
    print("\nMaking figures ...")
    rng = np.random.default_rng(SEED)            # the improved scheme's first repeat
    lat0, lon0 = rng.uniform(0, block_star, 2)
    fold = assign_folds(block_ids(near, block_star, lat0, lon0), rng)
    te = fold == 0
    removed = (~te) & (nearest_km(near, near[te]) < buffer_km)
    cat_b = np.where(te, 1, np.where(removed, 2, 0))
    split_map(near, is_test, d_full, (cat_b, block_star, lat0, lon0, buffer_km), "nearside_split_map.png")
    autocorr_figure(dist, c_th, c_res, res_range, block_star * KM_PER_DEG, "autocorrelation.png")
    comparison_figure(orig, folds, summ, orig_label, impr_label, block_star, buffer_km, "original_vs_improved_cv.png")
    print(f"\nDone in {time.time() - t0:.0f} s. Farside thorium was never loaded.")


if __name__ == "__main__":
    main()
