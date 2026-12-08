"""
lunar_thorium.py -- Can a model trained only on the lunar NEARSIDE predict
thorium abundance on the FARSIDE, and say where it is uncertain?

Proof-of-concept only (no active learning / probe selection yet).

Data (all real, public, downloaded on first run into ./data):
  * Lunar Prospector GRS thorium, 0.5 deg bins, ppm   (thoriumhd.txt)
  * LRO LOLA LDEM_16 elevation, 16 px/deg             (ldem_16.img/.lbl)
  * LRO LROC WAC Hapke-normalized 643 nm reflectance, 8 tiles, +/-70 deg lat

Run:   python lunar_thorium.py            (full run, ~1.2 GB download first time)
       python lunar_thorium.py --no-reflectance   (fallback: elevation + slope only)
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")  # write files, no GUI window needed
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (cohen_kappa_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GroupShuffleSplit

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
SEED = 42
DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "output"
MOON_R = 1737400.0  # m, LOLA / LROC reference sphere radius

TH_URL = "https://pds-geosciences.wustl.edu/missions/lunarp/reduced/thoriumhd.txt"
LOLA_BASE = ("https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/"
             "lrolol_1xxx/data/lola_gdr/cylindrical/img/")
WAC_BASE = ("https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/"
            "pds4/lroc/lro-l-lroc-5-rdr/LROLRC_2001/DATA/MDR/WAC_HAPKE/")
WAC_TILES = [f"WAC_HAPKE_643NM_E350{h}{c}" for h in "NS"
             for c in ("0450", "1350", "2250", "3150")]

# Regional sample size. Lunar Prospector's low-altitude GRS footprint is roughly
# 40-80 km across (FWHM ~45 km, Lawrence et al. 2003), so neighbouring 0.5 deg
# bins (~15 km) are strongly smoothed copies of each other. We average to
# 2 x 2 deg regions (~60 km at the equator) so each sample is closer to one
# independent measurement.
REGION_DEG = 2.0

MAX_ABS_LAT = 70.0     # WAC Hapke tiles only cover +/-70 deg
NEAR_MAX_LON = 80.0    # nearside: |lon| <= 80
FAR_MIN_LON = 100.0    # farside:  |lon| >= 100   (80-100 deg limb zone excluded)
BLOCK_DEG = 20.0       # spatial blocks for the train/test split

# Thorium classes used only for the kappa agreement score (approximate terrane
# boundaries: feldspathic highlands are low-Th, PKT is high-Th; Jolliff et al. 2000)
TH_CLASS_EDGES = [1.5, 3.5]  # ppm -> classes: <1.5, 1.5-3.5, >=3.5


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def download(url, path):
    """Download a file once and cache it in ./data."""
    if path.exists() and path.stat().st_size > 0:
        return path
    print(f"  downloading {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = path.with_suffix(path.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(path)
    return path


def pds3_value(label_text, key):
    """Read a single 'KEY = value' number from a PDS3 label (first match)."""
    m = re.search(rf"^\s*{key}\s*=\s*([-+0-9.eE]+)", label_text, re.M)
    if m is None:
        raise ValueError(f"{key} not found in PDS3 label")
    return float(m.group(1))


def block_mean(grid, k):
    """Average non-overlapping k x k blocks, ignoring NaNs."""
    ny, nx = grid.shape
    with np.errstate(invalid="ignore"):
        return np.nanmean(grid.reshape(ny // k, k, nx // k, k), axis=(1, 3))


def to_pm180(lon):
    """Convert longitudes to the -180..180 East convention used by LP."""
    return (np.asarray(lon) + 180.0) % 360.0 - 180.0


def regional_grid():
    """Centers of the 2-degree regions (full globe, -180..180 East)."""
    lat = 90 - REGION_DEG * (np.arange(int(180 / REGION_DEG)) + 0.5)  # north first
    lon = -180 + REGION_DEG * (np.arange(int(360 / REGION_DEG)) + 0.5)
    return lat, lon


def side_of(lon):
    lon = np.abs(lon)
    return np.where(lon <= NEAR_MAX_LON, "near",
                    np.where(lon >= FAR_MIN_LON, "far", "limb"))


# ----------------------------------------------------------------------------
# Step 1a: Lunar Prospector thorium
# ----------------------------------------------------------------------------
def load_thorium_regions(side):
    """Thorium (ppm) averaged into 2-deg regions, returned ONLY for `side`.

    The file has 259,200 rows: lat_min, lat_max, lon_min, lon_max, ppm,
    longitudes -180..180 East. We read the whole file but return only the
    requested hemisphere, so the farside truth never enters training.
    """
    path = download(TH_URL, DATA / "thoriumhd.txt")
    a = np.loadtxt(path, comments="#", delimiter=",")
    assert a.shape == (259200, 5), a.shape
    th = a[:, 4]
    if not np.all(np.isfinite(th)) or th.min() < 0:
        raise ValueError("unexpected missing/negative thorium values")
    # Put into a 360 x 720 grid (row 0 = north) using the bin edges.
    row = ((90 - a[:, 1]) / 0.5).round().astype(int)
    col = ((a[:, 2] + 180) / 0.5).round().astype(int)
    grid = np.full((360, 720), np.nan)
    grid[row, col] = th
    reg = block_mean(grid, int(REGION_DEG / 0.5))
    lat, lon = regional_grid()
    LON, LAT = np.meshgrid(lon, lat)
    df = pd.DataFrame({"lat": LAT.ravel(), "lon": LON.ravel(),
                       "thorium_ppm": reg.ravel()})
    return df[side_of(df.lon) == side].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Step 1b: LOLA elevation and slope
# ----------------------------------------------------------------------------
def load_lola_features():
    """Mean elevation (km) and mean slope (deg) per 2-deg region.

    LDEM_16: 2880 x 5760 int16 (little-endian), height = DN * 0.5 m relative
    to a 1737.4 km sphere, row 0 = 90N, column 0 = 0E (0..360 East).
    Slope is computed at the native 16 px/deg (~1.9 km baseline) and then
    averaged, so it describes the typical roughness inside each region.
    """
    lbl = download(LOLA_BASE + "ldem_16.lbl", DATA / "ldem_16.lbl").read_text()
    img = download(LOLA_BASE + "ldem_16.img", DATA / "ldem_16.img")
    ny, nx = int(pds3_value(lbl, "LINES")), int(pds3_value(lbl, "LINE_SAMPLES"))
    scale = pds3_value(lbl, "SCALING_FACTOR")
    ppd = pds3_value(lbl, "MAP_RESOLUTION")
    z = np.fromfile(img, dtype="<i2").reshape(ny, nx).astype(np.float64) * scale
    z = np.roll(z, nx // 2, axis=1)  # 0..360 -> -180..180 East

    # Slope: finite differences in metres. East-west spacing shrinks with cos(lat).
    lat_c = 90 - (np.arange(ny) + 0.5) / ppd
    dy = MOON_R * np.deg2rad(1 / ppd)
    dx = (MOON_R * np.cos(np.deg2rad(lat_c)) * np.deg2rad(1 / ppd))[:, None]
    dzdx = (np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)) / (2 * dx)  # wraps in lon
    dzdy = np.gradient(z, dy, axis=0)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))

    k = int(REGION_DEG * ppd)
    return block_mean(z, k).ravel() / 1000.0, block_mean(slope, k).ravel()


# ----------------------------------------------------------------------------
# Step 1c: LROC WAC Hapke-normalized 643 nm reflectance
# ----------------------------------------------------------------------------
def load_wac_reflectance():
    """Mean normalized reflectance per 2-deg region (NaN outside +/-70 lat).

    Each tile is a PDS3 .IMG with an attached label: float32 little-endian
    (PC_REAL), 76 px/deg equirectangular. Special/NULL pixels are huge
    negative numbers (~ -3.4e38) and are set to NaN.
    """
    nlat, nlon = int(180 / REGION_DEG), int(360 / REGION_DEG)
    total = np.zeros(nlat * nlon)
    count = np.zeros(nlat * nlon)
    for name in WAC_TILES:
        path = download(WAC_BASE + name + ".IMG", DATA / (name + ".IMG"))
        with open(path, "rb") as f:
            head = f.read(40000).decode("latin-1")
        rec = int(pds3_value(head, "RECORD_BYTES"))
        start = int(pds3_value(head, r"\^IMAGE"))
        ny, nx = int(pds3_value(head, "LINES")), int(pds3_value(head, "LINE_SAMPLES"))
        ppd = pds3_value(head, "MAP_RESOLUTION")
        lpo = pds3_value(head, "LINE_PROJECTION_OFFSET")
        spo = pds3_value(head, "SAMPLE_PROJECTION_OFFSET")
        clon = pds3_value(head, "CENTER_LONGITUDE")
        assert "PC_REAL" in head and pds3_value(head, "SAMPLE_BITS") == 32
        r = np.fromfile(path, dtype="<f4", offset=(start - 1) * rec,
                        count=ny * nx).reshape(ny, nx)
        valid = np.isfinite(r) & (r > -1e30)
        # Pixel-centre coordinates from the label's projection offsets.
        lat = (lpo - np.arange(ny)) / ppd
        lon = to_pm180(clon + (np.arange(nx) - spo) / ppd)
        ri = np.clip(((90 - lat) // REGION_DEG).astype(int), 0, nlat - 1)
        ci = np.clip(((lon + 180) // REGION_DEG).astype(int), 0, nlon - 1)
        idx = (ri[:, None] * nlon + ci[None, :])[valid]
        total += np.bincount(idx, weights=r[valid].astype(np.float64), minlength=nlat * nlon)
        count += np.bincount(idx, minlength=nlat * nlon)
        print(f"  {name}: {ny}x{nx}, {valid.mean():.1%} valid pixels")
    # Need at least half of a region's ~152x152 pixels to be valid.
    px_per_region = (REGION_DEG * 76) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        refl = np.where(count >= 0.5 * px_per_region, total / count, np.nan)
    return refl


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def th_class(x):
    return np.digitize(x, TH_CLASS_EDGES)


def metrics(y, p):
    return {
        "MAE_ppm": mean_absolute_error(y, p),
        "RMSE_ppm": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p),
        "Pearson_r": np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else np.nan,
        "Bias_ppm": float(np.mean(p - y)),
        # quadratic-weighted kappa on 3 Th classes: 1 = perfect, 0 = chance
        "Kappa_qw": cohen_kappa_score(th_class(y), th_class(p), weights="quadratic"),
    }


def tree_std(rf, X):
    """Spread (std) of the individual trees' predictions -- an UNCALIBRATED
    uncertainty proxy, not a confidence interval."""
    X = np.asarray(X)  # individual trees were fitted on plain arrays
    return np.stack([t.predict(X) for t in rf.estimators_]).std(axis=0)


# ----------------------------------------------------------------------------
# Maps: orthographic hemispheres (pure numpy, no cartography library needed)
# ----------------------------------------------------------------------------
NO_DATA_GRAY = "#c9c9c9"


def ortho(lat, lon, lon0):
    """Orthographic projection seen from outside the Moon above (0, lon0),
    north up, east to the right."""
    la, dl = np.deg2rad(lat), np.deg2rad(lon - lon0)
    return np.cos(la) * np.sin(dl), np.sin(la)


def draw_hemisphere(ax, df, col, lon0, cmap, norm, title):
    """Draw 2-deg regions of `df[col]` on a hemisphere centred on lon0."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(plt.Circle((0, 0), 1, color=NO_DATA_GRAY, zorder=0))
    lat_e = np.arange(MAX_ABS_LAT, -MAX_ABS_LAT - 1e-9, -REGION_DEG)
    lon_e = np.arange(lon0 - 90, lon0 + 90 + 1e-9, REGION_DEG)
    # Fill a regular lat/lon raster with values (NaN = not in study area)
    lat_c = (lat_e[:-1] + lat_e[1:]) / 2
    lon_c = (lon_e[:-1] + lon_e[1:]) / 2
    val = np.full((lat_c.size, lon_c.size), np.nan)
    key = df.set_index([df.lat.round(3), to_pm180(df.lon).round(3)])[col]
    for i, la in enumerate(lat_c):
        for j, lo in enumerate(lon_c):
            val[i, j] = key.get((round(la, 3), round(float(to_pm180(lo)), 3)), np.nan)
    LON, LAT = np.meshgrid(lon_e, lat_e)
    X, Y = ortho(LAT, LON, lon0)
    m = ax.pcolormesh(X, Y, np.ma.masked_invalid(val), cmap=cmap, norm=norm,
                      shading="flat", rasterized=True, zorder=1)
    # Graticule every 30 deg
    t = np.linspace(-90, 90, 181)
    for lo in np.arange(lon0 - 60, lon0 + 61, 30):
        ax.plot(*ortho(t, np.full_like(t, lo), lon0), color="white", lw=0.4, alpha=0.6, zorder=2)
    s = np.linspace(lon0 - 90, lon0 + 90, 181)
    for la in (-60, -30, 0, 30, 60):
        ax.plot(*ortho(np.full_like(s, la), s, lon0), color="white", lw=0.4, alpha=0.6, zorder=2)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#444444", lw=0.8, zorder=3))
    lon_lbl = f"{to_pm180(lon0):+.0f}°E" if to_pm180(lon0) != -180 else "180°"
    ax.text(0, -1.12, f"centred on 0°N, {lon_lbl}  ·  north up, east right",
            ha="center", va="top", fontsize=7, color="#555555")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.25, 1.08)
    return m


def map_figure(panels, fname, suptitle, shared_cbar_label=None, note=None):
    """panels = list of (df, column, lon0, cmap, norm, title, cbar_label)."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 6.4), squeeze=False)
    fig.subplots_adjust(top=0.84 if suptitle else 0.9, bottom=0.22, wspace=0.05)
    meshes = []
    for ax, (d, c, lon0, cmap, norm, title, _) in zip(axes[0], panels):
        meshes.append(draw_hemisphere(ax, d, c, lon0, cmap, norm, title))
    # One shared colorbar in its own axis below the maps
    cax = fig.add_axes([0.2, 0.13, 0.6, 0.025])
    cb = fig.colorbar(meshes[0], cax=cax, orientation="horizontal")
    cb.set_label(shared_cbar_label or panels[0][6], fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=0.97)
    foot = "Gray = outside study area (|lat| > 70°, or the 80–100° limb zone). 2°×2° regions."
    if note:
        foot = note + "\n" + foot
    fig.text(0.5, 0.02, foot, ha="center", va="bottom", fontsize=7.5, color="#444444")
    fig.savefig(OUT / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved output/{fname}")


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reflectance", action="store_true",
                    help="fallback: use only elevation and slope")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    notes = []

    # --- Step 1: features on a common 2-deg lat/lon grid ---------------------
    # All three datasets use East-positive longitude on a 1737.4 km sphere;
    # we convert LOLA/WAC from 0..360 to LP's -180..180 and average each into
    # the same 2-deg regions, which aligns grids and footprints.
    print("Loading LOLA elevation/slope ...")
    elev_km, slope_deg = load_lola_features()
    lat, lon = regional_grid()
    LON, LAT = np.meshgrid(lon, lat)
    feat = pd.DataFrame({"lat": LAT.ravel(), "lon": LON.ravel(),
                         "elevation_km": elev_km, "slope_deg": slope_deg})
    features = ["elevation_km", "slope_deg"]
    if not args.no_reflectance:
        print("Loading LROC WAC reflectance ...")
        try:
            feat["reflectance_643nm"] = load_wac_reflectance()
            features.append("reflectance_643nm")
        except Exception as e:  # report the blocker, fall back honestly
            print(f"  !! WAC reflectance unavailable ({e}); FALLBACK to elevation + slope")
            notes.append(f"WAC reflectance unavailable: {e}. Used elevation + slope only.")
    else:
        notes.append("Run with --no-reflectance: elevation + slope only.")

    # --- Step 2: eligible regions, nearside / farside -----------------------
    feat["side"] = side_of(feat.lon)
    in_lat = feat.lat.abs() < MAX_ABS_LAT
    n_before = int((in_lat & (feat.side != "limb")).sum())
    feat = feat[in_lat & (feat.side != "limb")].dropna(subset=features)
    n_dropped = n_before - len(feat)
    if n_dropped:
        notes.append(f"Dropped {n_dropped} regions with missing feature values.")

    # Nearside thorium only. Farside thorium is NOT loaded yet.
    near = feat[feat.side == "near"].merge(load_thorium_regions("near"), on=["lat", "lon"])
    far = feat[feat.side == "far"].reset_index(drop=True)
    print(f"\nValid 2x2-deg regional samples: nearside {len(near)}, farside {len(far)}")
    print(f"Features: {features}   (lat/lon used only for alignment and splitting)")

    # --- Step 3: spatial-block 80/20 split of the nearside -------------------
    # Regions are grouped into 20x20-deg blocks; whole blocks go to train OR test,
    # so test regions are not simply the neighbours of training regions.
    block = (np.floor(near.lat / BLOCK_DEG).astype(int).astype(str) + "_" +
             np.floor(near.lon / BLOCK_DEG).astype(int).astype(str))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(near, groups=block))
    train, test = near.iloc[tr], near.iloc[te]
    print(f"Train: {len(train)} regions in {block.iloc[tr].nunique()} blocks | "
          f"Test: {len(test)} regions in {block.iloc[te].nunique()} blocks "
          f"({len(test) / len(near):.0%} of nearside)")

    # --- Step 4: models -------------------------------------------------------
    def make_rf():
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=-1)

    y_tr, y_te = train.thorium_ppm.values, test.thorium_ppm.values
    rf = make_rf().fit(train[features], y_tr)
    rf_elev = make_rf().fit(train[["elevation_km"]], y_tr)
    preds_test = {
        "Mean baseline": np.full(len(test), y_tr.mean()),
        "RF elevation only": rf_elev.predict(test[["elevation_km"]]),
        "RF all features": rf.predict(test[features]),
    }
    unc_test = tree_std(rf, test[features])
    err_test = np.abs(preds_test["RF all features"] - y_te)

    # --- Step 5: final fit on all nearside, predict farside ------------------
    rf_final = make_rf().fit(near[features], near.thorium_ppm)
    rf_elev_final = make_rf().fit(near[["elevation_km"]], near.thorium_ppm)
    far["predicted_thorium_ppm"] = rf_final.predict(far[features])
    far["uncertainty_proxy_ppm"] = tree_std(rf_final, far[features])
    far_elev_pred = rf_elev_final.predict(far[["elevation_km"]])
    far_base_pred = np.full(len(far), near.thorium_ppm.mean())
    # Predictions are now final. Only now load the withheld farside truth.
    far = far.merge(load_thorium_regions("far"), on=["lat", "lon"], how="left")
    far = far.rename(columns={"thorium_ppm": "measured_thorium_ppm"})
    far["abs_error_ppm"] = (far.predicted_thorium_ppm - far.measured_thorium_ppm).abs()
    y_far = far.measured_thorium_ppm.values

    # --- Step 6: agreement table --------------------------------------------
    rows = []
    for name, p in preds_test.items():
        rows.append({"Region": "Nearside held-out 20%", "Model": name, **metrics(y_te, p)})
    for name, p in [("Mean baseline", far_base_pred),
                    ("RF elevation only", far_elev_pred),
                    ("RF all features", far.predicted_thorium_ppm.values)]:
        rows.append({"Region": "Farside (all)", "Model": name, **metrics(y_far, p)})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print("\nAgreement between predicted and measured thorium:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    table.to_csv(OUT / "agreement_table.csv", index=False, float_format="%.4f")
    with open(OUT / "agreement_table.md", "w") as f:
        cols = list(table.columns)
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for _, r in table.iterrows():
            f.write("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                                      for v in r) + " |\n")
    print(f"Kappa: quadratic-weighted Cohen's kappa on Th classes "
          f"<{TH_CLASS_EDGES[0]}, {TH_CLASS_EDGES[0]}-{TH_CLASS_EDGES[1]}, "
          f">={TH_CLASS_EDGES[1]} ppm (mean baseline has kappa 0 by construction).")

    # Does the uncertainty proxy track the actual error? (Spearman rank corr.)
    rho_te = pd.Series(unc_test).corr(pd.Series(err_test), method="spearman")
    rho_far = far.uncertainty_proxy_ppm.corr(far.abs_error_ppm, method="spearman")
    print(f"\nUncertainty proxy vs |error| (Spearman rho): nearside test {rho_te:.2f}, "
          f"farside {rho_far:.2f}")
    print("NOTE: tree spread is an UNCALIBRATED proxy, not a confidence interval.")

    imp = pd.Series(rf_final.feature_importances_, index=features).sort_values(ascending=False)
    print("Feature importances (final model):", imp.round(3).to_dict())

    # --- Step 7: save CSV ----------------------------------------------------
    far[["lat", "lon", "predicted_thorium_ppm", "measured_thorium_ppm",
         "uncertainty_proxy_ppm", "abs_error_ppm"]].to_csv(
        OUT / "farside_predictions.csv", index=False, float_format="%.4f")
    print("  saved output/farside_predictions.csv")

    # --- Step 8: figures -----------------------------------------------------
    print("\nMaking figures ...")
    th_max = np.nanpercentile(np.r_[near.thorium_ppm, y_far, far.predicted_thorium_ppm], 99.5)
    th_norm, th_cmap = Normalize(0, th_max), "cividis"
    ue_max = np.nanpercentile(np.r_[far.uncertainty_proxy_ppm, far.abs_error_ppm], 99)
    ue_norm, ue_cmap = Normalize(0, ue_max), "Purples"
    th_lbl = "Thorium (ppm)"
    feat_note = "Inputs: " + ", ".join(features) + "."

    map_figure([(near, "thorium_ppm", 0, th_cmap, th_norm, "NEARSIDE — Actual\n(Lunar Prospector, training data)", th_lbl),
                (far, "predicted_thorium_ppm", 180, th_cmap, th_norm, "FARSIDE — Predicted\n(random forest, nearside-trained)", th_lbl)],
               "fig1_summary_nearside_actual_farside_predicted.png",
               "Lunar thorium: measured nearside vs. model-predicted farside", th_lbl, feat_note)
    map_figure([(far, "measured_thorium_ppm", 180, th_cmap, th_norm, "FARSIDE — Actual\n(Lunar Prospector)", th_lbl),
                (far, "predicted_thorium_ppm", 180, th_cmap, th_norm, "FARSIDE — Predicted\n(random forest)", th_lbl)],
               "fig2_farside_actual_vs_predicted.png",
               "Farside thorium: actual vs. predicted (same color scale)", th_lbl,
               f"Farside RMSE {table.iloc[5].RMSE_ppm:.2f} ppm, R² {table.iloc[5].R2:.2f}. " + feat_note)
    map_figure([(far, "uncertainty_proxy_ppm", 180, ue_cmap, ue_norm, "FARSIDE — Uncertainty\n(tree spread, UNCALIBRATED proxy)", "ppm"),
                (far, "abs_error_ppm", 180, ue_cmap, ue_norm, "FARSIDE — Prediction error\n|predicted − actual|", "ppm")],
               "fig3_farside_uncertainty_and_error.png",
               "Farside: where the model thinks it is uncertain vs. where it was wrong",
               "ppm (same scale for both panels)",
               f"Spearman rank correlation, uncertainty vs |error|: {rho_far:.2f}")
    # The four individual farside maps
    for col, cm, nm, title, fn in [
            ("measured_thorium_ppm", th_cmap, th_norm, "FARSIDE — Actual thorium", "farside_actual.png"),
            ("predicted_thorium_ppm", th_cmap, th_norm, "FARSIDE — Predicted thorium", "farside_predicted.png"),
            ("uncertainty_proxy_ppm", ue_cmap, ue_norm, "FARSIDE — Uncertainty (uncalibrated proxy)", "farside_uncertainty.png"),
            ("abs_error_ppm", ue_cmap, ue_norm, "FARSIDE — Absolute prediction error", "farside_abs_error.png")]:
        map_figure([(far, col, 180, cm, nm, title, "ppm")], fn, "", "ppm")

    # --- Step 9: report ------------------------------------------------------
    print("\nData sources:")
    print(f"  Thorium : {TH_URL}")
    print(f"  LOLA    : {LOLA_BASE}ldem_16.img (+.lbl)")
    if "reflectance_643nm" in features:
        print(f"  WAC     : {WAC_BASE}<tile>.IMG for {len(WAC_TILES)} tiles")
    print("Limitations:")
    print(f"  * Study area limited to |lat| < {MAX_ABS_LAT:.0f} deg (WAC Hapke tile coverage);"
          f" 80-100 deg limb zone excluded.")
    print("  * LP thorium is a smoothed ~45 km-footprint product; 2-deg regions still"
          " share some signal with their neighbours.")
    print("  * Uncertainty proxy is uncalibrated; it measures tree disagreement, not error.")
    for n in notes:
        print("  * " + n)


if __name__ == "__main__":
    sys.exit(main())
