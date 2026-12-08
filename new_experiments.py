"""
new_experiments.py -- follow-up experiments for the lunar thorium models.

  A. REVERSE direction: train on the farside, predict the nearside (and the
     usual nearside -> farside, for comparison), plus a fair spatial test
     inside each hemisphere.
  B. NEW INPUTS one at a time: each candidate layer from extra_features.py is
     added to the three original inputs (elevation, slope, 643 nm reflectance)
     and scored with
       - the fair nearside test (40 deg blocks, 150 km gap, 5 folds x 5 repeats),
       - nearside -> farside,
       - farside -> nearside.
     Candidates: 6 more WAC colors, 3 color ratios, 3 roughness measures, and
     the layers used by Nagihara (2025, PSJ 6:30): GRAIL crustal thickness,
     Kaguya plagioclase / FeO / maturity, and impact-basin geometry
     (Neumann et al. 2015 catalog).  Kaguya maps stop at +/-50 deg, so those
     candidates are compared with a baseline refit on the same +/-50 deg area.
  C. Groups of inputs and a forward selection (chosen by the fair NEARSIDE
     test only; farside numbers are reported but never used to choose).
  D. % error (MAPE, and WAPE = total |error| / total measured) next to RMSE
     in every table.

Model: Random Forest with the settings tuned by spatial_cv_models.py
(200 trees, min_samples_leaf=50, max_features = 1/3 of the inputs, which is
the tuned value of 1 for the original three inputs).

Writes tables to output/new_experiments/; figures come from new_experiment_figures.py.
Run:  python extra_features.py   (once, builds data/derived/)
      python new_experiments.py  (~10-15 min)
"""
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import lunar_thorium as lt
import extra_features as ef
import spatial_validation as sv

OUT = lt.OUT / "new_experiments"
SEED = lt.SEED
BASE = ["elevation_km", "slope_deg", "reflectance_643nm"]
BLOCK_DEG, BUFFER_KM, N_FOLDS = 40.0, 150.0, 5
REPEATS_MAIN = list(range(10))   # same 10 repeats as spatial_cv_models.py (direction runs)
REPEATS_ABL = list(range(5))     # 5 repeats for the many input comparisons
KAGUYA_COLS = list(ef.KAGUYA)    # +/-50 deg only
KAGUYA_LAT = 50.0

GROUPS = {
    "WAC color": [f"refl_{b}nm" for b in ef.WAC_BANDS] + ["ratio_321_415", "ratio_415_689", "ratio_566_689"],
    "Roughness": ["relief_km", "slope_sd_deg", "slope_500m_deg"],
    "Paper layers": ["crust_thickness_km", "plagioclase_wt", "feo_wt", "omat",
                     "basin_ejecta_log10", "basin_dist_norm", "dist_imbrium_km"],
}
GROUP_COLOR = {"WAC color": "#2a78d6", "Roughness": "#eb6834", "Paper layers": "#1baf7a"}
LABEL = {
    "refl_321nm": "WAC 321 nm", "refl_360nm": "WAC 360 nm", "refl_415nm": "WAC 415 nm",
    "refl_566nm": "WAC 566 nm", "refl_604nm": "WAC 604 nm", "refl_689nm": "WAC 689 nm",
    "ratio_321_415": "Ratio 321/415 (Ti)", "ratio_415_689": "Ratio 415/689",
    "ratio_566_689": "Ratio 566/689",
    "relief_km": "Relief (elev. spread)", "slope_sd_deg": "Slope spread",
    "slope_500m_deg": "Slope at 0.5 km",
    "crust_thickness_km": "Crustal thickness (GRAIL)", "plagioclase_wt": "Plagioclase (Kaguya)*",
    "feo_wt": "FeO (Kaguya)*", "omat": "Maturity OMAT (Kaguya)*",
    "basin_ejecta_log10": "Basin ejecta index", "basin_dist_norm": "Distance to nearest basin",
    "dist_imbrium_km": "Distance to Imbrium",
}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
DIR_COL = {"near": "#2a78d6", "far": "#eb6834"}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data():
    """One table with every input + measured thorium for both hemispheres.
    Training code only ever receives the training hemisphere's rows; the
    other hemisphere's thorium is used only to score final predictions."""
    elev, slope = lt.load_lola_features()
    t = ef.build_table()
    t["elevation_km"], t["slope_deg"] = elev, slope
    t["reflectance_643nm"] = lt.load_wac_reflectance()
    t["side"] = lt.side_of(t.lon)
    t = t[(t.lat.abs() < lt.MAX_ABS_LAT) & (t.side != "limb")]
    full = BASE + [c for g in GROUPS.values() for c in g if c not in KAGUYA_COLS]
    n0 = len(t)
    t = t.dropna(subset=full)
    th = pd.concat([lt.load_thorium_regions("near"), lt.load_thorium_regions("far")])
    t = t.merge(th, on=["lat", "lon"])
    near = t[t.side == "near"].reset_index(drop=True)
    far = t[t.side == "far"].reset_index(drop=True)
    print(f"Regions: nearside {len(near)}, farside {len(far)} (dropped {n0 - len(t)} with missing inputs)")
    return near, far


# ----------------------------------------------------------------------------
# Model, folds, scores
# ----------------------------------------------------------------------------
def make_rf():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=50, max_features=1 / 3,
                                 random_state=SEED, n_jobs=-1)


def fit_predict(train, test, feats, with_unc=False):
    m = make_rf().fit(train[feats].to_numpy(), train.thorium_ppm.to_numpy())
    X = test[feats].to_numpy()
    p = m.predict(X)
    if not with_unc:
        return p, None
    return p, np.stack([t.predict(X) for t in m.estimators_]).std(axis=0)


_FOLDS = {}


def folds(df, side, rep):
    """Same recipe as spatial_cv_models.make_folds, for either hemisphere.
    Farside blocks use 0..360 longitude so blocks do not break at 180 deg."""
    key = (side, len(df), rep)
    if key not in _FOLDS:
        rng = np.random.default_rng(SEED + rep)
        lat0, lon0 = rng.uniform(0, BLOCK_DEG, 2)
        lon = df.lon % 360 if side == "far" else df.lon
        blocks = pd.Series(np.floor((df.lat - lat0) / BLOCK_DEG).astype(int).astype(str) + "_" +
                           np.floor((lon - lon0) / BLOCK_DEG).astype(int).astype(str))
        fold = sv.assign_folds(blocks, rng)
        out = []
        for f in range(N_FOLDS):
            te = fold == f
            tr = ~te & (sv.nearest_km(df, df[te]) >= BUFFER_KM)
            out.append((te, tr))
        _FOLDS[key] = out
    return _FOLDS[key]


def cv_heldout(df, side, feats, repeats, with_unc=False):
    """Held-out prediction for every region in every repeat: list of (pred, unc)."""
    res = []
    for rep in repeats:
        pred, unc = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for te, tr in folds(df, side, rep):
            p, u = fit_predict(df[tr], df[te], feats, with_unc)
            pred[te] = p
            if with_unc:
                unc[te] = u
        res.append((pred, unc))
    return res


def scores(y, p):
    e = p - y
    return {"RMSE_ppm": float(np.sqrt(np.mean(e ** 2))), "MAE_ppm": float(np.mean(np.abs(e))),
            "MAPE_pct": float(np.mean(np.abs(e) / y) * 100),
            "WAPE_pct": float(np.sum(np.abs(e)) / np.sum(y) * 100),
            "R2": float(r2_score(y, p)), "Bias_ppm": float(np.mean(e))}


def cv_scores(df, res):
    """Scores pooled over all held-out predictions of a repeat, averaged over repeats."""
    y = df.thorium_ppm.to_numpy()
    s = pd.DataFrame([scores(y, p) for p, _ in res])
    out = s.mean().to_dict()
    out["RMSE_sd"] = float(s.RMSE_ppm.std())
    out["MAPE_sd"] = float(s.MAPE_pct.std())
    return out


def evaluate(near, far, feats, repeats):
    """Fair nearside test + both cross-hemisphere directions for one input set."""
    r = {}
    for k, v in cv_scores(near, cv_heldout(near, "near", feats, repeats)).items():
        r[f"NearCV_{k}"] = v
    for k, v in scores(far.thorium_ppm.to_numpy(), fit_predict(near, far, feats)[0]).items():
        r[f"N2F_{k}"] = v
    for k, v in scores(near.thorium_ppm.to_numpy(), fit_predict(far, near, feats)[0]).items():
        r[f"F2N_{k}"] = v
    return r


def fmt_table(df, cols):
    return df[cols].to_string(index=False, float_format=lambda v: f"{v:7.3f}")


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors="#52514e", labelsize=8.5)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {OUT.name}/{name}")


# ----------------------------------------------------------------------------
# A. Reverse direction
# ----------------------------------------------------------------------------
def experiment_reverse(near, far):
    print("\n=== A. Which direction works? nearside -> farside vs farside -> nearside ===")
    yn, yf = near.thorium_ppm.to_numpy(), far.thorium_ppm.to_numpy()
    rows = []
    # Within-hemisphere fair tests
    cv_n = cv_heldout(near, "near", BASE, REPEATS_MAIN, with_unc=True)
    cv_f = cv_heldout(far, "far", BASE, REPEATS_MAIN, with_unc=True)
    rows.append({"Test": "Nearside fair test (train & test on nearside)", **cv_scores(near, cv_n)})
    rows.append({"Test": "Farside fair test (train & test on farside)", **cv_scores(far, cv_f)})
    # Cross-hemisphere
    p_n2f, u_n2f = fit_predict(near, far, BASE, with_unc=True)
    p_f2n, u_f2n = fit_predict(far, near, BASE, with_unc=True)
    rows.append({"Test": "Nearside -> farside", **scores(yf, p_n2f)})
    rows.append({"Test": "Farside -> nearside", **scores(yn, p_f2n)})
    rows.append({"Test": "Baseline: nearside mean -> farside", **scores(yf, np.full(len(yf), yn.mean()))})
    rows.append({"Test": "Baseline: farside mean -> nearside", **scores(yn, np.full(len(yn), yf.mean()))})
    tab = pd.DataFrame(rows)
    for name, u, e in [("Nearside -> farside", u_n2f, np.abs(p_n2f - yf)),
                       ("Farside -> nearside", u_f2n, np.abs(p_f2n - yn))]:
        tab.loc[tab.Test == name, "Unc_vs_error_rho"] = pd.Series(u).corr(pd.Series(e), method="spearman")
    tab.to_csv(OUT / "A_direction_comparison.csv", index=False, float_format="%.4f")
    print(fmt_table(tab, ["Test", "RMSE_ppm", "MAE_ppm", "MAPE_pct", "WAPE_pct", "R2", "Bias_ppm"]))

    # Extrapolation facts
    hi = yn > yf.max()
    print(f"\n  Farside measured thorium tops out at {yf.max():.2f} ppm; "
          f"{hi.mean():.0%} of nearside regions are above that.")
    print(f"  Farside -> nearside: max prediction {p_f2n.max():.2f} ppm; "
          f"regions measured > {yf.max():.1f} ppm: mean predicted {p_f2n[hi].mean():.2f} vs measured {yn[hi].mean():.2f}")
    print(f"  Farside -> nearside, regions measured <= {yf.max():.1f} ppm: "
          f"RMSE {np.sqrt(np.mean((p_f2n[~hi] - yn[~hi]) ** 2)):.2f} ppm, "
          f"MAPE {np.mean(np.abs(p_f2n[~hi] - yn[~hi]) / yn[~hi]) * 100:.0f}%")
    pd.DataFrame({"lat": near.lat, "lon": near.lon, "measured_ppm": yn, "predicted_from_farside_ppm": p_f2n,
                  "uncertainty_ppm": u_f2n}).to_csv(OUT / "A_nearside_predicted_from_farside.csv",
                                                    index=False, float_format="%.4f")

    return tab


# ----------------------------------------------------------------------------
# B/C. New inputs
# ----------------------------------------------------------------------------
def experiment_inputs(near, far):
    print("\n=== B. Add each new input, one at a time ===")
    sub = lambda d: d[d.lat.abs() < KAGUYA_LAT].reset_index(drop=True)
    near50, far50 = sub(near), sub(far)
    print(f"  Kaguya inputs use the +/-{KAGUYA_LAT:.0f} deg area: nearside {len(near50)}, farside {len(far50)} regions")
    base = {70: evaluate(near, far, BASE, REPEATS_ABL), 50: evaluate(near50, far50, BASE, REPEATS_ABL)}
    rows = []
    for area, b in base.items():
        rows.append({"Input added": "(none: original 3 inputs)", "Group": "Baseline", "Area": f"|lat|<{area}", **b})
    for g, cols in GROUPS.items():
        for c in cols:
            t1 = time.time()
            area = 50 if c in KAGUYA_COLS else 70
            n, f = (near50, far50) if area == 50 else (near, far)
            r = evaluate(n, f, BASE + [c], REPEATS_ABL)
            r = {"Input added": c, "Group": g, "Area": f"|lat|<{area}", **r}
            for k in ("NearCV", "N2F", "F2N"):
                for m in ("RMSE_ppm", "MAPE_pct"):
                    r[f"d_{k}_{m}"] = r[f"{k}_{m}"] - base[area][f"{k}_{m}"]
            rows.append(r)
            print(f"  {LABEL[c]:28s} nearside test ΔRMSE {r['d_NearCV_RMSE_ppm']:+.3f}  "
                  f"Δ%err {r['d_NearCV_MAPE_pct']:+5.1f} | near→far ΔRMSE {r['d_N2F_RMSE_ppm']:+.3f} "
                  f"Δ%err {r['d_N2F_MAPE_pct']:+5.1f} | far→near ΔRMSE {r['d_F2N_RMSE_ppm']:+.3f}  ({time.time() - t1:.0f} s)")
    abl = pd.DataFrame(rows)
    abl.to_csv(OUT / "B_one_input_at_a_time.csv", index=False, float_format="%.4f")

    # ---- groups
    print("\n=== C1. Groups of inputs ===")
    no_kag = [c for c in GROUPS["Paper layers"] if c not in KAGUYA_COLS]
    allfull = [c for g in GROUPS.values() for c in g if c not in KAGUYA_COLS]
    sets = [("Original 3 inputs", BASE, 70),
            ("+ all WAC colors & ratios", BASE + GROUPS["WAC color"], 70),
            ("+ all roughness", BASE + GROUPS["Roughness"], 70),
            ("+ paper layers (no Kaguya)", BASE + no_kag, 70),
            ("+ everything (no Kaguya)", BASE + allfull, 70),
            ("Original 3 inputs (|lat|<50)", BASE, 50),
            ("+ all paper layers (|lat|<50)", BASE + GROUPS["Paper layers"], 50),
            ("+ everything (|lat|<50)", BASE + allfull + KAGUYA_COLS, 50)]
    grows = []
    for name, feats, area in sets:
        n, f = (near50, far50) if area == 50 else (near, far)
        grows.append({"Input set": name, "n_inputs": len(feats), **evaluate(n, f, feats, REPEATS_ABL)})
    grp = pd.DataFrame(grows)
    grp.to_csv(OUT / "C1_input_groups.csv", index=False, float_format="%.4f")
    print(fmt_table(grp, ["Input set", "NearCV_RMSE_ppm", "NearCV_MAPE_pct", "N2F_RMSE_ppm", "N2F_MAPE_pct",
                          "F2N_RMSE_ppm", "F2N_MAPE_pct"]))

    # ---- forward selection (nearside fair test only)
    print("\n=== C2. Forward selection by the fair NEARSIDE test (|lat|<70, no Kaguya) ===")
    chosen, pool, path = list(BASE), list(allfull), []
    cur = base[70]
    path.append({"Step": 0, "Added": "(original 3 inputs)", **cur})
    for step in range(1, 7):
        trial = {c: evaluate(near, far, chosen + [c], REPEATS_ABL) for c in pool}
        best = min(trial, key=lambda c: trial[c]["NearCV_RMSE_ppm"])
        gain = cur["NearCV_RMSE_ppm"] - trial[best]["NearCV_RMSE_ppm"]
        print(f"  step {step}: best addition {LABEL[best]} (nearside test RMSE {trial[best]['NearCV_RMSE_ppm']:.3f}, "
              f"gain {gain:+.3f})")
        if gain < 0.01:
            print("  gain < 0.01 ppm -> stop")
            break
        chosen.append(best)
        pool.remove(best)
        cur = trial[best]
        path.append({"Step": step, "Added": best, **cur})
    fwd = pd.DataFrame(path)
    fwd.to_csv(OUT / "C2_forward_selection.csv", index=False, float_format="%.4f")
    print(fmt_table(fwd, ["Step", "Added", "NearCV_RMSE_ppm", "NearCV_MAPE_pct", "N2F_RMSE_ppm", "N2F_MAPE_pct",
                          "F2N_RMSE_ppm", "F2N_MAPE_pct"]))
    return abl, grp, fwd, chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = sv.Tee(OUT / "run_log.txt")
    t0 = time.time()
    near, far = load_data()
    experiment_reverse(near, far)
    experiment_inputs(near, far)
    print("Tables written. Figures: python new_experiment_figures.py")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
