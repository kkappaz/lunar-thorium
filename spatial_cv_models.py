"""
spatial_cv_models.py -- redo the model comparison with the IMPROVED test design
from spatial_validation.py: repeated spatial-block cross-validation with
40 x 40 deg blocks and a 150 km gap between training and test regions.

Steps (all choices use NEARSIDE data only):
  1. Tune each method (Random Forest, Extra Trees, CatBoost, Gaussian Process)
     with the improved design. Tuning uses its own block layouts (repeats
     100, 101), different from the ones used for grading.
  2. Grade the chosen settings with the same 50 tests as spatial_validation.py
     (5 folds x 10 repeats; every nearside region is held out once per repeat).
  3. Train each method on ALL nearside data and predict the farside.
  4. Only then load farside thorium and score the predictions.
  5. Maps for the main model (Random Forest with its tuned settings).

Writes only to output/spatial_cv/; all earlier outputs are untouched.
Run:  python spatial_cv_models.py      (~20-30 min; needs the data/ cache)
"""

import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import Normalize
from sklearn.metrics import mean_squared_error, r2_score

import lunar_thorium as lt
import compare_models as cm      # data, model wrappers, settings grids
import spatial_validation as sv  # block/fold/gap helpers

OUT = lt.OUT / "spatial_cv"
SEED = lt.SEED
FEATURES = cm.FEATURES
MODELS = cm.MODEL_ORDER
MAIN_MODEL = "Random Forest"
BLOCK_DEG = 40.0          # fixed by the rules in spatial_validation.py (residual range)
BUFFER_KM = 150.0         # fixed by the rules in spatial_validation.py (footprint overlap)
TUNE_REPEATS = [100, 101]                 # block layouts used only for tuning
EVAL_REPEATS = list(range(sv.N_REPEATS))  # the same 50 tests as spatial_validation.py
CB_CV_MEMBERS = 5         # CatBoost ensemble size inside CV (10 for the final farside model)


def make_folds(near, rep):
    """Test/training masks for one repeat: shifted 40-deg block grid, 5 folds,
    training regions within 150 km of the test fold removed."""
    rng = np.random.default_rng(SEED + rep)
    lat0, lon0 = rng.uniform(0, BLOCK_DEG, 2)
    fold = sv.assign_folds(sv.block_ids(near, BLOCK_DEG, lat0, lon0), rng)
    out = []
    for f in range(sv.N_FOLDS):
        te = fold == f
        tr = ~te & (sv.nearest_km(near, near[te]) >= BUFFER_KM)
        out.append((te, tr))
    return out


def build(name, params, stage):
    """stage = 'tune', 'cv' or 'final'."""
    if name == "CatBoost" and stage == "cv":
        return cm.CatBoostEnsemble(CB_CV_MEMBERS, **params)
    return cm.make(name, params, final=(stage != "tune"))


def run_cv(near, name, params, repeats, folds_by_rep, stage):
    """Held-out predictions for every region in every repeat."""
    X, y = near[FEATURES].to_numpy(), near.thorium_ppm.to_numpy()
    rows, oof = [], {}
    for rep in repeats:
        pred, unc, base = (np.full(len(y), np.nan) for _ in range(3))
        for f, (te, tr) in enumerate(folds_by_rep[rep]):
            p, u = build(name, params, stage).fit(X[tr], y[tr]).predict(X[te])
            pred[te], unc[te], base[te] = p, u, y[tr].mean()
            rows.append({"Model": name, "repeat": rep, "fold": f, "n_train": int(tr.sum()),
                         "RMSE_ppm": np.sqrt(mean_squared_error(y[te], p)), "R2": r2_score(y[te], p)})
        oof[rep] = (pred, unc, base)
    return pd.DataFrame(rows), oof


def pooled(y, oof):
    """Scores over all held-out predictions of each repeat, averaged over repeats."""
    r = []
    for pred, unc, base in oof.values():
        err = np.abs(pred - y)
        r.append({"RMSE": np.sqrt(mean_squared_error(y, pred)), "R2": r2_score(y, pred),
                  "Bias": np.mean(pred - y),
                  "rho": pd.Series(unc).corr(pd.Series(err), method="spearman") if np.std(unc) > 0 else np.nan,
                  "base_RMSE": np.sqrt(mean_squared_error(y, base)), "base_R2": r2_score(y, base)})
    r = pd.DataFrame(r)
    return r.mean(), r.std()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = sv.Tee(OUT / "run_log.txt")
    t0 = time.time()
    near, _, _, far = cm.build_data()
    assert "thorium_ppm" not in far.columns  # farside truth is not loaded yet
    y = near.thorium_ppm.to_numpy()
    print(f"Nearside regions: {len(near)}, farside regions: {len(far)}")
    print(f"Test design: {BLOCK_DEG:.0f}° blocks, {BUFFER_KM:.0f} km gap, {sv.N_FOLDS} folds; "
          f"tuning repeats {TUNE_REPEATS}, grading repeats {EVAL_REPEATS[0]}-{EVAL_REPEATS[-1]}")
    folds_by_rep = {rep: make_folds(near, rep) for rep in TUNE_REPEATS + EVAL_REPEATS}

    # ------------------------------------------------------------ 1. tuning
    print("\n=== 1. Tuning (nearside only, improved design) ===")
    tune_rows, best = [], {}
    for name in MODELS:
        t1 = time.time()
        for params in cm.GRIDS[name]:
            _, oof = run_cv(near, name, params, TUNE_REPEATS, folds_by_rep, "tune")
            m, _ = pooled(y, oof)
            tune_rows.append({"Model": name, "params": str(params), "pooled_RMSE": m.RMSE, "pooled_R2": m.R2})
        t = pd.DataFrame([r for r in tune_rows if r["Model"] == name])
        best[name] = cm.GRIDS[name][int(t.pooled_RMSE.to_numpy().argmin())]
        print(f"  {name:17s} best {best[name]}  RMSE {t.pooled_RMSE.min():.3f}  ({time.time() - t1:.0f} s)")
    pd.DataFrame(tune_rows).to_csv(OUT / "tuning_results.csv", index=False, float_format="%.4f")

    # ------------------------------------------------------------ 2. grading
    print("\n=== 2. Nearside grading: 50 tests with the chosen settings ===")
    fold_tabs, summary, oof_main = [], [], None
    for name in MODELS:
        t1 = time.time()
        ft, oof = run_cv(near, name, best[name], EVAL_REPEATS, folds_by_rep, "cv")
        fold_tabs.append(ft)
        m, s = pooled(y, oof)
        summary.append({"Model": name, "Settings": str(best[name]),
                        "Near_RMSE": m.RMSE, "Near_RMSE_sd": s.RMSE, "Near_R2": m.R2, "Near_R2_sd": s.R2,
                        "Near_rho": m.rho, "Fold_RMSE_min": ft.RMSE_ppm.min(), "Fold_RMSE_max": ft.RMSE_ppm.max()})
        if name == MAIN_MODEL:
            oof_main = oof
        if name == MODELS[0]:
            base = {"Model": "Mean baseline", "Settings": "", "Near_RMSE": m.base_RMSE, "Near_RMSE_sd": s.base_RMSE,
                    "Near_R2": m.base_R2, "Near_R2_sd": s.base_R2, "Near_rho": np.nan}
        print(f"  {name:17s} RMSE {m.RMSE:.3f} ± {s.RMSE:.3f}  R² {m.R2:.3f}  "
              f"uncertainty ρ {m.rho:.2f}  ({time.time() - t1:.0f} s)")
    pd.concat(fold_tabs).to_csv(OUT / "nearside_cv_folds.csv", index=False, float_format="%.4f")
    # Average held-out prediction per nearside region (main model), for the nearside map
    near["heldout_predicted_ppm"] = np.mean([p for p, _, _ in oof_main.values()], axis=0)

    # ------------------------------------------------------------ 3. farside predictions
    print("\n=== 3. Train on all nearside data, predict farside ===")
    Xn, Xf = near[FEATURES].to_numpy(), far[FEATURES].to_numpy()
    for name in MODELS:
        p, u = build(name, best[name], "final").fit(Xn, y).predict(Xf)
        far[f"pred_{name}"], far[f"unc_{name}"] = p, u
    far["pred_Mean baseline"] = y.mean()
    print("  predictions are final")

    # ------------------------------------------------------------ 4. farside scores
    far = far.merge(lt.load_thorium_regions("far"), on=["lat", "lon"], how="left")
    far = far.rename(columns={"thorium_ppm": "measured_thorium_ppm"})
    yf = far.measured_thorium_ppm.to_numpy()
    print("\n=== 4. Farside scores (farside thorium loaded only now) ===")
    rows, qrows = [], []
    for r in [base] + summary:
        name = r["Model"]
        p = far[f"pred_{name}"].to_numpy()
        err = np.abs(p - yf)
        r = dict(r, Far_RMSE=np.sqrt(mean_squared_error(yf, p)), Far_R2=r2_score(yf, p),
                 Far_bias=np.mean(p - yf))
        if name != "Mean baseline":
            u = far[f"unc_{name}"].to_numpy()
            r["Far_rho"] = pd.Series(u).corr(pd.Series(err), method="spearman")
            q = pd.Series(err).groupby(pd.qcut(pd.Series(u).rank(method="first"), 5, labels=False)).mean()
            qrows.append({"Model": name, **{f"Q{i + 1}": v for i, v in enumerate(q)}})
        rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "model_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(qrows).to_csv(OUT / "farside_error_by_uncertainty_quintile.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(table.drop(columns=["Settings"]).to_string(index=False, float_format=lambda v: f"{v:6.3f}"))
    print("\nFarside mean |error| by uncertainty quintile (Q1 = most confident, Q5 = least):")
    print(pd.DataFrame(qrows).to_string(index=False, float_format=lambda v: f"{v:5.2f}"))

    # Summary statistics for the main model
    pm, um = far[f"pred_{MAIN_MODEL}"], far[f"unc_{MAIN_MODEL}"]
    south = far.lat < -20
    print(f"\nMain model ({MAIN_MODEL}, {best[MAIN_MODEL]}):")
    print(f"  farside mean predicted {pm.mean():.2f} vs measured {yf.mean():.2f} ppm; "
          f"max predicted {pm.max():.2f} vs measured {yf.max():.2f} ppm")
    print(f"  mean uncertainty south of 20°S {um[south].mean():.2f} ppm vs farther north {um[~south].mean():.2f} ppm")
    print(f"  nearside held-out: mean predicted {near.heldout_predicted_ppm.mean():.2f} vs measured {y.mean():.2f}; "
          f"regions measured ≥ 6 ppm: mean predicted {near.heldout_predicted_ppm[y >= 6].mean():.2f} "
          f"vs measured {y[y >= 6].mean():.2f}")
    cols = ["lat", "lon", "measured_thorium_ppm"] + [c for c in far.columns if c.startswith(("pred_", "unc_"))]
    far[cols].to_csv(OUT / "farside_predictions_all_models.csv", index=False, float_format="%.4f")
    near[["lat", "lon", "thorium_ppm", "heldout_predicted_ppm"]].to_csv(
        OUT / "nearside_heldout_predictions_main_model.csv", index=False, float_format="%.4f")

    # ------------------------------------------------------------ 5. maps (main model)
    print("\nMaking maps ...")
    far["predicted"], far["uncertainty"] = pm, um
    far["abs_error"] = np.abs(pm - yf)
    rho = table.set_index("Model").loc[MAIN_MODEL, "Far_rho"]
    th_max = np.nanpercentile(np.r_[y, yf, pm, near.heldout_predicted_ppm], 99.5)
    th, cmap = Normalize(0, th_max), "cividis"
    ue = Normalize(0, np.nanpercentile(np.r_[far.uncertainty, far.abs_error], 99))
    lt.map_figure([(near, "thorium_ppm", 0, cmap, th, "NEARSIDE — Measured\n(Lunar Prospector)", "ppm"),
                   (near, "heldout_predicted_ppm", 0, cmap, th, "NEARSIDE — Predicted\n(each region while held out)", "ppm")],
                  "spatial_cv/fig1_nearside_measured_vs_heldout_predicted.png",
                  "Nearside thorium: measured vs. predicted when held out (same color scale)", "Thorium (ppm)",
                  "Prediction = average of the 10 times each region was in a test fold (40° blocks, 150 km gap).")
    tf = table.set_index("Model").loc[MAIN_MODEL]
    lt.map_figure([(far, "measured_thorium_ppm", 180, cmap, th, "FARSIDE — Measured\n(Lunar Prospector)", "ppm"),
                   (far, "predicted", 180, cmap, th, "FARSIDE — Predicted\n(Random Forest, trained on nearside)", "ppm")],
                  "spatial_cv/fig2_farside_measured_vs_predicted.png",
                  "Farside thorium: measured vs. predicted (same color scale)", "Thorium (ppm)",
                  f"Farside RMSE {tf.Far_RMSE:.2f} ppm, R² {tf.Far_R2:.2f}.")
    lt.map_figure([(far, "uncertainty", 180, "Purples", ue, "FARSIDE — Uncertainty\n(how much the trees disagree)", "ppm"),
                   (far, "abs_error", 180, "Purples", ue, "FARSIDE — Actual error\n|predicted − measured|", "ppm")],
                  "spatial_cv/fig3_farside_uncertainty_vs_error.png",
                  "Farside: where the model is uncertain vs. where it was wrong", "ppm (same scale for both maps)",
                  f"Rank correlation between uncertainty and error: {rho:.2f}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Farside thorium was used only for the final scores.")


if __name__ == "__main__":
    main()
