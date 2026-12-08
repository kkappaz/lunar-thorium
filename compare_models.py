"""
compare_models.py -- compare Random Forest, Extra Trees, CatBoost and a
Gaussian Process on the SAME features, SAME spatial 80/20 nearside split and
SAME farside evaluation regions as lunar_thorium.py.

It reuses the data loaders from lunar_thorium.py and writes ONLY to
output/model_comparison/, so the original outputs are left untouched.

Rules followed:
  * Hyperparameters are tuned with spatial (block) cross-validation inside the
    nearside TRAINING set only (GroupKFold over 20x20-deg blocks).
  * The 20% nearside test blocks are used only for evaluation.
  * Farside thorium is loaded only after all farside predictions are final and
    is never used for training, tuning, model selection or calibration.

Run:  python compare_models.py      (needs the data/ cache from lunar_thorium.py)
"""

import itertools
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import lunar_thorium as lt  # same loaders, metrics, constants, map drawing

OUT = lt.OUT / "model_comparison"
SEED = lt.SEED
FEATURES = ["elevation_km", "slope_deg", "reflectance_643nm"]
CV_FOLDS = 5
GP_SUBSAMPLE = 1500      # points used to learn GP kernel hyperparameters
N_CATBOOST_MEMBERS = 10  # bootstrap ensemble size for CatBoost uncertainty
MODEL_ORDER = ["Random Forest", "Extra Trees", "CatBoost", "Gaussian Process"]
UNC_KIND = {
    "Random Forest": "tree spread (uncalibrated)",
    "Extra Trees": "tree spread (uncalibrated)",
    "CatBoost": "bootstrap-ensemble std (uncalibrated)",
    "Gaussian Process": "GP predictive std (model-based)",
}


# ----------------------------------------------------------------------------
# Data: identical construction to lunar_thorium.py
# ----------------------------------------------------------------------------
def build_data():
    elev_km, slope_deg = lt.load_lola_features()
    lat, lon = lt.regional_grid()
    LON, LAT = np.meshgrid(lon, lat)
    feat = pd.DataFrame({"lat": LAT.ravel(), "lon": LON.ravel(),
                         "elevation_km": elev_km, "slope_deg": slope_deg,
                         "reflectance_643nm": lt.load_wac_reflectance()})
    feat["side"] = lt.side_of(feat.lon)
    feat = feat[(feat.lat.abs() < lt.MAX_ABS_LAT) & (feat.side != "limb")].dropna(subset=FEATURES)
    near = feat[feat.side == "near"].merge(lt.load_thorium_regions("near"), on=["lat", "lon"])
    far = feat[feat.side == "far"].reset_index(drop=True)  # NO thorium yet
    block = (np.floor(near.lat / lt.BLOCK_DEG).astype(int).astype(str) + "_" +
             np.floor(near.lon / lt.BLOCK_DEG).astype(int).astype(str))
    near = near.assign(block=block.values)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                    random_state=SEED).split(near, groups=near.block))
    return near, near.iloc[tr].reset_index(drop=True), near.iloc[te].reset_index(drop=True), far


# ----------------------------------------------------------------------------
# Model wrappers: each returns (mean prediction, uncertainty) for new X
# ----------------------------------------------------------------------------
class TreeEnsemble:
    """RF / Extra Trees; uncertainty = std of individual tree predictions."""

    def __init__(self, cls, **params):
        self.m = cls(random_state=SEED, n_jobs=-1, **params)

    def fit(self, X, y):
        self.m.fit(np.asarray(X), y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        per_tree = np.stack([t.predict(X) for t in self.m.estimators_])
        return self.m.predict(X), per_tree.std(axis=0)


class CatBoostEnsemble:
    """CatBoost; uncertainty = std across bootstrap-resampled members."""

    def __init__(self, n_members=1, **params):
        self.params, self.n = params, n_members

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(SEED)
        self.members = []
        for k in range(self.n):
            idx = rng.integers(0, len(y), len(y)) if self.n > 1 else np.arange(len(y))
            m = CatBoostRegressor(random_seed=SEED + k, verbose=0, thread_count=-1,
                                  allow_writing_files=False, **self.params)
            self.members.append(m.fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        p = np.stack([m.predict(np.asarray(X)) for m in self.members])
        return p.mean(axis=0), (p.std(axis=0) if self.n > 1 else np.zeros(p.shape[1]))


class GP:
    """Exact GP on standardized features. Kernel hyperparameters are learned by
    maximizing the marginal likelihood on a random subsample (exact GP fitting
    is O(n^3)); the GP is then conditioned on ALL training points with those
    hyperparameters fixed. Uncertainty = predictive std (includes noise term)."""

    def __init__(self, kernel_name="matern15"):
        self.kernel_name = kernel_name

    def _kernel(self):
        base = {"rbf": RBF([1.0] * 3, (1e-2, 1e3)),
                "matern15": Matern([1.0] * 3, (1e-2, 1e3), nu=1.5),
                "matern25": Matern([1.0] * 3, (1e-2, 1e3), nu=2.5)}[self.kernel_name]
        return ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(0.1, (1e-4, 10))

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        Xs, y = self.sc.transform(X), np.asarray(y)
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(y), min(GP_SUBSAMPLE, len(y)), replace=False)
        hp = GaussianProcessRegressor(self._kernel(), normalize_y=True,
                                      random_state=SEED).fit(Xs[sub], y[sub])
        self.m = GaussianProcessRegressor(hp.kernel_, normalize_y=True, optimizer=None).fit(Xs, y)
        return self

    def predict(self, X):
        return self.m.predict(self.sc.transform(X), return_std=True)


# Hyperparameter grids (small on purpose: this is a prototype)
GRIDS = {
    "Random Forest": [dict(n_estimators=200, max_features=mf, min_samples_leaf=ml)
                      for mf, ml in itertools.product([1, 2, 3], [1, 5, 20, 50])],
    "Extra Trees": [dict(n_estimators=200, max_features=mf, min_samples_leaf=ml)
                    for mf, ml in itertools.product([1, 2, 3], [1, 5, 20, 50])],
    "CatBoost": [dict(iterations=600, depth=d, learning_rate=lr, l2_leaf_reg=l2)
                 for d, lr, l2 in itertools.product([4, 6, 8], [0.03, 0.1], [3, 10])],
    "Gaussian Process": [dict(kernel_name=k) for k in ["rbf", "matern15", "matern25"]],
}


def make(name, params, final=False):
    p = dict(params)
    if name in ("Random Forest", "Extra Trees"):
        if final:
            p["n_estimators"] = 300
        return TreeEnsemble(RandomForestRegressor if name == "Random Forest"
                            else ExtraTreesRegressor, **p)
    if name == "CatBoost":
        return CatBoostEnsemble(N_CATBOOST_MEMBERS if final else 1, **p)
    return GP(**p)


def spatial_cv_rmse(name, params, train):
    """Mean RMSE across GroupKFold folds of the TRAINING blocks."""
    scores = []
    for a, b in GroupKFold(CV_FOLDS).split(train, groups=train.block):
        tr, va = train.iloc[a], train.iloc[b]
        pred, _ = make(name, params).fit(tr[FEATURES], tr.thorium_ppm).predict(va[FEATURES])
        scores.append(np.sqrt(mean_squared_error(va.thorium_ppm, pred)))
    return float(np.mean(scores))


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def acc_metrics(y, p):
    m = lt.metrics(y, p)
    return {k: m[k] for k in ["MAE_ppm", "RMSE_ppm", "R2", "Pearson_r", "Bias_ppm"]}


def unc_metrics(unc, err):
    """How well does the uncertainty track actual |error|?"""
    rho = pd.Series(unc).corr(pd.Series(err), method="spearman")
    return {"Spearman_unc_vs_abserr": rho,
            "Mean_unc_ppm": float(np.mean(unc)),
            # fraction of |error| inside +/-1.96 sigma; ~0.95 only if sigma were calibrated
            "Coverage_1.96sigma": float(np.mean(err <= 1.96 * unc))}


def error_by_quantile(unc, err, q=5):
    bins = pd.qcut(pd.Series(unc).rank(method="first"), q, labels=False)
    return pd.Series(err).groupby(bins).mean().values


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def map_grid(panels, ncols, fname, suptitle, cbar_label, foot):
    """panels = list of (df, column, lon0, cmap, norm, title). One shared colorbar."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 5.1 * nrows + 1.6), squeeze=False)
    h = 5.1 * nrows + 1.6
    fig.subplots_adjust(top=1 - 0.75 / h, bottom=1.5 / h,
                        wspace=0.04, hspace=0.12)
    mesh = None
    for ax, p in zip(axes.flat, panels):
        mesh = lt.draw_hemisphere(ax, *p)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    cax = fig.add_axes([0.25, 1.0 / h, 0.5, 0.12 / h])
    fig.colorbar(mesh, cax=cax, orientation="horizontal").set_label(cbar_label, fontsize=9)
    fig.suptitle(suptitle, fontsize=13, y=1 - 0.2 / h)
    fig.text(0.5, 0.06 / h, foot, ha="center", va="bottom", fontsize=7.5, color="#444444")
    fig.savefig(OUT / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {OUT.relative_to(lt.OUT.parent)}/{fname}")


NEAR_C, FAR_C = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated pair)


def comparison_figure(acc, unc, fname):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    models = ["Mean baseline"] + MODEL_ORDER
    x = np.arange(len(models))
    w = 0.38
    panels = [("RMSE_ppm", "RMSE (ppm) ↓"), ("MAE_ppm", "MAE (ppm) ↓"), ("R2", "R² ↑"),
              ("Pearson_r", "Pearson r ↑"), ("Bias_ppm", "Bias, predicted − actual (ppm)")]
    for ax, (col, title) in zip(axes.flat, panels):
        for off, region, c, lbl in [(-w / 2, "Nearside test (20%)", NEAR_C, "Nearside held-out 20%"),
                                    (w / 2, "Farside (all)", FAR_C, "Farside (held-out)")]:
            v = acc[acc.Region == region].set_index("Model").reindex(models)[col].values
            ax.bar(x + off, np.nan_to_num(v), w * 0.92, color=c, label=lbl)
            for xi, vi in zip(x + off, v):
                if np.isfinite(vi):
                    ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom" if vi >= 0 else "top",
                            fontsize=6.5, color="#333333")
        ax.axhline(0, color="#888888", lw=0.6)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(x, ["Mean\nbaseline", "Random\nForest", "Extra\nTrees", "CatBoost", "Gaussian\nProcess"],
                      fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    # Uncertainty panel: Spearman rho of uncertainty vs |error|
    ax = axes.flat[5]
    xm = np.arange(len(MODEL_ORDER))
    for off, region, c in [(-w / 2, "Nearside test (20%)", NEAR_C), (w / 2, "Farside (all)", FAR_C)]:
        v = unc[unc.Region == region].set_index("Model").reindex(MODEL_ORDER)["Spearman_unc_vs_abserr"].values
        ax.bar(xm + off, v, w * 0.92, color=c)
        for xi, vi in zip(xm + off, v):
            ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax.set_title("Uncertainty vs |error|, Spearman ρ ↑", fontsize=10, loc="left")
    ax.set_xticks(xm, ["Random\nForest\n(tree spread)", "Extra\nTrees\n(tree spread)",
                       "CatBoost\n(ensemble)", "Gaussian\nProcess\n(pred. std)"], fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    ax.set_axisbelow(True)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Model comparison — same features, same spatial split, same farside regions",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Hyperparameters tuned by 5-fold spatial block CV on nearside training data only. "
             "Farside was not used for training, tuning or model selection.", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)
    print(f"  saved output/model_comparison/{fname}")


def quantile_figure(qtab, fname):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, name in zip(axes, MODEL_ORDER):
        for region, c, lbl in [("Nearside test (20%)", NEAR_C, "Nearside held-out 20%"),
                               ("Farside (all)", FAR_C, "Farside")]:
            v = qtab[(qtab.Model == name) & (qtab.Region == region)].sort_values("Quantile")
            ax.plot(v.Quantile, v.Mean_abs_error_ppm, "-o", color=c, lw=2, ms=6, label=lbl)
        ax.set_title(f"{name}\n{UNC_KIND[name]}", fontsize=9, loc="left")
        ax.set_xticks([1, 2, 3, 4, 5], ["Q1\nlow", "Q2", "Q3", "Q4", "Q5\nhigh"], fontsize=7.5)
        ax.set_xlabel("Uncertainty quintile", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    axes[0].set_ylabel("Mean |error| (ppm)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Is error higher where the model says it is uncertain? (rising line = useful uncertainty)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / fname, dpi=300)
    plt.close(fig)
    print(f"  saved output/model_comparison/{fname}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading data (same pipeline as lunar_thorium.py) ...")
    near, train, test, far = build_data()
    print(f"Nearside {len(near)} | train {len(train)} ({train.block.nunique()} blocks) | "
          f"test {len(test)} ({test.block.nunique()} blocks) | farside {len(far)}")
    assert (len(train), len(test), len(far)) == (4500, 1100, 5600), "split differs from lunar_thorium.py"

    # --- 1. Spatial CV tuning on the training blocks only -------------------
    print(f"\nTuning with {CV_FOLDS}-fold spatial block CV on nearside training data ...")
    best, cv_rows = {}, []
    for name in MODEL_ORDER:
        t0 = time.time()
        scores = []
        for params in GRIDS[name]:
            rmse = spatial_cv_rmse(name, params, train)
            scores.append((rmse, params))
            cv_rows.append({"Model": name, "Params": str(params), "CV_RMSE_ppm": rmse})
        rmse, best[name] = min(scores, key=lambda s: s[0])
        print(f"  {name:17s} best CV RMSE {rmse:.3f}  {best[name]}  ({time.time() - t0:.0f}s)")
    pd.DataFrame(cv_rows).to_csv(OUT / "cv_tuning_results.csv", index=False, float_format="%.4f")

    # --- 2. Nearside held-out test: fit on 80% train, evaluate on 20% -------
    y_te = test.thorium_ppm.values
    acc, unc, qrows = [], [], []
    test_pred = {}
    acc.append({"Region": "Nearside test (20%)", "Model": "Mean baseline",
                **acc_metrics(y_te, np.full(len(test), train.thorium_ppm.mean()))})
    for name in MODEL_ORDER:
        p, s = make(name, best[name], final=True).fit(train[FEATURES], train.thorium_ppm).predict(test[FEATURES])
        test_pred[name] = (p, s)
        acc.append({"Region": "Nearside test (20%)", "Model": name, **acc_metrics(y_te, p)})
    # Reference row: the original lunar_thorium.py RF settings, to confirm reproduction
    ref = TreeEnsemble(RandomForestRegressor, n_estimators=300, min_samples_leaf=5)
    p_ref, _ = ref.fit(train[FEATURES], train.thorium_ppm).predict(test[FEATURES])
    acc.append({"Region": "Nearside test (20%)", "Model": "RF (original settings)", **acc_metrics(y_te, p_ref)})

    # --- 3. Farside: refit on ALL nearside with the tuned params, predict ---
    print("\nRefitting on all nearside and predicting farside ...")
    far_pred = {}
    for name in MODEL_ORDER:
        far_pred[name] = make(name, best[name], final=True).fit(near[FEATURES], near.thorium_ppm).predict(far[FEATURES])
    p_ref_far, _ = TreeEnsemble(RandomForestRegressor, n_estimators=300, min_samples_leaf=5) \
        .fit(near[FEATURES], near.thorium_ppm).predict(far[FEATURES])
    far_base = near.thorium_ppm.mean()  # baseline from nearside data only

    # Predictions are final. Only now load the withheld farside truth.
    far = far.merge(lt.load_thorium_regions("far"), on=["lat", "lon"], how="left")
    y_far = far.thorium_ppm.values

    acc.append({"Region": "Farside (all)", "Model": "Mean baseline",
                **acc_metrics(y_far, np.full(len(far), far_base))})
    for name in MODEL_ORDER:
        acc.append({"Region": "Farside (all)", "Model": name, **acc_metrics(y_far, far_pred[name][0])})
    acc.append({"Region": "Farside (all)", "Model": "RF (original settings)", **acc_metrics(y_far, p_ref_far)})

    for region, y, preds in [("Nearside test (20%)", y_te, test_pred), ("Farside (all)", y_far, far_pred)]:
        for name in MODEL_ORDER:
            p, s = preds[name]
            err = np.abs(p - y)
            unc.append({"Region": region, "Model": name, "Uncertainty_type": UNC_KIND[name],
                        **unc_metrics(s, err)})
            for qi, e in enumerate(error_by_quantile(s, err), start=1):
                qrows.append({"Region": region, "Model": name, "Quantile": qi, "Mean_abs_error_ppm": e})

    acc, unc, qtab = pd.DataFrame(acc), pd.DataFrame(unc), pd.DataFrame(qrows)
    summary = acc.merge(unc, on=["Region", "Model"], how="left")
    summary.insert(2, "Tuned_params", summary.Model.map({k: str(v) for k, v in best.items()}))
    summary.to_csv(OUT / "model_comparison.csv", index=False, float_format="%.4f")
    qtab.pivot_table(index=["Region", "Model"], columns="Quantile", values="Mean_abs_error_ppm") \
        .add_prefix("Q").to_csv(OUT / "error_by_uncertainty_quintile.csv", float_format="%.4f")

    pd.set_option("display.width", 160)
    fmt = lambda v: f"{v:7.3f}"
    print("\nAccuracy:")
    print(acc.to_string(index=False, float_format=fmt))
    print("\nUncertainty vs actual error:")
    print(unc.to_string(index=False, float_format=fmt))
    print("\nMean |error| by uncertainty quintile (Q1 = least uncertain):")
    print(qtab.pivot_table(index=["Region", "Model"], columns="Quantile",
                           values="Mean_abs_error_ppm").to_string(float_format=fmt))

    # Per-region prediction CSVs
    fcsv = far[["lat", "lon"]].assign(measured_thorium_ppm=y_far)
    tcsv = test[["lat", "lon"]].assign(measured_thorium_ppm=y_te)
    for name in MODEL_ORDER:
        k = name.lower().replace(" ", "_")
        fcsv[f"{k}_pred"], fcsv[f"{k}_unc"] = far_pred[name]
        tcsv[f"{k}_pred"], tcsv[f"{k}_unc"] = test_pred[name]
    fcsv.to_csv(OUT / "farside_predictions_all_models.csv", index=False, float_format="%.4f")
    tcsv.to_csv(OUT / "nearside_test_predictions_all_models.csv", index=False, float_format="%.4f")

    # --- 4. Figures ---------------------------------------------------------
    print("\nMaking figures ...")
    for name in MODEL_ORDER:
        k = name.lower().replace(" ", "_")
        far[f"{k}_pred"], far[f"{k}_unc"] = far_pred[name]
        far[f"{k}_err"] = np.abs(far_pred[name][0] - y_far)
        test[f"{k}_pred"], test[f"{k}_unc"] = test_pred[name]
    keys = [(n, n.lower().replace(" ", "_")) for n in MODEL_ORDER]

    th_max = np.nanpercentile(np.r_[near.thorium_ppm, y_far], 99.5)
    th = ("cividis", Normalize(0, th_max))
    foot_far = "Gray = outside study area (|lat| > 70°, or the 80–100° limb zone). 2°×2° regions."
    map_grid([(far, "thorium_ppm", 180, *th, "FARSIDE — Actual\n(Lunar Prospector)")] +
             [(far, f"{k}_pred", 180, *th, f"FARSIDE — Predicted\n{n}") for n, k in keys],
             3, "farside_predicted_all_models.png",
             "Farside thorium: actual vs. each model's prediction (same color scale)", "Thorium (ppm)", foot_far)

    u_max = np.nanpercentile(np.concatenate([far[f"{k}_unc"] for _, k in keys]), 99)
    map_grid([(far, f"{k}_unc", 180, "Purples", Normalize(0, u_max),
               f"FARSIDE — Uncertainty\n{n}\n{UNC_KIND[n]}") for n, k in keys],
             2, "farside_uncertainty_all_models.png",
             "Farside uncertainty estimates (different kinds — see titles)", "Uncertainty (ppm, shared scale)",
             "Tree spread and ensemble std are UNCALIBRATED proxies; GP std is the model's own predictive "
             "std (includes fitted noise), not validated.\n" + foot_far)

    e_max = np.nanpercentile(np.concatenate([far[f"{k}_err"] for _, k in keys]), 99)
    map_grid([(far, f"{k}_err", 180, "Purples", Normalize(0, e_max),
               f"FARSIDE — |Prediction error|\n{n}") for n, k in keys],
             2, "farside_abs_error_all_models.png",
             "Farside absolute prediction error |predicted − actual|", "ppm", foot_far)

    foot_test = ("Only the 20% held-out nearside test blocks are shown (20°×20° blocks never seen in training).\n"
                 "Gray = training blocks or outside study area. 2°×2° regions.")
    map_grid([(test, "thorium_ppm", 0, *th, "NEARSIDE TEST (20%) — Actual\n(Lunar Prospector)")] +
             [(test, f"{k}_pred", 0, *th, f"NEARSIDE TEST (20%) — Predicted\n{n}") for n, k in keys],
             3, "nearside_test_actual_vs_predicted_all_models.png",
             "Nearside held-out 20%: actual vs. predicted (same color scale)", "Thorium (ppm)", foot_test)
    test["rf_original_pred"] = p_ref
    map_grid([(test, "thorium_ppm", 0, *th, "NEARSIDE TEST (20%) — Actual\n(Lunar Prospector)"),
              (test, "rf_original_pred", 0, *th, "NEARSIDE TEST (20%) — Predicted\nRandom Forest (original settings)")],
             2, "nearside_test_actual_vs_predicted_rf.png",
             "Nearside held-out 20%: actual vs. predicted", "Thorium (ppm)", foot_test)

    comparison_figure(acc, unc, "model_comparison.png")
    quantile_figure(qtab, "error_by_uncertainty_quintile.png")


if __name__ == "__main__":
    main()
