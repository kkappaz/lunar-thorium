"""
new_experiment_figures.py -- every figure for the follow-up experiments.

One standard for every map figure, always ONE side of the Moon per figure:
  * "measured vs predicted": measured thorium (left) | predicted thorium (right),
    same side, same color scale.
  * "uncertainty vs error": uncertainty (left) | actual error (right), same side,
    each with its own color scale (uncertainty is much smaller than the error,
    so a shared scale would leave the uncertainty map blank).

Bar charts: one chart per test, so each chart answers one question.

Reads the tables written by new_experiments.py and refits only the few models
that are mapped (no new input comparisons).  Writes to output/new_experiments/.
Run:  python new_experiment_figures.py   (~2 min)
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestRegressor

import lunar_thorium as lt
import new_experiments as ne

OUT = ne.OUT
LABEL, GROUPS, GROUP_COLOR = ne.LABEL, ne.GROUPS, ne.GROUP_COLOR
INK, MUTED, GRID, SUB = ne.INK, ne.MUTED, ne.GRID, "#52514e"
GROUP_NAME = {"Paper layers": "Layers from Nagihara (2025)", "WAC color": "WAC colors", "Roughness": "Roughness"}
SIDE = {"near": ("NEARSIDE", 0), "far": ("FARSIDE", 180)}
CBAR_W = 0.36
N_RUNS = 50   # Random Forest runs (different random seeds) averaged for every cross-side map

# The input list: 4 widely used data layers + 3 layers from Nagihara (2025, PSJ 6:30)
COMMON = "Common data layers"
PAPER = "From Nagihara (2025)"
COMBO = "Combined"
INPUTS = [("feo_wt", "Iron, FeO (Kaguya)*", COMMON),
          ("ratio_321_415", "Titanium, 321/415 nm ratio (WAC)", COMMON),
          ("crust_thickness_km", "Crustal thickness (GRAIL)", COMMON),
          ("relief_km", "Surface roughness (LOLA)", COMMON),
          ("plagioclase_wt", "Plagioclase (Kaguya)*", PAPER),
          ("dist_imbrium_km", "Distance to Imbrium basin", PAPER),
          ("basin_ejecta_log10", "Basin ejecta index", PAPER)]
ALL7 = [c for c, _, _ in INPUTS]
SET_COLOR = {COMMON: "#2a78d6", PAPER: "#1baf7a", COMBO: "#52514e"}


def fit50(train, test, feats):
    """Average of N_RUNS Random Forests (seeds 0..N_RUNS-1). Uncertainty = spread of all
    N_RUNS x 200 trees (running sums, so the tree predictions are never all held at once)."""
    X, y = train[feats].to_numpy(), train.thorium_ppm.to_numpy()
    Xt = test[feats].to_numpy()
    s1, s2, n = np.zeros(len(test)), np.zeros(len(test)), 0
    for seed in range(N_RUNS):
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=50, max_features=1 / 3,
                                  random_state=seed, n_jobs=-1).fit(X, y)
        for t in m.estimators_:
            p = t.predict(Xt)
            s1 += p
            s2 += p * p
            n += 1
    mean = s1 / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 0))


def _foot(fig, text, lat_lim):
    gray = (f"Gray = outside study area (|lat| > {lat_lim}°, or the 80–100° limb zone). 2°×2° regions."
            if lat_lim == 70 else
            "Gray = outside study area (|lat| > 50°: Kaguya maps stop at ±50°; or the 80–100° limb zone). "
            "2°×2° regions.")
    fig.text(0.5, 0.015, (text + "\n" if text else "") + gray, ha="center", va="bottom", fontsize=7.5, color="#444444")


def measured_vs_predicted(df, side, pred_col, how, fname, title, note="", lat_lim=70):
    """Measured | predicted thorium, same side, one shared color scale."""
    name, lon0 = SIDE[side]
    y, p = df.thorium_ppm.to_numpy(), df[pred_col].to_numpy()
    s = ne.scores(y, p)
    norm = Normalize(0, np.nanpercentile(np.r_[y, p], 99.5))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.6))
    fig.subplots_adjust(top=0.82, bottom=0.24, wspace=0.05)
    m = lt.draw_hemisphere(axes[0], df, "thorium_ppm", lon0, "cividis", norm, f"{name} — Measured\n(Lunar Prospector)")
    lt.draw_hemisphere(axes[1], df, pred_col, lon0, "cividis", norm, f"{name} — Predicted\n({how})")
    cax = fig.add_axes([0.2, 0.15, 0.6, 0.025])
    fig.colorbar(m, cax=cax, orientation="horizontal").set_label("Thorium (ppm), same scale for both maps", fontsize=9)
    fig.suptitle(title, fontsize=13, y=0.975)
    fig.text(0.5, 0.905, f"Error: RMSE {s['RMSE_ppm']:.2f} ppm  ·  mean % error {s['MAPE_pct']:.0f}%  ·  "
             f"bias {s['Bias_ppm']:+.2f} ppm", ha="center", fontsize=10, color=INK)
    _foot(fig, note, lat_lim)
    ne.save(fig, fname)


def uncertainty_vs_error(df, side, pred_col, unc_col, how, fname, title, note="", lat_lim=70):
    """Uncertainty | actual error, same side, each with its own color scale."""
    name, lon0 = SIDE[side]
    df = df.assign(_err=np.abs(df[pred_col] - df.thorium_ppm))
    rho = df[unc_col].corr(df._err, method="spearman")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.6))
    fig.subplots_adjust(top=0.82, bottom=0.24, wspace=0.05)
    panels = [(unc_col, f"{name} — Uncertainty\n(spread of {'all 10,000' if '50 Random' in how else 'the 200'} trees)", "Uncertainty (ppm)"),
              ("_err", f"{name} — Actual error\n|predicted − measured|", "Actual error (ppm)")]
    for i, (ax, (c, t, lab)) in enumerate(zip(axes, panels)):
        norm = Normalize(0, np.nanpercentile(df[c], 99))
        m = lt.draw_hemisphere(ax, df, c, lon0, "Purples", norm, t)
        cax = fig.add_axes([0.085 + i * 0.475, 0.15, CBAR_W, 0.025])
        fig.colorbar(m, cax=cax, orientation="horizontal").set_label(lab, fontsize=9)
    fig.suptitle(title, fontsize=13, y=0.975)
    fig.text(0.5, 0.905, f"{how}  ·  each map has its own scale  ·  "
             f"rank correlation between uncertainty and error: {rho:.2f}", ha="center", fontsize=10, color=INK)
    _foot(fig, note, lat_lim)
    ne.save(fig, fname)


def map_pair(df, side, pred, unc, how, prefix, title, note="", lat_lim=70):
    d = df.assign(_p=pred, _u=unc)
    measured_vs_predicted(d, side, "_p", how, f"{prefix}_measured_vs_predicted.png", title, note, lat_lim)
    uncertainty_vs_error(d, side, "_p", "_u", how, f"{prefix}_uncertainty_vs_error.png", title, note, lat_lim)


def cv_pred_unc(df, side, feats):
    """Fair test: each region's prediction while its block was held out (mean of 10 repeats)."""
    res = ne.cv_heldout(df, side, feats, ne.REPEATS_MAIN, with_unc=True)
    return np.mean([p for p, _ in res], axis=0), np.mean([u for _, u in res], axis=0)


# ----------------------------------------------------------------------------
# Bar charts
# ----------------------------------------------------------------------------
def one_input_chart(rows, test, fname, title, baseline_text, how_judged, foot=None):
    """Change in thorium error when ONE input is added to the original 3 (plus all of them together).
    rows: list of (label, group, d_RMSE, d_MAPE). Two panels: ppm and % points."""
    order, last = [], None
    for lab, g, dr, dm in rows:
        if g != last:
            order.append(("header", g, np.nan, np.nan))
            last = g
        order.append(("row", lab, dr, dm, g))
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.42 * len(order) + 1.8), sharey=True)
    fig.subplots_adjust(wspace=0.06, top=0.86, bottom=0.13)
    for ax, (k, lab, fmt) in zip(axes, [(2, "Change in typical error, RMSE (ppm)", "{:+.2f}"),
                                        (3, "Change in mean % error (percentage points)", "{:+.1f}")]):
        vals = np.array([o[k] for o in order], dtype=float)
        span = np.nanmax(np.abs(vals)) * 1.35
        for yi, o in zip(y, order):
            if o[0] == "header":
                continue
            v = o[k]
            ax.barh(yi, v, height=0.62, color=SET_COLOR[o[4]], zorder=2)
            ax.text(v + (span * 0.025 if v >= 0 else -span * 0.025), yi, fmt.format(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color=SUB)
        ax.axvline(0, color=INK, lw=0.9, zorder=3)
        ax.axvspan(-span, 0, color="#1baf7a", alpha=0.05, zorder=0)
        ax.text(-span * 0.97, -1.15, "← error goes DOWN (better)", fontsize=8, color=INK, va="center")
        ax.text(span * 0.97, -1.15, "error goes UP (worse) →", fontsize=8, color=INK, va="center", ha="right")
        ax.set_xlim(-span, span)
        ax.set_xlabel(lab, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ne.style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([o[1] if o[0] == "header" else "   " + o[1] for o in order], fontsize=9)
    for tl, o in zip(axes[0].get_yticklabels(), order):
        if o[0] == "header":
            tl.set_fontweight("bold")
            tl.set_color(INK)
    axes[0].set_ylim(len(order) - 0.5, -1.7)
    fig.suptitle(title, fontsize=13, y=0.985)
    fig.text(0.5, 0.925, baseline_text, ha="center", fontsize=9.5, color=INK)
    fig.text(0.5, 0.0, f"Each bar = original 3 inputs (elevation, slope, 643 nm reflectance) + the input(s) named, "
             f"minus the original 3 alone. {how_judged}\n" + (foot or "* Kaguya maps cover only ±50° latitude, so "
             "these rows are compared with the original 3 inputs refit on the same ±50° area."),
             ha="center", va="top", fontsize=7.5, color=SUB)
    ne.save(fig, fname)


def direction_scatter(df, side, pred, train_max, how, fname, title, color):
    """Predicted vs measured for ONE side."""
    y = df.thorium_ppm.to_numpy()
    s = ne.scores(y, pred)
    lim = np.nanpercentile(np.r_[y, pred], 99.8) * 1.05
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--", zorder=1, label="perfect prediction")
    ax.scatter(y, pred, s=6, color=color, alpha=0.35, edgecolor="none", zorder=2, rasterized=True)
    if train_max < lim:
        ax.axhline(train_max, color=INK, lw=1, zorder=3)
        ax.text(lim * 0.98, train_max + lim * 0.015, f"highest thorium in training data ({train_max:.1f} ppm)",
                ha="right", va="bottom", fontsize=8, color=INK)
    ax.text(0.03, 0.97, f"RMSE {s['RMSE_ppm']:.2f} ppm\nmean % error {s['MAPE_pct']:.0f}%\n"
            f"bias {s['Bias_ppm']:+.2f} ppm", transform=ax.transAxes, va="top", fontsize=9, color=INK,
            bbox=dict(facecolor="white", edgecolor=GRID, pad=4))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel(f"Measured {SIDE[side][0].lower()} thorium (ppm)")
    ax.set_ylabel(f"Predicted {SIDE[side][0].lower()} thorium (ppm)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ne.style(ax)
    ax.set_title(f"{title}\n({how})", fontsize=10.5, fontweight="bold")
    ne.save(fig, fname)


def summary_chart(tab, override):
    """RMSE and % error for the four headline tests (one measure per panel)."""
    t = tab.set_index("Test")
    for k, v in override.items():
        for m, x in v.items():
            t.loc[k, m] = x
    rows = [("FARSIDE predicted\n(trained on nearside)", t.loc["Nearside -> farside"], "near"),
            ("FARSIDE fair test\n(trained on rest of farside)", t.loc["Farside fair test (train & test on farside)"], "far"),
            ("NEARSIDE predicted\n(trained on farside)", t.loc["Farside -> nearside"], "far"),
            ("NEARSIDE fair test\n(trained on rest of nearside)",
             t.loc["Nearside fair test (train & test on nearside)"], "near")]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    y = np.arange(len(rows))
    for ax, (m, lab) in zip(axes, [("RMSE_ppm", "Typical error, RMSE (ppm)"), ("MAPE_pct", "Mean % error")]):
        v = [r[1][m] for r in rows]
        ax.barh(y, v, height=0.6, color=[ne.DIR_COL[r[2]] for r in rows], zorder=2)
        for yi, vi in zip(y, v):
            ax.text(vi + max(v) * 0.02, yi, f"{vi:.2f} ppm" if m == "RMSE_ppm" else f"{vi:.0f}%",
                    va="center", fontsize=9)
        ax.set_xlim(0, max(v) * 1.25)
        ax.set_xlabel(lab + "  (lower is better)", fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ne.style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=9)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=ne.DIR_COL["near"], label="Model trained on nearside data"),
                        Patch(color=ne.DIR_COL["far"], label="Model trained on farside data")],
               loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Thorium error for each test, in ppm and in % (original 3 inputs)", fontsize=12, y=1.0)
    ne.save(fig, "A9_error_summary_ppm_and_percent.png")


def input_maps(near, far):
    """What the paper's layers look like (inputs, not predictions), one figure per side."""
    for c, t, cm in [("feo_wt", "Iron, FeO (wt%), Kaguya", "Oranges"),
                     ("ratio_321_415", "Titanium proxy, 321/415 nm ratio, WAC", "Oranges"),
                     ("crust_thickness_km", "Crustal thickness (km), GRAIL", "YlGnBu_r"),
                     ("relief_km", "Surface roughness, LOLA relief (km)", "Greys"),
                     ("plagioclase_wt", "Plagioclase (fraction), Kaguya", "Blues"),
                     ("dist_imbrium_km", "Distance to Imbrium basin (km)", "Greens_r"),
                     ("basin_ejecta_log10", "Basin ejecta index (log)", "Greens")]:
        v = pd.concat([near[c], far[c]]).dropna()
        nm = Normalize(np.percentile(v, 1), np.percentile(v, 99))
        lt.map_figure([(near, c, 0, cm, nm, "NEARSIDE", t), (far, c, 180, cm, nm, "FARSIDE", t)],
                      f"new_experiments/B0_input_{c}.png", f"Input layer (not thorium): {t}", t)


# ----------------------------------------------------------------------------
def main():
    near, far = ne.load_data()
    yn, yf = near.thorium_ppm.to_numpy(), far.thorium_ppm.to_numpy()
    BASE = ne.BASE
    tab = pd.read_csv(OUT / "A_direction_comparison.csv")
    abl = pd.read_csv(OUT / "B_one_input_at_a_time.csv").set_index("Input added")
    sub = lambda d: d[d.lat.abs() < ne.KAGUYA_LAT].reset_index(drop=True)
    near50, far50 = sub(near), sub(far)
    runs = f"average of {N_RUNS} Random Forest runs"

    # ---- A. Baseline (original 3 inputs), both directions, 50 runs averaged
    print("A. baseline")
    pf, uf = fit50(near, far, BASE)
    map_pair(far, "far", pf, uf, f"trained on NEARSIDE, {runs}", "A1_baseline_farside_from_nearside",
             "Baseline: train on the nearside, predict the farside (original 3 inputs)",
             f"Mean baseline (every farside region = nearside average, {yn.mean():.2f} ppm): "
             f"RMSE {ne.scores(yf, np.full(len(yf), yn.mean()))['RMSE_ppm']:.2f} ppm, "
             f"{ne.scores(yf, np.full(len(yf), yn.mean()))['MAPE_pct']:.0f}% error.")
    direction_scatter(far, "far", pf, yn.max(), f"trained on nearside, {runs}",
                      "A5_scatter_farside_from_nearside.png", "FARSIDE: predicted vs. measured", ne.DIR_COL["near"])
    pn, un = fit50(far, near, BASE)
    map_pair(near, "near", pn, un, f"trained on FARSIDE, {runs}", "A2_reverse_nearside_from_farside",
             "Reverse: train on the farside, predict the nearside (original 3 inputs)",
             f"Farside thorium never exceeds {yf.max():.1f} ppm, so the model cannot predict higher values.")
    direction_scatter(near, "near", pn, yf.max(), f"trained on farside, {runs}",
                      "A6_scatter_nearside_from_farside.png", "NEARSIDE: predicted vs. measured", ne.DIR_COL["far"])
    p, u = cv_pred_unc(far, "far", BASE)
    map_pair(far, "far", p, u, "each region predicted while held out", "A3_farside_fair_test",
             "Farside-only fair test: predict each farside piece from the rest of the farside",
             "40° blocks, 150 km gap, 5 folds × 10 repeats (average of the 10 held-out predictions).")
    p, u = cv_pred_unc(near, "near", BASE)
    map_pair(near, "near", p, u, "each region predicted while held out", "A4_nearside_fair_test",
             "Nearside-only fair test: predict each nearside piece from the rest of the nearside",
             "40° blocks, 150 km gap, 5 folds × 10 repeats (average of the 10 held-out predictions).")
    summary_chart(tab, {"Nearside -> farside": ne.scores(yf, pf), "Farside -> nearside": ne.scores(yn, pn)})

    # ---- B. The 7 inputs: one at a time, then all together
    print("B. inputs")
    together = ne.evaluate(near50, far50, BASE + ALL7, ne.REPEATS_ABL)
    b50 = abl[abl.Area == "|lat|<50"].iloc[0]
    pd.DataFrame([{"Input set": "original 3 + all 7 (|lat|<50)", **together}]).to_csv(
        OUT / "B_all_7_inputs_together.csv", index=False, float_format="%.4f")
    b70 = abl[abl.Area == "|lat|<70"].iloc[0]
    for test, fname, title, judged in [
            ("N2F", "B1_add_inputs_farside_from_nearside.png",
             "Adding inputs: farside thorium error (train nearside → predict farside)",
             "Scored on the farside, which the model never saw."),
            ("F2N", "B2_add_inputs_nearside_from_farside.png",
             "Adding inputs: nearside thorium error (train farside → predict nearside)",
             "Scored on the nearside, which the model never saw."),
            ("NearCV", "B3_add_inputs_nearside_fair_test.png",
             "Adding inputs: nearside fair-test thorium error",
             "Scored on nearside blocks held out in turn (40° blocks, 150 km gap, 5 folds × 5 repeats).")]:
        rows = [(lab, g, abl.loc[c, f"d_{test}_RMSE_ppm"], abl.loc[c, f"d_{test}_MAPE_pct"]) for c, lab, g in INPUTS]
        rows.append(("All 7 together*", COMBO, together[f"{test}_RMSE_ppm"] - b50[f"{test}_RMSE_ppm"],
                     together[f"{test}_MAPE_pct"] - b50[f"{test}_MAPE_pct"]))
        one_input_chart(rows, test, fname, title,
                        f"Original 3 inputs alone: RMSE {b70[f'{test}_RMSE_ppm']:.2f} ppm, "
                        f"mean % error {b70[f'{test}_MAPE_pct']:.0f}%", judged)
    input_maps(near, far)

    # ---- C. Maps with all 7 inputs, and with the biggest single improvement
    print("C. maps")
    note = "Original 3 inputs + " + ", ".join(lab.rstrip("*") for _, lab, _ in INPUTS) + "."
    p, u = fit50(near50, far50, BASE + ALL7)
    map_pair(far50, "far", p, u, f"trained on NEARSIDE, {runs}", "C1_farside_all_7_inputs",
             "Farside predicted with all 7 added inputs", note, lat_lim=50)
    far50[["lat", "lon", "thorium_ppm"]].assign(pred_all7=p, unc_all7=u).rename(
        columns={"thorium_ppm": "measured_ppm"}).to_csv(OUT / "C1_farside_all_7_predictions.csv", index=False,
                                                        float_format="%.4f")
    p, u = fit50(far50, near50, BASE + ALL7)
    map_pair(near50, "near", p, u, f"trained on FARSIDE, {runs}", "C2_nearside_all_7_inputs",
             "Nearside predicted with all 7 added inputs", note, lat_lim=50)
    p, u = fit50(near, far, BASE + ["dist_imbrium_km"])
    map_pair(far, "far", p, u, f"trained on NEARSIDE, {runs}", "C3_farside_with_dist_imbrium",
             "Farside predicted with the original 3 inputs + Distance to Imbrium",
             "The biggest single improvement on the farside.")
    p, u = fit50(near50, far50, BASE + ["feo_wt"])
    map_pair(far50, "far", p, u, f"trained on NEARSIDE, {runs}", "C4_farside_with_feo",
             "Farside predicted with the original 3 inputs + Iron (FeO)",
             "FeO is one of two inputs that lower the error in every test.", lat_lim=50)


if __name__ == "__main__":
    main()
