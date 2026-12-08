"""
abstract_figures.py -- Figs. 1-4 of the LPSC 2027 abstract, final model, |lat| < 70 deg.

Final model ("new inputs") = original 3 inputs + distance to Imbrium, basin ejecta index, crustal thickness, FeO and
plagioclase, with FeO and plagioclase extended from +/-50 to +/-70 deg with Lemelin et al. (2022) polar maps
(polar_kaguya.py). OMAT is left out: the polar OMAT is on a different scale from the +/-50 map (seam check in
sensitivity_tests.py).

  Fig. 1  farside uncertainty (spread of all 10,000 trees) and absolute error, original 3 inputs.
  Fig. 2  farside measured | predicted, (a) 3 inputs and (b) with the new inputs, one shared color scale.
  Fig. 3  change in near->far RMSE when each new input is added alone, and all five together.
  Fig. 4  nearside measured | predicted from the farside with the new inputs.

Figures keep the layout of the earlier versions, without their small notes and with larger text.
Models are the same as sensitivity_tests.py (average of 50 Random Forest runs, seeds 0-49), so the scores match
output/sensitivity/sensitivity_scores.csv (|lat|<70 rows).

Run:  python abstract_figures.py           (~15 min; fits the models, writes CSVs and figures)
      python abstract_figures.py --replot  (seconds; redraws the figures from the saved CSVs)
Needs data/, data/derived/ and the Lemelin 2022 caches. Writes output/abstract/.
"""
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import lunar_thorium as lt
import new_experiments as ne
import new_experiment_figures as nf
import sensitivity_tests as st

OUT = lt.OUT / "abstract"
LAT = 70
FINAL = ne.BASE + st.NO_OMAT
LABELS = {"dist_imbrium_km": "Distance to Imbrium", "feo_wt": "FeO", "plagioclase_wt": "Plagioclase",
          "crust_thickness_km": "Crustal thickness", "basin_ejecta_log10": "Ejecta index"}
# Same layout as the earlier figures (two hemispheres per figure, bold panel titles, RMSE line, colorbar),
# without the small notes (footers, "centred on" labels, arrow notes) and with larger text.
TITLE, HEAD, LABEL, TICK = 16, 16, 15, 13


def globe(ax, df, col, lon0, cmap, norm, title):
    m = lt.draw_hemisphere(ax, df, col, lon0, cmap, norm, title)
    ax.texts[-1].remove()                       # drop the small "centred on ..." note
    ax.title.set_fontsize(TITLE)
    ax.set_ylim(-1.04, 1.06)
    return m


def cbar(fig, m, rect, label):
    cb = fig.colorbar(m, cax=fig.add_axes(rect), orientation="horizontal")
    cb.set_label(label, fontsize=LABEL)
    cb.ax.tick_params(labelsize=TICK)


def save(fig, fname):
    fig.savefig(OUT / fname, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"  saved abstract/{fname}")


def pair(df, a, b, lon0, cmap, norms, titles, labels, head, fname):
    """Two hemispheres side by side; one shared colorbar if len(labels) == 1, else one each."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 6.2))
    fig.subplots_adjust(top=0.82 if head else 0.88, bottom=0.2, wspace=0.05)
    ms = [globe(ax, df, c, lon0, cmap, n, t) for ax, c, n, t in zip(axes, (a, b), norms, titles)]
    if len(labels) == 1:
        cbar(fig, ms[0], [0.2, 0.12, 0.6, 0.03], labels[0])
    else:
        for i, (m, lab) in enumerate(zip(ms, labels)):
            cbar(fig, m, [0.12 + i * 0.47, 0.12, 0.34, 0.03], lab)
    if head:
        fig.text(0.5, 0.95, head, ha="center", fontsize=HEAD)
    save(fig, fname)


def fig1(far):
    d = far.assign(err=np.abs(far.pred_3_inputs - far.measured_ppm))
    pair(d, "unc_3_inputs", "err", 180, "Purples",
         [Normalize(0, np.nanpercentile(d.unc_3_inputs, 99)), Normalize(0, np.nanpercentile(d.err, 99))],
         ["FARSIDE: Uncertainty\n(spread across trees)", "FARSIDE: Actual error\n|predicted − measured|"],
         ["Uncertainty (ppm)", "Actual error (ppm)"], None, "fig1_farside_uncertainty_vs_error.png")


def fig2(far):
    y = far.measured_ppm.to_numpy()
    norm = Normalize(0, np.nanpercentile(far[["measured_ppm", "pred_3_inputs", "pred_new_inputs"]].to_numpy(), 99.5))
    for col, how, fname in [("pred_3_inputs", "original 3 inputs", "fig2a_farside_3_inputs.png"),
                            ("pred_new_inputs", "3 inputs + 5 new", "fig2b_farside_new_inputs.png")]:
        s = ne.scores(y, far[col].to_numpy())
        pair(far, "measured_ppm", col, 180, "cividis", [norm, norm],
             ["FARSIDE: Measured\n(Lunar Prospector)", f"FARSIDE: Predicted\n(trained on NEARSIDE, {how})"],
             ["Thorium (ppm), same scale in Fig. 2a and 2b"],
             f"RMSE {s['RMSE_ppm']:.2f} ppm  ·  mean % error {s['MAPE_pct']:.0f}%", fname)


def fig3(t, base_rmse):
    """Change in near->far error when each new input is added alone, then all five (ppm and % points)."""
    order, last = [], None
    for _, r in t.iterrows():
        if r.group != last:
            order.append(("header", r.group))
            last = r.group
        order.append(("row", r.input, r.d_RMSE_ppm, r.d_MAPE_pct, r.group))
    y = np.arange(len(order))
    color = {"One input added": "#1baf7a", "Combined": "#52514e"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.5 * len(order) + 1.2), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for ax, (k, lab, fmt) in zip(axes, [(2, "Change in RMSE (ppm)", "{:+.2f}"),
                                        (3, "Change in mean % error (points)", "{:+.1f}")]):
        vals = np.array([o[k] for o in order if o[0] == "row"])
        span = np.abs(vals).max() * 1.6
        for yi, o in zip(y, order):
            if o[0] == "header":
                continue
            v = o[k]
            ax.barh(yi, v, height=0.62, color=color[o[4]], zorder=2)
            ax.text(v + (span * 0.03 if v >= 0 else -span * 0.03), yi, fmt.format(v).replace("-", "−"),
                    va="center", ha="left" if v >= 0 else "right", fontsize=TICK)
        ax.axvline(0, color="black", lw=0.9, zorder=3)
        ax.set_xlim(-span, span)
        ax.set_xlabel(lab, fontsize=LABEL)
        ax.tick_params(axis="x", labelsize=TICK)
        ax.grid(axis="x", color="#dddddd", lw=0.5, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([o[1] if o[0] == "header" else "  " + o[1] for o in order], fontsize=LABEL)
    for tl, o in zip(axes[0].get_yticklabels(), order):
        if o[0] == "header":
            tl.set_fontweight("bold")
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(len(order) - 0.5, -0.6)
    save(fig, "fig3_new_inputs_farside.png")


def fig4(near):
    s = ne.scores(near.measured_ppm.to_numpy(), near.pred_new_inputs.to_numpy())
    norm = Normalize(0, np.nanpercentile(near[["measured_ppm", "pred_new_inputs"]].to_numpy(), 99.5))
    pair(near, "measured_ppm", "pred_new_inputs", 0, "cividis", [norm, norm],
         ["NEARSIDE: Measured\n(Lunar Prospector)", "NEARSIDE: Predicted\n(trained on FARSIDE, 3 + 5 new)"],
         ["Thorium (ppm)"], f"RMSE {s['RMSE_ppm']:.2f} ppm  ·  mean % error {s['MAPE_pct']:.0f}%",
         "fig4_nearside_from_farside.png")


def fit_all():
    near, far = st.tables()[LAT]
    yf, yn = far.thorium_ppm.to_numpy(), near.thorium_ppm.to_numpy()
    p3, u3 = nf.fit50(near, far, ne.BASE)
    pg, _ = nf.fit50(near, far, FINAL)
    pd.DataFrame({"lat": far.lat, "lon": far.lon, "measured_ppm": yf, "pred_3_inputs": p3, "unc_3_inputs": u3,
                  "pred_new_inputs": pg}).to_csv(OUT / "fig2_farside_predictions.csv", index=False,
                                                 float_format="%.4f")
    s3, sg = ne.scores(yf, p3), ne.scores(yf, pg)
    rows = []
    for c in st.NO_OMAT:
        s = ne.scores(yf, nf.fit50(near, far, ne.BASE + [c])[0])
        rows.append((LABELS[c], "One input added", s["RMSE_ppm"] - s3["RMSE_ppm"], s["MAPE_pct"] - s3["MAPE_pct"]))
        print(f"  + {c:20s} RMSE {s['RMSE_ppm']:.3f}  MAPE {s['MAPE_pct']:.1f}")
    rows.sort(key=lambda r: r[2])
    rows.append(("All 5 together", "Combined", sg["RMSE_ppm"] - s3["RMSE_ppm"], sg["MAPE_pct"] - s3["MAPE_pct"]))
    pd.DataFrame(rows, columns=["input", "group", "d_RMSE_ppm", "d_MAPE_pct"]).to_csv(
        OUT / "fig3_one_input_at_a_time.csv", index=False, float_format="%.4f")
    pr, _ = nf.fit50(far, near, FINAL)
    pd.DataFrame({"lat": near.lat, "lon": near.lon, "measured_ppm": yn, "pred_new_inputs": pr}).to_csv(
        OUT / "fig4_nearside_predictions.csv", index=False, float_format="%.4f")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--replot" not in sys.argv:
        fit_all()
    far = pd.read_csv(OUT / "fig2_farside_predictions.csv")
    near = pd.read_csv(OUT / "fig4_nearside_predictions.csv")
    t = pd.read_csv(OUT / "fig3_one_input_at_a_time.csv")
    y = far.measured_ppm.to_numpy()
    for name, col in (("3 inputs", "pred_3_inputs"), ("new inputs", "pred_new_inputs")):
        s = ne.scores(y, far[col].to_numpy())
        print(f"  near->far {name}: RMSE {s['RMSE_ppm']:.4f}, MAPE {s['MAPE_pct']:.2f}")
    print(f"  far->near new inputs: RMSE "
          f"{ne.scores(near.measured_ppm.to_numpy(), near.pred_new_inputs.to_numpy())['RMSE_ppm']:.4f}")
    print(f"  near->far 3 inputs, Spearman rho(unc, |err|): "
          f"{st.rho(far.unc_3_inputs, np.abs(far.pred_3_inputs - y)):.3f}")
    print(f"  nearside regions above the farside maximum ({y.max():.2f} ppm): "
          f"{(near.measured_ppm > y.max()).mean() * 100:.1f}%")
    fig1(far)
    fig2(far)
    fig3(t, ne.scores(y, far.pred_3_inputs.to_numpy())["RMSE_ppm"])
    fig4(near)


if __name__ == "__main__":
    main()
