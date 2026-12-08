"""
nagihara_inputs.py -- thorium predicted with the inputs Nagihara (2025, PSJ 6:30) identifies as
controlling surface thorium, in both directions (nearside -> farside, farside -> nearside).

Nagihara's controls -> our inputs:
  large (>=400 km) mare basins and their ejecta, esp. Imbrium -> distance to Imbrium, basin ejecta index
  thinned crust under basins                                  -> crustal thickness (GRAIL)
  mare volcanism (Th-bearing basalt)                          -> FeO (Kaguya)
  Th-free anorthosite crust                                   -> plagioclase (Kaguya)
  dilution by impact gardening over time                      -> maturity, OMAT (Kaguya)
Kaguya maps stop at +/-50 deg, so everything here (and the baseline it is compared with) uses |lat|<50.
Maps: average of 50 Random Forest runs; same standard as new_experiment_figures.py.
"""
import numpy as np
import pandas as pd

import new_experiments as ne
import new_experiment_figures as nf

NAGIHARA = ["crust_thickness_km", "feo_wt", "plagioclase_wt", "omat", "dist_imbrium_km", "basin_ejecta_log10"]
NAMES = "crustal thickness, FeO, plagioclase, maturity (OMAT), distance to Imbrium, basin ejecta index"


LABELS = {"dist_imbrium_km": "Distance to Imbrium basin", "feo_wt": "Iron, FeO (Kaguya)*",
          "plagioclase_wt": "Plagioclase (Kaguya)*", "omat": "Maturity, OMAT (Kaguya)*",
          "crust_thickness_km": "Crustal thickness (GRAIL)", "basin_ejecta_log10": "Basin ejecta index"}


def spearman(unc, err):
    """Spearman rank correlation of tree-spread uncertainty with |error| (same as the map figures)."""
    return pd.Series(unc).corr(pd.Series(err), method="spearman")


def chart(t):
    """Each Nagihara input added alone (from B_one_input_at_a_time.csv), then all 6 together."""
    abl = pd.read_csv(ne.OUT / "B_one_input_at_a_time.csv").set_index("Input added")
    base70 = abl[abl.Area == "|lat|<70"].iloc[0]
    for test, fname, title, judged in [
            ("N2F", "B4_nagihara_inputs_farside_from_nearside.png",
             "Nagihara's inputs: farside thorium error (train nearside → predict farside)",
             "Scored on the farside, which the model never saw."),
            ("F2N", "B5_nagihara_inputs_nearside_from_farside.png",
             "Nagihara's inputs: nearside thorium error (train farside → predict nearside)",
             "Scored on the nearside, which the model never saw.")]:
        rows = sorted([(LABELS[c], "One input added", abl.loc[c, f"d_{test}_RMSE_ppm"], abl.loc[c, f"d_{test}_MAPE_pct"])
                       for c in NAGIHARA], key=lambda r: r[2])
        rows.append(("All 6 together*", "Combined", t[f"{test}_RMSE_ppm"][1] - t[f"{test}_RMSE_ppm"][0],
                     t[f"{test}_MAPE_pct"][1] - t[f"{test}_MAPE_pct"][0]))
        nf.SET_COLOR["One input added"] = "#1baf7a"
        nf.one_input_chart(rows, test, fname, title,
                           f"Original 3 inputs alone: RMSE {base70[f'{test}_RMSE_ppm']:.2f} ppm, "
                           f"mean % error {base70[f'{test}_MAPE_pct']:.0f}%", judged)


def main():
    near, far = ne.load_data()
    sub = lambda d: d[d.lat.abs() < ne.KAGUYA_LAT].reset_index(drop=True)
    near, far = sub(near), sub(far)
    rows = []
    for label, feats in [("Original 3 inputs", ne.BASE), ("Original 3 + Nagihara inputs", ne.BASE + NAGIHARA)]:
        r = {"Inputs": label}
        p, u = nf.fit50(near, far, feats)
        r.update({f"N2F_{k}": v for k, v in ne.scores(far.thorium_ppm.to_numpy(), p).items()})
        r["N2F_unc_vs_err_rho"] = spearman(u, np.abs(p - far.thorium_ppm.to_numpy()))
        tag = "baseline" if feats is ne.BASE else "nagihara"
        nf.map_pair(far, "far", p, u, f"trained on NEARSIDE, average of {nf.N_RUNS} Random Forest runs",
                    f"N1_farside_from_nearside_{tag}",
                    f"Nearside → farside: {label[0].lower() + label[1:]}",
                    f"Inputs: elevation, slope, 643 nm reflectance" + (f" + {NAMES}." if tag == "nagihara" else "."),
                    lat_lim=50)
        p, u = nf.fit50(far, near, feats)
        r.update({f"F2N_{k}": v for k, v in ne.scores(near.thorium_ppm.to_numpy(), p).items()})
        r["F2N_unc_vs_err_rho"] = spearman(u, np.abs(p - near.thorium_ppm.to_numpy()))
        nf.map_pair(near, "near", p, u, f"trained on FARSIDE, average of {nf.N_RUNS} Random Forest runs",
                    f"N2_nearside_from_farside_{tag}",
                    f"Farside → nearside: {label[0].lower() + label[1:]}",
                    f"Inputs: elevation, slope, 643 nm reflectance" + (f" + {NAMES}." if tag == "nagihara" else "."),
                    lat_lim=50)
        r.update({f"NearCV_{k}": v for k, v in ne.cv_scores(near, ne.cv_heldout(near, "near", feats,
                                                                                  ne.REPEATS_MAIN)).items()})
        r.update({f"FarCV_{k}": v for k, v in ne.cv_scores(far, ne.cv_heldout(far, "far", feats,
                                                                                ne.REPEATS_MAIN)).items()})
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(ne.OUT / "N_nagihara_inputs_scores.csv", index=False, float_format="%.4f")
    chart(t)
    print(t[["Inputs"] + [f"{k}_{m}" for k in ("N2F", "F2N", "NearCV", "FarCV") for m in ("RMSE_ppm", "MAPE_pct")]
            + ["N2F_unc_vs_err_rho", "F2N_unc_vs_err_rho"]]
          .to_string(index=False, float_format=lambda v: f"{v:6.2f}"))


if __name__ == "__main__":
    main()
