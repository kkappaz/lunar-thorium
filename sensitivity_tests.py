"""
sensitivity_tests.py -- sensitivity checks on the result with the added (geology) inputs.

  imbrium   Remove distance to Imbrium, keep the other five geology inputs: how much of the gain remains?
  coverage  Extend FeO and plagioclase from +/-50 to the +/-70 study area with Lemelin et al. (2022)
            (polar_kaguya.py) and refit. Their polar OMAT is on a different scale from the +/-50 map
            (seam check), so OMAT is left out of the coverage comparison; the same no-OMAT input set is
            also scored on +/-50 so the two areas compare like with like.
  unc       Is the weaker uncertainty-error link (rho 0.47 -> 0.18) caused by the geology inputs or by the
            smaller +/-50 area? Spearman rho for every run, and for the +/-70 runs split into |lat|<50 and
            50-70 deg regions.

Model and scoring exactly as nagihara_inputs.py: cross-hemisphere = average of 50 Random Forest runs
(new_experiment_figures.fit50); within-hemisphere = 40 deg blocks, 150 km gap, 5 folds x 10 repeats.
Farside thorium is used only to score the near->far predictions (and as training data for far->near).

Run:  python polar_kaguya.py      (once; seam check, caches data/derived/lemelin2022_*.npy)
      python qiu_feo.py           (once; Qiu et al. 2025 FeO, second FeO source for 48-70 deg)
      python sensitivity_tests.py (~20 min)
Writes output/sensitivity/sensitivity_scores.csv, seam_check.csv, feo_cross_check.csv, run_log.txt and two farside maps.
"""
import sys
import time

import numpy as np
import pandas as pd

import lunar_thorium as lt
import new_experiments as ne
import new_experiment_figures as nf
import polar_kaguya as pk
import qiu_feo as qf
from nagihara_inputs import NAGIHARA

OUT = lt.OUT / "sensitivity"
GEO = NAGIHARA                                            # the six geology inputs
NO_IMB = [c for c in GEO if c != "dist_imbrium_km"]
NO_OMAT = [c for c in GEO if c != "omat"]
NO_OMAT_IMB = [c for c in NO_OMAT if c != "dist_imbrium_km"]

RUNS = [  # (label, area, inputs)
    ("3 inputs", 50, ne.BASE),
    ("3 + 6 geology", 50, ne.BASE + GEO),
    ("3 + 6 geology - Imbrium", 50, ne.BASE + NO_IMB),
    ("3 + 6 geology - OMAT", 50, ne.BASE + NO_OMAT),
    ("3 + 6 geology - OMAT - Imbrium", 50, ne.BASE + NO_OMAT_IMB),
    ("3 inputs", 70, ne.BASE),
    ("3 + 6 geology - OMAT", 70, ne.BASE + NO_OMAT),
    ("3 + 6 geology - OMAT - Imbrium", 70, ne.BASE + NO_OMAT_IMB),
    ("3 + 6 geology - OMAT, Qiu FeO", 70, ne.BASE + ["feo_wt_qiu" if c == "feo_wt" else c for c in NO_OMAT]),
]


def rho(u, e):
    return pd.Series(u).corr(pd.Series(e), method="spearman")


def feo_cross_check():
    """Qiu et al. (2025) CNN FeO (sampled) vs Lemelin et al. (2022) polar FeO, 50-70 deg, and vs MI at 48-50."""
    lat = np.repeat(lt.regional_grid()[0], pk.NLON)
    q, lem = qf.qiu_feo(), pk.polar("feo_wt")
    mi = pk.ef.cached("kaguya_FeOWeightPercent", None)
    rows = []
    for name, m, ref in [("50-70N vs Lemelin 2022", (lat > 50) & (lat < 70), lem),
                         ("50-70S vs Lemelin 2022", (lat < -50) & (lat > -70), lem),
                         ("48-50N/S vs MI (+/-50 map)", (np.abs(lat) > 48) & (np.abs(lat) < 50), mi)]:
        ok = m & np.isfinite(q) & np.isfinite(ref)
        rows.append({"comparison": name, "n_regions": int(ok.sum()), "r": np.corrcoef(q[ok], ref[ok])[0, 1],
                     "mean_qiu": q[ok].mean(), "mean_other": ref[ok].mean(), "mean_diff_qiu_minus_other":
                     (q[ok] - ref[ok]).mean()})
    return pd.DataFrame(rows)


def tables():
    near, far = ne.load_data()
    lat = np.repeat(lt.regional_grid()[0], pk.NLON)
    qiu = np.where(np.abs(lat) < 50, pk.merged("feo_wt"), qf.qiu_feo())   # MI below 50, Qiu 50-70
    for col, v in (("feo_wt", pk.merged("feo_wt")), ("plagioclase_wt", pk.merged("plagioclase_wt")),
                   ("feo_wt_qiu", qiu)):
        m = pd.Series(v, index=pd.MultiIndex.from_arrays([lat, np.tile(lt.regional_grid()[1], pk.NLAT)]))
        for d in (near, far):
            d[col] = m.reindex(pd.MultiIndex.from_arrays([d.lat, d.lon])).to_numpy()
    out = {}
    for area in (50, 70):
        sub = lambda d: d[d.lat.abs() < area].reset_index(drop=True)
        out[area] = (sub(near), sub(far))
    return out


def run_one(near, far, feats, area, label):
    r = {"Area": f"|lat|<{area}", "Inputs": label}
    for d, name in ((near, "near"), (far, "far")):
        miss = d[feats].isna().any(axis=1)
        assert not miss.any(), f"{label} |lat|<{area}: {miss.sum()} {name}side regions missing inputs"
    yf, yn = far.thorium_ppm.to_numpy(), near.thorium_ppm.to_numpy()
    p, u = nf.fit50(near, far, feats)
    r.update({f"N2F_{k}": v for k, v in ne.scores(yf, p).items()})
    e = np.abs(p - yf)
    r["N2F_rho"] = rho(u, e)
    if area == 70:
        lo = far.lat.abs().to_numpy() < 50
        r["N2F_rho_lat_lt50"], r["N2F_rho_lat_50_70"] = rho(u[lo], e[lo]), rho(u[~lo], e[~lo])
        r["N2F_RMSE_lat_lt50"] = float(np.sqrt(np.mean((p[lo] - yf[lo]) ** 2)))
        r["N2F_RMSE_lat_50_70"] = float(np.sqrt(np.mean((p[~lo] - yf[~lo]) ** 2)))
    if area == 70 and label == "3 + 6 geology - OMAT":
        nf.map_pair(far, "far", p, u, f"trained on NEARSIDE, average of {nf.N_RUNS} Random Forest runs",
                    "../sensitivity/farside_70deg_geology_no_omat",
                    "Nearside → farside, ±70° with FeO and plagioclase extended (Lemelin et al. 2022)",
                    "Inputs: elevation, slope, 643 nm + distance to Imbrium, ejecta index, crustal thickness, "
                    "FeO, plagioclase (no OMAT).")
    p2, u2 = nf.fit50(far, near, feats)
    r.update({f"F2N_{k}": v for k, v in ne.scores(yn, p2).items()})
    r["F2N_rho"] = rho(u2, np.abs(p2 - yn))
    r.update({f"NearCV_{k}": v for k, v in ne.cv_scores(near, ne.cv_heldout(near, "near", feats,
                                                                              ne.REPEATS_MAIN)).items()})
    r.update({f"FarCV_{k}": v for k, v in ne.cv_scores(far, ne.cv_heldout(far, "far", feats,
                                                                            ne.REPEATS_MAIN)).items()})
    return r


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    seam = pd.DataFrame(pk.check_seam())
    seam.to_csv(OUT / "seam_check.csv", index=False, float_format="%.4f")
    print("Seam check, Lemelin 2022 polar (50-52 deg) vs MI (48-50 deg):")
    print(seam.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    feo_cross_check().to_csv(OUT / "feo_cross_check.csv", index=False, float_format="%.4f")
    print(pd.read_csv(OUT / "feo_cross_check.csv").to_string(index=False))
    data = tables()
    for a, (n, f) in data.items():
        print(f"|lat|<{a}: nearside {len(n)}, farside {len(f)} regions")
    rows = []
    for label, area, feats in RUNS:
        print(f"  {label:32s} |lat|<{area} ...", flush=True)
        rows.append(run_one(*data[area], feats, area, label))
        pd.DataFrame(rows).to_csv(OUT / "sensitivity_scores.csv", index=False, float_format="%.4f")
    t = pd.DataFrame(rows)
    show = ["Area", "Inputs", "N2F_RMSE_ppm", "N2F_MAPE_pct", "N2F_rho", "F2N_RMSE_ppm", "F2N_MAPE_pct",
            "NearCV_RMSE_ppm", "NearCV_MAPE_pct", "FarCV_RMSE_ppm", "FarCV_MAPE_pct"]
    print(t[show].to_string(index=False, float_format=lambda v: f"{v:6.2f}"))
    print(t[t.Area == "|lat|<70"][["Inputs", "N2F_rho_lat_lt50", "N2F_rho_lat_50_70", "N2F_RMSE_lat_lt50",
                                   "N2F_RMSE_lat_50_70"]].to_string(index=False, float_format=lambda v: f"{v:6.2f}"))
    print(f"Done in {(time.time() - t0) / 60:.1f} min.")


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for s in self.s:
            s.write(x)

    def flush(self):
        for s in self.s:
            s.flush()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run_log.txt", "w") as log:
        sys.stdout = Tee(sys.__stdout__, log)
        try:
            main()
        finally:
            sys.stdout = sys.__stdout__
