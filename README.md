# Predicting lunar surface thorium with machine learning

Code and results for *Predicting Lunar Surface Thorium with Machine Learning: Cross-Hemisphere Transfer,
Geological Predictors, and Uncertainty* (K. Kappaz and C. R. Neal, University of Notre Dame; LPSC 2027
abstract, in preparation).

**Question.** Can a model trained only on the lunar near side predict far-side thorium, do inputs linked to how
thorium reached the surface (Nagihara, 2025) improve that prediction, and does the model's uncertainty identify
where its errors are largest?

## Key results

All values are for the |lat| < 70° study area on 2° × 2° regions. Cross-hemisphere results are the average of
50 Random Forest runs (seeds 0–49). Within-hemisphere results use spatial-block cross-validation (40° blocks,
150 km buffer, 5 folds × 10 repeats).

| Evaluation | Original 3 inputs: RMSE (ppm) / mean % error | With 5 new inputs: RMSE (ppm) / mean % error |
|---|---|---|
| Near side → far side | 0.86 / 53% | 0.54 / 38% |
| Far side → near side | 2.70 / 37% | 2.72 / 37% |
| Within near side | 2.01 / 47% | 1.51 / 30% |
| Within far side | 0.43 / 20% | 0.35 / 16% |

- **Original inputs:** LOLA elevation and slope, and LROC WAC 643 nm reflectance.
- **New inputs:** distance to Imbrium, basin ejecta index, GRAIL crustal thickness, and Kaguya FeO and plagioclase.
  FeO and plagioclase are extended from ±50° to ±70° with the polar maps of Lemelin et al. (2022).
- **Model choice.** Random Forest, Extra Trees, CatBoost and a Gaussian Process all beat the mean baseline
  (far-side RMSE 2.06 ppm). Random Forest was kept because it combined a low far-side RMSE (0.86 ppm) with the
  strongest link between uncertainty and error (Spearman ρs = 0.47, vs. 0.25 for Extra Trees).
- **Distance to Imbrium.** Added alone, it reduces near-to-far RMSE to 0.57 ppm. Without it, the other four new
  inputs give 0.92 ppm, so almost all of the cross-hemisphere gain depends on this one input.
- **Uncertainty.** With the new inputs, ρs between tree-spread uncertainty and absolute error falls from 0.47 to
  0.19. Without distance to Imbrium it is 0.66, so the drop is caused by that input, not by coverage.
- **Robustness.** On ±50° with all six inputs including optical maturity (OMAT), RMSE falls from 0.89 to
  0.50 ppm. Replacing FeO with the independent map of Qiu et al. (2025) gives the same result (0.54 ppm).
- **Reverse direction.** A model trained on the far side cannot reproduce Procellarum KREEP Terrane thorium
  levels: far-side thorium never exceeds 5 ppm, and a Random Forest cannot predict above its training range.

## Installation

Python 3.12 was used for the reported results.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # exact versions used for the reported results
# or: pip install -r requirements.txt  # unpinned
```

## Data

All inputs are public. Most are downloaded automatically into `data/` (not tracked; about 1.2 GB for the base
run, and about 7 GB streamed once by `extra_features.py`, which keeps only small 2° layers in `data/derived/`).

| Data | Source |
|---|---|
| Thorium (target) | Lunar Prospector GRS, 0.5° bins (Lawrence et al., 2003), [PDS Geosciences](https://pds-geosciences.wustl.edu/missions/lunarp/reduced_special.html) |
| Elevation, slope | LRO LOLA `LDEM_16` (Smith et al., 2010), [PDS Geosciences](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/) |
| 643 nm reflectance and other WAC bands | LROC WAC Hapke-normalized mosaics (Robinson et al., 2010; Sato et al., 2017), [LROC RDR](https://data.lroc.im-ldi.com/lroc/view_rdr_product/WAC_HAPKE_643NM_E350N0450) |
| Crustal thickness | GRAIL Model 3 (Wieczorek et al., 2013), [Zenodo 997347](https://zenodo.org/records/997347) |
| FeO, plagioclase, OMAT (±50°) | Kaguya Multiband Imager maps (Lemelin et al., 2019) |
| FeO, plagioclase (50–70°) | Lemelin et al. (2022), [Zenodo 10.5281/zenodo.5847000](https://doi.org/10.5281/zenodo.5847000). Manual download: place the six `gridded_{feo,omat,plagioclase}_mosaic_{north,south}_pole` zips in `data/lemelin2022/zips/` and unzip the `.tif` files into `data/lemelin2022/tif/` |
| FeO, independent check (48–70°) | Qiu et al. (2025), [Zenodo 10.5281/zenodo.15742746](https://doi.org/10.5281/zenodo.15742746) |
| Basin locations and sizes | Neumann et al. (2015); ejecta thickness scaled following McGetchin et al. (1973) |

## Reproducing the results

Run the scripts in this order. Every random seed is fixed, so results are deterministic; times are approximate.

```bash
python lunar_thorium.py         # base data, first model (downloads ~1.2 GB on first run)
python compare_models.py        # ~3 min
python spatial_validation.py    # ~10 min
python spatial_cv_models.py     # ~20 min: model comparison with spatial-block CV (RF vs. Extra Trees, ρs)
python extra_features.py        # once: builds data/derived/
python new_experiments.py       # ~8 min
python new_experiment_figures.py
python nagihara_inputs.py       # ~10 min: ±50° comparison with all six inputs
python polar_kaguya.py          # once, after the manual Lemelin et al. (2022) download
python qiu_feo.py               # once: Qiu et al. (2025) FeO, ~1.2 GB in 22 range requests
python sensitivity_tests.py     # ~20 min: ±70° model, no-Imbrium run, Qiu FeO check
python abstract_figures.py      # ~15 min: Figs. 1–4 of the abstract (--replot redraws from saved CSVs)
```

| Result | File | Columns |
|---|---|---|
| Table 1, ρs, no-Imbrium and Qiu runs | `output/sensitivity/sensitivity_scores.csv` | `N2F_*`, `F2N_*`, `NearCV_*`, `FarCV_*` (rows with Area \|lat\|<70) |
| One input added at a time | `output/abstract/fig3_one_input_at_a_time.csv` | `d_RMSE_ppm`, `d_MAPE_pct` |
| ±50° comparison with OMAT | `output/new_experiments/N_nagihara_inputs_scores.csv` | `N2F_RMSE_ppm`, `N2F_unc_vs_err_rho` |
| Model comparison (RF vs. Extra Trees) | `output/spatial_cv/model_comparison.csv` | `Far_RMSE`, `Far_rho` |
| Seam and FeO cross-checks | `output/sensitivity/seam_check.csv`, `feo_cross_check.csv` | |

## Repository layout

| Script | Purpose | Output folder |
|---|---|---|
| `lunar_thorium.py` | Data loading, 2° grid, first near → far Random Forest, map helpers | `output/` |
| `compare_models.py` | Random Forest, Extra Trees, CatBoost and Gaussian Process on one 80/20 spatial split | `output/model_comparison/` |
| `spatial_validation.py` | Audit of the 80/20 split; repeated 40° block CV with a 150 km buffer | `output/spatial_validation/` |
| `spatial_cv_models.py` | Model comparison and tuning with the block-CV design | `output/spatial_cv/` |
| `figure_heldout_pieces.py` | Figure explaining how held-out near-side maps are assembled | `output/spatial_cv/` |
| `extra_features.py` | Builds the additional 2° input layers (WAC bands, roughness, GRAIL, Kaguya, basin geometry) | `data/derived/` |
| `new_experiments.py`, `new_experiment_figures.py` | Reverse direction, inputs added one at a time, input groups; figures | `output/new_experiments/` |
| `percent_error_existing.py` | Adds percent error to earlier result tables from saved predictions | `output/new_experiments/` |
| `nagihara_inputs.py` | The six Nagihara (2025) inputs on ±50°, both directions | `output/new_experiments/` |
| `polar_kaguya.py` | Extends FeO, plagioclase and OMAT to ±70° with Lemelin et al. (2022); seam check | `data/derived/` |
| `qiu_feo.py` | Samples the Qiu et al. (2025) FeO map onto the 2° grid | `data/derived/` |
| `sensitivity_tests.py` | ±70° model, removal of distance to Imbrium, Qiu FeO substitution, ρs by latitude band | `output/sensitivity/` |
| `abstract_figures.py` | Final abstract figures (±70°, shared color scales) | `output/abstract/` |

## Methods summary

- **Grid.** All layers are averaged onto 2° × 2° regions (about 60 km, close to the Lunar Prospector footprint)
  in East-positive −180° to 180° longitude. Near side is |lon| ≤ 80°, far side |lon| ≥ 100°; the limb zone is
  excluded, giving 5,600 regions per side within ±70°. Latitude and longitude are not used as inputs.
- **Model.** Random Forest with 200 trees, `min_samples_leaf=50`, `max_features=1/3`, chosen by spatial-block CV
  on the near side only.
- **Validation.** Far-side thorium is used only to score near → far predictions (and as training data for the
  reverse direction); it is never used for tuning or input selection. Within-hemisphere scores use 40° blocks
  with a 150 km buffer, 5 folds × 10 repeats.
- **Uncertainty.** Standard deviation of tree predictions (all 10,000 trees of the 50 runs). It is uncalibrated
  and is evaluated with the Spearman correlation between uncertainty and absolute error.
- **Error measures.** RMSE in ppm and mean percent error, mean(|predicted − measured| / measured) × 100.
- **Polar maps.** The Lemelin et al. (2022) GeoTIFFs carry no usable georeferencing. Their orientation was set
  from the image geometry (2529 × 2529 px at 1 km, centred on the pole, edge at 50°) and confirmed against the
  ±50° maps across the 50° seam (FeO r = 0.92 N / 0.90 S) and against the georeferenced Qiu et al. (2025) map
  (r = 0.91–0.94). Their OMAT is on a different scale from the ±50° map (about 0.4 vs. 0.17), so OMAT is not
  used in the ±70° model.

## Limitations

- Coverage stops at ±70°, the limit of the WAC mosaics.
- Lunar Prospector thorium is a spatially smoothed product, so neighbouring regions share signal; the 150 km
  buffer reduces but does not remove this.
- Distance to Imbrium is physically motivated (Imbrium ejecta distribution; Haskin, 1998; Nagihara, 2025) but
  also encodes broad geographic position, so part of its effect may reflect location rather than ejecta
  transport.
- Tree-spread uncertainty is not a calibrated confidence interval.

## References

- Haskin L. A. (1998) *JGR*, 103, 1679–1689.
- Lawrence D. J. et al. (2003) *JGR*, 108, 5102.
- Lemelin M. et al. (2019) *Planet. Space Sci.*, 165, 230–243.
- Lemelin M. et al. (2022) *Planet. Sci. J.*, 3, 63.
- McGetchin T. R. et al. (1973) *EPSL*, 20, 226–236.
- Nagihara S. (2025) *Planet. Sci. J.*, 6, 30.
- Neumann G. A. et al. (2015) *Sci. Adv.*, 1, e1500852.
- Qiu D. et al. (2025) *Commun. Earth Environ.*, 6, 940.
- Robinson M. S. et al. (2010) *Space Sci. Rev.*, 150, 81–124.
- Sato H. et al. (2017) *Icarus*, 296, 216–238.
- Smith D. E. et al. (2010) *Space Sci. Rev.*, 150, 209–241.
- Wieczorek M. A. et al. (2013) *Science*, 339, 671–675.
