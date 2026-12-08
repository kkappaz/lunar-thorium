"""
percent_error_existing.py -- add % error to the earlier result tables
(original test design and fair test design), from the saved prediction CSVs.
No model is refit.

  MAPE = mean(|predicted - measured| / measured) x 100
  WAPE = sum|predicted - measured| / sum(measured) x 100   (less sensitive to
         regions with very little thorium)

Writes output/new_experiments/D_percent_error_existing_results.csv
"""
import numpy as np
import pandas as pd

import lunar_thorium as lt

OUT = lt.OUT / "new_experiments"
MC, SC = lt.OUT / "model_comparison", lt.OUT / "spatial_cv"
MODELS = {"Random Forest": "random_forest", "Extra Trees": "extra_trees",
          "CatBoost": "catboost", "Gaussian Process": "gaussian_process"}


def pct(y, p):
    e = np.abs(p - y)
    return {"RMSE_ppm": np.sqrt(np.mean((p - y) ** 2)), "MAPE_pct": np.mean(e / y) * 100,
            "WAPE_pct": e.sum() / y.sum() * 100}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # Original design (compare_models.py). The baseline constant is mean(measured) + saved bias.
    mc = pd.read_csv(MC / "model_comparison.csv")
    for region, fn in [("Nearside test (20%)", "nearside_test_predictions_all_models.csv"),
                       ("Farside (all)", "farside_predictions_all_models.csv")]:
        d = pd.read_csv(MC / fn)
        y = d.measured_thorium_ppm.to_numpy()
        bias = mc[(mc.Region == region) & (mc.Model == "Mean baseline")].Bias_ppm.iloc[0]
        rows.append({"Design": "Original (20° blocks, 1 test)", "Region": region, "Model": "Mean baseline",
                     **pct(y, np.full(len(y), y.mean() + bias))})
        for name, key in MODELS.items():
            rows.append({"Design": "Original (20° blocks, 1 test)", "Region": region, "Model": name,
                         **pct(y, d[f"{key}_pred"].to_numpy())})
    # Fair design (spatial_cv_models.py): farside for every model; nearside for the main model
    d = pd.read_csv(SC / "farside_predictions_all_models.csv")
    y = d.measured_thorium_ppm.to_numpy()
    for name in ["Mean baseline"] + list(MODELS):
        rows.append({"Design": "Fair (40° blocks, 150 km gap)", "Region": "Farside (all)", "Model": name,
                     **pct(y, d[f"pred_{name}"].to_numpy())})
    n = pd.read_csv(SC / "nearside_heldout_predictions_main_model.csv")
    rows.append({"Design": "Fair (40° blocks, 150 km gap)", "Region": "Nearside held out (avg of 10 repeats)",
                 "Model": "Random Forest", **pct(n.thorium_ppm.to_numpy(), n.heldout_predicted_ppm.to_numpy())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "D_percent_error_existing_results.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 160)
    print(t.to_string(index=False, float_format=lambda v: f"{v:7.2f}"))


if __name__ == "__main__":
    main()
