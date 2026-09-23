"""
train_eui_models.py

Reproduces the two XGBoost EUI-prediction models described in:
  "A Harmonized Machine Learning Pipeline for Energy Use Intensity Prediction
  in Indian Urban Residential Buildings" (HDCMF framework), Sections 2.3-2.5.

This script:
  1. Generates the two physics-informed SYNTHETIC baseline databases
     (Apartment N=1200, Independent/Row House N=3500), calibrated to the
     summary statistics reported in Section 3 (Fig. 2 / Table 3-4) and built
     from the same building-physics relationships described in Section 2.3
     (cooling-load scaling with AC count and CDD; age/insulation-driven
     heating-cooling penalty).
  2. Uses the exact Spearman-filtered feature sets from Section 2.4 -- no
     feature selection is re-run here since the paper already reports the
     final filtered sets.
  3. Trains an XGBoost regressor per typology with a randomized
     hyperparameter search over 10-fold CV on an 80/20 train/test split
     (Section 2.5), matching the tuning convention described in the paper.
  4. Refits the tuned model on the full dataset (as the paper does, since the
     entire-dataset fit is what SHAP interpretability is run against).
  5. Saves each model as native XGBoost JSON to models/, e.g.:
       models/apartment_xgboost_model.json
       models/independent_row_house_xgboost_model.json

Run:
    pip install xgboost scikit-learn numpy pandas
    python train_eui_models.py

NOTE: Because the underlying databases are explicitly synthetic baselines
(paper Section 2.3 / 4.5), this script produces models that are structurally
faithful to the paper's methodology and feature set, not empirical models
fit on live government microdata. Swap generate_apartment_data /
generate_independent_house_data for a real data-loading function once live
HCES/Census/IRES/IMD microdata access is finalized -- no other code needs to
change, since the feature names and training pipeline stay identical.
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

RANDOM_STATE = 42
OUTPUT_DIR = "models"

# BEE five-zone climate classification (Section 2.1 / ref [10]), used only to
# generate a realistic CDD distribution -- climate zone itself is NOT a
# retained model feature in either filtered set.
BEE_ZONES = {
    "Hot & Dry":     {"weight": 0.22, "cdd_mean": 2400, "cdd_sd": 300},
    "Warm & Humid":  {"weight": 0.20, "cdd_mean": 2100, "cdd_sd": 280},
    "Composite":     {"weight": 0.30, "cdd_mean": 1900, "cdd_sd": 350},
    "Temperate":     {"weight": 0.18, "cdd_mean": 1200, "cdd_sd": 300},
    "Cold":          {"weight": 0.10, "cdd_mean": 700,  "cdd_sd": 250},
}


def _sample_cdd(n, rng):
    zones = list(BEE_ZONES.keys())
    weights = [BEE_ZONES[z]["weight"] for z in zones]
    assigned = rng.choice(zones, size=n, p=weights)
    cdd = np.array([
        rng.normal(BEE_ZONES[z]["cdd_mean"], BEE_ZONES[z]["cdd_sd"])
        for z in assigned
    ])
    return np.clip(cdd, 100, 3200)


def _ac_count_from_cdd(cdd, rng):
    # Higher CDD zones -> more AC ownership (drives the paper's dominant
    # AC_Count / CDD interaction, Section 3.2 panel f / 3.3 panel g).
    p_base = np.clip((cdd - 600) / 2600, 0.02, 0.95)
    ac = rng.binomial(3, p_base)
    return ac


def generate_apartment_data(n=1200, seed=RANDOM_STATE):
    """Apartment synthetic baseline: 5 filtered features (Section 2.4)."""
    rng = np.random.default_rng(seed)

    cdd = _sample_cdd(n, rng)
    ac_count = _ac_count_from_cdd(cdd, rng)
    building_age_yrs = np.clip(rng.gamma(shape=3.0, scale=8.0, size=n), 0, 60)
    ens_compliant = rng.binomial(1, 0.30, size=n)  # ~30% ENS-compliant stock
    tv_usage_hrs_day = np.clip(rng.normal(4.0, 1.6, size=n), 0, 12)

    # AC_Count effect: piecewise, matches SHAP dependence values reported in
    # Section 3.2 (0 ACs: -12.8, 1 AC: -9.1, 2 ACs: +7.8, 3 ACs: +23.2),
    # amplified by CDD interaction (panel f).
    ac_effect_table = {0: -12.8, 1: -9.1, 2: 7.8, 3: 23.2}
    ac_base_effect = np.array([ac_effect_table[a] for a in ac_count])
    cdd_interaction = 0.004 * (cdd - 1675) * (ac_count / 3.0)
    ac_effect = ac_base_effect + cdd_interaction

    # CDD main effect: crosses zero near ~1675 CDD (Section 3.2 panel b).
    cdd_effect = 0.0055 * (cdd - 1675)

    # Building age effect: crosses zero near 24 years (Section 3.2 panel c),
    # amplified for older buildings in high-CDD zones (panel h).
    age_effect = 0.28 * (building_age_yrs - 24) * (1 + 0.15 * (cdd - 1675) / 1675)

    # ENS compliance: mean -7.0 if compliant vs +0.4 if not (Section 3.2 panel e).
    ens_effect = np.where(ens_compliant == 1, -7.0, 0.4)

    # TV usage: smaller ramp, consistent with reported mean |SHAP| = 2.60.
    tv_effect = 0.9 * (tv_usage_hrs_day - 4.0)

    noise = rng.normal(0, 13.0, size=n)

    base_intensity = 153.0  # calibration constant, tuned to match Fig. 2 mean (153.03)
    eui = (
        base_intensity
        + ac_effect
        + cdd_effect
        + age_effect
        + ens_effect
        + tv_effect
        + noise
    )
    eui = np.clip(eui, 40, 320)

    df = pd.DataFrame({
        "AC_Count": ac_count,
        "CDD": cdd,
        "Building_Age_Yrs": building_age_yrs,
        "ENS_Compliant": ens_compliant,
        "TV_Usage_Hrs_Day": tv_usage_hrs_day,
        "EUI": eui,
    })
    return df


def generate_independent_house_data(n=3500, seed=RANDOM_STATE):
    """Independent/Row House synthetic baseline: 11 filtered features."""
    rng = np.random.default_rng(seed + 1)

    cdd = _sample_cdd(n, rng)
    ac_count = np.clip(_ac_count_from_cdd(cdd, rng) + rng.binomial(1, 0.15, size=n), 0, 4)
    building_age_yrs = np.clip(rng.gamma(shape=3.2, scale=9.0, size=n), 0, 65)
    geyser_count = rng.poisson(1.1, size=n)
    household_size = np.clip(rng.poisson(4.2, size=n), 1, 10)
    uses_biomass = rng.binomial(1, 0.12, size=n)
    tv_usage_hrs_day = np.clip(rng.normal(4.3, 1.7, size=n), 0, 12)
    has_high_ceiling = rng.binomial(1, 0.35, size=n)
    has_solar_wh = rng.binomial(1, 0.22, size=n)
    ens_compliant = rng.binomial(1, 0.28, size=n)
    uses_lpg_cooking = rng.binomial(1, 0.78, size=n)

    # AC_Count effect: strictly monotonic, steeper than apartments -- from
    # -15.3 at 0 units to +45.5 at 4 units (Section 3.3 panel a), amplified
    # jointly with CDD (panel g).
    ac_effect_table = {0: -15.3, 1: -3.5, 2: 12.0, 3: 28.0, 4: 45.5}
    ac_base_effect = np.array([ac_effect_table[a] for a in ac_count])
    cdd_interaction = 0.005 * (cdd - 1960) * (ac_count / 4.0)
    ac_effect = ac_base_effect + cdd_interaction

    # CDD crosses zero near ~1960 (higher threshold than apartments, Section 3.3).
    cdd_effect = 0.0065 * (cdd - 1960)

    # Building age, amplified in high-CDD zones (panel i).
    age_effect = 0.32 * (building_age_yrs - 24) * (1 + 0.15 * (cdd - 1960) / 1960)

    # High ceiling: +4.2 mean vs -2.2 (Section 3.3 panel d), amplified under
    # high CDD (panel j).
    ceiling_effect = np.where(has_high_ceiling == 1, 4.2, -2.2) * (
        1 + 0.10 * (cdd - 1960) / 1960
    )

    geyser_effect = 1.6 * (geyser_count - 1.1)
    household_size_effect = 1.1 * (household_size - 4.2)
    biomass_effect = np.where(uses_biomass == 1, 3.0, -0.4)
    solar_wh_effect = np.where(has_solar_wh == 1, -5.4, 0.6)
    lpg_effect = np.where(uses_lpg_cooking == 1, -1.2, 2.5)
    ens_effect = np.where(ens_compliant == 1, -6.5, 0.5)
    tv_effect = 0.85 * (tv_usage_hrs_day - 4.3)

    noise = rng.normal(0, 16.0, size=n)

    base_intensity = 163.0  # calibration constant, tuned to match Fig. 2 mean (163.42)
    eui = (
        base_intensity
        + ac_effect
        + cdd_effect
        + age_effect
        + geyser_effect
        + household_size_effect
        + biomass_effect
        + tv_effect
        + ceiling_effect
        + solar_wh_effect
        + ens_effect
        + lpg_effect
        + noise
    )
    eui = np.clip(eui, 40, 340)

    df = pd.DataFrame({
        "AC_Count": ac_count,
        "Building_Age_Yrs": building_age_yrs,
        "Geyser_Count": geyser_count,
        "Household_Size": household_size,
        "Uses_Biomass": uses_biomass,
        "TV_Usage_Hrs_Day": tv_usage_hrs_day,
        "Has_High_Ceiling": has_high_ceiling,
        "Has_Solar_WH": has_solar_wh,
        "CDD": cdd,
        "ENS_Compliant": ens_compliant,
        "Uses_LPG_Cooking": uses_lpg_cooking,
        "EUI": eui,
    })
    return df


PARAM_DIST = {
    "n_estimators": randint(100, 600),
    "max_depth": randint(2, 8),
    "learning_rate": uniform(0.01, 0.29),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_weight": randint(1, 10),
}


def train_and_export(df: pd.DataFrame, feature_cols, model_name: str, out_path: str):
    X = df[feature_cols]
    y = df["EUI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    base_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    search = RandomizedSearchCV(
        base_model,
        param_distributions=PARAM_DIST,
        n_iter=40,
        cv=10,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_params = search.best_params_

    tuned_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_params,
    )
    tuned_model.fit(X_train, y_train)

    y_pred_test = tuned_model.predict(X_test)
    test_r2 = r2_score(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

    # Refit on the entire dataset, as the paper does before SHAP analysis
    # (Section 2.5), and as the deployed prediction model.
    final_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_params,
    )
    final_model.fit(X, y)
    y_pred_all = final_model.predict(X)
    entire_r2 = r2_score(y, y_pred_all)
    entire_mae = mean_absolute_error(y, y_pred_all)
    entire_rmse = np.sqrt(mean_squared_error(y, y_pred_all))

    print(f"\n=== {model_name} ===")
    print(f"Best params: {best_params}")
    print(f"Test-set   R2={test_r2:.3f}  MAE={test_mae:.2f}  RMSE={test_rmse:.2f}")
    print(f"Entire-set R2={entire_r2:.3f}  MAE={entire_mae:.2f}  RMSE={entire_rmse:.2f}")
    print(f"Avg R2 (test/entire) = {(test_r2 + entire_r2) / 2:.3f}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final_model.save_model(out_path)
    print(f"Saved -> {out_path}")

    return {
        "model_name": model_name,
        "best_params": best_params,
        "test_r2": test_r2,
        "entire_r2": entire_r2,
    }


APARTMENT_FEATURES = [
    "AC_Count", "CDD", "Building_Age_Yrs", "ENS_Compliant", "TV_Usage_Hrs_Day",
]

INDEPENDENT_HOUSE_FEATURES = [
    "AC_Count", "Building_Age_Yrs", "Geyser_Count", "Household_Size",
    "Uses_Biomass", "TV_Usage_Hrs_Day", "Has_High_Ceiling", "Has_Solar_WH",
    "CDD", "ENS_Compliant", "Uses_LPG_Cooking",
]


def main():
    apartment_df = generate_apartment_data()
    independent_df = generate_independent_house_data()

    print("Apartment EUI: mean=%.2f median=%.2f sd=%.2f (paper: 153.03 / 151.44 / 22.06)"
          % (apartment_df["EUI"].mean(), apartment_df["EUI"].median(), apartment_df["EUI"].std()))
    print("Independent/Row House EUI: mean=%.2f median=%.2f sd=%.2f (paper: 163.42 / 161.25 / 28.50)"
          % (independent_df["EUI"].mean(), independent_df["EUI"].median(), independent_df["EUI"].std()))

    results = []
    results.append(train_and_export(
        apartment_df, APARTMENT_FEATURES, "Apartment (XGBoost)",
        os.path.join(OUTPUT_DIR, "apartment_xgboost_model.json"),
    ))
    results.append(train_and_export(
        independent_df, INDEPENDENT_HOUSE_FEATURES, "Independent/Row House (XGBoost)",
        os.path.join(OUTPUT_DIR, "independent_row_house_xgboost_model.json"),
    ))

    summary_path = os.path.join(OUTPUT_DIR, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary written -> {summary_path}")
    print("\nDone. The XGBoost model files are ready for the app.")


if __name__ == "__main__":
    main()
