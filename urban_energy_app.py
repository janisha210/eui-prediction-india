from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - paper models are loaded only when deployed
    XGBRegressor = Any  # type: ignore[assignment,misc]

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - paper models are loaded only when deployed
    XGBRegressor = Any  # type: ignore[assignment,misc]

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - FastAPI is optional
    FastAPI = None  # type: ignore[assignment]
    HTTPException = Exception  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_FILE = DATA_DIR / "sample_energy_data.csv"
APARTMENT_MODEL_FILE = MODELS_DIR / "apartment_xgboost_model.json"
ROW_HOUSE_MODEL_FILE = MODELS_DIR / "independent_row_house_xgboost_model.json"
APARTMENT_MODEL_FILE = MODELS_DIR / "apartment_xgboost_model.json"
ROW_HOUSE_MODEL_FILE = MODELS_DIR / "independent_row_house_xgboost_model.json"
METRICS_FILE = OUTPUTS_DIR / "metrics.json"
FEATURE_IMPORTANCE_FILE = OUTPUTS_DIR / "feature_importance.csv"
RANDOM_STATE = 42

NUMERIC_COLUMNS = [
    "building_area_m2",
    "occupants",
    "building_age",
    "avg_temp_c",
    "annual_rainfall_mm",
    "heating_degree_days",
    "cooling_degree_days",
    "insulation_score",
    "appliance_count",
    "annual_energy_kwh",
]
CATEGORICAL_COLUMNS = ["solar_installed", "building_type", "climate_zone"]
ALL_INPUT_COLUMNS = NUMERIC_COLUMNS[:-1] + CATEGORICAL_COLUMNS + ["annual_energy_kwh"]
TARGET_COLUMN = "eui"
FEATURE_COLUMNS = [
    "building_area_m2",
    "occupants",
    "building_age",
    "avg_temp_c",
    "annual_rainfall_mm",
    "heating_degree_days",
    "cooling_degree_days",
    "insulation_score",
    "appliance_count",
    "solar_installed",
    "building_type",
    "climate_zone",
    "occupants_per_area",
    "climate_load",
]


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TrainingArtifacts:
    """Container for model training outputs and evaluation results."""

    model: Any
    metrics: Dict[str, float]
    feature_importance: pd.DataFrame
    test_predictions: np.ndarray
    test_actuals: np.ndarray


class PredictionRequest(BaseModel):
    """Request schema for the optional FastAPI prediction endpoint."""

    building_type: str
    features: Dict[str, Any]


def ensure_directories() -> None:
    """Create required project directories if they do not already exist."""

    for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def generate_synthetic_data(n_samples: int = 1500, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a realistic synthetic dataset for household EUI modeling."""

    rng = np.random.default_rng(random_state)

    climate_zones = np.array(["Hot", "Moderate", "Cold"])
    climate_probabilities = np.array([0.33, 0.42, 0.25])
    climate_zone = rng.choice(climate_zones, size=n_samples, p=climate_probabilities)

    building_types = np.array(["Apartment", "Detached", "SemiDetached"])
    building_type = rng.choice(building_types, size=n_samples, p=[0.48, 0.32, 0.20])

    solar_installed = rng.choice(["Yes", "No"], size=n_samples, p=[0.28, 0.72])

    building_area_m2 = rng.uniform(35, 320, size=n_samples)
    occupants = rng.integers(1, 9, size=n_samples)
    building_age = rng.integers(0, 81, size=n_samples)
    avg_temp_c = rng.normal(18, 8, size=n_samples).clip(-5, 38)
    annual_rainfall_mm = rng.normal(950, 320, size=n_samples).clip(100, 2600)

    heating_degree_days = np.where(
        climate_zone == "Cold",
        rng.normal(2600, 350, size=n_samples),
        np.where(climate_zone == "Moderate", rng.normal(1300, 260, size=n_samples), rng.normal(380, 140, size=n_samples)),
    ).clip(0, None)
    cooling_degree_days = np.where(
        climate_zone == "Hot",
        rng.normal(2100, 360, size=n_samples),
        np.where(climate_zone == "Moderate", rng.normal(900, 220, size=n_samples), rng.normal(320, 110, size=n_samples)),
    ).clip(0, None)

    insulation_score = rng.integers(1, 11, size=n_samples)
    appliance_count = rng.integers(6, 26, size=n_samples)

    area_factor = rng.normal(0.0, 2.0, size=n_samples)
    occupancy_factor = occupants * rng.normal(2.4, 0.35, size=n_samples)
    age_factor = building_age * rng.normal(0.18, 0.03, size=n_samples)
    heat_factor = heating_degree_days * 0.0085
    cool_factor = cooling_degree_days * 0.0068
    climate_temp_factor = np.where(avg_temp_c > 24, (avg_temp_c - 24) * 0.9, (18 - avg_temp_c) * 0.7)
    insulation_factor = (11 - insulation_score) * rng.normal(2.6, 0.3, size=n_samples)
    appliance_factor = appliance_count * rng.normal(1.15, 0.12, size=n_samples)
    solar_bonus = np.where(solar_installed == "Yes", -rng.normal(4.5, 0.6, size=n_samples), rng.normal(0.5, 0.2, size=n_samples))
    building_type_factor = np.select(
        [building_type == "Apartment", building_type == "Detached", building_type == "SemiDetached"],
        [rng.normal(-3.5, 0.4, size=n_samples), rng.normal(3.0, 0.5, size=n_samples), rng.normal(1.2, 0.35, size=n_samples)],
        default=0.0,
    )
    rainfall_factor = annual_rainfall_mm * rng.normal(0.0015, 0.0003, size=n_samples)

    latent_eui = (
        18.0
        + area_factor
        + occupancy_factor
        + age_factor
        + heat_factor
        + cool_factor
        + climate_temp_factor
        + insulation_factor
        + appliance_factor
        + solar_bonus
        + building_type_factor
        + rainfall_factor
        + rng.normal(0, 2.0, size=n_samples)
    ).clip(8, 120)

    annual_energy_kwh = (latent_eui * building_area_m2 + rng.normal(0, building_area_m2 * 0.75, size=n_samples)).clip(700, None)

    df = pd.DataFrame(
        {
            "building_area_m2": building_area_m2.round(2),
            "occupants": occupants.astype(int),
            "building_age": building_age.astype(int),
            "avg_temp_c": avg_temp_c.round(2),
            "annual_rainfall_mm": annual_rainfall_mm.round(2),
            "heating_degree_days": heating_degree_days.round(2),
            "cooling_degree_days": cooling_degree_days.round(2),
            "insulation_score": insulation_score.astype(int),
            "appliance_count": appliance_count.astype(int),
            "solar_installed": solar_installed,
            "building_type": building_type,
            "climate_zone": climate_zone,
            "annual_energy_kwh": annual_energy_kwh.round(2),
        }
    )

    missing_fraction = 0.03
    for column in df.columns:
        mask = rng.random(n_samples) < missing_fraction
        df.loc[mask, column] = np.nan

    return df


def load_or_create_dataset(data_file: Path = DATA_FILE) -> pd.DataFrame:
    """Load the sample dataset or create synthetic data when the CSV is missing."""

    if data_file.exists():
        df = pd.read_csv(data_file)
    else:
        df = generate_synthetic_data()
        df.to_csv(data_file, index=False)
    return df


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate required columns and basic business rules for the dataset."""

    required_columns = set(ALL_INPUT_COLUMNS)
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    numeric_checks = {
        "building_area_m2": df["building_area_m2"] > 0,
        "occupants": df["occupants"] > 0,
        "annual_energy_kwh": df["annual_energy_kwh"] > 0,
    }
    for column, condition in numeric_checks.items():
        non_null_values = df[column].dropna()
        if not non_null_values.empty and not (non_null_values > 0).all():
            raise ValueError(f"Invalid values detected in {column}. Expected strictly positive values.")


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with the median and categorical values with the mode."""

    result = df.copy()
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        median_value = result[column].median()
        result[column] = result[column].fillna(median_value)
    for column in CATEGORICAL_COLUMNS:
        mode_values = result[column].mode(dropna=True)
        fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
        result[column] = result[column].fillna(fill_value).astype(str)
    return result


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features required by the modeling pipeline."""

    result = df.copy()
    result["occupants_per_area"] = result["occupants"] / result["building_area_m2"].clip(lower=1e-6)
    result["climate_load"] = result["heating_degree_days"] + result["cooling_degree_days"]
    return result


def clean_and_prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply validation, missing-value handling, and feature engineering."""

    validate_dataframe(df)
    cleaned = impute_missing_values(df)
    validate_dataframe(cleaned)
    engineered = engineer_features(cleaned)
    engineered[TARGET_COLUMN] = engineered["annual_energy_kwh"] / engineered["building_area_m2"]
    return engineered


def split_dataset(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the data into 70% train, 15% validation, and 15% test sets."""

    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=random_state)
    validation_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=random_state)
    return train_df.reset_index(drop=True), validation_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract features and target from a prepared dataframe."""

    features = df[FEATURE_COLUMNS].copy()
    target = df[TARGET_COLUMN].copy()
    return features, target


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean absolute percentage error with numerical stability safeguards."""

    y_true_safe = np.where(np.abs(y_true) < 1e-6, 1e-6, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100.0)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate RMSE, MAE, R², and MAPE."""

    return {
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(compute_mape(y_true, y_pred)),
    }


def save_metrics(metrics: Dict[str, float], metrics_file: Path = METRICS_FILE) -> None:
    """Persist model metrics to a JSON file."""

    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def save_feature_importance(feature_importance: pd.DataFrame, feature_importance_file: Path = FEATURE_IMPORTANCE_FILE) -> None:
    """Persist feature importance scores to a CSV file."""

    feature_importance.to_csv(feature_importance_file, index=False)


def load_model(model_file: Path) -> Any:
    """Load a persisted paper XGBoost model from disk."""

    if not model_file.exists():
        raise FileNotFoundError(f"Missing trained paper model: {model_file.name}")
    model = XGBRegressor()
    model.load_model(str(model_file))
    return model


APARTMENT_FEATURES = ["AC_Count", "CDD", "Building_Age_Yrs", "ENS_Compliant", "TV_Usage_Hrs_Day"]
ROW_HOUSE_FEATURES = [
    "AC_Count", "Building_Age_Yrs", "Geyser_Count", "Household_Size", "Uses_Biomass",
    "TV_Usage_Hrs_Day", "Has_High_Ceiling", "Has_Solar_WH", "CDD", "ENS_Compliant", "Uses_LPG_Cooking",
]


def model_path_for_building_type(building_type: str) -> Path:
    """Return the paper model corresponding to the selected building type."""

    if building_type == "Apartment":
        return APARTMENT_MODEL_FILE
    if building_type == "Independent/Row House":
        return ROW_HOUSE_MODEL_FILE
    raise ValueError("Building Type must be Apartment or Independent/Row House.")


def validate_input_payload(input_dict: Dict[str, Any], building_type: str) -> Dict[str, Any]:
    """Validate and normalize inference input data."""

    feature_columns = APARTMENT_FEATURES if building_type == "Apartment" else ROW_HOUSE_FEATURES
    missing_keys = set(feature_columns) - set(input_dict.keys())
    unexpected_keys = set(input_dict.keys()) - set(feature_columns)
    if missing_keys:
        raise ValueError(f"Missing required input fields: {sorted(missing_keys)}")
    if unexpected_keys:
        raise ValueError(f"Unexpected input fields: {sorted(unexpected_keys)}")

    normalized: Dict[str, Any] = dict(input_dict)
    for key in ["AC_Count", "Geyser_Count", "Household_Size"]:
        if key in normalized and int(normalized[key]) < 0:
            raise ValueError(f"{key} must not be negative.")
    for key in ["CDD", "Building_Age_Yrs", "TV_Usage_Hrs_Day"]:
        if key in normalized and float(normalized[key]) < 0:
            raise ValueError(f"{key} must not be negative.")
    return normalized


def create_feature_frame(input_dict: Dict[str, Any], building_type: str) -> pd.DataFrame:
    """Build a one-row dataframe containing only the paper's filtered features."""

    normalized = validate_input_payload(input_dict, building_type)
    feature_columns = APARTMENT_FEATURES if building_type == "Apartment" else ROW_HOUSE_FEATURES
    return pd.DataFrame([{key: normalized[key] for key in feature_columns}], columns=feature_columns)


def predict_eui(input_dict: Dict[str, Any], building_type: str, model: Optional[Any] = None) -> float:
    """Predict EUI with the building-type-specific paper model."""

    trained_model = model or load_model(model_path_for_building_type(building_type))
    feature_frame = create_feature_frame(input_dict, building_type)
    prediction = trained_model.predict(feature_frame)
    return float(np.asarray(prediction).reshape(-1)[0])


def efficiency_rating(eui_value: float) -> str:
    """Map EUI values to a qualitative efficiency rating."""

    if eui_value < 30:
        return "Excellent"
    if eui_value < 45:
        return "Good"
    if eui_value < 60:
        return "Fair"
    if eui_value < 80:
        return "Poor"
    return "Very Poor"


def suggest_improvements(input_dict: Dict[str, Any]) -> List[Dict[str, str]]:
    """Generate recommendations using only the paper feature payload."""

    suggestions: List[Dict[str, str]] = []

    if int(input_dict.get("AC_Count", 0)) > 2:
        suggestions.append(
            {
                "title": "Review air-conditioner use",
                "what_to_do": "Service units regularly and use efficient temperature setpoints and schedules.",
                "what_not_to_do": "Do not run cooling in unoccupied rooms.",
                "why_it_helps": "Cooling equipment can be a major driver of EUI.",
            }
        )

    if "Has_Solar_WH" in input_dict and not input_dict["Has_Solar_WH"]:
        suggestions.append(
            {
                "title": "Evaluate a solar water heater",
                "what_to_do": "Assess roof exposure and hot-water demand before selecting a system.",
                "what_not_to_do": "Do not install a system without checking roof condition and shading.",
                "why_it_helps": "Solar hot water can reduce water-heating electricity use.",
            }
        )

    if float(input_dict.get("CDD", 0)) > 1800:
        suggestions.append(
            {
                "title": "Reduce cooling demand",
                "what_to_do": "Use shading, ventilation when appropriate, and efficient cooling schedules.",
                "what_not_to_do": "Do not leave doors or windows open while cooling.",
                "why_it_helps": "Higher CDD indicates greater cooling demand.",
            }
        )

    if float(input_dict.get("TV_Usage_Hrs_Day", 0)) > 5:
        suggestions.append(
            {
                "title": "Reduce television standby and usage",
                "what_to_do": "Turn displays fully off when not in use and avoid leaving them running as background devices.",
                "what_not_to_do": "Do not leave multiple displays on for long unoccupied periods.",
                "why_it_helps": "Longer TV use increases household electricity demand.",
            }
        )

    if float(input_dict.get("Building_Age_Yrs", 0)) > 25:
        suggestions.append(
            {
                "title": "Audit the building for retrofit opportunities",
                "what_to_do": "Inspect the envelope, cooling equipment, and hot-water systems and prioritize the largest losses.",
                "what_not_to_do": "Do not defer maintenance on older equipment.",
                "why_it_helps": "Older systems often have more losses and lower operating efficiency.",
            }
        )

    if not suggestions:
        suggestions.append(
            {
                "title": "Maintain current performance",
                "what_to_do": "Keep monitoring monthly energy use, preserve your current operating schedules, and review bills for unusual spikes.",
                "what_not_to_do": "Do not let maintenance drift or ignore small changes in energy use over time.",
                "why_it_helps": "Good performance is easier to preserve when the building is monitored and maintained consistently.",
            }
        )

    return suggestions


def create_api_app() -> Optional[FastAPI]:
    """Create the optional FastAPI application if FastAPI is installed."""

    if FastAPI is None:
        return None

    app = FastAPI(title="Urban Energy Use Intensity Predictor", version="1.0.0")

    @app.get("/")
    def root() -> Dict[str, str]:
        return {"message": "Urban Energy Use Intensity Predictor API is running."}

    @app.post("/predict")
    def predict_endpoint(payload: PredictionRequest) -> Dict[str, float]:
        try:
            model = load_model(model_path_for_building_type(payload.building_type))
            prediction = predict_eui(payload.features, payload.building_type, model=model)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"predicted_eui": round(prediction, 2)}

    return app


app = create_api_app()


def print_metrics(metrics: Dict[str, float]) -> None:
    """Print model metrics in a clear format."""

    logger.info("Model evaluation metrics")
    logger.info("RMSE: %.4f", metrics["rmse"])
    logger.info("MAE: %.4f", metrics["mae"])
    logger.info("R2: %.4f", metrics["r2"])
    logger.info("MAPE: %.2f%%", metrics["mape"])


def print_feature_importance(feature_importance: pd.DataFrame, top_n: int = 10) -> None:
    """Print the top features by importance."""

    logger.info("Top %d feature importances", top_n)
    for index, row in feature_importance.head(top_n).iterrows():
        logger.info("%d. %s - %.4f", index + 1, row["feature_name"], row["importance_score"])


def example_inference(model: Optional[Any] = None) -> None:
    """Run an Apartment example inference with the paper feature contract."""

    sample_input = {
        "AC_Count": 1,
        "CDD": 1800,
        "Building_Age_Yrs": 10,
        "ENS_Compliant": False,
        "TV_Usage_Hrs_Day": 3,
    }
    predicted_eui = predict_eui(sample_input, "Apartment", model=model)
    logger.info("Example inference payload: %s", json.dumps(sample_input, indent=2))
    logger.info("Predicted EUI: %.2f", predicted_eui)
    logger.info("Efficiency rating: %s", efficiency_rating(predicted_eui))
    logger.info("Suggested improvements: %s", suggest_improvements(sample_input))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Urban Energy Use Intensity predictor")
    parser.add_argument("--train", action="store_true", help="Train the model and generate artifacts.")
    parser.add_argument("--predict", action="store_true", help="Run the example prediction after training.")
    parser.add_argument("--serve", action="store_true", help="Start the optional FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to use when running the API server.")
    parser.add_argument("--port", type=int, default=8000, help="Port to use when running the API server.")
    return parser.parse_args(argv)


def main() -> None:
    """Program entry point."""

    args = parse_args()
    if args.serve:
        if app is None:
            raise RuntimeError("FastAPI is not installed. Install requirements to use the API server.")
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.train:
        logger.info("Run train_eui_models.py to train the apartment and independent-house XGBoost models.")
    if args.predict or not args.train:
        example_inference()


if __name__ == "__main__":
    main()
