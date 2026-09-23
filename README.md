# Urban Energy Use Analysis

Urban Energy Use Analysis is a Python application that estimates household Energy Use Intensity (EUI) with building-type-specific XGBoost models trained on a physics-informed synthetic baseline. It evaluates predictions, saves model artifacts, and exposes an optional FastAPI endpoint for inference.

## Project Overview

The app predicts EUI using building, climate, and appliance features. It also engineers derived signals such as occupants per area, climate load, and energy per occupant to improve predictive performance.

EUI formula:

```text
EUI = Annual Energy Consumption (kWh) / Building Area (m²)
```

## Folder Structure

```text
urban-energy-analysis/
├── data/
│   └── sample_energy_data.csv
├── models/
│   ├── apartment_xgboost_model.json
│   └── independent_row_house_xgboost_model.json
├── outputs/
│   ├── metrics.json
│   └── feature_importance.csv
├── urban_energy_app.py
├── streamlit_ui.py
├── ui_shared.py
├── pages/
│   ├── 1_All_Factors.py
│   ├── 2_EUI_Rating.py
│   └── 3_Factors_Improvements.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- XGBoost
- Pandas
- NumPy
- Scikit-Learn
- Joblib
- FastAPI, Uvicorn, and Pydantic for the optional API
- Matplotlib for optional visualization
- Streamlit for the interactive UI

## Installation

1. Create and activate a virtual environment.
2. Install dependencies.

```bash
pip install -r requirements.txt
```

## Environment Setup

Recommended steps inside VS Code:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you use the Python extension, select the `.venv` interpreter from the VS Code status bar.

## Data Schema

The application uses the following dataset columns:

- `building_area_m2`
- `occupants`
- `building_age`
- `avg_temp_c`
- `annual_rainfall_mm`
- `heating_degree_days`
- `cooling_degree_days`
- `insulation_score`
- `appliance_count`
- `solar_installed`
- `building_type`
- `climate_zone`
- `annual_energy_kwh`

Derived target:

- `EUI = annual_energy_kwh / building_area_m2`

Feature engineering adds:

- `occupants_per_area`
- `climate_load = heating_degree_days + cooling_degree_days`
- `energy_per_occupant = annual_energy_kwh / occupants`

Validation rules:

- `building_area_m2 > 0`
- `occupants > 0`
- `annual_energy_kwh > 0`

## Training Instructions

Run the model-training script to generate the apartment and independent/row-house XGBoost models.

```bash
python train_eui_models.py
```

What happens:

- Generates physics-informed synthetic apartment and independent/row-house data
- Tunes one XGBoost regressor per building typology with randomized 10-fold cross-validation
- Saves native XGBoost JSON models under `models/`
- Saves tuning results to `models/training_summary.json`

## Inference Instructions

The module exposes a reusable function:

```python
from urban_energy_app import predict_eui

prediction = predict_eui({
    "building_area_m2": 150,
    "occupants": 4,
    "building_age": 10,
    "avg_temp_c": 25,
    "annual_rainfall_mm": 900,
    "heating_degree_days": 400,
    "cooling_degree_days": 1800,
    "insulation_score": 8,
    "appliance_count": 14,
    "solar_installed": "Yes",
    "building_type": "Detached",
    "climate_zone": "Hot",
    "annual_energy_kwh": 9000,
})

print(prediction)
```

Expected output:

- `Predicted EUI` as a floating-point number

## API Instructions

Start the optional API server:

```bash
python urban_energy_app.py --serve
```

Endpoint:

- `POST /predict`

Request body example:

```json
{
  "building_area_m2": 150,
  "occupants": 4,
  "building_age": 10,
  "avg_temp_c": 25,
  "annual_rainfall_mm": 900,
  "heating_degree_days": 400,
  "cooling_degree_days": 1800,
  "insulation_score": 8,
  "appliance_count": 14,
  "solar_installed": "Yes",
  "building_type": "Detached",
  "climate_zone": "Hot",
  "annual_energy_kwh": 9000
}
```

Response example:

```json
{
  "predicted_eui": 68.4
}
```

## Streamlit UI

Launch the interactive dashboard with:

```bash
streamlit run streamlit_ui.py
```

The UI is organized as a local three-page app:

1. All Factors
2. EUI + Rating
3. Factors + Improvements

The UI includes:

- Building Area
- Occupants
- Building Age
- Climate Zone
- Building Type
- Average Temperature
- Rainfall
- Heating Degree Days
- Cooling Degree Days
- Insulation Score
- Appliance Count
- Solar Installed

The dashboard outputs:

- Predicted EUI
- Efficiency Rating
- Top Influencing Factors
- Suggested Improvements

This tool implements the HDCMF (Harmonized Data Crosswalk and Modeling Framework) pipeline described in the accompanying research paper. Because formal access to India's constituent microdata sources (HCES, Census, IRES, IMD) was still being finalized at the time of writing, the underlying XGBoost models were trained on a physics-informed synthetic baseline — data generated to match published national and BEE climate-zone summary statistics, with EUI values constructed from established building-physics relationships (cooling load scaling with AC ownership and cooling degree days; age- and envelope-driven heating/cooling penalties). The pipeline is designed to be re-run without structural changes once live microdata becomes available. Predictions here should be read as a demonstration of a validated methodology, not as empirically grounded estimates for any individual building.

The app stores the latest analysis in session state so you can enter the inputs once and move through the pages without retyping.

The landing file is [streamlit_ui.py](streamlit_ui.py), and the three app pages live in the [pages](pages) folder.

## Sample Outputs

After training, the application writes:

- `outputs/metrics.json`
- `outputs/feature_importance.csv`
- `models/apartment_xgboost_model.json`
- `models/independent_row_house_xgboost_model.json`

The console prints:

- RMSE
- MAE
- R²
- MAPE
- Top 10 feature importances
- Example inference output

## UI Blueprint

Inputs:

- Building Area
- Occupants
- Building Age
- Climate Zone
- Building Type
- Average Temperature
- Rainfall
- Heating Degree Days
- Cooling Degree Days
- Insulation Score
- Appliance Count
- Solar Installed

Actions:

- Predict EUI button

Outputs:

- Predicted EUI
- Efficiency Rating
- Top Influencing Factors
- Suggested Improvements

## ASCII Wireframe

```text
---
## Urban Energy Use Intensity Predictor
Building Area (m²)

Occupants

Building Age

Building Type

Climate Zone

Average Temperature

Rainfall

Heating Degree Days

Cooling Degree Days

Insulation Score

Appliance Count

Solar Installed

[ Predict EUI ]

---
Predicted EUI

Efficiency Rating

Top Influencing Features
---
```

## Notes

- The project is modular and runnable inside VS Code.
- The main script automatically creates required folders if they are missing.
- If you want to explore a front-end later, the README blueprint can be used as the basis for a simple dashboard or form-based UI.
