# EUI Calculation

EUI Calculation is a Streamlit web app for Energy Use Intensity (EUI) prediction in Indian urban residential buildings. It uses separate XGBoost models for Apartments and Independent/Row Houses with the exact filtered feature sets from the HDCMF research workflow.

**Live App:** [https://eui-prediction-india-ibneayfbsykcfxiedcyzk7.streamlit.app/](https://eui-prediction-india-ibneayfbsykcfxiedcyzk7.streamlit.app/)

## Project Overview

The app branches dynamically on Building Type. Floor Area is collected separately and is never passed to either model; it is used only to calculate estimated annual consumption.

```text
Estimated Annual Consumption (kWh) = Predicted EUI (kWh/m²/year) × Floor Area (m²)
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
- FastAPI, Uvicorn, and Pydantic for the optional API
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

## Model Feature Sets

`Floor Area (m²)` is a display-only conversion input and is excluded from model inference.

### Apartment

`AC_Count`, `CDD`, `Building_Age_Yrs`, `ENS_Compliant`, `TV_Usage_Hrs_Day`

### Independent/Row House

`AC_Count`, `Building_Age_Yrs`, `Geyser_Count`, `Household_Size`, `Uses_Biomass`, `TV_Usage_Hrs_Day`, `Has_High_Ceiling`, `Has_Solar_WH`, `CDD`, `ENS_Compliant`, `Uses_LPG_Cooking`

<!-- Legacy training-data schema retained below for reproducibility documentation. -->

## Legacy Training Data Schema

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

prediction = predict_eui(
  {
    "AC_Count": 1,
    "CDD": 1800,
    "Building_Age_Yrs": 10,
    "ENS_Compliant": False,
    "TV_Usage_Hrs_Day": 3,
  },
  "Apartment",
)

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
  "building_type": "Apartment",
  "features": {
    "AC_Count": 1,
    "CDD": 1800,
    "Building_Age_Yrs": 10,
    "ENS_Compliant": false,
    "TV_Usage_Hrs_Day": 3
  }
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

The UI includes a separate Floor Area field, followed by the exact filtered feature set for the selected building type.

The dashboard outputs:

- Predicted EUI
- Efficiency Rating
- Estimated Annual Consumption
- Suggested Improvements

This tool implements the HDCMF (Harmonized Data Crosswalk and Modeling Framework) pipeline described in the accompanying research paper. Because formal access to India's constituent microdata sources (HCES, Census, IRES, IMD) was still being finalized at the time of writing, the underlying XGBoost models were trained on a physics-informed synthetic baseline — data generated to match published national and BEE climate-zone summary statistics, with EUI values constructed from established building-physics relationships (cooling load scaling with AC ownership and cooling degree days; age- and envelope-driven heating/cooling penalties). The pipeline is designed to be re-run without structural changes once live microdata becomes available. Predictions here should be read as a demonstration of a validated methodology, not as empirically grounded estimates for any individual building.

The app stores the latest analysis in session state so you can enter the inputs once and move through the pages without retyping.

The landing file is [streamlit_ui.py](streamlit_ui.py), and the three app pages live in the [pages](pages) folder.

## Deploy To Streamlit Community Cloud

**Live deployment:** [https://eui-prediction-india-ibneayfbsykcfxiedcyzk7.streamlit.app/](https://eui-prediction-india-ibneayfbsykcfxiedcyzk7.streamlit.app/)

1. Push this project to a GitHub repository, for example `janisha210/eui-calculation`.
2. Open [share.streamlit.io](https://share.streamlit.io) and choose **New app**.
3. Select the repository, branch, and `streamlit_ui.py` as the main file.
4. Deploy. The included `.streamlit/config.toml` enables headless hosting and disables usage-statistics collection.

The trained JSON models in `models/` must be committed to the repository so predictions work after deployment.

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
