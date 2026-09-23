from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from urban_energy_app import (
    APARTMENT_MODEL_FILE,
    FEATURE_IMPORTANCE_FILE,
    ROW_HOUSE_MODEL_FILE,
    efficiency_rating,
    load_model,
    model_path_for_building_type,
    predict_eui,
    suggest_improvements,
)


def apply_styles() -> None:
    """Add the shared application styling."""

    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at top left, #0f172a 0%, #111827 45%, #1f2937 100%);
                color: #f9fafb;
            }
            [data-testid="stMetric"] {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 18px;
                padding: 1rem;
            }
            .hero {
                padding: 1.6rem 1.8rem;
                border-radius: 24px;
                background: linear-gradient(135deg, rgba(14, 165, 233, 0.18), rgba(16, 185, 129, 0.12));
                border: 1px solid rgba(148, 163, 184, 0.2);
                margin-bottom: 1.25rem;
            }
            .hero h1 {
                margin: 0;
                color: #f8fafc;
                font-size: 2.2rem;
            }
            .hero p {
                margin-top: 0.55rem;
                color: #cbd5e1;
                font-size: 1rem;
            }
            .panel {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 20px;
                padding: 1rem 1.1rem;
            }
            .small-note {
                color: #cbd5e1;
                font-size: 0.92rem;
                margin-bottom: 1rem;
            }
            .range-card {
                background: rgba(15, 23, 42, 0.7);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 18px;
                padding: 0.8rem 0.95rem;
                margin-bottom: 0.7rem;
            }
            .range-card strong {
                color: #f8fafc;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_model_signature(building_type: str = "Apartment") -> float:
    """Return a lightweight signature that changes whenever the saved model changes."""

    model_file = APARTMENT_MODEL_FILE if building_type == "Apartment" else ROW_HOUSE_MODEL_FILE
    if model_file.exists():
        return model_file.stat().st_mtime
    return 0.0


@st.cache_resource
def get_model(model_signature: float, building_type: str) -> Any:
    """Load a trained model, training one automatically if needed."""

    return load_model(model_path_for_building_type(building_type))


@st.cache_data
def get_feature_importance() -> pd.DataFrame:
    """Load saved feature importance results, generating them if missing."""

    if not FEATURE_IMPORTANCE_FILE.exists():
        raise FileNotFoundError(f"Missing feature importance file: {FEATURE_IMPORTANCE_FILE.name}")
    return pd.read_csv(FEATURE_IMPORTANCE_FILE)


def eui_bands() -> List[Dict[str, str]]:
    """Return the EUI interpretation bands used by the app."""

    return [
        {"range": "0 - 30", "rating": "Excellent", "meaning": "Very efficient building performance"},
        {"range": "30 - 45", "rating": "Good", "meaning": "Efficient and close to ideal"},
        {"range": "45 - 60", "rating": "Fair", "meaning": "Moderate energy use; improvement possible"},
        {"range": "60 - 80", "rating": "Poor", "meaning": "High consumption; investigate upgrades"},
        {"range": "100+", "rating": "Very Poor", "meaning": "Very high energy intensity"},
    ]


def get_session_input() -> Dict[str, Any]:
    """Return the latest user input stored in session state."""

    return st.session_state.get("latest_input", {})


def get_session_prediction() -> Optional[float]:
    """Return the latest predicted EUI stored in session state."""

    prediction = st.session_state.get("latest_prediction")
    return float(prediction) if prediction is not None else None


def get_session_floor_area() -> Optional[float]:
    """Return the floor area stored separately from model features."""

    floor_area = st.session_state.get("floor_area_m2")
    return float(floor_area) if floor_area is not None else None


def save_session_result(
    input_payload: Dict[str, Any],
    prediction: float,
    floor_area_m2: float,
    building_type: str,
) -> None:
    """Persist the most recent analysis in session state."""

    st.session_state["latest_input"] = input_payload
    st.session_state["latest_prediction"] = float(prediction)
    st.session_state["floor_area_m2"] = float(floor_area_m2)
    st.session_state["building_type"] = building_type


def build_input_payload() -> Dict[str, Any]:
    """Render the shared input form and return the submitted payload."""

    with st.form("eui_input_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            floor_area_m2 = st.number_input("Floor Area (m²)", min_value=1.0, value=150.0, step=1.0)
            building_type = st.selectbox("Building Type", ["Apartment", "Independent/Row House"])
            ac_count = st.number_input("Number of Air Conditioners", min_value=0, value=1, step=1)
            building_age_yrs = st.number_input("Building Age (years)", min_value=0.0, value=10.0, step=1.0)

        with col2:
            cdd = st.number_input("Cooling Degree Days", min_value=0.0, value=1800.0, step=10.0)
            ens_compliant = st.toggle("Eco-Niwas Samhita Compliant", value=False)
            tv_usage_hrs_day = st.number_input("TV Usage (hrs/day)", min_value=0.0, value=3.0, step=0.5)

        with col3:
            if building_type == "Independent/Row House":
                geyser_count = st.number_input("Number of Geysers", min_value=0, value=1, step=1)
                household_size = st.number_input("Household Size", min_value=1, value=4, step=1)
                uses_biomass = st.toggle("Uses Biomass Fuel", value=False)
                has_high_ceiling = st.toggle("Has High Ceiling", value=False)
                has_solar_wh = st.toggle("Has Solar Water Heater", value=False)
                uses_lpg_cooking = st.toggle("Uses LPG for Cooking", value=True)

        submitted = st.form_submit_button("Analyze EUI")

    if not submitted:
        return {}

    if building_type == "Apartment":
        payload = {
            "AC_Count": int(ac_count),
            "CDD": float(cdd),
            "Building_Age_Yrs": float(building_age_yrs),
            "ENS_Compliant": bool(ens_compliant),
            "TV_Usage_Hrs_Day": float(tv_usage_hrs_day),
        }
    else:
        payload = {
            "AC_Count": int(ac_count),
            "Building_Age_Yrs": float(building_age_yrs),
            "Geyser_Count": int(geyser_count),
            "Household_Size": int(household_size),
            "Uses_Biomass": bool(uses_biomass),
            "TV_Usage_Hrs_Day": float(tv_usage_hrs_day),
            "Has_High_Ceiling": bool(has_high_ceiling),
            "Has_Solar_WH": bool(has_solar_wh),
            "CDD": float(cdd),
            "ENS_Compliant": bool(ens_compliant),
            "Uses_LPG_Cooking": bool(uses_lpg_cooking),
        }
    try:
        prediction = predict_eui(payload, building_type, model=get_model(get_model_signature(building_type), building_type))
    except FileNotFoundError as exc:
        st.error(f"{exc} Add the paper-trained XGBoost model to the models folder before predicting.")
        return {}
    save_session_result(payload, prediction, floor_area_m2, building_type)
    return payload


def render_page_header(title: str, subtitle: str) -> None:
    """Render a reusable page header."""

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_range_cards(prediction: float) -> None:
    """Show the EUI range bands and the current status."""

    bands = eui_bands()
    current_rating = efficiency_rating(prediction)
    st.subheader("EUI Rating Bands")
    st.write("Lower EUI is better. These ranges help interpret the predicted value.")

    for band in bands:
        highlight = band["rating"] == current_rating
        border_color = "rgba(34, 197, 94, 0.7)" if highlight else "rgba(148, 163, 184, 0.16)"
        st.markdown(
            f"""
            <div class="range-card" style="border-color: {border_color};">
                <strong>{band['rating']}</strong> | EUI {band['range']}<br />
                {band['meaning']}
            </div>
            """,
            unsafe_allow_html=True,
        )
