from __future__ import annotations

import streamlit as st

from ui_shared import apply_styles, get_session_input, get_session_prediction, render_page_header, render_range_cards
from urban_energy_app import efficiency_rating


st.set_page_config(page_title="EUI + Rating", page_icon="2️⃣", layout="wide")


apply_styles()
render_page_header(
    "EUI Result",
    "See the predicted EUI, the efficiency rating, and the range band that the prediction falls into.",
)

prediction = get_session_prediction()
input_payload = get_session_input()

if prediction is None or not input_payload:
    st.info("No analysis yet. Go to All Factors, submit the form, then return here.")
else:
    rating = efficiency_rating(prediction)
    efficiency_score = 100 - min(100.0, max(0.0, prediction))
    prediction_help = (
        "This model was trained on a physics-informed synthetic dataset calibrated "
        "to published national and BEE climate-zone statistics — not on live "
        "household survey data (HCES/Census/IRES/IMD). Treat results as a "
        "methodology demonstration rather than an empirical estimate for a specific "
        "building."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted EUI ⓘ", f"{prediction:.2f}", help=prediction_help)
    col2.metric("Efficiency Rating", rating)
    col3.metric("Efficiency Score", f"{efficiency_score:.0f}/100")

    st.caption("Predictions are based on a physics-informed synthetic baseline model, not live government survey data.")
    st.progress(min(1.0, max(0.0, efficiency_score / 100.0)))
    st.caption("Higher efficiency score means lower energy intensity.")
    render_range_cards(prediction)

    nav_col1, nav_col2 = st.columns(2)
    if nav_col1.button("Back to All Factors", use_container_width=True):
        st.switch_page("pages/1_All_Factors.py")
    if nav_col2.button("Go to Improvements", use_container_width=True):
        st.switch_page("pages/3_Factors_Improvements.py")
