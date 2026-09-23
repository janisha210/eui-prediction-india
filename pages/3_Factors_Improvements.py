from __future__ import annotations

import streamlit as st

from ui_shared import apply_styles, get_feature_importance, get_session_input, get_session_prediction, render_page_header
from urban_energy_app import suggest_improvements


st.set_page_config(page_title="Factors + Improvements", page_icon="3️⃣", layout="wide")


apply_styles()
render_page_header(
    "Factors and Improvements",
    "Review the strongest factors behind the prediction and the practical changes that can improve the building's energy situation.",
)

input_payload = get_session_input()
prediction = get_session_prediction()

if prediction is None or not input_payload:
    st.info("No analysis yet. Go to All Factors, submit the form, then return here.")
else:
    feature_importance = get_feature_importance().head(10)
    recommendations = suggest_improvements(input_payload)
    top_recommendation = recommendations[0]

    st.subheader("Top Influencing Factors")
    st.dataframe(feature_importance, use_container_width=True, hide_index=True)

    st.subheader("What Can Be Done To Improve")
    st.write(f"**{top_recommendation['title']}**")
    st.write(f"**What to do:** {top_recommendation['what_to_do']}")
    st.write(f"**What not to do:** {top_recommendation['what_not_to_do']}")
    st.write(f"**Why it helps:** {top_recommendation['why_it_helps']}")

    st.subheader("Current Input Snapshot")
    st.json(input_payload)

    if st.button("Back to EUI + Rating"):
        st.switch_page("pages/2_EUI_Rating.py")
