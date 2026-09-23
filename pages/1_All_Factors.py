from __future__ import annotations

import streamlit as st

from ui_shared import apply_styles, build_input_payload, render_page_header


st.set_page_config(page_title="All Factors", page_icon="1️⃣", layout="wide")


apply_styles()
render_page_header(
    "All Factors",
    "Enter every building, climate, and energy factor here once. Then use the other pages to inspect the result and recommendations.",
)

st.markdown('<div class="small-note">This page works like the input panel of a desktop app. Submit the form, then move to the EUI and Improvements pages from the sidebar.</div>', unsafe_allow_html=True)

payload = build_input_payload()
if payload:
    st.success("Input saved. Open the EUI + Rating page or the Factors + Improvements page from the sidebar.")
    st.switch_page("pages/2_EUI_Rating.py")
