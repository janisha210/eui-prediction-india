import streamlit as st

from ui_shared import (
    apply_styles,
    build_input_payload,
    eui_bands,
    get_feature_importance,
    get_session_input,
    get_session_floor_area,
    get_session_prediction,
    render_page_header,
    render_range_cards,
)
from urban_energy_app import efficiency_rating, suggest_improvements


st.set_page_config(
    page_title="Urban Energy Use Intensity Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def set_page(page_name: str) -> None:
    """Switch the active page and rerun the app immediately."""

    st.session_state["active_page"] = page_name
    st.rerun()


def render_navigation() -> None:
    """Render app navigation buttons across the top."""

    current_page = st.session_state.get("active_page", "1. All Factors")
    nav_col1, nav_col2, nav_col3 = st.columns(3)

    if nav_col1.button("1. All Factors", use_container_width=True, disabled=current_page == "1. All Factors"):
        set_page("1. All Factors")
    if nav_col2.button("2. EUI + Rating", use_container_width=True, disabled=current_page == "2. EUI + Rating"):
        set_page("2. EUI + Rating")
    if nav_col3.button("3. Factors + Improvements", use_container_width=True, disabled=current_page == "3. Factors + Improvements"):
        set_page("3. Factors + Improvements")


def main() -> None:
    """Run the app with explicit in-app navigation."""

    apply_styles()
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "1. All Factors"

    st.title("Urban Energy Use Intensity Predictor")
    st.caption("Desktop-style app for analyzing building energy intensity")
    render_navigation()

    page = st.session_state["active_page"]

    if page == "1. All Factors":
        render_page_header(
            "All Factors",
            "Enter every building, climate, and energy factor here once. Then use the sidebar to inspect the result and recommendations.",
        )
        st.markdown('<div class="small-note">This page works like the input panel of a desktop app. Submit the form and the app will move to the next page automatically.</div>', unsafe_allow_html=True)
        payload = build_input_payload()
        if payload:
            st.success("Input saved. The app will move to EUI + Rating automatically.")
            st.session_state["active_page"] = "2. EUI + Rating"
            st.rerun()

    elif page == "2. EUI + Rating":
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
            floor_area = get_session_floor_area() or 0.0
            prediction_help = (
                "This model was trained on a physics-informed synthetic dataset calibrated "
                "to published national and BEE climate-zone statistics — not on live "
                "household survey data (HCES/Census/IRES/IMD). Treat results as a "
                "methodology demonstration rather than an empirical estimate for a specific "
                "building."
            )
            col1, col2, col3 = st.columns(3)
            col1.metric(
                "Predicted EUI (kWh/m²/year) ⓘ",
                f"{prediction:.2f}",
                help=prediction_help,
            )
            col2.metric("Efficiency Rating", rating)
            col3.metric("Estimated Annual Consumption (kWh)", f"{prediction * floor_area:,.0f}")
            st.caption("Predictions are based on a physics-informed synthetic baseline model, not live government survey data.")
            st.progress(min(1.0, max(0.0, efficiency_score / 100.0)))
            st.caption("Higher efficiency score means lower energy intensity.")
            render_range_cards(prediction)
            next_col1, next_col2 = st.columns(2)
            if next_col1.button("Back to All Factors", use_container_width=True):
                set_page("1. All Factors")
            if next_col2.button("Go to Improvements", use_container_width=True):
                set_page("3. Factors + Improvements")

    else:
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
            st.subheader("Top Influencing Factors")
            st.dataframe(feature_importance, use_container_width=True, hide_index=True)
            st.subheader("What Can Be Done To Improve")
            for item in recommendations:
                st.write(f"- {item}")
            st.subheader("Current Input Snapshot")
            st.json(input_payload)

            if st.button("Back to EUI + Rating"):
                set_page("2. EUI + Rating")


if __name__ == "__main__":
    main()
