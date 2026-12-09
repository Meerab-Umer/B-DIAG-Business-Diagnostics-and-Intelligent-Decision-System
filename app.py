"""B-DIAG — Business Diagnostics and Intelligent Decision System (Streamlit Entrypoint)."""

from __future__ import annotations

import streamlit as st

from database.db_manager import DatabaseManager
from llm.provider_manager import ProviderManager
from ui.pages import (
    render_agents_workspace,
    render_eda_page,
    render_final_report,
    render_historical_analysis,
    render_home_dashboard,
    render_customer_needs,
    render_ml_predictions,
    render_problem_detection,
    render_root_cause,
    render_strategy_comparison,
    render_upload_data,
)

PAGES = {
    "Home Dashboard": render_home_dashboard,
    "Customer Needs & Demand Intelligence": render_customer_needs,
    "Upload Business Data": render_upload_data,
    "Historical Data Analysis": render_historical_analysis,
    "Exploratory Data Analysis": render_eda_page,
    "Business Problem Detection": render_problem_detection,
    "Root Cause Analysis": render_root_cause,
    "Machine Learning and Predictions": render_ml_predictions,
    "AI Agents Workspace": render_agents_workspace,
    "Strategy Comparison": render_strategy_comparison,
    "Final Business Report": render_final_report,
}


def _init_session_state() -> None:
    if "db_manager" not in st.session_state:
        st.session_state["db_manager"] = DatabaseManager()
    if "provider_manager" not in st.session_state:
        st.session_state["provider_manager"] = ProviderManager()
    if "business_domain" not in st.session_state:
        st.session_state["business_domain"] = "Retail Business"
    if "use_ollama" not in st.session_state:
        st.session_state["use_ollama"] = False
    if "ollama_model" not in st.session_state:
        st.session_state["ollama_model"] = None


def main() -> None:
    """Configure Streamlit page, sidebar controls, and route to active diagnostic view."""
    st.set_page_config(
        page_title="B-DIAG — Business Diagnostics AI",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()

    with st.sidebar:
        st.markdown("## 📊 B-DIAG F25")
        st.caption("Business Diagnostics & Intelligent Decision System")
        st.divider()

        selected_page = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()

        st.session_state["business_domain"] = st.selectbox(
            "Business Domain",
            [
                "Retail Business",
                "Finance and Financial Operations",
                "General Business Operations",
            ],
        )

        st.subheader("Reasoning Engine (100% Free)")
        pm: ProviderManager = st.session_state["provider_manager"]
        ollama_status = pm.get_ollama_status()

        if ollama_status.available and ollama_status.installed_models:
            st.success(f"Ollama online ({len(ollama_status.installed_models)} model(s))")
            use_ollama = st.checkbox("Enable Local Ollama LLM Reasoning", value=st.session_state["use_ollama"])
            st.session_state["use_ollama"] = use_ollama
            if use_ollama:
                st.session_state["ollama_model"] = st.selectbox(
                    "Select Installed Model",
                    ollama_status.installed_models,
                )
        elif ollama_status.available:
            st.warning("Ollama online, but no models installed.")
            st.session_state["use_ollama"] = False
            with st.expander("Install a Free Local Model"):
                st.code("ollama pull llama3.2", language="bash")
        else:
            st.info("Mode: **Python Reasoning Engine** (Offline / Zero-API)")
            st.session_state["use_ollama"] = False
            with st.expander("Optional: Setup Local Ollama"):
                st.text(ollama_status.install_instructions)

        ctx = st.session_state.get("analysis_context")
        if ctx is not None:
            st.divider()
            st.caption(f"Active Dataset: **{ctx.dataset_name}**")
            st.caption(f"Verification: **{ctx.verification_results.get('verdict', 'Pending')}**")

    PAGES[selected_page]()


if __name__ == "__main__":
    main()
