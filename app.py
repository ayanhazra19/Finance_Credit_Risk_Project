import streamlit as st
from utils.data_loader import get_cleaned_data, load_raw_data
from utils.preprocessing import load_artifacts
from utils.ui import setup_page

st.set_page_config(
    page_title="CREDITIQ — Intelligent Credit Risk Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

setup_page(
    title="CREDITIQ — Intelligent Credit Risk Analytics",
    subtitle="End-to-End Machine Learning Capstone Platform for Loan Default Prediction & Credit Risk Scoring",
)

try:
    df_raw = load_raw_data()
    df_clean = get_cleaned_data()
    clf_model, reg_model, scaler_reg, meta = load_artifacts()
except Exception as exc:
    st.error(f"Initialization Error: {exc}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw Applications", f"{len(df_raw):,}")
c2.metric("Cleaned Applications", f"{len(df_clean):,}")
c3.metric("Default Rate", f"{df_clean['loan_default'].mean() * 100:.2f}%")
c4.metric("Avg Credit Risk Score", f"{df_clean['credit_risk_score'].mean():.2f} / 100")

st.markdown("### Platform Modules")
m1, m2, m3 = st.columns(3)
with m1:
    st.info(
        "**1. Executive Dashboard**\n\n"
        "Portfolio KPIs, default distribution, credit risk score distribution, and model summary."
    )
    st.info(
        "**4. Model Performance**\n\n"
        "Verified benchmark comparison across all 6 ML algorithm families (Classification & Regression)."
    )
with m2:
    st.info(
        "**2. Loan Default Prediction**\n\n"
        "Interactive underwriting predictor powered by the trained Tuned Balanced Random Forest Classifier."
    )
    st.info(
        "**5. Dataset Explorer**\n\n"
        "Inspect raw vs. cleaned schema, missingness audit, interactive filters, and CSV export."
    )
with m3:
    st.info(
        "**3. Credit Risk Scoring**\n\n"
        "Continuous 0–100 credit risk index powered by the trained Linear Regression & StandardScaler pipeline."
    )
    st.success(
        "**Artifacts Loaded**\n\n"
        f"- Classifier: `{type(clf_model).__name__}` ({len(meta['feature_columns'])} features)\n"
        f"- Regressor: `{type(reg_model).__name__}` + `StandardScaler`"
    )

st.markdown("---")
st.caption(
    "Academic Capstone Prototype — Built on `finance_credit_risk.csv` and `finance_ML_Project_WORK.ipynb`. "
    "Not intended for real-world automated lending decisions."
)
