import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils.data_loader import get_cleaned_data
from utils.preprocessing import build_feature_row, load_artifacts
from utils.ui import get_plotly_template, render_applicant_form, setup_page

st.set_page_config(page_title="Credit Risk Scoring | CREDITIQ", page_icon="📈", layout="wide")

setup_page(
    title="Credit Risk Scoring",
    subtitle="Continuous 0–100 credit risk index powered by the trained Linear Regression & StandardScaler pipeline",
)

try:
    df_clean = get_cleaned_data()
    _, reg_model, scaler_reg, meta = load_artifacts()
except Exception as exc:
    st.error(f"Could not load regression artifacts: {exc}")
    st.stop()

submitted, user_inputs = render_applicant_form("reg", df_clean)

if submitted:
    try:
        X_input = build_feature_row(user_inputs, meta)
        X_scaled = pd.DataFrame(scaler_reg.transform(X_input), columns=X_input.columns)
        raw_score = float(reg_model.predict(X_scaled)[0])
        score_clipped = float(np.clip(raw_score, 0.0, 100.0))

        if score_clipped < 35:
            tier, explanation = "Low Risk Band (0–35)", "Applicant profile aligns with lower estimated credit risk."
        elif score_clipped < 60:
            tier, explanation = "Moderate Risk Band (35–60)", "Applicant sits in the mid-tier risk range; standard underwriting review advised."
        else:
            tier, explanation = "Elevated Risk Band (60–100)", "Applicant exhibits elevated risk signals (e.g., high DTI, prior default, or lower credit score)."

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Credit Risk Score", f"{score_clipped:.2f} / 100")
        c2.metric("Portfolio Average", f"{df_clean['credit_risk_score'].mean():.2f} / 100")
        c3.metric("Risk Tier", tier)

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=score_clipped,
                delta={"reference": float(df_clean["credit_risk_score"].mean())},
                title={"text": "Predicted Credit Risk Score (0–100 Scale)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#38BDF8"},
                    "steps": [
                        {"range": [0, 35], "color": "rgba(16, 185, 129, 0.35)"},
                        {"range": [35, 60], "color": "rgba(245, 158, 11, 0.35)"},
                        {"range": [60, 100], "color": "rgba(239, 68, 68, 0.35)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            height=360,
            template=get_plotly_template(),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, width="stretch")

        st.info(f"**Interpretation:** {explanation} (Raw model output: `{raw_score:.2f}`).")
    except Exception as exc:
        st.error(f"Scoring failed: {exc}")
