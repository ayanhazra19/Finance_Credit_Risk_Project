import plotly.graph_objects as go
import streamlit as st
from utils.data_loader import get_cleaned_data
from utils.preprocessing import build_feature_row, load_artifacts
from utils.ui import get_plotly_template, render_applicant_form, setup_page

st.set_page_config(page_title="Loan Default Prediction | CREDITIQ", page_icon="🛡️", layout="wide")

setup_page(
    title="Loan Default Prediction",
    subtitle="Real-time underwriting classification using the trained Tuned Balanced Random Forest model",
)

try:
    df_clean = get_cleaned_data()
    clf_model, _, _, meta = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model or dataset: {exc}")
    st.stop()

threshold = st.slider(
    "Decision Threshold (Default Classification Cutoff)",
    min_value=0.10, max_value=0.90, value=0.50, step=0.05,
    help="Lower thresholds (e.g. 0.35–0.40) catch more defaults (higher Recall) at the cost of more false alarms.",
)

submitted, user_inputs = render_applicant_form("clf", df_clean)

if submitted:
    try:
        X_input = build_feature_row(user_inputs, meta)
        proba = clf_model.predict_proba(X_input)[0]
        default_prob = float(proba[1])
        non_default_prob = float(proba[0])
        pred_class = 1 if default_prob >= threshold else 0

        if default_prob < 0.35:
            risk_cat, css_class, color = "Low Risk", "result-low", "#10B981"
        elif default_prob < 0.60:
            risk_cat, css_class, color = "Medium Risk", "result-medium", "#F59E0B"
        else:
            risk_cat, css_class, color = "High Risk", "result-high", "#EF4444"

        pred_label = "Default (1)" if pred_class == 1 else "Non-Default (0)"

        st.markdown(
            f"""
            <div class="result-card {css_class}">
                <h2 style="margin:0; color:{color};">{pred_label} — {risk_cat}</h2>
                <p style="margin:0.4rem 0 0;">
                    Predicted Default Probability: <strong>{default_prob * 100:.2f}%</strong> |
                    Non-Default Probability: <strong>{non_default_prob * 100:.2f}%</strong> |
                    Threshold: <strong>{threshold:.2f}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2, r3 = st.columns(3)
        r1.metric("Prediction", pred_label)
        r2.metric("Default Probability", f"{default_prob * 100:.2f}%")
        r3.metric("Risk Category", risk_cat)

        fig_bar = go.Figure(
            go.Bar(
                x=[non_default_prob * 100, default_prob * 100],
                y=["Non-Default (0)", "Default (1)"],
                orientation="h",
                marker_color=["#10B981", "#EF4444"],
                text=[f"{non_default_prob * 100:.1f}%", f"{default_prob * 100:.1f}%"],
                textposition="auto",
            )
        )
        fig_bar.update_layout(
            title="Class Probability Breakdown",
            xaxis_title="Probability (%)",
            xaxis=dict(range=[0, 100]),
            height=260,
            template=get_plotly_template(),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_bar, width="stretch")

        with st.expander("View Engineered Model Input Vector (38 Features)"):
            st.dataframe(X_input, width="stretch")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
