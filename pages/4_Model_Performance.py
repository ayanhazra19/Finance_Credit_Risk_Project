import plotly.express as px
import streamlit as st
from utils.ui import get_classification_metrics, get_plotly_template, get_regression_metrics, setup_page

st.set_page_config(page_title="Model Performance | CREDITIQ", page_icon="⚖️", layout="wide")

setup_page(
    title="Model Performance",
    subtitle="Verified held-out test-set benchmarks across all 6 required Machine Learning algorithm families",
)

clf_df = get_classification_metrics()
reg_df = get_regression_metrics()

st.markdown("### 1. Classification Models (`loan_default`)")
st.caption("Applicable Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC")
st.dataframe(
    clf_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
        "ROC-AUC": "{:.4f}",
    }),
    width="stretch",
    hide_index=True,
)

tpl = get_plotly_template()
metric_choice = st.selectbox(
    "Select Classification Metric to Visualize",
    ["F1-Score", "Recall", "ROC-AUC", "Precision", "Accuracy"],
)
fig_clf = px.bar(
    clf_df.sort_values(metric_choice, ascending=True),
    x=metric_choice,
    y="Model",
    orientation="h",
    color=metric_choice,
    color_continuous_scale="Tealgrn",
    title=f"Classification Comparison by {metric_choice}",
    template=tpl,
)
fig_clf.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig_clf, width="stretch")

st.markdown("---")
st.markdown("### 2. Regression Models (`credit_risk_score`)")
st.caption("Applicable Metrics: R², RMSE, MAE")
st.dataframe(
    reg_df.style.format({"R²": "{:.4f}", "RMSE": "{:.4f}", "MAE": "{:.4f}"}),
    width="stretch",
    hide_index=True,
)

c1, c2 = st.columns(2)
with c1:
    fig_r2 = px.bar(
        reg_df.sort_values("R²", ascending=True),
        x="R²",
        y="Model",
        orientation="h",
        title="Regression Comparison by R² (Higher is Better)",
        color="R²",
        color_continuous_scale="Blues",
        template=tpl,
    )
    fig_r2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_r2, width="stretch")

with c2:
    fig_rmse = px.bar(
        reg_df.sort_values("RMSE", ascending=False),
        x="RMSE",
        y="Model",
        orientation="h",
        title="Regression Comparison by RMSE (Lower is Better)",
        color="RMSE",
        color_continuous_scale="OrRd",
        template=tpl,
    )
    fig_rmse.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_rmse, width="stretch")

st.warning(
    "**Honest Gap Analysis:** Due to high stochastic noise in the synthetic dataset and an 80.26% / 19.74% "
    "class imbalance, default-threshold (0.50) models under-predict defaults. Balancing class weights improves "
    "Recall from `0.0046` to `0.5185` (Logistic Regression Balanced) and `0.4074` (Tuned Balanced Random Forest)."
)
