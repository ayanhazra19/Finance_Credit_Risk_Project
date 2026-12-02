import plotly.express as px
import streamlit as st
from utils.data_loader import get_cleaned_data, load_raw_data
from utils.ui import get_classification_metrics, get_plotly_template, get_regression_metrics, setup_page

st.set_page_config(page_title="Executive Dashboard | CREDITIQ", page_icon="📊", layout="wide")

setup_page(
    title="Executive Dashboard",
    subtitle="Portfolio-wide credit risk overview, target distributions, and model performance summary",
)

try:
    df_raw = load_raw_data()
    df_clean = get_cleaned_data()
except FileNotFoundError:
    st.warning(
        "Dataset `finance_credit_risk.csv` was not found in the project root. "
        "Place `finance_credit_risk.csv` in `Finance_Credit_Risk_Project/` and refresh to view live portfolio charts."
    )
    st.stop()

# Interactive Portfolio Filter
f1, f2 = st.columns(2)
with f1:
    selected_regions = st.multiselect(
        "Filter by Geographic Region",
        sorted(df_clean["region"].unique()),
        default=sorted(df_clean["region"].unique()),
    )
with f2:
    selected_channels = st.multiselect(
        "Filter by Application Channel",
        sorted(df_clean["application_channel"].unique()),
        default=sorted(df_clean["application_channel"].unique()),
    )

df_view = df_clean[
    df_clean["region"].isin(selected_regions) & df_clean["application_channel"].isin(selected_channels)
]
if df_view.empty:
    st.warning("No applications match the selected filters. Select at least one region and channel.")
    st.stop()

tpl = get_plotly_template()

# KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Applications", f"{len(df_view):,}", f"of {len(df_clean):,} cleaned")
default_rate = df_view["loan_default"].mean() * 100
k2.metric("Default Rate", f"{default_rate:.2f}%", f"{int(df_view['loan_default'].sum()):,} defaults")
k3.metric("Non-Default Rate", f"{100 - default_rate:.2f}%", f"{int((df_view['loan_default'] == 0).sum()):,} non-defaults")
k4.metric("Average Credit Risk Score", f"{df_view['credit_risk_score'].mean():.2f}", f"Range: {df_view['credit_risk_score'].min():.1f}–{df_view['credit_risk_score'].max():.1f}")

# Row 1 Charts: Default Distribution & Credit Risk Score Histogram
col1, col2 = st.columns(2)
with col1:
    default_counts = df_view["loan_default"].map({0: "Non-Default (0)", 1: "Default (1)"}).value_counts().reset_index()
    default_counts.columns = ["Status", "Count"]
    fig_def = px.pie(
        default_counts,
        names="Status",
        values="Count",
        hole=0.52,
        title="Default vs. Non-Default Distribution",
        color="Status",
        color_discrete_map={"Non-Default (0)": "#10B981", "Default (1)": "#EF4444"},
        template=tpl,
    )
    fig_def.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_def, width="stretch")

with col2:
    fig_score = px.histogram(
        df_view,
        x="credit_risk_score",
        nbins=30,
        title="Credit Risk Score Distribution (0–100)",
        color_discrete_sequence=["#38BDF8"],
        template=tpl,
    )
    fig_score.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Credit Risk Score",
        yaxis_title="Applications",
    )
    st.plotly_chart(fig_score, width="stretch")

# Row 2 Charts: Default Rate by Employment Type & Region
col3, col4 = st.columns(2)
with col3:
    emp_rates = (df_view.groupby("employment_type")["loan_default"].mean() * 100).reset_index()
    emp_rates.columns = ["Employment Type", "Default Rate (%)"]
    fig_emp = px.bar(
        emp_rates.sort_values("Default Rate (%)", ascending=True),
        x="Default Rate (%)",
        y="Employment Type",
        orientation="h",
        title="Default Rate by Employment Type",
        color="Default Rate (%)",
        color_continuous_scale="Tealgrn",
        template=tpl,
    )
    fig_emp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_emp, width="stretch")

with col4:
    reg_rates = (df_view.groupby("region")["loan_default"].mean() * 100).reset_index()
    reg_rates.columns = ["Region", "Default Rate (%)"]
    fig_reg = px.bar(
        reg_rates.sort_values("Default Rate (%)", ascending=False),
        x="Region",
        y="Default Rate (%)",
        title="Default Rate by Geographic Region",
        color="Default Rate (%)",
        color_continuous_scale="Blues",
        template=tpl,
    )
    fig_reg.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_reg, width="stretch")

# Dataset Overview & Model Performance Summary
st.markdown("### Model Performance Summary")
s1, s2 = st.columns(2)
with s1:
    st.caption("Top Classification Models (sorted by F1-Score)")
    st.dataframe(get_classification_metrics().head(4), width="stretch", hide_index=True)
with s2:
    st.caption("Regression Models (sorted by R²)")
    st.dataframe(get_regression_metrics(), width="stretch", hide_index=True)
