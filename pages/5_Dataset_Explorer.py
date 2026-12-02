import pandas as pd
import plotly.express as px
import streamlit as st
from utils.data_loader import get_cleaned_data, load_raw_data
from utils.ui import get_plotly_template, setup_page

st.set_page_config(page_title="Dataset Explorer | CREDITIQ", page_icon="🗂️", layout="wide")

setup_page(
    title="Dataset Explorer",
    subtitle="Inspect raw data quality, missingness audit, interactive filtering, and download the cleaned dataset",
)

try:
    df_raw = load_raw_data()
    df_clean = get_cleaned_data()
except FileNotFoundError:
    st.warning(
        "Dataset `finance_credit_risk.csv` was not found in the project root. "
        "Place `finance_credit_risk.csv` in `Finance_Credit_Risk_Project/` and refresh to explore and export the dataset."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(["Interactive Filtered Explorer", "Column Schema & Summary", "Raw Missingness Audit"])

with tab1:
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        regions = st.multiselect("Region", sorted(df_clean["region"].unique()), default=sorted(df_clean["region"].unique()))
    with f2:
        emp_types = st.multiselect("Employment Type", sorted(df_clean["employment_type"].unique()), default=sorted(df_clean["employment_type"].unique()))
    with f3:
        def_filter = st.selectbox("Loan Default", ["All", "Non-Default (0)", "Default (1)"])
    with f4:
        cs_range = st.slider("Credit Score Range", 300, 900, (300, 900))

    filtered = df_clean[
        df_clean["region"].isin(regions)
        & df_clean["employment_type"].isin(emp_types)
        & df_clean["credit_score"].between(cs_range[0], cs_range[1])
    ]
    if def_filter == "Non-Default (0)":
        filtered = filtered[filtered["loan_default"] == 0]
    elif def_filter == "Default (1)":
        filtered = filtered[filtered["loan_default"] == 1]

    st.metric("Filtered Rows", f"{len(filtered):,} / {len(df_clean):,}")
    st.dataframe(filtered.head(200), width="stretch")

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Cleaned Dataset (CSV)",
        data=csv_bytes,
        file_name="finance_credit_risk_cleaned.csv",
        mime="text/csv",
        type="primary",
    )

with tab2:
    schema_df = pd.DataFrame({
        "Column": df_clean.columns,
        "Data Type": [str(t) for t in df_clean.dtypes],
        "Unique Values": [int(df_clean[c].nunique()) for c in df_clean.columns],
        "Missing After Cleaning": [int(df_clean[c].isna().sum()) for c in df_clean.columns],
    })
    st.dataframe(schema_df, width="stretch", hide_index=True)

with tab3:
    raw_missing = pd.DataFrame({
        "Column": df_raw.columns,
        "Missing Count": df_raw.isna().sum().values,
        "Missing (%)": (df_raw.isna().sum().values / len(df_raw) * 100).round(2),
    })
    raw_missing = raw_missing[raw_missing["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
    st.dataframe(raw_missing, width="stretch", hide_index=True)
    fig_miss = px.bar(
        raw_missing,
        x="Column",
        y="Missing (%)",
        title="Missing Values in Raw Dataset (Before Imputation)",
        color="Missing (%)",
        color_continuous_scale="Reds",
        template=get_plotly_template(),
    )
    fig_miss.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_miss, width="stretch")
