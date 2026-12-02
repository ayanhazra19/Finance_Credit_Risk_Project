import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer


def _clean_currency(val):
    if pd.isna(val):
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    return float(cleaned) if cleaned not in ("", "-", ".") else np.nan


@st.cache_data
def load_raw_data(path: str = "finance_credit_risk.csv") -> pd.DataFrame:
    """Load the raw dataset read-only without modifying the source CSV."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


@st.cache_data
def get_cleaned_data(path: str = "finance_credit_risk.csv") -> pd.DataFrame:
    """Apply the exact cleaning and feature engineering pipeline from finance_ML_Project_WORK.ipynb."""
    df = load_raw_data(path).copy()
    df = df.drop_duplicates().reset_index(drop=True)

    # Clean currency-formatted text in annual_income
    annual_income_clean = df["annual_income"].apply(_clean_currency)
    df = df.drop(columns=["annual_income"])
    df["annual_income"] = annual_income_clean

    # Standardize categorical text and fix spelling typos
    for col in ["employment_type", "region"]:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip().str.title())
    df["marital_status"] = df["marital_status"].replace({"Marreid": "Married", "Singel": "Single"})

    # Impute missing values (median for numeric, most_frequent for categorical)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = ["employment_type", "education_level", "marital_status", "region", "application_channel"]
    df[num_cols] = SimpleImputer(strategy="median").fit_transform(df[num_cols])
    df[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(df[cat_cols])

    # Remove physically impossible age/credit_score records (<1%) and IQR-cap credit_score
    df = df[~((df["age"] < 18) | (df["age"] > 100) | (df["credit_score"] < 300) | (df["credit_score"] > 900))].reset_index(drop=True)
    q1_cs, q3_cs = df["credit_score"].quantile(0.25), df["credit_score"].quantile(0.75)
    iqr_cs = q3_cs - q1_cs
    df["credit_score"] = df["credit_score"].clip(
        lower=max(300.0, q1_cs - 1.5 * iqr_cs),
        upper=min(900.0, q3_cs + 1.5 * iqr_cs),
    )

    # Parse mixed-format dates and extract days_since_reference
    df["date_of_application"] = pd.to_datetime(df["date_of_application"], format="mixed", errors="coerce")
    if df["date_of_application"].isna().sum() > 0:
        df["date_of_application"] = df["date_of_application"].fillna(df["date_of_application"].median())
    df["days_since_reference"] = (df["date_of_application"].max() - df["date_of_application"]).dt.days
    df = df.drop(columns=["date_of_application"])

    # Engineered features
    df["loan_to_income_ratio"] = df["loan_amount_requested"] / (df["annual_income"] + 1)
    df["collateral_coverage_ratio"] = df["collateral_value"] / (df["loan_amount_requested"] + 1)
    df["loan_default"] = df["loan_default"].astype(int)
    return df
