import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_resource
def load_artifacts():
    """Load the actual trained classifier, regressor, regression scaler, and preprocessing metadata."""
    required = [
        "models/best_classifier_rf.pkl",
        "models/best_regressor_lr.pkl",
        "models/scaler_reg.pkl",
        "models/preprocessing_meta.pkl",
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s): {', '.join(missing)}. "
            "Setup instructions: (1) Place `finance_credit_risk.csv` in the project root, "
            "(2) Run `finance_ML_Project_WORK.ipynb` to generate the trained `.pkl` models and scaler."
        )

    clf_model = joblib.load("models/best_classifier_rf.pkl")
    reg_model = joblib.load("models/best_regressor_lr.pkl")
    scaler_reg = joblib.load("models/scaler_reg.pkl")
    meta = joblib.load("models/preprocessing_meta.pkl")
    return clf_model, reg_model, scaler_reg, meta


def _assign_years_employed_bin(years_employed: float, bin_edges: np.ndarray) -> str:
    labels = ["Low", "Medium", "High", "Very High"]
    clipped = float(np.clip(years_employed, bin_edges[0], bin_edges[-1]))
    bin_idx = int(np.searchsorted(bin_edges[1:-1], clipped, side="right"))
    return labels[min(bin_idx, 3)]


def build_feature_row(user_inputs: dict, meta: dict) -> pd.DataFrame:
    """
    Convert raw applicant inputs into the exact 38-feature DataFrame expected by
    both best_classifier_rf.pkl and best_regressor_lr.pkl, preserving exact column order.
    """
    feature_columns = meta["feature_columns"]
    bin_edges = meta["years_employed_bins"]

    row = {col: 0.0 for col in feature_columns}

    # Direct numeric features
    numeric_keys = [
        "age",
        "years_employed",
        "credit_score",
        "existing_loans_count",
        "loan_amount_requested",
        "loan_term_months",
        "interest_rate",
        "debt_to_income_ratio",
        "num_credit_inquiries_last_6m",
        "late_payments_last_12m",
        "collateral_value",
        "num_dependents",
        "account_tenure_years",
        "previous_default_flag",
        "macroeconomic_index",
        "annual_income",
        "days_since_reference",
    ]
    for key in numeric_keys:
        if key in row:
            row[key] = float(user_inputs[key])

    # Engineered ratio features (exact notebook formulas)
    row["loan_to_income_ratio"] = float(user_inputs["loan_amount_requested"]) / (float(user_inputs["annual_income"]) + 1.0)
    row["collateral_coverage_ratio"] = float(user_inputs["collateral_value"]) / (float(user_inputs["loan_amount_requested"]) + 1.0)

    # Quantile bin for years_employed (drop_first='Low')
    emp_bin = _assign_years_employed_bin(float(user_inputs["years_employed"]), bin_edges)
    if emp_bin != "Low":
        bin_col = f"years_employed_bin_{emp_bin}"
        if bin_col in row:
            row[bin_col] = 1.0

    # One-hot encoded categoricals (drop_first=True)
    cat_mappings = {
        "employment_type": user_inputs["employment_type"],
        "region": user_inputs["region"],
        "marital_status": user_inputs["marital_status"],
        "education_level": user_inputs["education_level"],
        "application_channel": user_inputs["application_channel"],
    }
    for prefix, val in cat_mappings.items():
        dummy_col = f"{prefix}_{val}"
        if dummy_col in row:
            row[dummy_col] = 1.0

    return pd.DataFrame([row], columns=feature_columns)
