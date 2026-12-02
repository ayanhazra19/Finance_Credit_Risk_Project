import os
import pandas as pd
import streamlit as st


def setup_page(title: str, subtitle: str, badge: str = "CREDITIQ • Fintech Risk Suite"):
    """Apply dark fintech CSS styling and render a consistent page header."""
    css_path = os.path.join("assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="creditiq-header">
            <div class="creditiq-badge">{badge}</div>
            <h1 class="creditiq-title">{title}</h1>
            <p class="creditiq-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### CREDITIQ")
        st.caption("Intelligent Credit Risk Analytics")
        st.markdown("---")
        st.caption(
            "Academic ML Capstone Prototype\n\n"
            "Models: Tuned Balanced Random Forest (Classifier) & Linear Regression (Regressor)"
        )


def get_classification_metrics() -> pd.DataFrame:
    """Return exact verified classification metrics from finance_ML_Project_WORK.ipynb."""
    data = [
        {"Model": "Logistic Regression (Balanced)", "Family": "Logistic Regression", "Accuracy": 0.5782, "Precision": 0.2388, "Recall": 0.5185, "F1-Score": 0.3270, "ROC-AUC": 0.5906},
        {"Model": "Tuned Random Forest (Balanced)", "Family": "Random Forest", "Accuracy": 0.6441, "Precision": 0.2521, "Recall": 0.4074, "F1-Score": 0.3115, "ROC-AUC": 0.5889},
        {"Model": "Soft Voting Ensemble", "Family": "Ensemble (LR+RF+NB)", "Accuracy": 0.7200, "Precision": 0.2917, "Recall": 0.2917, "F1-Score": 0.2917, "ROC-AUC": 0.5921},
        {"Model": "Gaussian Naive Bayes", "Family": "Naive Bayes", "Accuracy": 0.7383, "Precision": 0.3077, "Recall": 0.2593, "F1-Score": 0.2814, "ROC-AUC": 0.5854},
        {"Model": "KNN Classifier (k=5)", "Family": "KNN", "Accuracy": 0.7841, "Precision": 0.3148, "Recall": 0.0787, "F1-Score": 0.1259, "ROC-AUC": 0.5067},
        {"Model": "Decision Tree (max_depth=6)", "Family": "Decision Tree", "Accuracy": 0.7823, "Precision": 0.2105, "Recall": 0.0370, "F1-Score": 0.0630, "ROC-AUC": 0.5767},
        {"Model": "Logistic Regression (Default)", "Family": "Logistic Regression", "Accuracy": 0.8015, "Precision": 0.3333, "Recall": 0.0046, "F1-Score": 0.0091, "ROC-AUC": 0.5893},
        {"Model": "Random Forest (Default)", "Family": "Random Forest", "Accuracy": 0.8024, "Precision": 0.0000, "Recall": 0.0000, "F1-Score": 0.0000, "ROC-AUC": 0.5735},
    ]
    return pd.DataFrame(data)


def render_applicant_form(key_prefix: str, df_clean: pd.DataFrame) -> tuple[bool, dict]:
    """Render a modular, validated applicant input form shared by Prediction & Scoring pages."""
    with st.form(key=f"{key_prefix}_form"):
        st.subheader("Applicant & Loan Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(df_clean["age"].median()), key=f"{key_prefix}_age")
            employment_type = st.selectbox(
                "Employment Type",
                sorted(df_clean["employment_type"].unique().tolist()),
                key=f"{key_prefix}_emp",
            )
            years_employed = st.number_input(
                "Years Employed", min_value=0.0, max_value=50.0,
                value=float(round(df_clean["years_employed"].median(), 1)), step=0.5, key=f"{key_prefix}_yemp"
            )
            annual_income = st.number_input(
                "Annual Income", min_value=1000.0, max_value=2000000.0,
                value=float(round(df_clean["annual_income"].median(), 2)), step=1000.0, key=f"{key_prefix}_inc"
            )
            marital_status = st.selectbox(
                "Marital Status",
                sorted(df_clean["marital_status"].unique().tolist()),
                key=f"{key_prefix}_mar",
            )
            num_dependents = st.number_input(
                "Number of Dependents", min_value=0, max_value=10,
                value=int(df_clean["num_dependents"].median()), key=f"{key_prefix}_dep"
            )

        with c2:
            education_level = st.selectbox(
                "Education Level",
                sorted(df_clean["education_level"].unique().tolist()),
                key=f"{key_prefix}_edu",
            )
            region = st.selectbox(
                "Geographic Region",
                sorted(df_clean["region"].unique().tolist()),
                key=f"{key_prefix}_reg",
            )
            application_channel = st.selectbox(
                "Application Channel",
                sorted(df_clean["application_channel"].unique().tolist()),
                key=f"{key_prefix}_chan",
            )
            loan_amount_requested = st.number_input(
                "Loan Amount Requested", min_value=1000.0, max_value=2000000.0,
                value=float(round(df_clean["loan_amount_requested"].median(), 2)), step=5000.0, key=f"{key_prefix}_loan"
            )
            loan_term_months = st.selectbox(
                "Loan Term (months)",
                sorted([int(x) for x in df_clean["loan_term_months"].unique()]),
                index=2,
                key=f"{key_prefix}_term",
            )
            interest_rate = st.number_input(
                "Interest Rate (%)", min_value=1.0, max_value=45.0,
                value=float(round(df_clean["interest_rate"].median(), 2)), step=0.25, key=f"{key_prefix}_rate"
            )

        with c3:
            credit_score = st.slider(
                "Credit Score (300–900)", min_value=300, max_value=900,
                value=int(df_clean["credit_score"].median()), key=f"{key_prefix}_cs"
            )
            debt_to_income_ratio = st.slider(
                "Debt-to-Income Ratio", min_value=0.0, max_value=1.0,
                value=float(round(df_clean["debt_to_income_ratio"].median(), 3)), step=0.01, key=f"{key_prefix}_dti"
            )
            existing_loans_count = st.number_input(
                "Existing Loans Count", min_value=0, max_value=20,
                value=int(df_clean["existing_loans_count"].median()), key=f"{key_prefix}_exloans"
            )
            num_credit_inquiries_last_6m = st.number_input(
                "Credit Inquiries (Last 6m)", min_value=0, max_value=20,
                value=int(df_clean["num_credit_inquiries_last_6m"].median()), key=f"{key_prefix}_inq"
            )
            late_payments_last_12m = st.number_input(
                "Late Payments (Last 12m)", min_value=0, max_value=20,
                value=int(df_clean["late_payments_last_12m"].median()), key=f"{key_prefix}_late"
            )
            previous_default_flag = st.selectbox(
                "Previous Default History", options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                key=f"{key_prefix}_prevdef",
            )

        with st.expander("Additional Financial & Macro Parameters"):
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                collateral_value = st.number_input(
                    "Collateral Value", min_value=0.0, max_value=2000000.0,
                    value=float(round(df_clean["collateral_value"].median(), 2)), step=5000.0, key=f"{key_prefix}_coll"
                )
            with e2:
                account_tenure_years = st.number_input(
                    "Account Tenure (years)", min_value=0.0, max_value=50.0,
                    value=float(round(df_clean["account_tenure_years"].median(), 1)), step=0.5, key=f"{key_prefix}_ten"
                )
            with e3:
                macroeconomic_index = st.number_input(
                    "Macroeconomic Index", min_value=50.0, max_value=160.0,
                    value=float(round(df_clean["macroeconomic_index"].median(), 2)), step=1.0, key=f"{key_prefix}_macro"
                )
            with e4:
                days_since_reference = st.number_input(
                    "Days Since Reference Date", min_value=0, max_value=2000,
                    value=int(df_clean["days_since_reference"].median()), step=10, key=f"{key_prefix}_days"
                )

        submitted = st.form_submit_button("Run Credit Risk Analysis", type="primary", width="stretch")

    user_inputs = {
        "age": age,
        "employment_type": employment_type,
        "years_employed": years_employed,
        "annual_income": annual_income,
        "marital_status": marital_status,
        "num_dependents": num_dependents,
        "education_level": education_level,
        "region": region,
        "application_channel": application_channel,
        "loan_amount_requested": loan_amount_requested,
        "loan_term_months": loan_term_months,
        "interest_rate": interest_rate,
        "credit_score": credit_score,
        "debt_to_income_ratio": debt_to_income_ratio,
        "existing_loans_count": existing_loans_count,
        "num_credit_inquiries_last_6m": num_credit_inquiries_last_6m,
        "late_payments_last_12m": late_payments_last_12m,
        "previous_default_flag": previous_default_flag,
        "collateral_value": collateral_value,
        "account_tenure_years": account_tenure_years,
        "macroeconomic_index": macroeconomic_index,
        "days_since_reference": days_since_reference,
    }
    return submitted, user_inputs


def get_regression_metrics() -> pd.DataFrame:
    """Return exact verified regression metrics from finance_ML_Project_WORK.ipynb."""
    data = [
        {"Model": "Linear Regression", "Family": "Linear Regression", "R²": 0.1265, "RMSE": 11.6573, "MAE": 9.4091},
        {"Model": "Tuned Random Forest Regressor", "Family": "Random Forest", "R²": 0.1110, "RMSE": 11.7599, "MAE": 9.4605},
        {"Model": "Random Forest Regressor (Default)", "Family": "Random Forest", "R²": 0.1050, "RMSE": 11.7997, "MAE": 9.4917},
        {"Model": "Decision Tree Regressor (max_depth=8)", "Family": "Decision Tree", "R²": -0.0469, "RMSE": 12.7619, "MAE": 10.1801},
        {"Model": "KNN Regressor (k=7)", "Family": "KNN", "R²": -0.0693, "RMSE": 12.8974, "MAE": 10.3971},
    ]
    return pd.DataFrame(data)


def render_applicant_form(key_prefix: str, df_clean: pd.DataFrame) -> tuple[bool, dict]:
    """Render a modular, validated applicant input form shared by Prediction & Scoring pages."""
    with st.form(key=f"{key_prefix}_form"):
        st.subheader("Applicant & Loan Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(df_clean["age"].median()), key=f"{key_prefix}_age")
            employment_type = st.selectbox(
                "Employment Type",
                sorted(df_clean["employment_type"].unique().tolist()),
                key=f"{key_prefix}_emp",
            )
            years_employed = st.number_input(
                "Years Employed", min_value=0.0, max_value=50.0,
                value=float(round(df_clean["years_employed"].median(), 1)), step=0.5, key=f"{key_prefix}_yemp"
            )
            annual_income = st.number_input(
                "Annual Income", min_value=1000.0, max_value=2000000.0,
                value=float(round(df_clean["annual_income"].median(), 2)), step=1000.0, key=f"{key_prefix}_inc"
            )
            marital_status = st.selectbox(
                "Marital Status",
                sorted(df_clean["marital_status"].unique().tolist()),
                key=f"{key_prefix}_mar",
            )
            num_dependents = st.number_input(
                "Number of Dependents", min_value=0, max_value=10,
                value=int(df_clean["num_dependents"].median()), key=f"{key_prefix}_dep"
            )

        with c2:
            education_level = st.selectbox(
                "Education Level",
                sorted(df_clean["education_level"].unique().tolist()),
                key=f"{key_prefix}_edu",
            )
            region = st.selectbox(
                "Geographic Region",
                sorted(df_clean["region"].unique().tolist()),
                key=f"{key_prefix}_reg",
            )
            application_channel = st.selectbox(
                "Application Channel",
                sorted(df_clean["application_channel"].unique().tolist()),
                key=f"{key_prefix}_chan",
            )
            loan_amount_requested = st.number_input(
                "Loan Amount Requested", min_value=1000.0, max_value=2000000.0,
                value=float(round(df_clean["loan_amount_requested"].median(), 2)), step=5000.0, key=f"{key_prefix}_loan"
            )
            loan_term_months = st.selectbox(
                "Loan Term (months)",
                sorted([int(x) for x in df_clean["loan_term_months"].unique()]),
                index=2,
                key=f"{key_prefix}_term",
            )
            interest_rate = st.number_input(
                "Interest Rate (%)", min_value=1.0, max_value=45.0,
                value=float(round(df_clean["interest_rate"].median(), 2)), step=0.25, key=f"{key_prefix}_rate"
            )

        with c3:
            credit_score = st.slider(
                "Credit Score (300–900)", min_value=300, max_value=900,
                value=int(df_clean["credit_score"].median()), key=f"{key_prefix}_cs"
            )
            debt_to_income_ratio = st.slider(
                "Debt-to-Income Ratio", min_value=0.0, max_value=1.0,
                value=float(round(df_clean["debt_to_income_ratio"].median(), 3)), step=0.01, key=f"{key_prefix}_dti"
            )
            existing_loans_count = st.number_input(
                "Existing Loans Count", min_value=0, max_value=20,
                value=int(df_clean["existing_loans_count"].median()), key=f"{key_prefix}_exloans"
            )
            num_credit_inquiries_last_6m = st.number_input(
                "Credit Inquiries (Last 6m)", min_value=0, max_value=20,
                value=int(df_clean["num_credit_inquiries_last_6m"].median()), key=f"{key_prefix}_inq"
            )
            late_payments_last_12m = st.number_input(
                "Late Payments (Last 12m)", min_value=0, max_value=20,
                value=int(df_clean["late_payments_last_12m"].median()), key=f"{key_prefix}_late"
            )
            previous_default_flag = st.selectbox(
                "Previous Default History", options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                key=f"{key_prefix}_prevdef",
            )

        with st.expander("Additional Financial & Macro Parameters"):
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                collateral_value = st.number_input(
                    "Collateral Value", min_value=0.0, max_value=2000000.0,
                    value=float(round(df_clean["collateral_value"].median(), 2)), step=5000.0, key=f"{key_prefix}_coll"
                )
            with e2:
                account_tenure_years = st.number_input(
                    "Account Tenure (years)", min_value=0.0, max_value=50.0,
                    value=float(round(df_clean["account_tenure_years"].median(), 1)), step=0.5, key=f"{key_prefix}_ten"
                )
            with e3:
                macroeconomic_index = st.number_input(
                    "Macroeconomic Index", min_value=50.0, max_value=160.0,
                    value=float(round(df_clean["macroeconomic_index"].median(), 2)), step=1.0, key=f"{key_prefix}_macro"
                )
            with e4:
                days_since_reference = st.number_input(
                    "Days Since Reference Date", min_value=0, max_value=2000,
                    value=int(df_clean["days_since_reference"].median()), step=10, key=f"{key_prefix}_days"
                )

        submitted = st.form_submit_button("Run Credit Risk Analysis", type="primary", width="stretch")

    user_inputs = {
        "age": age,
        "employment_type": employment_type,
        "years_employed": years_employed,
        "annual_income": annual_income,
        "marital_status": marital_status,
        "num_dependents": num_dependents,
        "education_level": education_level,
        "region": region,
        "application_channel": application_channel,
        "loan_amount_requested": loan_amount_requested,
        "loan_term_months": loan_term_months,
        "interest_rate": interest_rate,
        "credit_score": credit_score,
        "debt_to_income_ratio": debt_to_income_ratio,
        "existing_loans_count": existing_loans_count,
        "num_credit_inquiries_last_6m": num_credit_inquiries_last_6m,
        "late_payments_last_12m": late_payments_last_12m,
        "previous_default_flag": previous_default_flag,
        "collateral_value": collateral_value,
        "account_tenure_years": account_tenure_years,
        "macroeconomic_index": macroeconomic_index,
        "days_since_reference": days_since_reference,
    }
    return submitted, user_inputs
