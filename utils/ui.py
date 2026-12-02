import os
import pandas as pd
import streamlit as st


def get_theme() -> str:
    """Return current UI theme ('dark' or 'light') from session state."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    return st.session_state["theme"]


def get_plotly_template() -> str:
    """Return matching Plotly template for the active theme."""
    return "plotly_dark" if get_theme() == "dark" else "plotly_white"


def _theme_css(theme: str) -> str:
    if theme == "light":
        return """
        <style>
        .stApp {
            background: linear-gradient(180deg, #F8FAFC 0%, #EEF2F7 100%) !important;
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] * {
            color: #0F172A !important;
        }
        .creditiq-header {
            background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%) !important;
            border: 1px solid rgba(2, 132, 199, 0.25) !important;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08) !important;
        }
        .creditiq-title { color: #0F172A !important; }
        .creditiq-subtitle { color: #475569 !important; }
        .creditiq-badge {
            background: rgba(2, 132, 199, 0.1) !important;
            color: #0284C7 !important;
            border-color: rgba(2, 132, 199, 0.3) !important;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05) !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 20px rgba(2, 132, 199, 0.14) !important;
        }
        div[data-testid="stMetricLabel"] { color: #475569 !important; }
        div[data-testid="stMetricValue"] { color: #0F172A !important; }
        .stMarkdown, .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, label {
            color: #0F172A !important;
        }
        </style>
        """
    return """
    <style>
    div[data-testid="stMetric"] {
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 22px rgba(56, 189, 248, 0.18);
        border-color: rgba(56, 189, 248, 0.45);
    }
    .stButton > button {
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }
    </style>
    """


def setup_page(title: str, subtitle: str, badge: str = "CREDITIQ • Fintech Risk Suite"):
    """Apply active Dark/Light CSS styling, sidebar theme toggle, and page header."""
    theme = get_theme()

    css_path = os.path.join("assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.markdown(_theme_css(theme), unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### CREDITIQ")
        st.caption("Intelligent Credit Risk Analytics")
        btn_label = "☀️ Switch to White Theme" if theme == "dark" else "🌙 Switch to Dark Theme"
        if st.button(btn_label, key="theme_toggle_btn", width="stretch"):
            st.session_state["theme"] = "light" if theme == "dark" else "dark"
            st.rerun()
        st.markdown("---")
        st.caption(
            f"Active Theme: **{'Dark' if theme == 'dark' else 'White (Light)'}**\n\n"
            "Models: Tuned Balanced Random Forest (Classifier) & Linear Regression (Regressor)"
        )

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


def _apply_preset(key_prefix: str, preset: str, df_clean: pd.DataFrame):
    if preset == "low":
        vals = {
            "age": 42, "years_employed": 12.0, "annual_income": 110000.0,
            "credit_score": 810, "debt_to_income_ratio": 0.15, "existing_loans_count": 0,
            "num_credit_inquiries_last_6m": 0, "late_payments_last_12m": 0, "previous_default_flag": 0,
            "loan_amount_requested": 80000.0, "interest_rate": 8.5, "collateral_value": 150000.0,
        }
    elif preset == "high":
        vals = {
            "age": 23, "years_employed": 0.5, "annual_income": 18000.0,
            "credit_score": 380, "debt_to_income_ratio": 0.82, "existing_loans_count": 5,
            "num_credit_inquiries_last_6m": 6, "late_payments_last_12m": 4, "previous_default_flag": 1,
            "loan_amount_requested": 350000.0, "interest_rate": 24.0, "collateral_value": 10000.0,
        }
    else:
        vals = {
            "age": int(df_clean["age"].median()),
            "years_employed": float(round(df_clean["years_employed"].median(), 1)),
            "annual_income": float(round(df_clean["annual_income"].median(), 2)),
            "credit_score": int(df_clean["credit_score"].median()),
            "debt_to_income_ratio": float(round(df_clean["debt_to_income_ratio"].median(), 3)),
            "existing_loans_count": int(df_clean["existing_loans_count"].median()),
            "num_credit_inquiries_last_6m": int(df_clean["num_credit_inquiries_last_6m"].median()),
            "late_payments_last_12m": int(df_clean["late_payments_last_12m"].median()),
            "previous_default_flag": 0,
            "loan_amount_requested": float(round(df_clean["loan_amount_requested"].median(), 2)),
            "interest_rate": float(round(df_clean["interest_rate"].median(), 2)),
            "collateral_value": float(round(df_clean["collateral_value"].median(), 2)),
        }

    key_map = {
        "age": "age", "years_employed": "yemp", "annual_income": "inc",
        "credit_score": "cs", "debt_to_income_ratio": "dti", "existing_loans_count": "exloans",
        "num_credit_inquiries_last_6m": "inq", "late_payments_last_12m": "late",
        "previous_default_flag": "prevdef", "loan_amount_requested": "loan",
        "interest_rate": "rate", "collateral_value": "coll",
    }
    for field, suffix in key_map.items():
        st.session_state[f"{key_prefix}_{suffix}"] = vals[field]


def _init_form_defaults(key_prefix: str, df_clean: pd.DataFrame):
    if f"{key_prefix}_age" not in st.session_state:
        _apply_preset(key_prefix, "avg", df_clean)


def render_applicant_form(key_prefix: str, df_clean: pd.DataFrame) -> tuple[bool, dict]:
    """Render an interactive, preset-enabled applicant input form shared by Prediction & Scoring pages."""
    _init_form_defaults(key_prefix, df_clean)
    st.caption("Quick-fill a sample profile or customize any field below:")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("🟢 Low-Risk Profile", key=f"{key_prefix}_preset_low", width="stretch"):
            _apply_preset(key_prefix, "low", df_clean)
    with p2:
        if st.button("🟡 Average Applicant", key=f"{key_prefix}_preset_avg", width="stretch"):
            _apply_preset(key_prefix, "avg", df_clean)
    with p3:
        if st.button("🔴 High-Risk Profile", key=f"{key_prefix}_preset_high", width="stretch"):
            _apply_preset(key_prefix, "high", df_clean)

    with st.form(key=f"{key_prefix}_form"):
        st.subheader("Applicant & Loan Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=100, key=f"{key_prefix}_age")
            employment_type = st.selectbox(
                "Employment Type",
                sorted(df_clean["employment_type"].unique().tolist()),
                key=f"{key_prefix}_emp",
            )
            years_employed = st.number_input(
                "Years Employed", min_value=0.0, max_value=50.0, step=0.5, key=f"{key_prefix}_yemp"
            )
            annual_income = st.number_input(
                "Annual Income", min_value=1000.0, max_value=2000000.0, step=1000.0, key=f"{key_prefix}_inc"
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
                "Loan Amount Requested", min_value=1000.0, max_value=2000000.0, step=5000.0, key=f"{key_prefix}_loan"
            )
            loan_term_months = st.selectbox(
                "Loan Term (months)",
                sorted([int(x) for x in df_clean["loan_term_months"].unique()]),
                index=2,
                key=f"{key_prefix}_term",
            )
            interest_rate = st.number_input(
                "Interest Rate (%)", min_value=1.0, max_value=45.0, step=0.25, key=f"{key_prefix}_rate"
            )

        with c3:
            credit_score = st.slider(
                "Credit Score (300–900)", min_value=300, max_value=900, key=f"{key_prefix}_cs"
            )
            debt_to_income_ratio = st.slider(
                "Debt-to-Income Ratio", min_value=0.0, max_value=1.0, step=0.01, key=f"{key_prefix}_dti"
            )
            existing_loans_count = st.number_input(
                "Existing Loans Count", min_value=0, max_value=20, key=f"{key_prefix}_exloans"
            )
            num_credit_inquiries_last_6m = st.number_input(
                "Credit Inquiries (Last 6m)", min_value=0, max_value=20, key=f"{key_prefix}_inq"
            )
            late_payments_last_12m = st.number_input(
                "Late Payments (Last 12m)", min_value=0, max_value=20, key=f"{key_prefix}_late"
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
                    "Collateral Value", min_value=0.0, max_value=2000000.0, step=5000.0, key=f"{key_prefix}_coll"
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
