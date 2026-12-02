# CREDITIQ — Intelligent Credit Risk & Loan Default Analytics

An end-to-end Machine Learning Capstone Project and interactive **Streamlit** fintech web application for predicting **loan default (`loan_default`)** and **continuous credit risk (`credit_risk_score`)** using Python and Scikit-Learn.

---

## Project Overview
**CREDITIQ** transforms a full 102-question Machine Learning capstone workflow into an interactive, dark-themed banking analytics dashboard. It pairs a tuned classification model for underwriting risk screening with a scaled regression model for continuous risk scoring.

## Problem Statement
Retail lending teams require two complementary predictive outputs from applicant, loan, and credit-bureau data:
1. **Binary Underwriting Classification (`loan_default`):** Identify applicants likely to default (`1`) vs. non-default (`0`) under an `80.26% / 19.74%` (`4.06 : 1`) class imbalance.
2. **Continuous Credit Risk Scoring (`credit_risk_score`, 0–100):** Produce a smooth numeric risk index for securitization tranche structuring.

---

## Features & Functionalities (5-Page Streamlit Application)
- **Executive Dashboard (`pages/1_Executive_Dashboard.py`):** Portfolio KPIs, default vs. non-default donut chart, credit risk score histogram, default rates by employment type and region, and model summary tables.
- **Loan Default Prediction (`pages/2_Loan_Default_Prediction.py`):** Interactive 22-field underwriting form engineered into the exact 38-feature pipeline, returning Default/Non-Default prediction, class probabilities, and risk tier (`Low` / `Medium` / `High`).
- **Credit Risk Scoring (`pages/3_Credit_Risk_Scoring.py`):** Predicts continuous `0–100` credit risk score using the trained `LinearRegression` + `StandardScaler` pipeline with an interactive Plotly gauge.
- **Model Performance (`pages/4_Model_Performance.py`):** Interactive benchmark comparison across all 6 required ML algorithm families, displaying only applicable metrics per task.
- **Dataset Explorer (`pages/5_Dataset_Explorer.py`):** Interactive filtering by region, employment type, default status, and credit score, plus schema inspection, raw missingness audit, and cleaned CSV download.

---

## Technologies Used
- **Language:** Python `3.12.15`
- **Web Framework & Visualization:** `streamlit 1.68.0`, `plotly 7.2.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`
- **Data & Machine Learning:** `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `joblib 1.6.0`
- **Notebook Environment:** `jupyter 1.1.1`, `ipykernel 7.4.0`

---

## Machine Learning Algorithms Implemented
1. **Logistic Regression** (Default & `class_weight='balanced'`) — Classification
2. **Linear Regression** — Regression
3. **Decision Tree** (`DecisionTreeClassifier` & `DecisionTreeRegressor`) — Both
4. **Random Forest** (`RandomForestClassifier` & `RandomForestRegressor` + `GridSearchCV`) — Both
5. **K-Nearest Neighbors (KNN)** (`KNeighborsClassifier` & `KNeighborsRegressor`) — Both
6. **Gaussian Naive Bayes (`GaussianNB`)** — Classification
*(Plus a Soft `VotingClassifier` ensemble in Q100 of the capstone notebook.)*

---

## Model Evaluation Results (Held-Out 20% Test Set)

### Classification (`loan_default`)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Balanced)** | 0.5782 | 0.2388 | **0.5185** | **0.3270** | 0.5906 |
| **Tuned Random Forest (Balanced)** | 0.6441 | 0.2521 | 0.4074 | 0.3115 | 0.5889 |
| **Soft Voting Ensemble** | 0.7200 | 0.2917 | 0.2917 | 0.2917 | **0.5921** |
| **Gaussian Naive Bayes** | 0.7383 | 0.3077 | 0.2593 | 0.2814 | 0.5854 |
| **KNN Classifier (k=5)** | 0.7841 | 0.3148 | 0.0787 | 0.1259 | 0.5067 |
| **Decision Tree (max_depth=6)** | 0.7823 | 0.2105 | 0.0370 | 0.0630 | 0.5767 |
| **Logistic Regression (Default)** | 0.8015 | 0.3333 | 0.0046 | 0.0091 | 0.5893 |
| **Random Forest (Default)** | 0.8024 | 0.0000 | 0.0000 | 0.0000 | 0.5735 |

### Regression (`credit_risk_score`)
| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| **Linear Regression** | **0.1265** | **11.6573** | **9.4091** |
| **Tuned Random Forest Regressor** | 0.1110 | 11.7599 | 9.4605 |
| **Random Forest Regressor (Default)** | 0.1050 | 11.7997 | 9.4917 |
| **Decision Tree Regressor (max_depth=8)** | -0.0469 | 12.7619 | 10.1801 |
| **KNN Regressor (k=7)** | -0.0693 | 12.8974 | 10.3971 |

---

## Folder Structure
```text
Finance_Credit_Risk_Project/
├── .streamlit/
│   └── config.toml                 # Dark fintech Streamlit theme
├── assets/
│   └── style.css                   # Custom UI styling
├── pages/
│   ├── 1_Executive_Dashboard.py
│   ├── 2_Loan_Default_Prediction.py
│   ├── 3_Credit_Risk_Scoring.py
│   ├── 4_Model_Performance.py
│   └── 5_Dataset_Explorer.py
├── utils/
│   ├── __init__.py
│   ├── data_loader.py              # Read-only loader & cleaning pipeline
│   ├── preprocessing.py            # Artifact loader & 38-feature inference builder
│   └── ui.py                       # Shared UI header, metrics & applicant form
├── app.py                          # Main Streamlit entry point
├── finance_ML_Project_WORK.ipynb   # Completed 102-question capstone notebook
├── PROJECT_REPORT.md               # Formal academic capstone report
├── requirements.txt                # Pinned Python dependencies
├── README.md
└── .gitignore                      # Excludes datasets, .venv, and .pkl artifacts
```

---

## Installation Instructions
```bash
# 1. Clone the repository and enter the project folder
git clone https://github.com/ayanhazra19/Finance_Credit_Risk_Project.git
cd Finance_Credit_Risk_Project

# 2. Create and activate a Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Model Artifact Setup (Fresh Clone)
Because raw datasets (`*.csv`) and trained binary model files (`*.pkl`) are excluded from Git via `.gitignore`:
1. Place `finance_credit_risk.csv` in the `Finance_Credit_Risk_Project/` root directory.
2. Run `finance_ML_Project_WORK.ipynb` end-to-end (which exports `best_classifier_rf.pkl` and `best_regressor_lr.pkl`), and place `best_classifier_rf.pkl`, `best_regressor_lr.pkl`, `scaler_reg.pkl`, and `preprocessing_meta.pkl` in `models/`.
3. If model or dataset files are missing, the Streamlit app displays a clear setup message rather than crashing, and **Page 4 (Model Performance)** remains accessible immediately.

## How to Run the Streamlit Application
```bash
source .venv/bin/activate
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## Limitations & Future Improvements
- **Academic Prototype Only:** The synthetic dataset contains substantial stochastic noise (`R² = 0.1265`, Classification `ROC-AUC = 0.5889`), so predictions are for academic demonstration rather than real-world lending decisions.
- **Future Enhancements:** Incorporate longitudinal credit-utilization features, evaluate gradient-boosted trees (XGBoost/LightGBM) with calibrated probability thresholds, and add automated drift/fairness monitoring across `macroeconomic_index`, `age`, and `region`.
