# Finance — Credit Risk & Loan Default Prediction

An end-to-end Machine Learning Capstone Project analyzing retail loan applications to predict **loan default (`loan_default`)** and **continuous credit risk (`credit_risk_score`)** using Python and Scikit-Learn.

---

## Project Overview & Problem Statement
Retail lending teams need both:
1. A **binary classifier (`loan_default`)** to flag high-risk loan applications during underwriting (`0 = Non-Default`, `1 = Default`).
2. A **continuous regressor (`credit_risk_score`, 0–100)** to support securitization tranche structuring.

The raw dataset (`5,566` rows, `25` columns) simulates an uncurated core-banking extract containing duplicates, missing values, currency-formatted text, mixed date formats, inconsistent categorical casing/typos, and physically impossible values.

---

## Dataset Description
- **Rows:** `5,566` raw (`5,465` after deduplication and removing 35 impossible `age`/`credit_score` records)
- **Features:** Applicant demographics (`age`, `employment_type`, `years_employed`, `annual_income`, `region`, `marital_status`, `num_dependents`, `education_level`), loan terms (`loan_amount_requested`, `loan_term_months`, `interest_rate`, `collateral_value`, `application_channel`), bureau/credit history (`credit_score`, `existing_loans_count`, `debt_to_income_ratio`, `num_credit_inquiries_last_6m`, `late_payments_last_12m`, `account_tenure_years`, `previous_default_flag`), and `macroeconomic_index`.
- **Targets:** `loan_default` (binary, 80.26% / 19.74% class imbalance) and `credit_risk_score` (continuous, 0–100).

*(Note: College-provided raw dataset and brief are excluded from Git via `.gitignore`.)*

---

## Technologies Used
- **Python 3.12.15**
- **Data & Math:** `pandas 3.1.2`, `numpy 2.5.5`
- **Visualization:** `matplotlib 3.11.2`, `seaborn 0.13.2`
- **Machine Learning:** `scikit-learn 1.9.1`, `joblib 1.6.0`
- **Notebook:** `jupyter 1.1.1`, `ipykernel 7.4.0`

---

## Algorithms Implemented (All 6 Required Families)
1. **Logistic Regression** (Default & `class_weight='balanced'`) — Classification
2. **Linear Regression** — Regression
3. **Decision Tree** (`DecisionTreeClassifier` & `DecisionTreeRegressor`) — Both
4. **Random Forest** (`RandomForestClassifier` & `RandomForestRegressor` + `GridSearchCV`) — Both
5. **K-Nearest Neighbors (KNN)** (`KNeighborsClassifier` & `KNeighborsRegressor`) — Both
6. **Gaussian Naive Bayes (`GaussianNB`)** — Classification
*(Plus a Soft `VotingClassifier` ensemble in Q100.)*

---

## Model Evaluation Results (Held-Out 20% Test Set)

### Classification (`loan_default`)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Balanced)** | 0.5782 | 0.2388 | **0.5185** | **0.3270** | 0.5906 |
| **Tuned Random Forest (Balanced)** | 0.6441 | 0.2521 | 0.4074 | 0.3115 | 0.5889 |
| **Soft Voting Ensemble** | 0.7200 | 0.2917 | 0.2917 | 0.2917 | **0.5921** |
| **Naive Bayes** | 0.7383 | 0.3077 | 0.2593 | 0.2814 | 0.5854 |
| **KNN (k=5)** | 0.7841 | 0.3148 | 0.0787 | 0.1259 | 0.5067 |
| **Decision Tree (max_depth=6)** | 0.7823 | 0.2105 | 0.0370 | 0.0630 | 0.5767 |
| **Logistic Regression (Default)** | 0.8015 | 0.3333 | 0.0046 | 0.0091 | 0.5893 |
| **Random Forest (Default)** | 0.8024 | 0.0000 | 0.0000 | 0.0000 | 0.5735 |

### Regression (`credit_risk_score`)
| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| **Linear Regression** | **0.1265** | **11.6573** | **9.4091** |
| **Tuned Random Forest Regressor** | 0.1110 | 11.7599 | 9.4605 |
| **Random Forest Regressor (Default)** | 0.1050 | 11.7997 | 9.4917 |
| **Decision Tree Regressor** | -0.0469 | 12.7619 | 10.1801 |
| **KNN Regressor (k=7)** | -0.0693 | 12.8974 | 10.3971 |

---

## Key Findings
- **Class Imbalance Impact:** Default-threshold (`0.50`) classifiers predict almost all applications as Non-Default (`0`). Using `class_weight='balanced'` and lowering the decision threshold (`0.3–0.4`) significantly improves Recall on defaults.
- **Top Risk Drivers:** `credit_score`, `debt_to_income_ratio`, and `previous_default_flag` consistently rank among the strongest predictors across both tasks.
- **Honest Gap Analysis:** Due to high synthetic noise in the dataset, none of the models reach the stretch target bar (`Accuracy >= 84%`, `ROC-AUC >= 0.80`, `R² >= 0.72`), demonstrating the need for richer behavioral credit features in production.

---

## Installation & How to Run
```bash
# 1. Create and activate Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and open finance_ML_Project_WORK.ipynb
jupyter notebook finance_ML_Project_WORK.ipynb
```
Select the **`Python 3.12 (Finance Credit Risk)`** kernel and run all cells.
