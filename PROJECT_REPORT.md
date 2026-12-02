# Final Project Report — Finance: Credit Risk & Loan Default Prediction

**Course:** III Year Engineering — Machine Learning Capstone Project  
**Working Notebook:** `finance_ML_Project_WORK.ipynb` (102/102 Questions Completed & Verified)

---

## 1. Executive Summary
This project builds two predictive models from `finance_credit_risk.csv` (`5,566` raw rows, `25` columns):
- **Classification (`loan_default`):** Predicts whether a loan applicant will default (`1`) or not (`0`).
- **Regression (`credit_risk_score`):** Predicts a continuous credit risk score (`0–100`) for securitization tranche structuring.

All **6 required algorithm families** (Logistic Regression, Linear Regression, Decision Tree, Random Forest, KNN, and Naive Bayes) plus a Soft Voting Ensemble were implemented, tuned, and evaluated on held-out 20% test splits.

---

## 2. Data Quality Audit & Preprocessing Summary
| Anomaly Type | Finding | Treatment Applied |
|---|---|---|
| **Duplicate Rows** | 66 exact duplicates (1.19%) | Dropped via `drop_duplicates()`, leaving `5,500` rows |
| **Numeric-as-Text** | 766 rows in `annual_income` had `$`, `,`, or `INR` | Cleaned via regex to `float` (`0` new NaNs introduced) |
| **Casing & Whitespace** | Mixed case/spaces in `employment_type` & `region` | Standardized with `.str.strip().str.title()` |
| **Category Typos** | `Marreid` (200), `Singel` (164) in `marital_status` | Mapped cleanly to `Married` and `Single` |
| **Missing Values** | ~4–8% missing across 7 columns | Numeric imputed with `median`; categorical with `most_frequent` |
| **Impossible Values** | 27 `age` (<18 or >100) + 8 `credit_score` (<300 or >900) | Dropped 35 rows (`0.64%`), leaving `5,465` rows |
| **Outliers** | Extreme values in `credit_score` | Winsorized via `1.5 × IQR` fences |
| **Mixed Date Formats** | 5,079 rows failed naive `pd.to_datetime()` | Parsed with `format="mixed"`, engineered `days_since_reference` |
| **Feature Engineering & Encoding** | Skewed ratios & categorical text | Added `loan_to_income_ratio`, `collateral_coverage_ratio`, `years_employed_bin`, `loans_x_macro`; dropped `customer_id`; one-hot encoded (`drop_first=True`) |

---

## 3. Model Performance Comparison

### 3.1 Classification (`loan_default` — 80.26% Non-Default / 19.74% Default)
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

### 3.2 Regression (`credit_risk_score`)
| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| **Linear Regression** | **0.1265** | **11.6573** | **9.4091** |
| **Tuned Random Forest Regressor** | 0.1110 | 11.7599 | 9.4605 |
| **Random Forest Regressor (Default)** | 0.1050 | 11.7997 | 9.4917 |
| **Decision Tree Regressor (max_depth=8)** | -0.0469 | 12.7619 | 10.1801 |
| **KNN Regressor (k=7)** | -0.0693 | 12.8974 | 10.3971 |

---

## 4. Honest Gap Analysis & Recommendations
1. **Target Bar Assessment:** Neither task meets the stretch target bar (`Accuracy >= 84%`, `ROC-AUC >= 0.80`, `Recall >= 0.65`, `R² >= 0.72`, `RMSE <= 9.0`) because the synthetic dataset contains substantial stochastic noise.
2. **Why Accuracy Alone Misleads:** Default Random Forest reaches `80.24%` accuracy simply by predicting `0` for every applicant (`Recall = 0.0000`). In credit risk, **False Negatives** (approving a defaulter) are far costlier than False Positives.
3. **Recommended Models:**
   - **Classification:** `Logistic Regression (Balanced)` (highest Recall `0.5185` and F1 `0.3270`) or `Tuned Balanced Random Forest` (5-fold CV F1 `0.3314 ± 0.0228`, ROC-AUC `0.5889`) with a tuned decision threshold (`0.3–0.4`).
   - **Regression:** `Linear Regression` (`R² = 0.1265`, `RMSE = 11.66`), offering the lowest error and full coefficient interpretability.
4. **Top Drivers:** `credit_score`, `debt_to_income_ratio`, and `previous_default_flag`.
5. **Deployment Risks:** Monitor `macroeconomic_index` for data drift, audit `age`/`region` for fairness, and enforce strict schema validation at loan origination to prevent future data-quality issues.
