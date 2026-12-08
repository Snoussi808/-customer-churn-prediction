# Phase 2: Data Cleaning & Preprocessing Report

> **Status:** Clean, reproducible preprocessing pipeline ready for modeling.

---

## 1. Data Cleaning Summary

- **Initial Rows:** 7,043
- **Cleaned Rows:** 7,043
- **Duplicates Removed:** 0
- **Identifier Dropped:** `customerID`
- **`TotalCharges` Blanks Imputed (`tenure == 0` → `0.0`):** 11
- **Target (`Churn`) Mapping:** `No → 0`, `Yes → 1`
- **`SeniorCitizen` Normalization:** `0 → No`, `1 → Yes`

---

## 2. Leakage-Free Stratified Splits

| Split | Rows | Share | Churn Rate |
|---|---:|---:|---:|
| `train` | 4,577 | 64.99% | 26.55% |
| `val` | 1,057 | 15.01% | 26.49% |
| `test` | 1,409 | 20.01% | 26.54% |

---

## 3. Feature Encoding & Scaling

- **Raw Feature Count:** 19
- **Encoded Feature Count:** 40
- **Numerical Scaling:** `SimpleImputer(strategy='median')` + `StandardScaler` on `tenure, MonthlyCharges, TotalCharges`
- **Categorical Encoding:** `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(drop='if_binary', handle_unknown='ignore')`
- **Fit Policy:** Fitted strictly on `X_train`; `X_val` and `X_test` transformed only.
- **Saved Preprocessor Artifact:** `preprocessor.joblib`
