# Phase 1: Data Collection & Understanding Report

> **Dataset:** IBM Telco Customer Churn (`data/raw/Telco-Customer-Churn.csv`)  
> **Exit Check Status:** Dataset structure and all 21 features documented.

---

## 1. Dataset Dimensions & Integrity

- **Rows:** 7,043
- **Columns:** 21
- **Duplicate Rows:** 0
- **Duplicate `customerID`:** 0
- **In-Memory Footprint:** 7.7882 MB

---

## 2. Target Variable (`Churn`) Distribution

| Class | Count | Percentage |
|---|---:|---:|
| `No` | 5,174 | 73.46% |
| `Yes` | 1,869 | 26.54% |

- **Class Imbalance Ratio (Majority : Minority):** `2.77 : 1`

---

## 3. Column Type Classification

- **Identifier (1):** `customerID`
- **Target (1):** `Churn`
- **Semantic Numerical (3):** `tenure`, `MonthlyCharges`, `TotalCharges`
- **Semantic Categorical (16):** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`

> [!NOTE]
> In raw pandas dtypes, `SeniorCitizen` is stored as `int64` (binary `0`/`1`), while `TotalCharges` is stored as `object` due to 11 whitespace (`" "`) entries for `tenure == 0` customers.

---

## 4. Complete Feature Schema & Data Types

| # | Column | Raw Dtype | Semantic Role | Nulls | Blanks | Unique | Sample Values | Description |
|---:|---|---|---|---:|---:|---:|---|---|
| 1 | `customerID` | `object` | identifier | 0 | 0 | 7043 | `7590-VHVEG`, `5575-GNVDE`, `3668-QPYBK` | Unique customer identifier |
| 2 | `gender` | `object` | categorical | 0 | 0 | 2 | `Female`, `Male` | Customer gender (Female, Male) |
| 3 | `SeniorCitizen` | `int64` | categorical | 0 | 0 | 2 | `0`, `1` | Whether the customer is a senior citizen (1 = Yes, 0 = No) |
| 4 | `Partner` | `object` | categorical | 0 | 0 | 2 | `Yes`, `No` | Whether the customer has a partner (Yes, No) |
| 5 | `Dependents` | `object` | categorical | 0 | 0 | 2 | `No`, `Yes` | Whether the customer has dependents (Yes, No) |
| 6 | `tenure` | `int64` | numerical | 0 | 0 | 73 | `1`, `34`, `2` | Number of months the customer has stayed with the company |
| 7 | `PhoneService` | `object` | categorical | 0 | 0 | 2 | `No`, `Yes` | Whether the customer has a phone service (Yes, No) |
| 8 | `MultipleLines` | `object` | categorical | 0 | 0 | 3 | `No phone service`, `No`, `Yes` | Whether the customer has multiple lines (Yes, No, No phone service) |
| 9 | `InternetService` | `object` | categorical | 0 | 0 | 3 | `DSL`, `Fiber optic`, `No` | Customer internet service provider (DSL, Fiber optic, No) |
| 10 | `OnlineSecurity` | `object` | categorical | 0 | 0 | 3 | `No`, `Yes`, `No internet service` | Whether the customer has online security add-on (Yes, No, No internet service) |
| 11 | `OnlineBackup` | `object` | categorical | 0 | 0 | 3 | `Yes`, `No`, `No internet service` | Whether the customer has online backup add-on (Yes, No, No internet service) |
| 12 | `DeviceProtection` | `object` | categorical | 0 | 0 | 3 | `No`, `Yes`, `No internet service` | Whether the customer has device protection add-on (Yes, No, No internet service) |
| 13 | `TechSupport` | `object` | categorical | 0 | 0 | 3 | `No`, `Yes`, `No internet service` | Whether the customer has tech support add-on (Yes, No, No internet service) |
| 14 | `StreamingTV` | `object` | categorical | 0 | 0 | 3 | `No`, `Yes`, `No internet service` | Whether the customer has streaming TV add-on (Yes, No, No internet service) |
| 15 | `StreamingMovies` | `object` | categorical | 0 | 0 | 3 | `No`, `Yes`, `No internet service` | Whether the customer has streaming movies add-on (Yes, No, No internet service) |
| 16 | `Contract` | `object` | categorical | 0 | 0 | 3 | `Month-to-month`, `One year`, `Two year` | The contract term of the customer (Month-to-month, One year, Two year) |
| 17 | `PaperlessBilling` | `object` | categorical | 0 | 0 | 2 | `Yes`, `No` | Whether the customer has paperless billing (Yes, No) |
| 18 | `PaymentMethod` | `object` | categorical | 0 | 0 | 4 | `Electronic check`, `Mailed check`, `Bank transfer (automatic)` | The customer payment method (Electronic check, Mailed check, Bank transfer, Credit card) |
| 19 | `MonthlyCharges` | `float64` | numerical | 0 | 0 | 1585 | `29.85`, `56.95`, `53.85` | The amount charged to the customer monthly ($) |
| 20 | `TotalCharges` | `object` | numerical | 0 | 11 | 6531 | `29.85`, `1889.5`, `108.15` | The total amount charged to the customer ($) |
| 21 | `Churn` | `object` | target | 0 | 0 | 2 | `No`, `Yes` | Target variable: whether the customer churned within the last month (Yes, No) |

---

## 5. Numerical Feature Summary

| Feature | Raw Dtype | Coerced NaNs | Mean | Std | Min | Median | Max |
|---|---|---:|---:|---:|---:|---:|---:|
| `tenure` | `int64` | 0 | 32.3711 | 24.5595 | 0.0 | 29.0 | 72.0 |
| `MonthlyCharges` | `float64` | 0 | 64.7617 | 30.09 | 18.25 | 70.35 | 118.75 |
| `TotalCharges` | `object` | 11 | 2283.3004 | 2266.7714 | 18.8 | 1397.475 | 8684.8 |

---

## 6. Categorical Feature Cardinality & Distributions

| Feature | Raw Dtype | Cardinality | Value Counts |
|---|---|---:|---|
| `gender` | `object` | 2 | `Male`: 3,555, `Female`: 3,488 |
| `SeniorCitizen` | `int64` | 2 | `0`: 5,901, `1`: 1,142 |
| `Partner` | `object` | 2 | `No`: 3,641, `Yes`: 3,402 |
| `Dependents` | `object` | 2 | `No`: 4,933, `Yes`: 2,110 |
| `PhoneService` | `object` | 2 | `Yes`: 6,361, `No`: 682 |
| `MultipleLines` | `object` | 3 | `No`: 3,390, `Yes`: 2,971, `No phone service`: 682 |
| `InternetService` | `object` | 3 | `Fiber optic`: 3,096, `DSL`: 2,421, `No`: 1,526 |
| `OnlineSecurity` | `object` | 3 | `No`: 3,498, `Yes`: 2,019, `No internet service`: 1,526 |
| `OnlineBackup` | `object` | 3 | `No`: 3,088, `Yes`: 2,429, `No internet service`: 1,526 |
| `DeviceProtection` | `object` | 3 | `No`: 3,095, `Yes`: 2,422, `No internet service`: 1,526 |
| `TechSupport` | `object` | 3 | `No`: 3,473, `Yes`: 2,044, `No internet service`: 1,526 |
| `StreamingTV` | `object` | 3 | `No`: 2,810, `Yes`: 2,707, `No internet service`: 1,526 |
| `StreamingMovies` | `object` | 3 | `No`: 2,785, `Yes`: 2,732, `No internet service`: 1,526 |
| `Contract` | `object` | 3 | `Month-to-month`: 3,875, `Two year`: 1,695, `One year`: 1,473 |
| `PaperlessBilling` | `object` | 2 | `Yes`: 4,171, `No`: 2,872 |
| `PaymentMethod` | `object` | 4 | `Electronic check`: 2,365, `Mailed check`: 1,612, `Bank transfer (automatic)`: 1,544, `Credit card (automatic)`: 1,522 |
