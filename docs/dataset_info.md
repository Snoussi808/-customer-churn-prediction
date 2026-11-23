# IBM Telco Customer Churn Dataset Specification

## 1. Dataset Overview
- **Dataset Name:** IBM Telco Customer Churn
- **Canonical Filename:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (saved as `Telco-Customer-Churn.csv`)
- **Primary Source:** IBM Business Analytics Sample Datasets / Kaggle
- **Primary URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Backup Mirror:** `https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Granularity:** One record per customer account.
- **Total Records:** 7,043 rows
- **Total Attributes:** 21 columns (20 features + 1 target)
- **Target Variable:** `Churn` (Binary: `"Yes"`, `"No"`)
- **Class Balance:**
  - `No` (Retained): ~5,174 customers (73.46%)
  - `Yes` (Churned): ~1,869 customers (26.54%)

---

## 2. Feature Taxonomy

### A. Identifier
| Feature Name | Type | Description | Notes |
|---|---|---|---|
| `customerID` | String | Unique customer identifier | Alphanumeric (e.g. `7590-VHVEG`). Dropped before modeling. |

### B. Customer Demographics
| Feature Name | Type | Value Domain | Description |
|---|---|---|---|
| `gender` | Categorical | `Female`, `Male` | Customer biological gender |
| `SeniorCitizen` | Binary Int | `0`, `1` | Indicates if customer is 65+ years old |
| `Partner` | Categorical | `Yes`, `No` | Indicates if customer has a partner |
| `Dependents` | Categorical | `Yes`, `No` | Indicates if customer lives with dependents |

### C. Account & Financial Information
| Feature Name | Type | Value Domain | Description |
|---|---|---|---|
| `tenure` | Numeric (Int) | `0` to `72` | Number of months customer has been with the company |
| `Contract` | Categorical | `Month-to-month`, `One year`, `Two year` | Contractual commitment term |
| `PaperlessBilling` | Categorical | `Yes`, `No` | Enrolled in electronic billing statements |
| `PaymentMethod` | Categorical | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` | Payment payment channel |
| `MonthlyCharges` | Numeric (Float) | `$18.25` to `$118.75` | Amount charged to customer on a monthly basis |
| `TotalCharges` | Numeric (Float/Str) | `$18.80` to `$8684.80` | Total cumulative charges billed over tenure. *Note: 11 blank strings for tenure=0 to be handled.* |

### D. Subscribed Services
| Feature Name | Type | Value Domain | Description |
|---|---|---|---|
| `PhoneService` | Categorical | `Yes`, `No` | Subscribed to landline phone service |
| `MultipleLines` | Categorical | `No phone service`, `No`, `Yes` | Subscribed to multiple phone lines |
| `InternetService` | Categorical | `DSL`, `Fiber optic`, `No` | Internet connection technology |
| `OnlineSecurity` | Categorical | `No internet service`, `No`, `Yes` | Subscribed to cybersecurity add-on |
| `OnlineBackup` | Categorical | `No internet service`, `No`, `Yes` | Subscribed to cloud backup add-on |
| `DeviceProtection` | Categorical | `No internet service`, `No`, `Yes` | Subscribed to hardware warranty/protection |
| `TechSupport` | Categorical | `No internet service`, `No`, `Yes` | Subscribed to priority technical support |
| `StreamingTV` | Categorical | `No internet service`, `No`, `Yes` | Subscribed to television streaming package |
| `StreamingMovies` | Categorical | `No internet service`, `No`, `Yes` | Subscribed to movie streaming package |

---

## 3. Known Data Quality Nuances
1. **`TotalCharges` Blank Values:** 11 records have whitespace (`" "`) instead of numeric charges. All 11 records correspond to customers with `tenure == 0`.
2. **Sub-service dependencies:** Features like `OnlineSecurity` and `MultipleLines` encode service absence as `"No internet service"` or `"No phone service"` rather than `"No"`.
3. **No Duplicate Rows:** The `customerID` is primary key across all 7,043 rows.
