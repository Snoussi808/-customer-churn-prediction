# Phase 3: Exploratory Data Analysis (EDA) Report

> **Source Split:** `data/processed/train_clean.csv` (4,577 rows, leakage-free)  
> **Overall Training Churn Rate:** 26.55%

---

## 1. Key Churn Patterns & Business Takeaways

1. **Contract Commitment is the Strongest Structural Driver:** Month-to-month subscribers churn at a dramatically higher rate than 1-year or 2-year contract holders.
2. **Tenure & Early Lifecycle Risk:** Customers in their first `0-12 months` exhibit the highest attrition; retained customers have substantially higher median tenure.
3. **Pricing & Fiber Optic Segment:** Churned customers pay higher median `MonthlyCharges`, driven heavily by `Fiber optic` internet subscribers without add-on protections.
4. **Security & Support Add-ons Reduce Churn:** Subscribers lacking `OnlineSecurity` or `TechSupport` churn far more frequently than those enrolled in those services.
5. **Billing & Demographics:** `Electronic check` payment users, `PaperlessBilling` customers, and `SeniorCitizen` subscribers show elevated churn rates, while `Partner` and `Dependents` correlate with higher retention.

---

## 2. Numerical Features vs. Churn

| Feature | Corr w/ Churn | Retained Mean (Median) | Churned Mean (Median) |
|---|---:|---:|---:|
| `tenure` | -0.3467 | 37.47 (37.0) | 18.11 (10.0) |
| `MonthlyCharges` | 0.193 | 61.27 (64.38) | 74.4 (79.75) |
| `TotalCharges` | -0.1981 | 2558.63 (1672.88) | 1534.85 (680.05) |

---

## 3. Churn by Tenure Cohort

| Tenure Cohort | Customers | Churned | Churn Rate |
|---|---:|---:|---:|
| 0-12 months | 1,434 | 675 | 47.07% |
| 13-24 months | 666 | 193 | 28.98% |
| 25-48 months | 1,025 | 202 | 19.71% |
| 49-72 months | 1,452 | 145 | 9.99% |

---

## 4. Key Demographic & Account Breakdowns

### Demographics

| Attribute | Top-Risk Category | Top Churn Rate | Lowest-Risk Category | Lowest Churn Rate |
|---|---|---:|---|---:|
| `gender` | `Female` | 26.84% | `Male` | 26.26% |
| `SeniorCitizen` | `Yes` | 40.84% | `No` | 23.8% |
| `Partner` | `No` | 33.14% | `Yes` | 19.47% |
| `Dependents` | `No` | 31.66% | `Yes` | 14.59% |

### Account & Service Characteristics

| Attribute | Top-Risk Category | Top Churn Rate | Lowest-Risk Category | Lowest Churn Rate |
|---|---|---:|---|---:|
| `Contract` | `Month-to-month` | 42.66% | `Two year` | 2.62% |
| `InternetService` | `Fiber optic` | 42.03% | `No` | 7.5% |
| `PaymentMethod` | `Electronic check` | 45.17% | `Credit card (automatic)` | 15.13% |
| `PaperlessBilling` | `Yes` | 33.31% | `No` | 16.5% |
| `OnlineSecurity` | `No` | 41.87% | `No internet service` | 7.5% |
| `TechSupport` | `No` | 41.79% | `No internet service` | 7.5% |
| `OnlineBackup` | `No` | 40.22% | `No internet service` | 7.5% |
| `DeviceProtection` | `No` | 39.1% | `No internet service` | 7.5% |
| `StreamingTV` | `No` | 33.17% | `No internet service` | 7.5% |
| `StreamingMovies` | `No` | 33.5% | `No internet service` | 7.5% |
| `PhoneService` | `Yes` | 26.7% | `No` | 25.21% |
| `MultipleLines` | `Yes` | 28.81% | `No` | 24.84% |

---

## 5. High-Risk Segment Matrix (`Contract` × `InternetService`)

| Contract | Internet Service | Customers | Churn Rate |
|---|---|---:|---:|
| Month-to-month | Fiber optic | 1,381 | 54.89% |
| Month-to-month | DSL | 801 | 31.96% |
| One year | Fiber optic | 342 | 19.3% |
| Month-to-month | No | 352 | 19.03% |
| One year | DSL | 365 | 9.59% |
| Two year | Fiber optic | 278 | 6.12% |
| Two year | DSL | 423 | 2.13% |
| One year | No | 230 | 1.74% |
| Two year | No | 405 | 0.74% |

---

## 6. Generated Visualizations

1. ![Churn Overview and Demographics](../reports/figures/01_churn_overview_and_demographics.png)
2. ![Numerical Distributions by Churn](../reports/figures/02_numerical_distributions_by_churn.png)
3. ![Account and Service Churn Rates](../reports/figures/03_account_and_service_churn_rates.png)
4. ![Correlation and Segment Heatmap](../reports/figures/04_correlation_and_segment_heatmap.png)
