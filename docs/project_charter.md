# Customer Churn Prediction — Project Charter

## 1. Executive Summary
Customer retention is a primary driver of profitability in telecommunications. Acquiring a new subscriber costs 5–7x more than retaining an existing one. This project implements an enterprise-grade, end-to-end Machine Learning pipeline to identify at-risk subscribers, uncover root causes of churn, and deliver actionable predictions to retention teams via a low-latency REST API.

---

## 2. Business Problem Statement
The telecommunications provider experiences customer churn across various subscription categories (phone, internet, streaming services). Key business pain points include:
- **Revenue Erosion:** Recurring subscription revenue loss from defecting customers.
- **High Replacement Cost:** Substantial marketing and sales expenditures required to replace lost accounts.
- **Reactive Retention:** Retention teams currently lack early warning indicators, contacting customers only after cancellation requests are initiated.

---

## 3. Project Objectives & Scope
The project is executed across two major releases adhering to strict phase-exit criteria:

### Release 1: Core Modeling Pipeline (Phases 0–5)
- **Phase 0:** Project setup, environment configuration, dependency locking, and charter.
- **Phase 1:** Data collection, schema inspection, feature taxonomy, and structural analysis.
- **Phase 2:** Reproducible data cleaning, handling missing values, type coercions, and leakage-free train/val/test splitting.
- **Phase 3:** Comprehensive Exploratory Data Analysis (EDA) on customer segments and churn drivers.
- **Phase 4:** Feature engineering, categorical encoding, scaling, and handling class imbalance.
- **Phase 5:** Baseline and ensemble model training (Logistic Regression, Decision Trees, Random Forest, XGBoost) and validation.

### Release 2: Optimization, Deployment & Governance (Phases 6–8)
- **Phase 6:** Hyperparameter optimization, decision threshold tuning, and SHAP explainability.
- **Phase 7:** Production REST API service using FastAPI, Pydantic validation, Joblib serialization, and Docker.
- **Phase 8:** Data drift monitoring, prediction tracking, and comprehensive documentation.

---

## 4. Key Performance Indicators & Exit Criteria

### Business KPIs
- **Churn Reduction:** Provide a targeted top 20% high-risk cohort capturing >60% of all potential churners.
- **Intervention ROI:** Maximize net retention value by targeting proactive offers to high-probability churners.

### Technical & Model Metrics
- **Primary Metric:** **ROC-AUC** ($\ge 0.84$) to evaluate rank-ordering capability independent of threshold.
- **Secondary Metric:** **Recall on Churn** ($\ge 0.75$) at an optimized operational decision threshold to minimize false negatives.
- **Operational Performance:** REST API inference latency $< 50\text{ ms}$ for single requests.
- **Code Quality:** Automated test suite with reproducible seed control across all data pipelines.

---

## 5. Stakeholders & Governance
- **Business Sponsor:** Head of Customer Retention & Marketing Operations.
- **Engineering Lead:** Machine Learning Engineering Team.
- **Exit Check Protocol:** A phase is marked "Done" strictly after all its documented exit criteria and automated validation tests pass.
