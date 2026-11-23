# Customer Churn Prediction — End-to-End Machine Learning System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

An enterprise-ready machine learning system designed to predict telecommunication customer churn, uncover key attrition drivers, provide SHAP-based explainability, and serve real-time predictions through a REST API.

---

## 📌 Project Overview
This project is structured into **nine phases** across **two major releases**. A phase is only considered complete when its formal exit criteria and validation checks pass.

### Phase Status Tracker
| Phase | Release | Description | Status |
|:---:|:---:|:---|:---:|
| **0** | Release 1 | Project Setup, Governance & Planning | ✅ **Done** |
| **1** | Release 1 | Data Collection & Understanding | ⬜ Not started |
| **2** | Release 1 | Data Cleaning & Preprocessing Pipeline | ⬜ Not started |
| **3** | Release 1 | Exploratory Data Analysis (EDA) | ⬜ Not started |
| **4** | Release 1 | Feature Engineering & Selection | ⬜ Not started |
| **5** | Release 1 | Model Development & Benchmark Evaluation | ⬜ Not started |
| **6** | Release 2 | Hyperparameter Optimization & SHAP Explainability | ⬜ Not started |
| **7** | Release 2 | FastAPI REST API Deployment & Docker | ⬜ Not started |
| **8** | Release 2 | Model Governance, Drift Monitoring & Portfolio Docs | ⬜ Not started |

---

## 🛠️ Technology Stack
- **Language:** Python 3.11
- **Data Manipulation:** Pandas, NumPy
- **Visualizations:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainability:** SHAP
- **API & Serving:** FastAPI, Uvicorn, Pydantic
- **Model Serialization:** Joblib
- **Containerization:** Docker
- **Testing & Tooling:** Pytest, UV package manager, Git

---

## 📂 Repository Structure
```
customer-churn-prediction/
├── data/
│   ├── raw/                  # Original raw immutable dataset (Telco-Customer-Churn.csv)
│   └── processed/            # Cleaned, transformed, and split data artifacts
├── docs/
│   ├── project_charter.md    # Formal business objectives, metrics, and governance
│   └── dataset_info.md       # Complete dataset schema, data dictionary, and nuances
├── notebooks/                # Exploratory and analytical Jupyter notebooks
├── src/
│   ├── __init__.py
│   ├── config.py             # Central project paths, seeds, and feature taxonomy
│   ├── data/                 # Ingestion, validation, and preprocessing modules
│   │   ├── __init__.py
│   │   └── download_data.py
│   ├── features/             # Feature engineering and transformation pipelines
│   │   └── __init__.py
│   ├── models/               # Model training, hyperparameter tuning, evaluation
│   │   └── __init__.py
│   └── api/                  # FastAPI inference application and schemas
│       └── __init__.py
├── tests/                    # Automated testing suite and phase exit verifications
│   ├── __init__.py
│   └── test_environment.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart & Setup

### 1. Clone & Navigate
```bash
git clone https://github.com/organization/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Set Up Virtual Environment
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Ingest and Verify Raw Dataset
```bash
python -m src.data.download_data
```

### 5. Run Phase 0 Validation Tests
```bash
pytest tests/test_environment.py -v
```
