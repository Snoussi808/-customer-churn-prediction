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
| **1** | Release 1 | Data Collection & Understanding | ✅ **Done** |
| **2** | Release 1 | Data Cleaning & Preprocessing Pipeline | ✅ **Done** |
| **3** | Release 1 | Exploratory Data Analysis (EDA) | ✅ **Done** |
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
│   ├── project_charter.md            # Formal business objectives, metrics, and governance
│   ├── dataset_info.md               # Complete dataset schema, data dictionary, and nuances
│   ├── data_understanding_report.md  # Phase 1 automated data understanding report
│   ├── preprocessing_report.md       # Phase 2 data cleaning & preprocessing report
│   └── eda_report.md                 # Phase 3 exploratory data analysis report
├── models/
│   └── preprocessor.joblib           # Fitted scikit-learn preprocessing pipeline
├── notebooks/
│   ├── 01_data_collection_and_understanding.ipynb
│   └── 03_exploratory_data_analysis.ipynb
├── reports/
│   ├── figures/                      # Phase 3 EDA visualizations (PNG)
│   ├── phase1_data_profile.json      # Machine-readable Phase 1 dataset profile
│   ├── phase2_preprocessing_report.json
│   └── phase3_eda_summary.json
├── scripts/
│   ├── init_git.py           # Repository initialization & commit helper
│   └── run.py                # Unified dev/build/prod task runner
├── src/
│   ├── __init__.py
│   ├── config.py             # Central project paths, seeds, and feature taxonomy
│   ├── data/                 # Ingestion, inspection, preprocessing, and EDA modules
│   │   ├── __init__.py
│   │   ├── download_data.py
│   │   ├── inspect_data.py
│   │   ├── preprocess.py
│   │   └── eda.py
│   ├── features/             # Feature engineering and transformation pipelines
│   │   └── __init__.py
│   ├── models/               # Model training, hyperparameter tuning, evaluation
│   │   └── __init__.py
│   └── api/                  # FastAPI inference application and schemas
│       └── __init__.py
├── tests/                    # Automated testing suite and phase exit verifications
│   ├── __init__.py
│   ├── test_environment.py
│   ├── test_phase1_data_understanding.py
│   ├── test_phase2_preprocessing.py
│   ├── test_phase3_eda.py
│   └── test_scripts.py
├── .gitignore
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart & Project Commands

### 1. Set Up Virtual Environment & Dependencies
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
# Optional editable install for CLI entrypoints (churn-download, churn-inspect, churn-preprocess, churn-eda):
pip install -e ".[dev]" --no-build-isolation
```

### 2. Development, Build & Production Commands
Use `scripts/run.py` (cross-platform) or `Makefile`:

```bash
# Ingest and verify raw dataset
python scripts/run.py download

# Run Phase 1 data understanding & generate reports
python scripts/run.py inspect

# Run Phase 2 data cleaning, splitting & preprocessing
python scripts/run.py preprocess

# Run Phase 3 exploratory data analysis & visualizations
python scripts/run.py eda

# Run full test suite (Phases 0-3 + scripts)
python scripts/run.py test

# Development workflow (inspect + preprocess + eda + test)
python scripts/run.py dev

# Build check (compileall + pyproject.toml validation)
python scripts/run.py build

# End-to-end production pipeline (download -> inspect -> preprocess -> eda -> test)
python scripts/run.py prod
```
