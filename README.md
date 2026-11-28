# CardioBricks: Cloud-Based Explainable AI for Cardiovascular Disease Prediction

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![React](https://img.shields.io/badge/React.js-Frontend-61DAFB)
![Azure](https://img.shields.io/badge/Microsoft%20Azure-Cloud-0078D4)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

CardioBricks is a cloud-based Explainable Artificial Intelligence (XAI) system that estimates a patient's 10-year risk of coronary heart disease (CHD) from clinical data. It combines an automated Azure data engineering pipeline built on the Medallion Architecture, a calibrated Random Forest classifier, SHAP-based explanations, a FastAPI REST backend, and a React.js dashboard.

> **Disclaimer:** CardioBricks is a research prototype developed as a Final Year Project. It is not a medical device and must not be used as a substitute for the judgment of qualified medical professionals.

---

## Table of Contents

- [Key Features](#key-features)
- [Screenshots](#screenshots)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Data Pipeline (Medallion Architecture)](#data-pipeline-medallion-architecture)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Results](#results)
- [Clinical Safety Rules](#clinical-safety-rules)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Team](#team)
- [License](#license)

---

## Key Features

- **Cloud data pipeline:** Automated ingestion and transformation with Azure Data Factory and Azure Databricks, organised into Bronze, Silver and Gold layers.
- **Risk prediction:** 10-year CHD risk probability from 15 clinical and demographic inputs, with risk categories (Low, Intermediate, High).
- **Explainability:** Global and per-patient SHAP explanations showing which factors increase or decrease the predicted risk.
- **Clinical safety layer:** Deterministic rules that raise the risk floor when life-threatening thresholds are detected, so that high-risk patients are not missed.
- **Dashboard and analytics:** Interactive React.js and Chart.js interface with prediction, analytics, SHAP explanation, history, and printable reports.
- **User accounts:** Registration, sign-in, profile management, and per-user prediction history.
- **REST API:** FastAPI backend with automatic Swagger UI documentation.

## Screenshots

**Application**

| Prediction Page | SHAP Explanation |
|---|---|
| ![Prediction Page](docs/screenshots/01-prediction-page.png) | ![SHAP Explanation](docs/screenshots/02-shap-explanation.png) |

| Analytics Dashboard | Prediction History |
|---|---|
| ![Analytics Dashboard](docs/screenshots/03-analytics-dashboard.png) | ![Prediction History](docs/screenshots/04-prediction-history.png) |

| Sign In | Register |
|---|---|
| ![Sign In](docs/screenshots/06-sign-in.png) | ![Register](docs/screenshots/07-register.png) |

**Data Pipeline (Azure)**

| Data Factory Pipeline | Data Lake Containers |
|---|---|
| ![ADF Pipeline](docs/screenshots/12-adf-pipeline.jpeg) | ![Containers](docs/screenshots/14-containers.jpeg) |

| Silver Dataset | Gold Dataset |
|---|---|
| ![Silver Dataset](docs/screenshots/16-silver-dataset.jpeg) | ![Gold Dataset](docs/screenshots/17-gold-dataset.jpeg) |

**Model Results**

| SHAP Impact | ROC-AUC Curve |
|---|---|
| ![SHAP Impact](docs/screenshots/18-shap-impact.png) | ![ROC-AUC](docs/screenshots/20-roc-auc.png) |

| Feature Importance | Confusion Matrix |
|---|---|
| ![Feature Importance](docs/screenshots/19-feature-importance.png) | ![Confusion Matrix](docs/screenshots/21-confusion-matrix.png) |

## ## System Architecture

```
Framingham Heart Study dataset (GitHub)
        │
        ▼
Azure Data Factory (ingestion & orchestration)
        │
        ▼
Azure Data Lake Storage Gen2
   Bronze (raw)  ──►  Silver (cleaned, Parquet)  ──►  Gold (ML-ready, Parquet + CSV)
        │                       ▲
        └── Azure Databricks (PySpark) ─┘
        │
        ▼
Model training (scikit-learn): Random Forest + Platt/sigmoid calibration + SHAP
        │
        ▼
FastAPI backend (REST API) ◄──► PostgreSQL (Supabase)
        │
        ▼
React.js + Chart.js dashboard
```

## Tech Stack

| Layer | Technologies |
|---|---|
| Cloud & data engineering | Microsoft Azure, Azure Data Factory, Azure Databricks, Azure Data Lake Storage Gen2, Apache Spark (PySpark) |
| Machine learning | Python 3.11, scikit-learn, pandas, NumPy, SHAP, XGBoost (comparison model) |
| Backend | FastAPI, Pydantic, PostgreSQL (Supabase) |
| Frontend | React.js, Chart.js |
| Authentication | Token-based (JWT) authentication |
| Testing | Postman, Swagger UI, Google Chrome |
| Version control | Git, GitHub |

## Data Pipeline (Medallion Architecture)

The data pipeline follows the Medallion Architecture, with each layer stored as a separate container in Azure Data Lake Storage Gen2.

**Bronze (raw data).** Azure Data Factory reads a configuration file and copies the raw Framingham dataset from GitHub into the Bronze container without modification. Adding a new dataset requires only a configuration change, not a change to the pipeline logic.

**Silver (cleaned data).** Databricks (PySpark) standardises and validates the data:
- Converts the string `NA` to `NULL`.
- Imputes `cigsPerDay` with the median for smokers and 0 for non-smokers.
- Imputes `heartRate`, `glucose`, `totChol`, and `BMI` with the median, and `education` and `BPMeds` with the mode.
- Removes duplicate records and standardises data types.
- Applies domain validation: age 32–70 years, BMI 10–60, and clinically acceptable ranges for cholesterol, blood pressure, heart rate, and glucose.

**Gold (ML-ready data).** The Silver data is transformed into the final training dataset:
- Log transformation, `log(x + 1)`, for the skewed variables `cigsPerDay`, `glucose`, and `totChol`.
- Feature engineering: Pulse Pressure = `sysBP − diaBP`, followed by a log transformation.
- Removal of remaining nulls and a fixed column order for reproducibility.
- Output stored in Parquet (Snappy compression) and CSV, with metadata recording the dataset version, row and column counts, and class distribution.

## Machine Learning Pipeline

**Dataset.** Framingham Heart Study dataset: 4,240 records and 15 base features. The target variable `TenYearCHD` is imbalanced, with 15.2% positive and 84.8% negative cases.

**Input features (15):** `male`, `age`, `education`, `currentSmoker`, `cigsPerDay`, `BPMeds`, `prevalentStroke`, `prevalentHyp`, `diabetes`, `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, `glucose`.

**Training steps:**
1. Median imputation of missing numerical values.
2. Feature scaling with `StandardScaler`.
3. Class balancing with SMOTE, applied to the training data only.
4. Feature engineering: pulse pressure, age–BMI interaction, cholesterol-to-age ratio, and mean arterial pressure.
5. Hyperparameter tuning of Random Forest with GridSearchCV and 5-fold cross-validation.
6. Probability calibration with `CalibratedClassifierCV` (sigmoid / Platt scaling).
7. Decision threshold optimised on validation data (threshold ≈ 0.47 instead of the default 0.50).
8. Serialisation of the model and preprocessing artifacts for deployment.

**Explainability.** SHAP TreeExplainer provides global feature importance and local, per-patient contributions (force and waterfall plots).

**Risk categories** (based on clinical guidelines):

| Category | 10-year CHD risk |
|---|---|
| Low | < 10% |
| Intermediate | 10% – 20% |
| High | > 20% |

## Results

Six algorithms were evaluated on the same processed dataset.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 Score (%) | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 65.71 | 62.73 | 69.45 | 65.92 | 0.6587 |
| K-Nearest Neighbors | 81.94 | 73.17 | 98.18 | 83.85 | 0.8265 |
| Support Vector Machine | 78.99 | 73.69 | 87.09 | 79.83 | 0.7934 |
| Naive Bayes | 56.94 | 69.85 | 17.27 | 27.69 | 0.5523 |
| **Random Forest (deployed)** | **90.36** | **87.91** | **92.55** | **90.17** | **0.9046** |
| XGBoost | 90.19 | 89.51 | 90.00 | 89.75 | 0.9018 |

**Final model: Random Forest.** It achieved the highest accuracy, F1 score, and ROC-AUC among the evaluated models, with strong recall, which matters in screening because missing a high-risk patient has serious consequences. XGBoost performed almost identically and had slightly higher precision.

The Random Forest ROC-AUC of 0.9046 indicates strong ability to separate patients who will develop CHD from those who will not. Feature importance and SHAP analysis identify age, systolic blood pressure, total cholesterol, glucose, BMI, cigarettes per day, pulse pressure, and diabetes as the most influential predictors, which is consistent with established cardiovascular risk factors.

**Example SHAP explanations:**
- A 67-year-old smoker with diabetes and hypertension received a predicted risk of **89%**. Age, diabetes, high blood pressure, and smoking were the main contributors.
- A 42-year-old non-smoker with normal blood pressure and healthy BMI received a predicted risk of **11%**. These favourable characteristics reduced the predicted risk.

## Clinical Safety Rules

Model predictions are passed through a deterministic rule engine. When a life-threatening condition is detected, the engine enforces a minimum risk floor regardless of the model output, which reduces the chance of false negatives in high-risk patients.

| Condition | Minimum risk floor |
|---|---|
| Systolic BP ≥ 180 mmHg **or** diastolic BP ≥ 120 mmHg | 85% |
| Total cholesterol ≥ 300 mg/dL | 80% |
| Prevalent stroke history | 75% |
| Age > 60 **with** smoking **and** systolic BP > 160 mmHg | 70% |

## API Endpoints

Interactive documentation is available at `/docs` (Swagger UI) once the backend is running.

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Predict CHD risk for a patient and return the risk probability, risk class, and SHAP explanation |
| `/dashboard` | GET | Retrieve aggregated analytics for the dashboard |
| `/history` | GET | Retrieve previous predictions for a user |
| `/save-prediction` | POST | Store a prediction result in the database |
| `/auth/register` | POST | Register a new user account |
| `/auth/login` | POST | Authenticate an existing user |
| `/profile/update` | PUT / POST | Update the user profile |
| `/health` | GET | Check backend availability |

Average backend response time was measured at under 500 ms during testing.

## Project Structure

```
CardioBricks/
├── backend/              # FastAPI backend (add code here)
├── frontend/             # React.js frontend (add code here)
├── data_engineering/     # Azure Databricks / Data Factory notebooks (add code here)
├── ml/
│   ├── train_model.py    # Trains 6 models, SMOTE, calibration, SHAP, saves final_model.pkl
│   └── README.md
├── docs/
│   ├── CardioBricks_Final_Report.pdf
│   ├── report_latex_source.zip
│   ├── diagrams/         # Architecture, ERD, DFD, use case, medallion diagrams
│   └── screenshots/      # Images used in this README
└── README.md
```

## ## Getting Started

### Prerequisites

- Python 3.11
- Node.js (LTS) and npm
- A PostgreSQL database (Supabase or any PostgreSQL instance)
- Git
- *(Optional, for the data pipeline)* A Microsoft Azure subscription with Data Factory, Databricks, and Data Lake Storage Gen2

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/CardioBricks.git
cd CardioBricks
```

### 2. Backend setup

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the `backend/` folder with your database connection string:

```env
DATABASE_URL=postgresql://<user>:<password>@<host>:5432/<database>
```

Start the API server:

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`, and the Swagger UI at `http://127.0.0.1:8000/docs`.

### 3. Frontend setup

```bash
cd ../frontend
npm install
npm start
```

Open `http://localhost:3000` in your browser.

### 4. (Optional) Azure data pipeline

1. Create a resource group, an Azure Data Lake Storage Gen2 account, and three containers: `bronze`, `silver`, and `gold`.
2. Create an Azure Data Factory instance and a Databricks workspace.
3. Register an application in Microsoft Entra ID, create client credentials, and assign it the **Storage Blob Data Contributor** role on the storage account.
4. Import the notebooks from `data_engineering/` into Databricks and run the Silver and Gold transformations.
5. Run the Data Factory pipeline to move data from GitHub through the Bronze, Silver, and Gold layers.

## Testing

Testing covered unit tests, functional tests, integration tests, and user acceptance testing, using Postman, Swagger UI, and Google Chrome.

| Test type | Scope | Result |
|---|---|---|
| Unit testing (UT-01 to UT-08) | Data loader, missing-value handling, feature engineering, RF training, SHAP engine, prediction API, dashboard analytics, safety rules | 8 / 8 passed |
| Functional testing (Tests 1–8) | Registration, login, dashboard, heart disease prediction, SHAP explainability, prediction history, profile management, logout | 8 / 8 passed |
| Integration testing (IT-01 to IT-08) | Frontend–backend, backend–model, backend–SHAP, dashboard API, Azure Data Factory–Data Lake, Databricks–Gold layer, prediction–safety rules, end-to-end flow | 8 / 8 passed |

## Limitations

- The model was trained and evaluated on a single public dataset (Framingham Heart Study). Its performance on other populations and healthcare settings has not been verified.
- The system is a prototype and has not undergone clinical validation or regulatory approval.
- Random Forest and XGBoost performed closely, so the choice of model is based on small differences in metrics.
- The safety rules are fixed thresholds and have not been validated against clinical outcomes.

## Future Work

- Validate the system on larger and more diverse clinical datasets from different healthcare environments.
- Evaluate advanced machine learning and deep learning models within the same cloud architecture.
- Integrate with electronic health record (EHR) systems and wearable health devices for continuous monitoring.
- Add scheduled retraining and model drift monitoring.
- Extend the framework to other chronic diseases.
- Support interoperability standards such as HL7 FHIR.

## Team

**Department of Computer Science, University of Wah, Wah Cantt**

| Name | Roll Number |
|---|---|
| Zeeshan Ahmed | UW-22-CS-BS-068 |
| Muhammad Daniyal | UW-22-CS-BS-095 |
| Adeel Raza | UW-22-CS-BS-100 |

**Supervisor:** Ms. Habiba Arshad, Lecturer, Department of Computer Science

Submitted in partial fulfilment of the requirements for the degree of Bachelor of Science in Computer Science (Session 2022–2026).

## License

This project was developed as an academic Final Year Project. Add a `LICENSE` file if you want to specify terms for reuse.
