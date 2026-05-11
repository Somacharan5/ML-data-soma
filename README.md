# Credit Card Fraud Detection — ML System Design Project

An end-to-end MLOps system for real-time credit card fraud detection, built using
**MLflow**, **FastAPI**, and **Docker**.

---

## Architecture Overview

```
Raw Data (Kaggle CSV)
        │
        ▼
┌─────────────────────┐
│  DataPreprocessor   │  ← Scale features, remove dupes, SMOTE
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  FraudModelTrainer  │  ← Train RandomForest, track with MLflow
└─────────────────────┘
        │ saves artifacts/fraud_model.pkl
        ▼
┌─────────────────────┐
│   FastAPI Server    │  ← Real-time /predict endpoint
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   Docker Container  │  ← Packaged, portable deployment
└─────────────────────┘
```

---

## Project Structure

```
fraud-detection/
├── data/
│   └── raw/                  # Place creditcard.csv here
├── src/
│   ├── data/
│   │   └── preprocessor.py   # DataPreprocessor class
│   ├── models/
│   │   └── trainer.py        # FraudModelTrainer with MLflow
│   ├── api/
│   │   └── app.py            # FastAPI inference server
│   └── utils/
│       └── logger.py         # Centralized logging
├── tests/
│   └── test_fraud_system.py  # Unit + integration tests
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions CI/CD
├── artifacts/                # Saved model & scaler (auto-generated)
├── logs/                     # Runtime logs (auto-generated)
├── mlruns/                   # MLflow experiment data (auto-generated)
├── main.py                   # CLI entry point
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/fraud-detection.git
cd fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download dataset
Download `creditcard.csv` from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data

Place it at: `data/raw/creditcard.csv`

---

## Usage

### Train the model
```bash
python main.py --mode train
```

This will:
- Preprocess data (scale + SMOTE)
- Train a Random Forest classifier
- Log all metrics and the model to MLflow
- Save `artifacts/fraud_model.pkl` and `artifacts/scaler.pkl`

### View MLflow experiments
```bash
mlflow ui
# Open http://localhost:5000 in your browser
```

### Start the prediction API
```bash
python main.py --mode serve
# Open http://localhost:8000/docs for Swagger UI
```

### Run tests
```bash
pytest tests/ -v
```

---

## Docker

### Build and run with Docker Compose
```bash
# Start both the API and MLflow UI
docker-compose up --build

# API:      http://localhost:8000/docs
# MLflow:   http://localhost:5000
```

### Or build manually
```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts fraud-detection-api
```

---

## API Reference

### `GET /health`
Returns API status and whether the model is loaded.

### `POST /predict`
Accepts a transaction feature vector and returns:
```json
{
  "transaction_id": "TX-00000001",
  "prediction": 1,
  "fraud_probability": 0.8732,
  "risk_label": "HIGH",
  "latency_ms": 4.21
}
```

### `POST /predict/batch`
Accepts a list of transactions.

---

## MLOps Tools & Justification

| Tool | Why | Where in lifecycle |
|---|---|---|
| **MLflow** | Track experiments, compare runs, model registry | Training |
| **FastAPI** | High-performance async API, auto Swagger docs | Serving |
| **Docker** | Reproducible environment, portable deployment | Deployment |
| **GitHub Actions** | Automated testing on every push | CI/CD |

---

## Key Design Decisions

- **SMOTE over undersampling**: Preserves all legitimate transactions while generating synthetic fraud examples. The dataset has only 0.17% fraud — undersampling would discard 99%+ of data.
- **Random Forest over Deep Learning**: Interpretable, fast to train, handles tabular data well, no GPU required.
- **Recall prioritized over Precision**: A missed fraud (false negative) is far more costly than a false alarm (false positive).
- **Real-time serving via FastAPI**: Each transaction must be scored instantly at inference time, not in batch.

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **Recall** | % of actual frauds caught — most important metric |
| **Precision** | % of flagged transactions that are truly fraud |
| **F1 Score** | Balance between Precision and Recall |
| **ROC-AUC** | Model's discriminative ability across all thresholds |
| **Avg Precision** | Area under Precision-Recall curve — best for imbalanced data |
