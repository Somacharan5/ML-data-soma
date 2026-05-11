"""
FastAPI application for real-time fraud detection inference.

This API serves the trained fraud detection model as an HTTP endpoint.
It receives transaction features, runs the model, and returns:
  - fraud prediction (0 or 1)
  - fraud probability score
  - risk label

FastAPI was chosen because:
  - Automatic OpenAPI / Swagger docs at /docs
  - Async-ready and high performance
  - Type-safe request/response via Pydantic
  - Production-grade with minimal boilerplate
"""

import pickle
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class TransactionFeatures(BaseModel):
    """
    Input schema for a single transaction.
    V1–V28 are PCA-transformed features from the Kaggle dataset.
    Amount and Time are scaled before inference.
    """

    Time: float = Field(..., description="Seconds elapsed since first transaction")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., description="Transaction amount in USD")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Time": 0.0,
                "V1": -1.3598071,
                "V2": -0.0727811,
                "V3": 2.5363467,
                "V4": 1.3781552,
                "V5": -0.3383208,
                "V6": 0.4623878,
                "V7": 0.2395985,
                "V8": 0.0986979,
                "V9": 0.3637870,
                "V10": 0.0907941,
                "V11": -0.5515995,
                "V12": -0.6178009,
                "V13": -0.9913898,
                "V14": -0.3111694,
                "V15": 1.4681770,
                "V16": -0.4704004,
                "V17": 0.2079708,
                "V18": 0.0257905,
                "V19": 0.4039936,
                "V20": 0.2514120,
                "V21": -0.0183066,
                "V22": 0.2778376,
                "V23": -0.1104739,
                "V24": 0.0669280,
                "V25": 0.1285394,
                "V26": -0.1891148,
                "V27": 0.1335585,
                "V28": -0.0210530,
                "Amount": 149.62,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Output schema returned by the /predict endpoint."""

    transaction_id: str
    prediction: int = Field(..., description="0 = Legitimate, 1 = Fraud")
    fraud_probability: float = Field(..., description="Model confidence (0–1)")
    risk_label: str = Field(..., description="LOW / MEDIUM / HIGH")
    latency_ms: float = Field(..., description="Inference time in milliseconds")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


# ---------------------------------------------------------------------------
# App State
# ---------------------------------------------------------------------------

app_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the model on startup and cleans up on shutdown."""
    logger.info("Loading fraud detection model...")
    try:
        with open("artifacts/fraud_model.pkl", "rb") as f:
            app_state["model"] = pickle.load(f)
        with open("artifacts/scaler.pkl", "rb") as f:
            app_state["scaler"] = pickle.load(f)
        logger.info("Model and scaler loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(
            f"Model/scaler not found: {e}. "
            "Run training first (python main.py --mode train)."
        )
        app_state["model"] = None
        app_state["scaler"] = None
    yield
    logger.info("Shutting down API server.")
    app_state.clear()


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Real-time credit card fraud detection using a trained ML model. "
        "Part of the MLOps System Design project."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_tx_counter = 0


@app.get("/", tags=["Root"])
def root():
    return {"message": "Fraud Detection API is running. Visit /docs for Swagger UI."}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Returns API health status and whether the model is loaded."""
    return HealthResponse(
        status="healthy",
        model_loaded=app_state.get("model") is not None,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(transaction: TransactionFeatures):
    """
    Accepts a transaction's feature vector and returns a fraud prediction.

    - **prediction**: 0 = Legitimate, 1 = Fraud
    - **fraud_probability**: Model's confidence score (higher = more suspicious)
    - **risk_label**: LOW (<0.3), MEDIUM (0.3–0.7), HIGH (>0.7)
    """
    if app_state.get("model") is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run training first.",
        )

    global _tx_counter
    _tx_counter += 1
    transaction_id = f"TX-{_tx_counter:08d}"

    start = time.time()

    # Build feature array in the same column order as training
    feature_names = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount"]
    )
    features = np.array(
        [getattr(transaction, f) for f in feature_names]
    ).reshape(1, -1)

    # Scale Amount and Time (columns 0 and 29)
    scaler = app_state["scaler"]
    features[0, 0] = scaler.transform([[features[0, 0]]])[0][0]   # Time
    features[0, -1] = scaler.transform([[features[0, -1]]])[0][0] # Amount

    model = app_state["model"]
    prediction = int(model.predict(features)[0])
    fraud_prob = float(model.predict_proba(features)[0][1])

    latency_ms = (time.time() - start) * 1000

    # Risk label
    if fraud_prob < 0.3:
        risk_label = "LOW"
    elif fraud_prob < 0.7:
        risk_label = "MEDIUM"
    else:
        risk_label = "HIGH"

    logger.info(
        f"[{transaction_id}] prediction={prediction}, "
        f"prob={fraud_prob:.4f}, risk={risk_label}, "
        f"latency={latency_ms:.2f}ms"
    )

    return PredictionResponse(
        transaction_id=transaction_id,
        prediction=prediction,
        fraud_probability=round(fraud_prob, 4),
        risk_label=risk_label,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(transactions: list[TransactionFeatures]):
    """
    Accepts a list of transactions and returns predictions for all.
    Useful for testing multiple transactions at once.
    """
    return [predict(tx) for tx in transactions]


if __name__ == "__main__":
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)
