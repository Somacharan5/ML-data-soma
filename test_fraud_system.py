"""
Tests for the Fraud Detection System.

Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
import pickle
import os


# -----------------------------------------------------------------------
# Preprocessor Tests
# -----------------------------------------------------------------------

class TestDataPreprocessor:
    """Tests for the DataPreprocessor class."""

    def _make_sample_df(self, n=1000, fraud_ratio=0.01):
        """Creates a synthetic dataset resembling the Kaggle creditcard.csv."""
        np.random.seed(42)
        n_fraud = int(n * fraud_ratio)
        n_legit = n - n_fraud

        data = {
            "Time": np.random.uniform(0, 172800, n),
            **{f"V{i}": np.random.randn(n) for i in range(1, 29)},
            "Amount": np.random.uniform(0.01, 5000, n),
            "Class": [0] * n_legit + [1] * n_fraud,
        }
        return pd.DataFrame(data)

    def test_clean_data_removes_duplicates(self):
        """DataPreprocessor should remove duplicate rows."""
        from src.data.preprocessor import DataPreprocessor

        preprocessor = DataPreprocessor(data_path="dummy.csv")
        df = self._make_sample_df()
        df_with_dupes = pd.concat([df, df.head(10)], ignore_index=True)

        cleaned = preprocessor.clean_data(df_with_dupes)
        assert len(cleaned) == len(df), "Duplicates should be removed."

    def test_clean_data_scales_amount_and_time(self):
        """Amount and Time should be scaled to approximately zero mean."""
        from src.data.preprocessor import DataPreprocessor

        preprocessor = DataPreprocessor(data_path="dummy.csv")
        df = self._make_sample_df()
        cleaned = preprocessor.clean_data(df)

        # After StandardScaler, mean should be close to 0
        assert abs(cleaned["Amount"].mean()) < 0.1
        assert abs(cleaned["Time"].mean()) < 0.1

    def test_split_data_proportions(self):
        """Train/test split should respect test_size=0.2."""
        from src.data.preprocessor import DataPreprocessor

        preprocessor = DataPreprocessor(data_path="dummy.csv", test_size=0.2)
        df = self._make_sample_df(n=1000)
        df = preprocessor.clean_data(df)
        X_train, X_test, y_train, y_test = preprocessor.split_data(df)

        total = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total
        assert abs(test_ratio - 0.2) < 0.02, f"Test ratio {test_ratio} too far from 0.2"

    def test_smote_balances_classes(self):
        """After SMOTE, fraud and legit classes should be equal."""
        from src.data.preprocessor import DataPreprocessor

        preprocessor = DataPreprocessor(data_path="dummy.csv")
        df = self._make_sample_df(n=2000, fraud_ratio=0.02)
        df = preprocessor.clean_data(df)
        X_train, _, y_train, _ = preprocessor.split_data(df)
        X_res, y_res = preprocessor.apply_smote(X_train, y_train)

        counts = pd.Series(y_res).value_counts()
        assert counts[0] == counts[1], "SMOTE should balance classes."


# -----------------------------------------------------------------------
# Trainer Tests
# -----------------------------------------------------------------------

class TestFraudModelTrainer:
    """Tests for the FraudModelTrainer class."""

    def _make_data(self, n=500):
        np.random.seed(0)
        X = np.random.randn(n, 30)
        y = np.random.choice([0, 1], size=n, p=[0.9, 0.1])
        return X, y

    def test_invalid_model_type_raises(self):
        """Unsupported model type should raise ValueError."""
        from src.models.trainer import FraudModelTrainer

        with pytest.raises(ValueError):
            FraudModelTrainer(model_type="xgboost_invalid")

    def test_default_params_random_forest(self):
        """Default params for random_forest should include n_estimators."""
        from src.models.trainer import FraudModelTrainer

        trainer = FraudModelTrainer(model_type="random_forest")
        assert "n_estimators" in trainer.params

    def test_metrics_keys(self):
        """compute_metrics should return all expected keys."""
        from src.models.trainer import FraudModelTrainer

        trainer = FraudModelTrainer(model_type="random_forest")
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.4, 0.1, 0.9])

        metrics = trainer.compute_metrics(y_true, y_pred, y_prob)
        for key in ["precision", "recall", "f1_score", "roc_auc", "avg_precision"]:
            assert key in metrics, f"Missing metric: {key}"


# -----------------------------------------------------------------------
# API Tests
# -----------------------------------------------------------------------

class TestFraudAPI:
    """Integration tests for the FastAPI prediction endpoint."""

    @pytest.fixture
    def client(self, tmp_path):
        """Creates a TestClient with a mocked trained model."""
        from sklearn.ensemble import RandomForestClassifier
        from src.api.app import app, app_state
        from sklearn.preprocessing import StandardScaler

        # Train a tiny mock model
        X = np.random.randn(100, 30)
        y = np.random.choice([0, 1], 100)
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(X, y)

        scaler = StandardScaler()
        scaler.fit(np.random.randn(100, 1))

        app_state["model"] = model
        app_state["scaler"] = scaler

        return TestClient(app)

    def _sample_payload(self):
        return {
            "Time": 0.0,
            "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
            "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
            "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
            "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
            "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
            "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
            "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
            "Amount": 149.62,
        }

    def test_health_endpoint(self, client):
        """Health endpoint should return 200 with model_loaded=True."""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_predict_returns_valid_response(self, client):
        """Predict endpoint should return prediction, probability, risk_label."""
        resp = client.post("/predict", json=self._sample_payload())
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in [0, 1]
        assert 0.0 <= data["fraud_probability"] <= 1.0
        assert data["risk_label"] in ["LOW", "MEDIUM", "HIGH"]
        assert data["latency_ms"] >= 0

    def test_predict_missing_field_returns_422(self, client):
        """Sending a payload missing required fields should return 422."""
        payload = self._sample_payload()
        del payload["Amount"]
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_risk_label_high_for_high_probability(self, client):
        """
        If mock model returns high fraud probability, risk_label should be HIGH.
        We patch predict_proba to force a high probability.
        """
        from unittest.mock import patch
        import numpy as np

        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1])
        mock_model.predict_proba.return_value = np.array([[0.05, 0.95]])

        from src.api import app as api_module
        from src.api.app import app_state

        original_model = app_state["model"]
        app_state["model"] = mock_model

        resp = client.post("/predict", json=self._sample_payload())
        assert resp.status_code == 200
        assert resp.json()["risk_label"] == "HIGH"

        app_state["model"] = original_model
