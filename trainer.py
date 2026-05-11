"""
FraudModelTrainer: Trains a Random Forest classifier on the fraud dataset
and tracks all experiments with MLflow.

MLflow is used here for:
  - Logging hyperparameters
  - Logging evaluation metrics
  - Saving model artifacts to the model registry
  - Enabling experiment reproducibility and comparison
"""

import os
import pickle

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FraudModelTrainer:
    """
    Trains and evaluates fraud detection models with full MLflow tracking.

    Attributes:
        model_type (str): 'random_forest' or 'logistic_regression'.
        experiment_name (str): MLflow experiment name.
        params (dict): Model hyperparameters.
        model: Trained sklearn model instance.
    """

    SUPPORTED_MODELS = ["random_forest", "logistic_regression"]

    def __init__(
        self,
        model_type: str = "random_forest",
        experiment_name: str = "fraud-detection",
        params: dict = None,
    ):
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_type must be one of {self.SUPPORTED_MODELS}"
            )

        self.model_type = model_type
        self.experiment_name = experiment_name
        self.params = params or self._default_params()
        self.model = None
        self.run_id = None

        # Configure MLflow
        mlflow.set_tracking_uri("mlruns")
        mlflow.set_experiment(self.experiment_name)
        logger.info(
            f"MLflow configured — experiment: '{self.experiment_name}'"
        )

    def _default_params(self) -> dict:
        """Returns default hyperparameters per model type."""
        defaults = {
            "random_forest": {
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_split": 5,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
            },
            "logistic_regression": {
                "C": 1.0,
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": 42,
                "solver": "lbfgs",
            },
        }
        return defaults[self.model_type]

    def _build_model(self):
        """Instantiates the sklearn model with configured hyperparameters."""
        if self.model_type == "random_forest":
            return RandomForestClassifier(**self.params)
        elif self.model_type == "logistic_regression":
            return LogisticRegression(**self.params)

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
    ) -> dict:
        """
        Computes all evaluation metrics relevant to fraud detection.

        For fraud detection, Recall and AUC-PR are more important than Accuracy
        because the cost of a missed fraud (false negative) far outweighs
        the cost of a false alarm (false positive).

        Returns:
            dict of metric_name -> value
        """
        metrics = {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "avg_precision": average_precision_score(y_true, y_prob),
        }
        return metrics

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """
        Trains the model and logs everything to MLflow.

        Args:
            X_train, y_train: Training data (post-SMOTE).
            X_test, y_test: Held-out test data (original distribution).

        Returns:
            dict of evaluation metrics.
        """
        logger.info(
            f"=== Starting Training: {self.model_type.upper()} ==="
        )

        with mlflow.start_run() as run:
            self.run_id = run.info.run_id
            logger.info(f"MLflow Run ID: {self.run_id}")

            # --- Log hyperparameters ---
            mlflow.log_param("model_type", self.model_type)
            for key, value in self.params.items():
                mlflow.log_param(key, value)

            # --- Build and train model ---
            self.model = self._build_model()
            logger.info("Training model...")
            self.model.fit(X_train, y_train)
            logger.info("Training complete.")

            # --- Predictions ---
            y_pred = self.model.predict(X_test)
            y_prob = self.model.predict_proba(X_test)[:, 1]

            # --- Metrics ---
            metrics = self.compute_metrics(y_test, y_pred, y_prob)

            # Log metrics to MLflow
            for metric_name, value in metrics.items():
                mlflow.log_metric(metric_name, value)

            logger.info("=== Evaluation Metrics ===")
            for k, v in metrics.items():
                logger.info(f"  {k:20s}: {v:.4f}")

            # Classification report
            report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"])
            logger.info(f"\nClassification Report:\n{report}")

            cm = confusion_matrix(y_test, y_pred)
            logger.info(f"Confusion Matrix:\n{cm}")

            # --- Save model ---
            mlflow.sklearn.log_model(
                self.model,
                artifact_path="fraud_model",
                registered_model_name="FraudDetectionModel",
            )

            # Also save locally for FastAPI serving
            self.save_model()

            logger.info(f"Model logged to MLflow under run: {self.run_id}")

        return metrics

    def save_model(self, path: str = "artifacts/fraud_model.pkl") -> None:
        """Saves the trained model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        logger.info(f"Model saved to {path}")

    @staticmethod
    def load_model(path: str = "artifacts/fraud_model.pkl"):
        """Loads a saved model from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found at {path}")
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {path}")
        return model
