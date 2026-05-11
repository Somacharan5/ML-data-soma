"""
main.py — Entry point for the Credit Card Fraud Detection ML System.

Usage:
  python main.py --mode train                  # Preprocess + train + log to MLflow
  python main.py --mode serve                  # Start FastAPI prediction server
  python main.py --mode train --model lr       # Train logistic regression instead
  python main.py --mode train --no-smote       # Train without SMOTE
"""

import argparse
import sys

import uvicorn

from src.data.preprocessor import DataPreprocessor
from src.models.trainer import FraudModelTrainer
from src.utils.logger import get_logger

logger = get_logger("main")


def train_pipeline(model_type: str = "random_forest", use_smote: bool = True):
    """
    Runs the full training pipeline:
      1. Load & preprocess data
      2. Apply SMOTE (optional)
      3. Train model with MLflow tracking
      4. Save artifacts
    """
    logger.info("=" * 60)
    logger.info("  FRAUD DETECTION — TRAINING PIPELINE")
    logger.info("=" * 60)

    # Step 1: Preprocess
    preprocessor = DataPreprocessor(
        data_path="data/raw/creditcard.csv",
        test_size=0.2,
        random_state=42,
    )

    df = preprocessor.load_data()
    df = preprocessor.clean_data(df)
    X_train, X_test, y_train, y_test = preprocessor.split_data(df)

    if use_smote:
        X_train, y_train = preprocessor.apply_smote(X_train, y_train)

    preprocessor.save_scaler()

    # Step 2: Train
    trainer = FraudModelTrainer(
        model_type=model_type,
        experiment_name="fraud-detection",
    )
    metrics = trainer.train(X_train, y_train, X_test, y_test)

    logger.info("=" * 60)
    logger.info("  TRAINING COMPLETE")
    logger.info("  Results Summary:")
    for k, v in metrics.items():
        logger.info(f"    {k:20s}: {v:.4f}")
    logger.info("  Model artifacts saved to: artifacts/fraud_model.pkl")
    logger.info("  MLflow UI: run 'mlflow ui' to view experiments")
    logger.info("=" * 60)

    return metrics


def serve():
    """Starts the FastAPI inference server."""
    logger.info("Starting FastAPI server at http://0.0.0.0:8000")
    logger.info("Swagger docs available at http://localhost:8000/docs")
    uvicorn.run(
        "src.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection ML System"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "serve"],
        required=True,
        help="Run mode: 'train' to train the model, 'serve' to start API",
    )
    parser.add_argument(
        "--model",
        choices=["random_forest", "lr"],
        default="random_forest",
        help="Model type to train (default: random_forest)",
    )
    parser.add_argument(
        "--no-smote",
        action="store_true",
        help="Disable SMOTE oversampling",
    )

    args = parser.parse_args()

    model_map = {"random_forest": "random_forest", "lr": "logistic_regression"}
    model_type = model_map.get(args.model, "random_forest")

    if args.mode == "train":
        train_pipeline(model_type=model_type, use_smote=not args.no_smote)
    elif args.mode == "serve":
        serve()


if __name__ == "__main__":
    main()
