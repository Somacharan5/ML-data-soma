"""
DataPreprocessor: Handles loading, cleaning, and preprocessing
of the Credit Card Fraud dataset.

Key responsibilities:
  - Load raw CSV data
  - Scale features (Amount, Time)
  - Handle class imbalance using SMOTE
  - Split into train/test sets
  - Save processed splits for reproducibility
"""

import os
import pickle

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """
    Preprocesses the Credit Card Fraud dataset for model training.

    Attributes:
        data_path (str): Path to the raw CSV file.
        test_size (float): Fraction of data used for testing.
        random_state (int): Seed for reproducibility.
        scaler (StandardScaler): Fitted scaler for Amount and Time features.
    """

    def __init__(
        self,
        data_path: str,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.data_path = data_path
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()

    def load_data(self) -> pd.DataFrame:
        """Loads the raw CSV dataset from disk."""
        logger.info(f"Loading data from: {self.data_path}")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Dataset not found at {self.data_path}. "
                "Please download it from: "
                "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data"
            )

        df = pd.read_csv(self.data_path)
        logger.info(f"Dataset loaded — shape: {df.shape}")
        logger.info(
            f"Class distribution:\n{df['Class'].value_counts().to_string()}"
        )
        fraud_pct = df["Class"].mean() * 100
        logger.info(f"Fraud percentage: {fraud_pct:.4f}%")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans raw data:
          - Drops duplicates
          - Asserts no nulls
          - Scales Amount and Time columns
        """
        logger.info("Starting data cleaning...")

        before = len(df)
        df = df.drop_duplicates()
        after = len(df)
        logger.info(f"Removed {before - after} duplicate rows.")

        null_count = df.isnull().sum().sum()
        if null_count > 0:
            logger.warning(f"Found {null_count} null values — dropping rows.")
            df = df.dropna()
        else:
            logger.info("No null values found.")

        # Scale 'Amount' and 'Time' — PCA features V1-V28 are already scaled
        df = df.copy()
        df["Amount"] = self.scaler.fit_transform(df[["Amount"]])
        df["Time"] = self.scaler.fit_transform(df[["Time"]])
        logger.info("Scaled 'Amount' and 'Time' columns.")

        return df

    def split_data(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits data into features and target, then train/test split.

        Returns:
            X_train, X_test, y_train, y_test
        """
        logger.info("Splitting data into train/test sets...")

        X = df.drop(columns=["Class"])
        y = df["Class"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test

    def apply_smote(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Applies SMOTE to the training set to handle class imbalance.

        SMOTE (Synthetic Minority Over-sampling Technique) generates
        synthetic fraud samples so the model doesn't underfit the minority class.

        Args:
            X_train: Training features.
            y_train: Training labels.

        Returns:
            X_resampled, y_resampled
        """
        logger.info("Applying SMOTE to handle class imbalance...")

        before_counts = pd.Series(y_train).value_counts().to_dict()
        logger.info(f"Before SMOTE — class distribution: {before_counts}")

        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

        after_counts = pd.Series(y_resampled).value_counts().to_dict()
        logger.info(f"After SMOTE  — class distribution: {after_counts}")

        return X_resampled, y_resampled

    def save_scaler(self, path: str = "artifacts/scaler.pkl") -> None:
        """Saves the fitted scaler to disk for use during inference."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.scaler, f)
        logger.info(f"Scaler saved to {path}")

    def run(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline:
          load → clean → split → SMOTE

        Returns:
            X_train, X_test, y_train, y_test
        """
        logger.info("=== Starting Data Preprocessing Pipeline ===")
        df = self.load_data()
        df = self.clean_data(df)
        X_train, X_test, y_train, y_test = self.split_data(df)
        X_train, y_train = self.apply_smote(X_train, y_train)
        self.save_scaler()
        logger.info("=== Data Preprocessing Complete ===")
        return X_train, X_test, y_train, y_test
