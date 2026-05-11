"""
Centralized logging configuration for the Fraud Detection System.
"""

import logging
import os
from datetime import datetime


def get_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    """
    Returns a configured logger instance.

    Args:
        name (str): Logger name (typically __name__ of the calling module).
        log_level (str): Logging level. Default is INFO.

    Returns:
        logging.Logger: Configured logger.
    """
    os.makedirs("logs", exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    if not logger.handlers:
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG)

        # File handler — daily rotating log file
        log_filename = f"logs/fraud_detection_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_filename)
        file_handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger
