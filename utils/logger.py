"""Centralized logging configuration for the theft detection system."""

import logging
import sys
from datetime import datetime


def setup_logger(name: str, level=logging.INFO) -> logging.Logger:
    """
    Create and return a configured logger instance.
    
    Args:
        name: Logger name (usually module name).
        level: Logging level.
    
    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)
    
    if logger.handlers:
        return logger  # Avoid adding duplicate handlers
    
    logger.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # Format
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    # File handler
    log_filename = f"logs/theft_detection_{datetime.now().strftime('%Y%m%d')}.log"
    try:
        import os
        os.makedirs("logs", exist_ok=True)
        file_handler = logging.FileHandler(log_filename)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except Exception:
        logger.warning("Could not create file log handler.")

    return logger
