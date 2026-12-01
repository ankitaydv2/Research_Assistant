"""Structured logging setup for the research assistant."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from config import LOGS_DIR


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Return a configured logger writing to both console and a rotating log file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    target_file = log_file or (LOGS_DIR / "research_assistant.log")
    target_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        target_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
