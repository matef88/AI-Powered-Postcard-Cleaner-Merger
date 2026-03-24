"""
Logging configuration utilities for Postcard Cleaner.
"""

import sys
import logging
from pathlib import Path
from typing import Optional
from loguru import logger


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = None,
    log_file: str = "postcard_cleaner.log",
    rotation: str = "10 MB",
    retention: str = "7 days",
    format_console: str = (
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan> | {message}"
    ),
    format_file: str = (
        "{time:YYYY-MM-DD HH:mm:ss} | "
        "{level: <8} | "
        "{name}:{line} | {message}"
    ),
) -> None:
    """
    Configure logging for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_dir: Directory for log files (default: data/logs)
        log_file: Name of log file
        rotation: When to rotate log file
        retention: How long to keep old logs
        format_console: Console log format
        format_file: File log format
    """
    # Remove default handler
    logger.remove()

    # Add console handler
    logger.add(
        sys.stderr,
        level=level,
        format=format_console,
        colorize=True,
    )

    # Add file handler if log_dir is provided or default exists
    if log_dir is None:
        log_dir = Path("data/logs")
    else:
        log_dir = Path(log_dir)

    log_dir.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_dir / log_file,
        level="DEBUG",
        rotation=rotation,
        retention=retention,
        format=format_file,
        encoding="utf-8",
    )

    logger.info(f"Logging initialized at {level} level")


def get_logger(name: str = "postcard_cleaner"):
    """
    Get a logger instance.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logger.bind(name=name)


class LogContext:
    """Context manager for temporary log level changes."""

    def __init__(self, level: str = "DEBUG"):
        self.level = level
        self.original_level = None

    def __enter__(self):
        # Note: loguru doesn't have a simple way to change level temporarily
        # This is a placeholder for potential future implementation
        return logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
