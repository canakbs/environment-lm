"""Structured console logging utility for ClimateScope modules."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str, level: str | int = "INFO") -> logging.Logger:
    """Return a consistently formatted logger without duplicating handlers."""
    logger = logging.getLogger(name)

    if isinstance(level, str):
        resolved_level = getattr(logging, level.upper(), logging.INFO)
    else:
        resolved_level = level
    logger.setLevel(resolved_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger
