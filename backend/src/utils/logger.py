"""Logging helper for the research platform."""

from __future__ import annotations

import logging
from typing import Any, Dict


class ResearchLogger:
    """Thin wrapper around Python logging for the platform."""

    def __init__(self, name: str = "research_platform") -> None:
        self.logger = logging.getLogger(name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def info(self, message: str, **kwargs: Any) -> None:
        self.logger.info(message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        self.logger.warning(message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        self.logger.error(message, **kwargs)

    def get_status(self) -> Dict[str, Any]:
        return {
            'initialized': True,
            'level': self.logger.level,
        }
