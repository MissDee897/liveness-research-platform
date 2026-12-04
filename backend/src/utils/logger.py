"""Logging helper for the research platform."""

from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class ResearchLogger:
    """Thin wrapper around Python logging for the platform."""

    def __init__(self, name: str = "research_platform") -> None:
        self.logger = logging.getLogger(name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
        self._entries = deque(maxlen=2000)
        self._entries_lock = threading.RLock()

    def info(self, message: str, **kwargs: Any) -> None:
        self.logger.info(message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        self.logger.warning(message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        self.logger.error(message, **kwargs)

    def get_logs(self, experiment_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._entries_lock:
            entries = list(reversed(self._entries))
        if experiment_id is not None:
            entries = [
                entry for entry in entries
                if entry.get('experiment_id') == experiment_id
            ]
        return entries

    def add_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(entry, dict):
            raise ValueError('Log entry must be a JSON object.')
        recorded = dict(entry)
        recorded.setdefault('timestamp', datetime.now(timezone.utc).isoformat())
        recorded.setdefault('level', 'INFO')
        with self._entries_lock:
            self._entries.append(recorded)
        return dict(recorded)

    def get_status(self) -> Dict[str, Any]:
        return {
            'initialized': True,
            'level': self.logger.level,
        }
