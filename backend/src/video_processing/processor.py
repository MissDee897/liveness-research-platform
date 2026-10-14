"""Video processing utilities used by the backend API."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Minimal video-processing helper for the research prototype."""

    def __init__(self) -> None:
        self.processing_history: List[Dict[str, Any]] = []

    def process_video(self, video_path: str, output_path: Optional[str] = None) -> Dict[str, Any]:
        """Load a video and return basic metadata and processing status."""
        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

        cap.release()

        result = {
            'source_path': str(source),
            'output_path': str(output_path) if output_path else None,
            'frame_count': frame_count,
            'total_frames': total_frames,
            'fps': fps,
            'width': width,
            'height': height,
            'processed': True,
        }
        self.processing_history.append(result)
        return result

    def get_status(self) -> Dict[str, Any]:
        return {
            'initialized': True,
            'frame_count': len(self.processing_history),
            'last_operation': self.processing_history[-1] if self.processing_history else None,
        }
