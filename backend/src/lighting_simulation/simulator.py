"""Lighting simulation utilities used by the backend API."""

from __future__ import annotations

import logging
import cv2
import numpy as np
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
LIGHTING_DIR = PROCESSED_DIR / 'lighting_simulations'


class LightingSimulator:
    """Lighting simulator for research prototype experiments."""

    def __init__(self) -> None:
        self.profiles = {
            'optimal': {'name': 'Optimal Lighting', 'description': 'Well-lit recording', 'params': {}},
            'moderate': {'name': 'Moderate Lighting', 'description': 'Balanced indoor lighting', 'params': {}},
            'poor': {'name': 'Poor Lighting', 'description': 'Dim and noisy lighting', 'params': {}},
        }
        self.history: List[Dict[str, Any]] = []

    def get_profiles(self) -> Dict[str, Any]:
        return {profile_id: {'id': profile_id, **details} for profile_id, details in self.profiles.items()}

    def simulate(self, video_path: str, profile: str = 'optimal', custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if profile not in self.profiles:
            raise ValueError(f"Unknown lighting profile: {profile}")

        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f'Video not found: {video_path}')
        defaults = {
            'optimal': {'brightness': 1.0, 'contrast': 1.0, 'noise_level': 0.0},
            'moderate': {'brightness': 0.8, 'contrast': 0.95, 'noise_level': 0.025},
            'poor': {'brightness': 0.55, 'contrast': 0.85, 'noise_level': 0.06},
        }
        params = {**defaults[profile], **self.profiles[profile].get('params', {})}
        if custom_params:
            params.update(custom_params)

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {video_path}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        LIGHTING_DIR.mkdir(parents=True, exist_ok=True)
        output_path = LIGHTING_DIR / f'{source.stem}_lighting_{profile}_{uuid.uuid4().hex[:8]}.mp4'
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        frames_processed = 0
        while True:
            success, frame = cap.read()
            if not success:
                break
            transformed = cv2.convertScaleAbs(frame, alpha=float(params['contrast']), beta=(float(params['brightness']) - 1.0) * 100.0)
            noise_level = float(params.get('noise_level', 0.0))
            if noise_level > 0:
                noise = np.random.normal(0, noise_level * 35, transformed.shape).astype(np.float32)
                transformed = np.clip(transformed.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            writer.write(transformed)
            frames_processed += 1
        cap.release()
        writer.release()

        result = {
            'video_path': video_path,
            'original_path': video_path,
            'processed_path': str(output_path),
            'profile': profile,
            'parameters': params,
            'frames_processed': frames_processed,
            'fps': fps,
            'resolution': f'{width}x{height}',
            'status': 'completed',
            'timestamp': datetime.now().isoformat(),
        }
        self.history.append(result)
        return result
