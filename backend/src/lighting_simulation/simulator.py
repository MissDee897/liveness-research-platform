"""Lighting simulation utilities used by the backend API and experiments."""

import logging
import math
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.simulation_profiles import (
    derive_video_seed,
    load_simulation_profiles,
    resolve_lighting_profile,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
LIGHTING_DIR = PROCESSED_DIR / 'lighting_simulations'


class LightingSimulator:
    """Apply shared lighting profiles and validated per-request overrides."""

    def __init__(self, output_dir: Optional[str] = None) -> None:
        profiles = load_simulation_profiles()['lighting']
        self.profiles = profiles['profiles']
        self.aliases = profiles.get('aliases', {})
        self.parameter_bounds = profiles['parameter_bounds']
        self.output_dir = Path(output_dir) if output_dir else LIGHTING_DIR
        self.history: List[Dict[str, Any]] = []

    def get_profiles(self) -> Dict[str, Any]:
        return {
            profile_id: {'id': profile_id, **profile}
            for profile_id, profile in self.profiles.items()
        }

    def validate_custom_params(self, custom_params: Any) -> Dict[str, float]:
        if not isinstance(custom_params, dict):
            raise ValueError('custom lighting parameters must be an object')
        unknown = set(custom_params) - set(self.parameter_bounds)
        if unknown:
            raise ValueError(
                f'Unknown custom lighting parameter(s): {", ".join(sorted(unknown))}'
            )
        validated = {}
        for name, value in custom_params.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{name} must be a finite number')
            if not math.isfinite(float(value)):
                raise ValueError(f'{name} must be a finite number')
            minimum, maximum = self.parameter_bounds[name]
            if value < minimum or value > maximum:
                raise ValueError(f'{name} must be between {minimum} and {maximum}')
            validated[name] = float(value)
        return validated

    def simulate(
        self,
        video_path: str,
        profile: str = 'normal',
        custom_params: Optional[Dict[str, Any]] = None,
        *,
        seed: int = 0,
        video_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        requested_profile = profile
        if profile == 'custom':
            canonical_profile = 'custom'
            params = dict(self.profiles['normal']['params'])
        else:
            canonical_profile = resolve_lighting_profile(profile, {
                'lighting': {'aliases': self.aliases},
            })
            if canonical_profile not in self.profiles:
                raise ValueError(f'Unknown lighting profile: {profile}')
            params = dict(self.profiles[canonical_profile]['params'])

        if custom_params is not None:
            params.update(self.validate_custom_params(custom_params))

        source = Path(video_path)
        if not source.is_file():
            raise FileNotFoundError(f'Video not found: {video_path}')
        resolved_video_id = video_id or source.stem
        noise_seed = derive_video_seed(seed, resolved_video_id)
        params.update({
            'profile': canonical_profile,
            'requested_profile': requested_profile,
            'experiment_seed': seed,
            'video_id': resolved_video_id,
            'noise_seed': noise_seed,
            'output_codec': 'MP4V via OpenCV FFmpeg backend',
        })

        capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f'Cannot open video: {video_path}')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            capture.release()
            raise ValueError('Input video has invalid FPS or dimensions')

        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = f'{source.stem}_lighting_{canonical_profile}_{uuid.uuid4().hex[:8]}.mp4'
        output_path = self.output_dir / filename
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.CAP_FFMPEG,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height),
        )
        rng = np.random.default_rng(noise_seed)
        frames_processed = 0
        started = time.perf_counter()
        try:
            try:
                if not writer.isOpened():
                    raise ValueError(f'Cannot create processed video: {output_path}')
                backlight_mask = self._backlight_mask(width, height)
                while True:
                    success, frame = capture.read()
                    if not success:
                        break
                    transformed = cv2.convertScaleAbs(
                        frame,
                        alpha=float(params['contrast']),
                        beta=(float(params['brightness']) - 1.0) * 100.0,
                    )
                    transformed = self._apply_backlight(
                        transformed,
                        float(params.get('backlight_strength', 0.0)),
                        backlight_mask,
                    )
                    noise_level = float(params['noise_level'])
                    if noise_level:
                        noise = rng.normal(
                            0.0,
                            noise_level * 35.0,
                            transformed.shape,
                        )
                        transformed = np.clip(
                            transformed.astype(np.float32) + noise,
                            0,
                            255,
                        ).astype(np.uint8)
                    writer.write(transformed)
                    frames_processed += 1
                if frames_processed == 0:
                    raise ValueError('No video frames were processed')
            finally:
                capture.release()
                writer.release()
        except Exception:
            output_path.unlink(missing_ok=True)
            raise

        try:
            processed_info = self._get_video_info(str(output_path))
            if (
                processed_info['width'] != width
                or processed_info['height'] != height
                or processed_info['frame_count'] != frames_processed
                or abs(processed_info['fps'] - fps) > max(0.1, fps * 0.01)
            ):
                raise ValueError(
                    'Processed lighting video verification failed: '
                    f'{processed_info}; expected {width}x{height}, {fps:g} FPS, '
                    f'{frames_processed} frames'
                )
        except Exception:
            output_path.unlink(missing_ok=True)
            raise

        result = {
            'video_path': str(source),
            'original_path': str(source),
            'processed_path': str(output_path),
            'profile': canonical_profile,
            'parameters': dict(params),
            'frames_processed': frames_processed,
            'processing_time': round(time.perf_counter() - started, 3),
            'status': 'completed',
            'timestamp': datetime.now().isoformat(),
            **processed_info,
            'output_verified': True,
        }
        self.history.append(result)
        return result

    @staticmethod
    def _backlight_mask(width: int, height: int) -> np.ndarray:
        x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        return np.clip(np.sqrt(xx * xx + yy * yy) / math.sqrt(2.0), 0.0, 1.0)

    @staticmethod
    def _apply_backlight(
        frame: np.ndarray,
        strength: float,
        mask: np.ndarray,
    ) -> np.ndarray:
        if strength <= 0:
            return frame
        gain = 1.0 + strength * (2.0 * mask - 1.0)
        return np.clip(
            frame.astype(np.float32) * gain[:, :, np.newaxis],
            0,
            255,
        ).astype(np.uint8)

    @staticmethod
    def _get_video_info(video_path: str) -> Dict[str, Any]:
        capture = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f'Cannot open processed video for verification: {video_path}')
        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        finally:
            capture.release()
        if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
            raise ValueError(f'Processed video metadata is invalid: {video_path}')
        return {
            'width': width,
            'height': height,
            'fps': fps,
            'frame_count': frame_count,
            'resolution': f'{width}x{height}',
            'duration': frame_count / fps,
            'codec': ''.join(
                chr((fourcc >> (8 * index)) & 0xFF) for index in range(4)
            ),
        }
