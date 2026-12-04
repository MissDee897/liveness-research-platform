"""Device resource simulator for video-based liveness research."""

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.simulation_profiles import derive_video_seed, load_simulation_profiles

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
DEVICE_DIR = PROCESSED_DIR / 'device_simulations'
_INTEGER_PARAMETERS = {'fps', 'compression_quality'}
_REQUIRED_CUSTOM_PARAMETERS = {
    'resolution_scale',
    'fps',
    'compression_quality',
    'noise_level',
}


class DeviceSimulator:
    """Apply configured resolution, frame-rate, compression, noise and colour effects."""

    def __init__(self, output_dir: Optional[str] = None) -> None:
        profiles = load_simulation_profiles()['device']
        self.profiles = profiles['profiles']
        self.parameter_bounds = profiles['parameter_bounds']
        self.output_dir = Path(output_dir) if output_dir else DEVICE_DIR
        self.processed_videos: Dict[str, Dict[str, Any]] = {}
        self.processing_history: List[Dict[str, Any]] = []

    def get_profiles(self) -> Dict[str, Dict[str, Any]]:
        return {
            profile_id: {'id': profile_id, **profile}
            for profile_id, profile in self.profiles.items()
        }

    def validate_custom_params(
        self,
        custom_params: Any,
        require_all: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(custom_params, dict):
            raise ValueError('custom device parameters must be an object')

        unknown = set(custom_params) - set(self.parameter_bounds)
        if unknown:
            raise ValueError(
                f'Unknown custom device parameter(s): {", ".join(sorted(unknown))}'
            )
        if require_all:
            missing = _REQUIRED_CUSTOM_PARAMETERS - set(custom_params)
            if missing:
                raise ValueError(
                    f'Missing required custom device parameter(s): {", ".join(sorted(missing))}'
                )

        validated = {}
        for name, value in custom_params.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{name} must be a finite number')
            if not math.isfinite(float(value)):
                raise ValueError(f'{name} must be a finite number')
            minimum, maximum = self.parameter_bounds[name]
            if value < minimum or value > maximum:
                raise ValueError(
                    f'{name} must be between {minimum} and {maximum}'
                )
            if name in _INTEGER_PARAMETERS:
                if int(value) != value:
                    raise ValueError(f'{name} must be an integer')
                validated[name] = int(value)
            else:
                validated[name] = float(value)
        return validated

    def simulate(
        self,
        video_path: str,
        profile: str = 'mid',
        custom_params: Optional[Dict[str, Any]] = None,
        *,
        seed: int = 0,
        video_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if profile == 'custom':
            params = {
                'resolution_scale': 1.0,
                'fps': 30,
                'compression_quality': 90,
                'noise_level': 0.0,
                'brightness': 1.0,
                'contrast': 1.0,
                'saturation': 1.0,
            }
            params.update(
                self.validate_custom_params(custom_params, require_all=True)
            )
        else:
            if profile not in self.profiles:
                raise ValueError(f'Unknown device profile: {profile}')
            params = dict(self.profiles[profile]['params'])
            if custom_params is not None:
                params.update(self.validate_custom_params(custom_params))

        source = Path(video_path)
        resolved_video_id = video_id or source.stem
        noise_seed = derive_video_seed(seed, resolved_video_id)
        params['profile'] = profile
        params['experiment_seed'] = seed
        params['video_id'] = resolved_video_id
        params['noise_seed'] = noise_seed
        params['compression_method'] = (
            'OpenCV JPEG frame re-encode at IMWRITE_JPEG_QUALITY; '
            'MP4V output via OpenCV FFmpeg backend'
        )

        result = self._process_video(source, params, noise_seed)
        self.processing_history.append({
            'timestamp': datetime.now().isoformat(),
            'video_path': str(source),
            'profile': profile,
            'parameters': dict(params),
            'result': result,
        })
        return result

    def _process_video(
        self,
        video_path: Path,
        params: Dict[str, Any],
        noise_seed: int,
    ) -> Dict[str, Any]:
        if not video_path.is_file():
            raise FileNotFoundError(f'Video not found: {video_path}')

        capture = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f'Cannot open video: {video_path}')

        original_fps = float(capture.get(cv2.CAP_PROP_FPS))
        original_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        original_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if (
            not math.isfinite(original_fps)
            or original_fps <= 0
            or original_width <= 0
            or original_height <= 0
            or original_frame_count <= 0
        ):
            capture.release()
            raise ValueError('Input video has invalid FPS, dimensions, or frame count')

        scale = params['resolution_scale']
        new_width = max(2, int(round(original_width * scale)) // 2 * 2)
        new_height = max(2, int(round(original_height * scale)) // 2 * 2)
        target_fps = float(params['fps'])
        target_frame_count = max(
            1,
            int(round(original_frame_count / original_fps * target_fps)),
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_filename = (
            f'{video_path.stem}_device_{params["profile"]}_'
            f'{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.mp4'
        )
        output_path = self.output_dir / output_filename
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.CAP_FFMPEG,
            cv2.VideoWriter_fourcc(*'mp4v'),
            target_fps,
            (new_width, new_height),
        )
        rng = np.random.default_rng(noise_seed)
        frames_processed = 0
        source_frame_index = 0

        try:
            try:
                if not writer.isOpened():
                    raise ValueError(f'Cannot create processed video: {output_path}')

                has_frame, frame = capture.read()
                if not has_frame:
                    raise ValueError(f'Input video contains no readable frames: {video_path}')

                for output_index in range(target_frame_count):
                    source_index = min(
                        int(round(output_index * original_fps / target_fps)),
                        original_frame_count - 1,
                    )
                    while has_frame and source_frame_index < source_index:
                        has_frame, next_frame = capture.read()
                        if has_frame:
                            frame = next_frame
                            source_frame_index += 1
                    if not has_frame:
                        break

                    transformed = cv2.resize(frame, (new_width, new_height))
                    transformed = cv2.convertScaleAbs(
                        transformed,
                        alpha=float(params['contrast']),
                        beta=(float(params['brightness']) - 1.0) * 50.0,
                    )
                    transformed = self._adjust_saturation(
                        transformed,
                        float(params['saturation']),
                    )
                    noise_level = float(params['noise_level'])
                    if noise_level:
                        noise = rng.normal(
                            0.0,
                            noise_level * 50.0,
                            transformed.shape,
                        )
                        transformed = np.clip(
                            transformed.astype(np.float32) + noise,
                            0,
                            255,
                        ).astype(np.uint8)
                    transformed = self._jpeg_reencode(
                        transformed,
                        int(params['compression_quality']),
                    )
                    writer.write(transformed)
                    frames_processed += 1

                if frames_processed != target_frame_count:
                    raise ValueError(
                        f'Frame resampling produced {frames_processed} frames; '
                        f'expected {target_frame_count}'
                    )
            finally:
                capture.release()
                writer.release()
        except Exception:
            output_path.unlink(missing_ok=True)
            raise

        try:
            processed_info = self._get_video_info(str(output_path))
            duration = original_frame_count / original_fps
            duration_error = abs(processed_info['duration'] - duration)
            max_duration_error = 0.5 / target_fps + 1e-6
            if (
                processed_info['width'] != new_width
                or processed_info['height'] != new_height
                or processed_info['frame_count'] != frames_processed
                or abs(processed_info['fps'] - target_fps) > max(0.1, target_fps * 0.01)
                or duration_error > max_duration_error
            ):
                raise ValueError(
                    'Processed video verification failed: '
                    f'{processed_info}; expected {new_width}x{new_height}, '
                    f'{target_fps:g} FPS, {frames_processed} frames, '
                    f'duration {duration:.3f}s'
                )
        except Exception:
            output_path.unlink(missing_ok=True)
            raise

        self.processed_videos[str(video_path)] = {
            'processed_path': str(output_path),
            'parameters': dict(params),
            **processed_info,
        }
        return {
            'original_path': str(video_path),
            'processed_path': str(output_path),
            'processed_filename': output_filename,
            'parameters': dict(params),
            'profile': params['profile'],
            'summary': {
                'original_width': original_width,
                'original_height': original_height,
                'new_width': new_width,
                'new_height': new_height,
                'scale_factor': scale,
                'original_fps': original_fps,
                'target_fps': target_fps,
                'frames_original': original_frame_count,
                'frames_processed': frames_processed,
                'frame_ratio': frames_processed / original_frame_count,
                'source_duration_seconds': duration,
                'duration_error_seconds': duration_error,
            },
            **processed_info,
            'output_verified': True,
            'timestamp': datetime.now().isoformat(),
        }

    @staticmethod
    def _adjust_saturation(frame: np.ndarray, saturation: float) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def _jpeg_reencode(frame: np.ndarray, quality: int) -> np.ndarray:
        success, encoded = cv2.imencode(
            '.jpg',
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not success:
            raise ValueError('OpenCV could not JPEG-encode a simulated frame')
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError('OpenCV could not decode a JPEG-compressed frame')
        return decoded

    def _get_video_info(self, video_path: str) -> Dict[str, Any]:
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

    def get_processing_history(self) -> List[Dict[str, Any]]:
        return self.processing_history
