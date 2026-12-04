"""
rPPG-based Liveness Detection - Research Prototype
Academic Research Prototype - Not for Production Use

This is a research prototype implementation of rPPG-based liveness detection.
It has NOT been clinically or commercially validated.

Limitations:
- Face detection requires good lighting and frontal faces
- Signal extraction is sensitive to motion and lighting changes
- Results should be considered experimental only
"""

import cv2
import numpy as np
from scipy import signal as scipy_signal, fft, stats
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging
import json
import hashlib
from datetime import datetime
import time
import threading

logger = logging.getLogger(__name__)

_DETECTOR_CONFIG_PARAMETERS = {
    'CHROM-default': {
        'heart_rate_min_bpm': 42.0,
        'heart_rate_max_bpm': 240.0,
        'minimum_signal_quality': 0.35,
        'minimum_snr_db': 0.0,
        'minimum_consistency': 0.4,
    },
    'CHROM-strict': {
        'heart_rate_min_bpm': 60.0,
        'heart_rate_max_bpm': 180.0,
        'minimum_signal_quality': 0.5,
        'minimum_snr_db': 3.0,
        'minimum_consistency': 0.6,
    },
    'CHROM-lenient': {
        'heart_rate_min_bpm': 42.0,
        'heart_rate_max_bpm': 240.0,
        'minimum_signal_quality': 0.2,
        'minimum_snr_db': -3.0,
        'minimum_consistency': 0.2,
    },
}


def resolve_detector_configuration(name: str = 'CHROM-default') -> Dict[str, Any]:
    """Return a named detector configuration and stable parameter hash."""
    if not isinstance(name, str) or name not in _DETECTOR_CONFIG_PARAMETERS:
        raise ValueError(f'Unknown detector configuration: {name}')

    parameters = dict(_DETECTOR_CONFIG_PARAMETERS[name])
    canonical_parameters = json.dumps(
        parameters,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )
    return {
        'name': name,
        'parameters': parameters,
        'sha256': hashlib.sha256(canonical_parameters.encode('utf-8')).hexdigest(),
    }


def get_detector_configurations() -> List[Dict[str, Any]]:
    """Return independent, serializable snapshots of all named configurations."""
    return [
        resolve_detector_configuration(name)
        for name in _DETECTOR_CONFIG_PARAMETERS
    ]


class RPPGLivenessDetector:
    """
    rPPG (remote photoplethysmography) based liveness detection prototype
    
    This implementation uses facial colour variations to detect
    physiological signals (blood volume pulse) as a liveness indicator.
    """

    LIVE_TIMING_MAX_VARIATION_FRACTION = 0.20
    LIVE_TIMING_MAX_FRAME_GAP_MULTIPLE = 2.5
    
    def __init__(self):
        self.version = "1.0.0-prototype"
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._face_detection_lock = threading.Lock()
        self.status = {
            'initialized': True,
            'version': self.version,
            'algorithms': [
                'CHROM',  # Chrominance-based
            ],
            'features': [
                'signal_quality',
                'heart_rate_estimate',
                'snr',
                'peak_frequency'
            ],
            'limitations': [
                'Requires good lighting conditions',
                'Sensitive to motion artifacts',
                'Face detection required',
                'Experimental implementation only'
            ]
        }
        
    def detect(self, video_path: str, config: Optional[Dict] = None) -> Dict:
        """
        Run liveness detection on a video
        
        Args:
            video_path: Path to video file
            config: Optional configuration parameters
            
        Returns:
            Dictionary with detection results
        """
        if config is None:
            config = {}
        detector_configuration = resolve_detector_configuration(
            config.get('detector_config_name', 'CHROM-default')
        )
            
        # Validate video exists
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
            
        # Step 1: Load and prepare video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps <= 0:
                fps = float(config.get('fps', 30.0))
            max_frames = max(30, int(config.get('max_frames', 600)))
            result = self._analyze_capture(
                cap,
                fps=fps,
                max_frames=max_frames,
                stop_event=None,
                max_duration_seconds=None,
                use_capture_timestamps=False,
                detector_configuration=detector_configuration,
            )
        finally:
            cap.release()

        result['video_id'] = video_path.stem
        result['video_path'] = str(video_path)
        return result

    def detect_capture(
        self,
        capture,
        config: Optional[Dict] = None,
        stop_event=None,
        max_duration_seconds: float = 20.0,
    ) -> Dict:
        """Analyze a bounded live capture using the same frame and signal pipeline."""
        config = config or {}
        max_frames = int(config.get('max_frames', 600))
        if max_frames < 1:
            raise ValueError('max_frames must be positive')
        if not np.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
            raise ValueError('max_duration_seconds must be positive')
        detector_configuration = resolve_detector_configuration(
            config.get('detector_config_name', 'CHROM-default')
        )

        reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(reported_fps) or reported_fps <= 0:
            reported_fps = None

        result = self._analyze_capture(
            capture,
            fps=reported_fps,
            max_frames=max_frames,
            stop_event=stop_event,
            max_duration_seconds=max_duration_seconds,
            use_capture_timestamps=True,
            detector_configuration=detector_configuration,
        )
        result['input_source'] = 'live_camera'
        result['reported_fps'] = reported_fps
        if not result.get('success'):
            result['predicted_class'] = 'INCONCLUSIVE'
            result['is_live'] = False
        return result

    def _analyze_capture(
        self,
        cap,
        fps: Optional[float],
        max_frames: int,
        stop_event,
        max_duration_seconds: Optional[float],
        use_capture_timestamps: bool,
        detector_configuration: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        """Read a capture source and run the shared face/CHROM/metrics pipeline."""
        detector_configuration = detector_configuration or resolve_detector_configuration()
        capture_started = time.perf_counter()
        rgb_samples = []
        frame_timestamps = []
        frame_count = 0
        face_count = 0
        failed_reads = 0
        frame_width = None
        frame_height = None
        capture_termination = None
        read_error = None

        while frame_count < max_frames:
            if stop_event is not None and stop_event.is_set():
                capture_termination = 'stop_requested'
                break
            if (
                max_duration_seconds is not None
                and time.perf_counter() - capture_started >= max_duration_seconds
            ):
                capture_termination = 'duration_limit_reached'
                break

            try:
                ret, frame = cap.read()
            except Exception as exc:
                failed_reads += 1
                capture_termination = 'read_failure'
                read_error = str(exc)
                break
            captured_at = time.perf_counter()
            if not ret:
                failed_reads += 1
                capture_termination = 'read_failure'
                break
            if frame is None or not hasattr(frame, 'shape') or len(frame.shape) < 2:
                failed_reads += 1
                capture_termination = 'read_failure'
                read_error = 'Camera returned an invalid frame.'
                break

            if frame_width is None or frame_height is None:
                frame_height, frame_width = frame.shape[:2]
            face = self._detect_face(frame)
            rgb_sample = self._extract_face_rgb(frame, face)
            rgb_samples.append(rgb_sample if rgb_sample is not None else (np.nan, np.nan, np.nan))
            if rgb_sample is not None:
                face_count += 1
            frame_count += 1
            if use_capture_timestamps:
                frame_timestamps.append(captured_at)

        if capture_termination is None:
            capture_termination = (
                'frame_limit_reached' if frame_count >= max_frames else 'capture_ended'
            )
        capture_ended = time.perf_counter()
        timing_metrics = {}
        sampling_fps = fps
        if use_capture_timestamps:
            timing_metrics, sampling_fps = self._evaluate_live_timing(frame_timestamps)
            if sampling_fps is not None:
                rgb_samples = self._resample_rgb_samples(
                    rgb_samples,
                    frame_timestamps,
                    1.0 / sampling_fps,
                )

        capture_details = {
            'frames_processed': frame_count,
            'frames_detected': face_count,
            'face_detection_rate': (
                face_count / frame_count if frame_count > 0 else None
            ),
            'signal_length': 0,
            'bvp_present': False,
            'failed_reads': failed_reads,
            'frame_width': frame_width,
            'frame_height': frame_height,
            'capture_elapsed_seconds': float(capture_ended - capture_started),
            **timing_metrics,
        }
        if use_capture_timestamps:
            capture_details['capture_termination'] = capture_termination
            capture_details['capture_control_note'] = (
                'Duration and stop checks occur between frame reads; an OpenCV driver read may block.'
            )
            if read_error:
                capture_details['read_error'] = read_error

        if use_capture_timestamps and capture_termination == 'read_failure':
            return {
                'success': False,
                'error': (
                    f'Camera read failed before the requested capture limit: {read_error}'
                    if read_error
                    else 'Camera read failed before the requested capture limit.'
                ),
                **capture_details,
                'face_detected': face_count > 0,
            }

        if frame_count < 30:
            return {
                'success': False,
                'error': 'Insufficient frames for rPPG processing',
                **capture_details,
                'face_detected': face_count > 0,
                'minimum_required': 30
            }

        if face_count < 30:
            return {
                'success': False,
                'error': 'Insufficient face detections for rPPG processing',
                **capture_details,
                'face_detected': face_count > 0,
                'minimum_face_frames': 30,
            }

        if use_capture_timestamps and timing_metrics.get('timing_quality') != 'acceptable':
            reasons = timing_metrics.get('timing_quality_reasons') or [
                'Live frame timing could not be established.'
            ]
            return {
                'success': False,
                'error': 'Live frame timing rejected: ' + ' '.join(reasons),
                **capture_details,
                'face_detected': True,
            }

        fps = sampling_fps
        if fps is None or not np.isfinite(fps) or fps <= 0:
            return {
                'success': False,
                'error': 'Unable to establish a valid frame sampling rate',
                **capture_details,
                'face_detected': True,
            }

        # Step 3: Derive a CHROM trace from the measured face-region RGB values.
        rppg_signal = self._extract_chrom_from_rgb(rgb_samples, fps)
        bvp_present = bool(
            len(rppg_signal) > 0
            and np.all(np.isfinite(rppg_signal))
            and np.std(rppg_signal) > 1e-10
        )
        capture_details['signal_length'] = len(rppg_signal)
        capture_details['bvp_present'] = bvp_present
        if len(rppg_signal) < 30:
            return {
                'success': False,
                'error': 'Could not derive a valid band-passed rPPG signal',
                **capture_details,
                'face_detected': True,
                'minimum_required': 30,
            }

        signal_metrics = self._calculate_signal_metrics(rppg_signal, fps)
        signal_quality = signal_metrics['signal_quality']
        heart_rate = signal_metrics['heart_rate_bpm']
        snr = signal_metrics['snr']
        peak_freq = signal_metrics['peak_frequency']
        physiological_consistency = signal_metrics['physiological_consistency']
        liveness_score, prediction = self._classify_liveness(
            signal_quality,
            heart_rate,
            snr,
            physiological_consistency,
            detector_configuration,
        )
        
        # Step 6: Compile results
        result = {
            'success': True,
            'predicted_class': prediction,
            'is_live': prediction == 'LIVE',
            'face_detected': face_count > 0,
            'bvp_signal': rppg_signal.tolist(),
            'liveness_score': liveness_score,
            'signal_quality': signal_quality,
            'physiological_consistency': physiological_consistency,
            'heart_rate_bpm': heart_rate,
            'heart_rate_estimate': heart_rate,
            'snr': snr,
            'peak_frequency': peak_freq,
            **capture_details,
            'sampling_fps': fps,
            'signal_source': 'video_face_pixels_chrom',
            'classification_note': 'Experimental physiological signal-presence heuristic; not proof of identity or liveness.',
            'algorithm_version': self.version,
            'features_used': self.status['features'],
            'processing_status': 'completed',
            'timestamp': datetime.now().isoformat()
        }
        
        return result

    @classmethod
    def _evaluate_live_timing(cls, frame_timestamps: List[float]) -> Tuple[Dict, Optional[float]]:
        """Require positive intervals, <=20% variation, and gaps <=2.5x median.

        These are prototype quality-control limits, not clinically validated thresholds.
        """
        timestamps = np.asarray(frame_timestamps, dtype=np.float64)
        metrics = {
            'measured_fps': None,
            'timing_jitter_fraction': None,
            'max_frame_gap_ratio': None,
            'frame_timestamps_seconds': [],
            'capture_duration_seconds': None,
            'timing_quality': 'unavailable',
            'timing_quality_reasons': [],
            'timing_quality_thresholds': {
                'max_variation_fraction': cls.LIVE_TIMING_MAX_VARIATION_FRACTION,
                'max_frame_gap_multiple': cls.LIVE_TIMING_MAX_FRAME_GAP_MULTIPLE,
            },
        }
        if len(timestamps) < 2:
            metrics['timing_quality_reasons'].append(
                'At least two frame timestamps are required.'
            )
            return metrics, None
        if not np.all(np.isfinite(timestamps)):
            metrics['timing_quality'] = 'rejected'
            metrics['timing_quality_reasons'].append(
                'Frame timestamps contain non-finite values.'
            )
            return metrics, None

        metrics['timing_quality'] = 'rejected'
        duration = float(timestamps[-1] - timestamps[0])
        metrics['capture_duration_seconds'] = duration
        metrics['frame_timestamps_seconds'] = [
            float(timestamp - timestamps[0]) for timestamp in timestamps
        ]
        if duration > 0:
            metrics['measured_fps'] = float((len(timestamps) - 1) / duration)

        intervals = np.diff(timestamps)
        positive_intervals = intervals[intervals > 0]
        if np.any(intervals <= 0):
            metrics['timing_quality_reasons'].append(
                'Duplicate or non-positive frame intervals were observed.'
            )
        if positive_intervals.size == 0:
            return metrics, None

        median_interval = float(np.median(positive_intervals))
        mean_interval = float(np.mean(intervals))
        variation_fraction = (
            float(np.std(intervals) / mean_interval)
            if np.all(np.isfinite(intervals)) and mean_interval > 0
            else None
        )
        max_gap_ratio = float(np.max(positive_intervals) / median_interval)
        metrics['timing_jitter_fraction'] = variation_fraction
        metrics['max_frame_gap_ratio'] = max_gap_ratio

        if variation_fraction is None or variation_fraction > cls.LIVE_TIMING_MAX_VARIATION_FRACTION:
            metrics['timing_quality_reasons'].append(
                'Timing variation exceeds the configured operational limit.'
            )
        if max_gap_ratio > cls.LIVE_TIMING_MAX_FRAME_GAP_MULTIPLE:
            metrics['timing_quality_reasons'].append(
                'A frame gap exceeds the configured multiple of the median interval.'
            )
        if not metrics['timing_quality_reasons']:
            metrics['timing_quality'] = 'acceptable'
        return metrics, 1.0 / median_interval

    @staticmethod
    def _resample_rgb_samples(
        rgb_samples: List[Tuple[float, float, float]],
        frame_timestamps: List[float],
        sample_interval: float,
    ) -> List[Tuple[float, float, float]]:
        """Resample irregular live RGB measurements onto a uniform time grid."""
        if sample_interval <= 0 or len(rgb_samples) != len(frame_timestamps):
            return rgb_samples

        source_times = np.asarray(frame_timestamps, dtype=np.float64)
        source_rgb = np.asarray(rgb_samples, dtype=np.float64)
        sample_count = int(np.floor((source_times[-1] - source_times[0]) / sample_interval)) + 1
        if sample_count < 2:
            return rgb_samples
        target_times = np.arange(
            source_times[0],
            source_times[-1] + sample_interval * 0.5,
            sample_interval,
        )
        sample_count = len(target_times)
        if sample_count < 2:
            return rgb_samples

        resampled = np.full((sample_count, 3), np.nan, dtype=np.float64)
        for channel in range(3):
            valid = np.isfinite(source_rgb[:, channel])
            if np.count_nonzero(valid) >= 2:
                resampled[:, channel] = np.interp(
                    target_times,
                    source_times[valid],
                    source_rgb[valid, channel],
                )
        return [tuple(map(float, sample)) for sample in resampled]
    
    def _detect_face(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect face using Haar Cascade"""
        try:
            # Use OpenCV's face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            with self._face_detection_lock:
                faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                # Return the largest face
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                return (x, y, w, h)
                
            return None
            
        except Exception as e:
            logger.error(f"Face detection failed: {str(e)}")
            return None
    
    def _extract_rppg_signal(
        self,
        frames: List[np.ndarray],
        face_boxes: List[Optional[Tuple[int, int, int, int]]],
        fps: float = 30.0,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Extract rPPG signal from face region
        
        Uses the CHROM (chrominance) method for signal extraction
        """
        if not frames or not face_boxes:
            return np.array([]), []
            
        rgb_samples = []
        roi_frames = []
        for frame, face in zip(frames, face_boxes):
            rgb_sample = self._extract_face_rgb(frame, face)
            rgb_samples.append(rgb_sample if rgb_sample is not None else (np.nan, np.nan, np.nan))
            if rgb_sample is not None and face is not None:
                x, y, width, height = face
                roi_frames.append(frame[y:y + height, x:x + width])
        return self._extract_chrom_from_rgb(rgb_samples, fps), roi_frames

    @staticmethod
    def _extract_face_rgb(
        frame: np.ndarray,
        face: Optional[Tuple[int, int, int, int]],
    ) -> Optional[Tuple[float, float, float]]:
        if face is None:
            return None
        x, y, width, height = face
        left = x + int(width * 0.15)
        right = x + int(width * 0.85)
        top = y + int(height * 0.15)
        bottom = y + int(height * 0.75)
        roi = frame[top:bottom, left:right]
        if roi.size == 0:
            return None
        blue, green, red = np.mean(roi, axis=(0, 1))
        return float(red), float(green), float(blue)

    def _extract_chrom_from_rgb(self, rgb_samples: List[Tuple[float, float, float]], fps: float) -> np.ndarray:
        if len(rgb_samples) < 30 or fps <= 8:
            return np.array([])
        rgb = np.asarray(rgb_samples, dtype=np.float64)
        sample_indices = np.arange(len(rgb))
        for channel in range(3):
            valid = np.isfinite(rgb[:, channel])
            rgb[:, channel] = np.interp(sample_indices, sample_indices[valid], rgb[valid, channel])

        channel_means = np.mean(rgb, axis=0)
        if np.any(channel_means <= 0):
            return np.array([])
        normalized_rgb = rgb / channel_means
        red, green, blue = normalized_rgb.T
        chrom_x = 3.0 * red - 2.0 * green
        chrom_y = 1.5 * red + green - 1.5 * blue
        y_std = float(np.std(chrom_y))
        alpha = float(np.std(chrom_x) / y_std) if y_std > 1e-10 else 0.0
        chrom_signal = chrom_x - alpha * chrom_y
        detrended = scipy_signal.detrend(chrom_signal, type='linear')

        nyquist = fps / 2.0
        high_hz = min(4.0, nyquist * 0.95)
        if high_hz <= 0.7:
            return np.array([])
        sos = scipy_signal.butter(3, [0.7, high_hz], btype='bandpass', fs=fps, output='sos')
        try:
            filtered = scipy_signal.sosfiltfilt(sos, detrended)
        except ValueError:
            return np.array([])
        standard_deviation = float(np.std(filtered))
        if not np.isfinite(standard_deviation) or standard_deviation <= 1e-10:
            return np.array([])
        normalized = (filtered - np.mean(filtered)) / standard_deviation
        return normalized

    def _calculate_signal_metrics(
        self,
        signal: np.ndarray,
        fps: float,
    ) -> Dict[str, Optional[float]]:
        """Calculate measured spectral quality and pulse-rate metrics."""
        empty = {
            'signal_quality': None,
            'heart_rate_bpm': None,
            'snr': None,
            'peak_frequency': None,
            'physiological_consistency': None,
        }
        if len(signal) < 30 or not np.all(np.isfinite(signal)):
            return empty

        nfft = max(2048, 2 ** int(np.ceil(np.log2(len(signal) * 4))))
        window = scipy_signal.windows.hann(len(signal), sym=False)
        spectrum = np.abs(fft.rfft(signal * window, n=nfft)) ** 2
        frequencies = fft.rfftfreq(nfft, d=1.0 / fps)
        cardiac = (frequencies >= 0.7) & (frequencies <= min(4.0, fps / 2.0))
        measurable = frequencies >= 0.1
        if not np.any(cardiac):
            return empty

        cardiac_power = float(np.sum(spectrum[cardiac]))
        total_power = float(np.sum(spectrum[measurable]))
        if cardiac_power <= 1e-12 or total_power <= 1e-12:
            return empty
        peak_index = int(np.flatnonzero(cardiac)[np.argmax(spectrum[cardiac])])
        peak_frequency = float(frequencies[peak_index])
        peak_band = cardiac & (np.abs(frequencies - peak_frequency) <= 0.1)
        signal_power = float(np.sum(spectrum[peak_band]))
        noise_power = max(cardiac_power - signal_power, 1e-12)
        snr = float(10.0 * np.log10(max(signal_power, 1e-12) / noise_power))
        signal_quality = float(np.clip(signal_power / max(total_power, 1e-12), 0.0, 1.0))

        consistency = self._estimate_physiological_consistency(signal, fps, peak_frequency)
        heart_rate = peak_frequency * 60.0 if peak_frequency > 0 else 0.0
        return {
            'signal_quality': signal_quality,
            'heart_rate_bpm': float(heart_rate),
            'snr': snr,
            'peak_frequency': peak_frequency,
            'physiological_consistency': consistency,
        }

    @staticmethod
    def _estimate_physiological_consistency(
        signal: np.ndarray,
        fps: float,
        full_peak: float,
    ) -> Optional[float]:
        """Compare dominant cardiac-band frequencies in the two signal halves."""
        midpoint = len(signal) // 2
        half_peaks = []
        for segment in (signal[:midpoint], signal[midpoint:]):
            if len(segment) < int(fps * 2):
                return None
            frequencies, power = scipy_signal.periodogram(segment, fs=fps, window='hann')
            cardiac = (frequencies >= 0.7) & (frequencies <= min(4.0, fps / 2.0))
            if not np.any(cardiac) or float(np.max(power[cardiac])) <= 1e-12:
                return None
            half_peaks.append(float(frequencies[cardiac][np.argmax(power[cardiac])]))
        difference = abs(half_peaks[0] - half_peaks[1])
        agreement = float(np.clip(1.0 - difference / 1.0, 0.0, 1.0))
        full_agreement = float(np.clip(1.0 - abs(np.mean(half_peaks) - full_peak) / 1.0, 0.0, 1.0))
        return 0.5 * (agreement + full_agreement)

    def _classify_liveness(
        self,
        quality: Optional[float],
        heart_rate: Optional[float],
        snr: Optional[float],
        consistency: Optional[float],
        detector_configuration: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[float], str]:
        """
        Classify as live or fake based on rPPG signal characteristics
        
        NOTE: This is a simplified prototype classifier.
        Real implementations would use more sophisticated methods.
        """
        configuration = detector_configuration or resolve_detector_configuration()
        parameters = configuration['parameters']
        if (
            quality is None
            or heart_rate is None
            or snr is None
            or consistency is None
        ):
            return None, 'INCONCLUSIVE'
        measurements = (quality, heart_rate, snr, consistency)
        if not all(np.isfinite(value) for value in measurements):
            return None, 'INCONCLUSIVE'

        heart_rate_valid = (
            parameters['heart_rate_min_bpm']
            <= heart_rate
            <= parameters['heart_rate_max_bpm']
        )
        normalized_snr = float(np.clip((snr + 5.0) / 25.0, 0.0, 1.0))
        score = float(np.clip(
            0.4 * quality + 0.3 * normalized_snr + 0.3 * consistency,
            0.0,
            1.0,
        ))
        signal_present = (
            heart_rate_valid
            and quality >= parameters['minimum_signal_quality']
            and snr >= parameters['minimum_snr_db']
            and consistency >= parameters['minimum_consistency']
        )
        return score, 'LIVE' if signal_present else 'INCONCLUSIVE'
    
    def get_status(self) -> Dict:
        """Get detector status"""
        return {
            **self.status,
            'timestamp': datetime.now().isoformat()
        }