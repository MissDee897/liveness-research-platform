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
from datetime import datetime

logger = logging.getLogger(__name__)

class RPPGLivenessDetector:
    """
    rPPG (remote photoplethysmography) based liveness detection prototype
    
    This implementation uses facial colour variations to detect
    physiological signals (blood volume pulse) as a liveness indicator.
    """
    
    def __init__(self):
        self.version = "1.0.0-prototype"
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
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
            
        # Validate video exists
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
            
        # Step 1: Load and prepare video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
            
        # Step 2: Read real frames and retain a face box for every sampled frame.
        rgb_samples = []
        frame_count = 0
        face_count = 0
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = float(config.get('fps', 30.0))
        max_frames = max(30, int(config.get('max_frames', 600)))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            face = self._detect_face(frame)
            rgb_sample = self._extract_face_rgb(frame, face)
            rgb_samples.append(rgb_sample if rgb_sample is not None else (np.nan, np.nan, np.nan))
            if rgb_sample is not None:
                face_count += 1
            frame_count += 1

            if frame_count >= max_frames:
                break
                
        cap.release()
        
        if frame_count < 30:
            return {
                'success': False,
                'error': 'Insufficient frames for rPPG processing',
                'frames_processed': frame_count,
                'frames_detected': face_count,
                'face_detected': face_count > 0,
                'minimum_required': 30
            }

        if face_count < 30:
            return {
                'success': False,
                'error': 'Insufficient face detections for rPPG processing',
                'frames_processed': frame_count,
                'frames_detected': face_count,
                'face_detected': face_count > 0,
                'minimum_face_frames': 30,
            }

        # Step 3: Derive a CHROM trace from the measured face-region RGB values.
        rppg_signal = self._extract_chrom_from_rgb(rgb_samples, fps)
        if len(rppg_signal) < 30:
            return {
                'success': False,
                'error': 'Could not derive a valid band-passed rPPG signal',
                'frames_processed': frame_count,
                'frames_detected': face_count,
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
        )
        
        # Step 6: Compile results
        result = {
            'success': True,
            'video_id': video_path.stem,
            'video_path': str(video_path),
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
            'frames_processed': frame_count,
            'frames_detected': face_count,
            'sampling_fps': fps,
            'signal_source': 'video_face_pixels_chrom',
            'classification_note': 'Experimental physiological signal-presence heuristic; not proof of identity or liveness.',
            'algorithm_version': self.version,
            'features_used': self.status['features'],
            'processing_status': 'completed',
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def _detect_face(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect face using Haar Cascade"""
        try:
            # Use OpenCV's face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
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

    def _calculate_signal_metrics(self, signal: np.ndarray, fps: float) -> Dict[str, float]:
        """Calculate measured spectral quality and pulse-rate metrics."""
        empty = {
            'signal_quality': 0.0,
            'heart_rate_bpm': 0.0,
            'snr': 0.0,
            'peak_frequency': 0.0,
            'physiological_consistency': 0.0,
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
    def _estimate_physiological_consistency(signal: np.ndarray, fps: float, full_peak: float) -> float:
        """Compare dominant cardiac-band frequencies in the two signal halves."""
        midpoint = len(signal) // 2
        half_peaks = []
        for segment in (signal[:midpoint], signal[midpoint:]):
            if len(segment) < int(fps * 2):
                return 0.0
            frequencies, power = scipy_signal.periodogram(segment, fs=fps, window='hann')
            cardiac = (frequencies >= 0.7) & (frequencies <= min(4.0, fps / 2.0))
            if not np.any(cardiac):
                return 0.0
            half_peaks.append(float(frequencies[cardiac][np.argmax(power[cardiac])]))
        difference = abs(half_peaks[0] - half_peaks[1])
        agreement = float(np.clip(1.0 - difference / 1.0, 0.0, 1.0))
        full_agreement = float(np.clip(1.0 - abs(np.mean(half_peaks) - full_peak) / 1.0, 0.0, 1.0))
        return 0.5 * (agreement + full_agreement)

    def _classify_liveness(
        self,
        quality: float,
        heart_rate: float,
        snr: float,
        consistency: float,
    ) -> Tuple[float, str]:
        """
        Classify as live or fake based on rPPG signal characteristics
        
        NOTE: This is a simplified prototype classifier.
        Real implementations would use more sophisticated methods.
        """
        heart_rate_valid = 42.0 <= heart_rate <= 240.0
        normalized_snr = float(np.clip((snr + 5.0) / 25.0, 0.0, 1.0))
        score = float(np.clip(
            0.4 * quality + 0.3 * normalized_snr + 0.3 * consistency,
            0.0,
            1.0,
        ))
        signal_present = heart_rate_valid and quality >= 0.35 and snr >= 0.0 and consistency >= 0.4
        return score, 'LIVE' if signal_present else 'INCONCLUSIVE'
    
    def get_status(self) -> Dict:
        """Get detector status"""
        return {
            **self.status,
            'timestamp': datetime.now().isoformat()
        }