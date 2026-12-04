import unittest
from concurrent.futures import ThreadPoolExecutor
import threading
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.liveness.rppg import (
    RPPGLivenessDetector,
    resolve_detector_configuration,
)


class RPPGSignalTests(unittest.TestCase):
    def setUp(self):
        self.detector = RPPGLivenessDetector()

    def test_chrom_extracts_known_pulse_from_rgb_samples(self):
        fps = 30.0
        sample_count = 450
        time = np.arange(sample_count) / fps
        pulse = np.sin(2 * np.pi * 1.2 * time)
        rgb_samples = [
            (150 + 3 * value, 110 + 5 * value, 90)
            for value in pulse
        ]

        bvp = self.detector._extract_chrom_from_rgb(rgb_samples, fps)
        metrics = self.detector._calculate_signal_metrics(bvp, fps)

        self.assertEqual(len(bvp), sample_count)
        self.assertAlmostEqual(metrics['heart_rate_bpm'], 72.0, delta=2.0)
        self.assertGreater(metrics['signal_quality'], 0.5)
        self.assertGreater(metrics['physiological_consistency'], 0.5)

    def test_flat_rgb_trace_is_not_reported_as_a_pulse(self):
        rgb_samples = [(150.0, 110.0, 90.0)] * 300

        bvp = self.detector._extract_chrom_from_rgb(rgb_samples, 30.0)
        metrics = self.detector._calculate_signal_metrics(bvp, 30.0)

        self.assertEqual(len(bvp), 0)
        self.assertTrue(all(value is None for value in metrics.values()))

    def test_detector_default_configuration_matches_existing_thresholds(self):
        configuration = resolve_detector_configuration()

        self.assertEqual(configuration['name'], 'CHROM-default')
        self.assertEqual(configuration['parameters'], {
            'heart_rate_min_bpm': 42.0,
            'heart_rate_max_bpm': 240.0,
            'minimum_signal_quality': 0.35,
            'minimum_snr_db': 0.0,
            'minimum_consistency': 0.4,
        })

    def test_detector_configuration_hash_is_stable(self):
        first = resolve_detector_configuration('CHROM-strict')
        second = resolve_detector_configuration('CHROM-strict')

        self.assertEqual(first['sha256'], second['sha256'])
        self.assertEqual(len(first['sha256']), 64)

    def test_stricter_configuration_changes_synthetic_signal_outcome(self):
        fps = 30.0
        time = np.arange(900) / fps
        synthetic_signal = np.sin(2 * np.pi * 0.8 * time)
        metrics = self.detector._calculate_signal_metrics(synthetic_signal, fps)

        default_score, default_outcome = self.detector._classify_liveness(
            metrics['signal_quality'],
            metrics['heart_rate_bpm'],
            metrics['snr'],
            metrics['physiological_consistency'],
            resolve_detector_configuration('CHROM-default'),
        )
        strict_score, strict_outcome = self.detector._classify_liveness(
            metrics['signal_quality'],
            metrics['heart_rate_bpm'],
            metrics['snr'],
            metrics['physiological_consistency'],
            resolve_detector_configuration('CHROM-strict'),
        )

        self.assertAlmostEqual(metrics['heart_rate_bpm'], 48.0, delta=2.0)
        self.assertIsNotNone(default_score)
        self.assertEqual(default_outcome, 'LIVE')
        self.assertIsNotNone(strict_score)
        self.assertEqual(strict_outcome, 'INCONCLUSIVE')

    def test_detection_uses_captured_video_fps_and_real_face_rgb(self):
        fps = 25.0
        sample_count = 250
        time = np.arange(sample_count) / fps
        pulse = np.sin(2 * np.pi * 1.1 * time)
        frames = []
        for value in pulse:
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            frame[10:90, 10:90] = [90, int(110 + 5 * value), int(150 + 3 * value)]
            frames.append(frame)

        class FakeCapture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return fps if prop == 5 else sample_count

            def read(self):
                if self.index >= len(frames):
                    return False, None
                frame = frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                pass

        capture = FakeCapture()
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / 'synthetic-test-video.mp4'
            video_path.touch()
            with patch('src.liveness.rppg.cv2.VideoCapture', return_value=capture), \
                patch.object(self.detector, '_detect_face', return_value=(10, 10, 80, 80)):
                result = self.detector.detect(str(video_path), {'max_frames': sample_count})

        self.assertTrue(result['success'])
        self.assertEqual(result['frames_processed'], sample_count)
        self.assertEqual(result['frames_detected'], sample_count)
        self.assertEqual(result['face_detection_rate'], 1.0)
        self.assertEqual(result['signal_length'], sample_count)
        self.assertTrue(result['bvp_present'])
        self.assertEqual(result['sampling_fps'], fps)
        self.assertEqual(result['signal_source'], 'video_face_pixels_chrom')
        self.assertAlmostEqual(result['heart_rate_bpm'], 66.0, delta=3.0)
        self.assertEqual(len(result['bvp_signal']), sample_count)

    def test_shared_detector_serializes_face_detection_between_threads(self):
        fps = 24.0
        sample_count = 120
        frames = []
        time_points = np.arange(sample_count) / fps
        pulse = np.sin(2 * np.pi * 1.2 * time_points)
        rows, columns = np.indices((96, 96))
        for value in pulse:
            frame = np.empty((96, 96, 3), dtype=np.uint8)
            frame[:, :, 0] = np.clip(80 + columns * 0.2 + 4 * value, 0, 255)
            frame[:, :, 1] = np.clip(100 + rows * 0.2 + 5 * value, 0, 255)
            frame[:, :, 2] = np.clip(
                130 + (rows + columns) * 0.15 + 3 * value,
                0,
                255,
            )
            frames.append(frame)

        class ConcurrentUseCascade:
            def __init__(self):
                self.active_calls = 0
                self.state_lock = threading.Lock()

            def detectMultiScale(self, gray, scale_factor, min_neighbors):
                with self.state_lock:
                    self.active_calls += 1
                    call_slot = self.active_calls
                time.sleep(0.002)
                with self.state_lock:
                    self.active_calls -= 1
                box = (8, 8, 70, 80) if call_slot == 1 else (20, 8, 55, 80)
                return np.array([box], dtype=np.int32)

        class RecordingDetector(RPPGLivenessDetector):
            def __init__(self):
                super().__init__()
                self.thread_state = threading.local()

            def _detect_face(self, frame):
                face = super()._detect_face(frame)
                self.thread_state.face_boxes.append(face)
                return face

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / 'concurrent-rppg-test.mp4'
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*'mp4v'),
                fps,
                (96, 96),
            )
            if not writer.isOpened():
                writer.release()
                self.skipTest('OpenCV MP4V video writer is unavailable')
            try:
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()

            detector = RecordingDetector()
            detector.face_cascade = ConcurrentUseCascade()
            start_together = threading.Barrier(2)

            def detect():
                detector.thread_state.face_boxes = []
                start_together.wait(timeout=5)
                result = detector.detect(
                    str(video_path),
                    {'detector_config_name': 'CHROM-default'},
                )
                metrics = tuple(
                    result[name]
                    for name in (
                        'heart_rate_bpm',
                        'signal_quality',
                        'snr',
                        'physiological_consistency',
                        'predicted_class',
                    )
                )
                return tuple(detector.thread_state.face_boxes), metrics

            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(detect)
                second = executor.submit(detect)
                first_boxes, first_metrics = first.result(timeout=30)
                second_boxes, second_metrics = second.result(timeout=30)

        self.assertEqual(len(first_boxes), sample_count)
        self.assertEqual(first_boxes, second_boxes)
        self.assertEqual(first_metrics, second_metrics)


if __name__ == '__main__':
    unittest.main()
