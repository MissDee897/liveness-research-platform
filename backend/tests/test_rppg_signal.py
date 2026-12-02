import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.liveness.rppg import RPPGLivenessDetector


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

        self.assertEqual(len(bvp), 0)
        self.assertEqual(self.detector._calculate_signal_metrics(bvp, 30.0)['heart_rate_bpm'], 0.0)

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
        self.assertEqual(result['sampling_fps'], fps)
        self.assertEqual(result['signal_source'], 'video_face_pixels_chrom')
        self.assertAlmostEqual(result['heart_rate_bpm'], 66.0, delta=3.0)
        self.assertEqual(len(result['bvp_signal']), sample_count)


if __name__ == '__main__':
    unittest.main()
