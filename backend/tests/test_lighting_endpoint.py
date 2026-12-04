import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app import app, lighting_simulator
from src.lighting_simulation.simulator import LightingSimulator


def write_source_video(path, value=80, frame_count=6, fps=10, width=64, height=48):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError('OpenCV could not create the synthetic test video')
    y, x = np.indices((height, width))
    for index in range(frame_count):
        frame = np.stack(
            (
                np.full_like(x, value) + (x % 5),
                np.full_like(y, value) + (y % 7),
                np.full_like(x, value) + index,
            ),
            axis=-1,
        ).clip(0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


def read_frames(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


class LightingEndpointTests(unittest.TestCase):
    def test_profiles_apply_measurable_brightness_and_noise_reproducibly(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'lighting-source.mp4'
            write_source_video(source, frame_count=8)
            simulator = LightingSimulator(output_dir=str(Path(temp_dir) / 'processed'))

            bright = simulator.simulate(
                str(source),
                'custom',
                {'brightness': 1.4, 'contrast': 1.0, 'noise_level': 0.0},
            )
            noisy_first = simulator.simulate(
                str(source),
                'custom',
                {'brightness': 1.0, 'contrast': 1.0, 'noise_level': 0.15},
                seed=19,
                video_id='same-video',
            )
            noisy_second = simulator.simulate(
                str(source),
                'custom',
                {'brightness': 1.0, 'contrast': 1.0, 'noise_level': 0.15},
                seed=19,
                video_id='same-video',
            )
            normal = simulator.simulate(
                str(source),
                'custom',
                {'brightness': 1.0, 'contrast': 1.0, 'noise_level': 0.0},
                seed=19,
                video_id='same-video',
            )
            high_contrast = simulator.simulate(
                str(source),
                'custom',
                {'brightness': 1.0, 'contrast': 1.4, 'noise_level': 0.0},
            )
            low_contrast = simulator.simulate(
                str(source),
                'custom',
                {'brightness': 1.0, 'contrast': 0.6, 'noise_level': 0.0},
            )
            try:
                bright_frame = read_frames(bright['processed_path'])[0]
                noisy_frames = read_frames(noisy_first['processed_path'])
                repeated_frames = read_frames(noisy_second['processed_path'])
                normal_frame = read_frames(normal['processed_path'])[0]
                high_contrast_frame = read_frames(high_contrast['processed_path'])[0]
                low_contrast_frame = read_frames(low_contrast['processed_path'])[0]

                self.assertGreater(float(bright_frame.mean()), float(normal_frame.mean()) + 20)
                self.assertEqual(len(noisy_frames), len(repeated_frames))
                for actual, expected in zip(noisy_frames, repeated_frames):
                    np.testing.assert_array_equal(actual, expected)
                self.assertGreater(float(noisy_frames[0].var()), float(normal_frame.var()) + 1)
                self.assertGreater(
                    float(high_contrast_frame.var()),
                    float(low_contrast_frame.var()) + 5,
                )
                self.assertTrue(bright['output_verified'])
                self.assertEqual(bright['resolution'], '64x48')
                self.assertAlmostEqual(bright['fps'], 10.0, delta=0.1)
                self.assertEqual(bright['frame_count'], 8)
            finally:
                for result in (
                    bright,
                    noisy_first,
                    noisy_second,
                    normal,
                    high_contrast,
                    low_contrast,
                ):
                    Path(result['processed_path']).unlink()

    def test_endpoint_uses_shared_simulator_and_forwards_custom_parameters(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'lighting-source.mp4'
            output_dir = Path(temp_dir) / 'processed'
            write_source_video(source, frame_count=3)
            custom_params = {
                'brightness': 1.25,
                'contrast': 0.8,
                'noise_level': 0.04,
            }
            client = app.test_client()
            with patch.object(
                lighting_simulator,
                'simulate',
                wraps=lighting_simulator.simulate,
            ) as simulate, patch.object(lighting_simulator, 'output_dir', output_dir):
                response = client.post(
                    '/api/simulate/lighting',
                    json={
                        'video_path': str(source),
                        'lighting_condition': 'custom',
                        'custom_params': custom_params,
                        'seed': 41,
                        'video_id': 'route-video',
                    },
                )

            payload = response.get_json()
            self.assertEqual(response.status_code, 200)
            self.assertTrue(payload['success'])
            self.assertEqual(payload['parameters']['brightness'], 1.25)
            self.assertEqual(payload['parameters']['contrast'], 0.8)
            self.assertEqual(payload['parameters']['noise_level'], 0.04)
            self.assertEqual(payload['parameters']['experiment_seed'], 41)
            self.assertEqual(payload['parameters']['video_id'], 'route-video')
            self.assertTrue(payload['output_verified'])
            simulate.assert_called_once_with(
                str(source.resolve()),
                'custom',
                custom_params,
                seed=41,
                video_id='route-video',
            )

            processed_path = Path(payload['processed_path'])
            try:
                self.assertTrue(processed_path.is_file())
            finally:
                processed_path.unlink(missing_ok=True)

    def test_legacy_profile_alias_resolves_to_canonical_shared_profile(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'legacy-source.mp4'
            write_source_video(source, frame_count=3)
            simulator = LightingSimulator(output_dir=str(Path(temp_dir) / 'processed'))
            result = simulator.simulate(str(source), 'moderate')
            try:
                self.assertEqual(result['profile'], 'normal')
                self.assertEqual(result['parameters']['requested_profile'], 'moderate')
            finally:
                Path(result['processed_path']).unlink()


if __name__ == '__main__':
    unittest.main()
