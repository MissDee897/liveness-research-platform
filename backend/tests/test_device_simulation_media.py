import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.device_simulation.simulator import DeviceSimulator
from src.simulation_profiles import derive_video_seed


def write_source_video(path, fps=10, frame_count=20, width=160, height=120):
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
                (x * 7 + index * 3) % 256,
                (y * 9 + index * 5) % 256,
                ((x // 3 + y // 2 + index) % 2) * 255,
            ),
            axis=-1,
        ).astype(np.uint8)
        writer.write(frame)
    writer.release()


def write_flat_video(path, fps=10, frame_count=5, width=160, height=120):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError('OpenCV could not create the synthetic test video')
    for _ in range(frame_count):
        writer.write(np.full((height, width, 3), 128, dtype=np.uint8))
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


class DeviceSimulationMediaTests(unittest.TestCase):
    def test_resampling_preserves_duration_and_records_measured_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'device-source.mp4'
            write_source_video(source)
            simulator = DeviceSimulator(output_dir=str(Path(temp_dir) / 'processed'))

            result = simulator.simulate(
                str(source),
                'custom',
                {
                    'resolution_scale': 0.5,
                    'fps': 5,
                    'compression_quality': 70,
                    'noise_level': 0,
                },
                seed=27,
                video_id='video-27',
            )
            processed_path = Path(result['processed_path'])
            try:
                self.assertEqual(result['resolution'], '80x60')
                self.assertAlmostEqual(result['fps'], 5.0, delta=0.1)
                self.assertEqual(result['frame_count'], 10)
                self.assertAlmostEqual(result['duration'], 2.0, delta=0.11)
                self.assertTrue(result['output_verified'])
                self.assertEqual(result['parameters']['compression_quality'], 70)
                self.assertEqual(result['parameters']['experiment_seed'], 27)
                self.assertEqual(result['parameters']['video_id'], 'video-27')
                self.assertEqual(
                    result['parameters']['noise_seed'],
                    derive_video_seed(27, 'video-27'),
                )
                self.assertIn('JPEG frame re-encode', result['parameters']['compression_method'])
            finally:
                for output in Path(temp_dir, 'processed').glob('*.mp4'):
                    output.unlink()

    def test_noise_is_reproducible_for_same_experiment_seed_and_video(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'noise-source.mp4'
            write_flat_video(source, frame_count=5)
            simulator = DeviceSimulator(output_dir=str(Path(temp_dir) / 'processed'))
            custom = {
                'resolution_scale': 1.0,
                'fps': 10,
                'compression_quality': 100,
                'noise_level': 0.1,
            }

            first = simulator.simulate(
                str(source), 'custom', custom, seed=123, video_id='same-video'
            )
            second = simulator.simulate(
                str(source), 'custom', custom, seed=123, video_id='same-video'
            )
            clean = simulator.simulate(
                str(source),
                'custom',
                {**custom, 'noise_level': 0},
                seed=123,
                video_id='same-video',
            )
            try:
                first_frames = read_frames(first['processed_path'])
                second_frames = read_frames(second['processed_path'])
                clean_frames = read_frames(clean['processed_path'])
                self.assertEqual(len(first_frames), len(second_frames))
                for first_frame, second_frame in zip(first_frames, second_frames):
                    np.testing.assert_array_equal(first_frame, second_frame)
                self.assertGreater(
                    float(first_frames[0].var()),
                    float(clean_frames[0].var()) + 1,
                )
            finally:
                Path(first['processed_path']).unlink()
                Path(second['processed_path']).unlink()
                Path(clean['processed_path']).unlink()

    def test_compression_quality_and_saturation_change_output_pixels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'effects-source.mp4'
            write_source_video(source, frame_count=4)
            simulator = DeviceSimulator(output_dir=str(Path(temp_dir) / 'processed'))
            common = {
                'resolution_scale': 1.0,
                'fps': 10,
                'noise_level': 0,
            }

            low_quality = simulator.simulate(
                str(source),
                'custom',
                {**common, 'compression_quality': 10, 'saturation': 1.0},
            )
            high_quality = simulator.simulate(
                str(source),
                'custom',
                {**common, 'compression_quality': 100, 'saturation': 1.0},
            )
            desaturated = simulator.simulate(
                str(source),
                'custom',
                {**common, 'compression_quality': 100, 'saturation': 0.1},
            )
            try:
                low_frame = read_frames(low_quality['processed_path'])[0]
                high_frame = read_frames(high_quality['processed_path'])[0]
                desaturated_frame = read_frames(desaturated['processed_path'])[0]
                self.assertGreater(
                    float(np.mean(np.abs(low_frame.astype(float) - high_frame.astype(float)))),
                    0.5,
                )
                high_saturation = cv2.cvtColor(high_frame, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
                low_saturation = cv2.cvtColor(desaturated_frame, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
                self.assertGreater(high_saturation, low_saturation + 5)
            finally:
                for result in (low_quality, high_quality, desaturated):
                    Path(result['processed_path']).unlink()

    def test_custom_parameters_are_validated(self):
        simulator = DeviceSimulator(output_dir=tempfile.gettempdir())
        with self.assertRaisesRegex(ValueError, 'Missing required'):
            simulator.simulate('unused.mp4', 'custom', {'fps': 20})
        with self.assertRaisesRegex(ValueError, 'between'):
            simulator.validate_custom_params({'fps': 100})
        with self.assertRaisesRegex(ValueError, 'integer'):
            simulator.validate_custom_params({'fps': 20.5})


if __name__ == '__main__':
    unittest.main()
