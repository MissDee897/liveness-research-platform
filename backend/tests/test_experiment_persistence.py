import tempfile
import unittest
from pathlib import Path

from src.experiments.runner import ExperimentRunner


class FakeDatasetManager:
    def get_videos(self, class_filter=None):
        return []


class FakeSimulator:
    def simulate(self, video_path, profile, custom_params=None):
        return {'processed_path': video_path}


class FakeLivenessDetector:
    def detect(self, video_path, config=None):
        return {
            'liveness_score': 0.82,
            'signal_quality': 0.9,
            'processing_time': 0.1,
            'algorithm_version': 'test-version'
        }


class ExperimentPersistenceTests(unittest.TestCase):
    def test_save_result_is_persisted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'experiments.db'
            runner = ExperimentRunner(
                FakeDatasetManager(),
                object(),
                FakeSimulator(),
                FakeSimulator(),
                FakeLivenessDetector(),
                db_path=str(db_path),
            )

            result = {
                'experiment_id': 'EXP-1',
                'video_id': 'vid-1',
                'true_class': 'REAL',
                'device_condition': 'mid',
                'lighting_condition': 'optimal',
                'prediction': 'LIVE',
                'liveness_score': 0.82,
                'confidence': 0.9,
                'processing_time': 0.1,
                'timestamp': '2024-01-01T00:00:00',
            }

            runner.save_experiment_result('EXP-1', result)
            results = runner.get_results(experiment_id='EXP-1')

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]['video_id'], 'vid-1')
            self.assertEqual(results[0]['true_class'], 'REAL')
            self.assertEqual(results[0]['device_condition'], 'mid')
            self.assertEqual(results[0]['lighting_condition'], 'optimal')

            runner.close()

    def test_profile_names_follow_proposal(self):
        from src.device_simulation.simulator import DeviceSimulator
        from src.lighting_simulation.simulator import LightingSimulator

        device_profiles = DeviceSimulator().get_profiles()
        lighting_profiles = LightingSimulator().get_profiles()

        self.assertIn('mid', device_profiles)
        self.assertNotIn('medium', device_profiles)
        self.assertIn('optimal', lighting_profiles)
        self.assertIn('moderate', lighting_profiles)
        self.assertIn('poor', lighting_profiles)
        self.assertNotIn('good', lighting_profiles)
        self.assertNotIn('mixed', lighting_profiles)


if __name__ == '__main__':
    unittest.main()
