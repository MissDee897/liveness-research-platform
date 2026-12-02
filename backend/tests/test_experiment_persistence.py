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


class ConfigurableLivenessDetector:
    def __init__(self, result):
        self.result = result

    def detect(self, video_path, config=None):
        return dict(self.result)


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


class ExperimentClassificationTests(unittest.TestCase):
    def make_runner(self, detector_result):
        tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(tmpdir.name) / 'experiments.db'
        runner = ExperimentRunner(
            FakeDatasetManager(),
            object(),
            FakeSimulator(),
            FakeSimulator(),
            ConfigurableLivenessDetector(detector_result),
            db_path=str(db_path),
        )
        self.addCleanup(tmpdir.cleanup)
        self.addCleanup(runner.close)
        return runner

    def process_result(self, detector_result):
        runner = self.make_runner(detector_result)
        video = {
            'video_id': 'vid-1',
            'path': 'unused-video.mp4',
            'class': 'REAL',
        }
        config = {
            'experiment_id': 'EXP-TEST',
            'device': 'none',
            'lighting': 'none',
            'threshold': 0.5,
        }
        return runner._process_video(video, config)

    def test_unsuccessful_detector_is_inconclusive(self):
        result = self.process_result({
            'success': False,
            'predicted_class': 'LIVE',
            'error': 'Insufficient face detections',
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertFalse(result['detector_success'])
        self.assertEqual(result['raw_detector_decision'], 'LIVE')
        self.assertIsNone(result['detector_decision'])

    def test_explicit_live_is_preserved(self):
        result = self.process_result({
            'success': True,
            'predicted_class': 'LIVE',
            'liveness_score': 0.82,
            'signal_quality': 0.75,
            'snr': 4.5,
            'heart_rate_bpm': 72.0,
            'physiological_consistency': 0.68,
            'peak_frequency': 1.2,
            'frames_processed': 300,
            'frames_detected': 290,
            'face_detected': True,
        })

        self.assertEqual(result['prediction'], 'LIVE')
        self.assertEqual(result['detector_decision'], 'LIVE')
        self.assertEqual(result['liveness_score'], 0.82)
        self.assertEqual(result['signal_quality'], 0.75)
        self.assertEqual(result['snr'], 4.5)
        self.assertEqual(result['heart_rate_bpm'], 72.0)
        self.assertEqual(result['physiological_consistency'], 0.68)

    def test_explicit_inconclusive_is_preserved(self):
        result = self.process_result({
            'success': True,
            'predicted_class': 'INCONCLUSIVE',
            'liveness_score': 0.35,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertEqual(result['detector_decision'], 'INCONCLUSIVE')

    def test_explicit_fake_is_preserved(self):
        result = self.process_result({
            'success': True,
            'predicted_class': 'FAKE',
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'FAKE')
        self.assertEqual(result['detector_decision'], 'FAKE')

    def test_missing_predicted_class_is_inconclusive(self):
        result = self.process_result({
            'success': True,
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertIsNone(result['detector_decision'])

    def test_unknown_predicted_class_is_inconclusive(self):
        result = self.process_result({
            'success': True,
            'predicted_class': 'UNCERTAIN',
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertIsNone(result['detector_decision'])

    def test_low_score_without_explicit_fake_is_inconclusive(self):
        result = self.process_result({
            'success': True,
            'liveness_score': 0.1,
            'signal_quality': 0.2,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertEqual(result['liveness_score'], 0.1)
        self.assertEqual(result['liveness_result']['signal_quality'], 0.2)

    def test_save_inconclusive_result_and_load_complete_result(self):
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
                'experiment_id': 'EXP-INCONCLUSIVE',
                'video_id': 'vid-inconclusive',
                'true_class': 'REAL',
                'device_condition': 'low',
                'lighting_condition': 'poor',
                'prediction': 'INCONCLUSIVE',
                'raw_detector_decision': 'LIVE',
                'detector_decision': None,
                'detector_success': False,
                'liveness_score': 0.82,
                'confidence': 0.75,
                'signal_quality': 0.75,
                'snr': 4.5,
                'heart_rate_bpm': 72.0,
                'physiological_consistency': 0.68,
                'peak_frequency': 1.2,
                'frames_processed': 300,
                'frames_detected': 290,
                'face_detected': True,
                'processing_time': 0.25,
                'timestamp': '2024-01-01T00:00:00',
                'success': True,
                'liveness_result': {
                    'success': False,
                    'predicted_class': 'LIVE',
                    'liveness_score': 0.82,
                    'signal_quality': 0.75,
                    'snr': 4.5,
                    'heart_rate_bpm': 72.0,
                    'physiological_consistency': 0.68,
                    'peak_frequency': 1.2,
                    'frames_processed': 300,
                    'frames_detected': 290,
                    'face_detected': True,
                },
            }

            runner.save_experiment_result('EXP-INCONCLUSIVE', result)
            loaded = runner.get_results(experiment_id='EXP-INCONCLUSIVE')

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]['prediction'], 'INCONCLUSIVE')
            self.assertEqual(loaded[0]['detector_decision'], None)
            self.assertEqual(loaded[0]['raw_detector_decision'], 'LIVE')
            self.assertFalse(loaded[0]['detector_success'])
            self.assertTrue(loaded[0]['success'])
            self.assertEqual(loaded[0]['liveness_result']['heart_rate_bpm'], 72.0)
            self.assertEqual(loaded[0]['liveness_result']['physiological_consistency'], 0.68)
            self.assertEqual(loaded[0]['liveness_result']['frames_processed'], 300)

            runner.close()

    def test_save_live_result_and_load_again(self):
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
                'experiment_id': 'EXP-LIVE',
                'video_id': 'vid-live',
                'true_class': 'REAL',
                'device_condition': 'high',
                'lighting_condition': 'optimal',
                'prediction': 'LIVE',
                'raw_detector_decision': 'LIVE',
                'detector_decision': 'LIVE',
                'detector_success': True,
                'liveness_score': 0.82,
                'confidence': 0.9,
                'success': True,
                'liveness_result': {
                    'success': True,
                    'predicted_class': 'LIVE',
                    'liveness_score': 0.82,
                    'signal_quality': 0.9,
                    'snr': 5.0,
                    'heart_rate_bpm': 70.0,
                },
            }

            runner.save_experiment_result('EXP-LIVE', result)
            loaded = runner.get_results(experiment_id='EXP-LIVE')

            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]['prediction'], 'LIVE')
            self.assertEqual(loaded[0]['detector_decision'], 'LIVE')
            self.assertTrue(loaded[0]['detector_success'])
            self.assertEqual(loaded[0]['liveness_result']['snr'], 5.0)

            runner.close()

    def test_missing_detector_success_is_inconclusive(self):
        result = self.process_result({
            'predicted_class': 'LIVE',
            'liveness_score': 0.82,
            'signal_quality': 0.75,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertFalse(result['detector_success'])
        self.assertEqual(result['raw_detector_decision'], 'LIVE')
        self.assertIsNone(result['detector_decision'])
        self.assertTrue(result['success'])
