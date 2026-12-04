import json
import tempfile
import unittest
from pathlib import Path
import sqlite3
from unittest.mock import patch

from src.experiments.runner import ExperimentRunner, _map_research_outcomes


class FakeDatasetManager:
    def get_videos(self, class_filter=None):
        return []


class FakeSimulator:
    def simulate(self, video_path, profile, custom_params=None, **kwargs):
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
                'detector_outcome': 'LIVE',
                'policy_decision': {
                    'fail-closed': 'ACCEPTED',
                    'fail-open': 'ACCEPTED',
                },
                'attack_outcome': 'ACCEPTED',
                'device_result': {
                    'parameters': {'compression_quality': 75, 'noise_seed': 1234},
                    'resolution': '160x120',
                    'fps': 24.0,
                    'frame_count': 48,
                    'output_verified': True,
                },
                'lighting_result': {
                    'parameters': {'brightness': 0.9, 'contrast': 0.85},
                    'output_verified': True,
                },
            }

            runner.save_experiment_result('EXP-1', result)
            results = runner.get_results(experiment_id='EXP-1')

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]['video_id'], 'vid-1')
            self.assertEqual(results[0]['true_class'], 'REAL')
            self.assertEqual(results[0]['device_condition'], 'mid')
            self.assertEqual(results[0]['lighting_condition'], 'optimal')
            self.assertEqual(results[0]['detector_outcome'], 'LIVE')
            self.assertEqual(results[0]['policy_decision'], {
                'fail-closed': 'ACCEPTED',
                'fail-open': 'ACCEPTED',
            })
            self.assertEqual(results[0]['attack_outcome'], 'ACCEPTED')
            self.assertEqual(
                results[0]['device_result']['parameters']['compression_quality'],
                75,
            )
            self.assertEqual(
                results[0]['lighting_result']['parameters']['brightness'],
                0.9,
            )
            stored_policy = runner._connection.execute(
                'SELECT policy_decision FROM experiment_results WHERE experiment_id = ?',
                ('EXP-1',),
            ).fetchone()['policy_decision']
            self.assertEqual(json.loads(stored_policy), {
                'fail-closed': 'ACCEPTED',
                'fail-open': 'ACCEPTED',
            })

            runner.close()

    def test_outcome_mapping_covers_both_classes_and_all_detector_outcomes(self):
        cases = (
            ('FAKE', 'LIVE', 'BYPASS', 'BYPASS', 'BYPASS'),
            ('FAKE', 'INCONCLUSIVE', 'INCONCLUSIVE', 'BLOCKED', 'ACCEPTED'),
            ('FAKE', 'ERROR', 'ERROR', 'ERROR', 'ERROR'),
            ('REAL', 'LIVE', 'ACCEPTED', 'ACCEPTED', 'ACCEPTED'),
            ('REAL', 'INCONCLUSIVE', 'INCONCLUSIVE', 'STEP_UP_OR_REJECTED', 'ACCEPTED'),
            ('REAL', 'ERROR', 'ERROR', 'ERROR', 'ERROR'),
        )
        for true_class, detector, expected, fail_closed, fail_open in cases:
            with self.subTest(true_class=true_class, detector=detector):
                mapped = _map_research_outcomes(true_class, detector)
                self.assertEqual(mapped['attack_outcome'], expected)
                self.assertEqual(mapped['policy_decision'], {
                    'fail-closed': fail_closed,
                    'fail-open': fail_open,
                })
                self.assertNotEqual(mapped['attack_outcome'], 'BLOCKED')

    def test_missing_raw_measurements_are_persisted_as_sql_null(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                FakeDatasetManager(),
                object(),
                FakeSimulator(),
                FakeSimulator(),
                FakeLivenessDetector(),
                db_path=str(Path(tmpdir) / 'experiments.db'),
            )
            result = {
                'video_id': 'vid-missing-measurements',
                'liveness_score': None,
                'confidence': None,
                'heart_rate_bpm': None,
                'snr': None,
                'signal_quality': None,
                'physiological_consistency': None,
                'signal_length': None,
                'face_detection_rate': None,
                'bvp_present': None,
            }

            runner.save_experiment_result('EXP-MISSING-MEASUREMENTS', result)
            row = runner._connection.execute(
                """
                SELECT liveness_score, confidence, heart_rate_bpm, snr,
                       signal_quality, physiological_consistency, signal_length,
                       face_detection_rate, bvp_present
                FROM experiment_results WHERE video_id = ?
                """,
                ('vid-missing-measurements',),
            ).fetchone()

            self.assertEqual(tuple(row), (None,) * 9)
            runner.close()

    def test_profile_names_follow_proposal(self):
        from src.device_simulation.simulator import DeviceSimulator
        from src.lighting_simulation.simulator import LightingSimulator

        device_profiles = DeviceSimulator().get_profiles()
        lighting_profiles = LightingSimulator().get_profiles()

        self.assertIn('mid', device_profiles)
        self.assertNotIn('medium', device_profiles)
        self.assertIn('normal', lighting_profiles)
        self.assertIn('dim', lighting_profiles)
        self.assertIn('bright', lighting_profiles)
        self.assertIn('backlit', lighting_profiles)
        self.assertIn('noisy', lighting_profiles)
        self.assertNotIn('moderate', lighting_profiles)
        self.assertNotIn('poor', lighting_profiles)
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
            'detector_config_name': 'CHROM-default',
        }
        return runner._process_video(video, config)

    def test_detector_failure_with_error_is_stored_as_error(self):
        result = self.process_result({
            'success': False,
            'predicted_class': 'LIVE',
            'error': 'Insufficient face detections',
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'ERROR')
        self.assertEqual(result['detector_outcome'], 'ERROR')
        self.assertEqual(result['policy_decision'], {
            'fail-closed': 'ERROR',
            'fail-open': 'ERROR',
        })
        self.assertEqual(result['attack_outcome'], 'ERROR')
        self.assertFalse(result['detector_success'])
        self.assertEqual(result['raw_detector_decision'], 'LIVE')
        self.assertIsNone(result['detector_decision'])
        self.assertEqual(result['detector_error'], 'Insufficient face detections')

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
        self.assertEqual(result['detector_outcome'], 'LIVE')
        self.assertEqual(result['detector_decision'], 'LIVE')
        self.assertEqual(result['attack_outcome'], 'ACCEPTED')
        self.assertEqual(result['policy_decision']['fail-open'], 'ACCEPTED')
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
        self.assertEqual(result['attack_outcome'], 'INCONCLUSIVE')
        self.assertEqual(result['policy_decision']['fail-closed'], 'STEP_UP_OR_REJECTED')

    def test_detector_does_not_store_fake_as_a_detector_outcome(self):
        result = self.process_result({
            'success': True,
            'predicted_class': 'FAKE',
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertEqual(result['detector_outcome'], 'INCONCLUSIVE')
        self.assertNotEqual(result['detector_outcome'], 'FAKE')
        self.assertIsNone(result['detector_decision'])

    def test_missing_predicted_class_is_inconclusive(self):
        result = self.process_result({
            'success': True,
            'liveness_score': 0.82,
        })

        self.assertEqual(result['prediction'], 'INCONCLUSIVE')
        self.assertIsNone(result['detector_decision'])

    def test_missing_score_is_not_defaulted_to_zero(self):
        result = self.process_result({
            'success': False,
            'predicted_class': 'INCONCLUSIVE',
        })

        self.assertIsNone(result['liveness_score'])
        self.assertIsNone(result['confidence'])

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


class ExperimentValidityTests(unittest.TestCase):
    def make_runner(self, db_path):
        return ExperimentRunner(
            FakeDatasetManager(),
            object(),
            FakeSimulator(),
            FakeSimulator(),
            FakeLivenessDetector(),
            db_path=str(db_path),
        )

    def add_experiment(
        self,
        runner,
        experiment_id,
        expected,
        processed=None,
        persisted=None,
        status='completed',
        errors=None,
    ):
        processed = expected if processed is None else processed
        persisted = processed if persisted is None else persisted
        experiment = {
            'id': experiment_id,
            'config': {
                'class': 'BOTH',
                'device': 'mid',
                'lighting': 'optimal',
            },
            'status': status,
            'start_time': '2026-12-02T00:00:00',
            'end_time': '2026-12-02T00:01:00',
            'results': [],
            'errors': errors or [],
            'error_history_known': True,
            'processed_count': processed,
            'total_count': expected,
            'progress': 100.0 if expected == processed else 0.0,
        }
        runner.experiments[experiment_id] = experiment
        runner._persist_experiment(experiment)

        for index in range(persisted):
            result = {
                'experiment_id': experiment_id,
                'video_id': f'{experiment_id}-video-{index}',
                'true_class': 'REAL' if index % 2 == 0 else 'FAKE',
                'device_condition': 'mid',
                'lighting_condition': 'optimal',
                'prediction': 'LIVE' if index % 2 == 0 else 'INCONCLUSIVE',
                'success': True,
            }
            runner.save_experiment_result(experiment_id, result)
            experiment['results'].append(result)
        return experiment

    def test_known_invalid_experiment_keeps_all_results_but_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'experiments.db'
            runner = self.make_runner(db_path)
            self.add_experiment(
                runner,
                'EXP-20261202-155914',
                expected=400,
                processed=20,
                persisted=20,
                status='cancelled',
            )

            before = runner._connection.execute(
                'SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY id',
                ('EXP-20261202-155914',),
            ).fetchall()
            validity = runner.get_experiment_validity('EXP-20261202-155914')
            results = runner.get_valid_results('EXP-20261202-155914')
            with self.assertRaisesRegex(ValueError, 'Known defective'):
                runner.review_experiment(
                    'EXP-20261202-155914',
                    'approved',
                    'Researcher',
                    'Attempted review',
                )
            after = runner._connection.execute(
                'SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY id',
                ('EXP-20261202-155914',),
            ).fetchall()

            self.assertEqual(len(before), 20)
            self.assertEqual(after, before)
            self.assertEqual(validity['review_status'], 'invalid_known_defect')
            self.assertFalse(results['valid'])
            self.assertEqual(len(runner.get_results('EXP-20261202-155914')), 20)
            runner.close()

    def test_failed_persisted_result_row_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'experiments.db')
            self.add_experiment(runner, 'EXP-FAILED-RESULT', expected=2)
            runner._connection.execute(
                """
                UPDATE experiment_results
                SET success = 0
                WHERE experiment_id = ? AND video_id = ?
                """,
                ('EXP-FAILED-RESULT', 'EXP-FAILED-RESULT-video-0'),
            )
            runner._connection.commit()

            validity = runner.get_experiment_validity('EXP-FAILED-RESULT')

            self.assertFalse(validity['valid_for_analysis'])
            self.assertEqual(validity['review_status'], 'invalid_integrity')
            self.assertEqual(validity['integrity']['failed_result_count'], 1)
            with self.assertRaisesRegex(ValueError, 'Failed persisted result rows'):
                runner.review_experiment(
                    'EXP-FAILED-RESULT',
                    'approved',
                    'Researcher',
                    'Attempted approval',
                )
            runner.close()

    def test_missing_legacy_error_history_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'legacy.db')
            self.add_experiment(runner, 'EXP-UNKNOWN-ERROR-HISTORY', expected=2)
            runner._connection.execute(
                'UPDATE experiments SET errors_json = NULL WHERE id = ?',
                ('EXP-UNKNOWN-ERROR-HISTORY',),
            )
            runner._connection.commit()

            validity = runner.get_experiment_validity('EXP-UNKNOWN-ERROR-HISTORY')

            self.assertFalse(validity['valid_for_analysis'])
            self.assertEqual(validity['review_status'], 'invalid_integrity')
            self.assertFalse(validity['integrity']['error_history_available'])
            self.assertIsNone(validity['integrity']['processing_error_count'])
            with self.assertRaisesRegex(ValueError, 'history is unavailable'):
                runner.review_experiment(
                    'EXP-UNKNOWN-ERROR-HISTORY',
                    'approved',
                    'Researcher',
                    'Attempted approval',
                )
            runner.close()

    def test_malformed_error_history_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'malformed-history.db')
            try:
                self.add_experiment(runner, 'EXP-MALFORMED-ERROR-HISTORY', expected=2)
                runner._connection.execute(
                    'UPDATE experiments SET errors_json = ? WHERE id = ?',
                    ('{not valid json', 'EXP-MALFORMED-ERROR-HISTORY'),
                )
                runner._connection.commit()

                validity = runner.get_experiment_validity('EXP-MALFORMED-ERROR-HISTORY')

                self.assertFalse(validity['valid_for_analysis'])
                self.assertEqual(validity['review_status'], 'invalid_integrity')
                self.assertTrue(validity['integrity']['error_history_available'])
                self.assertFalse(validity['integrity']['error_history_valid'])
                self.assertIsNone(validity['integrity']['processing_error_count'])
                with self.assertRaisesRegex(ValueError, 'history is invalid'):
                    runner.review_experiment(
                        'EXP-MALFORMED-ERROR-HISTORY',
                        'approved',
                        'Researcher',
                        'Attempted approval',
                    )
            finally:
                runner.close()

    def test_completed_experiment_requires_explicit_review(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'experiments.db')
            self.add_experiment(runner, 'EXP-REVIEW', expected=2)

            validity = runner.get_experiment_validity('EXP-REVIEW')
            self.assertFalse(validity['valid_for_analysis'])
            self.assertEqual(validity['review_status'], 'review_required')
            self.assertTrue(validity['integrity']['eligible'])

            reviewed = runner.review_experiment(
                'EXP-REVIEW',
                'approved',
                'Researcher',
                'Verified sample counts and output records.',
            )
            self.assertTrue(reviewed['valid_for_analysis'])
            self.assertEqual(reviewed['latest_review']['reviewer'], 'Researcher')
            self.assertEqual(len(runner.get_valid_results('EXP-REVIEW')['results']), 2)
            runner.close()

    def test_incomplete_counts_and_processing_errors_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'experiments.db')
            self.add_experiment(
                runner,
                'EXP-INCOMPLETE',
                expected=3,
                processed=2,
                persisted=2,
            )
            self.add_experiment(
                runner,
                'EXP-PERSISTENCE-MISMATCH',
                expected=2,
                processed=2,
                persisted=1,
            )
            self.add_experiment(
                runner,
                'EXP-WITH-ERRORS',
                expected=2,
                processed=2,
                persisted=2,
                errors=[{'video_id': 'failed-video', 'error': 'decode failed'}],
            )

            for experiment_id in (
                'EXP-INCOMPLETE',
                'EXP-PERSISTENCE-MISMATCH',
                'EXP-WITH-ERRORS',
            ):
                with self.subTest(experiment_id=experiment_id):
                    validity = runner.get_experiment_validity(experiment_id)
                    self.assertFalse(validity['valid_for_analysis'])
                    self.assertEqual(validity['review_status'], 'invalid_integrity')
                    with self.assertRaises(ValueError):
                        runner.review_experiment(
                            experiment_id,
                            'approved',
                            'Researcher',
                            'Attempted approval',
                        )
            runner.close()

    def test_valid_results_are_isolated_by_experiment_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'experiments.db')
            first = self.add_experiment(runner, 'EXP-FIRST', expected=1)
            self.add_experiment(runner, 'EXP-SECOND', expected=1)
            runner.review_experiment(
                'EXP-FIRST', 'approved', 'Researcher', 'First run reviewed.'
            )

            valid_results = runner.get_valid_results('EXP-FIRST')
            self.assertTrue(valid_results['valid'])
            self.assertEqual(
                [row['video_id'] for row in valid_results['results']],
                [first['results'][0]['video_id']],
            )
            self.assertFalse(runner.get_valid_results('EXP-SECOND')['valid'])
            runner.close()

    def test_review_and_error_metadata_migrate_without_changing_legacy_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'legacy.db'
            connection = sqlite3.connect(str(db_path))
            connection.executescript(
                """
                CREATE TABLE experiments (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    config TEXT NOT NULL,
                    start_time TEXT,
                    end_time TEXT,
                    progress REAL DEFAULT 0,
                    processed_count INTEGER DEFAULT 0,
                    total_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE experiment_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    video_id TEXT,
                    true_class TEXT,
                    device_condition TEXT,
                    lighting_condition TEXT,
                    prediction TEXT,
                    liveness_score REAL,
                    confidence REAL,
                    processing_time REAL,
                    timestamp TEXT,
                    success INTEGER DEFAULT 1,
                    raw_result TEXT
                );
                INSERT INTO experiments
                    (id,status,config,processed_count,total_count,created_at)
                VALUES ('EXP-LEGACY','completed','{}',1,1,'2026-12-02');
                INSERT INTO experiment_results
                    (experiment_id,video_id,true_class,prediction)
                VALUES ('EXP-LEGACY','legacy-video','REAL','LIVE');
                """
            )
            legacy_snapshot = connection.execute(
                """
                SELECT experiment_id, video_id, true_class, device_condition,
                       lighting_condition, prediction, liveness_score, confidence,
                       processing_time, timestamp, success, raw_result
                FROM experiment_results WHERE experiment_id = 'EXP-LEGACY'
                """
            ).fetchone()
            connection.commit()
            connection.close()

            runner = self.make_runner(db_path)
            legacy_rows_before = runner._connection.execute(
                'SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY id',
                ('EXP-LEGACY',),
            ).fetchall()
            review_table_exists = runner._connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='experiment_reviews'"
            ).fetchone()[0]
            columns = {
                row['name']
                for row in runner._connection.execute('PRAGMA table_info(experiments)')
            }
            result_columns = {
                row['name']
                for row in runner._connection.execute('PRAGMA table_info(experiment_results)')
            }

            legacy_rows_after = runner._connection.execute(
                'SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY id',
                ('EXP-LEGACY',),
            ).fetchall()
            self.assertEqual(len(legacy_rows_before), 1)
            self.assertEqual(legacy_rows_after, legacy_rows_before)
            self.assertEqual(review_table_exists, 1)
            self.assertIn('errors_json', columns)
            self.assertTrue({
                'detector_outcome',
                'policy_decision',
                'attack_outcome',
            }.issubset(result_columns))
            legacy_result = runner._connection.execute(
                'SELECT detector_outcome, policy_decision, attack_outcome '
                'FROM experiment_results WHERE experiment_id = ?',
                ('EXP-LEGACY',),
            ).fetchone()
            self.assertEqual(tuple(legacy_result), (None, None, None))
            migrated_snapshot = runner._connection.execute(
                """
                SELECT experiment_id, video_id, true_class, device_condition,
                       lighting_condition, prediction, liveness_score, confidence,
                       processing_time, timestamp, success, raw_result
                FROM experiment_results WHERE experiment_id = 'EXP-LEGACY'
                """
            ).fetchone()
            self.assertEqual(tuple(migrated_snapshot), tuple(legacy_snapshot))
            self.assertEqual(
                runner.get_experiment_validity('EXP-LEGACY')['review_status'],
                'invalid_integrity',
            )
            runner.close()

    def test_client_configuration_cannot_self_approve(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self.make_runner(Path(tmpdir) / 'experiments.db')
            with self.assertRaisesRegex(ValueError, 'cannot set review fields'):
                runner._validate_config({
                    'class': 'BOTH',
                    'device': 'mid',
                    'lighting': 'optimal',
                    'valid_for_analysis': True,
                })
            runner.close()


class ExperimentSelectionTests(unittest.TestCase):
    def make_runner(self, videos):
        class SelectionDatasetManager:
                def get_videos(self, class_filter=None):
                    if class_filter:
                        return [
                            video for video in videos
                            if video.get('class') == class_filter
                        ]
                    return list(videos)

        tempdir = tempfile.TemporaryDirectory()
        runner = ExperimentRunner(
                SelectionDatasetManager(),
                object(),
                FakeSimulator(),
                FakeSimulator(),
                FakeLivenessDetector(),
                db_path=str(Path(tempdir.name) / 'experiments.db'),
        )
        self.addCleanup(tempdir.cleanup)
        self.addCleanup(runner.close)
        return runner

    @staticmethod
    def sample_videos():
        videos = [
                {'video_id': f'real-{index}', 'path': f'real-{index}.mp4', 'class': 'REAL'}
                for index in range(12)
        ]
        for manipulation_type in ('Deepfakes', 'FaceSwap', 'NeuralTextures'):
                videos.extend(
                    {
                        'video_id': f'{manipulation_type}-{index}',
                        'path': f'{manipulation_type}-{index}.mp4',
                        'class': 'FAKE',
                        'manipulation_type': manipulation_type,
                    }
                    for index in range(12)
                )
        return videos

    def test_seeded_balanced_sample_is_repeatable_and_spreads_fake_types(self):
        runner = self.make_runner(self.sample_videos())
        config = {
                'class': 'BOTH',
                'dataset': 'research_dataset',
                'max_videos': 12,
                'random_seed': 31,
                'balance_mode': 'balanced',
                'manipulation_types': [],
        }
        first = runner.preview_selection(config)
        second = runner.preview_selection(config)
        self.assertEqual(first, second)
        self.assertEqual(first['total_selected'], 12)
        self.assertEqual(first['class_counts'], {'REAL': 6, 'FAKE': 6})
        counts = list(first['manipulation_type_counts'].values())
        self.assertEqual(len(counts), 3)
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_dataset_and_manipulation_filters_select_only_requested_fake_category(self):
        runner = self.make_runner(self.sample_videos())
        selection = runner.preview_selection({
                'class': 'BOTH',
                'dataset': 'ai_dataset',
                'max_videos': 5,
                'random_seed': 7,
                'balance_mode': 'balanced',
                'manipulation_types': ['FaceSwap'],
        })
        self.assertEqual(selection['class'], 'FAKE')
        self.assertEqual(selection['class_counts'], {'REAL': 0, 'FAKE': 5})
        self.assertEqual(selection['selected_manipulation_types'], ['FaceSwap'])
        self.assertEqual(selection['manipulation_type_counts'], {'FaceSwap': 5})

    def test_run_persists_exact_sample_configuration_before_worker_starts(self):
        runner = self.make_runner(self.sample_videos())
        config = {
                'class': 'BOTH',
                'dataset': 'research_dataset',
                'device': 'mid',
                'lighting': 'optimal',
                'detector_config_name': 'CHROM-strict',
                'max_videos': 8,
                'random_seed': 13,
                'balance_mode': 'balanced',
                'manipulation_types': ['Deepfakes', 'FaceSwap'],
        }
        with patch('src.experiments.runner.threading.Thread') as thread:
                runner.run_experiment('EXP-SELECTED-SAMPLE', config)
        thread.assert_called_once()
        stored_config = runner.experiments['EXP-SELECTED-SAMPLE']['config']
        self.assertEqual(len(stored_config['selected_video_ids']), 8)
        self.assertEqual(stored_config['class_counts'], {'REAL': 4, 'FAKE': 4})
        self.assertEqual(
                stored_config['selected_manipulation_types'],
                sorted(stored_config['manipulation_type_counts']),
        )
        persisted = runner._connection.execute(
                'SELECT config FROM experiments WHERE id = ?',
                ('EXP-SELECTED-SAMPLE',),
        ).fetchone()
        self.assertEqual(
                json.loads(persisted['config'])['selected_video_ids'],
                stored_config['selected_video_ids'],
        )
        persisted_config = json.loads(persisted['config'])
        self.assertEqual(persisted_config['detector_config_name'], 'CHROM-strict')
        self.assertEqual(
            persisted_config['detector_configuration']['parameters']['minimum_snr_db'],
            3.0,
        )
        self.assertEqual(
            len(persisted_config['detector_configuration']['sha256']),
            64,
        )
