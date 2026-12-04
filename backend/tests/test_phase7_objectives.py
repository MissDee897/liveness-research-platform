import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from src.objectives import make_objective_card, objective_status


class PhaseSevenObjectiveTests(unittest.TestCase):
    def test_objective_status_logic_and_empty_card_have_no_placeholder_metrics(self):
        self.assertEqual(objective_status(False, False), 'No valid approved data')
        self.assertEqual(objective_status(True, False), 'Partial')
        self.assertEqual(objective_status(True, True), 'Evidence available')

        card = make_objective_card(1, [], {'count': 0}, complete=False)
        self.assertEqual(card['status'], 'No valid approved data')
        self.assertEqual(card['empty_message'], 'no evidence yet')
        self.assertEqual(card['supported_sources'], [])
        self.assertIsNone(card['metrics'])

    def test_objectives_api_uses_approved_results_and_reads_live_db_without_writes(self):
        backend_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            live_db = temp_root / 'live_camera_tests.db'
            connection = sqlite3.connect(live_db)
            connection.execute(
                """
                CREATE TABLE live_camera_tests (
                    test_id TEXT PRIMARY KEY,
                    dataset_video_id TEXT,
                    dataset_video_class TEXT,
                    capture_mode TEXT,
                    status TEXT,
                    injection_detector_outcome TEXT,
                    attack_outcome TEXT,
                    source_verification_json TEXT,
                    error_code TEXT,
                    started_at TEXT
                )
                """
            )
            connection.execute(
                """
                INSERT INTO live_camera_tests VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    'LIVE-1',
                    'video-fake',
                    'FAKE',
                    'virtual_camera_injection',
                    'completed',
                    'LIVE',
                    'BYPASS',
                    json.dumps({'matches_known_virtual_camera': True}),
                    None,
                    '2026-12-03T00:00:00Z',
                ),
            )
            connection.commit()
            connection.close()
            before = hashlib.sha256(live_db.read_bytes()).hexdigest()

            environment = os.environ.copy()
            environment.update({
                'DATA_PATH': str(temp_root / 'data'),
                'EXPERIMENT_DB_PATH': str(temp_root / 'experiments.db'),
                'LIVE_CAMERA_TEST_DB_PATH': str(live_db),
                'FACEFORENSICS_ROOT': str(temp_root / 'dataset'),
            })
            script = textwrap.dedent(
                """
                import json
                import app as app_module

                approved_results = [
                    {
                        'video_id': 'real-1',
                        'true_class': 'REAL',
                        'detector_outcome': 'LIVE',
                        'heart_rate_bpm': 70.0,
                        'snr': 0.3,
                        'signal_quality': 0.7,
                        'physiological_consistency': 0.8,
                    },
                    {
                        'video_id': 'fake-1',
                        'true_class': 'FAKE',
                        'detector_outcome': 'LIVE',
                        'heart_rate_bpm': 95.0,
                        'snr': 0.2,
                        'signal_quality': 0.4,
                        'physiological_consistency': 0.3,
                    },
                ]

                class Runner:
                    experiments = {
                        'EXP-APPROVED': {
                            'id': 'EXP-APPROVED',
                            'config': {'device': 'mid', 'lighting': 'normal'},
                        },
                        'EXP-UNAPPROVED': {
                            'id': 'EXP-UNAPPROVED',
                            'config': {'device': 'high', 'lighting': 'bright'},
                        },
                    }

                    def get_valid_results(self, experiment_id):
                        if experiment_id == 'EXP-APPROVED':
                            return {'valid': True, 'results': approved_results}
                        return {
                            'valid': False,
                            'reason': 'This experiment requires explicit review.',
                            'results': [],
                        }

                    def get_status(self, experiment_id):
                        return {
                            'id': experiment_id,
                            'review_status': 'approved',
                            'config': {'device': 'mid', 'lighting': 'normal'},
                        }

                    def get_experiment_batches(self):
                        return []

                app_module.experiment_runner = Runner()
                app_module.analyze_approved_evidence = lambda runner, **kwargs: {
                    'assumptions': {'virtual_camera_detection_rate': 0.8},
                    'conditions': [{'condition_id': kwargs.get('experiment_id', 'batch')}],
                }
                response = app_module.app.test_client().get('/api/objectives/evidence')
                assert response.status_code == 200, response.data
                payload = response.get_json()['data']
                objectives = {item['id']: item for item in payload['objectives']}
                assert objectives[1]['status'] == 'Evidence available'
                assert objectives[1]['metrics']['live_camera_records']['record_count'] == 1
                assert objectives[1]['metrics']['live_camera_records']['name_match_count'] == 1
                assert 'not proof of provenance' in objectives[1]['metrics'][
                    'live_camera_records'
                ]['source_check_label']
                assert objectives[2]['status'] == 'No valid approved data'
                assert objectives[2]['metrics'] is None
                assert objectives[3]['status'] == 'Evidence available'
                assert objectives[4]['status'] == 'Evidence available'
                assert all(
                    source['id'] != 'EXP-UNAPPROVED'
                    for objective in objectives.values()
                    for source in objective['supported_sources']
                )
                """
            )
            result = subprocess.run(
                [sys.executable, '-c', script],
                cwd=str(backend_dir),
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            after = hashlib.sha256(live_db.read_bytes()).hexdigest()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(before, after)

    def test_empty_objectives_api_says_no_evidence_yet_without_counts(self):
        backend_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            environment = os.environ.copy()
            environment.update({
                'DATA_PATH': str(temp_root / 'data'),
                'EXPERIMENT_DB_PATH': str(temp_root / 'experiments.db'),
                'LIVE_CAMERA_TEST_DB_PATH': str(temp_root / 'missing-live.db'),
                'FACEFORENSICS_ROOT': str(temp_root / 'dataset'),
            })
            script = textwrap.dedent(
                """
                import app as app_module

                class Runner:
                    experiments = {}

                    def get_experiment_batches(self):
                        return []

                app_module.experiment_runner = Runner()
                response = app_module.app.test_client().get('/api/objectives/evidence')
                assert response.status_code == 200
                data = response.get_json()['data']
                assert data['has_evidence'] is False
                for objective in data['objectives']:
                    assert objective['status'] == 'No valid approved data'
                    assert objective['empty_message'] == 'no evidence yet'
                    assert objective['metrics'] is None
                    assert objective['supported_sources'] == []
                """
            )
            result = subprocess.run(
                [sys.executable, '-c', script],
                cwd=str(backend_dir),
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_legacy_live_camera_schema_returns_warning_without_writing_database(self):
        backend_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            live_db = temp_root / 'live_camera_tests.db'
            connection = sqlite3.connect(live_db)
            connection.execute(
                """
                CREATE TABLE live_camera_tests (
                    test_id TEXT PRIMARY KEY,
                    status TEXT,
                    error TEXT,
                    result_json TEXT
                )
                """
            )
            connection.executemany(
                'INSERT INTO live_camera_tests (test_id, status) VALUES (?, ?)',
                [('LEGACY-1', 'completed'), ('LEGACY-2', 'completed')],
            )
            connection.commit()
            connection.close()
            before = hashlib.sha256(live_db.read_bytes()).hexdigest()

            environment = os.environ.copy()
            environment.update({
                'DATA_PATH': str(temp_root / 'data'),
                'EXPERIMENT_DB_PATH': str(temp_root / 'experiments.db'),
                'LIVE_CAMERA_TEST_DB_PATH': str(live_db),
                'FACEFORENSICS_ROOT': str(temp_root / 'dataset'),
            })
            script = textwrap.dedent(
                """
                import app as app_module

                class Runner:
                    experiments = {}

                    def get_experiment_batches(self):
                        return []

                app_module.experiment_runner = Runner()
                response = app_module.app.test_client().get('/api/objectives/evidence')
                assert response.status_code == 200, response.data
                data = response.get_json()['data']
                assert data['has_evidence'] is False
                assert len(data['warnings']) == 1
                assert '2 legacy live-camera record(s) were excluded' in data['warnings'][0]
                objective_one = next(item for item in data['objectives'] if item['id'] == 1)
                assert objective_one['status'] == 'No valid approved data'
                assert objective_one['empty_message'] == 'no evidence yet'
                assert objective_one['metrics'] is None
                """
            )
            result = subprocess.run(
                [sys.executable, '-c', script],
                cwd=str(backend_dir),
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            after = hashlib.sha256(live_db.read_bytes()).hexdigest()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
