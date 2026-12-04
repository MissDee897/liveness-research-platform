import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


class PhaseSevenExportTests(unittest.TestCase):
    def test_exports_require_approval_and_preserve_metadata_and_nulls(self):
        backend_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            environment = os.environ.copy()
            environment.update({
                'DATA_PATH': str(temp_root / 'data'),
                'EXPERIMENT_DB_PATH': str(temp_root / 'experiments.db'),
                'LIVE_CAMERA_TEST_DB_PATH': str(temp_root / 'live_camera_tests.db'),
                'FACEFORENSICS_ROOT': str(temp_root / 'dataset'),
            })
            script = textwrap.dedent(
                """
                import csv
                import io
                import json
                from unittest.mock import patch

                import app as app_module

                config = {
                    'random_seed': 31,
                    'selection': {'selected_video_ids': ['video-fake-1']},
                    'detector_configuration': {
                        'name': 'CHROM-default',
                        'parameters': {'snr_min': 0.1},
                        'hash': 'configuration-hash',
                    },
                    'device': 'mid',
                    'lighting': 'dim',
                }
                result = {
                    'experiment_id': 'EXP-APPROVED',
                    'video_id': 'video-fake-1',
                    'true_class': 'FAKE',
                    'manipulation_type': 'FaceSwap',
                    'detector_outcome': 'INCONCLUSIVE',
                    'policy_decision': 'fail-closed',
                    'attack_outcome': 'INCONCLUSIVE',
                    'heart_rate_bpm': None,
                    'snr': 0.25,
                    'signal_quality': None,
                    'physiological_consistency': 0.5,
                    'signal_length': 40,
                    'face_detection_rate': None,
                    'bvp_present': None,
                    'device_result': {'parameters': {'fps': 15}},
                    'lighting_result': {'parameters': {'brightness': 0.8}},
                }

                class Runner:
                    experiments = {'EXP-APPROVED': {'id': 'EXP-APPROVED', 'config': config}}

                    def get_valid_results(self, experiment_id):
                        if experiment_id != 'EXP-APPROVED':
                            return {
                                'valid': False,
                                'reason': 'This experiment requires explicit review.',
                                'review_status': 'review_required',
                            }
                        return {'valid': True, 'results': [result]}

                    def get_status(self, experiment_id):
                        return {
                            'id': experiment_id,
                            'review_status': 'approved',
                            'config': config,
                        }

                    def get_valid_experiment_batch(self, batch_id):
                        return {
                            'valid': False,
                            'reason': 'Pooled analysis blocked; unapproved children: EXP-CHILD.',
                            'missing_children': [],
                            'unapproved_children': [{'experiment_id': 'EXP-CHILD'}],
                            'invalid_children': [],
                        }

                app_module.experiment_runner = Runner()
                client = app_module.app.test_client()

                refused = client.get('/api/export/experiments/EXP-UNAPPROVED/csv')
                assert refused.status_code == 409
                assert refused.get_json()['error'] == 'This experiment requires explicit review.'
                refused_batch = client.get('/api/export/batches/BATCH-UNAPPROVED/json')
                assert refused_batch.status_code == 409
                assert 'unapproved children' in refused_batch.get_json()['error']

                json_response = client.get('/api/export/experiments/EXP-APPROVED/json')
                assert json_response.status_code == 200
                payload = json.loads(json_response.data)
                metadata = payload['metadata']
                assert metadata['experiment_id'] == 'EXP-APPROVED'
                assert metadata['random_seed'] == 31
                assert metadata['selected_video_ids'] == ['video-fake-1']
                assert metadata['detector_configuration']['hash'] == 'configuration-hash'
                assert metadata['library_versions']['Python']
                assert metadata['library_versions']['OpenCV']
                assert metadata['library_versions']['NumPy']
                assert metadata['library_versions']['SciPy']
                assert metadata['git']['commit_hash']
                assert isinstance(metadata['git']['worktree_dirty'], bool)
                assert metadata['export_timestamp']
                assert metadata['research_note'] == (
                    'A missing or weak signal is not proof of synthetic origin.'
                )
                row = payload['rows'][0]
                assert row['heart_rate_bpm'] is None
                assert row['quality'] is None
                assert row['face_detection_rate'] is None
                assert row['bvp_present'] is None
                assert row['effective_device_parameters'] == {'fps': 15}
                assert payload['statistics']['experiment']['exclusion_counts'][
                    'null_measurements'
                ]['heart_rate_bpm'] == 1

                csv_response = client.get('/api/export/experiments/EXP-APPROVED/csv')
                assert csv_response.status_code == 200
                csv_rows = list(csv.DictReader(io.StringIO(csv_response.data.decode('utf-8'))))
                video_row = next(item for item in csv_rows if item['record_type'] == 'video')
                assert video_row['heart_rate_bpm'] == ''
                assert video_row['quality'] == ''
                assert video_row['bvp_present'] == ''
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


if __name__ == '__main__':
    unittest.main()
