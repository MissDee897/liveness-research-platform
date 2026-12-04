import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


class PhaseSevenSafeDefaultsTests(unittest.TestCase):
    def test_host_cors_logs_and_server_side_video_search_pagination(self):
        backend_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            environment = os.environ.copy()
            environment.pop('HOST', None)
            environment.pop('FRONTEND_ORIGIN', None)
            environment.update({
                'DATA_PATH': str(temp_root / 'data'),
                'EXPERIMENT_DB_PATH': str(temp_root / 'experiments.db'),
                'LIVE_CAMERA_TEST_DB_PATH': str(temp_root / 'live_camera_tests.db'),
                'FACEFORENSICS_ROOT': str(temp_root / 'dataset'),
            })
            script = textwrap.dedent(
                """
                from unittest.mock import patch
                import app as app_module

                assert app_module.HOST == '127.0.0.1'
                assert app_module.CORS_ORIGIN == 'http://localhost:3000'
                client = app_module.app.test_client()

                allowed = client.options(
                    '/api/health',
                    headers={
                        'Origin': 'http://localhost:3000',
                        'Access-Control-Request-Method': 'GET',
                    },
                )
                assert allowed.headers.get('Access-Control-Allow-Origin') == 'http://localhost:3000'
                denied = client.options(
                    '/api/health',
                    headers={
                        'Origin': 'http://evil.example',
                        'Access-Control-Request-Method': 'GET',
                    },
                )
                assert denied.headers.get('Access-Control-Allow-Origin') is None

                added = client.post('/api/logs', json={
                    'message': 'reviewed a test entry',
                    'experiment_id': 'EXP-LOG-1',
                })
                assert added.status_code == 200, added.data
                assert added.get_json()['data']['message'] == 'reviewed a test entry'
                fetched = client.get('/api/logs?experiment_id=EXP-LOG-1')
                assert fetched.status_code == 200, fetched.data
                assert len(fetched.get_json()['data']) == 1
                assert fetched.get_json()['data'][0]['experiment_id'] == 'EXP-LOG-1'

                videos = [
                    {'video_id': 'v-1', 'filename': 'alpha.mp4', 'class': 'REAL'},
                    {'video_id': 'v-2', 'filename': 'FaceSwap_01.mp4', 'class': 'FAKE'},
                    {'video_id': 'v-3', 'filename': 'FaceSwap_02.mp4', 'class': 'FAKE'},
                    {'video_id': 'v-4', 'filename': 'beta.mp4', 'class': 'REAL'},
                ]
                with patch.object(app_module.dataset_manager, 'get_videos', return_value=videos):
                    page_one = client.get(
                        '/api/dataset/videos?search=faceswap&page=1&per_page=1'
                    )
                    page_two = client.get(
                        '/api/dataset/videos?search=faceswap&page=2&per_page=1'
                    )
                    invalid_page = client.get('/api/dataset/videos?page=0')

                first_data = page_one.get_json()['data']
                second_data = page_two.get_json()['data']
                assert first_data['total'] == 2
                assert first_data['total_pages'] == 2
                assert first_data['videos'][0]['video_id'] == 'v-2'
                assert second_data['videos'][0]['video_id'] == 'v-3'
                assert invalid_page.status_code == 400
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
