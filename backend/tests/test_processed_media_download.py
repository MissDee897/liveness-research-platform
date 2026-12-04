import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


class ProcessedMediaDownloadTests(unittest.TestCase):
    def test_download_query_returns_attachment_without_changing_preview_default(self):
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
                import sys
                from pathlib import Path

                import app

                processed_dir = Path(sys.argv[1]) / 'processed'
                processed_dir.mkdir(parents=True)
                payload = b'synthetic processed video payload'
                (processed_dir / 'preview-test.mp4').write_bytes(payload)
                app.PROCESSED_DIR = processed_dir

                client = app.app.test_client()
                path = '/api/video/processed/preview-test.mp4'
                preview = client.get(path)
                assert preview.status_code == 200
                assert preview.mimetype == 'video/mp4'
                assert not preview.headers.get('Content-Disposition', '').lower().startswith('attachment')
                assert preview.data == payload

                download = client.get(path + '?download=1')
                assert download.status_code == 200
                assert download.mimetype == 'video/mp4'
                disposition = download.headers.get('Content-Disposition', '')
                assert disposition.lower().startswith('attachment')
                assert 'preview-test.mp4' in disposition
                assert download.data == payload
                """
            )
            result = subprocess.run(
                [
                    sys.executable,
                    '-c',
                    script,
                    str(temp_root),
                ],
                cwd=str(backend_dir),
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
