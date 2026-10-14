import unittest
from pathlib import Path
import tempfile

import cv2
import numpy as np

from app import PROCESSED_DIR, app


class LightingEndpointTests(unittest.TestCase):
    def test_process_saves_and_serves_processed_mp4(self):
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROCESSED_DIR) as temp_dir:
            source = Path(temp_dir) / 'lighting-source.mp4'
            writer = cv2.VideoWriter(
                str(source),
                cv2.VideoWriter_fourcc(*'mp4v'),
                10,
                (64, 48),
            )
            self.assertTrue(writer.isOpened())
            for value in (40, 90, 140):
                writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
            writer.release()

            client = app.test_client()
            response = client.post('/api/simulate/lighting', json={
                'video_path': str(source),
                'lighting_condition': 'moderate',
            })
            payload = response.get_json()
            self.assertEqual(response.status_code, 200)
            self.assertTrue(payload['success'])
            self.assertEqual(payload['frames_processed'], 3)
            self.assertGreater(payload['processing_time'], 0)

            processed_path = PROCESSED_DIR / payload['processed_video_url'].rsplit('/', 1)[-1]
            try:
                self.assertTrue(processed_path.is_file())
                self.assertGreater(processed_path.stat().st_size, 0)
                self.assertTrue(processed_path.name.startswith('lighting_moderate_'))
                capture = cv2.VideoCapture(str(processed_path))
                codec = int(capture.get(cv2.CAP_PROP_FOURCC))
                capture.release()
                self.assertEqual(bytes((codec >> (8 * index)) & 0xFF for index in range(4)), b'h264')

                media_response = client.get(
                    payload['processed_video_url'],
                    headers={'Range': 'bytes=0-15'},
                )
                self.assertEqual(media_response.status_code, 206)
                self.assertEqual(media_response.mimetype, 'video/mp4')
                self.assertEqual(len(media_response.data), 16)
                media_response.close()
            finally:
                processed_path.unlink(missing_ok=True)


if __name__ == '__main__':
    unittest.main()
