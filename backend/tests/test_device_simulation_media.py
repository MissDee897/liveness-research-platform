import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from app import app


class DeviceSimulationMediaTests(unittest.TestCase):
    def test_device_output_is_h264_and_served_from_processed_subdirectory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'device-source.mp4'
            writer = cv2.VideoWriter(
                str(source),
                cv2.VideoWriter_fourcc(*'mp4v'),
                10,
                (160, 120),
            )
            self.assertTrue(writer.isOpened())
            for value in (40, 90, 140, 180):
                writer.write(np.full((120, 160, 3), value, dtype=np.uint8))
            writer.release()

            client = app.test_client()
            response = client.post('/api/device/process', json={
                'video_path': str(source),
                'profile': 'high',
            })
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()['data']
            processed_path = Path(payload['processed_path'])
            try:
                self.assertTrue(processed_path.is_file())
                self.assertGreater(processed_path.stat().st_size, 0)

                capture = cv2.VideoCapture(str(processed_path))
                codec = int(capture.get(cv2.CAP_PROP_FOURCC))
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                decoded = capture.read()[0]
                capture.release()
                self.assertEqual(bytes((codec >> (8 * index)) & 0xFF for index in range(4)), b'h264')
                self.assertGreater(frame_count, 0)
                self.assertTrue(decoded)

                media_path = urlsplit(payload['processed_url']).path
                media_response = client.get(media_path, headers={'Range': 'bytes=0-15'})
                self.assertEqual(media_response.status_code, 206)
                self.assertEqual(media_response.mimetype, 'video/mp4')
                self.assertEqual(len(media_response.data), 16)
                media_response.close()
            finally:
                processed_path.unlink(missing_ok=True)


if __name__ == '__main__':
    unittest.main()
