import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2

from src.liveness.camera_devices import (
    enumerate_directshow_cameras,
    resolve_camera_name,
)


class CameraDeviceTests(unittest.TestCase):
    def test_enumeration_uses_directshow_and_returns_device_identity(self):
        device = SimpleNamespace(
            index=3,
            name='OBS Virtual Camera',
            path='obs-device-path',
            backend=cv2.CAP_DSHOW,
        )
        with patch(
            'src.liveness.camera_devices.enumerate_cameras',
            return_value=[device],
        ) as enumerate_mock:
            result = enumerate_directshow_cameras()

        enumerate_mock.assert_called_once_with(cv2.CAP_DSHOW)
        self.assertEqual(result[0]['device_index'], 3)
        self.assertEqual(result[0]['name'], 'OBS Virtual Camera')
        self.assertEqual(result[0]['backend'], 'DSHOW')
        self.assertEqual(result[0]['device_path'], 'obs-device-path')

    def test_name_resolution_is_case_insensitive_but_requires_one_exact_match(self):
        devices = [
            {'device_index': 1, 'name': 'OBS Virtual Camera', 'backend': 'DSHOW'},
            {'device_index': 2, 'name': 'USB Camera', 'backend': 'DSHOW'},
        ]

        resolved = resolve_camera_name(' obs virtual camera ', devices)

        self.assertEqual(resolved['device_index'], 1)

    def test_name_resolution_rejects_missing_or_ambiguous_names(self):
        with self.assertRaisesRegex(ValueError, 'No DirectShow camera'):
            resolve_camera_name('OBS Virtual Camera', [])

        duplicate_devices = [
            {'device_index': 1, 'name': 'OBS Virtual Camera'},
            {'device_index': 2, 'name': 'OBS Virtual Camera'},
        ]
        with self.assertRaisesRegex(ValueError, 'Multiple DirectShow cameras'):
            resolve_camera_name('OBS Virtual Camera', duplicate_devices)


if __name__ == '__main__':
    unittest.main()
