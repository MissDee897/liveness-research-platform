import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from flask import Flask

from src.liveness.live_camera_api import create_live_camera_test_blueprint
from src.liveness.live_camera_test import LiveCameraTestService


class FakeCapture:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        return False, None

    def release(self):
        self.released = True


class ImmediateDetector:
    def detect_capture(self, capture, config, stop_event, max_duration_seconds):
        return {
            'success': False,
            'predicted_class': 'INCONCLUSIVE',
            'frames_processed': 0,
            'frames_detected': 0,
            'failed_reads': 1,
            'capture_termination': 'read_failure',
            'error': 'Camera read failed before the requested capture limit.',
        }


class BlockingDetector:
    def __init__(self):
        self.started = Event()

    def detect_capture(self, capture, config, stop_event, max_duration_seconds):
        self.started.set()
        stop_event.wait(2)
        return {
            'success': False,
            'predicted_class': 'INCONCLUSIVE',
            'frames_processed': 0,
            'frames_detected': 0,
            'failed_reads': 0,
            'capture_termination': 'stop_requested',
            'error': 'Capture stopped before any frames were received.',
        }


class LiveCameraApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / 'live_camera_tests.db'
        self.service = LiveCameraTestService(
            ImmediateDetector(),
            db_path=self.db_path,
            experiment_db_path=Path(self.temp_dir.name) / 'experiments.db',
            capture_factory=lambda _index: FakeCapture(),
            device_enumerator=lambda: [{
                'device_index': 1,
                'name': 'OBS Virtual Camera',
                'backend': 'DSHOW',
                'device_path': 'test-device-path',
            }],
            dataset_video_lookup=lambda video_id: {
                'video_id': video_id,
                'class': 'FAKE',
            },
        )
        self.app = Flask(__name__)
        self.app.register_blueprint(create_live_camera_test_blueprint(self.service))
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def wait_for_status(self, test_id, expected_status, service=None, client=None):
        service = service or self.service
        client = client or self.client
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            response = client.get(f'/api/live-camera-tests/{test_id}')
            record = response.get_json()['data']
            if record['status'] == expected_status:
                service._sessions[test_id]['thread'].join(timeout=1)
                return record
            time.sleep(0.01)
        self.fail(f'Live-camera test did not reach status {expected_status}')

    def test_start_validation_rejects_missing_json_and_invalid_values(self):
        missing = self.client.post('/api/live-camera-tests')
        invalid = self.client.post(
            '/api/live-camera-tests',
            json={'device_index': -1},
        )

        self.assertEqual(missing.status_code, 400)
        self.assertIn('JSON object', missing.get_json()['error'])
        self.assertEqual(invalid.status_code, 400)
        self.assertIn('non-negative integer', invalid.get_json()['error'])

    def test_start_returns_accepted_and_test_record(self):
        response = self.client.post(
            '/api/live-camera-tests',
            json={'device_index': 1, 'duration_seconds': 2, 'max_frames': 30},
        )

        self.assertEqual(response.status_code, 202)
        self.assertTrue(response.get_json()['success'])
        self.assertTrue(response.get_json()['data']['test_id'].startswith('LCT-'))
        self.wait_for_status(response.get_json()['data']['test_id'], 'failed')

    def test_device_list_and_friendly_name_selection(self):
        devices = self.client.get('/api/live-camera-devices')
        started = self.client.post(
            '/api/live-camera-tests',
            json={'device_name': 'OBS Virtual Camera', 'duration_seconds': 2, 'max_frames': 30},
        )

        self.assertEqual(devices.status_code, 200)
        self.assertEqual(devices.get_json()['data'][0]['name'], 'OBS Virtual Camera')
        self.assertEqual(started.status_code, 202)
        record = self.wait_for_status(started.get_json()['data']['test_id'], 'failed')
        self.assertEqual(record['device_index'], 1)
        self.assertEqual(record['device_name'], 'OBS Virtual Camera')
        self.assertEqual(record['backend'], 'DSHOW')

    def test_virtual_camera_request_persists_dataset_and_detector_configuration(self):
        response = self.client.post(
            '/api/live-camera-tests',
            json={
                'capture_mode': 'virtual_camera_injection',
                'device_name': 'OBS Virtual Camera',
                'dataset_video_id': 'fake-api-video',
                'attack_type': 'ai_generated_injection',
                'detector_config_name': 'CHROM-lenient',
                'duration_seconds': 2,
                'max_frames': 30,
            },
        )
        test_id = response.get_json()['data']['test_id']
        record = self.wait_for_status(test_id, 'failed')

        self.assertEqual(response.status_code, 202)
        self.assertEqual(record['capture_mode'], 'virtual_camera_injection')
        self.assertEqual(record['dataset_video_id'], 'fake-api-video')
        self.assertEqual(record['device_name'], 'OBS Virtual Camera')
        self.assertEqual(record['detector_configuration_name'], 'CHROM-lenient')
        self.assertEqual(len(record['detector_configuration_hash']), 64)
        self.assertEqual(record['detector_outcome'], 'ERROR')
        self.assertEqual(record['attack_outcome'], 'ERROR')
        self.assertEqual(record['error_code'], 'CAPTURE_ERROR')

    def test_friendly_name_selection_rejects_mismatched_index(self):
        response = self.client.post(
            '/api/live-camera-tests',
            json={
                'device_index': 0,
                'device_name': 'OBS Virtual Camera',
                'duration_seconds': 2,
                'max_frames': 30,
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn('does not match', response.get_json()['error'])

    def test_production_capture_rejects_numeric_only_selection(self):
        process_factory = Mock()
        service = LiveCameraTestService(
            ImmediateDetector(),
            db_path=self.db_path,
            experiment_db_path=Path(self.temp_dir.name) / 'experiments.db',
            device_enumerator=lambda: [{
                'device_index': 1,
                'name': 'OBS Virtual Camera',
                'backend': 'DSHOW',
            }],
            process_factory=process_factory,
        )
        app = Flask(__name__)
        app.register_blueprint(create_live_camera_test_blueprint(service))

        response = app.test_client().post(
            '/api/live-camera-tests',
            json={'device_index': 1, 'duration_seconds': 2, 'max_frames': 30},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn('device_name is required', response.get_json()['error'])
        process_factory.assert_not_called()

    def test_status_returns_record_and_not_found(self):
        started = self.client.post(
            '/api/live-camera-tests',
            json={'device_index': 0, 'duration_seconds': 2, 'max_frames': 30},
        )
        test_id = started.get_json()['data']['test_id']
        record = self.wait_for_status(test_id, 'failed')

        self.assertEqual(self.client.get(f'/api/live-camera-tests/{test_id}').status_code, 200)
        self.assertEqual(record['capture_termination'], 'read_failure')
        self.assertEqual(self.client.get('/api/live-camera-tests/missing').status_code, 404)

    def test_concurrent_start_is_rejected_and_stop_is_acknowledged(self):
        detector = BlockingDetector()
        capture = FakeCapture()
        service = LiveCameraTestService(
            detector,
            db_path=self.db_path,
            experiment_db_path=Path(self.temp_dir.name) / 'experiments.db',
            capture_factory=lambda _index: capture,
        )
        app = Flask(__name__)
        app.register_blueprint(create_live_camera_test_blueprint(service))
        client = app.test_client()

        first = client.post(
            '/api/live-camera-tests',
            json={'device_index': 0, 'duration_seconds': 2, 'max_frames': 30},
        )
        test_id = first.get_json()['data']['test_id']
        self.assertTrue(detector.started.wait(1))

        second = client.post(
            '/api/live-camera-tests',
            json={'device_index': 1, 'duration_seconds': 2, 'max_frames': 30},
        )
        stopped = client.post(f'/api/live-camera-tests/{test_id}/stop')
        record = self.wait_for_status(test_id, 'stopped', service=service, client=client)

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 409)
        self.assertEqual(stopped.status_code, 202)
        self.assertTrue(stopped.get_json()['data']['stop_requested'])
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertTrue(capture.released)

    def test_capture_failure_is_visible_from_status_endpoint(self):
        service = LiveCameraTestService(
            ImmediateDetector(),
            db_path=self.db_path,
            experiment_db_path=Path(self.temp_dir.name) / 'experiments.db',
            capture_factory=lambda _index: (_ for _ in ()).throw(RuntimeError('camera open failed')),
        )
        app = Flask(__name__)
        app.register_blueprint(create_live_camera_test_blueprint(service))
        client = app.test_client()

        started = client.post(
            '/api/live-camera-tests',
            json={'device_index': 0, 'duration_seconds': 2, 'max_frames': 30},
        )
        record = self.wait_for_status(
            started.get_json()['data']['test_id'],
            'failed',
            service=service,
            client=client,
        )

        self.assertEqual(started.status_code, 202)
        self.assertIn('camera open failed', record['error'])
        self.assertEqual(record['capture_termination'], 'camera_open_failed')

    def test_persistence_failure_returns_json_server_error(self):
        with patch.object(
            self.service,
            '_save',
            side_effect=sqlite3.OperationalError('temporary database failure'),
        ):
            response = self.client.post(
                '/api/live-camera-tests',
                json={'device_index': 0, 'duration_seconds': 2, 'max_frames': 30},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json()['error'], 'Could not start live-camera test.')

    def test_application_rejects_shared_database_configuration_before_initialization(self):
        shared_db = Path(self.temp_dir.name) / 'shared.db'
        environment = os.environ.copy()
        environment.update({
            'DATA_PATH': str(Path(self.temp_dir.name) / 'data'),
            'EXPERIMENT_DB_PATH': str(shared_db),
            'LIVE_CAMERA_TEST_DB_PATH': str(shared_db.parent / '.' / shared_db.name),
        })
        backend_dir = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [sys.executable, '-c', 'import app'],
            cwd=str(backend_dir),
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn('must use separate database files', result.stderr)
        self.assertFalse(shared_db.exists())

    def test_application_registers_all_live_camera_routes(self):
        environment = os.environ.copy()
        environment.update({
            'DATA_PATH': str(Path(self.temp_dir.name) / 'data'),
            'EXPERIMENT_DB_PATH': str(Path(self.temp_dir.name) / 'experiments.db'),
            'LIVE_CAMERA_TEST_DB_PATH': str(Path(self.temp_dir.name) / 'live_camera_tests.db'),
        })
        backend_dir = Path(__file__).resolve().parents[1]
        script = (
            'import app; '
            'print("\\n".join(sorted(rule.rule for rule in app.app.url_map.iter_rules() '
            '            if rule.rule.startswith("/api/live-camera-"))))'
        )
        result = subprocess.run(
            [sys.executable, '-c', script],
            cwd=str(backend_dir),
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        registered_routes = {
            line for line in result.stdout.splitlines()
            if line.startswith('/api/live-camera-')
        }

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(registered_routes, {
            '/api/live-camera-devices',
            '/api/live-camera-tests',
            '/api/live-camera-tests/<test_id>',
            '/api/live-camera-tests/<test_id>/stop',
        })

    def test_all_live_camera_routes_reject_non_loopback_clients(self):
        devices = self.client.get(
            '/api/live-camera-devices',
            environ_overrides={'REMOTE_ADDR': '192.0.2.10'},
        )
        start = self.client.post(
            '/api/live-camera-tests',
            json={'device_index': 0},
            environ_overrides={'REMOTE_ADDR': '192.0.2.10'},
        )
        status = self.client.get(
            '/api/live-camera-tests/test-id',
            environ_overrides={'REMOTE_ADDR': '192.0.2.10'},
        )
        stop = self.client.post(
            '/api/live-camera-tests/test-id/stop',
            environ_overrides={'REMOTE_ADDR': '192.0.2.10'},
        )

        self.assertEqual(
            [devices.status_code, start.status_code, status.status_code, stop.status_code],
            [403, 403, 403, 403],
        )
        self.assertIn('loopback', start.get_json()['error'])

    def test_remote_origin_and_forwarded_loopback_requests_are_rejected(self):
        remote_origin = self.client.post(
            '/api/live-camera-tests',
            json={'device_index': 0},
            headers={'Origin': 'https://remote.example'},
            environ_overrides={'REMOTE_ADDR': '127.0.0.1'},
        )
        forwarded = self.client.post(
            '/api/live-camera-tests',
            json={'device_index': 0},
            headers={'X-Forwarded-For': '192.0.2.10'},
            environ_overrides={'REMOTE_ADDR': '127.0.0.1'},
        )

        self.assertEqual(remote_origin.status_code, 403)
        self.assertEqual(forwarded.status_code, 403)

    def test_ipv4_and_ipv6_loopback_clients_are_permitted(self):
        service = Mock()
        service.start_test.return_value = {'test_id': 'LCT-LOCAL'}
        service.get_test.return_value = {'test_id': 'LCT-LOCAL'}
        service.stop_test.return_value = {'test_id': 'LCT-LOCAL'}
        app = Flask(__name__)
        app.register_blueprint(create_live_camera_test_blueprint(service))
        client = app.test_client()

        for address in ('127.0.0.1', '::1'):
            with self.subTest(address=address):
                response = client.post(
                    '/api/live-camera-tests',
                    json={'device_index': 0},
                    headers={'Origin': 'http://localhost:3000'},
                    environ_overrides={'REMOTE_ADDR': address},
                )
                self.assertEqual(response.status_code, 202)

        service.start_test.assert_called()
