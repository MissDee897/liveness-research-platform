import io
import json
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2

from src.liveness.live_camera_test import LiveCameraTestService
from src.liveness.live_camera_worker import run as run_camera_worker


class FakeCapture:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self):
        self.config = None

    def detect_capture(self, capture, config, stop_event, max_duration_seconds):
        self.called = True
        self.config = dict(config)
        return {
            'success': False,
            'predicted_class': 'INCONCLUSIVE',
            'is_live': False,
            'frames_processed': 0,
            'frames_detected': 0,
            'failed_reads': 0,
            'capture_termination': 'insufficient_frames',
            'error': 'Insufficient frames for rPPG processing',
        }


class LiveCameraWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / 'live_camera_tests.db'

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_script_process_factory(self, script, command_capture=None):
        def create_process(command, **kwargs):
            if command_capture is not None:
                command_capture['command'] = command
                command_capture['cwd'] = kwargs.get('cwd')
            process = subprocess.Popen(
                [sys.executable, '-c', textwrap.dedent(script)],
                **kwargs,
            )
            if command_capture is not None:
                command_capture['process'] = process
            return process
        return create_process

    def make_service(self, process_factory, device_index=0):
        return LiveCameraTestService(
            detector=None,
            db_path=self.db_path,
            experiment_db_path=Path(self.temp_dir.name) / 'experiments.db',
            process_factory=process_factory,
            device_enumerator=lambda: [{
                'device_index': device_index,
                'name': 'OBS Virtual Camera',
                'backend': 'DSHOW',
                'device_path': 'test-device-path',
            }],
            dataset_video_lookup=lambda video_id: {
                'video_id': video_id,
                'class': 'FAKE',
            },
        )

    @staticmethod
    def wait_for_finish(service, test_id, timeout=4):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = service.get_test(test_id)
            if record and record['status'] != 'running':
                service._sessions[test_id]['thread'].join(timeout=1)
                return record
            time.sleep(0.01)
        raise AssertionError('Isolated camera worker did not finish in time')

    def test_worker_selects_directshow_and_releases_capture(self):
        capture = FakeCapture()
        detector = FakeDetector()
        output = io.StringIO()
        with patch('src.liveness.live_camera_worker.cv2.VideoCapture', return_value=capture) as open_camera, \
                patch('src.liveness.live_camera_worker.RPPGLivenessDetector', return_value=detector), \
                patch('src.liveness.live_camera_worker.sys.stdin', io.StringIO('')), \
                patch('builtins.print') as print_mock:
            status = run_camera_worker(
                device_index=7,
                duration_seconds=2,
                max_frames=30,
                detector_config_name='CHROM-lenient',
            )

        open_camera.assert_called_once_with(7, cv2.CAP_DSHOW)
        self.assertTrue(capture.released)
        self.assertTrue(detector.called)
        self.assertEqual(detector.config['detector_config_name'], 'CHROM-lenient')
        self.assertEqual(status, 1)
        output.write(''.join(call.args[0] + '\n' for call in print_mock.call_args_list))
        events = [json.loads(line)['event'] for line in output.getvalue().splitlines()]
        self.assertEqual(events, ['opened', 'result'])

    def test_worker_open_failure_is_inconclusive_and_releases_capture(self):
        capture = FakeCapture(opened=False)
        with patch('src.liveness.live_camera_worker.cv2.VideoCapture', return_value=capture) as open_camera, \
                patch('src.liveness.live_camera_worker.sys.stdin', io.StringIO('')), \
                patch('builtins.print') as print_mock:
            status = run_camera_worker(device_index=2, duration_seconds=2, max_frames=30)

        open_camera.assert_called_once_with(2, cv2.CAP_DSHOW)
        self.assertTrue(capture.released)
        self.assertEqual(status, 1)
        result_event = json.loads(print_mock.call_args.args[0])
        self.assertEqual(result_event['event'], 'result')
        self.assertEqual(result_event['result']['predicted_class'], 'INCONCLUSIVE')
        self.assertEqual(result_event['result']['capture_termination'], 'camera_open_failed')

    def test_worker_refuses_to_open_if_named_device_mapping_changed(self):
        output = io.StringIO()
        with patch(
            'src.liveness.live_camera_worker.enumerate_directshow_cameras',
            return_value=[{
                'device_index': 8,
                'name': 'OBS Virtual Camera',
                'backend': 'DSHOW',
                'device_path': 'obs-path',
            }],
        ), patch('src.liveness.live_camera_worker.cv2.VideoCapture') as open_camera, \
                patch('src.liveness.live_camera_worker.sys.stdin', io.StringIO('')), \
                patch('builtins.print') as print_mock:
            status = run_camera_worker(
                device_index=7,
                duration_seconds=2,
                max_frames=30,
                device_name='OBS Virtual Camera',
                device_path='obs-path',
            )

        open_camera.assert_not_called()
        self.assertEqual(status, 1)
        output.write(''.join(call.args[0] + '\n' for call in print_mock.call_args_list))
        result_event = json.loads(output.getvalue().splitlines()[0])
        self.assertEqual(result_event['result']['capture_termination'], 'device_identity_changed')
        self.assertEqual(result_event['result']['predicted_class'], 'INCONCLUSIVE')

    def test_isolated_worker_persists_result_and_uses_backend_module_entrypoint(self):
        command = {}
        service = self.make_service(self.make_script_process_factory(
            """
            import json
            emit = lambda event, **data: print(json.dumps({'event': event, **data}), flush=True)
            emit('opened', backend='DSHOW')
            emit('progress', frames_received=40, failed_reads=0, frame_width=640, frame_height=480)
            emit('result', result={
                'success': False,
                'predicted_class': 'INCONCLUSIVE',
                'is_live': False,
                'frames_processed': 40,
                'frames_detected': 0,
                'failed_reads': 0,
                'capture_termination': 'duration_limit_reached',
                'measured_fps': 29.8,
                'frame_timestamps_seconds': [],
                'error': 'Insufficient face detections',
            })
            """,
            command,
        ), device_index=5)

        started = service.start_test(
            device_name='OBS Virtual Camera',
            duration_seconds=1,
            max_frames=30,
        )
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['status'], 'completed')
        self.assertEqual(record['capture_status'], 'captured')
        self.assertEqual(record['frames_received'], 40)
        self.assertEqual(record['device_index'], 5)
        self.assertEqual(record['backend'], 'DSHOW')
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertAlmostEqual(record['measured_fps'], 29.8)
        self.assertIn('-m', command['command'])
        self.assertIn('src.liveness.live_camera_worker', command['command'])
        self.assertIn('--device-name', command['command'])
        self.assertIn('OBS Virtual Camera', command['command'])
        self.assertIn('--device-path', command['command'])
        self.assertEqual(Path(command['cwd']).name, 'backend')

    def test_blocked_open_is_terminated_by_watchdog(self):
        command = {}
        service = self.make_service(self.make_script_process_factory(
            'import time; time.sleep(5)',
            command,
        ))
        with patch.object(LiveCameraTestService, 'WORKER_OPEN_TIMEOUT_SECONDS', 0.15):
            started = service.start_test(
                device_name='OBS Virtual Camera',
                duration_seconds=1,
                max_frames=30,
                capture_mode='virtual_camera_injection',
                dataset_video_id='fake-video-open-timeout',
                attack_type='ai_generated_injection',
            )
            record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['capture_termination'], 'camera_open_timeout')
        self.assertEqual(record['detector_outcome'], 'ERROR')
        self.assertEqual(record['error_code'], 'TIMEOUT')
        self.assertEqual(record['attack_outcome'], 'ERROR')
        self.assertIn('open timed out', record['error'])
        self.assertIsNotNone(command['process'].poll())

    def test_blocked_read_is_terminated_by_watchdog(self):
        command = {}
        service = self.make_service(self.make_script_process_factory(
            """
            import json, time
            print(json.dumps({'event': 'opened', 'backend': 'DSHOW'}), flush=True)
            time.sleep(5)
            """,
            command,
        ))
        with patch.object(LiveCameraTestService, 'WORKER_READ_STALL_TIMEOUT_SECONDS', 0.15):
            started = service.start_test(
                device_name='OBS Virtual Camera',
                duration_seconds=1,
                max_frames=30,
                capture_mode='virtual_camera_injection',
                dataset_video_id='fake-video-read-timeout',
                attack_type='ai_generated_injection',
                detector_config_name='CHROM-strict',
            )
            record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['capture_termination'], 'camera_read_timeout')
        self.assertEqual(record['detector_outcome'], 'ERROR')
        self.assertEqual(record['error_code'], 'TIMEOUT')
        self.assertEqual(record['attack_outcome'], 'ERROR')
        self.assertIn('read stopped responding', record['error'])
        self.assertIn('--detector-config-name', command['command'])
        self.assertIn('CHROM-strict', command['command'])
        self.assertIsNotNone(command['process'].poll())

    def test_stop_request_is_forwarded_to_worker(self):
        service = self.make_service(self.make_script_process_factory(
            """
            import json, sys
            print(json.dumps({'event': 'opened', 'backend': 'DSHOW'}), flush=True)
            for line in sys.stdin:
                if line.strip() == 'STOP':
                    print(json.dumps({'event': 'result', 'result': {
                        'success': False,
                        'predicted_class': 'INCONCLUSIVE',
                        'is_live': False,
                        'frames_processed': 0,
                        'frames_detected': 0,
                        'failed_reads': 0,
                        'capture_termination': 'stop_requested',
                        'error': 'Capture stopped before frames were received',
                    }}), flush=True)
                    break
            """
        ))
        started = service.start_test(
            device_name='OBS Virtual Camera',
            duration_seconds=20,
            max_frames=600,
        )
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with service._lock:
                process = service._sessions[started['test_id']].get('process')
            if process is not None and service._sessions[started['test_id']]['record']['capture_status'] == 'capturing':
                break
            time.sleep(0.01)

        stopped = service.stop_test(started['test_id'])
        record = self.wait_for_finish(service, started['test_id'])

        self.assertTrue(stopped['stop_requested'])
        self.assertEqual(record['status'], 'stopped')
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertEqual(record['capture_termination'], 'stop_requested')


if __name__ == '__main__':
    unittest.main()
