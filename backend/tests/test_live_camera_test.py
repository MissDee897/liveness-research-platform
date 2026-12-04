import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from src.liveness.live_camera_test import LiveCameraTestService
from src.liveness.rppg import RPPGLivenessDetector


class FakeCapture:
    def __init__(self, frames=None, opened=True):
        self.frames = list(frames or [])
        self.opened = opened
        self.read_index = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, property_id):
        return 30.0

    def read(self):
        if self.read_index >= len(self.frames):
            return False, None
        time.sleep(0.001)
        frame = self.frames[self.read_index]
        self.read_index += 1
        return True, frame

    def release(self):
        self.released = True


class ReleaseFailureCapture(FakeCapture):
    def release(self):
        self.released = True
        raise RuntimeError('release failed')


class ReadExceptionCapture(FakeCapture):
    def read(self):
        raise OSError('camera read failed')


class StubDetector:
    def __init__(self):
        self.last_config = None

    def detect_capture(self, capture, config, stop_event, max_duration_seconds):
        self.last_config = dict(config)
        frames = 0
        while frames < config['max_frames'] and not stop_event.is_set():
            success, _ = capture.read()
            if not success:
                break
            frames += 1
        return {
            'success': frames > 0,
            'predicted_class': 'LIVE' if frames else 'INCONCLUSIVE',
            'frames_processed': frames,
            'frames_detected': frames,
            'failed_reads': int(frames < config['max_frames']),
            'signal_quality': 0.75 if frames else None,
            'snr': 4.5 if frames else None,
            'measured_fps': 29.0 if frames > 1 else None,
            'frame_timestamps_seconds': [index / 29.0 for index in range(frames)],
        }


class StopAwareDetector:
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


class LiveCameraTestServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / 'live_camera_tests.db')

    def tearDown(self):
        self.temp_dir.cleanup()

    def wait_for_finish(self, service, test_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            record = service.get_test(test_id)
            if record and record['status'] != 'running':
                service._sessions[test_id]['thread'].join(timeout=1)
                return record
            time.sleep(0.01)
        self.fail('Live-camera test did not finish within the test timeout')

    def make_frame(self):
        return np.zeros((64, 80, 3), dtype=np.uint8)

    def make_virtual_injection_service(self, capture, video_class='FAKE', device_name='OBS Virtual Camera'):
        detector = StubDetector()
        service = LiveCameraTestService(
            detector,
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
            device_enumerator=lambda: [{
                'device_index': 4,
                'name': device_name,
                'backend': 'DSHOW',
                'device_path': 'obs-path',
            }],
            dataset_video_lookup=lambda video_id: {
                'video_id': video_id,
                'class': video_class,
            },
        )
        return service, detector

    @staticmethod
    def acceptable_timing():
        return ({
            'measured_fps': 30.0,
            'timing_jitter_fraction': 0.0,
            'max_frame_gap_ratio': 1.0,
            'frame_timestamps_seconds': [index / 30.0 for index in range(40)],
            'capture_duration_seconds': 39 / 30.0,
            'timing_quality': 'acceptable',
            'timing_quality_reasons': [],
            'timing_quality_thresholds': {
                'max_variation_fraction': 0.20,
                'max_frame_gap_multiple': 2.5,
            },
        }, 30.0)

    def test_camera_open_failure_is_recorded_and_released(self):
        capture = FakeCapture(opened=False)
        service = LiveCameraTestService(
            StubDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=2, duration_seconds=1, max_frames=30)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['capture_status'], 'failed')
        self.assertIn('did not open', record['error'])
        self.assertTrue(capture.released)

    def test_frame_read_failure_is_recorded_and_camera_released(self):
        capture = FakeCapture()
        service = LiveCameraTestService(
            RPPGLivenessDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=1, max_frames=30)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['capture_status'], 'failed')
        self.assertEqual(record['failed_reads'], 1)
        self.assertTrue(capture.released)

    def test_camera_read_exception_is_recorded_and_released(self):
        capture = ReadExceptionCapture()
        service = LiveCameraTestService(
            RPPGLivenessDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=1, max_frames=30)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['capture_termination'], 'read_failure')
        self.assertIn('camera read failed', record['error'])
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertTrue(capture.released)

    def test_successful_capture_records_frames_and_metrics(self):
        capture = FakeCapture([self.make_frame() for _ in range(40)])
        detector = RPPGLivenessDetector()
        service = LiveCameraTestService(
            detector,
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )
        with patch.object(detector, '_detect_face', return_value=(5, 5, 50, 50)), \
                patch.object(detector, '_extract_chrom_from_rgb', return_value=np.ones(40)), \
                patch.object(detector, '_calculate_signal_metrics', return_value={
                    'signal_quality': 0.8,
                    'heart_rate_bpm': 72.0,
                    'snr': 5.0,
                    'peak_frequency': 1.2,
                    'physiological_consistency': 0.7,
                }), \
                patch.object(detector, '_evaluate_live_timing', return_value=self.acceptable_timing()), \
                patch.object(detector, '_classify_liveness', return_value=(0.8, 'LIVE')):
            started = service.start_test(device_index=1, duration_seconds=2, max_frames=40)
            record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['status'], 'completed')
        self.assertEqual(record['capture_status'], 'captured')
        self.assertEqual(record['frames_received'], 40)
        self.assertEqual(record['face_frames'], 40)
        self.assertGreater(record['measured_fps'], 0)
        self.assertEqual(record['signal_quality'], 0.8)
        self.assertEqual(record['snr'], 5.0)
        self.assertEqual(record['detector_outcome'], 'LIVE')
        self.assertEqual(len(record['frame_timestamps_seconds']), 40)
        self.assertEqual(record['timing_quality'], 'acceptable')
        self.assertTrue(capture.released)

    def test_insufficient_frames_remain_inconclusive(self):
        capture = FakeCapture([self.make_frame() for _ in range(12)])
        detector = RPPGLivenessDetector()
        service = LiveCameraTestService(
            detector,
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )
        with patch.object(detector, '_detect_face', return_value=(5, 5, 50, 50)):
            started = service.start_test(device_index=0, duration_seconds=2, max_frames=30)
            record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['frames_received'], 12)
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertEqual(
            record['result']['error'],
            'Camera read failed before the requested capture limit.',
        )
        self.assertTrue(capture.released)

    def test_unsupported_live_camera_outcome_is_recorded_as_inconclusive(self):
        class UnsupportedDetector:
            def detect_capture(self, capture, config, stop_event, max_duration_seconds):
                return {
                    'success': True,
                    'predicted_class': 'FAKE',
                    'is_live': False,
                    'frames_processed': 40,
                    'frames_detected': 40,
                    'failed_reads': 0,
                    'capture_termination': 'frame_limit_reached',
                }

        capture = FakeCapture()
        service = LiveCameraTestService(
            UnsupportedDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=2, max_frames=40)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertEqual(record['result']['predicted_class'], 'INCONCLUSIVE')
        self.assertIn('Unsupported live-camera detector outcome', record['error'])
        self.assertTrue(capture.released)

    def test_regular_live_timestamps_pass_the_operational_timing_rule(self):
        timestamps = [index / 30.0 for index in range(60)]

        metrics, sampling_fps = RPPGLivenessDetector._evaluate_live_timing(timestamps)

        self.assertEqual(metrics['timing_quality'], 'acceptable')
        self.assertAlmostEqual(metrics['measured_fps'], 30.0)
        self.assertAlmostEqual(metrics['timing_jitter_fraction'], 0.0)
        self.assertAlmostEqual(sampling_fps, 30.0)

    def test_irregular_live_timestamps_are_rejected(self):
        intervals = [0.02, 0.08] * 20
        timestamps = [0.0]
        for interval in intervals:
            timestamps.append(timestamps[-1] + interval)

        metrics, _ = RPPGLivenessDetector._evaluate_live_timing(timestamps)

        self.assertEqual(metrics['timing_quality'], 'rejected')
        self.assertGreater(metrics['timing_jitter_fraction'], 0.20)
        self.assertTrue(metrics['timing_quality_reasons'])

    def test_duplicate_live_timestamps_are_rejected(self):
        timestamps = [index / 30.0 for index in range(40)]
        timestamps[20] = timestamps[19]

        metrics, _ = RPPGLivenessDetector._evaluate_live_timing(timestamps)

        self.assertEqual(metrics['timing_quality'], 'rejected')
        self.assertTrue(any('Duplicate or non-positive' in reason for reason in metrics['timing_quality_reasons']))

    def test_large_live_frame_gap_is_rejected(self):
        intervals = [1 / 30.0] * 20 + [0.25] + [1 / 30.0] * 20
        timestamps = [0.0]
        for interval in intervals:
            timestamps.append(timestamps[-1] + interval)

        metrics, _ = RPPGLivenessDetector._evaluate_live_timing(timestamps)

        self.assertEqual(metrics['timing_quality'], 'rejected')
        self.assertGreater(metrics['max_frame_gap_ratio'], 2.5)
        self.assertTrue(any('frame gap' in reason for reason in metrics['timing_quality_reasons']))

    def test_unsuitable_live_timing_cannot_produce_live(self):
        detector = RPPGLivenessDetector()
        capture = FakeCapture([self.make_frame() for _ in range(40)])
        rejected_metrics = {
            'measured_fps': 25.0,
            'timing_jitter_fraction': 0.4,
            'max_frame_gap_ratio': 1.5,
            'frame_timestamps_seconds': [index / 25.0 for index in range(40)],
            'capture_duration_seconds': 39 / 25.0,
            'timing_quality': 'rejected',
            'timing_quality_reasons': ['Timing variation exceeds the configured operational limit.'],
            'timing_quality_thresholds': {
                'max_variation_fraction': 0.20,
                'max_frame_gap_multiple': 2.5,
            },
        }
        with patch.object(detector, '_detect_face', return_value=(5, 5, 50, 50)), \
                patch.object(detector, '_evaluate_live_timing', return_value=(rejected_metrics, 25.0)), \
                patch.object(detector, '_extract_chrom_from_rgb') as extract_chrom:
            result = detector.detect_capture(
                capture,
                config={'max_frames': 40},
                max_duration_seconds=2,
            )

        self.assertEqual(result['predicted_class'], 'INCONCLUSIVE')
        self.assertFalse(result['is_live'])
        self.assertIn('timing rejected', result['error'])
        self.assertEqual(result['timing_quality'], 'rejected')
        extract_chrom.assert_not_called()

    def test_live_read_failure_after_frames_is_rejected_and_released(self):
        capture = FakeCapture([self.make_frame() for _ in range(35)])
        service = LiveCameraTestService(
            RPPGLivenessDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=2, max_frames=40)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['capture_status'], 'partial')
        self.assertEqual(record['capture_termination'], 'read_failure')
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertTrue(capture.released)

    def test_duration_limit_is_recorded_when_capture_is_too_short(self):
        capture = FakeCapture([self.make_frame() for _ in range(40)])
        service = LiveCameraTestService(
            RPPGLivenessDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=0.001, max_frames=40)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['capture_termination'], 'duration_limit_reached')
        self.assertEqual(record['detector_outcome'], 'INCONCLUSIVE')
        self.assertLess(record['frames_received'], 30)
        self.assertTrue(capture.released)

    def test_stop_request_reaches_detector_and_releases_capture(self):
        capture = FakeCapture([self.make_frame()])
        detector = StopAwareDetector()
        service = LiveCameraTestService(
            detector,
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=2, max_frames=30)
        self.assertTrue(detector.started.wait(1))
        stop_response = service.stop_test(started['test_id'])
        record = self.wait_for_finish(service, started['test_id'])

        self.assertTrue(stop_response['stop_requested'])
        self.assertEqual(record['status'], 'stopped')
        self.assertEqual(record['capture_termination'], 'stop_requested')
        self.assertTrue(capture.released)

    def test_release_exception_is_recorded_as_failure(self):
        capture = ReleaseFailureCapture([self.make_frame() for _ in range(5)])
        service = LiveCameraTestService(
            StubDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )

        started = service.start_test(device_index=0, duration_seconds=2, max_frames=5)
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['status'], 'failed')
        self.assertIn('release failed', record['error'])

    def test_final_persistence_failure_is_reported_in_memory(self):
        capture = FakeCapture([self.make_frame() for _ in range(5)])
        service = LiveCameraTestService(
            StubDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )
        save_record = service._save
        save_calls = 0

        def fail_final_save(record):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 2:
                raise sqlite3.OperationalError('temporary write failure')
            save_record(record)

        with patch.object(service, '_save', side_effect=fail_final_save):
            started = service.start_test(device_index=0, duration_seconds=2, max_frames=5)
            record = self.wait_for_finish(service, started['test_id'])

        self.assertFalse(record['persisted'])
        self.assertIn('temporary write failure', record['persistence_error'])

    def test_same_resolved_database_path_is_rejected(self):
        shared_db = Path(self.temp_dir.name) / 'shared.db'

        with self.assertRaisesRegex(ValueError, 'separate database files'):
            LiveCameraTestService(
                StubDetector(),
                db_path=shared_db,
                experiment_db_path=shared_db.parent / '.' / shared_db.name,
            )

    def test_friendly_name_resolves_to_explicit_directshow_index(self):
        capture = FakeCapture([self.make_frame() for _ in range(5)])

        def capture_for_index(index):
            self.assertEqual(index, 4)
            return capture

        service = LiveCameraTestService(
            StubDetector(),
            db_path=self.db_path,
            capture_factory=capture_for_index,
            device_enumerator=lambda: [{
                'device_index': 4,
                'name': 'OBS Virtual Camera',
                'backend': 'DSHOW',
                'device_path': 'obs-path',
            }],
        )

        started = service.start_test(
            device_name='obs virtual camera',
            duration_seconds=2,
            max_frames=5,
        )
        record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['device_index'], 4)
        self.assertEqual(record['device_name'], 'OBS Virtual Camera')
        self.assertEqual(record['backend'], 'DSHOW')
        self.assertEqual(record['device_path'], 'obs-path')

    def test_virtual_camera_capture_persists_injection_evidence_and_mapping(self):
        capture = FakeCapture([self.make_frame() for _ in range(5)])
        service, detector = self.make_virtual_injection_service(capture)
        with patch.dict('os.environ', {'KNOWN_VIRTUAL_CAMERA_NAMES': 'OBS Virtual Camera,Test Virtual'}):
            started = service.start_test(
                device_name='OBS Virtual Camera',
                duration_seconds=2,
                max_frames=5,
                capture_mode='virtual_camera_injection',
                dataset_video_id='fake-video-17',
                attack_type='ai_generated_injection',
                detector_config_name='CHROM-strict',
            )
            record = self.wait_for_finish(service, started['test_id'])

        self.assertEqual(record['dataset_video_id'], 'fake-video-17')
        self.assertEqual(record['dataset_video_class'], 'FAKE')
        self.assertEqual(record['device_name'], 'OBS Virtual Camera')
        self.assertEqual(record['frames_received'], 5)
        self.assertEqual(record['detector_configuration_name'], 'CHROM-strict')
        self.assertEqual(len(record['detector_configuration_hash']), 64)
        self.assertEqual(record['detector_outcome'], 'LIVE')
        self.assertEqual(record['attack_outcome'], 'BYPASS')
        self.assertTrue(record['source_verification']['matches_known_virtual_camera'])
        self.assertEqual(
            record['source_verification']['label'],
            'name-based check only, not proof of provenance',
        )
        self.assertEqual(detector.last_config['detector_config_name'], 'CHROM-strict')
        self.assertEqual(record['timing_validation_result']['status'], 'not_evaluated')
        self.assertTrue(capture.released)

    def test_virtual_camera_name_check_is_configurable_and_not_a_provenance_claim(self):
        capture = FakeCapture([self.make_frame() for _ in range(5)])
        service, _ = self.make_virtual_injection_service(
            capture,
            video_class='REAL',
            device_name='Custom Capture Device',
        )
        with patch.dict('os.environ', {'KNOWN_VIRTUAL_CAMERA_NAMES': 'OBS Virtual Camera,XSplit VCam'}):
            started = service.start_test(
                device_name='Custom Capture Device',
                duration_seconds=2,
                max_frames=5,
                capture_mode='virtual_camera_injection',
                dataset_video_id='real-video-2',
                attack_type='ai_generated_injection',
            )
            record = self.wait_for_finish(service, started['test_id'])

        self.assertFalse(record['source_verification']['matches_known_virtual_camera'])
        self.assertEqual(record['source_verification']['known_virtual_camera_names'], [
            'OBS Virtual Camera',
            'XSplit VCam',
        ])
        self.assertEqual(record['detector_outcome'], 'LIVE')
        self.assertEqual(record['attack_outcome'], 'ACCEPTED')

    def test_live_detector_outcomes_map_without_claiming_fake_detection(self):
        self.assertEqual(
            LiveCameraTestService.map_attack_outcome('LIVE', 'FAKE'),
            'BYPASS',
        )
        self.assertEqual(
            LiveCameraTestService.map_attack_outcome('INCONCLUSIVE', 'FAKE'),
            'INCONCLUSIVE',
        )
        self.assertEqual(
            LiveCameraTestService.map_attack_outcome('ERROR', 'FAKE'),
            'ERROR',
        )
        self.assertEqual(
            LiveCameraTestService.map_attack_outcome('LIVE', 'REAL'),
            'ACCEPTED',
        )

    def test_live_detector_preserves_live_and_inconclusive_outcomes(self):
        detector = RPPGLivenessDetector()
        frames = [self.make_frame() for _ in range(40)]

        for outcome in ('LIVE', 'INCONCLUSIVE'):
            with self.subTest(outcome=outcome):
                capture = FakeCapture(frames)
                with patch.object(detector, '_detect_face', return_value=(5, 5, 50, 50)), \
                        patch.object(detector, '_extract_chrom_from_rgb', return_value=np.ones(40)), \
                        patch.object(detector, '_calculate_signal_metrics', return_value={
                            'signal_quality': 0.7,
                            'heart_rate_bpm': 70.0,
                            'snr': 3.0,
                            'peak_frequency': 1.17,
                            'physiological_consistency': 0.6,
                        }), \
                        patch.object(detector, '_evaluate_live_timing', return_value=self.acceptable_timing()), \
                        patch.object(detector, '_classify_liveness', return_value=(0.7, outcome)):
                    result = detector.detect_capture(
                        capture,
                        config={'max_frames': 40},
                        max_duration_seconds=2,
                    )

                self.assertEqual(result['predicted_class'], outcome)
                self.assertGreater(result['measured_fps'], 0)
                self.assertEqual(len(result['frame_timestamps_seconds']), 40)
                self.assertFalse(capture.released)

    def test_live_records_are_separate_from_experiment_result_database(self):
        experiment_db = Path(self.temp_dir.name) / 'experiments.db'
        with sqlite3.connect(str(experiment_db)) as connection:
            connection.execute(
                'CREATE TABLE experiment_results (experiment_id TEXT, video_id TEXT)'
            )
            connection.execute(
                "INSERT INTO experiment_results VALUES ('EXP-PRESERVED', 'video-1')"
            )
        connection.close()

        capture = FakeCapture([self.make_frame() for _ in range(5)])
        service = LiveCameraTestService(
            StubDetector(),
            db_path=self.db_path,
            capture_factory=lambda _index: capture,
        )
        started = service.start_test(device_index=0, duration_seconds=1, max_frames=5)
        record = self.wait_for_finish(service, started['test_id'])

        with sqlite3.connect(str(experiment_db)) as connection:
            preserved = connection.execute(
                'SELECT experiment_id, video_id FROM experiment_results'
            ).fetchall()
        connection.close()
        with sqlite3.connect(self.db_path) as connection:
            table_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        connection.close()

        self.assertEqual(record['status'], 'completed')
        self.assertEqual(preserved, [('EXP-PRESERVED', 'video-1')])
        self.assertEqual(table_names, {'live_camera_tests'})
