"""Isolated, bounded live-camera capture tests for the rPPG research prototype."""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.liveness.camera_devices import enumerate_directshow_cameras, resolve_camera_name
from src.liveness.rppg import resolve_detector_configuration

logger = logging.getLogger(__name__)

_DEFAULT_VIRTUAL_CAMERA_NAMES = (
    'OBS Virtual Camera',
    'ManyCam',
    'XSplit',
    'Snap Camera',
    'DroidCam',
    'NVIDIA Broadcast',
    'Camo',
    'Iriun Webcam',
)
_SOURCE_VERIFICATION_LABEL = 'name-based check only, not proof of provenance'
_TIMEOUT_TERMINATIONS = {
    'camera_open_timeout',
    'camera_read_timeout',
    'capture_timeout',
    'stop_timeout',
}
_CAPTURE_ERROR_TERMINATIONS = _TIMEOUT_TERMINATIONS | {
    'read_failure',
    'camera_open_failed',
    'capture_error',
    'worker_start_failed',
    'worker_error',
    'worker_exited_without_result',
    'device_identity_changed',
}


class LiveCameraTestService:
    MAX_DURATION_SECONDS = 60.0
    MAX_FRAMES = 1800
    WORKER_OPEN_TIMEOUT_SECONDS = 10.0
    WORKER_READ_STALL_TIMEOUT_SECONDS = 10.0
    WORKER_STOP_GRACE_SECONDS = 1.0
    WORKER_RESULT_GRACE_SECONDS = 20.0

    def __init__(
        self,
        detector,
        db_path: Optional[str] = None,
        capture_factory: Optional[Callable[[int], Any]] = None,
        experiment_db_path: Optional[str] = None,
        device_enumerator: Optional[Callable[[], Any]] = None,
        process_factory: Optional[Callable[..., Any]] = None,
        dataset_video_lookup: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ):
        self.detector = detector
        project_root = Path(__file__).resolve().parents[3]
        configured_db_path = Path(db_path) if db_path else project_root / 'data' / 'live_camera_tests.db'
        configured_experiment_db_path = (
            Path(experiment_db_path)
            if experiment_db_path
            else project_root / 'data' / 'experiments.db'
        )
        self.db_path = configured_db_path.expanduser().resolve()
        self.experiment_db_path = configured_experiment_db_path.expanduser().resolve()
        if os.path.normcase(str(self.db_path)) == os.path.normcase(str(self.experiment_db_path)):
            raise ValueError('Live-camera tests and experiments must use separate database files.')
        self.capture_factory = capture_factory
        self.device_enumerator = device_enumerator or enumerate_directshow_cameras
        self.process_factory = process_factory or subprocess.Popen
        self.dataset_video_lookup = dataset_video_lookup
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def list_devices(self):
        return self.device_enumerator()

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS live_camera_tests (
                    test_id TEXT PRIMARY KEY,
                    device_index INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    capture_status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    duration_limit_seconds REAL NOT NULL,
                    max_frames INTEGER NOT NULL,
                    frames_received INTEGER NOT NULL DEFAULT 0,
                    failed_reads INTEGER NOT NULL DEFAULT 0,
                    frame_width INTEGER,
                    frame_height INTEGER,
                    reported_fps REAL,
                    measured_fps REAL,
                    timing_jitter_fraction REAL,
                    face_frames INTEGER NOT NULL DEFAULT 0,
                    signal_quality REAL,
                    snr REAL,
                    detector_outcome TEXT CHECK (
                        detector_outcome IS NULL
                        OR detector_outcome IN ('LIVE', 'INCONCLUSIVE')
                    ),
                    error TEXT,
                    frame_timestamps_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT
                )
                """
            )
            connection.commit()
            existing_columns = {
                row['name']
                for row in connection.execute('PRAGMA table_info(live_camera_tests)')
            }
            additive_columns = {
                'capture_mode': 'TEXT',
                'dataset_video_id': 'TEXT',
                'dataset_video_class': 'TEXT',
                'attack_type': 'TEXT',
                'detector_configuration_name': 'TEXT',
                'detector_configuration_hash': 'TEXT',
                'injection_detector_outcome': 'TEXT',
                'attack_outcome': 'TEXT',
                'timing_validation_json': 'TEXT',
                'source_verification_json': 'TEXT',
                'error_code': 'TEXT',
            }
            for name, column_type in additive_columns.items():
                if name not in existing_columns:
                    connection.execute(
                        f'ALTER TABLE live_camera_tests ADD COLUMN {name} {column_type}'
                    )
            connection.commit()
            return connection
        except Exception:
            connection.close()
            raise

    def _save(self, record: Dict[str, Any]) -> None:
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT INTO live_camera_tests (
                    test_id, device_index, status, capture_status, started_at,
                    ended_at, duration_limit_seconds, max_frames, frames_received,
                    failed_reads, frame_width, frame_height, reported_fps,
                    measured_fps, timing_jitter_fraction, face_frames,
                    signal_quality, snr, detector_outcome, error,
                    frame_timestamps_json, result_json, capture_mode,
                    dataset_video_id, dataset_video_class, attack_type,
                    detector_configuration_name, detector_configuration_hash,
                    injection_detector_outcome, attack_outcome,
                    timing_validation_json, source_verification_json, error_code
                )
                VALUES (
                    :test_id, :device_index, :status, :capture_status, :started_at,
                    :ended_at, :duration_limit_seconds, :max_frames, :frames_received,
                    :failed_reads, :frame_width, :frame_height, :reported_fps,
                    :measured_fps, :timing_jitter_fraction, :face_frames,
                    :signal_quality, :snr, :detector_outcome, :error,
                    :frame_timestamps_json, :result_json, :capture_mode,
                    :dataset_video_id, :dataset_video_class, :attack_type,
                    :detector_configuration_name, :detector_configuration_hash,
                    :injection_detector_outcome, :attack_outcome,
                    :timing_validation_json, :source_verification_json, :error_code
                )
                ON CONFLICT(test_id) DO UPDATE SET
                    status=excluded.status,
                    capture_status=excluded.capture_status,
                    ended_at=excluded.ended_at,
                    frames_received=excluded.frames_received,
                    failed_reads=excluded.failed_reads,
                    frame_width=excluded.frame_width,
                    frame_height=excluded.frame_height,
                    reported_fps=excluded.reported_fps,
                    measured_fps=excluded.measured_fps,
                    timing_jitter_fraction=excluded.timing_jitter_fraction,
                    face_frames=excluded.face_frames,
                    signal_quality=excluded.signal_quality,
                    snr=excluded.snr,
                    detector_outcome=excluded.detector_outcome,
                    error=excluded.error,
                    frame_timestamps_json=excluded.frame_timestamps_json,
                    result_json=excluded.result_json,
                    capture_mode=excluded.capture_mode,
                    dataset_video_id=excluded.dataset_video_id,
                    dataset_video_class=excluded.dataset_video_class,
                    attack_type=excluded.attack_type,
                    detector_configuration_name=excluded.detector_configuration_name,
                    detector_configuration_hash=excluded.detector_configuration_hash,
                    injection_detector_outcome=excluded.injection_detector_outcome,
                    attack_outcome=excluded.attack_outcome,
                    timing_validation_json=excluded.timing_validation_json,
                    source_verification_json=excluded.source_verification_json,
                    error_code=excluded.error_code
                """,
                {
                    **record,
                    'detector_outcome': (
                        record.get('detector_outcome')
                        if record.get('detector_outcome') in ('LIVE', 'INCONCLUSIVE')
                        else 'INCONCLUSIVE'
                        if record.get('detector_outcome') == 'ERROR'
                        else None
                    ),
                    'frame_timestamps_json': json.dumps(record.get('frame_timestamps_seconds', [])),
                    'result_json': json.dumps(record.get('result'), allow_nan=False)
                    if record.get('result') is not None
                    else None,
                    'timing_validation_json': json.dumps(
                        record.get('timing_validation_result'),
                        allow_nan=False,
                    ) if record.get('timing_validation_result') is not None else None,
                    'source_verification_json': json.dumps(
                        record.get('source_verification'),
                        allow_nan=False,
                    ) if record.get('source_verification') is not None else None,
                },
            )
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _decode(row: sqlite3.Row) -> Dict[str, Any]:
        record = dict(row)
        record['frame_timestamps_seconds'] = json.loads(record.pop('frame_timestamps_json') or '[]')
        result_json = record.pop('result_json')
        record['result'] = json.loads(result_json) if result_json else None
        record['timing_validation_result'] = (
            json.loads(record.pop('timing_validation_json'))
            if record.get('timing_validation_json')
            else None
        )
        record['source_verification'] = (
            json.loads(record.pop('source_verification_json'))
            if record.get('source_verification_json')
            else None
        )
        if record.get('capture_mode') == 'virtual_camera_injection':
            record['detector_outcome'] = record.get('injection_detector_outcome')
        if record['result']:
            for field in (
                'timing_quality',
                'timing_quality_reasons',
                'timing_quality_thresholds',
                'max_frame_gap_ratio',
                'capture_termination',
                'capture_control_note',
                'read_error',
                'open_timeout_supported',
                'read_timeout_supported',
                'read_timeout_ms',
                'open_timeout_ms',
                'device_name',
                'backend',
                'device_path',
            ):
                record[field] = record['result'].get(field)
        return record

    def start_test(
        self,
        device_index: Optional[int] = None,
        duration_seconds: float = 20.0,
        max_frames: int = 600,
        device_name: Optional[str] = None,
        capture_mode: str = 'live_camera_test',
        dataset_video_id: Optional[str] = None,
        attack_type: Optional[str] = None,
        detector_config_name: str = 'CHROM-default',
    ) -> Dict[str, Any]:
        if capture_mode not in ('live_camera_test', 'virtual_camera_injection'):
            raise ValueError('capture_mode must be live_camera_test or virtual_camera_injection')
        detector_configuration = resolve_detector_configuration(detector_config_name)
        dataset_video = None
        if capture_mode == 'virtual_camera_injection':
            if not isinstance(dataset_video_id, str) or not dataset_video_id.strip():
                raise ValueError('dataset_video_id is required for virtual-camera injection')
            if not isinstance(attack_type, str) or not attack_type.strip():
                raise ValueError('attack_type is required for virtual-camera injection')
            if not isinstance(device_name, str) or not device_name.strip():
                raise ValueError('device_name is required for virtual-camera injection')
            if self.dataset_video_lookup is None:
                raise ValueError('Dataset video lookup is unavailable for virtual-camera injection')
            dataset_video = self.dataset_video_lookup(dataset_video_id.strip())
            if not dataset_video:
                raise ValueError(f'Dataset video {dataset_video_id!r} was not found')
            video_class = str(dataset_video.get('class', '')).upper()
            if video_class not in ('REAL', 'FAKE'):
                raise ValueError('Selected dataset video must have a REAL or FAKE class')
            dataset_video = {**dataset_video, 'class': video_class}

        if device_index is not None and (
            isinstance(device_index, bool)
            or not isinstance(device_index, int)
            or device_index < 0
        ):
            raise ValueError('device_index must be a non-negative integer')
        if self.capture_factory is None and device_name is None:
            raise ValueError('device_name is required for DirectShow camera capture')
        device_info = None
        if device_name is not None:
            if not isinstance(device_name, str):
                raise ValueError('device_name must be a string')
            device_info = resolve_camera_name(device_name, self.list_devices())
            resolved_index = device_info['device_index']
            if device_index is not None and device_index != resolved_index:
                raise ValueError('device_index does not match the selected device_name')
            device_index = resolved_index
        if device_index is None:
            raise ValueError('device_index or device_name is required')
        if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
            raise ValueError('device_index must be a non-negative integer')
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)):
            raise ValueError('duration_seconds must be a number')
        if not 0 < float(duration_seconds) <= self.MAX_DURATION_SECONDS:
            raise ValueError(f'duration_seconds must be between 0 and {self.MAX_DURATION_SECONDS}')
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise ValueError('max_frames must be an integer')
        if not 1 <= max_frames <= self.MAX_FRAMES:
            raise ValueError(f'max_frames must be between 1 and {self.MAX_FRAMES}')

        source_verification = None
        if capture_mode == 'virtual_camera_injection':
            configured_names = os.getenv('KNOWN_VIRTUAL_CAMERA_NAMES')
            known_names = (
                [name.strip() for name in configured_names.split(',') if name.strip()]
                if configured_names is not None
                else list(_DEFAULT_VIRTUAL_CAMERA_NAMES)
            )
            normalized_device_name = str(device_info.get('name', '')).casefold()
            source_verification = {
                'matches_known_virtual_camera': any(
                    name.casefold() in normalized_device_name
                    for name in known_names
                ),
                'known_virtual_camera_names': known_names,
                'label': _SOURCE_VERIFICATION_LABEL,
            }

        with self._lock:
            if any(session['thread'].is_alive() for session in self._sessions.values()):
                raise RuntimeError('A live-camera test is already running')

            test_id = f'LCT-{uuid.uuid4().hex}'
            record = {
                'test_id': test_id,
                'device_index': device_index,
                'device_name': device_info.get('name') if device_info else None,
                'backend': device_info.get('backend', 'DSHOW') if device_info else 'DSHOW',
                'device_path': device_info.get('device_path') if device_info else None,
                'capture_mode': capture_mode,
                'dataset_video_id': dataset_video_id.strip() if dataset_video_id else None,
                'dataset_video_class': dataset_video.get('class') if dataset_video else None,
                'attack_type': attack_type.strip() if attack_type else None,
                'detector_configuration_name': detector_configuration['name'],
                'detector_configuration_hash': detector_configuration['sha256'],
                'injection_detector_outcome': None,
                'attack_outcome': None,
                'timing_validation_result': None,
                'source_verification': source_verification,
                'error_code': None,
                'status': 'running',
                'capture_status': 'opening',
                'started_at': self._utc_now(),
                'ended_at': None,
                'duration_limit_seconds': float(duration_seconds),
                'max_frames': max_frames,
                'frames_received': 0,
                'failed_reads': 0,
                'frame_width': None,
                'frame_height': None,
                'reported_fps': None,
                'measured_fps': None,
                'timing_jitter_fraction': None,
                'face_frames': 0,
                'signal_quality': None,
                'snr': None,
                'detector_outcome': None,
                'error': None,
                'frame_timestamps_seconds': [],
                'result': {
                    'device_name': device_info.get('name') if device_info else None,
                    'backend': device_info.get('backend', 'DSHOW') if device_info else 'DSHOW',
                    'device_path': device_info.get('device_path') if device_info else None,
                },
            }
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._run_test,
                args=(record, stop_event),
                name=f'live-camera-{test_id}',
                daemon=True,
            )
            self._save(record)
            self._sessions[test_id] = {
                'stop_event': stop_event,
                'thread': thread,
                'record': record,
                'persistence_error': None,
            }
            thread.start()

        return self.get_test(test_id)

    def _run_test(self, record: Dict[str, Any], stop_event: threading.Event) -> None:
        if self.capture_factory is None:
            self._run_isolated_test(record, stop_event)
        else:
            self._run_in_process_test(record, stop_event)

    def _run_in_process_test(
        self,
        record: Dict[str, Any],
        stop_event: threading.Event,
    ) -> None:
        capture = None
        try:
            capture = self.capture_factory(record['device_index'])
            if capture is None or not capture.isOpened():
                raise RuntimeError('Selected camera device did not open')
            result = self.detector.detect_capture(
                capture,
                config={
                    'max_frames': record['max_frames'],
                    'detector_config_name': record['detector_configuration_name'],
                },
                stop_event=stop_event,
                max_duration_seconds=record['duration_limit_seconds'],
            )
            self._apply_result(record, result, stop_event)
        except Exception as exc:
            self._apply_result(record, {
                'success': False,
                'predicted_class': 'INCONCLUSIVE',
                'is_live': False,
                'frames_processed': 0,
                'frames_detected': 0,
                'failed_reads': 0,
                'capture_termination': 'camera_open_failed' if capture is None else 'capture_error',
                'error': str(exc),
            }, stop_event)
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception as exc:
                    self._add_error(record, f'Camera release failed: {exc}')
                    record['status'] = 'failed'
            self._persist_final(record)

    def _run_isolated_test(
        self,
        record: Dict[str, Any],
        stop_event: threading.Event,
    ) -> None:
        process = None
        result = None
        termination = None
        frames_received = 0
        failed_reads = 0
        opened_at = None
        last_progress_at = None
        stop_sent_at = None
        stdout_events = queue.Queue()
        stdout_finished = threading.Event()
        stderr_lines = []

        def read_stdout(stream):
            try:
                for line in stream:
                    stdout_events.put(line)
            finally:
                stdout_finished.set()

        def read_stderr(stream):
            for line in stream:
                stderr_lines.append(line.rstrip())

        try:
            backend_dir = Path(__file__).resolve().parents[2]
            command = [
                sys.executable,
                '-m',
                'src.liveness.live_camera_worker',
                '--device-index',
                str(record['device_index']),
                '--device-name',
                str(record['device_name']),
                '--duration-seconds',
                str(record['duration_limit_seconds']),
                '--max-frames',
                str(record['max_frames']),
                '--detector-config-name',
                str(record['detector_configuration_name']),
            ]
            if record.get('device_path'):
                command.extend(['--device-path', record['device_path']])
            process = self.process_factory(
                command,
                cwd=str(backend_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            with self._lock:
                session = self._sessions.get(record['test_id'])
                if session:
                    session['process'] = process

            stdout_thread = threading.Thread(
                target=read_stdout,
                args=(process.stdout,),
                name=f"live-camera-output-{record['test_id']}",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=read_stderr,
                args=(process.stderr,),
                name=f"live-camera-errors-{record['test_id']}",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            worker_started_at = time.monotonic()
            last_persisted_frames = 0

            while True:
                now = time.monotonic()
                if stop_event.is_set() and stop_sent_at is None:
                    stop_sent_at = now
                    try:
                        process.stdin.write('STOP\n')
                        process.stdin.flush()
                    except (AttributeError, OSError, ValueError):
                        logger.debug('Could not send graceful stop to live-camera worker')

                try:
                    line = stdout_events.get(timeout=0.1)
                except queue.Empty:
                    line = None

                if line is not None:
                    try:
                        message = json.loads(line)
                    except (TypeError, json.JSONDecodeError):
                        logger.warning('Ignoring non-protocol output from live-camera worker')
                        message = {}
                    event = message.get('event')
                    if event == 'opened':
                        opened_at = now
                        last_progress_at = now
                        record['capture_status'] = 'capturing'
                        record['backend'] = message.get('backend', record.get('backend'))
                    elif event == 'progress':
                        if message.get('frames_received') is not None:
                            frames_received = max(
                                frames_received,
                                int(message['frames_received']),
                            )
                        if message.get('failed_reads') is not None:
                            failed_reads = int(message['failed_reads'])
                        record['frames_received'] = frames_received
                        record['failed_reads'] = failed_reads
                        record['frame_width'] = message.get(
                            'frame_width',
                            record.get('frame_width'),
                        )
                        record['frame_height'] = message.get(
                            'frame_height',
                            record.get('frame_height'),
                        )
                        last_progress_at = now
                        if frames_received - last_persisted_frames >= 10:
                            self._save_progress(record)
                            last_persisted_frames = frames_received
                    elif event == 'result':
                        result = message.get('result')
                    elif event == 'error':
                        record['error'] = message.get('error')

                if result is not None:
                    break

                return_code = process.poll()
                if return_code is not None and stdout_finished.is_set() and stdout_events.empty():
                    break

                now = time.monotonic()
                if stop_sent_at is not None and now - stop_sent_at >= self.WORKER_STOP_GRACE_SECONDS:
                    termination = 'stop_timeout'
                    break
                if opened_at is None and now - worker_started_at >= self.WORKER_OPEN_TIMEOUT_SECONDS:
                    termination = 'camera_open_timeout'
                    break
                if (
                    opened_at is not None
                    and last_progress_at is not None
                    and now - last_progress_at >= (
                        self.WORKER_RESULT_GRACE_SECONDS
                        if (
                            frames_received >= record['max_frames']
                            or now - worker_started_at >= record['duration_limit_seconds']
                        )
                        else self.WORKER_READ_STALL_TIMEOUT_SECONDS
                    )
                ):
                    termination = 'camera_read_timeout'
                    break
                if (
                    now - worker_started_at
                    >= record['duration_limit_seconds'] + self.WORKER_RESULT_GRACE_SECONDS
                ):
                    termination = 'capture_timeout'
                    break

            if process.poll() is None:
                self._terminate_worker(process)
            else:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._terminate_worker(process)

            stdout_thread.join(timeout=1)
            stderr_thread.join(timeout=1)
            if result is None:
                if termination is None:
                    termination = 'worker_exited_without_result'
                error_messages = {
                    'camera_open_timeout': 'DirectShow camera open timed out; worker process was terminated.',
                    'camera_read_timeout': 'DirectShow camera read stopped responding; worker process was terminated.',
                    'capture_timeout': 'Live-camera worker exceeded its bounded capture deadline and was terminated.',
                    'stop_timeout': 'Worker did not stop after the stop request; worker process was terminated.',
                    'worker_exited_without_result': 'Live-camera worker exited without returning a result.',
                }
                result = {
                    'success': False,
                    'predicted_class': 'INCONCLUSIVE',
                    'is_live': False,
                    'frames_processed': frames_received,
                    'frames_detected': 0,
                    'failed_reads': failed_reads,
                    'capture_termination': termination,
                    'error': error_messages.get(termination, 'Live-camera worker failed.'),
                }
                if stderr_lines:
                    result['worker_stderr'] = '\n'.join(stderr_lines[-20:])

            if termination == 'stop_timeout':
                result['capture_termination'] = 'stop_timeout'
                result['error'] = result.get('error') or (
                    'Worker did not stop after the request; it was force-terminated.'
                )
            self._apply_result(record, result, stop_event)
        except Exception as exc:
            self._apply_result(record, {
                'success': False,
                'predicted_class': 'INCONCLUSIVE',
                'is_live': False,
                'frames_processed': frames_received,
                'frames_detected': 0,
                'failed_reads': failed_reads,
                'capture_termination': 'worker_start_failed' if process is None else 'worker_error',
                'error': str(exc),
            }, stop_event)
            if stderr_lines:
                record['result']['worker_stderr'] = '\n'.join(stderr_lines[-20:])
        finally:
            if process is not None:
                if process.poll() is None:
                    self._terminate_worker(process)
                for pipe in (process.stdin, process.stdout, process.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
            with self._lock:
                session = self._sessions.get(record['test_id'])
                if session:
                    session.pop('process', None)
            self._persist_final(record)

    @staticmethod
    def _terminate_worker(process) -> None:
        try:
            process.terminate()
        except OSError:
            return
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                return
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                logger.error('Live-camera worker did not exit after forced termination')

    @staticmethod
    def _add_error(record: Dict[str, Any], message: str) -> None:
        record['error'] = (
            f"{record['error']}; {message}" if record.get('error') else message
        )

    @staticmethod
    def map_attack_outcome(detector_outcome: str, video_class: str) -> str:
        if detector_outcome == 'ERROR':
            return 'ERROR'
        if detector_outcome == 'INCONCLUSIVE':
            return 'INCONCLUSIVE'
        if detector_outcome == 'LIVE' and video_class == 'FAKE':
            return 'BYPASS'
        if detector_outcome == 'LIVE' and video_class == 'REAL':
            return 'ACCEPTED'
        raise ValueError('Unsupported detector outcome or dataset video class')

    def _apply_result(
        self,
        record: Dict[str, Any],
        result: Dict[str, Any],
        stop_event: threading.Event,
    ) -> None:
        capture_termination = result.get('capture_termination')
        is_injection = record.get('capture_mode') == 'virtual_camera_injection'
        unsupported_outcome = result.get('predicted_class') not in ('LIVE', 'INCONCLUSIVE')
        if unsupported_outcome:
            unsupported_value = result.get('predicted_class')
            result['predicted_class'] = 'INCONCLUSIVE'
            result['is_live'] = False
            recorded_outcome = 'ERROR' if is_injection else 'INCONCLUSIVE'
            self._add_error(
                result,
                f'Unsupported live-camera detector outcome {unsupported_value!r}; '
                f'recorded as {recorded_outcome}.',
            )
        result.update({
            'device_name': record.get('device_name'),
            'backend': record.get('backend'),
            'device_path': record.get('device_path'),
            'dataset_video_id': record.get('dataset_video_id'),
            'detector_configuration_name': record.get('detector_configuration_name'),
            'detector_configuration_hash': record.get('detector_configuration_hash'),
        })
        frames_received = max(
            int(record.get('frames_received') or 0),
            int(result.get('frames_processed') or 0),
        )
        failed_reads = max(
            int(record.get('failed_reads') or 0),
            int(result.get('failed_reads') or 0),
        )
        if capture_termination in ('read_failure', 'camera_read_timeout', 'capture_error'):
            result['predicted_class'] = 'INCONCLUSIVE'
            result['is_live'] = False
        is_capture_error = (
            capture_termination in _CAPTURE_ERROR_TERMINATIONS
            or unsupported_outcome
        )
        detector_outcome = (
            'ERROR'
            if is_injection and is_capture_error
            else result['predicted_class']
            if result.get('predicted_class') in ('LIVE', 'INCONCLUSIVE')
            else 'INCONCLUSIVE'
        )
        error_code = None
        if is_injection and is_capture_error:
            error_code = (
                'TIMEOUT'
                if capture_termination in _TIMEOUT_TERMINATIONS
                else 'DETECTOR_ERROR'
                if unsupported_outcome
                else 'CAPTURE_ERROR'
            )
            result['predicted_class'] = 'ERROR'
            result['is_live'] = False
        attack_outcome = None
        timing_validation_result = None
        if is_injection:
            attack_outcome = self.map_attack_outcome(
                detector_outcome,
                record['dataset_video_class'],
            )
            timing_validation_result = {
                'valid': result.get('timing_quality') == 'acceptable',
                'status': result.get('timing_quality') or 'not_evaluated',
                'reasons': result.get('timing_quality_reasons', []),
            }
            result['detector_outcome'] = detector_outcome
            result['attack_outcome'] = attack_outcome
            result['error_code'] = error_code
            result['timing_validation_result'] = timing_validation_result
            result['source_verification'] = record.get('source_verification')
        record.update({
            'status': (
                'failed' if is_injection and is_capture_error
                else 'stopped' if stop_event.is_set()
                else 'failed' if not frames_received or capture_termination in (
                    'read_failure',
                    'camera_read_timeout',
                    'camera_open_failed',
                    'camera_open_timeout',
                    'capture_error',
                    'worker_start_failed',
                    'worker_error',
                    'capture_timeout',
                    'worker_exited_without_result',
                )
                else 'completed'
            ),
            'capture_status': (
                'failed' if not frames_received
                else 'partial' if failed_reads or capture_termination in (
                    'read_failure',
                    'camera_read_timeout',
                    'camera_open_timeout',
                    'capture_error',
                    'capture_timeout',
                )
                else 'captured'
            ),
            'frames_received': frames_received,
            'failed_reads': failed_reads,
            'frame_width': result.get('frame_width', record.get('frame_width')),
            'frame_height': result.get('frame_height', record.get('frame_height')),
            'reported_fps': result.get('reported_fps'),
            'measured_fps': result.get('measured_fps'),
            'timing_jitter_fraction': result.get('timing_jitter_fraction'),
            'face_frames': int(result.get('frames_detected') or 0),
            'signal_quality': result.get('signal_quality'),
            'snr': result.get('snr'),
            'timing_quality': result.get('timing_quality'),
            'timing_quality_reasons': result.get('timing_quality_reasons', []),
            'max_frame_gap_ratio': result.get('max_frame_gap_ratio'),
            'capture_termination': capture_termination,
            'capture_control_note': (
                'Capture runs in a child process with open/read watchdogs; '
                'a blocked OpenCV driver call can be force-terminated.'
            ),
            'detector_outcome': (
                detector_outcome
            ),
            'injection_detector_outcome': detector_outcome if is_injection else None,
            'attack_outcome': attack_outcome,
            'timing_validation_result': timing_validation_result,
            'error_code': error_code,
            'error': result.get('error'),
            'frame_timestamps_seconds': result.get('frame_timestamps_seconds', []),
            'result': result,
        })

    def _save_progress(self, record: Dict[str, Any]) -> None:
        try:
            self._save(record)
        except Exception as exc:
            record['persistence_error'] = str(exc)
            logger.exception('Could not persist live-camera progress for %s', record['test_id'])
            with self._lock:
                session = self._sessions.get(record['test_id'])
                if session:
                    session['persistence_error'] = str(exc)

    def _persist_final(self, record: Dict[str, Any]) -> None:
        record['ended_at'] = self._utc_now()
        try:
            self._save(record)
        except Exception as exc:
            record['persistence_error'] = str(exc)
            logger.exception('Could not persist live-camera test %s', record['test_id'])
            with self._lock:
                session = self._sessions.get(record['test_id'])
                if session:
                    session['persistence_error'] = str(exc)

    def get_test(self, test_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            session = self._sessions.get(test_id)
            if session and session.get('persistence_error'):
                record = dict(session['record'])
                record['persistence_error'] = session['persistence_error']
                record['persisted'] = False
                return record

        connection = self._connect()
        try:
            row = connection.execute(
                'SELECT * FROM live_camera_tests WHERE test_id = ?',
                (test_id,),
            ).fetchone()
            return self._decode(row) if row else None
        finally:
            connection.close()

    def stop_test(self, test_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            session = self._sessions.get(test_id)
            if session and session['thread'].is_alive():
                session['stop_event'].set()
                record = dict(session['record'])
                record['stop_requested'] = True
                return record
        return self.get_test(test_id)
