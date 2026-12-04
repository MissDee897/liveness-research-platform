"""Child process for bounded DirectShow capture, isolated from the Flask app."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from typing import Any, Dict, Optional

import cv2

from src.liveness.camera_devices import enumerate_directshow_cameras, resolve_camera_name
from src.liveness.rppg import RPPGLivenessDetector


def _emit(event: str, **payload: Any) -> None:
    print(json.dumps({'event': event, **payload}, allow_nan=False), flush=True)


class _ProgressCapture:
    def __init__(self, capture):
        self._capture = capture
        self._frames_received = 0
        self._failed_reads = 0

    def read(self):
        success, frame = self._capture.read()
        if success:
            self._frames_received += 1
        else:
            self._failed_reads += 1
        dimensions = {}
        if success and frame is not None and hasattr(frame, 'shape') and len(frame.shape) >= 2:
            dimensions = {
                'frame_width': int(frame.shape[1]),
                'frame_height': int(frame.shape[0]),
            }
        _emit(
            'progress',
            frames_received=self._frames_received,
            failed_reads=self._failed_reads,
            **dimensions,
        )
        return success, frame

    def __getattr__(self, name):
        return getattr(self._capture, name)


def _watch_stop_requests(stop_event: threading.Event) -> None:
    for line in sys.stdin:
        if line.strip().upper() == 'STOP':
            stop_event.set()
            return


def run(
    device_index: int,
    duration_seconds: float,
    max_frames: int,
    device_name: Optional[str] = None,
    device_path: Optional[str] = None,
    detector_config_name: str = 'CHROM-default',
) -> int:
    stop_event = threading.Event()
    threading.Thread(
        target=_watch_stop_requests,
        args=(stop_event,),
        name='live-camera-stop-listener',
        daemon=True,
    ).start()

    capture = None
    result: Dict[str, Any]
    try:
        if device_name is not None:
            resolved_device = resolve_camera_name(
                device_name,
                enumerate_directshow_cameras(),
            )
            if (
                resolved_device['device_index'] != device_index
                or (
                    device_path is not None
                    and resolved_device.get('device_path') != device_path
                )
            ):
                result = {
                    'success': False,
                    'predicted_class': 'INCONCLUSIVE',
                    'is_live': False,
                    'frames_processed': 0,
                    'frames_detected': 0,
                    'failed_reads': 0,
                    'capture_termination': 'device_identity_changed',
                    'error': (
                        'DirectShow device mapping changed after selection; '
                        'capture was not opened.'
                    ),
                }
                _emit('result', result=result)
                return 1
        capture = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            result = {
                'success': False,
                'predicted_class': 'INCONCLUSIVE',
                'is_live': False,
                'frames_processed': 0,
                'frames_detected': 0,
                'failed_reads': 0,
                'capture_termination': 'camera_open_failed',
                'error': 'Selected DirectShow camera device did not open.',
            }
            _emit('result', result=result)
            return 1

        _emit('opened', backend='DSHOW')
        detector = RPPGLivenessDetector()
        result = detector.detect_capture(
            _ProgressCapture(capture),
            config={
                'max_frames': max_frames,
                'detector_config_name': detector_config_name,
            },
            stop_event=stop_event,
            max_duration_seconds=duration_seconds,
        )
    except Exception as exc:
        result = {
            'success': False,
            'predicted_class': 'INCONCLUSIVE',
            'is_live': False,
            'frames_processed': 0,
            'frames_detected': 0,
            'failed_reads': 0,
            'capture_termination': 'capture_error',
            'error': str(exc),
        }
    finally:
        if capture is not None:
            try:
                capture.release()
            except Exception as exc:
                result['camera_release_error'] = str(exc)

    _emit('result', result=result)
    return 0 if result.get('success') else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device-index', type=int, required=True)
    parser.add_argument('--device-name', required=True)
    parser.add_argument('--device-path')
    parser.add_argument('--duration-seconds', type=float, required=True)
    parser.add_argument('--max-frames', type=int, required=True)
    parser.add_argument('--detector-config-name', default='CHROM-default')
    args = parser.parse_args()
    return run(
        args.device_index,
        args.duration_seconds,
        args.max_frames,
        device_name=args.device_name,
        device_path=args.device_path,
        detector_config_name=args.detector_config_name,
    )


if __name__ == '__main__':
    raise SystemExit(main())
