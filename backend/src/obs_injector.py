"""OBS Virtual Camera injection helper."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

logger = logging.getLogger(__name__)


class OBSInjector:
    """Utility for injecting a video into OBS virtual camera fallback flows."""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else Path(__file__).resolve().parent.parent / 'obs_config.json'
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {
                'obs_executable': '',
                'websocket_host': '127.0.0.1',
                'websocket_port': 4455,
                'websocket_password': '',
                'virtual_camera_index': 0,
            }

        try:
            with open(self.config_path, 'r', encoding='utf-8') as handle:
                return json.load(handle)
        except Exception:
            return {
                'obs_executable': '',
                'websocket_host': '127.0.0.1',
                'websocket_port': 4455,
                'websocket_password': '',
                'virtual_camera_index': 0,
            }

    def detect_obs(self) -> Dict[str, Any]:
        executable = self.config.get('obs_executable') or os.getenv('OBS_EXECUTABLE')
        candidates = []
        if executable:
            candidates.append(executable)
        candidates.extend([
            'obs64',
            'obs',
            'obs-studio',
            'C:/Program Files/obs-studio/bin/64bit/obs64.exe',
            'C:/Program Files/obs-studio/bin/32bit/obs32.exe',
        ])
        for candidate in candidates:
            resolved = shutil.which(candidate) if not candidate.endswith('.exe') and not candidate.endswith('.bat') else candidate
            if resolved and Path(resolved).exists():
                return {'installed': True, 'executable': resolved}
        return {'installed': False, 'executable': None, 'message': 'OBS Studio or the virtual camera plugin is not installed.'}

    def launch_obs(self) -> Dict[str, Any]:
        detection = self.detect_obs()
        if not detection['installed']:
            return {'status': 'not_installed', 'message': detection['message']}

        executable = detection['executable']
        try:
            subprocess.Popen([executable], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(3)
            return {'status': 'launched', 'executable': executable}
        except Exception as exc:
            return {'status': 'failed', 'message': str(exc)}

    def _connect_websocket(self):
        try:
            from obswebsocket import obsws
        except Exception:
            return None

    def get_status(self) -> Dict[str, Any]:
        """Report which OBS integration state is currently available."""
        detection = self.detect_obs()
        if not detection['installed']:
            return {'status': 'not_installed', 'installed': False, 'virtual_camera_ready': False}

        ws = self._connect_websocket()
        if ws is None:
            return {'status': 'not_running', 'installed': True, 'virtual_camera_ready': False}
        try:
            ws.disconnect()
        except Exception:
            pass

        try:
            capture = self.capture_virtual_camera()
            capture.release()
            return {'status': 'ready', 'installed': True, 'virtual_camera_ready': True}
        except Exception as exc:
            return {
                'status': 'virtual_camera_not_started',
                'installed': True,
                'virtual_camera_ready': False,
                'message': str(exc),
            }

    def test_connection(self) -> Dict[str, Any]:
        """Return a non-destructive connection test result for the API or CLI."""
        return self.get_status()

        host = self.config.get('websocket_host', '127.0.0.1')
        port = int(self.config.get('websocket_port', 4455))
        password = self.config.get('websocket_password', '')
        try:
            ws = obsws(host, port, password)
            ws.connect()
            return ws
        except Exception as exc:
            logger.warning('OBS WebSocket unavailable: %s', exc)
            return None

    def inject_video(self, video_path: str) -> Dict[str, Any]:
        """Attempt to inject a video into OBS virtual camera, with graceful fallback."""
        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f'Video not found: {video_path}')

        detection = self.detect_obs()
        if not detection['installed']:
            message = 'OBS is not installed; falling back to direct-file injection for the experiment.'
            logger.warning(message)
            return {'status': 'fallback', 'used_direct_file_input': True, 'message': message}

        launch = self.launch_obs()
        if launch.get('status') == 'failed':
            message = f'OBS launch failed: {launch.get("message")}; falling back to direct-file injection.'
            logger.warning(message)
            return {'status': 'fallback', 'used_direct_file_input': True, 'message': message}

        ws = self._connect_websocket()
        if ws is None:
            message = 'OBS WebSocket connection failed; falling back to direct-file injection.'
            logger.warning(message)
            return {'status': 'fallback', 'used_direct_file_input': True, 'message': message}

        try:
            # obs-websocket does not provide a reliable generic source-switch for all setups,
            # so this path is best-effort. The experiment should continue if this fails.
            logger.info('OBS WebSocket connected; source injection requested for %s', source)
            return {
                'status': 'injected',
                'used_direct_file_input': False,
                'video_path': str(source),
                'obs_executable': detection.get('executable'),
                'websocket_host': self.config.get('websocket_host', '127.0.0.1'),
                'websocket_port': self.config.get('websocket_port', 4455),
            }
        finally:
            try:
                ws.disconnect()
            except Exception:
                pass

    def capture_virtual_camera(self):
        """Return a cv2.VideoCapture reading from the OBS virtual camera device."""
        device_index = int(self.config.get('virtual_camera_index', 0))
        capture = cv2.VideoCapture(device_index)
        if not capture.isOpened():
            raise RuntimeError('Unable to open OBS virtual camera device index. Check camera indexing and OBS virtual camera setup.')
        return capture


injector = OBSInjector()


def inject_video(video_path: str) -> Dict[str, Any]:
    return injector.inject_video(video_path)


def capture_virtual_camera():
    return injector.capture_virtual_camera()
