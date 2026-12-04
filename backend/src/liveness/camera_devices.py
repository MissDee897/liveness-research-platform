"""DirectShow camera enumeration and explicit device-name resolution."""

from __future__ import annotations

from typing import Any, Dict, List

import cv2
from cv2_enumerate_cameras import enumerate_cameras


def enumerate_directshow_cameras() -> List[Dict[str, Any]]:
    """Return DirectShow device identities without opening capture streams."""
    devices = []
    for camera in enumerate_cameras(cv2.CAP_DSHOW):
        backend_id = int(getattr(camera, 'backend', cv2.CAP_DSHOW))
        if backend_id != cv2.CAP_DSHOW:
            continue
        try:
            backend_name = cv2.videoio_registry.getBackendName(backend_id)
        except (AttributeError, cv2.error):
            backend_name = 'DSHOW'
        devices.append({
            'device_index': int(camera.index),
            'name': str(camera.name),
            'backend': backend_name,
            'device_path': str(camera.path) if getattr(camera, 'path', None) else None,
        })
    return devices


def resolve_camera_name(
    requested_name: str,
    devices: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve one exact friendly name, rejecting missing or ambiguous devices."""
    normalized_name = requested_name.strip().casefold()
    if not normalized_name:
        raise ValueError('device_name must not be empty')

    matches = [
        device for device in devices
        if str(device.get('name', '')).strip().casefold() == normalized_name
    ]
    if not matches:
        raise ValueError(f'No DirectShow camera named {requested_name!r} is available')
    if len(matches) != 1:
        raise ValueError(
            f'Multiple DirectShow cameras are named {requested_name!r}; '
            'select a unique device name'
        )
    return dict(matches[0])
