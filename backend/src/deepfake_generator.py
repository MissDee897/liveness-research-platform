"""Optional deepfake generation helpers for DeepFaceLab and FaceSwap."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class DeepFakeGenerator:
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else Path(__file__).resolve().parent.parent / 'deepfake_config.json'
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {
                'deepfacelab_path': '',
                'faceswap_path': '',
                'workspace_dir': '',
                'gpu_enabled': False,
            }

        try:
            with open(self.config_path, 'r', encoding='utf-8') as handle:
                return json.load(handle)
        except Exception:
            return {
                'deepfacelab_path': '',
                'faceswap_path': '',
                'workspace_dir': '',
                'gpu_enabled': False,
            }

    def _check_gpu(self) -> bool:
        if self.config.get('gpu_enabled', False):
            return True
        return shutil.which('nvidia-smi') is not None

    def detect_tools(self) -> Dict[str, Any]:
        """Detect configured DeepFaceLab and FaceSwap executables and GPU support."""
        deepfacelab = self._resolve_tool('deepfacelab', 'deepfacelab_path')
        faceswap = self._resolve_tool('faceswap', 'faceswap_path')
        return {
            'gpu_available': self._check_gpu(),
            'deepfacelab': {'installed': bool(deepfacelab), 'path': deepfacelab or None},
            'faceswap': {'installed': bool(faceswap), 'path': faceswap or None},
        }

    def _resolve_tool(self, tool_name: str, config_key: str) -> str:
        configured = self.config.get(config_key, '')
        if configured:
            return configured

        env_value = os.getenv(tool_name.upper().replace('-', '_'))
        if env_value:
            return env_value

        candidate_names = {
            'deepfacelab': ['DeepFaceLab', 'DeepFaceLab.exe', 'deepfacelab', 'deepfacelab.exe'],
            'faceswap': ['faceswap', 'faceswap.exe', 'FaceSwap', 'FaceSwap.exe'],
        }.get(tool_name, [tool_name])

        for candidate in candidate_names:
            path = shutil.which(candidate)
            if path:
                return path
        return ''

    def _require_gpu(self, tool_name: str) -> None:
        if not self._check_gpu():
            raise RuntimeError(f'{tool_name} requires a GPU-enabled environment for generation. Please enable GPU support or install a compatible GPU runtime.')

    def generate_with_deepfacelab(self, source_video: str, target_faces: str, output_path: str) -> Dict[str, Any]:
        tool_path = self._resolve_tool('deepfacelab', 'deepfacelab_path')
        if not tool_path:
            raise FileNotFoundError('DeepFaceLab is not installed. Install DeepFaceLab and set deepfacelab_path in deepfake_config.json or the environment.')

        self._require_gpu('DeepFaceLab')
        source = Path(source_video)
        target = Path(target_faces)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        command = [tool_path, '--source', str(source), '--target', str(target), '--output', str(output)]
        subprocess.run(command, check=False)
        return {'status': 'generated', 'tool': 'DeepFaceLab', 'source_video': str(source), 'target_faces': str(target), 'output_path': str(output)}

    def generate_with_faceswap(self, source_video: str, target_faces: str, output_path: str) -> Dict[str, Any]:
        tool_path = self._resolve_tool('faceswap', 'faceswap_path')
        if not tool_path:
            raise FileNotFoundError('FaceSwap is not installed. Install FaceSwap and set faceswap_path in deepfake_config.json or the environment.')

        self._require_gpu('FaceSwap')
        source = Path(source_video)
        target = Path(target_faces)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        command = [tool_path, '--source', str(source), '--target', str(target), '--output', str(output)]
        subprocess.run(command, check=False)
        return {'status': 'generated', 'tool': 'FaceSwap', 'source_video': str(source), 'target_faces': str(target), 'output_path': str(output)}


def generate_with_deepfacelab(source_video: str, target_faces: str, output_path: str) -> Dict[str, Any]:
    return DeepFakeGenerator().generate_with_deepfacelab(source_video, target_faces, output_path)


def generate_with_faceswap(source_video: str, target_faces: str, output_path: str) -> Dict[str, Any]:
    return DeepFakeGenerator().generate_with_faceswap(source_video, target_faces, output_path)
