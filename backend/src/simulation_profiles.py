"""Shared simulator profile loading and deterministic per-video seeds."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict


_PROFILE_PATH = Path(__file__).with_name('simulation_profiles.json')


def load_simulation_profiles() -> Dict[str, Any]:
    with _PROFILE_PATH.open(encoding='utf-8') as profile_file:
        profiles = json.load(profile_file)
    if not isinstance(profiles, dict):
        raise ValueError(f'Invalid simulator profile configuration: {_PROFILE_PATH}')
    return profiles


def resolve_lighting_profile(profile: str, profiles: Dict[str, Any]) -> str:
    lighting = profiles['lighting']
    return lighting.get('aliases', {}).get(profile, profile)


def derive_video_seed(experiment_seed: int, video_id: str) -> int:
    if isinstance(experiment_seed, bool) or not isinstance(experiment_seed, int):
        raise ValueError('experiment seed must be an integer')
    if not isinstance(video_id, str) or not video_id:
        raise ValueError('video_id must be a non-empty string')
    material = f'{experiment_seed}:{video_id}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(material).digest()[:8], 'big')
