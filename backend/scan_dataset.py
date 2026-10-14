"""Generate a portable FaceForensics++ video index for the research platform."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "datasets" / "faceforensics"
INDEX_PATH = Path(__file__).resolve().parent / "dataset_index.json"
COMPRESSION = "c23"
SOURCE = "FaceForensics++"
CITATION = "Rössler et al. (2019)"
SUPPORTED_EXTENSIONS = {".mp4"}


def make_entry(video_path: Path, label: str, manipulation_type: str | None) -> dict[str, Any]:
    relative_path = video_path.relative_to(PROJECT_ROOT).as_posix()
    video_id = hashlib.md5(relative_path.encode("utf-8")).hexdigest()[:12]
    return {
        "video_id": video_id,
        "filename": video_path.name,
        "path": relative_path,
        "class": label,
        "label": label,
        "source": SOURCE,
        "manipulation_type": manipulation_type,
        "compression": COMPRESSION,
    }


def scan_dataset() -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    real_directory = DATASET_ROOT / "original_sequences" / "youtube" / COMPRESSION / "videos"
    for video_path in sorted(real_directory.glob("*.mp4")):
        entries.append(make_entry(video_path, "REAL", None))

    manipulated_root = DATASET_ROOT / "manipulated_sequences"
    for manipulation_directory in sorted(manipulated_root.iterdir() if manipulated_root.exists() else []):
        videos_directory = manipulation_directory / COMPRESSION / "videos"
        for video_path in sorted(videos_directory.glob("*.mp4")):
            entries.append(make_entry(video_path, "FAKE", manipulation_directory.name))

    real_count = sum(entry["label"] == "REAL" for entry in entries)
    fake_count = sum(entry["label"] == "FAKE" for entry in entries)
    index = {
        "source": SOURCE,
        "citation": CITATION,
        "compression": COMPRESSION,
        "dataset_path": "data/datasets/faceforensics/",
        "total_videos": len(entries),
        "counts": {"REAL": real_count, "FAKE": fake_count},
        "videos": entries,
    }

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(index, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Found {real_count} REAL, {fake_count} FAKE, {len(entries)} total")
    return index


if __name__ == "__main__":
    scan_dataset()
