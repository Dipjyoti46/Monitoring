"""
Download the MediaPipe landmarker models and register them.

    models/.venv/Scripts/python models/scripts/download_mediapipe.py

Files go to models/mediapipe/ (git-ignored) and the "mediapipe" section of models/registry.json
(committed) records each file's source URL, size and SHA-256. The browser loads them from this
app's own origin and checks the hash, so nothing is fetched from Google at runtime.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = MODELS_DIR / "mediapipe"
REGISTRY = MODELS_DIR / "registry.json"
BASE = "https://storage.googleapis.com/mediapipe-models"

# id, task, file, URL path, notes
MODELS = [
    (
        "face-landmarker-v1",
        "face",
        "face_landmarker.task",
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "478 face landmarks + facial transformation matrix (head pose). Blendshapes model included but not used.",
    ),
    (
        "hand-landmarker-v1",
        "hand",
        "hand_landmarker.task",
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "21 landmarks per hand + handedness.",
    ),
    (
        "pose-landmarker-lite-v1",
        "pose",
        "pose_landmarker_lite.task",
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "33 body landmarks, fastest variant.",
    ),
    (
        "pose-landmarker-full-v1",
        "pose",
        "pose_landmarker_full.task",
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "33 body landmarks, more accurate, slower.",
    ),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    entries = []
    for model_id, task, filename, url_path, notes in MODELS:
        target = OUT_DIR / filename
        url = f"{BASE}/{url_path}"
        if not target.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "proctoring-model-download/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                target.write_bytes(response.read())
        size = target.stat().st_size
        print(f"{filename:28s} {size / 1e6:6.2f} MB")
        entries.append(
            {
                "id": model_id,
                "task": task,
                "file": f"mediapipe/{filename}",
                "bytes": size,
                "sha256": sha256(target),
                "source": url,
                "licence": "See the MediaPipe model card for this model (linked from the MediaPipe solutions guide).",
                "notes": notes,
                "downloadedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )

    registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {"models": []}
    registry["mediapipe"] = entries
    REGISTRY.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Updated {REGISTRY}")


if __name__ == "__main__":
    main()
