"""
Reference detections for the test images, used to check the browser pipeline.

    models/.venv/Scripts/python models/scripts/reference_detections.py

1. Runs Ultralytics' own `predict` on the exported ONNX file. (Predicting with the .pt file is not
   comparable: it letterboxes to a rectangle padded to a multiple of 32, while the browser and the
   static-shape ONNX export always use a padded 640x640 square.)
2. Runs the exported ONNX file through onnxruntime with the same letterbox + decode steps the
   browser uses, and checks both agree, so the decoding logic is validated before it is ported
   to TypeScript.
3. Writes test-assets/reference/general-detection-v1.json for the browser tests.
"""

from __future__ import annotations

import os

# No automatic pip installs by Ultralytics (with a CUDA torch it would fetch onnxruntime-gpu,
# several GB, into %TEMP% on C:). Must be set before importing ultralytics.
os.environ["YOLO_AUTOINSTALL"] = "false"

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "test-assets" / "images"
OUT = ROOT / "test-assets" / "reference" / "general-detection-v1.json"
WEIGHTS = ROOT / "models" / ".cache" / "yolo26n.pt"
ONNX = ROOT / "models" / "general-detection-v1" / "yolo26n-640-fp32.onnx"
CONF = 0.25
SIZE = 640


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Same as the browser: keep aspect ratio, centre, pad with grey 114."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = round(w * scale), round(h * scale)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, left, top


def onnx_detect(session: ort.InferenceSession, bgr: np.ndarray, names: list[str]) -> list[dict]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxed, scale, left, top = letterbox(rgb, SIZE)
    tensor = boxed.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    (output,) = session.run(None, {"images": tensor})
    h, w = bgr.shape[:2]
    detections = []
    for x1, y1, x2, y2, score, cls in output[0]:
        if score < CONF:
            continue
        box = [
            float(np.clip((x1 - left) / scale, 0, w)),
            float(np.clip((y1 - top) / scale, 0, h)),
            float(np.clip((x2 - left) / scale, 0, w)),
            float(np.clip((y2 - top) / scale, 0, h)),
        ]
        detections.append({"label": names[int(cls)], "score": round(float(score), 4), "box": [round(v, 1) for v in box]})
    return detections


def iou(a: list[float], b: list[float]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    names_model = YOLO(str(WEIGHTS))
    names = [names_model.names[i] for i in sorted(names_model.names)]
    model = YOLO(str(ONNX), task="detect")
    session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    reference = {"model": "general-detection-v1", "variant": "640-fp32", "confThreshold": CONF, "images": {}}

    for path in sorted(IMAGES.glob("*.jpg")):
        bgr = cv2.imread(str(path))
        result = model.predict(bgr, imgsz=SIZE, conf=CONF, verbose=False)[0]
        ultralytics_dets = [
            {"label": names[int(c)], "score": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
            for b, s, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())
        ]
        ours = onnx_detect(session, bgr, names)

        # Every Ultralytics detection must have a same-label ONNX match (IoU > 0.9, close score).
        for ref in ultralytics_dets:
            match = max(
                (d for d in ours if d["label"] == ref["label"]),
                key=lambda d: iou(d["box"], ref["box"]),
                default=None,
            )
            ok = match is not None and iou(match["box"], ref["box"]) > 0.9 and abs(match["score"] - ref["score"]) < 0.05
            if not ok:
                raise SystemExit(f"{path.name}: ONNX decode disagrees with Ultralytics for {ref} (best match {match})")

        reference["images"][path.name] = {"width": bgr.shape[1], "height": bgr.shape[0], "detections": ultralytics_dets}
        summary = ", ".join(f"{d['label']} {d['score']:.2f}" for d in ultralytics_dets) or "(none)"
        print(f"{path.name:32s} {summary}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(reference, indent=2) + "\n")
    print(f"ONNX decode matches Ultralytics on all images. Wrote {OUT}")


if __name__ == "__main__":
    main()
