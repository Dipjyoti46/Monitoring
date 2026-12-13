"""
Expected v8 detections for the parity images, made the way the browser makes them.

    python parity/make_expected.py            (from the headphone-v8-for-M folder)

Needs: numpy, opencv-python, onnxruntime. Writes parity/expected.json.

The pipeline is the one the M port must reproduce:
  1. RGB image, letterboxed into a 640x640 square: uniform scale = min(640/w, 640/h),
     size rounded, centred (left/top floored), grey padding 114, bilinear resize.
  2. Float32 NCHW, values / 255.
  3. Output [1, 300, 6] = x1, y1, x2, y2 (letterboxed input pixels), score, class id.
     Class 0 = headphones, 1 = earbuds. No NMS: one row per object.
  4. Boxes back to image pixels: (v - left or top) / scale, clamped to the image.
  5. App decision: headphones from 0.35, earbuds from 0.25.

Every row from 0.05 is written ("rows"), so scores below the app's thresholds can be
compared too; "detections" holds only the rows that pass the app's thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "assets" / "models" / "headphones-v8-640-fp32.onnx"
SIZE = 640
CLASSES = ["headphones", "earbuds"]
MIN_SCORE = {"headphones": 0.35, "earbuds": 0.25}
ROW_FLOOR = 0.05


def letterbox(rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    h, w = rgb.shape[:2]
    scale = min(SIZE / w, SIZE / h)
    new_w, new_h = round(w * scale), round(h * scale)
    left, top = (SIZE - new_w) // 2, (SIZE - new_h) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, left, top


def detect(session: ort.InferenceSession, path: Path) -> dict:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    boxed, scale, left, top = letterbox(rgb)
    tensor = boxed.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    (output,) = session.run(None, {session.get_inputs()[0].name: tensor})

    rows = []
    for x1, y1, x2, y2, score, cls in output[0]:
        if score < ROW_FLOOR:
            continue
        label = CLASSES[int(round(cls))]
        box = [
            float(np.clip((x1 - left) / scale, 0, w)),
            float(np.clip((y1 - top) / scale, 0, h)),
            float(np.clip((x2 - left) / scale, 0, w)),
            float(np.clip((y2 - top) / scale, 0, h)),
        ]
        rows.append({"label": label, "score": round(float(score), 4), "box_xyxy": [round(v, 1) for v in box]})
    rows.sort(key=lambda r: -r["score"])
    detections = [r for r in rows if r["score"] >= MIN_SCORE[r["label"]]]
    return {
        "file": path.name,
        "width": w,
        "height": h,
        "letterbox": {"scale": round(scale, 6), "left": left, "top": top},
        "found": bool(detections),
        "best": detections[0] if detections else None,
        "detections": detections,
        "rows": rows,
    }


def main() -> None:
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    images = sorted((HERE / "images").glob("*.jpg"))
    results = [detect(session, p) for p in images]
    out = {
        "model": "headphone-detection-v8",
        "modelFile": "assets/models/headphones-v8-640-fp32.onnx",
        "modelSha256": "14d310f056e66b0fe2289c99559c9b0e657504f423ab910ffd470ab6ac7920f7",
        "onnxruntime": ort.__version__,
        "inputSize": SIZE,
        "classes": CLASSES,
        "minScore": MIN_SCORE,
        "rowFloor": ROW_FLOOR,
        "tolerance": {"boxPx": 2, "score": 0.02},
        "images": results,
    }
    (HERE / "expected.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in results:
        best = r["best"]
        print(f"{r['file']:18} {r['width']}x{r['height']}  " + (f"{best['label']} {best['score']:.2f}" if best else "nothing found"))


if __name__ == "__main__":
    main()
