"""
Trains headphone-detection-v7, a head-state classifier (none / headphones / earbuds) on the app's
head crop, and packages it so the app runs it like its detectors.

    python scripts/build_headstate_dataset_v7.py
    python scripts/train_headstate_v7.py [--epochs 30] [--imgsz 320] [--model yolo26n-cls.pt]

Steps:
1. Train an Ultralytics classifier from ImageNet weights (models/.cache/<model>) on
   datasets/headstate-v7. Mild crops only (scale 0.2) and little erasing (0.1), so augmentation
   rarely cuts the earbud out of an "earbuds" crop.
2. Export ONNX and wrap it: the class probabilities become rows of the detection format the app
   decodes, [1, 3, 6] = (0, 0, S, S, probability, class) for each class, so the "box" is the whole
   crop. Checked against the unwrapped model.
3. Score v7 and v6 on v6's held-out test images, both preprocessed as the app does (letterbox,
   0-1 RGB): found per kind of image, false alarms, the type named, and our own photos.
4. Write models/headphone-detection-v7/ (best.pt, ONNX, metrics.json, training/) and the registry
   entry. Never touches other versions.
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import argparse  # noqa: E402
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_headphones as th  # noqa: E402

ROOT = th.ROOT
DATA = ROOT / "datasets" / "headstate-v7"
V6_DATA = ROOT / "datasets" / "headphones-public-v6"
MODEL_ID = "headphone-detection-v7"
OUT = ROOT / MODEL_ID
RUNS = ROOT / "runs"
PAD = 114
THRESHOLDS = (0.35, 0.5, 0.65, 0.8)


def train(args) -> Path:
    from ultralytics import YOLO

    weights = ROOT / ".cache" / args.model
    model = YOLO(str(weights))  # downloads the ImageNet weights there on first use
    model.train(data=str(DATA), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=0, workers=args.workers,
                project=str(RUNS), name=MODEL_ID, exist_ok=False, seed=0, patience=10, scale=0.2, erasing=0.1, plots=True,
                fraction=args.fraction)
    return Path(model.trainer.save_dir)


def wrap(cls_onnx: Path, size: int, classes: list[str], target: Path) -> None:
    """Appends nodes turning probabilities [1, C] into end-to-end detection rows [1, C, 6]."""
    m = onnx.load(str(cls_onnx))
    g = m.graph
    probs = g.output[0].name
    c = len(classes)
    g.initializer.extend([
        numpy_helper.from_array(np.tile(np.array([[0, 0, size, size]], np.float32), (c, 1)), "hs_boxes"),
        numpy_helper.from_array(np.arange(c, dtype=np.float32).reshape(c, 1), "hs_classes"),
        numpy_helper.from_array(np.array([c, 1], np.int64), "hs_col"),
        numpy_helper.from_array(np.array([1, c, 6], np.int64), "hs_out_shape"),
    ])
    g.node.extend([
        helper.make_node("Reshape", [probs, "hs_col"], ["hs_scores"]),
        helper.make_node("Concat", ["hs_boxes", "hs_scores", "hs_classes"], ["hs_rows"], axis=1),
        helper.make_node("Reshape", ["hs_rows", "hs_out_shape"], ["detections"]),
    ])
    while len(g.output):
        g.output.pop()
    g.output.append(helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, c, 6]))
    onnx.checker.check_model(m)
    onnx.save(m, str(target))


def letterboxed(image: Image.Image, size: int) -> np.ndarray:
    """As the app: scale to fit, centre on grey 114, RGB 0-1, NCHW."""
    image = image.convert("RGB")
    s = min(size / image.width, size / image.height)
    w, h = max(1, round(image.width * s)), max(1, round(image.height * s))
    canvas = Image.new("RGB", (size, size), (PAD, PAD, PAD))
    canvas.paste(image.resize((w, h), Image.BILINEAR), ((size - w) // 2, (size - h) // 2))
    return (np.asarray(canvas, np.float32) / 255.0).transpose(2, 0, 1)[None]


def v7_probs(session, size: int, files: list[Path], classes: list[str]) -> np.ndarray:
    """[n, C] probabilities from the wrapped model (column = class id)."""
    out = np.zeros((len(files), len(classes)), np.float32)
    name = session.get_inputs()[0].name
    for i, p in enumerate(files):
        rows = session.run(None, {name: letterboxed(Image.open(p), size)})[0][0]
        out[i] = rows[:, 4]
    return out


def v6_scores(files: list[Path]) -> np.ndarray:
    """[n, 2] best v6 score per class (headphones, earbuds), as class_thresholds.py."""
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "headphone-detection-v6" / "best.pt"))
    out = np.zeros((len(files), 2))
    for i in range(0, len(files), 64):
        for j, r in enumerate(model.predict([str(p) for p in files[i:i + 64]], imgsz=640, conf=0.05, verbose=False, device=0)):
            for k, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                out[i + j, int(k)] = max(out[i + j, int(k)], s)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--model", default="yolo26n-cls.pt")
    p.add_argument("--fraction", type=float, default=1.0, help="share of the training images (a quick smoke test)")
    p.add_argument("--run", type=Path, help="score an existing run folder instead of training")
    args = p.parse_args()

    run = args.run or train(args)
    best = run / "weights" / "best.pt"
    OUT.mkdir(exist_ok=True)
    shutil.copy2(best, OUT / "best.pt")
    (OUT / "training").mkdir(exist_ok=True)
    for f in ("results.csv", "args.yaml", "confusion_matrix.png", "confusion_matrix_normalized.png", "results.png"):
        if (run / f).exists():
            shutil.copy2(run / f, OUT / "training" / f)

    from ultralytics import YOLO

    model = YOLO(str(OUT / "best.pt"))
    classes = [model.names[i] for i in range(len(model.names))]
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=th.OPSET, simplify=True, dynamic=False, batch=1))
    target = OUT / f"yolo26n-headstate-{args.imgsz}-fp32.onnx"
    wrap(exported, args.imgsz, classes, target)
    exported.unlink()

    # The wrapper keeps the probabilities: the PyTorch model on the same letterboxed tensors.
    import torch

    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    sample = sorted((DATA / "test").rglob("*.jpg"))[:: 97][:40]
    net = model.model.float().eval().cpu()
    def forward(s: Path) -> np.ndarray:
        out = net(torch.from_numpy(letterboxed(Image.open(s), args.imgsz)))
        out = out[0] if isinstance(out, (tuple, list)) else out  # eval mode: (softmax, logits)
        return out[0].numpy()

    with torch.no_grad():
        torch_probs = np.array([forward(s) for s in sample])
    onnx_probs = v7_probs(session, args.imgsz, sample, classes)
    wrap_diff = float(np.abs(torch_probs - onnx_probs).max())
    print(f"wrapped ONNX vs PyTorch, max probability difference on {len(sample)} crops: {wrap_diff:.4f}", flush=True)

    # Held-out comparison on v6's test images (same kinds as every earlier model).
    with open(V6_DATA / "crops.csv", encoding="utf-8") as f:
        kinds_of = {r["name"]: r["kind"] for r in csv.DictReader(f)}
    files = [Path(l) for l in (V6_DATA / "test.txt").read_text().splitlines() if l.strip()]
    kind = np.array([kinds_of.get(f.stem, "unknown") for f in files])
    print(f"scoring v7 and v6 on {len(files)} test images…", flush=True)
    pr = v7_probs(session, args.imgsz, files, classes)
    ci = {c: classes.index(c) for c in classes}
    device7 = np.maximum(pr[:, ci["headphones"]], pr[:, ci["earbuds"]])
    s6 = v6_scores(files)
    hit6 = (s6[:, 0] >= 0.35) | (s6[:, 1] >= 0.25)

    per_kind = {}
    for k in sorted(set(kind)):
        sel = kind == k
        positive = not k.startswith("negative")
        entry = {"images": int(sel.sum()), "v7At": {str(t): round(float((device7[sel] >= t).mean()), 3) for t in THRESHOLDS},
                 "v6": round(float(hit6[sel].mean()), 3), "positive": positive}
        per_kind[k] = entry
    # The type named, where v7 finds a device at 0.5 (top class).
    want = {"positive": "headphones", "hed-wearing-headphones": "headphones", "rf-headphones": "headphones",
            "hed-wearing-earbuds": "earbuds", "new-earbuds-real": "earbuds", "rf-earphones": "earbuds", "new-earphone-products": "earbuds"}
    named = {}
    for k, w in want.items():
        for kk in (k, f"{k}@webcam"):
            sel = (kind == kk) & (device7 >= 0.5)
            if sel.sum():
                top = np.where(pr[sel, ci["earbuds"]] > pr[sel, ci["headphones"]], "earbuds", "headphones")
                named[kk] = {"found": int(sel.sum()), "right": round(float((top == w).mean()), 3)}

    crops = th.photo_head_crops()
    photos = {}
    for name, crop in crops.items():
        row = session.run(None, {session.get_inputs()[0].name: letterboxed(crop, args.imgsz)})[0][0]
        photos[name] = {"wearing": th.PHOTO_TRUTH[name], **{classes[int(r[5])]: round(float(r[4]), 3) for r in row}}

    print(f"\n{'kind':36s}{'n':>6s}  {'v6 (eb.25)':>10s}  " + "  ".join(f"{'v7@' + str(t):>8s}" for t in THRESHOLDS))
    for k, e in per_kind.items():
        print(f"{k:36s}{e['images']:6d}  {100 * e['v6']:9.0f}%  " + "  ".join(f"{100 * e['v7At'][str(t)]:7.0f}%" for t in THRESHOLDS))
    print("\ntype named right (v7, found at 0.5):", json.dumps(named))
    print("own photos:", json.dumps(photos, indent=1))

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    results = (OUT / "training" / "results.csv").read_text().splitlines() if (OUT / "training" / "results.csv").exists() else []
    metrics = {
        "model": MODEL_ID, "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"), "task": "classify",
        "base": args.model, "imgsz": args.imgsz, "classes": classes, "dataset": json.loads((DATA / "build-report.json").read_text())["stats"],
        "wrapMaxProbabilityDifference": round(wrap_diff, 5), "lastEpoch": results[-1] if results else None,
        "testImages": per_kind, "typeNamed": named, "ownPhotos": photos,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    registry_path = ROOT / "registry.json"
    registry = json.loads(registry_path.read_text())
    registry["models"] = [m for m in registry["models"] if m["id"] != MODEL_ID]
    registry["models"].append({
        "id": MODEL_ID,
        "status": "experimental: head-state classifier (none / headphones / earbuds) on the app's head crop, like Roboflow's head-state model; the 'box' is the whole crop",
        "description": "Classifies the whole head crop instead of boxing the device: v6's images labelled from their boxes plus every head of the Roboflow head-state project with its human label. Output wrapped into the end-to-end detection format (one row per class).",
        "architecture": f"{Path(args.model).stem} (classification, ImageNet-pretrained)",
        "source": f"models/scripts/build_headstate_dataset_v7.py + train_headstate_v7.py (see {MODEL_ID}/MODEL_CARD.md)",
        "licence": next(m["licence"] for m in registry["models"] if m["id"] == "headphone-detection-v6"),
        "exportedWith": f"onnx {onnx.__version__}, opset {th.OPSET}",
        "exportedAt": metrics["trainedAt"],
        "outputFormat": "yolo26-end2end",
        "input": "square crop around the head (head, ears, neck), letterboxed",
        "classes": classes,
        "defaultVariant": f"{args.imgsz}-fp32",
        "variants": [{"id": f"{args.imgsz}-fp32", "file": f"{MODEL_ID}/{target.name}", "inputSize": args.imgsz, "precision": "fp32",
                      "bytes": target.stat().st_size, "sha256": digest}],
    })
    registry["models"].sort(key=lambda m: m["id"])
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Saved {OUT} and updated registry.json ({digest[:12]}…)")


if __name__ == "__main__":
    main()
