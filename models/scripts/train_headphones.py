"""
Trains a headphone detector: YOLO26n with one class, "headphones" (any headphones, headset or
earphones worn on or around the head). Needs a CUDA build of PyTorch.

    python scripts/train_headphones.py                                   # headphone-detection-v1
    python scripts/train_headphones.py --model headphone-detection-v2 --epochs 40 --baseline headphone-detection-v1/best.pt
    python scripts/train_headphones.py --skip-train --run runs/headphone-detection-v1   # evaluate/export only
    python scripts/train_headphones.py --resume runs/headphone-detection-v1 --workers 0   # continue after a crash

Models (see MODELS below):
  headphone-detection-v1  from COCO yolo26n.pt, on Open Images head crops (build_headphone_dataset.py)
  headphone-detection-v2  from v1, on those crops + Roboflow Universe earphone/earbud/headphone
                          datasets (build_headphone_dataset_v2.py)

Each result is kept on its own in models/<model>/ (weights for further fine-tuning, ONNX for the
browser, test results, training curves) and listed in registry.json. --baseline scores an older
model on the same test set, for a direct before/after comparison.
"""
from __future__ import annotations

import os

# Never let Ultralytics pip-install packages by itself: with a CUDA torch it tries to add
# onnxruntime-gpu[cuda] (several GB, unpacked in %TEMP% on C:) just to run an ONNX file. The CPU
# onnxruntime already installed is enough. Must be set before importing ultralytics.
os.environ["YOLO_AUTOINSTALL"] = "false"

import argparse  # noqa: E402
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics import __version__ as ultralytics_version

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TEST_PHOTOS = ROOT.parent / "test-assets" / "images"
OPSET = 17
THRESHOLDS = (0.25, 0.35, 0.5, 0.65)
OI_LICENCE = "Open Images (annotations CC BY 4.0, images CC BY 2.0 as listed)"

MODELS = {
    "headphone-detection-v1": {
        "dataset": "headphones-public-v1",
        "init": ".cache/yolo26n.pt",
        "patience": 25,
        "status": "experimental: trained on public data only (finds over-ear headphones, misses most earbuds and wired earphones). Used by the app inside headphone-detection-v1v3 (the default, fused with v3); also selectable on its own or as v1 + v3",
        "description": "YOLO26n fine-tuned on Open Images head crops: headphones, headsets and earphones worn on or around the head (one class).",
        "source": "models/scripts/train_headphones.py on datasets/headphones-public-v1 (Open Images V7, see headphone-detection-v1/MODEL_CARD.md)",
        "licence": f"AGPL-3.0 (Ultralytics). Training images: {OI_LICENCE}.",
    },
    "headphone-detection-v2": {
        "dataset": "headphones-public-v2",
        "init": "headphone-detection-v1/best.pt",
        "patience": 15,
        "status": "experimental: trained on public data only (Open Images + Roboflow Universe); adds wired earphones and earbuds. Optional in the app (Detection settings), superseded by v3",
        "description": "YOLO26n fine-tuned from headphone-detection-v1 on Open Images head crops plus Roboflow Universe earphone, earbud and headphone datasets: headphones, headsets, wired earphones and earbuds (one class).",
        "source": "models/scripts/train_headphones.py on datasets/headphones-public-v2 (see headphone-detection-v2/MODEL_CARD.md)",
        "licence": f"AGPL-3.0 (Ultralytics). Training images: {OI_LICENCE}; Roboflow Universe datasets (CC BY 4.0, see datasets/headphones-public-v2/ATTRIBUTION.csv).",
    },
    "headphone-detection-v3": {
        "dataset": "headphones-public-v3",
        "init": "headphone-detection-v2/best.pt",
        "patience": 12,
        "status": "experimental: trained on public data only (Open Images + Roboflow Universe + LVIS); input 640 for small earbuds. Used by the app inside headphone-detection-v1v3 (the default, fused with v1; head crop)",
        "description": "YOLO26n fine-tuned from headphone-detection-v2 at input 640 on v2's data plus LVIS v1 earphone/headset photos and verified earphone-free earring photos: headphones, headsets, wired earphones and earbuds (one class).",
        "source": "models/scripts/train_headphones.py on datasets/headphones-public-v3 (see headphone-detection-v3/MODEL_CARD.md)",
        "licence": f"AGPL-3.0 (Ultralytics). Training images: {OI_LICENCE}; Roboflow Universe datasets (CC BY 4.0); LVIS annotations (CC BY 4.0) on COCO images (Flickr licences). See datasets/headphones-public-v3/ATTRIBUTION-*.csv.",
    },
}


MODELS["headphone-detection-v4"] = {
    "dataset": "headphones-public-v4",
    "init": "headphone-detection-v3/best.pt",
    "patience": 12,
    "status": "experimental: one model for headphones and earbuds, replacing v1 + v3 together (v3's data, v1/v3 teacher boxes on labelled images, worn-headphone crops oversampled); input 640. Optional in the app; on a live webcam it missed what v1 + v3 found, so the default is v1 + v3 (fused as headphone-detection-v1v3)",
    "description": "YOLO26n fine-tuned from headphone-detection-v3 at input 640 on v3's data, with boxes from v1 and v3 added where labels were missing (both box styles: whole headset and per ear cup), and worn-headphone head crops shown twice: headphones, headsets, wired earphones and earbuds (one class).",
    "source": "models/scripts/train_headphones.py on datasets/headphones-public-v4 (see headphone-detection-v4/MODEL_CARD.md)",
    "licence": MODELS["headphone-detection-v3"]["licence"],
}


MODELS["headphone-detection-v5"] = {
    "dataset": "headphones-public-v5",
    "init": "headphone-detection-v3/best.pt",
    "patience": 10,
    "classes": ["headphones", "earbuds"],
    "status": "experimental: two classes (headphones, earbuds) from all earbud and headphone datasets under one label scheme (CLIP-checked), with webcam-quality copies and ear close-ups; input 640",
    "description": "YOLO26n fine-tuned from headphone-detection-v3 at input 640 on every Open Images, LVIS and Roboflow earbud/headphone set, re-labelled into two classes: headphones (over-ear, on-ear, headsets) and earbuds (wired and wireless, in the ear). Adds webcam-quality copies and ear close-ups for the ear check.",
    "source": "models/scripts/train_headphones.py on datasets/headphones-public-v5 (see headphone-detection-v5/MODEL_CARD.md)",
    "licence": MODELS["headphone-detection-v3"]["licence"],
}


MODELS["headphone-detection-v6"] = {
    "dataset": "headphones-public-v6",
    "init": "headphone-detection-v5/best.pt",
    "patience": 10,
    "classes": ["headphones", "earbuds"],
    "status": "experimental: v5's data plus five more Roboflow projects (earbud/headphone products, real-world earbuds, worn-head crops with confirmed device boxes); two classes; input 640",
    "description": "YOLO26n fine-tuned from headphone-detection-v5 at input 640 on v5's data plus five Roboflow projects added 2026-12-01 (flexx earphone-detection, fadwa headphones-earbuds, s-workspace earphones-detection, saakshi earphones, just-a-guy headphone-earphone-detection-v2 as head crops): headphones and earbuds (two classes).",
    "source": "models/scripts/train_headphones.py on datasets/headphones-public-v6 (see headphone-detection-v6/MODEL_CARD.md)",
    "licence": MODELS["headphone-detection-v3"]["licence"] + " Added 2026-12-01: Roboflow Universe datasets under CC BY 4.0 and public domain (see datasets/headphones-public-v6/build-report.json).",
}


MODELS["headphone-detection-v8"] = {
    "dataset": "headphones-public-v8",
    "init": "headphone-detection-v6/best.pt",
    "patience": 10,
    "classes": ["headphones", "earbuds"],
    "status": "experimental: v6 fine-tuned with small-scale copies (earbuds 6-20 camera pixels, at the size the app's head crop and ear close-up give them), plus headphone and device-free copies made the same way; two classes; input 640",
    "description": "YOLO26n fine-tuned from headphone-detection-v6 at input 640 on v6's data plus small-scale copies made like webcam head crops and ear close-ups (scripts/build_headphone_dataset_v8.py): headphones and earbuds (two classes).",
    "source": "models/scripts/train_headphones.py on datasets/headphones-public-v8 (see headphone-detection-v8/MODEL_CARD.md)",
    "licence": MODELS["headphone-detection-v6"]["licence"],
}


def trained_imgsz(weights: Path, default: int) -> int:
    """Input size a saved model was trained at (from its training/args.yaml), for fair baselines."""
    args = weights.parent / "training" / "args.yaml"
    if args.exists():
        for line in args.read_text().splitlines():
            if line.startswith("imgsz:"):
                return int(line.split(":")[1])
    return default

# Our own photos (test-assets/images): does the candidate wear headphones/earphones?
PHOTO_TRUTH = {
    "headphones-on-ears": True,
    "headphones-around-neck": True,
    "wired-earphones-frontal": True,
    "wired-earphones-side": True,
    "no-accessory": False,
    "phone-in-hand-webcam": False,
    "phone-in-hand-desk": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(args, model_id: str, cfg: dict) -> Path:
    if args.resume:
        # Continue an interrupted run from its last saved epoch. Only memory-related settings may
        # change (Ultralytics keeps the effective batch of 64 by accumulating gradients).
        model = YOLO(str(args.resume / "weights" / "last.pt"))
        model.train(resume=True, workers=args.workers, batch=args.batch)
        return Path(model.trainer.save_dir)
    model = YOLO(str(ROOT / cfg["init"]))
    model.train(
        data=str(ROOT / "datasets" / cfg["dataset"] / "data.yaml"),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=0,
        workers=args.workers,
        project=str(RUNS),
        name=model_id,
        seed=0,
        patience=cfg["patience"],
        plots=True,
    )
    return Path(model.trainer.save_dir)


def test_images(dataset: Path) -> list[Path]:
    """The test split: a folder (images/test) or a list file (test.txt) named in data.yaml."""
    listed = dataset / "test.txt"
    if listed.exists():
        return [Path(line) for line in listed.read_text().splitlines() if line.strip()]
    return sorted((dataset / "images" / "test").glob("*.jpg"))


def image_level(model: YOLO, imgsz: int, dataset: Path) -> dict:
    """Per test image: is anything detected? Detection rate where there are headphones, false alarms elsewhere."""
    with open(dataset / "crops.csv", encoding="utf-8") as f:
        kinds = {row["name"]: row["kind"] for row in csv.DictReader(f)}
    files = test_images(dataset)
    best: dict[str, float] = {}
    for i in range(0, len(files), 64):
        batch = files[i : i + 64]
        for path, r in zip(batch, model.predict([str(p) for p in batch], imgsz=imgsz, conf=0.05, verbose=False, device=0)):
            best[path.stem] = float(r.boxes.conf.max()) if len(r.boxes) else 0.0
    groups: dict[str, list[float]] = {}
    for name, score in best.items():
        groups.setdefault(kinds.get(name, "unknown"), []).append(score)
    out = {}
    for kind, scores in sorted(groups.items()):
        s = np.array(scores)
        positive = not kind.startswith("negative")
        out[kind] = {
            "images": len(s),
            ("detectedAt" if positive else "falseAlarmAt"): {str(t): round(float((s >= t).mean()), 3) for t in THRESHOLDS},
        }
    return out


def photo_head_crops() -> dict[str, Image.Image]:
    """Head crops of our own test photos, from the largest YOLO26n person box (top square)."""
    people = YOLO(str(ROOT / "general-detection-v1" / "yolo26n-640-fp32.onnx"), task="detect")
    crops = {}
    for name in PHOTO_TRUTH:
        image = Image.open(TEST_PHOTOS / f"{name}.jpg").convert("RGB")
        boxes = people.predict(image, conf=0.5, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
        if not boxes:
            continue
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        side = (x2 - x1) * 0.75
        cx = (x1 + x2) / 2
        crops[name] = image.crop((max(0, cx - side / 2), max(0, y1 - side * 0.05), min(image.width, cx + side / 2), min(image.height, y1 + side * 0.95)))
    return crops


def photo_scores(model: YOLO, imgsz: int, crops: dict[str, Image.Image]) -> dict[str, float]:
    out = {}
    for name, crop in crops.items():
        r = model.predict(crop, imgsz=imgsz, conf=0.05, verbose=False, device=0)[0]
        out[name] = round(float(r.boxes.conf.max()) if len(r.boxes) else 0.0, 3)
    return out


def letterbox(image: Image.Image, size: int) -> np.ndarray:
    scale = min(size / image.width, size / image.height)
    w, h = round(image.width * scale), round(image.height * scale)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((w, h), Image.BILINEAR), ((size - w) // 2, (size - h) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def export_onnx(best: Path, imgsz: int, out: Path) -> Path:
    target = out / f"yolo26n-headphones-{imgsz}-fp32.onnx"
    exported = Path(YOLO(str(best)).export(format="onnx", imgsz=imgsz, opset=OPSET, simplify=True, dynamic=False, batch=1, nms=False))
    shutil.move(str(exported), target)
    outputs = [[d.dim_value for d in o.type.tensor_type.shape.dim] for o in onnx.load(str(target)).graph.output]
    if outputs != [[1, 300, 6]]:
        raise SystemExit(f"{target.name}: expected one output [1, 300, 6] (end-to-end head), got {outputs}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="headphone-detection-v1", choices=sorted(MODELS))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--run", type=Path, help="existing training run directory (with --skip-train)")
    parser.add_argument("--resume", type=Path, help="interrupted training run directory to continue")
    parser.add_argument("--baseline", type=Path, nargs="*", default=[], help="older weights (.pt) to score on the same test set (each at its own input size)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: install the CUDA build of PyTorch (see models/README.md)")

    model_id, cfg = args.model, MODELS[args.model]
    dataset = ROOT / "datasets" / cfg["dataset"]
    out = ROOT / model_id
    run = args.run if args.skip_train else train(args, model_id, cfg)
    best = run / "weights" / "best.pt"
    out.mkdir(exist_ok=True)
    model = YOLO(str(best))

    # 1. Box metrics on the held-out test split.
    # workers as for training: each data-loader worker loads torch's CUDA libraries, and on this
    # laptop 8 of them exhaust the page file (Windows error 1455).
    m = model.val(data=str(dataset / "data.yaml"), split="test", imgsz=args.imgsz, batch=args.batch, device=0,
                  workers=args.workers, project=str(RUNS), name=f"{model_id}-test", exist_ok=True, plots=True, verbose=False)
    box = {"precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3),
           "mAP50": round(float(m.box.map50), 3), "mAP50-95": round(float(m.box.map), 3)}
    print("test boxes:", box)

    # 2. Per image: detection rate where there are headphones, false-alarm rate where there are none.
    crops = image_level(model, args.imgsz, dataset)
    print("test images:", json.dumps(crops, indent=1))

    # 3. Our own photos (head crops), PyTorch and the exported ONNX model.
    onnx_path = export_onnx(best, args.imgsz, out)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    head_crops = photo_head_crops()
    scores = photo_scores(model, args.imgsz, head_crops)
    photos = {}
    for name, crop in head_crops.items():
        onnx_score = float(session.run(None, {session.get_inputs()[0].name: letterbox(crop, args.imgsz)})[0][0][:, 4].max())
        photos[name] = {"wearing": PHOTO_TRUTH[name], "score": scores[name], "onnxScore": round(onnx_score, 3)}
        print(f"{name:26s} wearing={PHOTO_TRUTH[name]!s:5s}  score {scores[name]:.2f}  onnx {onnx_score:.2f}")

    # 4. Older models on exactly the same tests, each at the input size it was trained at.
    baselines = []
    for weights in args.baseline:
        path = weights if weights.is_absolute() else ROOT / weights
        size = trained_imgsz(path, args.imgsz)
        old = YOLO(str(path))
        baselines.append({"weights": str(weights), "imgsz": size, "testImages": image_level(old, size, dataset),
                          "ownPhotos": photo_scores(old, size, head_crops)})
        print("baseline:", json.dumps(baselines[-1], indent=1))
    baseline = baselines[0] if len(baselines) == 1 else (baselines or None)

    # 5. Keep everything on its own.
    shutil.copy2(best, out / "best.pt")
    training = out / "training"
    training.mkdir(exist_ok=True)
    for name in ("args.yaml", "results.csv", "results.png", "BoxPR_curve.png", "BoxF1_curve.png", "confusion_matrix.png"):
        if (run / name).exists():
            shutil.copy2(run / name, training / name)
    build_report = json.loads((dataset / "build-report.json").read_text())
    metrics = {
        "model": model_id,
        "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ultralytics": ultralytics_version,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "imgsz": args.imgsz,
        "dataset": build_report["stats"],
        "testBoxes": box,
        "testImages": crops,
        "ownPhotos": photos,
        **({"baseline": baseline} if baseline else {}),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    registry_path = ROOT / "registry.json"
    registry = json.loads(registry_path.read_text())
    registry["models"] = [x for x in registry["models"] if x["id"] != model_id]
    registry["models"].append({
        "id": model_id,
        "status": cfg["status"],
        "description": cfg["description"],
        "architecture": "yolo26n",
        "source": cfg["source"],
        "licence": cfg["licence"],
        "exportedWith": f"ultralytics {ultralytics_version}, opset {OPSET}",
        "exportedAt": metrics["trainedAt"],
        "outputFormat": "yolo26-end2end",
        "input": "square crop around the head (head, ears, neck), letterboxed",
        "classes": cfg.get("classes", ["headphones"]),
        "defaultVariant": f"{args.imgsz}-fp32",
        "variants": [{
            "id": f"{args.imgsz}-fp32",
            "file": f"{model_id}/{onnx_path.name}",
            "inputSize": args.imgsz,
            "precision": "fp32",
            "bytes": onnx_path.stat().st_size,
            "sha256": sha256(onnx_path),
        }],
    })
    registry["models"].sort(key=lambda x: x["id"])
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Saved {out} and updated {registry_path.name}")


if __name__ == "__main__":
    main()
