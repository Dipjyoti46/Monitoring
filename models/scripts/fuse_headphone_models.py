"""
Fuses headphone-detection-v1 with a 640 model (v3 by default, or v5 / v6) into ONE ONNX model,
headphone-detection-v1v3 / -v1v5 / -v1v6: one file, one input, one output, one inference call, that does
exactly what running both does.

Inside the graph the 640x640 head crop goes to v3 as it is, and resized to 416x416 to v1 (the
size v1 was trained at; resizing a 640 letterbox equals letterboxing at 416). v1's boxes are
scaled back to 640 pixels and both box lists are concatenated: output [1, 600, 6] (x1, y1, x2,
y2, score, class), the same end-to-end format the app decodes. Nothing is retrained, so nothing
v1 or v3 could do is lost; the app removes duplicate boxes of the same object.

    python scripts/fuse_headphone_models.py                  # v1 + v3 -> headphone-detection-v1v3
    python scripts/fuse_headphone_models.py --second v5      # v1 + v5 -> headphone-detection-v1v5
    python scripts/fuse_headphone_models.py --second v6      # v1 + v6 -> headphone-detection-v1v6

v5 and v6 have two classes (0 headphones, 1 earbuds); v1's one class is 0 "headphones", so its boxes keep
their meaning (v1 finds over-ear headphones; it rarely finds earbuds).

Writes models/headphone-detection-v1<second>/ (ONNX, metrics.json) and the registry entry, after
checking on the held-out test set that the fused model finds what the two models find.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, compose, helper, numpy_helper
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "headphone-detection-v1" / "yolo26n-headphones-416-fp32.onnx"
DATASET = ROOT / "datasets" / "headphones-public-v3"
SECOND = {
    "v3": {
        "status": "experimental: v1 and v3 fused into one ONNX model (no retraining); does what v1 + v3 together do. Optional in the app",
        "description": "headphone-detection-v1 (over-ear) and headphone-detection-v3 (earbuds) in one graph: v3 on the 640 crop, v1 on it resized to 416, boxes concatenated (one class: headphones).",
    },
    "v5": {
        "status": "experimental: v1 and v5 fused into one ONNX model (no retraining); does what v1 + v5 together do: v1's steady over-ear detection, v5's earbuds (two classes)",
        "description": "headphone-detection-v1 (over-ear headphones) and headphone-detection-v5 (headphones and earbuds, two classes) in one graph: v5 on the 640 crop, v1 on it resized to 416, boxes concatenated (v1's boxes as class 0, headphones).",
    },
    "v6": {
        "status": "experimental: v1 and v6 fused into one ONNX model (no retraining); does what v1 + v6 together do: v1's steady over-ear detection, v6's headphones and earbuds (two classes)",
        "description": "headphone-detection-v1 (over-ear headphones) and headphone-detection-v6 (headphones and earbuds, two classes) in one graph: v6 on the 640 crop, v1 on it resized to 416, boxes concatenated (v1's boxes as class 0, headphones).",
    },
}
# Set in main() from --second.
V3 = MODEL_ID = OUT = None
SIZE, V1_SIZE = 640, 416
THRESHOLD = 0.35


def fuse() -> onnx.ModelProto:
    v1 = compose.add_prefix(onnx.load(str(V1)), "v1_")
    v3 = compose.add_prefix(onnx.load(str(V3)), "v3_")
    scale = SIZE / V1_SIZE
    inits = [
        numpy_helper.from_array(np.array([1, 3, V1_SIZE, V1_SIZE], dtype=np.int64), "fuse_v1_size"),
        numpy_helper.from_array(np.array([scale, scale, scale, scale, 1, 1], dtype=np.float32).reshape(1, 1, 6), "fuse_v1_scale"),
    ]
    nodes = [
        helper.make_node("Identity", ["images"], ["v3_images"], name="fuse_to_v3"),
        # Linear downscale 640 -> 416 for v1 (opset 17 has no antialias option; checked below).
        helper.make_node("Resize", ["images", "", "", "fuse_v1_size"], ["v1_images"], name="fuse_to_v1", mode="linear"),
        *v1.graph.node,
        *v3.graph.node,
        helper.make_node("Mul", ["v1_output0", "fuse_v1_scale"], ["v1_output0_640"], name="fuse_v1_boxes_to_640"),
        helper.make_node("Concat", ["v1_output0_640", "v3_output0"], ["output0"], name="fuse_concat", axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "headphones_v1_v3_fused",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 600, 6])],
        initializer=[*inits, *v1.graph.initializer, *v3.graph.initializer],
        value_info=[*v1.graph.value_info, *v3.graph.value_info],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="fuse_headphone_models.py")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def letterbox(image: Image.Image, size: int) -> np.ndarray:
    s = min(size / image.width, size / image.height)
    w, h = round(image.width * s), round(image.height * s)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((w, h), Image.BILINEAR), ((size - w) // 2, (size - h) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def best_score(session: ort.InferenceSession, tensor: np.ndarray) -> float:
    out = session.run(None, {"images": tensor})[0][0]
    return float(out[:, 4].max())


def check(fused_path: Path) -> dict:
    """Fused model vs v1 and v3 run separately (each at its own size), same images."""
    opts = ["CPUExecutionProvider"]
    s1, s3, sf = (ort.InferenceSession(str(p), providers=opts) for p in (V1, V3, fused_path))
    files = [Path(line) for line in (DATASET / "test.txt").read_text().splitlines() if line.strip()]
    with open(DATASET / "crops.csv", encoding="utf-8") as f:
        kinds = {r["name"]: r["kind"] for r in csv.DictReader(f)}
    rows = []
    for i, path in enumerate(files):
        image = Image.open(path).convert("RGB")
        t640 = letterbox(image, SIZE)
        pair = max(best_score(s1, letterbox(image, V1_SIZE)), best_score(s3, t640))
        rows.append((kinds.get(path.stem, "unknown"), pair, best_score(sf, t640)))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(files)} test images", flush=True)
    kinds_seen = sorted({k for k, _, _ in rows})
    per_kind = {}
    for kind in kinds_seen:
        p = np.array([r[1] for r in rows if r[0] == kind])
        f = np.array([r[2] for r in rows if r[0] == kind])
        per_kind[kind] = {"images": len(p), "pair": round(float((p >= THRESHOLD).mean()), 3), "fused": round(float((f >= THRESHOLD).mean()), 3)}
    pair_hit = np.array([r[1] >= THRESHOLD for r in rows])
    fused_hit = np.array([r[2] >= THRESHOLD for r in rows])
    return {
        "testImages": len(rows),
        "sameDecision": round(float((pair_hit == fused_hit).mean()), 4),
        "maxScoreDifference": round(float(max(abs(r[1] - r[2]) for r in rows)), 3),
        "medianScoreDifference": round(float(np.median([abs(r[1] - r[2]) for r in rows])), 4),
        "perKind": per_kind,
    }


def main() -> None:
    global V3, MODEL_ID, OUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--second", choices=sorted(SECOND), default="v3", help="the 640 model fused with v1")
    args = parser.parse_args()
    V3 = ROOT / f"headphone-detection-{args.second}" / "yolo26n-headphones-640-fp32.onnx"
    MODEL_ID = f"headphone-detection-v1{args.second}"
    OUT = ROOT / MODEL_ID
    OUT.mkdir(exist_ok=True)
    target = OUT / f"yolo26n-headphones-v1{args.second}-{SIZE}-fp32.onnx"
    onnx.save(fuse(), str(target))
    print(f"wrote {target.name} ({target.stat().st_size / 1e6:.1f} MB); checking against v1 + {args.second} on the test set…", flush=True)
    result = check(target)
    print(json.dumps(result, indent=2))
    if result["sameDecision"] < 0.99:
        sys.exit(f"The fused model disagrees with v1 + {args.second} on more than 1% of test images; not registering it.")

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    metrics = {"model": MODEL_ID, "fusedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"), "parts": [str(V1.relative_to(ROOT)), str(V3.relative_to(ROOT))], "check": result}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    registry_path = ROOT / "registry.json"
    registry = json.loads(registry_path.read_text())
    classes = next(m["classes"] for m in registry["models"] if m["id"] == f"headphone-detection-{args.second}")
    registry["models"] = [m for m in registry["models"] if m["id"] != MODEL_ID]
    registry["models"].append({
        "id": MODEL_ID,
        "status": SECOND[args.second]["status"],
        "description": SECOND[args.second]["description"],
        "architecture": "2 x yolo26n (fused graph)",
        "source": f"models/scripts/fuse_headphone_models.py --second {args.second} (see {MODEL_ID}/MODEL_CARD.md)",
        "licence": f"as headphone-detection-v1 and -{args.second}",
        "exportedWith": f"onnx {onnx.__version__}, opset 17",
        "exportedAt": metrics["fusedAt"],
        "outputFormat": "yolo26-end2end",
        "input": "square crop around the head (head, ears, neck), letterboxed",
        "classes": classes,
        "defaultVariant": f"{SIZE}-fp32",
        "variants": [{"id": f"{SIZE}-fp32", "file": f"{MODEL_ID}/{target.name}", "inputSize": SIZE, "precision": "fp32",
                      "bytes": target.stat().st_size, "sha256": digest}],
    })
    registry["models"].sort(key=lambda m: m["id"])
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Registered {MODEL_ID} ({digest[:12]}…)")


if __name__ == "__main__":
    main()
