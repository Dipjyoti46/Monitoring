"""
Export pretrained YOLO26n (COCO, 80 classes) to ONNX variants for browser inference.

    models/.venv/Scripts/python models/scripts/export_yolo26.py

Produces (git-ignored) files in models/general-detection-v1/ and rewrites the matching entry in
models/registry.json (committed) with each file's size and SHA-256, so the frontend can verify
what it loads and model versions stay out of frontend code.

Variants (the spec asks to compare formats rather than assume the smallest is best):
  640-fp32   reference accuracy
  640-fp16   weights in fp16, fp32 inputs/outputs (half the download)
  640-int8   dynamic int8 weight quantisation (smallest; accuracy must be checked)
  416-fp32   smaller input: ~2.4x less compute per frame
  320-fp32   smallest input: fastest, weakest on small/distant objects

Licence: Ultralytics YOLO26 weights and code are AGPL-3.0. Commercial closed-source use needs an
Ultralytics Enterprise licence (see docs/model-research.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO
from ultralytics import __version__ as ultralytics_version

MODELS_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = MODELS_DIR / ".cache"
MODEL_ID = "general-detection-v1"
OUT_DIR = MODELS_DIR / MODEL_ID
REGISTRY = MODELS_DIR / "registry.json"
OPSET = 17  # widely supported by onnxruntime-web (WASM and WebGPU)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph

    def dims(value):
        return [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim]

    return {
        "inputs": {i.name: dims(i) for i in graph.input},
        "outputs": {o.name: dims(o) for o in graph.output},
        "opset": max(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
    }


def export_fp32(weights: Path, imgsz: int, force: bool) -> Path:
    target = OUT_DIR / f"yolo26n-{imgsz}-fp32.onnx"
    if target.exists() and not force:
        # Reuse: keeps file hashes (and the reference detections made from them) stable.
        check_end2end(target)
        return target
    model = YOLO(str(weights))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=OPSET,
            simplify=True,
            dynamic=False,
            batch=1,
            # nms=False selects YOLO26's NMS-free end-to-end head (output [1, 300, 6]). With the
            # default (None), Ultralytics 8.4 exports the raw one-to-many head [1, 84, N] instead,
            # which would need NMS in JavaScript.
            nms=False,
        )
    )
    shutil.move(str(exported), target)
    check_end2end(target)
    return target


def check_end2end(path: Path) -> None:
    """The frontend decodes exactly [1, 300, 6]; refuse to register anything else."""
    outputs = describe(path)["outputs"]
    shapes = list(outputs.values())
    if len(shapes) != 1 or shapes[0] != [1, 300, 6]:
        raise SystemExit(f"{path.name}: expected one output of shape [1, 300, 6], got {outputs}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 416, 320])
    parser.add_argument("--force", action="store_true", help="re-export fp32 files that already exist")
    args = parser.parse_args()

    CACHE_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    weights = CACHE_DIR / "yolo26n.pt"
    if not weights.exists():
        # Ultralytics downloads named weights from its GitHub releases into the working directory.
        downloaded = Path(YOLO("yolo26n.pt").ckpt_path)
        shutil.move(str(downloaded), weights)

    names = YOLO(str(weights)).names  # {0: 'person', ..., 67: 'cell phone', ...}

    files: dict[str, Path] = {}
    for size in args.sizes:
        files[f"{size}-fp32"] = export_fp32(weights, size, args.force)

    base = files.get("640-fp32")
    if base:
        fp16_path = OUT_DIR / "yolo26n-640-fp16.onnx"
        # onnxruntime's converter: onnxconverter-common's produced a Resize cast with mismatched
        # types that ONNX Runtime Web refused to load.
        fp16 = convert_float_to_float16(onnx.load(str(base)), keep_io_types=True)
        onnx.save(fp16, str(fp16_path))
        ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])  # must load
        check_end2end(fp16_path)
        files["640-fp16"] = fp16_path

        int8_path = OUT_DIR / "yolo26n-640-int8.onnx"
        quantize_dynamic(str(base), str(int8_path), weight_type=QuantType.QUInt8)
        check_end2end(int8_path)
        files["640-int8"] = int8_path

    variants = []
    for key, path in files.items():
        size, precision = key.split("-")
        info = describe(path)
        variants.append(
            {
                "id": key,
                "file": f"{MODEL_ID}/{path.name}",
                "inputSize": int(size),
                "precision": precision,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                **info,
            }
        )
        print(f"{path.name:28s} {path.stat().st_size / 1e6:6.2f} MB  in={info['inputs']} out={info['outputs']}")

    registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {"models": []}
    registry["models"] = [m for m in registry["models"] if m["id"] != MODEL_ID]
    registry["models"].append(
        {
            "id": MODEL_ID,
            "description": "Pretrained YOLO26n (COCO). Used for person and mobile phone detection.",
            "architecture": "yolo26n",
            "source": "https://huggingface.co/Ultralytics/YOLO26 (yolo26n.pt)",
            "licence": "AGPL-3.0 (Ultralytics). Commercial closed-source use requires an Ultralytics Enterprise licence.",
            "exportedWith": f"ultralytics {ultralytics_version}, opset {OPSET}",
            "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            # End-to-end (NMS-free) head: output [1, 300, 6] = x1, y1, x2, y2, score, class,
            # in letterboxed input pixels.
            "outputFormat": "yolo26-end2end",
            "classes": [names[i] for i in sorted(names)],
            "defaultVariant": "640-fp32",
            "variants": variants,
        }
    )
    registry["models"].sort(key=lambda m: m["id"])
    REGISTRY.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"Updated {REGISTRY}")


if __name__ == "__main__":
    main()
