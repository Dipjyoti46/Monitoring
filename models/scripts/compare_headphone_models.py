"""
Scores headphone models side by side on the same held-out images: single models, pairs run
together (found if either finds it, as the app does), and weight-averaged "soups" of two models.

    python scripts/compare_headphone_models.py [--soup headphone-detection-v1/best.pt headphone-detection-v3/best.pt 0.5 ...]

Each model runs at the input size it was trained at (training/args.yaml). Reports, per kind of
test image, the share with a detection at score >= 0.35 (found where there are headphones, false
alarms where there are none), plus our own photos. Writes runs/compare-headphones.json.
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import argparse  # noqa: E402
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script folder out
import train_headphones as th  # noqa: E402

ROOT = th.ROOT
THRESHOLD = 0.35


def scores(model: YOLO, imgsz: int, files: list[Path]) -> np.ndarray:
    out = []
    for i in range(0, len(files), 64):
        batch = files[i : i + 64]
        for r in model.predict([str(p) for p in batch], imgsz=imgsz, conf=0.05, verbose=False, device=0):
            out.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    return np.array(out)


def soup(a: Path, b: Path, weight_b: float, imgsz: int) -> YOLO:
    """Weights averaged: (1 - w) * a + w * b (same architecture, same lineage)."""
    ma, mb = YOLO(str(a)), YOLO(str(b))
    merged = copy.deepcopy(ma)
    sb = mb.model.state_dict()
    state = {}
    for k, v in ma.model.state_dict().items():
        state[k] = ((1 - weight_b) * v.float() + weight_b * sb[k].float()).to(v.dtype) if v.is_floating_point() else v
    merged.model.load_state_dict(state)
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="headphones-public-v3")
    p.add_argument("--models", nargs="*", default=["headphone-detection-v1/best.pt", "headphone-detection-v2/best.pt", "headphone-detection-v3/best.pt"])
    p.add_argument("--pairs", nargs="*", default=["headphone-detection-v1/best.pt+headphone-detection-v3/best.pt"])
    p.add_argument("--soup", nargs="*", default=[], help="triples: A B weight_of_B (evaluated at 640)")
    args = p.parse_args()

    dataset = ROOT / "datasets" / args.dataset
    files = th.test_images(dataset)
    with open(dataset / "crops.csv", encoding="utf-8") as f:
        kinds = {row["name"]: row["kind"] for row in csv.DictReader(f)}
    kind_of = np.array([kinds.get(f.stem, "unknown") for f in files])
    crops = th.photo_head_crops()

    results: dict[str, dict] = {}
    cache: dict[str, tuple[np.ndarray, dict]] = {}

    def evaluate(name: str, model: YOLO, imgsz: int):
        s = scores(model, imgsz, files)
        photos = th.photo_scores(model, imgsz, crops)
        cache[name] = (s, photos)
        print(f"scored {name} at {imgsz}", flush=True)

    for m in args.models:
        path = ROOT / m
        evaluate(m.split("/")[0].replace("headphone-detection-", ""), YOLO(str(path)), th.trained_imgsz(path, 640))
    for i in range(0, len(args.soup), 3):
        a, b, w = args.soup[i], args.soup[i + 1], float(args.soup[i + 2])
        name = f"soup({a.split('/')[0][-2:]}*{1 - w:.1f}+{b.split('/')[0][-2:]}*{w:.1f})"
        evaluate(name, soup(ROOT / a, ROOT / b, w, 640), 640)

    def summarise(s: np.ndarray, photos: dict) -> dict:
        row = {}
        for kind in sorted(set(kind_of)):
            mask = kind_of == kind
            row[kind] = {"n": int(mask.sum()), "share": round(float((s[mask] >= THRESHOLD).mean()), 3)}
        row["photos"] = {k: round(v, 2) for k, v in photos.items()}
        return row

    for name, (s, photos) in cache.items():
        results[name] = summarise(s, photos)
    for pair in args.pairs:
        a, b = (x.split("/")[0].replace("headphone-detection-", "") for x in pair.split("+"))
        sa, pa = cache[a]
        sb, pb = cache[b]
        results[f"{a}+{b}"] = summarise(np.maximum(sa, sb), {k: max(pa[k], pb[k]) for k in pa})

    names = list(results)
    print(f"\n{'test images':26s} {'n':>5s}  " + "  ".join(f"{n[:16]:>16s}" for n in names))
    for kind in results[names[0]]:
        if kind == "photos":
            continue
        n = results[names[0]][kind]["n"]
        tag = "false alarms" if kind.startswith("negative") else "found"
        print(f"{kind:26s} {n:5d}  " + "  ".join(f"{100 * results[x][kind]['share']:15.0f}%" for x in names) + f"   ({tag})")
    print("\nown photos (score)")
    for photo in results[names[0]]["photos"]:
        print(f"  {photo:26s} " + "  ".join(f"{results[x]['photos'][photo]:16.2f}" for x in names))
    (ROOT / "runs" / "compare-headphones.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
