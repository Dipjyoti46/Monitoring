"""
Builds the training set for headphone-detection-v4: ONE model meant to do what v1 + v3 do together.

The public datasets box headphones in two ways: one box around the whole headset (Open Images,
LVIS) or one box per ear cup (most Roboflow sets). Mixed in one class, each style is "wrong" on
the other's images, so a model learns to doubt both (v3 lost over-ear photos that v1 finds). Here
both teachers fill the gaps: on every training/val image that HAS labelled headphones/earphones,
boxes that v1 or v3 find confidently (score >= 0.5) and that overlap no existing label (IoU < 0.3)
are added. Images without headphones are left exactly as they are (teachers' false alarms must not
become labels), and the test split is v3's, untouched, so results compare fairly.

    python scripts/build_headphone_dataset_v4.py

Writes models/datasets/headphones-public-v4/: copies of the images that gained teacher boxes (with
the merged labels), train/val lists (others referenced in place), v3's test list, data.yaml,
crops.csv and build-report.json.
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import csv  # noqa: E402
import json
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "datasets" / "headphones-public-v3"
OUT = ROOT / "datasets" / "headphones-public-v4"
TEACHERS = [("v1", ROOT / "headphone-detection-v1" / "best.pt", 416), ("v3", ROOT / "headphone-detection-v3" / "best.pt", 640)]
MIN_SCORE = 0.5
MAX_IOU = 0.3
# Worn headphones in head crops (Open Images), where v1 is strongest: listed twice in train, so
# v4 keeps v1's over-ear skill while learning v3's earbuds.
OVERSAMPLE = {"positive": 2, "worn-no-head-box": 2}


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_boxes(path: Path) -> list[tuple[float, float, float, float]]:
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        v = line.split()
        if len(v) == 5:
            out.append(tuple(map(float, v[1:])))
    return out


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    stats = Counter()
    with open(V3 / "crops.csv", encoding="utf-8") as f:
        kind_of = {row["name"]: row["kind"] for row in csv.DictReader(f)}
    teachers = [(name, YOLO(str(path)), size) for name, path, size in TEACHERS]
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        images = [Path(line) for line in (V3 / f"{split}.txt").read_text().splitlines() if line.strip()]
        positives = [(img, read_boxes(label_path(img))) for img in images]
        positives = [(img, boxes) for img, boxes in positives if boxes]
        added: dict[Path, list] = {}
        for name, model, size in teachers:
            for i in range(0, len(positives), 64):
                batch = positives[i : i + 64]
                for (img, boxes), r in zip(batch, model.predict([str(p) for p, _ in batch], imgsz=size, conf=MIN_SCORE, verbose=False, device=0)):
                    if not len(r.boxes):
                        continue
                    for xywhn in r.boxes.xywhn.tolist():
                        known = boxes + added.get(img, [])
                        if all(iou(xywhn, b) < MAX_IOU for b in known):
                            added.setdefault(img, []).append(tuple(xywhn))
                            stats[f"{split}: boxes added by {name}"] += 1
        lines = []
        for img in images:
            copies = OVERSAMPLE.get(kind_of.get(img.stem, ""), 1) if split == "train" else 1
            stats[f"{split}: extra copies (oversampled worn-headphone crops)"] += copies - 1
            extra = added.get(img)
            if not extra:
                lines.extend([img.as_posix()] * copies)
                continue
            # A copy of the image with the merged labels (the original datasets stay unchanged).
            name = f"{img.parent.parent.parent.name}_{img.stem}"[:180] + img.suffix.lower()
            target = OUT / "images" / split / name
            shutil.copy2(img, target)
            merged = read_boxes(label_path(img)) + extra
            (OUT / "labels" / split / f"{target.stem}.txt").write_text("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in merged))
            lines.extend([target.as_posix()] * copies)
            stats[f"{split}: images given teacher boxes"] += 1
        (OUT / f"{split}.txt").write_text("\n".join(lines) + "\n")
        stats[f"{split}: images"] = len(lines)
        stats[f"{split}: images with headphones (eligible)"] = len(positives)
        print(f"{split}: {dict((k, v) for k, v in stats.items() if k.startswith(split))}", flush=True)

    shutil.copy2(V3 / "test.txt", OUT / "test.txt")
    # Kinds for evaluation: v3's, plus the copies under their new names (same kind).
    with open(V3 / "crops.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "source"])
        for r in rows:
            w.writerow([r["name"], r["split"], r["kind"], r["boxes"], r["source"]])
    for name in ("ATTRIBUTION-lvis.csv", "ATTRIBUTION-v2-sources.csv"):
        shutil.copy2(V3 / name, OUT / name)
    (OUT / "data.yaml").write_text(
        "# Built by scripts/build_headphone_dataset_v4.py: v3's data with v1/v3 teacher boxes added on labelled images.\n"
        f"path: {OUT.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: headphones\n"
    )
    (OUT / "build-report.json").write_text(json.dumps({"stats": dict(sorted(stats.items())), "minScore": MIN_SCORE, "maxIou": MAX_IOU}, indent=2))
    print(json.dumps(dict(sorted(stats.items())), indent=2))


if __name__ == "__main__":
    main()
