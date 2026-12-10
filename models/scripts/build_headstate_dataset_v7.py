"""
Builds the training set for headphone-detection-v7, a head-STATE classifier: it looks at the
app's whole head crop and answers none / headphones / earbuds, instead of drawing a box around a
device that can be 10 px wide. This is the Roboflow "Headphone-Earphone-Detection v2" idea (a box
around the head, labelled wearing-headphones / wearing-earphones / not-wearing), on our framing.

    python scripts/build_headstate_dataset_v7.py     # needs datasets/headphones-public-v6 and roboflow-raw/new_*

Output: datasets/headstate-v7/{train,val,test}/{earbuds,headphones,none}/*.jpg (Ultralytics
classification layout; images hard-linked where possible).

Labels:
- Every v6 image (head crops, ear close-ups, device crops, bare ears, negatives) gets the class of
  its boxes: none without boxes, headphones / earbuds when all its boxes are of that class. Images
  with both classes are left out (one label per image), and so are whole-room photos with tiny
  earbuds (new-earbuds-real), whose close-ups are kept.
- v6's pseudo-labelled head crops (hed-*) are replaced by ALL heads of the head-state project, with
  their human labels (v6 had to leave out heads where no model found the device). Versions v1i,
  v2i and v3i are merged (same photo kept once; a photo in any version's test split never trains),
  each head in the app's framing plus two jittered framings, half with a webcam-quality copy.
- Test = v6's test images (same kinds, so v7 and v6 are scored on the same images); hed-* test
  heads use their human labels.
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import csv  # noqa: E402
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_headphone_dataset_v5 as v5  # noqa: E402
import build_headphone_dataset_v6 as v6  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "datasets" / "headphones-public-v6"
OUT = ROOT / "datasets" / "headstate-v7"
CLASSES = ("earbuds", "headphones", "none")  # Ultralytics sorts class folders by name
HEAD_VERSIONS = ["new_Headphone-Earphone-Detection_v2.v3i", "new_Headphone-Earphone-Detection_v2.v2i", "new_Headphone-Earphone-Detection_v2.v1i"]
STATE = {"wearing-earphones": "earbuds", "wearing-headphones": "headphones", "not-wearing": "none"}
HED_TEST = {"hed-wearing-earbuds": "earbuds", "hed-wearing-headphones": "headphones", "negative-hed-not-wearing": "none"}
SKIP_KINDS = {"new-earbuds-real"}  # whole room photos with tiny earbuds (their close-ups are kept)
MIN_HEAD_PX = 40
JITTERED = 2
rng = random.Random(7)


def put(src_or_image, split: str, cls: str, name: str, stats: Counter) -> None:
    dst = OUT / split / cls / f"{name}.jpg"
    if isinstance(src_or_image, Image.Image):
        src_or_image.convert("RGB").save(dst, "JPEG", quality=92)
    else:
        try:
            os.link(src_or_image, dst)
        except OSError:
            shutil.copy2(src_or_image, dst)
    stats[f"{split}/{cls}"] += 1


def framed(image: Image.Image, box, scale: float, dx: float, down: float) -> Image.Image | None:
    """A square of `scale` x the head, shifted dx (of the side) and `down` x the head height, kept inside the frame."""
    W, H = image.size
    cx, cy, bw, bh = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    side = min(scale * max(bw, bh), W, H)
    if max(bw, bh) < MIN_HEAD_PX:
        return None
    x1 = min(max(0, cx + dx * side - side / 2), W - side)
    y1 = min(max(0, cy + down * bh - side / 2), H - side)
    return image.crop((round(x1), round(y1), round(x1 + side), round(y1 + side)))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (OUT / split / cls).mkdir(parents=True)
    stats: Counter = Counter()
    with open(V6 / "crops.csv", encoding="utf-8") as f:
        kinds = {r["name"]: r["kind"] for r in csv.DictReader(f)}

    # 1. v6's images, labelled from their boxes.
    for split in ("train", "val", "test"):
        for line in (V6 / f"{split}.txt").read_text().splitlines():
            if not line.strip():
                continue
            path = Path(line)
            kind = kinds.get(path.stem, "unknown")
            base = kind.split("@")[0]
            if split == "test" and base in HED_TEST:
                put(path, split, HED_TEST[base], path.stem, stats)
                continue
            if base.startswith("hed-") or base in SKIP_KINDS:
                stats[f"{split}: v6 {base} left out"] += 1
                continue
            label = Path(str(path).replace("\\", "/").replace("/images/", "/labels/")).with_suffix(".txt")
            classes = {int(l.split()[0]) for l in (label.read_text().splitlines() if label.exists() else []) if l.strip()}
            if len(classes) > 1:
                stats[f"{split}: v6 images with both classes left out"] += 1
                continue
            cls = "none" if not classes else ("headphones" if classes == {v5.HEADPHONES} else "earbuds")
            put(path, split, cls, path.stem, stats)

    # 2. All heads of the head-state project (train/val), with their human labels.
    test_originals: set[str] = set()
    for folder in HEAD_VERSIONS:
        for split, img, _ in v6.load(v6.RAW / folder):
            if split == "test":
                test_originals.add(v6.original(img.stem))
    seen_originals: set[str] = set()
    seen_hashes: list[int] = []
    for folder in HEAD_VERSIONS:
        for split, img, raw in v6.load(v6.RAW / folder):
            if split == "test":
                continue
            orig = v6.original(img.stem)
            if orig in test_originals:
                stats["heads: photos in a test split (never train)"] += 1
                continue
            h = v6.v5_dhash(img)
            if orig in seen_originals or any(bin(h ^ o).count("1") <= v6.NEAR_DUPLICATE_BITS for o in seen_hashes):
                stats["heads: photos already used (other version)"] += 1
                continue
            seen_originals.add(orig)
            seen_hashes.append(h)
            image = Image.open(img).convert("RGB")
            W, H = image.size
            px = [(s, ((x - w / 2) * W, (y - h_ / 2) * H, (x + w / 2) * W, (y + h_ / 2) * H), (x, y, w, h_)) for s, x, y, w, h_ in raw]
            for k, (state, region, box) in enumerate(px):
                cls = STATE[state]
                if cls == "none" and any(s != "not-wearing" and v6.overlap(region, b) > 0.05 for s, b, _ in px):
                    stats["heads: not-wearing heads next to a wearing head (left out)"] += 1
                    continue
                framings = [(2.0, 0.0, 0.25)] + [(rng.uniform(1.7, 2.4), rng.uniform(-0.08, 0.08), rng.uniform(0.1, 0.4)) for _ in range(JITTERED)]
                made = 0
                for j, (scale, dx, down) in enumerate(framings):
                    crop = framed(image, box, scale, dx, down)
                    if crop is None:
                        break
                    name = f"heads_{folder[-3:]}_{img.stem}_{k}_{j}"[:150]
                    put(crop, split, cls, name, stats)
                    if rng.random() < v5.WEBCAM_SHARE:
                        put(v5.webcam_look(crop, rng), split, cls, f"{name}__webcam", stats)
                    made += 1
                stats[f"heads: {state} heads used" if made else f"heads: {state} heads too small"] += 1

    report = {"classes": CLASSES, "stats": dict(sorted(stats.items()))}
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
