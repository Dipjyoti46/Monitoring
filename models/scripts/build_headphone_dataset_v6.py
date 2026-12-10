"""
Builds the training set for headphone-detection-v6: v5's data plus five new Roboflow projects
(downloaded 2026-12-01, Dataset/earbubs_headphone/NEW_DATASET), under v5's two classes:
0 headphones (over-ear, on-ear, headsets), 1 earbuds (wired and wireless, in the ear).

    python scripts/inspect_roboflow_zips.py <NEW_DATASET>      # extracts into datasets/roboflow-raw/new_*
    python scripts/build_headphone_dataset_v6.py

New sources (see datasets/roboflow-raw/_sheets/new_*.jpg):
- Earphone Detection v4i (flexx, CC BY 4.0): product photos; earphone -> earbuds, headphone -> headphones.
- HEADPHONES-EARBUDS v1 + v2 (public domain): product photos; earbuds / headphones as labelled.
  The two versions share photos: near-duplicates (dHash) are kept once.
- Earphones Detection v1i (s-workspace, CC BY 4.0): full-resolution phone photos of rooms with tiny
  earbud boxes (some worn). Kept whole, plus close-ups around each earbud so the detail survives.
- earphones v1i (saakshi, CC BY 4.0): 682 video frames of one tangle of black wired earphones;
  a de-duplicated sample.
- Headphone-Earphone-Detection v2 v3i (CC BY 4.0): boxes around HEADS with a state
  (not-wearing / wearing-earphones / wearing-headphones), not around devices. Cut into head crops
  framed like the app's (2x the head, a quarter-head lower):
  - test split -> a person-level test (kinds hed-*), exactly the app's per-head decision;
  - train/val, not-wearing -> negatives (only where no wearing head overlaps the crop);
  - train/val, wearing -> device boxes found by v5/v3/v4 at low scores and confirmed by CLIP
    (device class, and not "ear / hair / collar"). Heads where none is confirmed are left out of
    training (an unlabelled earbud would teach "background").

Everything from v5 is reused as it was built (its list files point at its images). New train/val
images get webcam-quality copies (half) and ear close-ups, as in v5. New test images get one
webcam-quality copy each (kinds "...@webcam").
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import ast  # noqa: E402
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_headphone_dataset_v5 as v5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "roboflow-raw"
V5 = ROOT / "datasets" / "headphones-public-v5"
OUT = ROOT / "datasets" / "headphones-public-v6"
H, E = v5.HEADPHONES, v5.EARBUDS
NAMES = v5.NAMES
rng = random.Random(6)

# folder -> (kind, {source class: v6 class or None to drop})
DIRECT = {
    "new_Earphone_Detection.v4i": ("new-earphone-products", {"earphone": E, "headphone": H}),
    "new_HEADPHONES-EARBUDS.v2-version2": ("new-device-products", {"earbuds": E, "headphones": H}),
    "new_HEADPHONES-EARBUDS.v1-version1": ("new-device-products", {"earbuds": E, "headphones": H}),
    "new_Earphones_Detection.v1i": ("new-earbuds-real", {"Earphone": E}),
    "new_earphones.v1i": ("new-earphone-tangle", {"earphone": E}),
}
HEADS = "new_Headphone-Earphone-Detection_v2.v3i"
TANGLE_SAMPLE = 80
NEAR_DUPLICATE_BITS = 4
SPLITS = {"train": "train", "valid": "val", "test": "test"}
# Pseudo-labels in worn head crops: teacher candidates (score floors) confirmed by CLIP.
TEACHERS = [("v5", ROOT / "headphone-detection-v5" / "best.pt", 640, 0.08), ("v3", ROOT / "headphone-detection-v3" / "best.pt", 640, 0.1),
            ("v4", ROOT / "headphone-detection-v4" / "best.pt", 640, 0.1)]
NOT_A_DEVICE = ["a person's bare ear", "hair over the ear", "a shirt collar", "a cheek and jaw", "a necklace or chain"]


def names_of(folder: Path) -> list[str]:
    text = (folder / "data.yaml").read_text(encoding="utf-8", errors="replace")
    return ast.literal_eval(re.search(r"^names:\s*(\[.*\])\s*$", text, re.M).group(1))


def original(stem: str) -> str:
    return re.sub(r"\.rf\.[0-9a-f]+$", "", stem)


def load(folder: Path):
    """(split, image path, [(source class name, cx, cy, w, h)]) for every image with a label file."""
    names = names_of(folder)
    for img in sorted(folder.rglob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or "images" not in img.parts:
            continue
        lab = img.parent.parent / "labels" / f"{img.stem}.txt"
        boxes = [(names[c], *b) for c, *b in v5.read_yolo(lab)]
        yield SPLITS.get(img.parent.parent.name, "train"), img, boxes


def head_crop(image: Image.Image, box) -> tuple[Image.Image, tuple[int, int, int, int]] | None:
    """The app's framing from a head box: a square 2x the head, a quarter-head lower, moved inside the frame."""
    W, Hh = image.size
    cx, cy, bw, bh = box[0] * W, box[1] * Hh, box[2] * W, box[3] * Hh
    side = min(2.0 * max(bw, bh), W, Hh)
    if side < 48:
        return None
    x1 = min(max(0, cx - side / 2), W - side)
    y1 = min(max(0, cy + 0.25 * bh - side / 2), Hh - side)
    r = (round(x1), round(y1), round(x1 + side), round(y1 + side))
    return image.crop(r), r


def overlap(a, b) -> float:
    """Intersection over b's area, pixel boxes (x1, y1, x2, y2)."""
    iw, ih = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1, (b[2] - b[0]) * (b[3] - b[1]))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    stats: Counter = Counter()
    rows = []

    def write(name, split, kind, source, boxes, image):
        image.convert("RGB").save(OUT / "images" / split / f"{name}.jpg", "JPEG", quality=92)
        (OUT / "labels" / split / f"{name}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
        rows.append([name, split, kind, len(boxes), source, "+".join(sorted({NAMES[b[0]] for b in boxes}))])
        stats[f"{split}: new images"] += 1
        for b in boxes:
            stats[f"{split}: new {NAMES[b[0]]} boxes"] += 1

    def extras(name, split, kind, source, boxes, image, worn: bool):
        """Webcam copies (half of train/val, every test image) and close-ups around worn/real devices (train)."""
        if split == "test":
            write(f"{name}__webcam", split, f"{kind}@webcam", source, boxes, v5.webcam_look(image, random.Random(name)))
            return
        if rng.random() < v5.WEBCAM_SHARE:
            write(f"{name}__webcam", split, kind, source, boxes, v5.webcam_look(image, rng))
        if split == "train" and worn and boxes:
            for k, target in enumerate(rng.sample(boxes, min(2, len(boxes)))):
                made = v5.ear_crop(image, boxes, target, rng)
                if made:
                    crop, inside = made
                    write(f"{name}__ear{k}", split, "ear-closeup", source, inside, v5.webcam_look(crop, rng) if rng.random() < 0.6 else crop)
                    stats[f"train: new close-ups with {NAMES[target[0]]}"] += 1

    # 1. Device-labelled sources, near-duplicates (also across splits and versions) kept once.
    seen: dict[int, str] = {}
    test_originals: set[str] = set()  # a photo in any test split never trains (versions share photos)
    for folder_name, (kind, mapping) in DIRECT.items():
        folder = RAW / folder_name
        items = list(load(folder))
        if folder_name == "new_earphones.v1i":
            rng.shuffle(items)
        kept = 0
        for split, img, raw in items:
            if folder_name == "new_earphones.v1i" and kept >= TANGLE_SAMPLE:
                break
            if split != "test" and original(img.stem) in test_originals:
                stats[f"{folder_name}: skipped (photo in a test split)"] += 1
                continue
            if split == "test":
                test_originals.add(original(img.stem))
            h = v5_dhash(img)
            if any(bin(h ^ other).count("1") <= NEAR_DUPLICATE_BITS for other in seen):
                stats[f"{folder_name}: near-duplicates skipped"] += 1
                continue
            seen[h] = split
            boxes = [(mapping[c], *b) for c, *b in raw if mapping.get(c) is not None]
            if folder_name == "new_earphones.v1i":
                split = "val" if v5.stable_fraction(original(img.stem)) < 0.1 else "train"
            if folder_name == "new_HEADPHONES-EARBUDS.v1-version1":
                split = "val" if v5.stable_fraction(original(img.stem)) < 0.1 else "train"
            image = Image.open(img).convert("RGB")
            if max(image.size) > 1600:  # phone photos: keep detail for crops, but not 4000 px wholes
                image.thumbnail((1600, 1600))
            name = f"{folder_name}_{img.stem}"[:150]
            write(name, split, kind, folder_name, boxes, image)
            extras(name, split, kind, folder_name, boxes, image, worn=folder_name == "new_Earphones_Detection.v1i")
            kept += 1
        stats[f"{folder_name}: images used"] = kept

    # 2. Head-state source: head crops; test = person-level test; train/val = negatives + confirmed pseudo-labels.
    from ultralytics import YOLO

    teachers = [(n, YOLO(str(p)), sz, floor) for n, p, sz, floor in TEACHERS]
    judge = v5.ClipJudge()
    import clip
    import numpy as np
    import torch

    with torch.no_grad():
        t = judge.model.encode_text(clip.tokenize([f"a photo of {p}." for p in NOT_A_DEVICE]).to("cuda")).float()
        not_device = t / t.norm(dim=-1, keepdim=True)
    review = []
    for split, img, raw in load(RAW / HEADS):
        image = Image.open(img).convert("RGB")
        W, Hh = image.size
        px = [(c, ((x - w / 2) * W, (y - h / 2) * Hh, (x + w / 2) * W, (y + h / 2) * Hh), (x, y, w, h)) for c, x, y, w, h in raw]
        for k, (state, _, box) in enumerate(px):
            made = head_crop(image, box)
            if made is None:
                continue
            crop, region = made
            name = f"heads_{img.stem}_{k}"[:150]
            if split == "test":
                kind = {"not-wearing": "negative-hed-not-wearing", "wearing-earphones": "hed-wearing-earbuds", "wearing-headphones": "hed-wearing-headphones"}[state]
                # Device boxes are unknown here: the test is per head (found anything or not).
                write(name, "test", kind, HEADS, [], crop)
                extras(name, "test", kind, HEADS, [], crop, worn=False)
                continue
            if state == "not-wearing":
                if any(s != "not-wearing" and overlap(region, b) > 0.05 for s, b, _ in px):
                    stats["heads: not-wearing crops skipped (a wearing head overlaps)"] += 1
                    continue
                write(name, split, "negative-hed-not-wearing", HEADS, [], crop)
                extras(name, split, "negative-hed-not-wearing", HEADS, [], crop, worn=False)
                continue
            want = E if state == "wearing-earphones" else H
            cands = []
            for tn, model, sz, floor in teachers:
                r = model.predict(crop, imgsz=sz, conf=floor, verbose=False, device=0)[0]
                for xywhn, sc in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                    if xywhn[2] * xywhn[3] > (0.25 if want == E else 0.6):
                        continue
                    if not any(v5.iou(xywhn, c[0]) >= 0.5 for c in cands):
                        cands.append((xywhn, sc, tn))
            accepted = []
            if cands:
                crops = [[v5.context_crop(crop, c[0], s, 48.0).resize((224, 224), Image.BICUBIC) for s in v5.CLIP_SCALES] for c in cands]
                verdicts = judge.judge(crops)
                with torch.no_grad():
                    batch = torch.stack([judge.preprocess(c[1]) for c in crops]).to("cuda")
                    f = judge.model.encode_image(batch).float()
                    f = f / f.norm(dim=-1, keepdim=True)
                    none = (100.0 * f @ not_device.T).cpu().numpy().mean(1)
                for (xywhn, sc, tn), (group, margin, logits), nd in zip(cands, verdicts, none):
                    device = logits["earbuds"] if want == E else logits["headphones"]
                    if group == want and device > nd:
                        accepted.append((want, *xywhn))
                        review.append((crop.resize((160, 160)), xywhn, f"{tn} {sc:.2f}", NAMES[want]))
            if not accepted:
                stats[f"heads: {state} crops without a confirmed device (left out)"] += 1
                continue
            stats[f"heads: {state} crops with confirmed boxes"] += 1
            write(name, split, f"hed-{state}", HEADS, accepted, crop)
            extras(name, split, f"hed-{state}", HEADS, accepted, crop, worn=True)
    del teachers, judge

    # 3. Lists (v5's + new), data.yaml, crops.csv, report, review sheet.
    for split in ("train", "val", "test"):
        old = [l for l in (V5 / f"{split}.txt").read_text().splitlines() if l.strip()]
        new = sorted(str(p).replace("\\", "/") for p in (OUT / "images" / split).glob("*.jpg"))
        (OUT / f"{split}.txt").write_text("\n".join(old + new) + "\n")
        stats[f"{split}: images in total (v5 + new)"] = len(old) + len(new)
    (OUT / "data.yaml").write_text(
        f"path: {str(OUT).replace(chr(92), '/')}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: headphones\n  1: earbuds\n")
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "source", "classes"])
        with open(V5 / "crops.csv", encoding="utf-8") as old:
            for row in csv.reader(old):
                if row[0] != "name":
                    w.writerow(row)
        w.writerows(rows)
    report = {"stats": dict(sorted(stats.items())), "classes": NAMES,
              "licences": "v5's sources; new: flexx/earphone-detection, s-workspace/earphones-detection, saakshi/earphones, "
                          "just-a-guy/headphone-earphone-detection-v2 (CC BY 4.0), fadwa/headphones-earbuds (public domain)"}
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")
    sheet = Image.new("RGB", (8 * 160, max(1, (min(len(review), 64) + 7) // 8) * 172), "black")
    for i, (crop, b, label, cls) in enumerate(random.Random(0).sample(review, min(64, len(review)))):
        t = crop.copy()
        d = ImageDraw.Draw(t)
        d.rectangle([(b[0] - b[2] / 2) * 160, (b[1] - b[3] / 2) * 160, (b[0] + b[2] / 2) * 160, (b[1] + b[3] / 2) * 160], outline="red", width=2)
        tile = Image.new("RGB", (160, 172), "black")
        tile.paste(t, (0, 0))
        ImageDraw.Draw(tile).text((2, 160), f"{cls} {label}", fill="white")
        sheet.paste(tile, ((i % 8) * 160, (i // 8) * 172))
    sheet.save(OUT / "review-head-pseudo-labels.jpg", quality=80)
    print(json.dumps(report["stats"], indent=1))


def v5_dhash(path: Path) -> int:
    g = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


if __name__ == "__main__":
    main()
