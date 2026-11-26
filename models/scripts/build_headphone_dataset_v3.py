"""
Builds the training set for headphone-detection-v3: everything in v2's set
(datasets/headphones-public-v2: Open Images head crops + Roboflow Universe sets) plus LVIS v1.

LVIS (https://www.lvisdataset.org, annotations CC BY 4.0) labels COCO photos (Flickr, CC licences)
with a large vocabulary, including "earphone" (synonyms: earpiece, headphone), "headset" and
"earring". Used here:
  - every photo with earphone/headset boxes whose labels LVIS marks as complete for that class
    (not listed in not_exhaustive_category_ids): crops around each earphone at two scales;
  - photos with earrings where LVIS verified there is NO earphone (neg_category_ids): crops around
    the earrings (they look a lot like earbuds);
  - a few other verified earphone-free photos, whole.

    python scripts/build_headphone_dataset_v3.py          # needs .cache/lvis/lvis_v1_{train,val}.json.zip

Writes models/datasets/headphones-public-v3/ (git-ignored): lvis images and labels, train/val/test
lists (v2's lists + LVIS), data.yaml, crops.csv, ATTRIBUTION-lvis.csv, build-report.json. LVIS
train photos go to train/val (10% val, by image id), LVIS val photos to test only. Only the crops
are kept, not the original photos.
"""
from __future__ import annotations

import csv
import io
import json
import random
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ijson
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "lvis"
V2 = ROOT / "datasets" / "headphones-public-v2"
OUT = ROOT / "datasets" / "headphones-public-v3"

EARPHONE, HEADSET, EARRING = 409, 551, 411
POSITIVE = {EARPHONE, HEADSET}
MAX_SIDE = 640
MIN_BOX_PX = 6  # earphones smaller than this are not recognisable in any crop
MIN_VISIBLE, MAX_HIDDEN = 0.4, 0.1  # as in v1/v2: a box cut between 10% and 40% skips the crop
NEGATIVES = {"train": (900, 300), "val": (150, 60)}  # (earring crops, other photos) per LVIS split
session = requests.Session()


def stream(zip_path: Path, prefix: str):
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as f:
            yield from ijson.items(f, prefix, use_float=True)


def select(split: str, rng: random.Random) -> dict:
    """Images to use from one LVIS split, with their earphone/headset and earring boxes."""
    path = CACHE / f"lvis_v1_{split}.json.zip"
    boxes = defaultdict(list)
    t0 = time.time()
    for a in stream(path, "annotations.item"):
        if a["category_id"] in POSITIVE or a["category_id"] == EARRING:
            boxes[a["image_id"]].append((a["category_id"], a["bbox"]))
    print(f"  {split}: annotations scanned in {time.time() - t0:.0f} s", flush=True)
    positives, earring_negs, other_negs = [], [], []
    for im in stream(path, "images.item"):
        own = boxes.get(im["id"], [])
        cats = {c for c, _ in own}
        meta = {k: im.get(k) for k in ("id", "coco_url", "flickr_url", "license", "width", "height")}
        if cats & POSITIVE:
            if not (cats & POSITIVE) & set(im.get("not_exhaustive_category_ids", [])):
                positives.append({**meta, "boxes": own})
        elif EARPHONE in im.get("neg_category_ids", []):
            (earring_negs if EARRING in cats else other_negs).append({**meta, "boxes": own})
    caps = NEGATIVES["train" if split == "train" else "val"]
    rng.shuffle(earring_negs)
    rng.shuffle(other_negs)
    print(f"  {split}: {len(positives)} earphone photos (complete labels), {len(earring_negs)} verified "
          f"earring photos, {len(other_negs)} other verified photos", flush=True)
    return {"positive": positives, "earring": earring_negs[: caps[0]], "other": other_negs[: caps[1]]}


def crop_around(box, width, height, scale, min_side, rng):
    x, y, w, h = box
    side = min(max(scale * max(w, h), min_side), width, height)
    cx = x + w / 2 + rng.uniform(-0.15, 0.15) * side
    cy = y + h / 2 + rng.uniform(-0.15, 0.15) * side
    x1 = min(max(cx - side / 2, 0), width - side)
    y1 = min(max(cy - side / 2, 0), height - side)
    return (x1, y1, x1 + side, y1 + side)


def labels_for(crop, objects):
    x1, y1, x2, y2 = crop
    side = x2 - x1
    out = []
    for ox, oy, ow, oh in objects:
        ix1, iy1, ix2, iy2 = max(ox, x1), max(oy, y1), min(ox + ow, x2), min(oy + oh, y2)
        visible = max(0, ix2 - ix1) * max(0, iy2 - iy1) / max(1e-6, ow * oh)
        if visible >= MIN_VISIBLE and min(ix2 - ix1, iy2 - iy1) >= 3:
            out.append(((ix1 + ix2) / 2 - x1, (iy1 + iy2) / 2 - y1, ix2 - ix1, iy2 - iy1))
        elif visible > MAX_HIDDEN:
            return None
    return [(cx / side, cy / side, w / side, h / side) for cx, cy, w, h in out]


def process(item: dict, kind: str, split: str):
    rng = random.Random(item["id"])
    for attempt in range(3):
        try:
            # COCO's image host serves http only (its https certificate does not match).
            r = session.get(item["coco_url"], timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                return item, "download failed", []
            time.sleep(2 * (attempt + 1))
    image = Image.open(io.BytesIO(r.content)).convert("RGB")
    W, H = image.size
    earphones = [b for c, b in item["boxes"] if c in POSITIVE]
    results = []
    if kind == "positive":
        usable = [b for b in earphones if max(b[2], b[3]) >= MIN_BOX_PX]
        rng.shuffle(usable)
        for b in usable[:2]:
            # A close crop (earphone 1/3 of it) and a wide one (1/6): head-crop-like scales.
            for tag, scale, min_side in (("close", 3.0, 128), ("wide", 6.0, 256)):
                crop = crop_around(b, W, H, scale, min_side, rng)
                labels = labels_for(crop, earphones)
                if labels:
                    results.append((tag, crop, labels))
    elif kind == "earring":
        earrings = [b for c, b in item["boxes"] if c == EARRING]
        rng.shuffle(earrings)
        for b in earrings[:2]:
            results.append(("earring", crop_around(b, W, H, 5.0, 160, rng), []))
    else:
        results.append(("other", (0, 0, W, H), []))

    out = []
    for n, (tag, crop, labels) in enumerate(results):
        name = f"lvis_{item['id']:012d}_{n}"
        tile = image.crop(tuple(round(v) for v in crop))
        if max(tile.size) > MAX_SIDE:
            s = MAX_SIDE / max(tile.size)
            tile = tile.resize((round(tile.width * s), round(tile.height * s)), Image.LANCZOS)
        tile.save(OUT / "images" / split / f"{name}.jpg", quality=92)
        (OUT / "labels" / split / f"{name}.txt").write_text("".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in labels))
        crop_kind = {"close": "lvis-earphone", "wide": "lvis-earphone", "earring": "negative-lvis-earring", "other": "negative-lvis-other"}[tag]
        out.append({"name": name, "split": split, "kind": crop_kind, "boxes": len(labels), "path": OUT / "images" / split / f"{name}.jpg",
                    "boxWidths": [round(w, 4) for _, _, w, _ in labels]})
    return item, "ok", out


def main() -> None:
    rng = random.Random(7)
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
    stats = Counter()
    jobs = []
    for lvis_split in ("train", "val"):
        chosen = select(lvis_split, rng)
        for kind, items in chosen.items():
            for item in items:
                split = "test" if lvis_split == "val" else ("val" if item["id"] % 10 == 0 else "train")
                jobs.append((item, kind, split))
                stats[f"lvis {lvis_split} {kind} photos selected"] += 1

    crops, used = [], []
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        futures = [pool.submit(process, *job) for job in jobs]
        for n, f in enumerate(as_completed(futures), 1):
            item, status, out = f.result()
            stats[f"photos: {status}"] += 1
            if out:
                used.append(item)
                crops.extend(out)
            if n % 300 == 0:
                print(f"  {n}/{len(futures)} photos, {time.time() - t0:.0f} s", flush=True)

    for c in crops:
        stats[f"{c['split']}: {c['kind']} crops"] += 1
        stats[f"{c['split']}: lvis boxes"] += c["boxes"]
    widths = sorted(w for c in crops for w in c["boxWidths"])

    # Lists: v2's (Open Images + Roboflow) plus LVIS.
    for s in ("train", "val", "test"):
        lines = (V2 / f"{s}.txt").read_text().splitlines()
        lines += [c["path"].as_posix() for c in crops if c["split"] == s]
        (OUT / f"{s}.txt").write_text("\n".join(lines) + "\n")
        stats[f"{s}: images in total"] = len(lines)
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "source"])
        with open(V2 / "crops.csv", encoding="utf-8") as old:
            for row in csv.DictReader(old):
                w.writerow([row["name"], row["split"], row["kind"], row["boxes"], row["source"]])
        for c in sorted(crops, key=lambda c: c["name"]):
            w.writerow([c["name"], c["split"], c["kind"], c["boxes"], "lvis"])
    with open(OUT / "ATTRIBUTION-lvis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["coco_image_id", "coco_licence_id", "flickr_url", "coco_url"])
        for item in sorted(used, key=lambda i: i["id"]):
            w.writerow([item["id"], item["license"], item["flickr_url"], item["coco_url"]])
    shutil.copy2(V2 / "ATTRIBUTION.csv", OUT / "ATTRIBUTION-v2-sources.csv")
    (OUT / "data.yaml").write_text(
        "# Built by scripts/build_headphone_dataset_v3.py: v2's data + LVIS v1 (see ATTRIBUTION-*.csv).\n"
        f"path: {OUT.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: headphones\n"
    )
    report = {
        "stats": dict(sorted(stats.items())),
        "lvisBoxWidthOfCrop": {q: widths[int(q * (len(widths) - 1))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if widths else {},
        "licences": "LVIS annotations CC BY 4.0; COCO images under their Flickr licences (COCO licence ids in ATTRIBUTION-lvis.csv)",
    }
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
