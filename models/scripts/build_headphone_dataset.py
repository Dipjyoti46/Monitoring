"""
Builds the public training set for the headphone detector (headphone-detection-v1) from Open Images V7.

    python scripts/build_headphone_dataset.py index   # stream the label lists, pick images (no images yet)
    python scripts/build_headphone_dataset.py build   # download those images, write head crops + labels

Everything is written to models/datasets/headphones-public-v1/ (git-ignored). The big label lists
(~2.3 GB) are streamed and filtered on the fly, never saved. Only head crops (<= 640 px) are kept;
the original photos are not stored.

Why head crops: in the browser the detector will run on a crop around the candidate's head (from the
face/person box), where earbuds are a few times larger than in the full 640x480 frame. Training
crops are framed the same way, with random jitter so the exact framing does not matter.

Licences: Open Images annotations are CC BY 4.0; the images are listed by Google as CC BY 2.0
(Flickr). ATTRIBUTION.csv lists the author, licence and source of every image used.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "headphones-public-v1"
BASE = "https://storage.googleapis.com/openimages"
S3 = "https://open-images-dataset.s3.amazonaws.com"

BBOX_CSV = {
    "train": f"{BASE}/v6/oidv6-train-annotations-bbox.csv",
    "validation": f"{BASE}/v5/validation-annotations-bbox.csv",
    "test": f"{BASE}/v5/test-annotations-bbox.csv",
}
META_CSV = {
    "train": f"{BASE}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": f"{BASE}/2018_04/validation/validation-images-with-rotation.csv",
    "test": f"{BASE}/2018_04/test/test-images-with-rotation.csv",
}

# Open Images class ids (oidv7-class-descriptions-boxable.csv) -> short names kept in the index.
LABELS = {
    "/m/01b7fy": "headphones",
    "/m/04hgtk": "head",
    "/m/0dzct": "face",
    "/m/039xj_": "ear",
    "/m/01g317": "person",
    "/m/04yx4": "person",  # Man
    "/m/03bt1vf": "person",  # Woman
    "/m/01bl7v": "person",  # Boy
    "/m/05r655": "person",  # Girl
    "/m/050k8": "phone",  # Mobile phone
    "/m/07cx4": "phone",  # Telephone
    "/m/0hg7b": "microphone",
    "/m/02dl1y": "hat",
    "/m/0jyfg": "glasses",
    "/m/017ftj": "glasses",  # Sunglasses
    "/m/03q69": "hair",
}
# Things near a head that look a little like headphones/earbuds: preferred as negatives.
HARD = {"ear", "phone", "microphone", "hat", "glasses", "hair"}
# Negative images to sample per split: (with hard look-alikes, others).
NEGATIVES = {"train": (6000, 3000), "validation": (500, 250), "test": (500, 250)}
MIN_HEAD = 0.06  # heads narrower than 6% of the image are too small to be useful

session = requests.Session()


def stream_lines(url: str):
    with session.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        yield from r.iter_lines(decode_unicode=True)


def box_overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def index(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    boxes_file = OUT / "index-boxes.json"
    if boxes_file.exists() and not args.refresh:
        # The box lists take ~20 min to stream; reuse the selection unless asked not to.
        saved = json.loads(boxes_file.read_text())
        selected, stats = saved["selected"], Counter(saved["stats"])
        print(f"Reusing {boxes_file.name} ({len(selected)} images); --refresh to stream the box lists again")
    else:
        selected, stats = select_images()
        boxes_file.write_text(json.dumps({"selected": selected, "stats": stats}))
    add_metadata(selected, stats)
    (OUT / "index.json").write_text(json.dumps(selected))
    (OUT / "index-stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def select_images() -> tuple[dict[str, dict], Counter]:
    """Every image with headphones, plus a sample of images with heads but no headphones."""
    rng = random.Random(1234)
    selected: dict[str, dict] = {}
    stats = Counter()

    for split, url in BBOX_CSV.items():
        hard_cap, easy_cap = NEGATIVES[split]
        reservoirs = {"hard": [], "easy": []}
        seen = {"hard": 0, "easy": 0}
        caps = {"hard": hard_cap, "easy": easy_cap}

        def close(image_id: str, boxes: list) -> None:
            if not boxes:
                return
            names = {b[0] for b in boxes}
            if "headphones" in names:
                selected[image_id] = {"split": split, "kind": "positive", "boxes": boxes}
                stats[f"{split}:positive images"] += 1
                stats[f"{split}:headphone boxes"] += sum(b[0] == "headphones" for b in boxes)
                return
            heads = [b for b in boxes if b[0] in ("head", "face") and not b[7] and not b[8] and b[2] - b[1] >= MIN_HEAD]
            if not heads:
                return
            near = {b[0] for b in boxes if b[0] in HARD and any(box_overlaps(b[1:5], expand(h[1:5])) for h in heads)}
            pool = "hard" if near else "easy"
            seen[pool] += 1
            entry = (image_id, {"split": split, "kind": f"negative-{pool}", "boxes": boxes})
            if len(reservoirs[pool]) < caps[pool]:
                reservoirs[pool].append(entry)
            else:
                j = rng.randrange(seen[pool])
                if j < caps[pool]:
                    reservoirs[pool][j] = entry

        t0 = time.time()
        lines = stream_lines(url)
        header = next(lines).split(",")
        assert header[:12] == ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax",
                               "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction"], header
        current, boxes, previous = None, [], ""
        for n, line in enumerate(lines, 1):
            f = line.split(",")
            if f[0] != current:
                if f[0] < previous:
                    sys.exit(f"{split}: rows are not sorted by ImageID; cannot stream-group")
                close(current, boxes)
                current, boxes, previous = f[0], [], f[0]
            name = LABELS.get(f[2])
            if name:
                # [name, xmin, xmax, ymin, ymax, occluded, truncated, group_of, depiction]
                boxes.append([name, float(f[4]), float(f[5]), float(f[6]), float(f[7]),
                              f[8] == "1", f[9] == "1", f[10] == "1", f[11] == "1"])
            if n % 2_000_000 == 0:
                print(f"  {split}: {n / 1e6:.0f}M rows, {time.time() - t0:.0f} s", flush=True)
        close(current, boxes)
        for pool, entries in reservoirs.items():
            for image_id, entry in entries:
                selected[image_id] = entry
            stats[f"{split}:negative-{pool} images (sampled of {seen[pool]})"] = len(entries)
        print(f"{split}: done in {time.time() - t0:.0f} s", flush=True)
    return selected, stats


def add_metadata(selected: dict[str, dict], stats: Counter) -> None:
    """Rotation, licence, author and source page of each selected image (for ATTRIBUTION.csv)."""
    for split, url in META_CSV.items():
        with session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            r.encoding = "utf-8"
            # One continuous CSV reader over the lines: some titles contain quoted line breaks,
            # which it joins back into one row.
            rows = csv.reader(r.iter_lines(decode_unicode=True))
            col = {name: i for i, name in enumerate(next(rows))}
            for row in rows:
                entry = selected.get(row[0]) if row else None
                if entry is None:
                    continue
                if len(row) < len(col):
                    stats["metadata: malformed row"] += 1
                    continue
                entry["meta"] = {
                    "license": row[col["License"]],
                    "author": row[col["Author"]],
                    "authorProfile": row[col["AuthorProfileURL"]],
                    "landing": row[col["OriginalLandingURL"]],
                    "title": row[col["Title"]],
                    "rotation": float(row[col["Rotation"]] or 0),
                }
        print(f"{split}: metadata done", flush=True)

    missing = [i for i, e in selected.items() if "meta" not in e]
    for image_id in missing:
        del selected[image_id]
    stats["dropped: no metadata"] = len(missing)


def expand(head):
    """Head (or face) box -> region where worn headphones/earbuds can be: sides and neck."""
    x1, x2, y1, y2 = head
    w, h = x2 - x1, y2 - y1
    return (x1 - 0.4 * w, x2 + 0.4 * w, y1 - 0.15 * h, y2 + 0.7 * h)


# ---- build: download, crop, label ------------------------------------------------------------

MIN_HEAD_PX = 64  # webcam heads are ~120-250 px; smaller ones are mostly blur
MAX_SIDE = 640  # crops are stored at most this size (never upscaled)
MIN_VISIBLE = 0.4  # a headphone box at least this visible in a crop is labelled ...
MAX_HIDDEN = 0.1  # ... one between 10% and 40% visible makes the crop ambiguous: skipped
OBJECT_MIN_PX = 48  # headphones away from any head ("object crops") at least this big


def heads_in(boxes, width, height):
    """Head boxes in pixels (x1, y1, x2, y2). Faces stand in where no head box covers them."""
    px = lambda b: (b[1] * width, b[3] * height, b[2] * width, b[4] * height)
    heads = [px(b) for b in boxes if b[0] == "head" and not b[7] and not b[8]]
    for b in boxes:
        if b[0] != "face" or b[7] or b[8]:
            continue
        fx1, fy1, fx2, fy2 = px(b)
        cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        if any(h[0] <= cx <= h[2] and h[1] <= cy <= h[3] for h in heads):
            continue
        fw, fh = fx2 - fx1, fy2 - fy1  # a face box -> roughly the whole head (hair, ears)
        heads.append((fx1 - 0.15 * fw, fy1 - 0.35 * fh, fx2 + 0.15 * fw, fy2 + 0.05 * fh))
    return [h for h in heads if h[2] - h[0] >= MIN_HEAD_PX]


def inside_fraction(inner, outer) -> float:
    """Share of `inner` (x1, y1, x2, y2) inside `outer`."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return ix * iy / max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def place(cx, cy, side, width, height):
    """Square crop centred near (cx, cy), moved inside the image."""
    side = min(side, width, height)
    x1 = min(max(cx - side / 2, 0), width - side)
    y1 = min(max(cy - side / 2, 0), height - side)
    return (x1, y1, x1 + side, y1 + side)


def labels_for(crop, objects):
    """YOLO labels for the headphone boxes in a crop, or None if one is cut ambiguously."""
    x1, y1, x2, y2 = crop
    side = x2 - x1
    out = []
    for ox1, oy1, ox2, oy2 in objects:
        ix1, iy1, ix2, iy2 = max(ox1, x1), max(oy1, y1), min(ox2, x2), min(oy2, y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        visible = inter / max(1e-6, (ox2 - ox1) * (oy2 - oy1))
        if visible >= MIN_VISIBLE and min(ix2 - ix1, iy2 - iy1) >= 3:
            out.append(((ix1 + ix2) / 2 - x1, (iy1 + iy2) / 2 - y1, ix2 - ix1, iy2 - iy1))
        elif visible > MAX_HIDDEN:
            return None
    return [(cx / side, cy / side, w / side, h / side) for cx, cy, w, h in out]


def crops_for(image_id, entry, image, rng):
    """[(kind, crop box, labels)] for one image."""
    width, height = image.size
    boxes = entry["boxes"]
    heads = heads_in(boxes, width, height)
    out = []
    if entry["kind"] == "positive":
        if any(b[0] == "headphones" and (b[7] or b[8]) for b in boxes):
            return []  # group boxes or drawings: not usable
        objects = [(b[1] * width, b[3] * height, b[2] * width, b[4] * height) for b in boxes if b[0] == "headphones"]
        covered = set()
        for hx1, hy1, hx2, hy2 in heads:
            size = max(hx2 - hx1, hy2 - hy1)
            crop = place(
                (hx1 + hx2) / 2 + rng.uniform(-0.1, 0.1) * size,
                (hy1 + hy2) / 2 + (0.25 + rng.uniform(-0.1, 0.1)) * size,
                rng.uniform(1.7, 2.3) * size, width, height,
            )
            labels = labels_for(crop, objects)
            if labels is None:
                continue
            out.append(("positive" if labels else "negative-same-image", crop, labels))
            for i, o in enumerate(objects):
                if box_overlaps((o[0], o[2], o[1], o[3]), (crop[0], crop[2], crop[1], crop[3])):
                    covered.add(i)
        # Headphones with no labelled head around them. Worn by a labelled person (and not tiny
        # next to that person): a wider crop shifted down, like a head crop. Otherwise (product
        # photos, on a desk): a close object crop.
        people = [(b[1] * width, b[3] * height, b[2] * width, b[4] * height) for b in boxes if b[0] == "person" and not b[7]]
        for i, (ox1, oy1, ox2, oy2) in enumerate(objects):
            size = max(ox2 - ox1, oy2 - oy1)
            if i in covered or size < OBJECT_MIN_PX:
                continue
            worn = any(
                inside_fraction((ox1, oy1, ox2, oy2), p) >= 0.6 and (ox2 - ox1) >= 0.2 * (p[2] - p[0]) for p in people
            )
            scale, down = (rng.uniform(1.8, 2.6), 0.15) if worn else (rng.uniform(1.3, 2.0), 0.0)
            crop = place(
                (ox1 + ox2) / 2 + rng.uniform(-0.15, 0.15) * size,
                (oy1 + oy2) / 2 + (down + rng.uniform(-0.15, 0.15)) * size,
                scale * size, width, height,
            )
            labels = labels_for(crop, objects)
            if labels:
                out.append(("worn-no-head-box" if worn else "object", crop, labels))
    else:
        rng.shuffle(heads)
        for hx1, hy1, hx2, hy2 in heads[:2]:
            size = max(hx2 - hx1, hy2 - hy1)
            crop = place(
                (hx1 + hx2) / 2 + rng.uniform(-0.1, 0.1) * size,
                (hy1 + hy2) / 2 + (0.25 + rng.uniform(-0.1, 0.1)) * size,
                rng.uniform(1.7, 2.3) * size, width, height,
            )
            out.append((entry["kind"], crop, []))
    return out


def our_split(image_id, oi_split):
    """Open Images train -> our train/val (10% by image id); its validation and test -> our test."""
    if oi_split != "train":
        return "test"
    return "val" if int(image_id[:8], 16) % 10 == 0 else "train"


def process(image_id, entry):
    rng = random.Random(image_id)
    url = f"{S3}/{entry['split']}/{image_id}.jpg"
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404:
                return image_id, "missing", []
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                return image_id, "download failed", []
            time.sleep(2 * (attempt + 1))
    image = Image.open(io.BytesIO(r.content)).convert("RGB")
    results = []
    split = our_split(image_id, entry["split"])
    for n, (kind, crop, labels) in enumerate(crops_for(image_id, entry, image, rng)):
        name = f"{image_id}_{n}"
        tile = image.crop(tuple(round(v) for v in crop))
        if max(tile.size) > MAX_SIDE:
            tile = tile.resize((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        tile.save(OUT / "images" / split / f"{name}.jpg", quality=92)
        (OUT / "labels" / split / f"{name}.txt").write_text(
            "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in labels)
        )
        results.append({"name": name, "split": split, "kind": kind, "boxes": len(labels), "side": tile.size[0],
                        "boxWidths": [round(w, 4) for _, _, w, _ in labels]})
    return image_id, "ok", results


def build(args) -> None:
    selected = json.loads((OUT / "index.json").read_text())
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    todo = {i: e for i, e in selected.items() if e["meta"]["rotation"] == 0}
    stats = Counter({"skipped: rotated image": len(selected) - len(todo)})
    # Training: keep negatives roughly in proportion to the ~1k headphone photos, so the few
    # positives are not drowned out. The test split keeps all sampled negatives (false alarms).
    rng = random.Random(99)
    for kind, cap in (("negative-hard", args.train_hard), ("negative-easy", args.train_easy)):
        ids = sorted(i for i, e in todo.items() if e["split"] == "train" and e["kind"] == kind)
        if len(ids) > cap:
            keep = set(rng.sample(ids, cap))
            for image_id in ids:
                if image_id not in keep:
                    del todo[image_id]
        stats[f"train {kind} images used"] = min(len(ids), cap)
    used, crops = [], []
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process, i, e) for i, e in todo.items()]
        for n, future in enumerate(as_completed(futures), 1):
            image_id, status, results = future.result()
            stats[f"images: {status}"] += 1
            if results:
                used.append(image_id)
                crops.extend(results)
            if n % 500 == 0:
                print(f"  {n}/{len(futures)} images, {time.time() - t0:.0f} s", flush=True)

    for c in crops:
        stats[f"{c['split']}: {c['kind']} crops"] += 1
        stats[f"{c['split']}: headphone boxes"] += c["boxes"]
    widths = sorted(w for c in crops for w in c["boxWidths"])
    report = {
        "stats": dict(sorted(stats.items())),
        "headphoneBoxWidthOfCrop": {q: widths[int(q * (len(widths) - 1))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if widths else {},
    }
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2))
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "side"])
        for c in sorted(crops, key=lambda c: c["name"]):
            w.writerow([c["name"], c["split"], c["kind"], c["boxes"], c["side"]])
    with open(OUT / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "open_images_split", "license", "author", "author_profile", "source_page", "title"])
        for image_id in sorted(used):
            e = selected[image_id]
            m = e["meta"]
            w.writerow([image_id, e["split"], m["license"], m["author"], m["authorProfile"], m["landing"], m["title"]])
    (OUT / "data.yaml").write_text(
        f"# Built by scripts/build_headphone_dataset.py from Open Images V7 (see ATTRIBUTION.csv).\n"
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: headphones\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    i = sub.add_parser("index")
    i.add_argument("--refresh", action="store_true", help="stream the box lists again instead of reusing index-boxes.json")
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=24)
    b.add_argument("--train-hard", type=int, default=2000, help="negative images with look-alikes near the head")
    b.add_argument("--train-easy", type=int, default=700, help="other negative images")
    args = parser.parse_args()
    {"index": index, "build": build}[args.command](args)
