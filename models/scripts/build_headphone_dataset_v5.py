"""
Builds the training set for headphone-detection-v5: all earbud and headphone datasets combined under
ONE label scheme with two classes.

    0 headphones   over-ear and on-ear headphones and headsets (anything over the head)
    1 earbuds      anything in the ear: wired earphones and wireless earbuds

v1-v4 put everything in one class, and every source labelled it its own way:
- Auriculares labels wired earbuds "headphone";
- earphones.v2 labels earbuds, earbud cases, wired earphones with their cable and whole heads
  wearing headphones all "earphone";
- Open Images "Headphones" and LVIS "earphone" mix over-ear headphones and earbuds.

Here every box gets one of the two classes:
- **From its source**, where the source is consistent (Headset_detection, new: headphones;
  earbuds-dectedtion, earphones.v1, highlighters, Auriculares "in-ear": earbuds).
- **From CLIP** (zero-shot, ViT-L/14 on a tight and a padded crop around the box) where the source
  is mixed. Set-up chosen on 96 hand-labelled boxes: 93.5% right (earbuds 90%, headphones 96%).

Then:
- **Both over-ear box styles.** Whole headset (Open Images, LVIS) or one box per ear cup (Roboflow).
  On train/val images with headphones only, v1 adds the boxes it finds confidently (>= 0.5) that
  overlap no label (IoU < 0.3), so neither style counts as wrong (as for v4).
- **Webcam-quality copies.** Small (180-400 px), soft, dim, noisy and JPEG-compressed copies of
  half the train/val images, because a head crop from a 640x480 webcam looks like that.
- **Ear close-ups**, for the ear check:
  - crops around worn devices, 2-4x the device size;
  - as many crops of bare ears, cut from head crops of people without headphones.
- **The test split is v3's, re-labelled,** plus a webcam-quality copy of each test image (kinds
  "<kind>@webcam"), so v1-v5 compare on the same images.

    python scripts/build_headphone_dataset_v5.py

Writes models/datasets/headphones-public-v5/ (images hard-linked where unchanged), data.yaml,
crops.csv, build-report.json and review sheets of the CLIP decisions (review/).
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import ast  # noqa: E402
import csv
import hashlib
import io
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "datasets" / "headphones-public-v3"
RAW = ROOT / "datasets" / "roboflow-raw"
OUT = ROOT / "datasets" / "headphones-public-v5"
CLIP_CACHE = ROOT / ".cache" / "clip"
NAMES = ["headphones", "earbuds"]
HEADPHONES, EARBUDS, DROP = 0, 1, -1

# Source -> class for consistent sources; None = decided by CLIP.
SOURCE_CLASS = {
    "Headset_detection.v1i": HEADPHONES,
    "new.v1i": HEADPHONES,
    "earbuds-dectedtion.v1i": EARBUDS,
    "earphones.v1i": EARBUDS,
    "highlighters_earbuds_detection.v1i": EARBUDS,
    "Auriculares2.v7i": None,
    "earphones.v2i": None,
    "open-images": None,
    "lvis": None,
}
# Extra Roboflow export: random zoomed crops of Auriculares2 (close-ups, like the ear check), only
# images with boxes. Classes: 0 auriculares-in-ear -> earbuds, 1 headphone -> CLIP.
AURICULARES_ZOOM = RAW / "Auriculares2.v3i"

# Chosen on 96 hand-labelled boxes from the mixed sources (datasets/v5-work/gold_eval.py): these
# contrasting descriptions, the mean logit per class, a tight and a context crop averaged, and an
# offset towards earbuds, got 93.5% right (earbuds 90%, headphones 96%). Shorter or person-based
# descriptions ("a person wearing big headphones") got 74-84%: CLIP reads "headphones" as any device.
PROMPTS = {
    HEADPHONES: ["large over-ear headphones with a headband over the head", "big padded headphone ear cups covering the ears",
                 "a headset with a headband and a boom microphone", "headphones lying on a desk"],
    EARBUDS: ["tiny earbuds inserted in the ears", "thin white earphone cables hanging from the ears",
              "small in-ear earphones lying on a desk", "a tangle of thin earphone wires"],
    DROP: ["an earbuds charging case", "a closed earbuds case"],
}
CLIP_SCALES = (1.15, 1.6)
EARBUDS_OFFSET = 0.9  # logit units: earbuds win unless headphones lead by more than this
# Over-ear datasets whose "headphone" class holds only a few earbuds, and whose zoomed crops are
# often unreadable fragments: their label stands unless CLIP is sure it is an earbud.
SURE_EARBUDS = {"Auriculares2.v7i": 1.5, "Auriculares2.v3i": 1.5}
WORN_KINDS = {"positive", "worn-no-head-box", "rf-headphones", "rf-earphones", "rf-mixed", "lvis-earphone"}
TEACHER = (ROOT / "headphone-detection-v1" / "best.pt", 416)
TEACHER_MIN_SCORE, TEACHER_MAX_IOU = 0.5, 0.3
WEBCAM_SHARE = 0.5
MAX_EAR_CROPS_PER_IMAGE = 2
rng = random.Random(5)


# --- labels -----------------------------------------------------------------------------------

def label_path(image: Path) -> Path:
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo(path: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in path.read_text().splitlines() if path.exists() else []:
        v = line.split()
        if len(v) == 5:
            out.append((int(v[0]), *map(float, v[1:])))
    return out


def iou(a, b) -> float:
    """IoU of two (cx, cy, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


# --- CLIP -------------------------------------------------------------------------------------

def context_crop(image: Image.Image, box, scale: float = 1.6, minimum: float = 64.0) -> Image.Image:
    """Square crop around a (cx, cy, w, h) box with context, padded grey at the image border."""
    W, H = image.size
    cx, cy = box[0] * W, box[1] * H
    side = max(minimum, max(box[2] * W, box[3] * H) * scale)
    canvas = Image.new("RGB", (round(side), round(side)), (114, 114, 114))
    x1, y1 = round(cx - side / 2), round(cy - side / 2)
    region = image.crop((max(0, x1), max(0, y1), min(W, x1 + round(side)), min(H, y1 + round(side))))
    canvas.paste(region, (max(0, -x1), max(0, -y1)))
    return canvas


class ClipJudge:
    def __init__(self):
        import clip
        import torch

        self.torch = torch
        self.model, self.preprocess = clip.load("ViT-L/14", device="cuda", download_root=str(CLIP_CACHE))
        texts, groups = [], []
        for group, prompts in PROMPTS.items():
            for p in prompts:
                texts.append(f"a photo of {p}.")
                groups.append(group)
        with torch.no_grad():
            t = self.model.encode_text(clip.tokenize(texts).to("cuda")).float()
            self.text = t / t.norm(dim=-1, keepdim=True)
        self.groups = np.array(groups)

    def judge(self, crops: list[list[Image.Image]]) -> list[tuple[int, float, dict]]:
        """crops: per box, one crop per CLIP_SCALES. Returns (class, margin, mean logit per class)."""
        torch = self.torch
        out = []
        for i in range(0, len(crops), 64):
            chunk = crops[i : i + 64]
            mean = None
            for s in range(len(CLIP_SCALES)):
                batch = torch.stack([self.preprocess(c[s]) for c in chunk]).to("cuda")
                with torch.no_grad():
                    f = self.model.encode_image(batch).float()
                    f = f / f.norm(dim=-1, keepdim=True)
                    logits = (100.0 * f @ self.text.T).cpu().numpy()
                per_group = np.stack([logits[:, self.groups == g].mean(1) for g in (HEADPHONES, EARBUDS, DROP)], 1)
                mean = per_group if mean is None else mean + per_group
            mean /= len(CLIP_SCALES)
            for h, e, case in mean:
                # No "case" verdict: on the first build the case descriptions mostly caught real
                # earbuds lying on desks (300+ boxes), and a dropped box teaches "this is background".
                if e - h > -EARBUDS_OFFSET:
                    out.append((EARBUDS, float(e - h), {"headphones": h, "earbuds": e, "case": case}))
                else:
                    out.append((HEADPHONES, float(h - e), {"headphones": h, "earbuds": e, "case": case}))
        return out


# --- webcam look and crops ----------------------------------------------------------------------

def webcam_look(image: Image.Image, r: random.Random) -> Image.Image:
    """What a 640x480 laptop webcam makes of it: small, soft, dim, noisy, compressed."""
    target = r.uniform(180, 400)
    scale = target / max(image.size)
    if scale < 1:
        image = image.resize((max(8, round(image.width * scale)), max(8, round(image.height * scale))), Image.BILINEAR)
    if r.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.0)))
    image = ImageEnhance.Brightness(image).enhance(r.uniform(0.6, 1.1))
    image = ImageEnhance.Contrast(image).enhance(r.uniform(0.7, 1.05))
    image = ImageEnhance.Color(image).enhance(r.uniform(0.6, 1.1))
    a = np.asarray(image, dtype=np.float32)
    a = a + np.random.default_rng(r.randrange(1 << 30)).normal(0, r.uniform(1, 6), a.shape)
    image = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=r.randint(35, 75))
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def crop_boxes(boxes, crop, W, H):
    """Boxes (class, cx, cy, w, h) inside a pixel crop (x1, y1, x2, y2); None if a box is cut badly."""
    x1, y1, x2, y2 = crop
    cw, ch = x2 - x1, y2 - y1
    out = []
    for c, bx, by, bw, bh in boxes:
        bx1, by1, bx2, by2 = (bx - bw / 2) * W, (by - bh / 2) * H, (bx + bw / 2) * W, (by + bh / 2) * H
        ix1, iy1, ix2, iy2 = max(bx1, x1), max(by1, y1), min(bx2, x2), min(by2, y2)
        inside = max(0, ix2 - ix1) * max(0, iy2 - iy1) / max(1e-9, (bx2 - bx1) * (by2 - by1))
        if inside >= 0.6:
            out.append((c, ((ix1 + ix2) / 2 - x1) / cw, ((iy1 + iy2) / 2 - y1) / ch, (ix2 - ix1) / cw, (iy2 - iy1) / ch))
        elif inside > 0.15:
            return None
    return out


def ear_crop(image: Image.Image, boxes, target, r: random.Random):
    """A close-up around one device box, 2-4x its size, off-centre like a real ear region."""
    W, H = image.size
    _, bx, by, bw, bh = target
    side = max(bw * W, bh * H) * r.uniform(2.0, 4.0)
    side = max(48.0, side)
    if side >= 0.9 * min(W, H):
        return None
    cx = bx * W + r.uniform(-0.2, 0.2) * side
    cy = by * H + r.uniform(-0.2, 0.2) * side
    x1 = min(max(0, cx - side / 2), W - side)
    y1 = min(max(0, cy - side / 2), H - side)
    crop = (round(x1), round(y1), round(x1 + side), round(y1 + side))
    inside = crop_boxes(boxes, crop, W, H)
    if not inside:
        return None
    return image.crop(crop), inside


def bare_ear_crop(image: Image.Image, r: random.Random) -> Image.Image:
    """An ear region of an Open Images head crop (head in the middle half, a quarter-head high)."""
    W, H = image.size
    side = r.uniform(0.25, 0.4) * min(W, H)
    cx = (0.5 + r.choice((-1, 1)) * r.uniform(0.17, 0.27)) * W
    cy = r.uniform(0.33, 0.47) * H
    x1 = min(max(0, cx - side / 2), W - side)
    y1 = min(max(0, cy - side / 2), H - side)
    return image.crop((round(x1), round(y1), round(x1 + side), round(y1 + side)))


# --- build --------------------------------------------------------------------------------------

def stable_fraction(text: str) -> float:
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    stats: Counter = Counter()

    with open(V3 / "crops.csv", encoding="utf-8") as f:
        meta = {row["name"]: row for row in csv.DictReader(f)}
    items = []  # dicts: name, split, kind, source, image (Path), boxes [(cls or None, cx, cy, w, h)]
    for split in ("train", "val", "test"):
        for line in (V3 / f"{split}.txt").read_text().splitlines():
            if not line.strip():
                continue
            image = Path(line)
            row = meta[image.stem]
            prior = SOURCE_CLASS.get(row["source"], None)
            boxes = [(prior, *b[1:]) for b in read_yolo(label_path(image))]
            items.append({"name": image.stem, "split": split, "kind": row["kind"], "source": row["source"], "image": image, "boxes": boxes})

    # Auriculares zoomed crops: same split as their original photo in v3 (never the test split).
    v7_split = {}
    for it in items:
        if it["source"] == "Auriculares2.v7i":
            v7_split[re.sub(r"\.rf\.[0-9a-f]+$", "", it["name"][len("Auriculares2_"):])] = it["split"]
    for label in sorted(AURICULARES_ZOOM.rglob("labels/*.txt")):
        raw = read_yolo(label)
        if not raw:
            continue
        original = re.sub(r"\.rf\.[0-9a-f]+$", "", label.stem)
        split = v7_split.get(original) or ("val" if stable_fraction(original) < 0.1 else "train")
        if split == "test":
            stats["auriculares zoom: skipped (original in test)"] += 1
            continue
        image = label.parent.parent / "images" / f"{label.stem}.jpg"
        boxes = [(EARBUDS if c == 0 else None, *b) for c, *b in raw]
        items.append({"name": f"AuricularesZoom_{label.stem}", "split": split, "kind": "rf-headphones-zoom",
                      "source": "Auriculares2.v3i", "image": image, "boxes": boxes})
        stats[f"auriculares zoom: {split} images"] += 1

    # 1. CLIP decides the class of every box from a mixed source.
    todo = [(i, j) for i, it in enumerate(items) for j, b in enumerate(it["boxes"]) if b[0] is None]
    print(f"{len(items)} images; CLIP decides {len(todo)} boxes", flush=True)
    judge = ClipJudge()
    crops, decisions = [], {}
    by_image = defaultdict(list)
    for i, j in todo:
        by_image[i].append(j)
    keys = []
    for i, js in by_image.items():
        image = Image.open(items[i]["image"]).convert("RGB")
        for j in js:
            box = items[i]["boxes"][j][1:]
            crops.append([context_crop(image, box, s, 48.0).resize((224, 224), Image.BICUBIC) for s in CLIP_SCALES])
            keys.append((i, j))
        if len(crops) >= 512:
            for key, verdict in zip(keys, judge.judge(crops)):
                decisions[key] = verdict
            crops, keys = [], []
            print(f"  CLIP: {len(decisions)}/{len(todo)}", flush=True)
    for key, verdict in zip(keys, judge.judge(crops)):
        decisions[key] = verdict
    del judge
    review = defaultdict(list)
    for (i, j), (group, confidence, logits) in decisions.items():
        it = items[i]
        if it["source"] in SURE_EARBUDS:
            margin = logits["earbuds"] - logits["headphones"]
            group, confidence = (EARBUDS, margin) if margin > SURE_EARBUDS[it["source"]] else (HEADPHONES, -margin)
        it["boxes"][j] = (group, *it["boxes"][j][1:])
        stats[f"clip {it['source']}: {['headphones', 'earbuds'][group] if group >= 0 else 'dropped (case)'}"] += 1
        review[(it["source"], group)].append((it["image"], it["boxes"][j][1:], confidence))
    for it in items:
        it["boxes"] = [b for b in it["boxes"] if b[0] != DROP]
        for b in it["boxes"]:
            stats[f"{it['split']}: {NAMES[b[0]]} boxes"] += 1

    # 2. v1 adds the other over-ear box style on train/val images that only have headphones.
    from ultralytics import YOLO

    teacher = YOLO(str(TEACHER[0]))
    candidates = [it for it in items if it["split"] != "test" and it["boxes"] and all(b[0] == HEADPHONES for b in it["boxes"])]
    for k in range(0, len(candidates), 32):
        batch = candidates[k : k + 32]
        results = teacher.predict([str(it["image"]) for it in batch], imgsz=TEACHER[1], conf=TEACHER_MIN_SCORE, verbose=False, device=0)
        for it, r in zip(batch, results):
            for xywhn in r.boxes.xywhn.tolist():
                if all(iou(xywhn, b[1:]) < TEACHER_MAX_IOU for b in it["boxes"]):
                    it["boxes"].append((HEADPHONES, *xywhn))
                    stats[f"{it['split']}: headphone boxes added by v1"] += 1
    del teacher

    # 3. Write images (hard links), labels, webcam copies and ear close-ups.
    rows = []

    def write(name: str, split: str, kind: str, source: str, boxes, image: Image.Image | None = None, link: Path | None = None):
        target = OUT / "images" / split / f"{name}.jpg"
        if link is not None:
            try:
                os.link(link, target)
            except OSError:
                shutil.copy2(link, target)
        else:
            image.save(target, "JPEG", quality=92)
        (OUT / "labels" / split / f"{name}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
        classes = {NAMES[b[0]] for b in boxes}
        rows.append([name, split, kind, len(boxes), source, "+".join(sorted(classes))])
        stats[f"{split}: images"] += 1

    positive_ear_crops = Counter()
    for n, it in enumerate(items):
        write(it["name"], it["split"], it["kind"], it["source"], it["boxes"], link=it["image"])
        need_webcam = it["split"] == "test" or rng.random() < WEBCAM_SHARE
        worn = it["split"] == "train" and it["boxes"] and it["kind"] in WORN_KINDS | {"rf-headphones-zoom"}
        if not (need_webcam or worn):
            continue
        image = Image.open(it["image"]).convert("RGB")
        if need_webcam:
            kind = f"{it['kind']}@webcam" if it["split"] == "test" else it["kind"]
            look = random.Random(it["name"]) if it["split"] == "test" else rng
            write(f"{it['name']}__webcam", it["split"], kind, it["source"], it["boxes"], image=webcam_look(image, look))
        if worn:
            for k, target in enumerate(rng.sample(it["boxes"], min(MAX_EAR_CROPS_PER_IMAGE, len(it["boxes"])))):
                made = ear_crop(image, it["boxes"], target, rng)
                if made is None:
                    continue
                crop, inside = made
                if rng.random() < 0.6:
                    crop = webcam_look(crop, rng)
                write(f"{it['name']}__ear{k}", "train", "ear-closeup", it["source"], inside, image=crop)
                positive_ear_crops[NAMES[target[0]]] += 1
        if (n + 1) % 1000 == 0:
            print(f"  wrote {n + 1}/{len(items)} source images", flush=True)
    stats.update({f"train: ear close-ups with {k}": v for k, v in positive_ear_crops.items()})

    # Bare ears: as many as device close-ups, from head crops of people without headphones.
    bare_sources = [it for it in items if it["split"] == "train" and it["kind"] == "negative-hard"]
    for k in range(sum(positive_ear_crops.values())):
        it = bare_sources[k % len(bare_sources)]
        crop = bare_ear_crop(Image.open(it["image"]).convert("RGB"), rng)
        if rng.random() < 0.6:
            crop = webcam_look(crop, rng)
        write(f"{it['name']}__bareear{k}", "train", "negative-bare-ear", "open-images", [], image=crop)
    stats["train: bare-ear close-ups"] = sum(positive_ear_crops.values())

    # 4. Lists, data.yaml, crops.csv, report, review sheets.
    for split in ("train", "val", "test"):
        files = sorted(str(p).replace("\\", "/") for p in (OUT / "images" / split).glob("*.jpg"))
        (OUT / f"{split}.txt").write_text("\n".join(files) + "\n")
    (OUT / "data.yaml").write_text(
        f"path: {str(OUT).replace(chr(92), '/')}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        f"names:\n  0: headphones\n  1: earbuds\n")
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "source", "classes"])
        w.writerows(rows)
    for name in ("ATTRIBUTION-lvis.csv", "ATTRIBUTION-v2-sources.csv"):
        if (V3 / name).exists():
            shutil.copy2(V3 / name, OUT / name)
    report = {"stats": dict(sorted(stats.items())), "classes": NAMES, "prompts": {NAMES[g] if g >= 0 else "dropped": p for g, p in PROMPTS.items()},
              "licences": "as headphones-public-v3 (Open Images CC BY, Roboflow CC BY 4.0, LVIS CC BY 4.0 on COCO/Flickr images)"}
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")
    review_sheets(review)
    print(json.dumps(report["stats"], indent=1))


def review_sheets(review) -> None:
    """Random CLIP decisions per source and class, to check by eye."""
    folder = OUT / "review"
    folder.mkdir(exist_ok=True)
    r = random.Random(0)
    for (source, group), entries in review.items():
        pick = r.sample(entries, min(30, len(entries)))
        sheet = Image.new("RGB", (6 * 160, ((len(pick) + 5) // 6) * 172), "black")
        for k, (path, box, confidence) in enumerate(pick):
            # The box is in the middle of its context crop.
            crop = context_crop(Image.open(path).convert("RGB"), box).resize((160, 160))
            tile = Image.new("RGB", (160, 172), "black")
            tile.paste(crop, (0, 0))
            ImageDraw.Draw(tile).text((2, 160), f"{confidence:.2f}", fill="white")
            sheet.paste(tile, ((k % 6) * 160, (k // 6) * 172))
        label = NAMES[group] if group >= 0 else "case-dropped"
        sheet.save(folder / f"{source}-{label}.jpg", quality=80)


if __name__ == "__main__":
    main()
