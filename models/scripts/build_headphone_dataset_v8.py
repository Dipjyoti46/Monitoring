"""
Builds the training set for headphone-detection-v8: v6's data plus SMALL-SCALE copies, at the size
earbuds have in the app.

Why (tested on v6, 2026-12-09): an earbud that v6 finds in a good photo is lost about 3 times in 4
when it is re-made the way the app sees it: ~10 camera pixels across, enlarged to ~22 px in the
640 model input (a 640x480 webcam, head crop ~290 px). v6 never practised this: its worn earbuds
are 74 px in the model input (median), only 6.5% are under 22 px, and Ultralytics enlarges every
training image to 640 (the webcam-quality copies too), so small earbuds were blurry but never small.

Each small-scale copy is made like a webcam head crop:
- the photo is shrunk (antialiased) so one earbud is s camera pixels across (s = 6-20);
- a square window of C camera pixels around it is the "crop", C = 640 * s / t, where t is the
  earbud's size in the model input: t = s x 1.0-2.6 (live head check, 1280x720 .. 640x480) or
  t = s x 3-7 (ear close-up of the ear check);
- training enlarges the C-pixel image to 640 (bilinear), exactly as the browser does;
- where the photo does not fill the window, the rest is filled with photos without any device (as
  YOLO's own mosaic does), then the whole crop gets webcam noise, dimming and JPEG.
Headphone photos and photos without any device get the same treatment, in proportion, so neither
the blur nor the filled windows can mean "earbuds".

Test copies (kinds "small-*", "negative-small-*"), made from v6's test photos the same way at fixed
settings, so v6 and v8 are compared on the same images:
- small-earbuds-head: s = 8-14, t = 2.2 s (live head check at 640x480);
- small-earbuds-ear:  s = 8-14, t = 6.4 s (ear close-up at 640x480);
- small-headphones-head; negative-small-head / -ear (people and ears without any device).

    python scripts/build_headphone_dataset_v8.py
"""
from __future__ import annotations

import csv
import io
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_headphone_dataset_v5 as v5  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "datasets" / "headphones-public-v6"
OUT = ROOT / "datasets" / "headphones-public-v8"
H, E = v5.HEADPHONES, v5.EARBUDS
NAMES = v5.NAMES
INPUT = 640

# Photos of worn / real-world devices (v6 kinds). Product photos, ear close-ups and earbud tangles
# are left out: shrunk to webcam size they are not what a head crop shows.
EARBUD_KINDS = {"hed-wearing-earphones", "lvis-earphone", "new-earbuds-real", "rf-earphones", "rf-mixed", "positive", "worn-no-head-box"}
HEADPHONE_KINDS = {"hed-wearing-headphones", "positive", "rf-headphones", "worn-no-head-box", "lvis-earphone"}
NEGATIVE_KINDS = {"negative-hed-not-wearing", "negative-easy", "negative-hard", "negative-bare-ear", "negative-lvis-earring",
                  "negative-lvis-other", "negative-same-image"}
ALWAYS_NEGATIVE = {"negative-hed-not-wearing", "negative-lvis-earring"}  # all of them: the closest look-alikes
FILLER_KINDS = {"negative-easy", "negative-hard", "negative-lvis-other"}
COPIES = {"train": 2, "val": 1}
HEADPHONE_SHARE = {"train": 700, "val": 120}  # worn-headphone copies per split (at most)
MIN_BOX_INPUT_PX = 6  # labels smaller than this in the model input are dropped (unlearnable)
TEST_NEGATIVES = 150  # per negative kind and mode (negative-easy, negative-hard), plus all not-wearing heads


def earbud_st(r: random.Random, mode: str | None = None) -> tuple[float, float]:
    """(s, t): earbud camera pixels and its size in the 640 model input."""
    if mode == "head":
        s = r.uniform(8, 14)
        return s, 2.2 * s
    if mode == "ear":
        s = r.uniform(8, 14)
        return s, 6.4 * s
    s = r.uniform(6, 20)
    t = s * (r.uniform(1.0, 2.6) if r.random() < 0.6 else r.uniform(3.0, 7.0))
    return s, max(t, 12.0)


def headphone_st(r: random.Random, mode: str | None = None) -> tuple[float, float]:
    s = r.uniform(20, 45) if mode else r.uniform(16, 70)
    t = s * (2.2 if mode == "head" else r.uniform(1.0, 2.6) if r.random() < 0.7 else r.uniform(2.5, 5.0))
    return s, min(t, 400.0)


def degrade(image: Image.Image, r: random.Random) -> Image.Image:
    """Webcam look on the finished crop: dim, flat, noisy, JPEG (sizes are already the camera's)."""
    image = ImageEnhance.Brightness(image).enhance(r.uniform(0.55, 1.05))
    image = ImageEnhance.Contrast(image).enhance(r.uniform(0.75, 1.05))
    image = ImageEnhance.Color(image).enhance(r.uniform(0.7, 1.05))
    a = np.asarray(image, dtype=np.float32)
    a = a + np.random.default_rng(r.randrange(1 << 30)).normal(0, r.uniform(0.5, 4.0), a.shape)
    image = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=r.randint(45, 85))
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def axis(size: int, C: int, lo: float | None, hi: float | None, r: random.Random) -> tuple[int, int]:
    """(source offset, paste offset) along one axis: a C-window of a long axis that keeps [lo, hi]
    inside, or the whole short axis pasted at a random place."""
    if size >= C:
        a, b = 0, size - C
        if lo is not None:
            a, b = max(a, int(np.ceil(hi - C))), min(b, int(lo))
        if a > b:
            return -1, -1
        return r.randint(a, b), 0
    return 0, r.randint(0, C - size)


def compose(image: Image.Image, boxes, f: float, C: int, target, fillers: list[Path], r: random.Random):
    """The photo shrunk by f, in a C x C window (camera pixels) that holds the target box whole.
    Returns (crop, labels) or None if a labelled device would be cut badly."""
    W, Hh = image.size
    w, h = max(1, round(W * f)), max(1, round(Hh * f))
    small = image.resize((w, h), Image.BILINEAR)  # Pillow antialiases when shrinking
    px = [(c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h) for c, cx, cy, bw, bh in boxes]
    t = px[target] if target is not None else None
    ox, dx = axis(w, C, t and t[1], t and t[3], r)
    oy, dy = axis(h, C, t and t[2], t and t[4], r)
    if ox < 0 or oy < 0:
        return None
    canvas = Image.new("RGB", (C, C), (114, 114, 114))
    if w < C or h < C:  # fill the rest with photos without any device, 2 x 2
        half = (C + 1) // 2
        for k, fp in enumerate(r.sample(fillers, 4)):
            tile = ImageOps.fit(Image.open(fp).convert("RGB"), (half, half), Image.BILINEAR)
            canvas.paste(tile, ((k % 2) * half, (k // 2) * half))
    canvas.paste(small.crop((ox, oy, ox + min(w, C), oy + min(h, C))), (dx, dy))
    labels = []
    for c, x1, y1, x2, y2 in px:
        x1, x2, y1, y2 = x1 - ox + dx, x2 - ox + dx, y1 - oy + dy, y2 - oy + dy
        area = max(1e-9, (x2 - x1) * (y2 - y1))
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(C, x2), min(C, y2)
        inside = max(0, cx2 - cx1) * max(0, cy2 - cy1) / area
        if inside >= 0.6:
            if max(cx2 - cx1, cy2 - cy1) * INPUT / C >= MIN_BOX_INPUT_PX:
                labels.append((c, (cx1 + cx2) / 2 / C, (cy1 + cy2) / 2 / C, (cx2 - cx1) / C, (cy2 - cy1) / C))
        elif inside > 0.15:
            return None
    return canvas, labels


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    kinds = {row["name"]: row["kind"] for row in csv.DictReader(open(V6 / "crops.csv", encoding="utf-8"))}
    stats: Counter = Counter()
    rows = []
    review = []

    def items(split):
        """(path, kind, boxes) of v6's original photos in a split (no webcam copies)."""
        for line in (V6 / f"{split}.txt").read_text().splitlines():
            p = Path(line.strip())
            if not line.strip() or "__webcam" in p.stem:
                continue
            yield p, kinds.get(p.stem, "?").split("@")[0], v5.read_yolo(v5.label_path(p))

    def write(name, split, kind, source, crop, labels):
        crop.save(OUT / "images" / split / f"{name}.jpg", "JPEG", quality=95)
        (OUT / "labels" / split / f"{name}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))
        rows.append([name, split, kind, len(labels), source, "+".join(sorted({NAMES[b[0]] for b in labels}))])
        stats[f"{split}: {kind}"] += 1
        if len(review) < 400 and labels and kind.startswith(("small-earbuds", "small-train-earbuds")):
            review.append((name, split))

    counter = [0]

    def name_for(stem):
        counter[0] += 1
        return f"s8_{counter[0]:05d}_{stem}"[:150]

    def make(split, p, kind_out, boxes, cls, st, fillers, r, mode=None):
        """One small-scale copy sized by a random `cls` box (or, for a photo without devices, by its width)."""
        image = Image.open(p).convert("RGB")
        W, Hh = image.size
        for _ in range(4):
            s, t = st(r, mode)
            C = max(48, round(INPUT * s / t))
            if cls is None:
                f = min(1.0, C * r.uniform(0.5, 1.4) / max(W, Hh))
                made = compose(image, boxes, f, C, None, fillers, r)
            else:
                cands = [i for i, b in enumerate(boxes) if b[0] == cls and max(b[3] * W, b[4] * Hh) >= 8
                         and max(b[3] * W, b[4] * Hh) / max(1e-9, min(b[3] * W, b[4] * Hh)) <= 4]
                if not cands:
                    stats[f"{split}: skipped (no usable {NAMES[cls]} box)"] += 1
                    return
                i = r.choice(cands)
                L = max(boxes[i][3] * W, boxes[i][4] * Hh)
                f = min(1.0, s / L)
                made = compose(image, boxes, f, C, i, fillers, r)
            if made:
                crop, labels = made
                write(name_for(p.stem), split, kind_out, kind_of[p], degrade(crop, r), labels)
                return
        stats[f"{split}: skipped (a device would be cut)"] += 1

    kind_of: dict[Path, str] = {}
    for split in ("train", "val", "test"):
        r = random.Random(f"v8-{split}")
        pool = list(items(split))
        for p, k, _ in pool:
            kind_of[p] = k
        fillers = [p for p, k, b in pool if k in FILLER_KINDS and not b]
        earbuds = [(p, b) for p, k, b in pool if k in EARBUD_KINDS and any(x[0] == E for x in b)]
        headphones = [(p, b) for p, k, b in pool if k in HEADPHONE_KINDS and b and all(x[0] == H for x in b)]
        negatives = [(p, k) for p, k, b in pool if k in NEGATIVE_KINDS and not b]
        stats[f"{split}: sources earbuds / headphones / negatives / fillers"] = f"{len(earbuds)} / {len(headphones)} / {len(negatives)} / {len(fillers)}"

        if split == "test":
            for p, b in earbuds:
                rr = random.Random(p.stem)
                make(split, p, "small-earbuds-head", b, E, earbud_st, fillers, rr, "head")
                make(split, p, "small-earbuds-ear", b, E, earbud_st, fillers, rr, "ear")
            for p, b in headphones:
                make(split, p, "small-headphones-head", b, H, headphone_st, fillers, random.Random(p.stem), "head")
            chosen = [p for p, k in negatives if k == "negative-hed-not-wearing"]
            for k in ("negative-easy", "negative-hard"):
                chosen += random.Random(k).sample([p for p, kk in negatives if kk == k], TEST_NEGATIVES)
            for p in chosen:
                rr = random.Random(p.stem)
                make(split, p, "negative-small-head", [], None, earbud_st, fillers, rr, "head")
                make(split, p, "negative-small-ear", [], None, earbud_st, fillers, rr, "ear")
            continue

        n_pos = 0
        for p, b in earbuds:
            for _ in range(COPIES[split]):
                make(split, p, "small-train-earbuds", b, E, earbud_st, fillers, r)
                n_pos += 1
        hp = r.sample(headphones, min(HEADPHONE_SHARE[split], len(headphones)))
        for p, b in hp:
            make(split, p, "small-train-headphones", b, H, headphone_st, fillers, r)
        # As many without any device as with: every not-wearing head and earring photo, the rest at random.
        want = n_pos + len(hp)
        first = [p for p, k in negatives if k in ALWAYS_NEGATIVE]
        rest = [p for p, k in negatives if k not in ALWAYS_NEGATIVE]
        chosen = first + r.sample(rest, max(0, min(len(rest), want - len(first))))
        for p in chosen:
            make(split, p, "negative-small-train", [], None, earbud_st, fillers, r)

    # Lists (v6's + new), data.yaml, crops.csv, report, review sheet.
    for split in ("train", "val", "test"):
        old = [l for l in (V6 / f"{split}.txt").read_text().splitlines() if l.strip()]
        new = sorted(str(p).replace("\\", "/") for p in (OUT / "images" / split).glob("*.jpg"))
        (OUT / f"{split}.txt").write_text("\n".join(old + new) + "\n")
        stats[f"{split}: images in total (v6 + new)"] = len(old) + len(new)
    (OUT / "data.yaml").write_text(
        f"path: {str(OUT).replace(chr(92), '/')}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: headphones\n  1: earbuds\n")
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "source", "classes"])
        with open(V6 / "crops.csv", encoding="utf-8") as old:
            for row in csv.reader(old):
                if row[0] != "name":
                    w.writerow(row)
        w.writerows(rows)
    report = {"stats": dict(sorted(stats.items())), "classes": NAMES, "licences": "as headphones-public-v6 (small-scale copies of its photos)"}
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")

    # Review sheet: small-scale earbud copies as the model sees them (enlarged to 160), boxes in red.
    picks = random.Random(0).sample(review, min(48, len(review)))
    sheet = Image.new("RGB", (8 * 160, ((len(picks) + 7) // 8) * 172), "black")
    for i, (name, split) in enumerate(picks):
        im = Image.open(OUT / "images" / split / f"{name}.jpg").resize((160, 160), Image.BILINEAR)
        d = ImageDraw.Draw(im)
        for c, x, y, bw, bh in v5.read_yolo(OUT / "labels" / split / f"{name}.txt"):
            d.rectangle([(x - bw / 2) * 160, (y - bh / 2) * 160, (x + bw / 2) * 160, (y + bh / 2) * 160], outline="red" if c == E else "cyan")
        size = Image.open(OUT / "images" / split / f"{name}.jpg").size[0]
        tile = Image.new("RGB", (160, 172), "black")
        tile.paste(im, (0, 0))
        ImageDraw.Draw(tile).text((2, 160), f"{split} crop {size}px", fill="white")
        sheet.paste(tile, ((i % 8) * 160, (i // 8) * 172))
    sheet.save(OUT / "review-small-copies.jpg", quality=85)
    print(json.dumps(report["stats"], indent=1))


if __name__ == "__main__":
    main()
