"""
Extracts Roboflow YOLO exports safely and reports what is in them, before they are used.

    python -I scripts/inspect_roboflow_zips.py <folder with *.zip>

For each zip: extracts only images, labels and data.yaml/README into
models/datasets/roboflow-raw/<dataset name from README>/ (paths checked; nothing executed), then
prints the dataset name, source URL, licence, classes, images per split and boxes per class, and
writes a sample sheet with boxes per class to models/datasets/roboflow-raw/_sheets/.
"""
from __future__ import annotations

import ast
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "roboflow-raw"
SHEETS = RAW / "_sheets"
KEEP = re.compile(r"\.(jpg|jpeg|png|txt|yaml)$", re.I)
COLORS = ["#ff3b30", "#34c759", "#0a84ff", "#ffcc00", "#bf5af2", "#ff9f0a", "#64d2ff", "#ffffff"]


def dataset_name(z: zipfile.ZipFile, fallback: str) -> tuple[str, str, str]:
    """(folder name, url, licence) from README.dataset.txt / README.roboflow.txt."""
    text = ""
    for n in z.namelist():
        if n.lower().endswith("readme.dataset.txt") or n.lower().endswith("readme.roboflow.txt"):
            text += z.read(n).decode("utf-8", "replace")[:4000] + "\n"
    url = (re.search(r"https://universe\.roboflow\.com/\S+", text) or [""])[0]
    licence = (re.search(r"License:\s*(.+)", text) or [None, ""])[1].strip()
    # The zip's own name carries the version (README URLs often do not): "Earphone Detection.v4i.yolo26".
    name = "new_" + fallback.removesuffix(".yolo26").removesuffix(".yolov8")
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name), url, licence


def extract(zp: Path) -> tuple[Path, str, str]:
    with zipfile.ZipFile(zp) as z:
        name, url, licence = dataset_name(z, zp.stem)
        target = (RAW / name).resolve()
        target.mkdir(parents=True, exist_ok=True)
        for info in z.infolist():
            dest = (target / info.filename).resolve()
            if not str(dest).startswith(str(target)):
                raise SystemExit(f"{zp.name}: unsafe path {info.filename}")
            if info.is_dir() or KEEP.search(info.filename):
                z.extract(info, target)
    return target, url, licence


def report(folder: Path, url: str, licence: str) -> None:
    yaml_text = (folder / "data.yaml").read_text(encoding="utf-8", errors="replace")
    names = ast.literal_eval(re.search(r"^names:\s*(\[.*\])\s*$", yaml_text, re.M).group(1))
    images, boxes, with_box = Counter(), Counter(), Counter()
    pairs = {}
    for img in folder.rglob("*"):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png") or "images" not in img.parts:
            continue
        split = img.parent.parent.name
        images[split] += 1
        lab = img.parent.parent / "labels" / (img.stem + ".txt")
        cls = [int(l.split()[0]) for l in (lab.read_text().splitlines() if lab.exists() else []) if len(l.split()) == 5]
        for c in cls:
            boxes[names[c] if c < len(names) else str(c)] += 1
            pairs.setdefault(c, []).append((img, lab))
        with_box["with boxes" if cls else "empty"] += 1
    print(f"\n== {folder.name}\n   {url}\n   licence: {licence or '?'}\n   classes: {names}")
    print(f"   images: {dict(images)} ({dict(with_box)})\n   boxes: {dict(boxes)}")
    # One sheet: up to 6 images per class, boxes coloured by class.
    rng = random.Random(0)
    tiles = []
    for c in sorted(pairs):
        for img, lab in rng.sample(pairs[c], min(6, len(pairs[c]))):
            im = Image.open(img).convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            for line in lab.read_text().splitlines():
                v = line.split()
                if len(v) != 5:
                    continue
                k, x, y, w, h = int(v[0]), *map(float, v[1:])
                d.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], outline=COLORS[k % 8], width=max(2, W // 160))
            im.thumbnail((220, 220))
            t = Image.new("RGB", (220, 234), "black")
            t.paste(im, ((220 - im.width) // 2, 0))
            ImageDraw.Draw(t).text((3, 220), f"{names[c] if c < len(names) else c}"[:34], fill=COLORS[c % 8])
            tiles.append(t)
    if tiles:
        cols = 6
        sheet = Image.new("RGB", (cols * 220, ((len(tiles) + cols - 1) // cols) * 234), "black")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 220, (i // cols) * 234))
        SHEETS.mkdir(parents=True, exist_ok=True)
        sheet.save(SHEETS / f"{folder.name}.jpg", quality=80)


def main() -> None:
    src = Path(sys.argv[1])
    for zp in sorted(src.glob("*.zip")):
        try:
            folder, url, licence = extract(zp)
        except zipfile.BadZipFile:
            print(f"\n== {zp.name}: not a zip file (download failed?)")
            continue
        report(folder, url, licence)


if __name__ == "__main__":
    main()
