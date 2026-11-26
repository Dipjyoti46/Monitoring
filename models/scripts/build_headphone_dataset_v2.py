"""
Builds the training set for headphone-detection-v2: one class, "headphones" = any headphones,
headsets, wired earphones or wireless earbuds worn on or around the head.

It merges two sources:
  1. v1's Open Images head crops (models/datasets/headphones-public-v1, built by
     build_headphone_dataset.py). They are listed, not copied, and include ~3,700 heads without
     headphones that keep false alarms down.
  2. Public Roboflow Universe datasets of earphones, earbuds and headphones (YOLO exports, CC BY 4.0),
     extracted one folder per zip into models/datasets/roboflow-raw/.

    python scripts/build_headphone_dataset_v2.py [--zips ../Dataset/earbubs_headphone]

--zips first extracts each Roboflow zip safely into its own folder under models/datasets/roboflow-raw/
(skipping ones already there).

Writes models/datasets/headphones-public-v2/ (git-ignored):
  - images/ and labels/ for the Roboflow part;
  - train.txt, val.txt and test.txt (image paths from both sources);
  - data.yaml, crops.csv (source and kind per image), ATTRIBUTION.csv and build-report.json.

The public labels name things inconsistently ("Headphone" for wired earphones, "earphone" for
over-ear headsets), so all accepted classes become one. Duplicates are removed within a dataset
(Roboflow's augmented copies share a file stem) and across datasets (perceptual hash). A photo
that appears in any test or val split never appears in train.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import ast
import re

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "datasets" / "headphones-public-v1"
OUT = ROOT / "datasets" / "headphones-public-v2"
RAW = ROOT / "datasets" / "roboflow-raw"


def extract_zips(folder: Path) -> None:
    """Each zip into its own new folder; only images, labels and yaml; no paths outside it."""
    import zipfile

    RAW.mkdir(parents=True, exist_ok=True)
    for zp in sorted(folder.glob("*.zip")):
        target = (RAW / zp.stem.replace(".yolo26", "")).resolve()
        if target.exists():
            continue
        target.mkdir()
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                dest = (target / info.filename).resolve()
                if not str(dest).startswith(str(target)):
                    raise SystemExit(f"{zp.name}: unsafe path {info.filename}")
                if info.is_dir() or re.search(r"\.(jpg|jpeg|png|txt|yaml)$", info.filename, re.I):
                    z.extract(info, target)
        print(f"extracted {zp.name}")

# folder -> (kind, source classes kept as "headphones", source page, note)
SOURCES = {
    "Auriculares2.v7i": ("rf-headphones", {"headphone"}, "https://universe.roboflow.com/avantic/auriculares2",
                         "over-ear headphones worn; 'not-headphone' boxes dropped (image kept as negative)"),
    "Headset_detection.v1i": ("rf-headphones", {"Headphone"}, "https://universe.roboflow.com/vaishnavi-nfywf/headset_detection-6hp5r",
                              "over-ear headphones worn, one box per ear cup"),
    "new.v1i": ("rf-headphones", {"Head_Phone"}, "https://universe.roboflow.com/veereshg9921-gmail-com/new-n06nc",
                "over-ear headphones worn"),
    "earbuds-dectedtion.v1i": ("rf-earphones", {"earphone"}, "https://universe.roboflow.com/earbuds/earbuds-dectedtion-ujikd",
                               "wireless earbuds worn"),
    "earphones.v1i": ("rf-earphones", {"Headphone"}, "https://universe.roboflow.com/vaishnavi-nfywf/earphones-v9jcw",
                      "wired in-ear earphones worn (labelled 'Headphone')"),
    "earphones.v2i": ("rf-mixed", {"earphone"}, "https://universe.roboflow.com/yolo-busmm/earphones-lhzir",
                      "wired earphones and over-ear headsets, both labelled 'earphone'"),
    "highlighters_earbuds_detection.v1i": ("rf-earbud-objects", {"Earbud"},
                                           "https://universe.roboflow.com/yolov8-dataset-41ml5/highlighters_earbuds_detection",
                                           "earbuds and cases on tables; highlighter boxes dropped, images without earbuds skipped"),
}
SKIPPED = {
    "Auriculares2.v2i": "random zoomed crops of Auriculares2, about half without any box",
    "Auriculares2.v3i": "random zoomed crops of Auriculares2, about half without any box",
    "Auriculares2.v5i": "older version of Auriculares2 (v7 used)",
    "Auriculares2.v6i": "older version of Auriculares2 (v7 used)",
}
SPLIT_NAMES = {"train": "train", "valid": "val", "test": "test"}
NEAR_DUPLICATE_BITS = 4  # dHash Hamming distance at or below this = same photo


def dhash(path: Path) -> int:
    g = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


def stem_of(path: Path) -> str:
    """Roboflow names copies <original>.rf.<hash>; the original part identifies the photo."""
    return path.stem.split(".rf.")[0]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    # 1. Every Roboflow image with its source split, converted labels and fingerprint.
    items = []
    stats = Counter()
    for folder, (kind, keep, _url, _note) in SOURCES.items():
        d = RAW / folder
        # Roboflow writes `names: ['a', 'b']` (a Python-style list literal; read as data, not code).
        names = ast.literal_eval(re.search(r"^names:\s*(\[.*\])\s*$", (d / "data.yaml").read_text(encoding="utf-8"), re.M).group(1))
        for image in sorted(d.glob("*/images/*")):
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            boxes, dropped = [], 0
            for line in (label.read_text().splitlines() if label.exists() else []):
                v = line.split()
                if len(v) == 5 and names[int(v[0])] in keep:
                    boxes.append("0 " + " ".join(v[1:5]))
                elif v:
                    dropped += 1
            stats[f"{folder}: boxes dropped (other classes or polygons)"] += dropped
            if kind == "rf-earbud-objects" and not boxes:
                stats[f"{folder}: images without earbuds skipped"] += 1
                continue
            items.append({"folder": folder, "kind": kind, "image": image, "boxes": boxes,
                          "split": SPLIT_NAMES.get(image.parent.parent.name, "train"),
                          "group": f"{folder}/{stem_of(image)}", "hash": dhash(image)})

    # 2. Group copies of the same photo: same stem in a dataset, or near-identical across datasets.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in items:
        find(it["group"])
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if a["group"] != b["group"] and bin(a["hash"] ^ b["hash"]).count("1") <= NEAR_DUPLICATE_BITS:
                parent[find(a["group"])] = find(b["group"])
    groups = defaultdict(list)
    for it in items:
        groups[find(it["group"])].append(it)

    # 3. One split per photo: test or val wins over train (no leakage). Datasets without their own
    #    test/val splits get 10% test, 10% val by a stable hash of the photo.
    lists = {"train": [], "val": [], "test": []}
    crops = []
    has_own_splits = {f: (RAW / f / "valid").exists() or (RAW / f / "test").exists() for f in SOURCES}
    for key, members in sorted(groups.items()):
        splits = {m["split"] for m in members}
        if "test" in splits:
            split = "test"
        elif "val" in splits:
            split = "val"
        elif not any(has_own_splits[m["folder"]] for m in members):
            bucket = zlib.crc32(key.encode()) % 10
            split = "test" if bucket == 0 else "val" if bucket == 1 else "train"
        else:
            split = "train"
        if len({m["folder"] for m in members}) > 1:
            stats["photos found in more than one dataset"] += 1
        # Train keeps Roboflow's augmented copies; val/test keep one copy per photo.
        chosen = members if split == "train" else members[:1]
        stats[f"{split}: duplicate copies dropped"] += len(members) - len(chosen)
        for m in chosen:
            name = f"{m['folder'].split('.')[0]}_{m['image'].stem}"[:150]
            target = OUT / "images" / split / f"{name}{m['image'].suffix.lower()}"
            shutil.copy2(m["image"], target)
            (OUT / "labels" / split / f"{name}.txt").write_text("".join(b + "\n" for b in m["boxes"]))
            lists[split].append(target)
            kind = m["kind"] if m["boxes"] else "negative-roboflow"
            crops.append([name, split, kind, len(m["boxes"]), m["folder"]])
            stats[f"{split}: roboflow {kind} images"] += 1
            stats[f"{split}: roboflow boxes"] += len(m["boxes"])

    # 4. v1's Open Images head crops, referenced in place.
    with open(V1 / "crops.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            image = V1 / "images" / row["split"] / f"{row['name']}.jpg"
            if image.exists():
                lists[row["split"]].append(image)
                crops.append([row["name"], row["split"], row["kind"], int(row["boxes"]), "open-images"])
                stats[f"{row['split']}: open images {row['kind']} crops"] += 1

    for split, paths in lists.items():
        (OUT / f"{split}.txt").write_text("".join(f"{p.as_posix()}\n" for p in paths))
    (OUT / "data.yaml").write_text(
        "# Built by scripts/build_headphone_dataset_v2.py: Open Images head crops + Roboflow Universe (see ATTRIBUTION.csv).\n"
        f"path: {OUT.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n  0: headphones\n"
    )
    with open(OUT / "crops.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "kind", "boxes", "source"])
        w.writerows(sorted(crops))
    with open(OUT / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "licence", "source_page", "used_for"])
        for folder, (_kind, _keep, url, note) in SOURCES.items():
            w.writerow([folder, "CC BY 4.0", url, note])
        w.writerow(["Open Images V7 (head crops)", "annotations CC BY 4.0, images CC BY 2.0 as listed",
                    "models/datasets/headphones-public-v1/ATTRIBUTION.csv", "every photo listed there"])
    report = {"stats": dict(sorted(stats.items())), "skipped datasets": SKIPPED,
              "images per split": {k: len(v) for k, v in lists.items()}}
    (OUT / "build-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--zips":
        extract_zips(Path(sys.argv[2]))
    main()
