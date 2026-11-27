# Model card: `headphone-detection-v3`

**Status: experimental. Trained on public data only.** v3 is the third headphone model and the
**best one for earbuds and wired earphones**. It uses the same class and output as v1 and v2, at
input size **640** instead of 416. It was the app's default together with v1 until
`headphone-detection-v4` (one model combining both) replaced the pair; it remains selectable.

## What it does

It finds **headphones, headsets, wired earphones and wireless earbuds worn on or around the
head**, as one class, `headphones`.

| | |
| --- | --- |
| Architecture | YOLO26n (2.4 M parameters), **fine-tuned from `headphone-detection-v2`** (all 708 weights transferred) |
| Input / output | A square crop around one head, letterboxed to **640×640** (v1/v2: 416). Output `[1, 300, 6]` (end-to-end, no NMS) |
| Files | `yolo26n-headphones-640-fp32.onnx` (9.9 MB), SHA-256 `1def4383934cedcb40e98f79408a343f4b76144459bcf9d86c13f18be284a57a`; `best.pt` (5.4 MB), SHA-256 `2c0f6933cc3f2bc3b1c4b00e8381ad60674d22e449e2f68816c57e7c7d6005a6`; `metrics.json`; `training/` |

Why 640: a wired earbud is a few pixels in a webcam head crop, and at 640 it covers more of the
model's smallest feature grid. In the browser a 640 check costs about 2.4× a 416 one.

## Training data

The data is built by `models/scripts/build_headphone_dataset_v3.py` into
`models/datasets/headphones-public-v3/`, with credits in `ATTRIBUTION-lvis.csv` and
`ATTRIBUTION-v2-sources.csv`. It is **everything v2 used plus LVIS v1**:
- **What LVIS is:** labels on everyday COCO photos (annotations CC BY 4.0; photos under their
  Flickr licences).
- **Earphone photos:** every photo with "earphone" (synonyms: earpiece, headphone) or "headset"
  boxes **whose labels LVIS marks as complete**. Each earphone gives two crops: close (earphone
  about 1/3 of the crop) and wide (about 1/6). Many are **people wearing wired earbuds**: on the
  phone, skateboarding, at desks.
- **Earphone-free photos:** photos LVIS **verified to contain no earphone**. Those with earrings
  give crops around the earrings, as look-alikes (only 21 such photos exist); a few others are used
  whole.
- **Splits:** LVIS train photos go to train/val (10% val); LVIS val photos go to test only.

| Images | train | val | test |
| --- | --- | --- | --- |
| v2's data (Open Images head crops + 7 Roboflow sets) | 5,746 | 700 | 2,181 |
| LVIS earphone crops | 1,068 (1,369 boxes) | 109 | **246** (308 boxes) |
| LVIS earphone-free crops (earrings, others) | 301 | 27 | 61 |
| **Total** | 7,115 | 836 | 2,488 |

A quarter of the LVIS earphone boxes are under 7% of the crop width: earbud-sized.

## Training

30 epochs took **1.3 hours** on the RTX 4050 Laptop GPU (Ultralytics 8.4.216, torch
2.15.0+cu132).
- **Settings:** image size 640, batch 16, no data-loader worker processes, early stopping after 12
  epochs without improvement (not reached).
- **Kept weights:** epoch 27. Validation then read precision 0.66, recall 0.54, mAP50 0.57,
  mAP50-95 0.30.
- **One problem:** the test step after training first crashed (Windows error 1455) because it
  started 8 data-loader workers. The script now uses no workers there either.

## Results: v3 against v2 and v1 on the same held-out test set

Each model was run at the input size it was trained at. Each row is the share of test images with
anything found at score ≥ 0.35, the app's threshold.

| Test images | n | **v3** | v2 | v1 |
| --- | --- | --- | --- | --- |
| **Real-world earphones** (LVIS, many wired earbuds) | 246 | **52%** | 30% | 19% |
| Earphones / earbuds worn (Roboflow) | 9 | **78%** | 56% | 0% |
| Over-ear headphones (Roboflow) | 82 | **95%** | 94% | 28% |
| Headphones worn, Open Images head crops | 27 | **78%** | 67% | 78% |
| Headphones not worn, Open Images | 107 | 92% | 96% | **97%** |
| Earbuds on tables (Roboflow) | 8 | 38% | **62%** | 38% |
| **False alarms:** heads without headphones, look-alikes | 1,304 | 2% | 2% | **1%** |
| **False alarms:** other heads without headphones | 626 | 6% | 5% | **4%** |
| **False alarms:** LVIS earphone-free photos | 60 | **8%** | 13% | 20% |

Boxes on the whole (harder) v3 test set: precision 0.59, recall 0.52, mAP50 0.52, mAP50-95 0.27.

**Our own photos** (`test-assets/images`, head crop from the person box):

| Photo | v3 (ONNX) | v2 | v1 |
| --- | --- | --- | --- |
| Wired earphones, side view | **0.43 (0.56): detected** | 0.17 | 0.00 |
| Wired earphones, frontal | 0.20 (0.19): below 0.35 | 0.00 | 0.00 |
| Over-ear headphones on the ears | **0.21 (0.18): missed** | 0.46 | 0.82 |
| Over-ear headphones around the neck | 0.77 (0.82) | 0.71 | 0.81 |
| No headphones (3 photos) | 0.00–0.01 | 0.00 | 0.00 |

## What this means

- **Better earbud detection:** v3 finds 52% of real-world earphones against v2's 30%. That test
  has 246 images, so the gain is real, not noise. It is also the first model to detect one of our
  own wired-earphone photos.
- **It is not better at everything:** it misses an over-ear photo that v1 scores 0.82, and it
  raises slightly more false alarms than v1. Hence **"v1 + v3 together"** in the app.
- **About half of real-world earbuds are still missed.** Treat "none found" as uncertain.

## Limitations

- **Mostly photos, not webcam frames:** stock and Flickr photos, few webcam frames. Real webcam
  results are not measured.
- **Few verified earring look-alikes:** only 21 photos.
- **Wired and wireless are not told apart,** and neither are earbuds and headphones: one class.
- **Fairness across skin tones and hairstyles is not measured.**

## Next

- **Webcam recordings of real candidates, made with consent:** wired and wireless earbuds, front
  and side, varied lighting, plus no-earbud recordings. Fine-tune from this `best.pt` into
  `headphone-detection-v4`.
- **The webcam proctoring datasets on Roboflow Universe** (not downloadable automatically): see
  the README's model section.

## Reproduce

```bash
cd models
.venv/Scripts/python -m pip install --no-cache-dir ijson   # streams the 1.1 GB LVIS label file
curl -o .cache/lvis/lvis_v1_train.json.zip https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip
curl -o .cache/lvis/lvis_v1_val.json.zip   https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip
.venv/Scripts/python -I scripts/build_headphone_dataset_v3.py
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v3 --imgsz 640 --epochs 30 --batch 16 --workers 0 \
  --baseline headphone-detection-v1/best.pt headphone-detection-v2/best.pt
```
