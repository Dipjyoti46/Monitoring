# Model card: `headphone-detection-v2`

**Status: experimental. Trained on public data only.** This is the second headphone model. It
adds **wired earphones and wireless earbuds**, which `headphone-detection-v1` could not find. It
uses the same input, output and class as v1, so the app can switch to it with a configuration
change. In the app it ran together with v1 by default until `headphone-detection-v3`
replaced it ("v1 + v3"); "v1 + v2" and "v2 only" remain in Detection settings.

## What it does

It finds **headphones, headsets, wired earphones and wireless earbuds worn on or around the
head**, all as one class, `headphones`. The public datasets name these inconsistently (for
example, wired earphones labelled "Headphone" and over-ear headsets labelled "earphone"), so
separate classes would contradict each other.

| | |
| --- | --- |
| Architecture | YOLO26n (2.4 M parameters), **fine-tuned from `headphone-detection-v1`** (all 708 weights transferred) |
| Input / output | Same as v1: a square crop around one head, letterboxed to 416×416; output `[1, 300, 6]` (end-to-end, no NMS) |
| Files | `yolo26n-headphones-416-fp32.onnx` (9.8 MB, browser), SHA-256 `438d58ade5469287f48e74ce5bbd25919c5b89a510ba901b33daccd037c1625c`; `best.pt` (5.4 MB, for further training); `metrics.json`; `training/` |

## Training data

The data is built by `models/scripts/build_headphone_dataset_v2.py` into
`models/datasets/headphones-public-v2/`. Credits for every source are in its `ATTRIBUTION.csv`.

1. **v1's Open Images head crops:** 1,045 training crops with headphones, plus **3,742 heads
   without them**, which keep false alarms down.
2. **Seven public Roboflow Universe datasets (all CC BY 4.0),** downloaded by the user as YOLO
   exports:

| Dataset | Content | Used |
| --- | --- | --- |
| Auriculares2 v7 (avantic) | ~395 people with over-ear headphones, one box per ear cup | ✓ ("not-headphone" boxes dropped) |
| Headset_detection v1 | over-ear headphones worn | ✓ |
| new v1 | over-ear headphones worn | ✓ |
| earbuds-dectedtion v1 | wireless earbuds worn | ✓ |
| earphones v1 | wired earphones worn (labelled "Headphone") | ✓ |
| earphones v2 | wired earphones and over-ear headsets, both labelled "earphone" | ✓ |
| highlighters_earbuds_detection v1 | earbuds and cases on tables (plus highlighter pens) | earbud images only |
| Auriculares2 v2, v3 | random zoomed crops, about half without any box | ✗ |
| Auriculares2 v5, v6 | older versions of v7 | ✗ |

**Deduplication:** Roboflow's augmented copies (same file stem) and the same photo in several
datasets (perceptual hash; 14 found) count as one photo. A photo in any test or val split never
appears in train. Datasets without their own splits got 10% test and 10% val.

| Images | train | val | test |
| --- | --- | --- | --- |
| Open Images head crops | 4,787 | 538 | 2,071 |
| Roboflow, over-ear headphones | 680 | 119 | 82 |
| Roboflow, earphones and earbuds worn | 98 | 18 | 9 |
| Roboflow, earbuds on tables | 42 | 10 | 8 |
| Roboflow, mixed | 135 | 14 | 11 |
| **Total** | 5,746 | 700 | 2,181 |

## Training

40 epochs took **1.1 hours** on the RTX 4050 Laptop GPU (Ultralytics 8.4.216, torch
2.15.0+cu132).
- **Settings:** image size 416; batch 16 (memory limits on this laptop); data loading without
  worker processes; early stopping after 15 epochs without improvement (not reached).
- **Kept weights:** the best epoch by Ultralytics' fitness score, around epoch 33. Validation then
  read precision 0.70, recall 0.63, mAP50 0.66.

## Results: v2 against v1 on the same held-out test set

Each row is the share of test images where anything is found at score ≥ 0.35 (the app's
threshold). Results at 0.25 and 0.5 are in `metrics.json`.

| Test images | n | **v2** | v1 |
| --- | --- | --- | --- |
| **Earphones / earbuds worn** (Roboflow) | 9 | **56%** found | 0% |
| **Over-ear headphones** (Roboflow) | 82 | **94%** found | 28% |
| Mixed earphones and headsets (Roboflow) | 11 | **46%** found | 0% |
| Earbuds on tables (Roboflow) | 8 | **62%** found | 38% |
| Headphones worn, Open Images head crops | 27 | 67% found | **78%** |
| Headphones not worn, Open Images | 107 | 96% found | 97% |
| **False alarms:** heads without headphones, look-alikes near the head | 1,304 | 2% | **1%** |
| **False alarms:** other heads without headphones | 626 | 5% | **4%** |

**Boxes** on the whole test set: precision 0.74, recall 0.63, mAP50 0.69, mAP50-95 0.39.

**Our own photos** (`test-assets/images`, head crop from the person box, ONNX in brackets):

| Photo | v2 | v1 |
| --- | --- | --- |
| Over-ear headphones on the ears | 0.46 (0.53): detected | 0.82 |
| Over-ear headphones around the neck | 0.71 (0.82): detected | 0.81 |
| Wired earphones, side view | 0.17 (0.18): **below threshold** | 0.00 |
| Wired earphones, frontal | 0.00 (0.00): **missed** | 0.00 |
| No headphones (3 photos) | 0.00–0.03: no false alarm | 0.00 |

## What this means

- **v2 can find earphones and earbuds; v1 could not.** On the 9 worn-earbud test photos it found
  about half (56%), against none for v1. That sample is tiny: the true rate could be anywhere
  from about 25% to 85%.
- **v2 is much better on over-ear headphones in ordinary photos** (94% vs 28%). v1 had never seen
  one-box-per-ear-cup labels or these kinds of photos.
- **It costs a little elsewhere.** It finds slightly fewer of the Open Images worn headphones
  (67% vs 78%: 3 of 27 crops). It raises slightly more false alarms on heads without headphones
  (2–5% vs 1–4%). Its scores on our over-ear photos are lower, though still above the threshold.
- **Our two wired-earphone photos are still not found at 0.35** (0.17 and 0.00). Thin white
  cables and small earbuds in a 416 px head crop remain hard.

## Limitations

- **Few earphone examples:** 98 training photos of worn earphones and earbuds, and only 9 in the
  test set. Earbud results are rough indications.
- **Mixed labelling conventions:** whole-headset boxes (Open Images), one box per ear cup
  (Roboflow), and inline microphones boxed in one dataset. Presence detection is fine; box shapes
  vary.
- **Mostly not webcam images:** stock photos and Roboflow uploads. Results on real 640×480
  webcams are not measured, and fairness across skin tones and hairstyles is not measured.
- **"None found" still means "none found", not "none worn",** especially for earbuds.

## Next

- **Your own webcam recordings,** made with consent: earbuds and wired earphones, front and side,
  several people. This is the biggest remaining gap. Fine-tune from this model's `best.pt` into
  `headphone-detection-v3`.
- **Consider a lower threshold** (0.25) for earphones only once you have real webcam data to check
  false alarms.

## Reproduce

```bash
cd models
.venv/Scripts/python scripts/build_headphone_dataset_v2.py        # needs datasets/roboflow-raw/ (the zips, extracted)
.venv/Scripts/python scripts/train_headphones.py --model headphone-detection-v2 --epochs 40 --batch 16 --workers 0 --baseline headphone-detection-v1/best.pt
```
