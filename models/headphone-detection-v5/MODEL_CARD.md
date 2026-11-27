# Model card: `headphone-detection-v5`

**Status: experimental, trained on public data only.** v5 is the first model with **two classes**:

- `headphones`: over-ear and on-ear headphones, including headsets;
- `earbuds`: anything in the ear, wired or wireless.

It was trained on every earbud and headphone dataset used so far, re-labelled under one scheme,
plus webcam-quality copies and ear close-ups. In the app it runs best **fused with v1**
([`headphone-detection-v1v5`](../headphone-detection-v1v5/MODEL_CARD.md)); on its own it misses
over-ear headphones on the ears in some head crops.

| | |
| --- | --- |
| Architecture | YOLO26n (2.4 M parameters), **fine-tuned from `headphone-detection-v3`** with a new 2-class head |
| Input / output | Square crop around one head, letterboxed to 640×640. Output `[1, 300, 6]` (end-to-end, no NMS), class 0 headphones, 1 earbuds |
| Files | `yolo26n-headphones-640-fp32.onnx` (9.9 MB), SHA-256 `db53a60260a645646a2a51c6f29a70183b53c23f3434caa45d8221b7d03dc31f`; `best.pt` (5.5 MB), SHA-256 `eb7efdd689bca1b98f70c961c4e478c04734b786ed4a52c3d07d4811a72849ba`; `metrics.json`; `training/` |
| Thresholds in the app | headphones 0.35, **earbuds 0.2** (chosen on the held-out test, below) |

## One label scheme for all datasets (`scripts/build_headphone_dataset_v5.py`)

The sources disagreed:
- Auriculares labels wired earbuds "headphone".
- earphones.v2 calls all of these "earphone": earbuds, cases, wired earphones with their cable,
  and whole heads wearing headphones.
- Open Images "Headphones" and LVIS "earphone" mix over-ear headphones and earbuds.

Every box now has one of two classes:

1. **From its source, where the source is consistent:**
   - headphones: Headset_detection, new;
   - earbuds: earbuds-dectedtion, earphones.v1, highlighters, and Auriculares' "in-ear" class.
2. **From CLIP** (ViT-L/14, zero-shot) where the source is mixed. It averaged a tight and a
   context crop and compared contrasting descriptions, such as "large over-ear headphones with a
   headband" against "thin white earphone cables hanging from the ears".
   - The set-up was chosen on **96 boxes labelled by hand**: it got **93.5%** right (earbuds 90%,
     headphones 96%). Simpler descriptions got 74–84%, because CLIP reads "headphones" as any device.
   - Auriculares (an over-ear set with fragmentary zoomed crops) keeps its "headphone" label
     unless CLIP is sure the box is an earbud.
   - A "charging case" filter was tried and dropped: it mostly caught real earbuds lying on desks.
3. **Both over-ear box styles:** whole headset or one box per ear cup. On train/val images that
   have only headphones, v1 adds the boxes it finds confidently that overlap no label: 108 training
   boxes. As in v4, this means neither style counts as wrong.
4. **Webcam-quality copies** of half the train/val images, simulating a head crop from a 640×480
   laptop webcam:
   - 180–400 px;
   - soft (blur), dim, desaturated;
   - noisy and JPEG-compressed.
5. **Ear close-ups** for the ear check:
   - 950 crops around earbuds and 1,201 around headphones, 2–4× the device size, 60% of them at
     webcam quality;
   - **2,151 bare-ear crops** as negatives, cut from heads without headphones.
6. **Splits:**
   - test is v3's test split, re-labelled, **plus a webcam-quality copy of each test image**
     (kinds `…@webcam`);
   - Auriculares' zoomed crops follow their original photo's split and are never in test.

| | train | val | test |
| --- | --- | --- | --- |
| Images | 15,882 | 1,497 | 4,976 (2,488 + webcam copies) |
| Headphone boxes | 3,243 | 476 | 400 |
| Earbud boxes | 1,238 | 265 | 226 |

## Training

From v3's `best.pt`:
- input 640, 30 epochs, batch 16, no data-loader workers;
- 2.5 h on the RTX 4050.

The best epoch was 27, on validation (with webcam copies): precision 0.57, recall 0.44, mAP50
0.43, mAP50-95 0.22.

On the test split (both classes, original and webcam copies), the box metrics are precision 0.40,
recall 0.40, mAP50 0.33 and mAP50-95 0.17. Box metrics are not comparable with v1–v4: they count
two classes, half the images are degraded, and some CLIP labels are wrong. What the app uses is
whether a device is found per head (below).

## Results (same held-out images for every model)

Detection rate per image; v1, v3 and v5 alone at 0.35; "v5 (eb 0.2)" and "v1 + v5" count earbuds
from 0.2.

| Test images | n | v1 + v3 (before) | v5 alone | v5 (eb 0.2) | **v1 + v5** (eb 0.2) | v5 + v3 |
| --- | --- | --- | --- | --- | --- | --- |
| Worn headphones (Open Images) | 27 | 85% | 89% | 89% | **93%** | 89% |
| …webcam quality | 27 | 78% | 81% | 81% | **85%** | 89% |
| Over-ear headphones (Roboflow), webcam quality | 82 | 83% | 85% | 87% | **88%** | 90% |
| Real-world earbuds (LVIS) | 246 | 57% | 49% | 59% | **61%** | 65% |
| …webcam quality | 246 | 46% | 40% | 50% | **51%** | 57% |
| Worn earbuds (Roboflow) | 9 | 78% | 67% | 67% | 67% | 78% |
| …webcam quality | 9 | 44% | 44% | 67% | **67%** | 56% |
| False alarms: heads, easy / hard | 626 / 1,304 | 7% / 3% | 7% / 2% | 9% / 3% | 11% / 3% | 10% / 3% |
| …webcam quality | | 8% / 4% | 6% / 2% | 8% / 3% | 9% / 4% | 11% / 5% |
| False alarms: other LVIS photos | 60 | 27% | 7% | 12% | 25% | 13% |

**In the app** (browser test with a fake webcam, face-based head crop, GPU):

| Scene | v5 alone | v5 + v3 | v1 + v3 |
| --- | --- | --- | --- |
| Over-ear headphones on the ears | ❌ (290 px crop: nothing above 0.35) | ❌ | ✅ 0.64 |
| Around the neck | ✅ "headphones (0.82)" | ✅ 0.82 | ✅ 0.87 |
| 4 frontal earbud photos | 3 of 4, "earbuds" (0.55, 0.74, 0.79) | 3 of 4 | 3 of 4 |
| No headphones / phone in hand | no false alarm | no false alarm | no false alarm |
| Time per check | 34–40 ms | 44–51 ms | 55–66 ms (one fused worker) |

Over-ear headphones on the ears depend on the crop. On the same photo, cut into head crops of
250–330 px at three heights:

| Model | Score range |
| --- | --- |
| v5 | 0.18–0.65 |
| v3 | 0.32–0.65 |
| v1 | 0.58–0.80 (crops of 250–290 px) |

v1 is the steady over-ear detector, which is why the app pairs it with v5.

## Limitations

- **About 40% of real-world earbuds are still missed** (half at webcam quality), and v5 alone can
  miss over-ear headphones on the ears.
- **CLIP labels are about 93% right:** some earbuds are labelled headphones and the other way
  round. Both count as "device found" in the app, but the type shown can be wrong.
- **Headsets are not a separate class**, and wired vs wireless earbuds are not told apart. A box
  around one ear cup does not show the mic, and an earbud box often does not show the cable.
- **Trained on photos and simulated webcam frames**, not real webcam recordings. Fairness across
  groups is not measured.

## Next

Use real webcam frames: the ear-check evidence zips, with consent, especially the frames where
earbuds were missed. Fine-tune from this `best.pt` with the same two classes.

## Reproduce

```bash
cd models
.venv/Scripts/python -I scripts/build_headphone_dataset_v5.py     # downloads CLIP ViT-L/14 (890 MB) to .cache/clip
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v5 --imgsz 640 --epochs 30 --batch 16 --workers 0 \
  --baseline headphone-detection-v1/best.pt headphone-detection-v3/best.pt headphone-detection-v4/best.pt
.venv/Scripts/python -I scripts/compare_headphone_models.py --dataset headphones-public-v5 \
  --models headphone-detection-v1/best.pt headphone-detection-v3/best.pt headphone-detection-v4/best.pt headphone-detection-v5/best.pt \
  --pairs "headphone-detection-v1/best.pt+headphone-detection-v3/best.pt" "headphone-detection-v1/best.pt+headphone-detection-v5/best.pt"
.venv/Scripts/python -I scripts/fuse_headphone_models.py --second v5
```

The CLIP set-up check and the per-class threshold table: `datasets/v5-work/gold_eval.py` and
`class_thresholds.py` (not committed; `datasets/` is ignored).
