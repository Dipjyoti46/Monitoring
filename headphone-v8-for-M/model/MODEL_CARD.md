# Model card: `headphone-detection-v8`

**Status: experimental, trained on public data only.** v8 has the same **two classes** as v5 and v6:

- `headphones`: over-ear and on-ear headphones, including headsets;
- `earbuds`: anything in the ear, wired or wireless.

v8 is v6 fine-tuned on v6's data plus **small-scale copies**. In the app, the webcam gives a worn
earbud about 10 camera pixels. The head check then enlarges it to about 22 px in the 640 input, and
the ear close-up to about 64 px. Few of the training earbuds were that small or that blurry. A test
on v6 confirmed that this mismatch is real: of 33 worn earbuds that v6 finds at full size, it finds
24% at the head-check size and 33% at the ear-close-up size.

v8 is better than v6 on worn and small earbuds, with the same false alarms. **The small-earbud
problem is only partly solved:** at about 10 camera pixels, v8 still misses more than half of the
earbuds.

| | |
| --- | --- |
| Architecture | YOLO26n (2.5 M parameters), **fine-tuned from `headphone-detection-v6`** (same 2-class head) |
| Input / output | Square crop around one head, letterboxed to 640×640. Output `[1, 300, 6]` (end-to-end, no NMS), class 0 headphones, 1 earbuds |
| Files | `yolo26n-headphones-640-fp32.onnx` (9.9 MB), SHA-256 `14d310f056e66b0fe2289c99559c9b0e657504f423ab910ffd470ab6ac7920f7`; `best.pt` (5.4 MB), SHA-256 `46e5a80b57fb32c474457b90cad76566210f4039a187bf74f91b6e51217763c5`; `metrics.json`; `training/` |
| Thresholds in the app | headphones 0.35, earbuds 0.25 (as v6; the sweep below finds no better value) |
| In the app | choice `v8` in Detection settings; **not the default** (`v1v3`) until confirmed on a live webcam |

## Data (`scripts/build_headphone_dataset_v8.py`)

v8 keeps all of v6's train, val and test images, unchanged. It adds small-scale copies made from
images in the same split, so no test photo reaches training. Each copy is made as follows:

1. Pick a device box and a camera size `s`: the pixels across the device that a webcam would capture.
2. Shrink the photo (antialiased) so the device is `s` px. This leaves only `s` pixels of real detail.
3. Cut a square window around the device. Its side is chosen so that enlarging the window to 640
   makes the device `t` px across. The device is always whole inside the window.
4. Fill any part of the window that the photo does not cover with a 2×2 grid of device-free photos.
5. Make the window look like a webcam: brightness 0.55–1.05, contrast 0.75–1.05, colour 0.7–1.05,
   noise σ 0.5–4, JPEG quality 45–85.
6. Keep a label only if it is at least 60% inside the window and at least 6 px in the input. Drop
   the copy if a label is cut badly (15–60% inside).

| Copies | `s` (camera px) | `t` (px in the 640 input) |
| --- | --- | --- |
| Train / val, earbuds | 6–20 | 1.0–2.6 × `s` (60%), else 3–7 × `s`; at least 12 |
| Train / val, headphones | the same, scaled up for headphones | the same |
| Train / val, no device | the same windows, on not-wearing heads and device-free photos | |
| Test `small-…-head` | earbuds 8–14 | 2.2 × `s`, the head check at 640×480 |
| Test `small-…-ear` | earbuds 8–14 | 6.4 × `s`, the ear close-up at 640×480 |

| | train | val | test |
| --- | --- | --- | --- |
| Images (v6 + new) | 23,353 (5,133 new) | 2,433 (512 new) | 6,368 (1,168 new) |
| New: earbuds / headphones / no device | 1,798 / 693 / 2,642 | 134 / 119 / 259 | 290 / 234 / 644 |

New earbud boxes in the training copies are 13–84 px in the input (median 29) and come from 7–19
camera px. In the test head-check copies they are 18–30 px (median 24), and in the ear copies about
68 px. `review-small-copies.jpg` in the dataset folder shows a sample of the copies.

## Training

From v6's `best.pt`:
- input 640, 20 epochs, batch 16, no data-loader workers, patience 10, lr0 0.0017;
- mosaic on, switched off for the last 10 epochs;
- about 3 h on the RTX 4050.

Windows ran out of memory once, at epoch 8, with the page file on the nearly full C: drive. The run
resumed from epoch 7.

The best epoch was 17, on validation (with the small copies): precision 0.66, recall 0.49, mAP50
0.51, mAP50-95 0.29. On the test split, the box metrics are precision 0.49, recall 0.36, mAP50 0.33
and mAP50-95 0.17. Neither is comparable with v6's, because v8's val and test sets contain the hard
small copies.

## Results

### 1. The app's decision on v8's held-out test (v6 and v8, same images)

The models run as the app runs them: ONNX, letterboxed to 640, headphones from 0.35, earbuds from
0.25. "On the device" means that the detection must overlap a labelled device box: IoU at least
0.15, or the device's centre inside a box no more than 6× its size. A box anywhere else does not count.

| Test images | n | v6 | **v8** |
| --- | --- | --- | --- |
| **Small earbuds, head-check size** (on the device) | 145 | 4% | **14%** |
| **Small earbuds, ear-close-up size** (on the device) | 145 | 9% | **12%** |
| Small headphones, head-check size (on the device) | 234 | 36% | **43%** |
| **Real-world earbuds** (in rooms, Roboflow earphone sets), on the device | 37 | 65% | **78%** |
| …webcam quality | 37 | 41% | **57%** |
| Real-world earbuds (LVIS), on the device | 246 | 41% | 42% |
| …webcam quality | 246 | 31% | 31% |
| Headphones (Roboflow), on the device | 82 | 89% | 90% |
| …webcam quality | 82 | 78% | **84%** |
| People wearing earbuds (head crops, any box) | 12 | 75% | 75% |
| …webcam quality | 12 | 67% | 75% |
| People wearing headphones (head crops, any box) | 15 | 87% | 80% |
| …webcam quality | 15 | 80% | 80% |
| Product photos (earphones, devices) | 46 | 93% | 87% |
| **False alarms:** heads and ear crops (not wearing, small no-device copies) | 688 | 5.7% | 6.2% |
| False alarms: people not wearing any (head crops) | 22 | 5% | 9% |
| False alarms: other objects and scenes | 3,980 | 3.7% | 3.5% |

Small groups (12–22 heads) move 5–8 points per head. The drop on product photos (positive 89% →
78% of 27) is three photos.

**Earbud threshold sweep (v8):**

| Earbuds from | Small earbuds | False alarms (heads) |
| --- | --- | --- |
| 0.15 | 17% | 9.4% |
| 0.20 | 14% | 8.0% |
| 0.25 | 13% | 6.2% |
| 0.30 | 12% | 5.7% |

Lowering the threshold buys little and costs false alarms, so 0.25 stays.

### 2. Controlled size test (`datasets/v8-work/size_probe.py`)

This test uses the 33 worn earbuds from v6's test that **v6** finds at full size. Each earbud is
remade at camera size `s` and input size `t`. The photo and the earbud stay the same; only the size
changes. A hit means a box on the earbud at the app's thresholds.

| Condition | What it is in the app | v6 | **v8** |
| --- | --- | --- | --- |
| Full size | | 100% | 85% |
| s 10, t 22 | head check, 640×480 (now) | 24% | **33%** |
| s 20, t 22 | head check, 1280×720 | 30% | **42%** |
| s 10, t 64 | ear close-up, 640×480 (now) | 33% | **45%** |
| s 14, t 64 | ear close-up, a little closer | 39% | **55%** |
| s 20, t 64 | ear close-up, 1280×720 | 55% | **61%** |
| s 40, t 64 | ear close-up, earbud 40 camera px | 58% | 65% |
| Dark (×0.45 brightness), s 20, t 22 | dim room, head check at 1280×720 | 21% | **39%** |

The full-size row favours v6, because the 33 earbuds were picked as ones v6 finds.

On product earbuds made small, v6's "any box" decisions (68–90%) were boxes on the grey letterbox
bands, not on the earbud. v8 no longer does that: 0%. Both find almost none of these earbuds on the
earbud itself, because a product photo shrunk to 10 px has no ear around it.

### 3. Head crops at camera sizes (`datasets/v8-work/headcrop_probe.py`)

These are the person-level test heads, shrunk to a head-crop side of 120–580 camera px and then
enlarged to 640:

| Head-crop side | 120 | 160 | 200 | 290 | 580 |
| --- | --- | --- | --- | --- | --- |
| Wearing earbuds (12), v6 / v8 | 7 / 8 | 7 / 9 | 8 / 9 | 9 / 9 | 9 / 9 |
| Wearing headphones (15), v6 / v8 | 12 / 11 | 12 / 13 | 12 / 12 | 13 / 13 | 13 / 12 |
| Wearing neither (22, false alarms), v6 / v8 | 0 / 1 | 0 / 2 | 0 / 0 | 1 / 1 | 1 / 2 |

These earbuds fill about 9.6% of the crop side; the user's earbud fills about 3.4%. This test
therefore shows little difference between the models.

### 4. Own photos

v8 scores (v6 in brackets):
- headphones on the ears: 0.62 (0.62);
- headphones around the neck: 0.91 (0.84);
- wired earphones from the side: 0.67 (0.54);
- **wired earphones from the front: 0 (0)**;
- the three photos without a device: no detection.

<!-- IN-APP -->

## Limitations

- **Small earbuds are still mostly missed.** At about 10 camera pixels, v8 finds a third (head
  check) to under half (ear close-up) of the earbuds that v6 finds at full size. With dim light,
  noise and JPEG added (the test copies), it finds 12–14%. Training can teach the model what the
  small size looks like, but it cannot add back detail that the camera never captured.
- **More camera pixels help more than retraining.** The same model finds 45% at s 10 and 61% at
  s 20 on the ear close-up. A higher capture resolution, or the user sitting closer during the ear
  check, is worth as much as v6 → v8.
- **The small copies are made from photos.** They are shrunk, blurred and degraded, but they are
  not real webcam frames. The black wired earbuds, side view and backlight of the user's live test
  are still not in the data.
- The person-level test sets are small (12–22 heads). Fairness across groups is not measured.

## Next

1. **Live test** of `v8` against `v1v3` in the app, with the ear check.
2. **More camera pixels on the ear:** capture at 1280×720 or above, and cut the ear close-up from
   the full-resolution frame.
3. **Real frames:** the user's own ear-check frames (with consent), labelled, especially frames
   where the earbuds were missed. Fine-tune from this `best.pt`.

## Reproduce

```bash
cd models
.venv/Scripts/python -I scripts/build_headphone_dataset_v8.py    # needs v6's dataset
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v8 --imgsz 640 --epochs 20 --batch 16 --workers 0 \
  --baseline headphone-detection-v6/best.pt
.venv/Scripts/python datasets/v8-work/ontarget_eval.py out.json headphone-detection-v6/yolo26n-headphones-640-fp32.onnx headphone-detection-v8/yolo26n-headphones-640-fp32.onnx
.venv/Scripts/python datasets/v8-work/size_probe.py out.json headphone-detection-v8/yolo26n-headphones-640-fp32.onnx
.venv/Scripts/python datasets/v8-work/headcrop_probe.py headphone-detection-v8/yolo26n-headphones-640-fp32.onnx
```

`datasets/v8-work/` is not committed (`datasets/` is ignored). It also holds the result files.
