 # Model card: `headphone-detection-v4`

**Status: experimental, trained on public data only. Optional in the app, not the default:** on the
user's live webcam it missed what v1 + v3 together found, so the pair stays the default. v4 is
**one model** that does what v1 and v3 did together: over-ear headphones and headsets (v1's
strength) and wired and wireless earbuds (v3's strength). It has the same class and output as
v1–v3, at input 640.

## What it does

It finds **headphones, headsets, wired earphones and wireless earbuds worn on or around the
head**, as one class, `headphones`.

| | |
| --- | --- |
| Architecture | YOLO26n (2.4 M parameters), **fine-tuned from `headphone-detection-v3`** |
| Input / output | Square crop around one head, letterboxed to 640×640; output `[1, 300, 6]` (end-to-end, no NMS) |
| Files | `yolo26n-headphones-640-fp32.onnx` (9.9 MB), SHA-256 `885e24775157abd5145817698bd9c884ff3e3611817ccfa3b9c0685b2da14c23`; `best.pt` (5.4 MB), SHA-256 `8b6a9b4e8d417d4f9ea6a59cd2d81b89bfe3f9017b7007ec6d4f70f24be4e7be`; `metrics.json`; `training/` |

## How it combines v1 and v3

1. **Merging the weights was tried first and failed.** Averaging v1 and v3 (half and half, and
   30/70) kept only 21–31% of real-world earphones, against v3's 52%. The two models had drifted
   too far apart.
2. **The cause of v3's over-ear misses:** Open Images and LVIS draw **one box around the whole
   headset**, while most Roboflow sets draw **one box per ear cup**. In one class, each style
   counts as a mistake on the other's images, so the model learns to doubt both.
3. **Teacher boxes.** `models/scripts/build_headphone_dataset_v4.py` takes every training and val
   image **that has labelled headphones or earphones** and adds the boxes that v1 or v3 find
   confidently (score ≥ 0.5) and that overlap no existing label (IoU < 0.3). That added 254 boxes
   to 244 training images, so both box styles are now "right". **Images without headphones are left
   untouched,** so the teachers' false alarms never become labels.
4. **Worn-headphone head crops shown twice** (443 extra copies): v1's strongest area, so v4 keeps
   it.
5. **Training:** from v3, at input 640, 30 epochs (1.4 h on the RTX 4050, no data-loader workers,
   batch 16). The best epoch was the last: validation precision 0.72, recall 0.60, mAP50 0.63.

The test split is v3's, untouched (original labels only), so every comparison below is on the
same images.

## Results (`scripts/compare_headphone_models.py`, same held-out images, threshold 0.35)

| Test images | n | **v4 alone** | v1 + v3 together | v3 | v1 |
| --- | --- | --- | --- | --- | --- |
| **Real-world earphones** (LVIS) | 246 | **58%** | 57% | 52% | 19% |
| Earbuds worn (Roboflow) | 9 | 78% | 78% | 78% | 0% |
| Mixed wired / headset (Roboflow) | 11 | **73%** | 46% | 46% | 0% |
| Earbuds on tables (Roboflow) | 8 | **75%** | 50% | 38% | 38% |
| Over-ear headphones (Roboflow) | 82 | 94% | 95% | 95% | 28% |
| Headphones not worn (Open Images) | 107 | 97% | 99% | 92% | 97% |
| **Worn headphones, Open Images head crops** | 27 | **70%** ⚠ | 85% | 78% | 78% |
| **False alarms:** earphone-free photos (LVIS) | 60 | **12%** | 27% | 8% | 20% |
| False alarms: heads without headphones | 1,930 | 3–6% | 3–7% | 2–6% | 1–4% |

**In the app** (browser test, face-based head crop):

| Scene | v4 alone | v1 + v3 |
| --- | --- | --- |
| Over-ear on the ears / around the neck | **0.77** / 0.87 | 0.60 / 0.87 |
| 4 frontal earbud photos (held out) | 3 of 4 (0.67–0.74) | 3 of 4 (0.50–0.77) |
| No headphones / phone in hand | no false alarm | no false alarm |
| Time per check (GPU) | 34–56 ms, one model | about 41 ms, two models |

**Box-level test scores are lower than v3's** (mAP50 0.49 vs 0.52; precision 0.57 vs 0.59). That
is expected: v4 often draws both box styles, and the original test labels hold only one style per
image, so the second box counts as a false positive. Whether the device is present (the tables
above) is what the app uses.

## Limitations

- **Worn headphones in Open Images head crops:** 70%, lower than v1 and v3 (78%). It is 4 crops
  of 27, so uncertain, but watch it. The app can still run "v1 + v3 together" from Detection
  settings.
- **About 40% of real-world earbuds are still missed.** Your frontal wired-earphone photo is not
  found (v3 alone scored it 0.20, also below the threshold).
- **One class:** headphones vs earbuds and wired vs wireless are not told apart.
- **Mostly photos, not webcam frames;** fairness across groups is not measured.

## Next: v5 from your own webcam recordings

Webcam recordings of real candidates, made with consent, with and without earbuds and headphones,
are the biggest remaining gap. Fine-tune from this `best.pt`. The ear-check evidence zips are a
ready source of frames.

## Reproduce

```bash
cd models
.venv/Scripts/python -I scripts/build_headphone_dataset_v4.py      # needs v3's dataset and v1/v3 weights
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v4 --imgsz 640 --epochs 30 --batch 16 --workers 0 \
  --baseline headphone-detection-v1/best.pt headphone-detection-v3/best.pt
.venv/Scripts/python -I scripts/compare_headphone_models.py --models headphone-detection-v1/best.pt headphone-detection-v3/best.pt headphone-detection-v4/best.pt \
  --pairs "headphone-detection-v1/best.pt+headphone-detection-v3/best.pt"
```
