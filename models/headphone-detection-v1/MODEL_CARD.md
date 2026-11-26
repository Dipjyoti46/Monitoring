# Model card: `headphone-detection-v1`

**Status: experimental. Trained on public data only.** This is the first model of roadmap phase 4.
It serves as a baseline to compare against, and as the starting point for
`headphone-detection-v2`, which will be fine-tuned on our own webcam recordings.

**In the app** (since 2026-11-23) it runs as an optional module, "Headphones (experimental)" in
Detection settings. Every 500 ms it checks a crop around the candidate's face at threshold 0.35.
See [docs/architecture.md](../../docs/architecture.md#headphone-check-experimental).

## What it does

It finds **headphones, headsets and earphones worn on or around the head**. Everything is one
class, `headphones`. It does not tell over-ear headphones from earbuds.

| | |
| --- | --- |
| Architecture | YOLO26n (2.4 M parameters, 2.2 GFLOPs), fine-tuned from the COCO-pretrained `yolo26n.pt` |
| Input | A **square crop around one head** (head, ears and neck; about 2× the head size, centred slightly below the head), letterboxed to 416×416, RGB 0–1, grey 114 padding |
| Output | `[1, 300, 6]` = `x1, y1, x2, y2, score, class` in input pixels (YOLO26 end-to-end head, no NMS), the same format as `general-detection-v1` |
| Files | `yolo26n-headphones-416-fp32.onnx` (9.8 MB, for the browser), SHA-256 `5c7874d8cc5967da63ed9289d0530d5a091a21dc31657289e7b7a069b457a157`; `best.pt` (5.4 MB, for further training), SHA-256 `a8f57d3b32d0e6ace90b0725af89e998bdb1350b518863a9260ef722874df486` |
| Also here | `metrics.json` (all test results), `training/` (arguments, per-epoch results, curves, confusion matrix) |

## Training data

The data comes from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html),
built by `models/scripts/build_headphone_dataset.py`.
- **Photos:** every photo with a "Headphones" box (1,198), plus a sample of photos of people
  without headphones. The sample prefers look-alikes near the head: ears, hair, hats, glasses,
  phones and microphones.
- **Crops:** each labelled head (or face) becomes one square crop, framed like the browser crop with
  random variation. Headphones without a labelled head become object crops.
- **Splits:** Open Images *train* was split 90 / 10 into our train and val sets by photo. Open
  Images *validation* and *test* together form our **test set**, which is never seen in training.
- **Skipped:** photos needing rotation (141) and crops that cut a headphone box ambiguously.

| Crops | train | val | test |
| --- | --- | --- | --- |
| Headphones worn, head labelled | 350 | 37 | 27 |
| Headphones worn, only a person labelled | 93 | 6 | 4 |
| Headphones not worn (product photos, on a desk) | 602 | 66 | 107 |
| No headphones: look-alikes near the head | 2,706 | 326 | 1,304 |
| No headphones: other heads | 1,036 | 103 | 629 |

Licences: Open Images annotations are CC BY 4.0, and Google lists the photos as CC BY 2.0. The
author, licence and source page of every photo used are in
`models/datasets/headphones-public-v1/ATTRIBUTION.csv`. The images are not redistributed. The
model code and weights are AGPL-3.0 (Ultralytics).

## Training

The model trained for 80 epochs in **3.2 hours** on an RTX 4050 Laptop GPU (6 GB), with
Ultralytics 8.4.216 and torch 2.15.0+cu132.
- **Settings:** image size 416, batch 32, AdamW (lr 0.002, chosen automatically). Augmentation was
  the Ultralytics default: mosaic (off for the last 10 epochs), flips, scale ±50%, HSV.
- **Data loading:** done without worker processes. With workers, Windows ran out of commit memory,
  because the page file could not grow on the full C: drive.
- **Kept weights:** the best epoch by Ultralytics' fitness score, around epoch 69. Validation then
  read precision 0.77, recall 0.76, mAP50 0.83, mAP50-95 0.56.

## Results on the held-out test set

**Boxes:** precision 0.721, recall 0.701, mAP50 0.723, mAP50-95 0.479. Some Open Images boxes
are loose and cover the whole head, which lowers mAP50-95.

**Per crop: is anything detected above the score threshold?**

| Crops | n | 0.25 | 0.35 | 0.5 | 0.65 |
| --- | --- | --- | --- | --- | --- |
| Headphones worn (head labelled): **detected** | 27 | 85% | **78%** | 52% | 30% |
| Headphones not worn: detected | 107 | 98% | 97% | 93% | 79% |
| No headphones, look-alikes: **false alarm** | 1,304 | 1.3% | **0.9%** | 0.6% | 0.2% |
| No headphones, other heads: **false alarm** | 626 | 6.1% | **4.3%** | 2.4% | 1.6% |

**A suggested starting threshold is 0.35.** At that score it detects about 4 in 5 worn headphones,
with about 1–4% false alarms per head crop. Only 27 worn test crops exist, so the 78% is uncertain
by roughly ±15 percentage points.

**Our own test photos** (`test-assets/images`, head crop taken from the YOLO26n person box):

| Photo | Wearing | Score (PyTorch / ONNX) |
| --- | --- | --- |
| headphones-on-ears | over-ear headphones | **0.82 / 0.84** |
| headphones-around-neck | over-ear headphones (neck) | **0.81 / 0.87** |
| wired-earphones-frontal | wired in-ear earphones | **0.00 / 0.00, missed** |
| wired-earphones-side | wired in-ear earphones | **0.00 / 0.01, missed** |
| no-accessory, phone-in-hand-webcam, phone-in-hand-desk | nothing | 0.00 / 0.00 |

For comparison, zero-shot YOLOE-26 with text prompts scored only 0.22–0.28 on the first photo,
and up to 0.27 on a bare head (a false alarm). The ONNX export agrees with PyTorch to within 0.06.

## Limitations

- **It misses in-ear earphones and earbuds.** Open Images' "Headphones" are mostly over-ear, and
  earbuds are tiny in a head crop. Treat "nothing detected" as **uncertain, not absent**.
- **It does not separate the spec's classes** (headphones / earbuds / wired earphones / headset).
- **It was not trained on webcam frames.** The photos are mixed (events, studios, portraits), so
  results on real 640×480 webcams with typical lighting are not yet measured.
- **Fairness was not measured.** Results per skin tone, hairstyle, head covering or age are
  unknown. Open Images is not balanced for these.
- **The tests above used crops from the person box.** The app crops from the MediaPipe face box
  instead, framed like the training crops. The browser test on the same photos checks that.
- **"Worn" is not the same as "on the ears".** Headphones around the neck are detected too.
  Telling them apart needs the face landmarks (ear positions).

## Next: `headphone-detection-v2`

- Fine-tune from `best.pt` on our own webcam recordings, made with consent: over-ear, earbuds and
  wired earphones; front and side views; varied people and lighting; plus look-alikes.
- Consider separate classes, at least `headphones` and `earphones`.
- Evaluate on held-out *people*, not just held-out frames, and report results per group.
- Keep v1 unchanged for comparison.

## Reproduce

See `models/README.md` → "Train the headphone model". Training is not reproducible byte for byte,
which is why these files are kept in git.
