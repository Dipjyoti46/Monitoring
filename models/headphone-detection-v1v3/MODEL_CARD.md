# Model card: `headphone-detection-v1v3`

**Status: experimental, built from models trained on public data only. The app's default headphone
model since 2026-11-26.** It is `headphone-detection-v1` (over-ear headphones and headsets) and
`headphone-detection-v3` (wired and wireless earbuds) **fused into one ONNX file**. That makes it
one model, one input, one output and one inference call, and it does what running v1 and v3
together does. Nothing was retrained, so it keeps everything v1 or v3 could do.

## Why fusion, not a new training run

The user wanted one model doing the work of v1 + v3. Two attempts to train one failed:

- **Averaging the weights** of v1 and v3 kept only 21–31% of real-world earphones (v3: 52%).
- **`headphone-detection-v4`** was trained from v3 with v1's and v3's boxes combined. It matched
  the pair on test photos but **missed on the user's live webcam what the pair found.**

Fusion puts both trained networks, unchanged, into one graph. The result can't lose anything
either model learned.

## What is inside

```
images [1,3,640,640] ─┬────────────────────────────── v3 (640) ── boxes [1,300,6] ─────────┐
                      └─ Resize 640→416 (linear) ──── v1 (416) ── boxes [1,300,6] × 640/416 ┴─ Concat → output0 [1,600,6]
```

| | |
| --- | --- |
| Architecture | 2 × YOLO26n (2.4 M parameters each) in one graph; ONNX opset 17 |
| Input / output | Square crop around one head, letterboxed to 640×640. Output `[1, 600, 6]` (x1, y1, x2, y2, score, class) in 640 pixels, end-to-end with no NMS: the same format the app decodes for v1–v4 |
| Class | `headphones` (any headphones, headsets or earphones) |
| Files | `yolo26n-headphones-v1v3-640-fp32.onnx` (19.6 MB), SHA-256 `96973f3572f96c7b3a0c9f9985cd506f8a7970666045db601b8d40aca6c932f8`; `metrics.json` |
| Parts | `headphone-detection-v1/yolo26n-headphones-416-fp32.onnx`, `headphone-detection-v3/yolo26n-headphones-640-fp32.onnx`. Their model cards hold the training data, licences and limitations |

Resizing a 640 letterbox to 416 gives the same picture as letterboxing at 416, so v1 sees what it
was trained on. When both parts find the same device, the app keeps the stronger box and drops
the other (`mergeResults`, IoU ≥ 0.5).

## Check against v1 + v3 run separately (`scripts/fuse_headphone_models.py`)

The check used v3's 2,488 held-out test crops, with each part of the pair at its own input size,
and threshold 0.35.

- **Same decision (headphones yes/no) on 99.8% of images.** The median score difference is 0.
- Small differences come from the in-graph resize, which has no antialiasing in opset 17. The
  script refuses to register the model if the agreement falls below 99%.

| Test images | n | v1 + v3 (two models) | **v1v3 (fused)** |
| --- | --- | --- | --- |
| Real-world earphones (LVIS) | 246 | 50.8% | **50.0%** |
| Earbuds worn (Roboflow) | 9 | 78% | **78%** |
| Mixed wired / headset (Roboflow) | 11 | 55% | **55%** |
| Earbuds on tables (Roboflow) | 8 | 38% | **38%** |
| Over-ear headphones (Roboflow) | 82 | 96% | **96%** |
| Headphones not worn (Open Images) | 107 | 98% | **98%** |
| Worn headphones, Open Images head crops | 27 | 85% | **85%** |
| False alarms: earphone-free photos (LVIS) | 60 | 27% | **25%** |
| False alarms: heads without headphones | 1,930 | 2–8% | **2–8%** |

The LVIS rate for the pair here (50.8%) is lower than the 57% in v4's model card. This check uses
the exported ONNX files and a plain letterbox, while v4's card used Ultralytics' own
preprocessing.

**In the app** (browser test with a fake webcam, face-based head crop, GPU):

| Scene | v1 + v3 (two models) | **v1v3 (fused)** |
| --- | --- | --- |
| Over-ear on the ears / around the neck | 0.60 / 0.87 | **0.64 / 0.87** |
| 4 frontal earbud photos (held out) | 3 of 4 (0.50–0.77) | **3 of 4 (0.50–0.77)** |
| No headphones / phone in hand | no false alarm | **no false alarm** |
| Ear check (turn right, turn left) | device found on both sides | **device found on both sides (0.87, 0.91)** |
| Time per check (same session) | 46 ms, two workers in parallel | **55–66 ms, one worker** |
| Page smoothness | 60 fps, no long tasks | **60 fps, no long tasks** |

## Trade-offs

- **The same compute as the pair, not less.** Both networks still run for each check, one after
  the other in one worker, so a check takes about 10–20 ms longer than the pair's two parallel
  workers. Checks run every 500 ms, so this is well within budget.
- **One file and one worker instead of two**, with less WebGPU memory and start-up cost than two
  sessions. The app loads 5 AI models instead of 6.
- **The same limitations as v1 and v3:**
  - about half of real-world earbuds are missed;
  - there is one class, so it can't tell headphones from earbuds or wired from wireless;
  - it was trained mostly on photos, not webcam frames;
  - fairness across groups is not measured.

## Next: v5 from your own webcam recordings

A smaller single model that is as good as the pair needs **webcam frames from real candidates**,
recorded with consent, especially frames where the app missed earbuds. The ear-check evidence zips
are a ready source. Train v5 on those frames, then fuse or replace.

## Reproduce

```bash
cd models
.venv/Scripts/python -I scripts/fuse_headphone_models.py   # needs v1 and v3 ONNX files and v3's dataset (for the check)
```

In the app: Detection settings → Headphone model → **v1 + v3 in one model (recommended)**. In the
browser test: `E2E_HEADPHONE_MODELS=v1v3` (the default) or `v1+v3` for the pair.
