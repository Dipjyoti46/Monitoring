# Models

Downloaded model files are **not committed**: the scripts here reproduce them. Our own
trained models (`headphone-detection-v*`) are the exception, because training can't be repeated
byte for byte. [`registry.json`](registry.json) is committed. It records each model's id, version, classes,
licence and, for every exported file, its size and SHA-256. The frontend reads the registry at
`/models/registry.json` and refuses a model file whose hash does not match.

| Id | Purpose | Source | Licence |
| --- | --- | --- | --- |
| `general-detection-v1` | Person and mobile phone detection (COCO) | Ultralytics YOLO26n | **AGPL-3.0** (see below) |
| `headphone-detection-v1` | Headphones, headsets and earphones worn on or around the head (one class). **Experimental**: an optional module in the app, run on a crop around the head | YOLO26n fine-tuned on Open Images head crops ([model card](headphone-detection-v1/MODEL_CARD.md)) | AGPL-3.0 + Open Images (CC BY) |
| `headphone-detection-v2` | Same class and input as v1, **plus wired earphones and earbuds**. Experimental; optional in the app (superseded by v3) | v1 fine-tuned on Open Images crops + 7 Roboflow Universe datasets ([model card](headphone-detection-v2/MODEL_CARD.md)) | AGPL-3.0 + Open Images (CC BY) + Roboflow datasets (CC BY 4.0) |
| `headphone-detection-v3` | Same class, input **640**; 52% of real-world earphone photos vs 30% for v2. Experimental; used in the app inside `headphone-detection-v1v3` | v2 fine-tuned on v2's data + LVIS v1 earphone photos ([model card](headphone-detection-v3/MODEL_CARD.md)) | AGPL-3.0 + Open Images + Roboflow + LVIS (CC BY 4.0) on COCO photos |
| `headphone-detection-v4` | **One model doing what v1 + v3 do together** (58% of real-world earphones, fewer false alarms), input 640. Optional: on a live webcam it missed what v1 + v3 found | v3 fine-tuned on v3's data plus v1/v3 teacher boxes ([model card](headphone-detection-v4/MODEL_CARD.md)) | as v3 |
| `headphone-detection-v1v3` | **v1 and v3 fused into one ONNX model** (no retraining): one file, one call, the same decision as v1 + v3 run separately on 99.8% of 2,488 test crops. Input 640, output `[1, 600, 6]`. **The app's default headphone model** | `scripts/fuse_headphone_models.py` ([model card](headphone-detection-v1v3/MODEL_CARD.md)) | as v1 and v3 |
| `headphone-detection-v5` | **Two classes: headphones and earbuds.** All earbud/headphone datasets under one label scheme (CLIP-checked, 93.5% on hand labels), webcam-quality copies, ear close-ups; input 640 | v3 fine-tuned on `datasets/headphones-public-v5` ([model card](headphone-detection-v5/MODEL_CARD.md)) | as v3 |
| `headphone-detection-v1v5` | **v1 and v5 fused into one ONNX model**: v1's steady over-ear detection plus v5's two classes (earbuds from 0.2). Same decision as v1 + v5 run separately on 99.8% of test crops | `scripts/fuse_headphone_models.py --second v5` ([model card](headphone-detection-v1v5/MODEL_CARD.md)) | as v1 and v5 |
| `face-landmarker-v1`, `hand-landmarker-v1`, `pose-landmarker-lite-v1`, `pose-landmarker-full-v1` | Face / hand / body landmarks | Google MediaPipe (`registry.json` → `mediapipe`) | See each MediaPipe model card |

## Reproduce

```bash
py -3.12 -m venv models/.venv
models/.venv/Scripts/pip install -r models/requirements.txt       # Ultralytics, ONNX tooling (CPU torch)
models/.venv/Scripts/python models/scripts/export_yolo26.py        # writes models/general-detection-v1/*.onnx + registry.json
models/.venv/Scripts/python models/scripts/reference_detections.py # writes test-assets/reference/general-detection-v1.json
models/.venv/Scripts/python models/scripts/download_mediapipe.py   # writes models/mediapipe/*.task + registry "mediapipe" section
```

`export_yolo26.py` reuses existing FP32 files (pass `--force` to re-export) so hashes and the
reference detections stay stable.

## Train the best earbud model (`headphone-detection-v3`)

Needs v2's dataset and weights (below), `pip install ijson`, and the LVIS label files
(public, CC BY 4.0, 0.4 GB; only the needed COCO photos are then downloaded, about 100 MB):

```bash
cd models
curl -o .cache/lvis/lvis_v1_train.json.zip https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip
curl -o .cache/lvis/lvis_v1_val.json.zip   https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip
.venv/Scripts/python -I scripts/build_headphone_dataset_v3.py
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v3 --imgsz 640 --epochs 30 --batch 16 --workers 0 \
  --baseline headphone-detection-v1/best.pt headphone-detection-v2/best.pt                         # ~1.3 h + tests
```

## Train the earphone-capable model (`headphone-detection-v2`)

Needs v1's dataset and weights (below), and the Roboflow YOLO exports in `../Dataset/earbubs_headphone/`:

```bash
cd models
.venv/Scripts/python -I scripts/build_headphone_dataset_v2.py --zips ../Dataset/earbubs_headphone   # extract, merge, deduplicate
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v2 --epochs 40 --batch 16 --workers 0 \
  --baseline headphone-detection-v1/best.pt                                                          # ~1.1 h; also scores v1 on the same tests
```

## Train the headphone model (`headphone-detection-v1`)

Needs the CUDA build of PyTorch (about 2.5 GB to download). This laptop's C: drive is nearly
full, so pip's temporary files go to D: and pip keeps no cache:

```bash
cd models
export TMP=$PWD/.cache/tmp TEMP=$PWD/.cache/tmp && mkdir -p .cache/tmp
.venv/Scripts/python -m pip install --no-cache-dir --force-reinstall --no-deps \
  "torch==2.15.0+cu132" "torchvision==0.29.1+cu132" --index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python scripts/build_headphone_dataset.py index   # ~20 min: streams ~3 GB of label lists, keeps a small index
.venv/Scripts/python scripts/build_headphone_dataset.py build   # downloads only the selected photos, keeps head crops
.venv/Scripts/python scripts/train_headphones.py                # trains on the GPU, tests, exports, saves
```

- The data goes to `models/datasets/headphones-public-v1/` (git-ignored, a few hundred MB). It
  holds head crops (at most 640 px) with YOLO labels, `crops.csv` (the kind of each crop),
  `ATTRIBUTION.csv` (author, licence and source of every photo used) and `build-report.json`.
  The label lists are streamed and filtered; they are never saved.
- The trained model is kept on its own in `models/headphone-detection-v1/`. That folder holds
  `best.pt` (for fine-tuning later on our own recordings), the ONNX file for the browser,
  `metrics.json`, `training/` (curves, arguments) and the
  [model card](headphone-detection-v1/MODEL_CARD.md). Unlike the downloadable models, these files
  are kept in git: they cannot be re-created byte for byte. A model trained on our own recordings
  becomes `headphone-detection-v2` and does not replace v1.

## Variants of `general-detection-v1`

| Variant | Size | What it is |
| --- | --- | --- |
| `640-fp32` | 9.9 MB | Reference. **Default**: most accurate and fastest on GPU (see docs/performance-testing.md) |
| `640-fp16` | 5.0 MB | FP16 weights, FP32 inputs/outputs (onnxruntime's converter) |
| `640-int8` | 2.9 MB | Dynamic INT8 weight quantisation; ~20x slower on WebGPU (no GPU kernels) |
| `416-fp32` | 9.8 MB | Smaller input; misses small phones |
| `320-fp32` | 9.8 MB | Smallest input; misses small phones and distant people |

All variants use YOLO26's **NMS-free end-to-end head**: input `images [1, 3, S, S]` (RGB, 0–1,
letterboxed with grey 114), output `output0 [1, 300, 6]` = `x1, y1, x2, y2, score, class` in
input pixels. Ultralytics 8.4 only exports this head with `nms=False`; with the default it
exports the raw `[1, 84, N]` head, which would need NMS in JavaScript. The export script fails if
the output shape is anything else.

`reference_detections.py` checks that this decoding matches Ultralytics' own `predict` on every
test image before the TypeScript port relies on it.

## Licence

Ultralytics YOLO26 code and weights are **AGPL-3.0**. Shipping them in a closed-source
commercial product (including serving the model to browsers) requires an
[Ultralytics Enterprise licence](https://www.ultralytics.com/license), or publishing the
application's source under AGPL-3.0. Decide this before production; see docs/model-research.md
for permissive alternatives.
