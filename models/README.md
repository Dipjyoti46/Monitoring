# Models

This folder holds every AI model the app runs in the browser, and the Python tools that make them:
- the model registry, which the app reads;
- the general YOLO detector (people, phones) and the MediaPipe landmarkers (downloaded, not committed);
- the project's own **headphone and earbud detectors**, versions v1–v8 (committed, one folder per version);
- the scripts that build the datasets, train, evaluate, fuse and export.

Python is only needed to make or retrain models. The app itself needs only the files listed in
`registry.json`.

## Folder layout

| Path | What it is | In git? |
| --- | --- | --- |
| `registry.json` | Every model the app can load: id, classes, input, licence, and for each file its path, size and **SHA-256** | yes |
| `general-detection-v1/` | YOLO26n (COCO) exported to ONNX: people, phones, laptops, screens | no (made by `export_yolo26.py`) |
| `mediapipe/` | Face, hand and pose landmarker `.task` files | no (made by `download_mediapipe.py`) |
| `headphone-detection-vN/` | One trained headphone model: ONNX for the browser, `best.pt` for further training, `metrics.json`, `training/` (curves, arguments), `MODEL_CARD.md` | yes: training cannot be repeated byte for byte |
| `scripts/` | Build datasets, train, compare, fuse, export, download (table below) | yes |
| `datasets/` | Built training sets, `datasets/headphones-public-vN/` (image lists, labels, `crops.csv`, `build-report.json`), plus `vN-work/` analysis files | no (rebuilt by the scripts) |
| `runs/` | Ultralytics training runs and logs | no |
| `.venv/`, `.cache/` | Python environment; downloaded weights, CLIP, LVIS labels, temp files | no |
| `../Dataset/earbubs_headphone/` | Raw Roboflow zips (input to the v2 and v6 builds) | no |

**The registry protects the app.** The browser loads `/models/registry.json`, downloads a model,
and refuses it if its SHA-256 differs. Model paths and versions therefore live here, not in the
frontend code. The training and export scripts update the registry themselves.

## Models in the app

| Id | Purpose | Source | Licence |
| --- | --- | --- | --- |
| `general-detection-v1` | People, mobile phones, laptops, monitors (COCO classes) | Ultralytics YOLO26n, pretrained | **AGPL-3.0** |
| `face-landmarker-v1`, `hand-landmarker-v1`, `pose-landmarker-lite-v1`, `pose-landmarker-full-v1` | Face (478 landmarks, head pose, blendshapes), hands, body | Google MediaPipe | See each MediaPipe model card |
| `headphone-detection-*` | Headphones and earbuds on or around the head, found on a crop of the head | Our YOLO26n fine-tunes (below) | AGPL-3.0, plus the training data licences in each model card |

All the YOLO models use YOLO26's **end-to-end head, with no NMS**:
- input `images [1, 3, S, S]`: RGB, values 0–1, letterboxed with grey 114;
- output `[1, 300, 6]`: `x1, y1, x2, y2, score, class`, in input pixels;
- fused models output `[1, 600, 6]`.

## Headphone and earbud models

The app crops a square around the candidate's head (twice the head's size) and runs the headphone
model on that crop. No public model detected worn earbuds well, so the project trains its own on
public datasets.

**The rule:** every version is kept in its own folder and never overwritten. A new idea becomes a
new version.

| Version | What changed | Result | In the app |
| --- | --- | --- | --- |
| [v1](headphone-detection-v1/MODEL_CARD.md) | One class, "headphones"; Open Images head crops; input 416 | Finds over-ear headphones reliably; misses earbuds | inside `v1v3` |
| [v2](headphone-detection-v2/MODEL_CARD.md) | + 7 Roboflow earphone / earbud sets | 30% of real-world earphone photos | option |
| [v3](headphone-detection-v3/MODEL_CARD.md) | + LVIS real-world earphones; input 640 | 52% of real-world earphone photos, but missed an over-ear photo that v1 finds | inside `v1v3` |
| [v4](headphone-detection-v4/MODEL_CARD.md) | One model trained with v1's and v3's boxes as extra labels | Matched v1 + v3 on earbuds with fewer false alarms; weaker on worn over-ear headphones (70% vs 85%); missed on the live webcam | option |
| [**v1v3**](headphone-detection-v1v3/MODEL_CARD.md) | v1 and v3 **fused into one ONNX file** (`scripts/fuse_headphone_models.py`), no retraining | Same decision as running both on 99.8% of test crops | **default** |
| [v5](headphone-detection-v5/MODEL_CARD.md) | **Two classes, `headphones` and `earbuds`**; every source relabelled into one scheme (CLIP-checked, 93.5% right); webcam-quality copies; ear close-ups | Real-world earbuds 59% (webcam quality 50%) | option |
| [v1v5](headphone-detection-v1v5/MODEL_CARD.md) | v1 + v5 fused | Worn headphones 93%, real-world earbuds 61% | option |
| [v6](headphone-detection-v6/MODEL_CARD.md) | + 5 Roboflow projects, including head crops of people wearing earbuds, headphones or neither | Best single model on its test: earbuds on heads 75% (webcam quality 75%) | option |
| v7 | A different approach: classify the whole head crop (none / headphones / earbuds) instead of drawing boxes; input 320 | Not better than v6: fewer worn earbuds at the same false-alarm rate (58% vs 75%). No model card yet: see `metrics.json` and `scripts/train_headstate_v7.py` | not offered |
| [**v8**](headphone-detection-v8/MODEL_CARD.md) | v6 fine-tuned with **small-scale copies**: earbuds shrunk to 6–20 camera pixels, as a webcam sees them | Better than v6 with the same false alarms: real-world earbuds 78% vs 65%; at ~10 camera px, 33–45% vs 24–33% | option (newest) |

`headphone-detection-v1v6/` holds a fused v1 + v6 file. It is not registered, because its fusion
check never finished.

**The main problem now: earbuds are tiny in a webcam frame.** At 640×480, a worn earbud is
about 10 pixels wide. Tests on v6 and v8 showed that this costs more than half of the finds, even
after training on small copies, because the detail is simply not in the image. More camera pixels
on the ear help about as much as retraining did. That means capturing at 1280×720 (an option in
Detection settings), the ear close-ups of the ear check, or sitting closer. See the
[v8 model card](headphone-detection-v8/MODEL_CARD.md) for the measurements.

**Choosing the default.** Test-set numbers decide which models are *offered*. The default changes
only after a model works on a **live webcam**: v4 looked good on the test set and failed live.

**Thresholds** come from each model's test set and live in
`frontend/src/config/monitoring-config.ts`: headphones from 0.35, earbuds from 0.2 (v5, v1v5) or
0.25 (v6, v8).

## Scripts

Run them from `models/`, with `.venv/Scripts/python -I scripts/<name>.py`.

| Script | Does |
| --- | --- |
| `export_yolo26.py` | Exports pretrained YOLO26n to the ONNX variants of `general-detection-v1` and registers them (`--force` to re-export) |
| `reference_detections.py` | Ultralytics' own predictions on the test photos, checked against the browser's decoding: writes `test-assets/reference/` |
| `download_mediapipe.py` | Downloads the MediaPipe `.task` files and registers them |
| `build_headphone_dataset.py` | v1 data: Open Images head crops (`index`, then `build`) |
| `build_headphone_dataset_v2.py` … `_v6.py`, `_v8.py` | The dataset of each version. Each starts from the previous one and says what it adds in its docstring |
| `build_headstate_dataset_v7.py`, `train_headstate_v7.py` | The v7 head-state classifier: data, training, packaging as a detector-format ONNX |
| `inspect_roboflow_zips.py` | Extracts Roboflow zips safely (images, labels and YAML only), reports classes and licences, draws sample sheets |
| `train_headphones.py` | Trains one version (settings in its `MODELS` table), then tests it on the held-out images, exports ONNX, scores the baselines and the project's own photos, and saves the version folder and registry entry |
| `compare_headphone_models.py` | Scores several models, and pairs of models, on the same held-out images |
| `fuse_headphone_models.py` | Fuses v1 with a 640 model into one ONNX file (`--second v5`, `v6`), and checks that it decides as the two models do |

## Setup

```bash
py -3.12 -m venv models/.venv
models/.venv/Scripts/pip install -r models/requirements.txt    # Ultralytics, ONNX tools (CPU PyTorch)
```

Training needs the **CUDA build of PyTorch** (about 2.5 GB). This laptop's C: drive is nearly
full, so pip's temporary files go to D: and pip keeps no cache:

```bash
cd models
export TMP=$PWD/.cache/tmp TEMP=$PWD/.cache/tmp && mkdir -p .cache/tmp
.venv/Scripts/python -m pip install --no-cache-dir --force-reinstall --no-deps \
  "torch==2.15.0+cu132" "torchvision==0.29.1+cu132" --index-url https://download.pytorch.org/whl/cu132
```

**On this laptop** (Windows, RTX 4050, little free memory):
- train with `--workers 0`, because data-loader workers fail with WinError 1455;
- set `TMP`, `TEMP` and `CUDA_CACHE_PATH` to folders on D:;
- close heavy programs during training. v7 and v8 both ran out of Windows memory once. Continue
  with `--resume runs/<name>`.

## Reproduce

To make the downloaded models:

```bash
models/.venv/Scripts/python models/scripts/export_yolo26.py        # models/general-detection-v1/*.onnx + registry
models/.venv/Scripts/python models/scripts/reference_detections.py # test-assets/reference/general-detection-v1.json
models/.venv/Scripts/python models/scripts/download_mediapipe.py   # models/mediapipe/*.task + registry
```

`export_yolo26.py` reuses existing files, so their hashes and the reference detections stay stable.

### Variants of `general-detection-v1`

| Variant | Size | Notes |
| --- | --- | --- |
| `640-fp32` | 9.9 MB | **Default**: the most accurate, and the fastest on GPU ([docs/performance-testing.md](../docs/performance-testing.md)) |
| `640-fp16` | 5.0 MB | FP16 weights, FP32 inputs and outputs |
| `640-int8` | 2.9 MB | Dynamic INT8; about 20× slower on WebGPU (no GPU kernels) |
| `416-fp32` | 9.8 MB | Misses small phones |
| `320-fp32` | 9.8 MB | Misses small phones and distant people |

Ultralytics 8.4 exports the end-to-end head only with `nms=False`. The export script fails if the
output is not `[1, 300, 6]`.

## Train a new headphone model

Use v8 as the template:

```bash
cd models
# 1. Build the dataset (writes datasets/headphones-public-v8/: train/val/test lists, labels, crops.csv, data.yaml)
.venv/Scripts/python -I scripts/build_headphone_dataset_v8.py

# 2. Train from the previous version, then test, export and save headphone-detection-v8/ + registry.json
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v8 --imgsz 640 --epochs 20 \
  --batch 16 --workers 0 --baseline headphone-detection-v6/best.pt

# After a crash: continue from the last epoch
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v8 --imgsz 640 --batch 16 \
  --workers 0 --baseline headphone-detection-v6/best.pt --resume runs/headphone-detection-v8

# Test and export only, from a finished run
.venv/Scripts/python -I scripts/train_headphones.py --model headphone-detection-v8 --imgsz 640 \
  --skip-train --run runs/headphone-detection-v8 --baseline headphone-detection-v6/best.pt
```

For a new version vN:
1. Write `scripts/build_headphone_dataset_vN.py`. Keep the previous test split, so the results compare.
2. Add an entry to `MODELS` in `train_headphones.py`: dataset, starting weights, classes, status,
   description, source, licence.
3. Train with the previous version as `--baseline`. Both are scored on the same test images, by
   kind of image, and the results go to `headphone-detection-vN/metrics.json`.
4. Write `headphone-detection-vN/MODEL_CARD.md`: data, training, results against the previous
   version, limits.
5. Add it to the app's menu, but not as the default
   ([frontend/README.md](../frontend/README.md#add-a-headphone-model-to-the-menu)). Test it live.

### Older versions

Each model card ends with the exact commands that built that version. In short:
- **v1:** `build_headphone_dataset.py index`, then `build`, then `train_headphones.py`. This
  streams about 3 GB of Open Images label lists and keeps only head crops.
- **v2:** needs the Roboflow zips in `../Dataset/earbubs_headphone/`:
  `build_headphone_dataset_v2.py --zips ../Dataset/earbubs_headphone`.
- **v3:** needs the LVIS label files (0.4 GB, CC BY 4.0) in `.cache/lvis/`, and `pip install ijson`.
- **v5:** needs CLIP ViT-L/14 in `.cache/clip`.
- **v6:** run `inspect_roboflow_zips.py ../Dataset/earbubs_headphone/NEW_DATASET` first.

## Licence

Ultralytics YOLO26 code and weights are **AGPL-3.0**. Shipping them in a closed-source commercial
product, including serving the model to browsers, requires an
[Ultralytics Enterprise licence](https://www.ultralytics.com/license), or publishing the
application's source under AGPL-3.0.

The training images keep their own licences: Open Images (CC BY), Roboflow Universe (CC BY 4.0 or
public domain) and LVIS (CC BY 4.0) on COCO photos. Each model card and dataset build report lists
them. See [docs/model-research.md](../docs/model-research.md) for permissive alternatives.
