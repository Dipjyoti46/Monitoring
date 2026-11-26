# Performance testing

## How to measure

| What | Command | Output |
| --- | --- | --- |
| Every YOLO variant on GPU and CPU, speed + accuracy against the reference | `cd frontend && npm run benchmark` | Table on screen, `frontend/e2e/artifacts/benchmark.json` |
| MediaPipe face/hand/pose on GPU and CPU, one at a time | `cd frontend && npm run landmarks` | Table on screen, `frontend/e2e/artifacts/landmarks.json` |
| Live monitoring page with all four models and a fake webcam | `cd frontend && npm run test:e2e [-- <photo> <people> <yes\|no> <head> <min hands>]` | Pass/fail checks, per-model timings and rates, main-thread long tasks and frame rate, `frontend/e2e/artifacts/monitoring.png` |
| Same, YOLO on CPU / MediaPipe on CPU | `E2E_PROVIDER=wasm` / `E2E_MEDIAPIPE_DELEGATE=CPU npm run test:e2e` | |
| Same, production build | `npm run build && E2E_PREVIEW=1 npm run test:e2e` | |

The benchmark runs in the installed Edge (or Chrome with `E2E_BROWSER=chrome`), headless, with
WebGPU allowed. For each variant and execution provider it measures load time (download, SHA-256
check, session creation, one warm-up run), then 5 warm-up and 30 timed runs of the **whole worker
pipeline** (letterbox, tensor conversion, inference, decoding) on `phone-in-hand-webcam.jpg`.
Accuracy is checked on all 10 test photos against the Ultralytics reference (people and phones,
score ≥ 0.25, same label and IoU ≥ 0.5).

## Results: i5-13500HX laptop + RTX 4050 Laptop GPU, Edge 158, ONNX Runtime Web 1.31.1

WebGPU adapter: NVIDIA Lovelace. CPU runs use 4 WebAssembly threads (page is cross-origin isolated).
Timings vary by about ±20% between runs.

| Variant | Size | GPU inference (mean / p95) | CPU inference (mean / p95) | Reference people + phones found |
| --- | --- | --- | --- | --- |
| **640-fp32** | 9.9 MB | **23–29 / 37 ms** | **84–100 / 124 ms** | **25/25** |
| 640-fp16 | 5.0 MB | 29–31 / 36 ms | 94–117 / 136 ms | 25/25 |
| 640-int8 | 2.9 MB | 563–587 / 648 ms | 84–85 / 97 ms | 25/25 (scores drift 0.06) |
| 416-fp32 | 9.8 MB | 24–25 / 42 ms | 42 / 54 ms | 20/25: misses 3 phones, 2 distant people |
| 320-fp32 | 9.8 MB | 22–31 / 42 ms | 24 / 31 ms | 18/25: misses 2 phones, 5 people |

Live page (fake 640×480 webcam, 400 ms interval), measured by the e2e test:

| Path | Inference | Whole frame (bitmap + worker + transfer) | Updates/s |
| --- | --- | --- | --- |
| GPU, dev server | 30–44 ms | 43–67 ms | 2.5 (= the 400 ms interval) |
| CPU, dev server | 124 ms | 139 ms | 2.5 |
| GPU, production build | 30 ms | 43 ms | 2.5 |
| CPU, production build | 136 ms | 157 ms | 2.5 |

## Conclusions

- **Default: `640-fp32`, WebGPU when available, WebAssembly otherwise.** It is the most accurate
  variant, the fastest on GPU, and as fast as INT8 on CPU.
- **Smaller is not better here.** FP16 and INT8 only reduce the download (5.0 / 2.9 MB instead
  of 9.9 MB). FP16 is slower on both backends. INT8's quantised operators have no WebGPU
  kernels, so on GPU it is ~20× slower. Smaller input sizes are faster on CPU but **miss phones**,
  the main thing this model is for.
- **The CPU path has headroom on this laptop.** At ~100–140 ms per frame it supports the spec's
  250–500 ms YOLO interval, using roughly a third of a 400 ms budget. This CPU is a fast
  14-core part; low-end laptops are not measured yet and may need a longer interval.
- The spec's 5–15 detection updates per second is reachable on this GPU (one frame ≈ 45 ms) by
  shortening the interval. Adaptive scheduling should decide this per device: measure first,
  then choose the interval.

## MediaPipe landmarkers (phase 3)

### One model at a time (`npm run landmarks`, `phone-in-hand-webcam.jpg`, 20 runs)

| Model | GPU delegate (mean / p95) | CPU (mean / p95) | Load (GPU includes shader warm-up) |
| --- | --- | --- | --- |
| Face Landmarker | 20–22 / 22–34 ms | 28–37 / 34–47 ms | GPU ~2.3 s, CPU ~0.3 s |
| Hand Landmarker | 35–41 / 51–57 ms | 78–98 / 97–134 ms | GPU ~2.2 s, CPU ~0.4 s |
| Pose Landmarker (lite) | 22–36 / 26–45 ms | 47–57 / 58–83 ms | GPU ~1.8 s, CPU ~0.4 s |

### All four models together on the live page (fake 640×480 webcam, steady state)

Median inference per frame; every model reached its full rate (YOLO 2.6/s, face 6.6/s, hands
5.0/s, pose 2.5/s, about 17 analyses per second in total).

| Configuration | YOLO26n | Face | Hands | Pose | Main thread |
| --- | --- | --- | --- | --- | --- |
| All on GPU | 49–71 ms | 21–32 ms | 21–29 ms | 29–44 ms | 56–60 fps, 0 long tasks |
| YOLO GPU, MediaPipe CPU | 56 ms | 25 ms | 51 ms | 27 ms | 57 fps, 0 long tasks |
| **All on CPU** (no GPU used) | 115 ms | 31 ms | 66 ms | 50 ms | 60 fps, 0 long tasks |
| All on GPU, production build | 49 ms | 21 ms | 23 ms | 29 ms | 60 fps, 0 long tasks |

"Long task" = any main-thread task over 50 ms, recorded with a `PerformanceObserver` during a
5-second window. None occurred in any configuration: the workers keep the UI fully responsive.

**With the headphone model as a fifth worker** (experimental module, a 416×416 crop around the
head every 500 ms), all on GPU:
- **Inference times (median):** headphones 28–44 ms, YOLO 58–63 ms, face 28–31 ms, hands
  20–29 ms, pose 35–37 ms.
- **Rates:** every model kept its full rate (headphones 2.0/s).
- **Main thread:** 60 fps with 0 long tasks.

The crop is cut and scaled by the browser (`createImageBitmap` with a source rectangle), so it
adds no main-thread work.

**Face blendshapes (for liveness)** add no measurable cost. With them enabled, all on GPU:
face 25 ms median (two runs), YOLO 44–53 ms, hands 22–24 ms, pose 23–30 ms, 60 fps, 0 long
tasks. All are within the ranges above. Matching faces with people and liveness run on the main
thread in well under a millisecond (simple box arithmetic).

Lessons from the first runs:

- **Warm-up matters.** Without a warm-up frame, each landmarker's first GPU inference compiles
  shaders and took seconds; with four models starting at once, early medians were 0.7–2 s and
  p95 up to 6 s. Each worker now runs one blank frame while loading, so that cost moves into the
  (one-off) load time.
- **Medians, not means.** The panel shows median and p95 inference; a few slow frames otherwise
  distort the typical figure.
- Under concurrent load YOLO slows from ~25 ms (alone) to ~50–70 ms on the shared GPU, still far
  inside its 400 ms interval.

## Download size (first visit; cached afterwards)

| File | Size | Gzipped |
| --- | --- | --- |
| App JavaScript + CSS | ~250 KB | ~80 KB |
| ONNX Runtime JavaScript loader (CPU or WebGPU build) | 75 or 120 KB | — |
| ONNX Runtime WebAssembly, CPU build (only one of the two is downloaded) | 14.8 MB | 3.9 MB |
| ONNX Runtime WebAssembly, WebGPU build | 28.7 MB | 7.3 MB |
| YOLO26n `640-fp32` | 9.9 MB | — |
| MediaPipe WebAssembly + landmarker worker | 14.7 MB + 158 KB | — |
| MediaPipe models: face 3.8 MB, hand 7.8 MB, pose lite 5.8 MB | 17.4 MB | — |

`dist/` also contains model variants the app does not load by default (other YOLO variants,
pose full); a deployment can leave out the ones it does not use.

## Not measured yet

- Low-end and mid-range laptops without a discrete GPU (integrated Intel/AMD graphics).
- Long sessions (memory growth, thermal throttling).
- Real webcams (exposure, motion blur, compression) instead of still photos.
- Battery use on laptops running unplugged.
