# AI Proctoring & Interview Monitoring System

This system monitors candidates in real time during online exams and interviews. It uses the
candidate's webcam to watch for:
- **other people** in the room;
- **mobile phones**;
- **headphones and earbuds**;
- where the candidate's **face and head** point;
- **hands** and **body posture**.

**All video analysis runs in the candidate's browser.** No video or image is ever sent to a
server. The backend stores only sessions and structured events. Detections are evidence for a
human reviewer, never automatic verdicts.

> This is version 2 of the project. Version 1 (Florence-2 running on the server) is kept on
> branch `V1`. Current work is on branch `v4`.

## How it works

```
CANDIDATE'S BROWSER                                                 SERVER          DATABASE
┌────────────────────────────────────────────────────────────┐    ┌───────────┐   ┌───────────┐
│ Webcam (after consent)                                     │    │ NestJS    │   │PostgreSQL │
│   │                                                        │    │ /api      │──▶│ (or PGlite│
│ Frame scheduler: each model on its own timer, no overlap   │    │           │   │  for dev) │
│   ├─ YOLO26n worker        people, phones        400 ms    │    └─────▲─────┘   └───────────┘
│   ├─ Face worker (MediaPipe) face, head direction 150 ms   │          │
│   ├─ Hand worker (MediaPipe) hands               200 ms    │   structured events only
│   ├─ Pose worker (MediaPipe) upper body          400 ms    │   (planned; never frames)
│   └─ Headphone worker (custom YOLO26n)           500 ms    │          │
│        on a crop around the candidate's head               │──────────┘
│ Overlay: boxes, face contours, skeletons, head direction   │
│ Ear check pop-up: turn right / left, close-ups of each ear │
└────────────────────────────────────────────────────────────┘
```

- **Every model runs in its own Web Worker**, so the page stays responsive. YOLO uses ONNX Runtime
  Web (WebGPU if available, otherwise WebAssembly), and MediaPipe uses its GPU or CPU delegate.
- **Everything is served from the app's own origin**: models, runtimes and the API. The browser
  makes no third-party requests, and tests enforce this.
- "Left" and "right" always mean the **candidate's** own left and right.

More detail: [docs/architecture.md](docs/architecture.md).

## Repository map

| Folder | What it is | README |
| --- | --- | --- |
| [`frontend/`](frontend/) | React + TypeScript app: camera, in-browser AI, overlays, ear check, settings, browser tests | [frontend/README.md](frontend/README.md) |
| [`backend/`](backend/) | NestJS API with PostgreSQL (Drizzle ORM): health check, database schema, migrations | [backend/README.md](backend/README.md) |
| [`models/`](models/) | Model registry, exported ONNX models, the custom headphone/earbud models (v1–v8) and the Python scripts that build, train and export them | [models/README.md](models/README.md) |
| [`docs/`](docs/) | Architecture, model research, performance tests, comparison of v1 and v2 | (below) |
| [`test-assets/`](test-assets/) | Test photos (with licences) and reference detections used by tests | [SOURCES.md](test-assets/images/SOURCES.md) |
| `# Project Context Real-Time AI Head.txt` | The original project specification (modules, architecture, requirements) | |

## Status

| Roadmap phase | Status |
| --- | --- |
| 1. Setup: React + TypeScript, NestJS, PostgreSQL, camera permissions | **Done** |
| 2. YOLO: YOLO26n → ONNX, ONNX Runtime Web, people and phones, benchmark | **Done** |
| 3. MediaPipe: face (head direction, liveness), hands, pose, overlays, benchmark | **Done** |
| 4. Custom headphone / earbud model, guided ear check | **In progress**: see below |
| 5. Event engine: tracking, persistence over time, events | Not started |
| 6. Backend APIs, WebSocket, reviewer dashboard, reports | Not started (database schema in place) |
| 7. Optimisation and testing on low-end laptops | Not started |

**Headphone / earbud detection (phase 4).** Eight model versions have been trained on public data.
Every version is kept in its own folder, `models/headphone-detection-vN/`.
- **App default:** `v1v3`, which is two models fused into one file. v1 finds over-ear headphones;
  v3 finds earbuds.
- **Newest:** `v8`, which has two classes (`headphones`, `earbuds`). It is selectable in Detection
  settings but not yet the default.
- **Weak point:** a small earbud on a 640×480 webcam is only about 10 pixels wide, and every model
  so far misses most of them. Black wired earbuds are the hardest.
- **Ear check:** the guided ear check gets close-ups of each ear to help with this.

History and results: [models/README.md](models/README.md#headphone-and-earbud-models).

> ⚠️ **Licence:** Ultralytics YOLO26 is **AGPL-3.0**. A closed-source commercial product needs
> an Ultralytics Enterprise licence, or must publish its source. See
> [docs/model-research.md](docs/model-research.md#licensing-spec-verify-model-compatibility-and-licensing).

## Requirements

- Node.js 22 or 24
- PostgreSQL 14 or later for real use. The embedded PGlite engine is enough for development and tests.
- Python 3.12, only to export or retrain models
- Edge or Chrome (any browser with WebAssembly works; WebGPU is used when available)

## Quick start

```bash
# 1. Models (once): export YOLO26n to ONNX and download the MediaPipe models (see models/README.md)
py -3.12 -m venv models/.venv
models/.venv/Scripts/pip install -r models/requirements.txt
models/.venv/Scripts/python models/scripts/export_yolo26.py
models/.venv/Scripts/python models/scripts/download_mediapipe.py

# 2. Backend
cd backend
npm ci
cp .env.example .env     # set DATABASE_URL, or pglite://.pglite for an embedded dev database
npm run start:dev        # http://localhost:3000/api

# 3. Frontend (second terminal)
cd frontend
npm ci
npm run dev              # http://localhost:5173
```

Then:
1. Open http://localhost:5173 and accept the consent notice.
2. Click **Start Camera**, then **Start Monitoring**.
3. Follow the ear check pop-up: look at the camera, then turn your head right, then left.

Modules, models, intervals, camera resolution and GPU or CPU are under **Detection settings**.

The custom headphone models are already in git. Only the general YOLO model and the MediaPipe
models need step 1.

## Tests

| Part | Command | Details |
| --- | --- | --- |
| Backend | `cd backend && npm test` | [backend/README.md](backend/README.md#tests) |
| Frontend unit tests | `cd frontend && npm test` | [frontend/README.md](frontend/README.md#tests) |
| Browser end-to-end (fake webcam, real Edge) | `cd frontend && npm run test:e2e` | [frontend/README.md](frontend/README.md#tests) |
| Ear check end-to-end | `cd frontend && node e2e/run-ear-check.mjs` | [frontend/README.md](frontend/README.md#tests) |
| Model scores on held-out images | `models/scripts/train_headphones.py --skip-train …` | [models/README.md](models/README.md#train-a-new-headphone-model) |

## Production

`npm run build` in `frontend/` writes `dist/`: the app, the models and the runtime files. The web
server must:
- send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
  Without them, the CPU path runs single-threaded.
- send `Content-Security-Policy: connect-src 'self' blob: data:`. MediaPipe would otherwise send
  usage logs to Google.
- route `/api` to the backend.

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data flow, the headphone check, the
  ear check, faces in photos and on screens, privacy
- [docs/model-research.md](docs/model-research.md): model choice, export formats, MediaPipe
  findings, licensing, headphone models v1–v5
- [docs/performance-testing.md](docs/performance-testing.md): how to benchmark, results, conclusions
- [docs/v1-vs-v2-comparison.md](docs/v1-vs-v2-comparison.md): Florence-2 (v1) against this
  version: speed, power, memory, accuracy
- Model cards: `models/headphone-detection-v*/MODEL_CARD.md` (data, training, results and limits
  of each version)
