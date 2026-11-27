# AI Proctoring & Interview Monitoring System

Real-time monitoring for online exams and interviews. **All video analysis runs in the
candidate's browser** (YOLO via ONNX Runtime Web, MediaPipe face/hand/pose); the NestJS backend only
stores sessions and structured events, never video. Detections are evidence for human review,
never automatic verdicts.

> This is the **v2** architecture (branch `v2`). The earlier Florence-2 server-side prototype is
> preserved on branch `V1`.

## Status

| Roadmap phase | Status |
| --- | --- |
| 1. Project setup: React + TypeScript, NestJS, PostgreSQL, frontend ↔ backend, camera permissions | **Done** |
| 2. YOLO integration: YOLO26n → ONNX, ONNX Runtime Web, person + phone detection, boxes, benchmark | **Done** |
| 3. MediaPipe: face (+ head orientation), hand, pose landmarkers, overlays, benchmark | **Done** |
| 4. Custom headphone / earbud model | **In progress.** v1 is trained on public data and runs in the app as an experimental module (Detection settings). It detects over-ear headphones but misses earbuds and wired earphones ([model card](models/headphone-detection-v1/MODEL_CARD.md)). Next: v2 on our own recordings |
| 5. Event engine: tracking, persistence, events | — |
| 6. Backend APIs, WebSocket, dashboard, reports | — (schema in place) |
| 7. Optimisation and testing on low-end laptops | — |

> ⚠️ **Licence:** Ultralytics YOLO26 is **AGPL-3.0**. A closed-source commercial product needs an
> Ultralytics Enterprise licence (or must publish its source). See
> [docs/model-research.md](docs/model-research.md#licensing-spec-verify-model-compatibility-and-licensing).

## Requirements

- Node.js 22 or 24
- PostgreSQL 14+ for real use (the embedded PGlite engine works for development and tests)
- Python 3.12 (only to export or retrain models)
- A Chromium browser (Edge/Chrome) or another browser with WebAssembly; WebGPU is used when available

## Setup

```bash
# 1. Models (once): export YOLO26n to ONNX, download the MediaPipe models. See models/README.md.
py -3.12 -m venv models/.venv
models/.venv/Scripts/pip install -r models/requirements.txt
models/.venv/Scripts/python models/scripts/export_yolo26.py
models/.venv/Scripts/python models/scripts/download_mediapipe.py

# 2. Backend
cd backend
npm ci
cp .env.example .env     # set DATABASE_URL (or pglite://.pglite for an embedded dev database)

# 3. Frontend
cd ../frontend
npm ci
```

For PostgreSQL, create the database first (e.g. `createdb proctoring`) and set
`DATABASE_URL=postgres://USER:PASSWORD@localhost:5432/proctoring`. Migrations run on startup.

Keep the `package-lock.json` files: npm 10.9 can crash resolving these trees from scratch; to
regenerate a lockfile use `npx npm@11 install`.

## Run

```bash
cd backend  && npm run start:dev     # http://localhost:3000/api
cd frontend && npm run dev           # http://localhost:5173
```

Open http://localhost:5173, read and accept the consent notice, **Start Camera**, then
**Start Monitoring**. Four models run side by side, each in its own Web Worker:

| Model | Shows | Default interval |
| --- | --- | --- |
| YOLO26n | People (count, boxes), mobile phones | 400 ms |
| MediaPipe Face Landmarker | Faces (count), face contours, head direction: forward / turned left / turned right / looking down / up, with angles; liveness (blink / facial movement) | 150 ms |
| MediaPipe Hand Landmarker | Hands (count, left/right, near the face), hand skeletons | 200 ms |
| MediaPipe Pose Landmarker (lite) | Upper body in frame, shoulder line, facing away | 400 ms |
| Headphone model v1v3 (custom YOLO26n, **experimental**) | Headphones, earphones and earbuds on or around the candidate's head, checked in a crop around the face by **one model**: v1 (over-ear) and v3 (earbuds) fused into one file, finding what both find. v1 + v3 as two models, v4 and the older models are optional. **New: v5** has two classes, headphones and earbuds; "v1 + v5 in one model" names the device ("earbuds (0.74)") and finds more on the test set (see `models/headphone-detection-v1v5/MODEL_CARD.md`). **Still misses some earbuds and thin wired earphones** | 500 ms |

**Ear check:** when monitoring starts (and with the **Check ears** button), a pop-up asks the
candidate to look at the camera, then turn the head right and left.
- **Analysis:** for each side, MediaPipe locates the ear, and the headphone model checks a
  close-up of it and the head crop.
- **Result:** green ("No earbuds or headphones seen"), red ("detected", with the ear close-ups and
  scores) or amber ("incomplete").
- **Evidence:** the camera frames from **10 s before to 10 s after** the check are kept **in this
  browser only**, with the close-ups. They are listed under "Ear checks", where you can download
  them as a zip or discard them.
- Details: [docs/architecture.md](docs/architecture.md#ear-check-guided).

**Faces in photos or on phone screens** are not counted as people in the room. A face counts
only when YOLO sees a body below it, and a face inside a detected phone, laptop or monitor is
reported as "on a screen". Both are shown as notes ("+1 without a visible body (photo or
screen?)") and red dashed boxes, never hidden. Separately, the candidate's face must **blink or
move** within 20 s, or liveness shows "not confirmed", which catches a still photo. A video replayed
on a device YOLO cannot see is not caught yet; see
[docs/architecture.md](docs/architecture.md#faces-in-photos-and-on-screens).

"Left" and "right" are always from the candidate's point of view. Modules, overlays, intervals
and GPU/CPU choice are under **Detection settings**. Development-only tools:
http://localhost:5173/#/benchmark (YOLO variants) and http://localhost:5173/#/landmarks
(MediaPipe check on the test photos).

Production: `npm run build` in `frontend/` produces `dist/` (app, models, runtime files).
Serve it with `Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Embedder-Policy: require-corp` and `Content-Security-Policy: connect-src 'self' blob: data:`
(MediaPipe sends usage logs to Google otherwise; the workers also block that themselves), and
route `/api` to the backend.

## Tests

| Suite | Command | Covers |
| --- | --- | --- |
| Backend | `cd backend && npm test` | Config validation; app against in-memory PostgreSQL: migrations, health, storing a session + event, CORS, errors |
| Frontend unit | `cd frontend && npm test` | Letterbox, decoding, scheduler (never overlaps, skips frames, back-off), head pose (on real MediaPipe matrices), hand/body summaries, face tracking, liveness, faces without a body / on screens, third-party request blocking |
| Browser e2e | `cd frontend && npm run test:e2e [-- <photo> <people> <phone> <head> <min hands>]` | Real Edge with a fake webcam: consent gate, all four models live, each model's rate, **UI responsiveness (no long main-thread tasks)**, pause, camera release, **no uploads, no third-party requests**. Face on a phone: `E2E_EXPECT_FACE_NOTE="without a visible body" npm run test:e2e -- face-on-phone.jpg 1 no forward`; still photo: `E2E_EXPECT_LIVENESS="not confirmed" npm run test:e2e -- no-accessory.jpg 1 no forward`; headphones: `E2E_EXPECT_HEADPHONES=yes npm run test:e2e -- headphones-on-ears.jpg 1 yes forward` |
| Ear check e2e | `cd frontend && node e2e/run-ear-check.mjs [front photo] [turned photo] [--expect clear\|device-found\|incomplete]` | Fake webcam that turns its head (front → right → left): pop-up opens when monitoring starts, guided steps, ear close-ups, verdict, evidence 10 s before / after, zip download, no uploads |
| YOLO benchmark | `cd frontend && npm run benchmark` | Every YOLO variant on GPU and CPU: speed and accuracy against the Ultralytics reference |
| Landmark check | `cd frontend && npm run landmarks` | Face/hand/pose on GPU and CPU over the test photos, mirrored copies and a two-face composite; timings |

The e2e and benchmark scripts use the installed Edge (`E2E_BROWSER=chrome` for Chrome); no
browser download is needed. If Vitest reports "failed to find the current suite" in Git Bash,
run it from PowerShell or cmd (seen with Git Bash's `/d/…` paths on Windows).

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data flow, privacy
- [docs/model-research.md](docs/model-research.md): model choice, export, findings, licensing, headphone-model plan
- [docs/performance-testing.md](docs/performance-testing.md): how to benchmark, results, conclusions
- [docs/v1-vs-v2-comparison.md](docs/v1-vs-v2-comparison.md): v1 (Florence-2) vs v2: speed, power, memory, accuracy, mobile
- [models/README.md](models/README.md): exporting models, registry, variants
- [test-assets/images/SOURCES.md](test-assets/images/SOURCES.md): test photos and their licences
