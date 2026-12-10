# Frontend: candidate monitoring app

This React + TypeScript app (Vite) runs in the candidate's browser. It does the following:
- shows the webcam, after the candidate consents;
- runs **every AI model locally**, each in its own Web Worker;
- draws what the models find on the video;
- guides the candidate through an **ear check** for earbuds and headphones.

No frame or image leaves the browser. The only server call today is `GET /api/health`.

## Run

```bash
npm ci
npm run dev        # http://localhost:5173 (the backend should run on :3000, see ../backend)
```

Before the first run:
- export the general YOLO model and download the MediaPipe models (see
  [../models/README.md](../models/README.md#reproduce));
- the custom headphone models are already in git.

Vite serves `../models/` at `/models/`. Only `registry.json`, `.onnx` and `.task` files are served;
training data, runs and scripts are never served.

Using the page:
1. Accept the consent notice.
2. Click **Start Camera**, then **Start Monitoring**.
3. Follow the ear check pop-up, which opens when monitoring starts. **Check ears** runs it again.

**Detection settings** holds the rest:
- modules on or off, and what to draw on the video;
- YOLO variant, headphone model, camera resolution;
- GPU or CPU, for YOLO and for MediaPipe;
- each module's interval.

Settings are saved in this browser (`localStorage`, prefix `proctoring.`).

Two development-only pages run on the dev server:
- `#/benchmark` compares YOLO variants on GPU and CPU against the Ultralytics reference;
- `#/landmarks` runs MediaPipe on the test photos.

## What runs

| Module | Model | Interval | Shows |
| --- | --- | --- | --- |
| People and phones | YOLO26n (COCO), `general-detection-v1` | 400 ms | People (count, boxes), phones, laptops and screens |
| Face | MediaPipe Face Landmarker | 150 ms | Face count and contours; head direction (forward / left / right / down / up) with angles; liveness |
| Hands | MediaPipe Hand Landmarker | 200 ms | Hands (left / right, near the face), skeletons |
| Body | MediaPipe Pose Landmarker (lite) | 400 ms | Upper body in frame, shoulder line, facing away |
| Headphones (experimental) | Custom YOLO26n, default `headphone-detection-v1v3` | 500 ms | Headphones and earbuds, found on a crop around the candidate's head |

**Faces in photos or on screens.** A face counts as a person in the room only when YOLO sees a body
below it. A face inside a detected phone, laptop or monitor is reported as "on a screen".

**Liveness.** The candidate's face must blink or move within 20 s, or liveness shows "not
confirmed". This catches a still photo.

Neither is hidden: both appear as notes and dashed boxes for the reviewer. Details:
[docs/architecture.md](../docs/architecture.md#faces-in-photos-and-on-screens).

## How the headphone check works

1. The face module gives the candidate's face box.
2. `headCropRegion` (`src/ai/analysis/headphones.ts`) turns it into a **square crop around the head**:
   - first the whole head: 15% wider on each side, 35% up for the hair, 5% down;
   - then a square twice the head's size, moved a quarter of a head down so the ears and neck fit.

   This is the same framing as the training crops.
3. The crop is letterboxed to the model's input (640×640, grey padding) and sent to the YOLO worker.
4. The output (`[1, 300, 6]`, or `[1, 600, 6]` for fused models: x1, y1, x2, y2, score, class) is
   decoded with per-class thresholds: headphones from 0.35, earbuds from the model's own value
   (0.2 or 0.25, set in `monitoring-config.ts`).
5. When two models run, `mergeResults` keeps one box per object.
6. `HeadphoneHold` keeps a find visible for 1.2 s, so one missed check does not make it flicker.

"None seen" means "none found", **never "none worn"**: small and wired earbuds are often missed.

## The ear check

The ear check (`src/ai/analysis/ear-check.ts`, `src/components/EarCheckDialog.tsx`) runs in steps:
1. The candidate looks at the camera.
2. The candidate turns the head right, then left, at least 25° each way.
3. While an ear faces the camera, the face landmarks locate it, and a close-up about one face
   height wide is cut out (the **ear ROI**). Three close-ups are taken per side.
4. The headphone model checks each close-up and the head crop.

The result is one of:
- **green**: "No earbuds or headphones seen";
- **red**: "detected", with the close-ups and their scores;
- **amber**: "incomplete".

**Evidence:** the camera frames from **10 s before to 10 s after** the check are kept **in this
browser only** (`src/ai/evidence/`). They are listed under "Ear checks", where a reviewer can
download them as a zip or discard them.

## Source layout

```
src/
├── App.tsx, main.tsx          hash routing: #/ monitoring, #/benchmark, #/landmarks (dev only)
├── pages/
│   ├── MonitorPage.tsx        the monitoring page: camera, modules, settings, ear check
│   ├── BenchmarkPage.tsx      dev tool: YOLO variants, speed and accuracy
│   └── LandmarkCheckPage.tsx  dev tool: MediaPipe on the test photos
├── components/                WebcamView (video + overlay canvas), MonitoringPanel (result tiles),
│                              EarCheckDialog, EarCheckList, ConsentNotice, Header, StatusPill
├── hooks/                     useCamera (getUserMedia, errors, release), useMonitoring (runs the
│                              tasks on the scheduler), useYoloDetector, useLandmarkers,
│                              useBackendHealth
├── config/monitoring-config.ts   every tunable value: models, thresholds, intervals, camera,
│                                 headphone model choices
├── ai/
│   ├── yolo/                  YOLO in a worker: registry, SHA-256 check, WebGPU or WebAssembly,
│   │                          letterbox, decoding of the end-to-end output
│   ├── mediapipe/             one landmarker per worker; head pose from the face matrix;
│   │                          per-frame summaries (faces, hands, body)
│   ├── analysis/              face-presence (real person / photo / screen), liveness,
│   │                          headphones (head crop, merge, hold), ear-check (steps, ear ROI, verdict)
│   ├── evidence/              rolling 10 s of JPEG frames in memory; ear check zip export
│   ├── scheduler/             one timer per task, never overlapping; frames skipped, never queued
│   └── network-guard.ts       workers refuse requests to other origins
├── services/api.ts            GET /api/health
└── utils/                     preferences (localStorage), rolling stats, a minimal zip writer
e2e/                           browser scripts (below); screenshots and results go to e2e/artifacts/
```

Unit tests sit next to the code as `*.spec.ts`.

## Configuration

**`src/config/monitoring-config.ts`** holds the tunable values:

| Setting | What it controls |
| --- | --- |
| `GENERAL_DETECTION` | YOLO variant (`640-fp32`), interval, score thresholds (person 0.5, phone 0.3, laptop / tv 0.4) |
| `HEADPHONE_CHOICES` | The headphone model menu. Each entry lists one or more registry models with their per-class thresholds |
| `HEADPHONE_DETECTION` | Default choice (`v1v3`), interval, hold time, base threshold 0.35 |
| `CAMERA_RESOLUTIONS` | 640×480 (default) or 1280×720. At 1280×720, ear close-ups have twice the detail |
| `MEDIAPIPE` | GPU or CPU delegate, max results, interval per landmarker |

**`.env`** (copy `.env.example`): `VITE_API_BASE_URL`, `/api` by default. In development, Vite
forwards `/api` to `http://localhost:3000`.

**Model files** are listed in `../models/registry.json`, not in code. The worker downloads a file,
checks its SHA-256 against the registry, and refuses it if they differ.

### Add a headphone model to the menu

1. Train and export it into its own folder, `models/headphone-detection-vN/`; the training script
   also adds it to `registry.json`. See [../models/README.md](../models/README.md#train-a-new-headphone-model).
2. In `monitoring-config.ts`, add
   `const VN = { id: 'headphone-detection-vN', variant: '640-fp32', classMinScores: { earbuds: 0.25 } } as const;`
   and an entry in `HEADPHONE_CHOICES`.
3. Leave `defaultChoice` alone until the model is confirmed on a live webcam.
4. Optionally, add the id to the `E2E_HEADPHONE_MODELS` list in `e2e/run-e2e.mjs`.

## Tests

```bash
npm run typecheck
npm test                 # Vitest unit tests (src/**/*.spec.ts)
```

The unit tests cover:
- letterboxing, decoding and the scheduler (never overlaps, skips frames, backs off on errors);
- head pose, checked on real MediaPipe matrices;
- hand and body summaries, face tracking, liveness, faces without a body or on screens;
- the headphone crop and merging, the ear check steps, the evidence recorder;
- the zip writer and the blocking of third-party requests.

The browser scripts drive the **installed** Edge (`E2E_BROWSER=chrome` for Chrome) with a
**fake webcam** made from a test photo. No browser download is needed.

| Command | Checks |
| --- | --- |
| `npm run test:e2e [-- <photo> <people> <phone yes\|no> [<head>] [<min hands>]]` | Consent gate, all models live, each model's rate, **no long main-thread tasks**, pause, camera release, **no uploads and no third-party requests**. Starts the backend from `../backend/dist` (run `npm run build` there first) unless one is already on :3000 |
| `node e2e/run-ear-check.mjs [front photo] [turned photo] [--expect clear\|device-found\|incomplete]` | The ear check pop-up with a fake webcam that turns its head: steps, close-ups, verdict, evidence 10 s before / after, zip download. Does **not** start the backend |
| `npm run benchmark` | Every YOLO variant on GPU and CPU: speed, and agreement with the Ultralytics reference. Writes `e2e/artifacts/benchmark.json` |
| `npm run landmarks` | Face, hand and pose on GPU and CPU over the test photos, mirrored copies and a two-face composite |
| `node e2e/run-power.mjs idle\|v2\|v1 …` | Power, speed and memory on this laptop (Windows: Intel RAPL counters and nvidia-smi) |
| `node e2e/make-test-scenes.mjs` | Rebuilds the composite test photos (the face on a phone screen) |

Useful options for `run-e2e.mjs`:
- `E2E_PROVIDER=wasm`: run YOLO on the CPU (WebAssembly) path.
- `E2E_PREVIEW=1`: test the production build (run `npm run build` first).
- `E2E_HEADPHONE_MODELS=v8`: pick the headphone model; also works for `run-ear-check.mjs`.
- `E2E_MODULES='{"headphones":false}'`: switch modules off.
- `E2E_EXPECT_HEADPHONES=yes|no`: require, or forbid, a headphone find.
- `E2E_EXPECT_FACE_NOTE="without a visible body"`, `E2E_EXPECT_LIVENESS="not confirmed"`: expect
  these notes.
- `E2E_HEADED=1`: show the browser window.

Examples:

```bash
npm run test:e2e -- phone-in-hand-webcam.jpg 1 yes                         # one person with a phone
E2E_EXPECT_HEADPHONES=yes npm run test:e2e -- headphones-on-ears.jpg 1 no forward
E2E_EXPECT_FACE_NOTE="without a visible body" npm run test:e2e -- face-on-phone.jpg 1 no forward
E2E_EXPECT_LIVENESS="not confirmed" npm run test:e2e -- no-accessory.jpg 1 no forward
```

## Build for production

```bash
npm run build      # type-checks, then writes dist/: app, models (registry, .onnx, .task), MediaPipe WebAssembly
npm run preview    # serves dist/ locally with the same headers
```

The production web server must send these headers:
- `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, for
  multi-threaded WebAssembly;
- `Content-Security-Policy: connect-src 'self' blob: data:`.

It must also route `/api` to the backend. `vite.config.ts` shows the exact headers the dev server sends.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| "Model registry not found" | Export the models first ([../models/README.md](../models/README.md#reproduce)) |
| A model is refused (hash mismatch) | The file changed after `registry.json` was written. Re-export it, or re-run the script that registers it |
| Vitest says "failed to find the current suite" or fails reading `config` | Run it from PowerShell or cmd, not Git Bash (a Windows path issue) |
| The CPU path is slow in production | The server is missing the COOP / COEP headers, so WebAssembly runs single-threaded |
| `run-ear-check.mjs` shows 502 errors from `/api` | The backend is not running; that script does not start it |
| `npm ci` crashes resolving dependencies | Keep `package-lock.json`. To regenerate it, use `npx npm@11 install` |
