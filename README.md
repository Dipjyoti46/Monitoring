# AI Headphone Detection

Real-time headphone and earphone detection from a laptop webcam, using Microsoft's **Florence-2**
vision-language model. The model runs **locally** on a NestJS backend through Transformers.js and
ONNX Runtime, so webcam frames never leave the machine.

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | NestJS backend, Florence-2 loading, static-image inference | **Done** |
| 2 | `POST /api/detection/analyze`, detection strategy, normalised JSON | **Done** |
| 3 | Browser frontend: webcam, frame capture, live results | **Done** |
| 4 | Dashboard polish: colour-coded status, bounding-box overlay | Next |
| 5 | Accuracy evaluation on real webcam footage, optimisation | — |

## Requirements

- Node.js **22 or 24** (developed and tested on 24.14; `npm ci` prints an engine warning for
  `@nestjs/schematics`, which wants 24.15+, but only the `nest generate` scaffolding uses it)
- About 1.5 GB free disk space for the model, and about 2 GB of free RAM while it is loaded
- Internet access **once**, to download the model from Hugging Face
- A browser with webcam support (Edge, Chrome, Firefox)
- Optional: a DirectX 12 GPU on Windows (`MODEL_DEVICE=dml`), about 3× faster than CPU

## Setup

```bash
# Backend
cd backend
npm ci
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
npm run model:download        # downloads Florence-2-base (~1.1 GB) and checks it loads

# Frontend
cd ../frontend
npm ci
```

Keep both `package-lock.json` files. npm 10.9 crashes
(`Cannot read properties of null (reading 'edgesOut')`) when it has to resolve these dependency
trees from scratch, because of Vitest's optional peer dependencies. Installing from the lockfile
works. To regenerate a lockfile, use npm 11: `npx npm@11 install`.

After the model is downloaded, set `MODEL_LOCAL_FILES_ONLY=true` in `backend/.env`; from then on
the backend never contacts the network. On a Windows machine with a GPU, also set
`MODEL_DEVICE=dml`.

## Run it

Two terminals:

```bash
cd backend  && npm run start:dev      # API on http://localhost:3000/api (model loads in ~3 s)
cd frontend && npm run dev            # app on http://localhost:5173
```

Open http://localhost:5173, wait for **Model: ready** in the header, click **Start Camera** and
allow camera access. The page sends one frame at a time and shows the status, the time the
backend took, and the reasons for the answer ("Why"). **Stop Camera** turns the webcam off.

For the most reliable answers, sit close enough that your face fills at least a fifth of the
frame width; further away the app answers UNCERTAIN instead of guessing.

## Commands

**Backend** (`backend/`)

| Command | What it does |
| --- | --- |
| `npm run start:dev` | Start the API with auto-reload |
| `npm run build && npm run start:prod` | Build and run the compiled server |
| `npm run infer -- <image> [more…]` | Run raw Florence-2 tasks on images and print what it sees |
| `npm run model:download` | Download the model into `.model-cache/` and verify it loads |
| `npm test` | Unit + HTTP tests, no model needed (98 tests, ~2 s) |
| `npm run test:model` | Integration tests on the real model (14 tests, ~50 s) |
| `npm run typecheck` | TypeScript check |

**Frontend** (`frontend/`)

| Command | What it does |
| --- | --- |
| `npm run dev` | Dev server on http://localhost:5173 |
| `npm run build` | Type-check and build to `dist/` |
| `npm test` | Unit tests: capture loop timing, API client, camera errors (18 tests) |
| `npm run test:e2e [-- <image> <STATUS>]` | Full browser test (see [Testing](#testing)); needs the backend running |

## API

All routes are under `/api`. Errors always look like
`{"success": false, "status": "ERROR", "error": {"code": "…", "message": "…"}}`.

### `POST /api/detection/analyze`

`multipart/form-data` with one JPEG, PNG or WebP frame in the field `image`.

```bash
curl -F "image=@backend/test/fixtures/images/headphones-around-neck.jpg" \
  http://localhost:3000/api/detection/analyze
```

```json
{
  "success": true,
  "status": "HEADPHONES_DETECTED",
  "personDetected": true,
  "accessoryDetected": true,
  "category": "headphones",
  "confidence": null,
  "detections": [
    {
      "label": "headphones",
      "category": "headphones",
      "box": { "x": 293, "y": 350, "width": 369, "height": 289 },
      "placement": "neck",
      "verifiedAs": "headphones"
    }
  ],
  "evidence": [
    "Person detected (human face, man).",
    "Object detection box \"headphones\": confirmed as \"headphones\".",
    "The headphones are below the chin: probably around the neck, not on the ears."
  ],
  "imageSize": { "width": 960, "height": 640 },
  "model": "Florence-2-base",
  "processingTimeMs": 1288,
  "analyzedAt": "2026-11-22T07:02:11.481Z"
}
```

- `status`: `HEADPHONES_DETECTED`, `EARBUDS_DETECTED`, `EARPHONES_DETECTED`,
  `NO_ACCESSORIES_DETECTED`, `UNCERTAIN` or `NO_PERSON_DETECTED`. The shape is the same for every
  status; `detections` is empty when nothing is confirmed.
- `box` is in pixels of the uploaded image (top-left origin). `placement` is `ears`, `neck` or
  `unknown`.
- `confidence` is always `null`: Florence-2 produces no calibrated score, and Transformers.js
  does not return generation scores. `evidence` explains the answer instead.

| HTTP | `error.code` | When |
| --- | --- | --- |
| 400 | `IMAGE_REQUIRED` | No file in the `image` field |
| 400 | `INVALID_IMAGE` | Not decodable, or over 40 megapixels |
| 400 | `BAD_REQUEST` | Wrong field name, extra files |
| 413 | `IMAGE_TOO_LARGE` | Over `MAX_IMAGE_SIZE_MB` |
| 415 | `UNSUPPORTED_IMAGE_TYPE` | Not JPEG/PNG/WebP, by declared type **and** file contents |
| 503 | `MODEL_NOT_READY` | Model still loading (header `Retry-After: 5`) |
| 503 | `BUSY` | `MAX_QUEUED_REQUESTS` frames already waiting (header `Retry-After: 2`) |
| 504 | `INFERENCE_TIMEOUT` | Not finished within `INFERENCE_TIMEOUT_MS`, queue time included |
| 500 | `INFERENCE_FAILED` / `INTERNAL_ERROR` | Generic message; details only in the server log |

### Other routes

| Route | Returns |
| --- | --- |
| `GET /api/health` | `{"status":"ok","modelLoaded":true,"model":"Florence-2-base"}` |
| `GET /api/model/status` | `loaded`, `loading`, `state` (`idle/loading/ready/error/disposed`), `modelName`, `device`, `dtype`, `loadTimeMs`, `error` |
| `GET /api/config` | `frameIntervalMs`, `maxImageSizeBytes`, `acceptedImageTypes`, `inferenceTimeoutMs` (the frontend reads these, so they are set in one place) |

## Detection strategy

Florence-2 is a general vision-language model, not a headphone detector, and Phase 1 testing
showed its open-vocabulary detection **returns a box for any query**, even when the object is
absent. So every answer is built from checks that confirm each other. All of them run on a
single encoding of the frame, and the pipeline stops as soon as the answer is clear:

1. `<OD>` finds the person and the face. No person → `NO_PERSON_DETECTED` (1 model call).
2. `<OPEN_VOCABULARY_DETECTION>` "earphones" proposes boxes, plus any accessory `<OD>` named.
   `<REGION_TO_CATEGORY>` asks what each box contains; only boxes the model calls headphones /
   earbuds / earphones count. Confirmed → detected.
3. `<REGION_TO_CATEGORY>` on the two **ear areas** beside the face, where ear cups and earbuds
   sit. Confirmed → detected.
4. Before answering "no", `<CAPTION>` must not mention an accessory.

The safety rules, implemented as pure functions in
[accessory-classifier.ts](backend/src/detection/accessory-classifier.ts):

- **A positive answer needs a confirmed box.**
- **`NO_ACCESSORIES_DETECTED` needs everything to agree:** a clear face (at least
  `DETECTION_MIN_FACE_WIDTH_RATIO` = 20% of the frame width), both ear areas checked without
  finding anything, and a caption that mentions no accessory.
- **Everything else is `UNCERTAIN`,** with the reason in `evidence` (face too small, no face
  visible, caption disagrees, …).
- Headphones whose box sits below the chin are reported with `placement: "neck"`.

Results on the test photos (original, and 640×360 webcam-style crops like the frontend uploads),
all checked against the real model by `npm run test:model`:

| Test photo | Original photo | Webcam crop |
| --- | --- | --- |
| Over-ear headphones, on the ears | ✅ HEADPHONES (ears) | ✅ HEADPHONES (ears) |
| Over-ear headphones, around the neck | ✅ HEADPHONES (neck) | ✅ HEADPHONES (neck) |
| Wired earphones, side view | ✅ EARPHONES | ⚠️ UNCERTAIN (face 9% of width) |
| Wired earphones, frontal | ⚠️ UNCERTAIN (earbud not confirmed) | ⚠️ UNCERTAIN |
| No accessory | ✅ NO ACCESSORIES | ✅ NO ACCESSORIES |

No test photo got a wrong confident answer. Small wired earbuds are the weak spot: the model
does not confirm them at webcam resolution, so the app says UNCERTAIN rather than guessing.
**Wireless earbuds are untested** (no openly licensed photo was available), so test with real
webcam frames. A specialised detector can replace Florence-2 behind the same API by providing
another `AccessoryDetector` ([accessory-detector.ts](backend/src/detection/accessory-detector.ts)).

## Performance

Server time per 640×360 frame (median of 3 warm runs, i5-13500HX / RTX 4050 laptop):

| Frame | GPU (`MODEL_DEVICE=dml`) | CPU (`cpu`, fp32) |
| --- | --- | --- |
| Accessory found | 1.4–1.7 s | 4.8–6.0 s |
| Uncertain / no accessories (all checks run) | 1.9–2.6 s | 6.6–8.5 s |

The frontend never sends a new frame while one is being analysed, so on CPU the effective rate
is one result every 5–8 s regardless of `FRAME_INTERVAL_MS`. The first frames after start-up
are slower (GPU warm-up).

## Architecture

```
backend/src/
  main.ts, app.setup.ts          HTTP bootstrap: /api prefix, CORS, graceful shutdown
  app.module.ts                  Wires modules + the global error filter
  config/                        Typed, validated env config; GET /api/config
  common/filters/                Uniform JSON errors; no internals in responses
  common/utils/                  Image decoding/limits, file-type sniffing, serial queue
  ai/
    ai.service.ts                Model state, request validation, queue, timeouts, image sessions
    florence.engine.ts           Framework-free Florence-2 runtime
    florence.worker.ts           Worker thread hosting the engine
    florence.runner.ts           Talks to the engine inline or in the worker
    florence-output.parser.ts    <loc_N> tokens ↔ pixel boxes
  detection/
    detection.controller.ts      POST /api/detection/analyze (multer, memory only)
    detection.service.ts         Upload validation → detector → response DTO
    florence-accessory.detector.ts  The staged Florence-2 pipeline above
    accessory-classifier.ts      Pure decision rules
  health/                        GET /api/health
  cli/                           infer-static and download-model scripts

frontend/src/
  main.ts            UI wiring, backend status polling
  camera.ts          getUserMedia start/stop, permission errors in plain language
  frame-capture.ts   Video frame → ≤640 px JPEG
  detection-loop.ts  One frame in flight at a time, interval, back-off, Retry-After, cancel on stop
  api.ts             Typed API client with timeouts and structured errors
```

Design points backed by measurements:

- **The model runs in a worker thread.** `onnxruntime-node` runs inference and session creation
  synchronously despite its Promise API. On the main thread one frame blocked the HTTP server for
  up to 1.1 s; in the worker the longest pause is about 70 ms.
- **One image encoding per frame.** The vision encoder runs once, and every task for that frame
  (detect, verify, ear areas, caption) reuses its output. An integration test checks that the
  output is token-for-token identical to Transformers.js's documented API. The image session runs
  as one queued job, so concurrent requests cannot interleave.
- **Custom output parser.** Transformers.js 4.3.2 rejects `<OPEN_VOCABULARY_DETECTION>`
  post-processing as "not yet implemented"; the parser handles boxes and polygons and maps
  location bins to pixels of the original image.
- **Timeouts are cooperative.** A model call cannot be interrupted, so the deadline is checked
  before encoding and between calls, and frames queued past their deadline are dropped unprocessed.

## Testing

| Suite | Command | Covers |
| --- | --- | --- |
| Backend unit + HTTP | `cd backend && npm test` | Parser, config, image checks, queue, decision rules on recorded model output, every API error path |
| Backend model | `cd backend && npm run test:model` | Real Florence-2: identical output to the documented API, worker keeps the event loop free, all 10 photo/crop detection cases |
| Frontend unit | `cd frontend && npm test` | Capture loop never overlaps frames, honours Retry-After, backs off, drops late results; API client errors |
| Browser end to end | `cd frontend && npm run test:e2e` | Real Edge/Chrome with a **fake webcam** playing a test photo, against the running backend |

The browser test needs the backend running (`npm run start:prod` in `backend/`) and Edge or
Chrome installed (`E2E_BROWSER=chrome` to use Chrome). It checks that the expected status
appears, frames keep being analysed, at most one request is ever in flight, Stop ends every webcam
track and sends no further frames, and the console has no errors. A screenshot goes to
`frontend/e2e/artifacts/live.png`. Other photos:
`npm run test:e2e -- ../backend/test/fixtures/images/no-accessory.jpg NO_ACCESSORIES_DETECTED`.

## Configuration

All backend settings come from environment variables or `backend/.env`; see
[backend/.env.example](backend/.env.example) for every option with an explanation. Frontend
build settings are in [frontend/.env.example](frontend/.env.example). The main ones:

| Variable | Default | Notes |
| --- | --- | --- |
| `MODEL_DEVICE` | `cpu` | `dml` = Windows GPU via DirectML; falls back to CPU if it fails |
| `MODEL_DTYPE` | `fp32` | `fp16`, `q8`, `q4`, …, or per session |
| `MODEL_LOCAL_FILES_ONLY` | `false` | `true` = offline once the model is cached |
| `FRAME_INTERVAL_MS` | `1500` | Minimum time between frame captures (served to the frontend) |
| `INFERENCE_TIMEOUT_MS` | `20000` | Per-frame limit, queue time included |
| `MAX_QUEUED_REQUESTS` | `2` | Frames waiting for the model before `503 BUSY` |
| `MAX_IMAGE_SIZE_MB` | `5` | Upload limit |
| `DETECTION_MIN_FACE_WIDTH_RATIO` | `0.2` | Minimum face size for a "no accessories" answer |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | CORS allow-list |
| `DNS_RESULT_ORDER` | `verbatim` (`.env.example`: `ipv4first`) | Works around networks where IPv6 routes to the Hugging Face CDN reset the connection |
| `VITE_API_BASE_URL` (frontend) | `http://localhost:3000/api` | Backend address |
| `VITE_MAX_FRAME_DIMENSION` (frontend) | `640` | Frames are downscaled to this before upload |

## Privacy

- Inference runs locally; no image is sent to any external service. The only network access is
  the one-time model download from Hugging Face, which contains no user data.
- Uploaded frames stay in memory (multer memory storage) and are never written to disk or stored.
- File types are checked by content, not only by the declared MIME type; sizes and pixel counts
  are capped.
- CORS is restricted to `FRONTEND_ORIGIN`. Error responses never include stack traces or paths.
- The camera is switched off (all tracks stopped) on Stop Camera and when the page closes.
- The NestJS project template's `@nestjs/observe` telemetry module was deliberately left out.
