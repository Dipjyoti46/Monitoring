# Architecture

**Detect locally, process efficiently, transmit only necessary events, and leave final decisions
to human reviewers.**

```
CANDIDATE BROWSER (React + TypeScript)                        SERVER (NestJS)          DATABASE
┌───────────────────────────────────────────────────────┐    ┌──────────────────┐     ┌──────────┐
│ Webcam (getUserMedia, 640x480, after consent)         │    │ /api/health      │     │PostgreSQL│
│   │                                                   │    │ sessions, events │────▶│ (Drizzle │
│ FrameScheduler: one timer per model, no overlap       │    │ reports (planned)│     │ ORM)     │
│   │                                                   │    └────────▲─────────┘     └──────────┘
│   ├─ YOLO worker (ONNX Runtime Web, 400 ms)           │             │
│   │    WebGPU, or WebAssembly CPU fallback            │   structured events only (planned):
│   │    person, cell phone            [done]           │   type, time, duration, score,
│   │    headphones (custom model)     [planned]        │   evidence quality. Never frames.
│   ├─ Face worker (MediaPipe, 150 ms)  [done]          │             │
│   │    landmarks, head pose → direction             │             │
│   ├─ Hand worker (MediaPipe, 200 ms)  [done]          │             │
│   ├─ Pose worker (MediaPipe, 400 ms)  [done]          │             │
│   │    each: GPU (WebGL) delegate, or CPU             │             │
│   └─ Tracking + event engine         [planned] ───────┼─────────────┘
│ Overlay canvas: boxes, face contours, hand and body   │
│ skeletons, head direction                             │
└───────────────────────────────────────────────────────┘
```

## Frontend (`frontend/`)

| Path | Responsibility |
| --- | --- |
| `src/ai/yolo/yolo.worker.ts` | Model download + SHA-256 check, execution-provider choice, letterbox, inference, decoding, all in a Web Worker |
| `src/ai/yolo/yolo-detector.ts` | Main-thread handle: creates the resized frame bitmap (native, fast), transfers it, one frame in flight |
| `src/ai/yolo/letterbox.ts`, `decode.ts` | Pure pre/post-processing, unit-tested, validated against Ultralytics |
| `src/ai/yolo/model-registry.ts` | Reads `/models/registry.json`: model paths, versions, hashes and classes stay out of code |
| `src/ai/mediapipe/landmarker.worker.ts` | One MediaPipe landmarker (face, hand or pose) per worker: SHA-256-checked model, GPU delegate on an OffscreenCanvas or CPU, warm-up frame, results as transferable typed arrays |
| `src/ai/mediapipe/landmarker-client.ts` | Main-thread handle; strictly increasing timestamps for VIDEO (tracking) mode |
| `src/ai/mediapipe/head-pose.ts` | Head yaw/pitch/roll from the facial transformation matrix; direction with hysteresis; smoothing |
| `src/ai/mediapipe/summaries.ts`, `landmark-utils.ts` | Per-frame summaries: face tracks (matched frame to frame), primary face, hands near the face, upper body in frame, shoulder line, facing away |
| `src/ai/analysis/face-presence.ts` | Matches faces with YOLO people and screens: face of a person in the room / without a visible body / on a screen |
| `src/ai/analysis/liveness.ts` | Passive liveness per face from MediaPipe blendshapes: blink or facial movement |
| `src/ai/network-guard.ts` | Workers refuse requests to any other origin (MediaPipe's usage logging) |
| `src/ai/analysis/headphones.ts` | Headphone check (experimental): square crop around the candidate's head, framed like the training crops; result type |
| `src/ai/analysis/ear-check.ts` | Ear check: ear close-up (ROI) from the face landmarks, the guided steps (look, turn right, turn left), verdict |
| `src/ai/evidence/evidence-recorder.ts`, `ear-check-export.ts`, `src/utils/zip.ts` | Rolling 10 s of camera frames (memory only), the evidence around an ear check, and its zip download |
| `src/components/EarCheckDialog.tsx`, `EarCheckList.tsx` | The ear check pop-up, and the list of this session's checks with Download / Discard |
| `src/ai/scheduler/frame-scheduler.ts` | Per-task intervals; a task never overlaps itself; frames are skipped, never queued; error back-off |
| `src/hooks/useMonitoring.ts` | Runs every model task on the scheduler; results reach React at most once per animation frame |
| `src/hooks/` (others) | Camera (permissions, errors, release), backend health, YOLO and landmarker lifecycles |
| `src/config/monitoring-config.ts` | Model choice, thresholds, intervals, camera constraints |
| `src/pages/BenchmarkPage.tsx`, `LandmarkCheckPage.tsx` | Development tools (`#/benchmark`, `#/landmarks`, dev server only) |
| `src/ai/tracking/`, `event-engine/` | Next phases |

Key decisions:

- **Every model in its own Web Worker.** Preprocessing and inference never block the UI thread,
  models run in parallel, and each can be enabled, disabled or replaced independently ("models as
  independent services"). Measured: with all four running, the main thread keeps 56–60 fps with
  no task over 50 ms (docs/performance-testing.md).
- **Left/right from the candidate's point of view.** Frames are never mirrored before analysis
  (only the preview could be), so MediaPipe's handedness and the head-pose signs refer to the
  candidate's own left and right. Both were checked on real photos and their mirror images.
- **Execution provider by capability.** WebGPU if `navigator.gpu` has an adapter and the session
  can be created; otherwise WebAssembly. Only the matching ONNX Runtime build is downloaded
  (CPU 3.9 MB gzipped, WebGPU 7.3 MB).
- **Cross-origin isolation** (`COOP: same-origin`, `COEP: require-corp`) enables
  multi-threaded WebAssembly. **The production web server must send both headers**, or the CPU
  path runs single-threaded.
- **Same-origin only.** Models (ONNX and MediaPipe `.task`), ONNX Runtime and MediaPipe
  WebAssembly, and the API (`/api` via proxy) all come from the app's own origin; no CDNs, not
  even Google's model storage. The e2e test fails on any third-party request or any upload.
- **No third-party calls, enforced.** MediaPipe Tasks Vision posts usage logs (task type,
  timings; no images) to `https://odml.pa.googleapis.com/v1/log` every 60 s and when a task
  closes, and has no option to turn this off. The inference workers replace `fetch` with a
  same-origin-only version (`src/ai/network-guard.ts`), and the server sends
  `Content-Security-Policy: connect-src 'self' blob: data:`. **Production must send this header
  too.**

## Headphone check (experimental)

A custom model checks the candidate's head in **its own worker** (the same YOLO worker code), at
the input size it was trained at. It never looks at the whole frame. The default is
**`headphone-detection-v1v3`**: v1 (over-ear, trained at 416) and v3 (earbuds, 640) **fused into
one ONNX model** ([model card](../models/headphone-detection-v1v3/MODEL_CARD.md),
`models/scripts/fuse_headphone_models.py`). The 640 crop goes to v3 as it is and, resized to 416
inside the graph, to v1. Both box lists come out of one call, and a device counts if either part
finds it. Nothing was retrained, so it makes the same decision as running v1 and v3 separately on
99.8% of 2,488 held-out test crops. It runs in one worker instead of two.

**`headphone-detection-v5`** has two classes, headphones and earbuds, so the app can name the
device ("earbuds (0.74)").
- **"v1 + v5 in one model"** (`headphone-detection-v1v5`, fused like v1v3; earbuds count from
  0.2) is the recommended option to try.
- On the held-out test against v1 + v3, it finds more: worn headphones 93% vs 85%, real-world
  earbuds 61% vs 57%, and at webcam quality 85% vs 78% and 51% vs 46%.
- It has a few more false alarms on heads: 11% / 3% vs 7% / 3%.
- In the app it found everything v1 + v3 found.
- It becomes the default once confirmed on a live webcam
  ([model card](../models/headphone-detection-v1v5/MODEL_CARD.md)).

`headphone-detection-v4` (one model combining both;
[model card](../models/headphone-detection-v4/MODEL_CARD.md)) did as well on the test photos, but
**on a live webcam it missed what the pair found**, so it is optional, and the pair was fused
into one model instead.

The earlier models can be chosen in Detection settings:
- v1 (416), over-ear;
- v2 (416);
- v3 (640), earbuds;
- or two together as separate models (v1 + v3, v1 + v2), both on the same crop in parallel,
  found if either finds it (`mergeResults`).

Measured in the app's pipeline (browser test, face-based crop, threshold 0.35):

| Scene | v1 | v3 | v1 + v3 (two models) | **v1v3** (default, fused) | v4 |
| --- | --- | --- | --- | --- | --- |
| Over-ear headphones on the ears | ✅ 0.60 | ❌ | ✅ 0.60 | ✅ 0.64 | ✅ **0.77** |
| Over-ear headphones around the neck | ✅ 0.87 | ✅ 0.81 | ✅ 0.87 | ✅ 0.87 | ✅ 0.87 |
| Wired earbuds, 4 frontal test photos | 0 of 4 | 3 of 4 (0.50–0.77) | 3 of 4 (0.50–0.77) | 3 of 4 (0.50–0.77) | 3 of 4 (0.67–0.74) |
| Wired earphones, street photo with a crowd | ❌ | ❌ | ❌ | ❌ | ❌ |
| No headphones; phone in hand | no false alarm | no false alarm | no false alarm | no false alarm | no false alarm |

The earbud photos come from the held-out test split, so no model was trained on them. On the much
larger held-out set:
- **Real-world earphone photos (LVIS, 246):** v4 finds **58%**, v1 + v3 together 57%, v3 52% and
  v1 19%.
- **Earphone-free photos (LVIS, 60):** v4 raises false alarms on **12%**, against 27% for the pair.

Time per check on the GPU: v1v3 55–66 ms, because both networks run one after the other in one
worker; the pair 46 ms in two parallel workers; v4 34–56 ms. Checks run every 500 ms.

1. The face task stores the candidate's face box (MediaPipe, the primary face).
2. Every 500 ms the headphone task turns that face into a **square crop around the head**
   (`headCropRegion`). The face is grown into the whole head (hair, ears); the square is 2× the
   head size and centred a quarter-head lower, so the ears and neck are inside. This is exactly
   how the training crops were framed, and the crop is moved inside the frame, never padded.
3. `YoloDetector.detect(video, region)` makes the browser cut and scale only that region
   (`createImageBitmap` with a source rectangle). The worker letterboxes it to the model's input size (640×640 for v1v3), and the
   boxes come back in whole-frame pixels.
4. Results at score ≥ 0.35: "detected (score)" or "none found". With no face from the last
   second, the result is "not checked". Nothing is guessed.
5. A detection stays shown for **1.2 s** after the check that found it (`HeadphoneHold`, "seen
   0.5 s ago"), so one missed check does not make headphones flicker on and off. Head turns,
   motion blur and scores just under 0.35 cause such misses on a live webcam.

Why a crop: in a 640×480 frame, earbuds are a few pixels, and the model was trained on head
crops. Why the face, not the YOLO person box: the face box is tighter and updated every 150 ms.

Limits:
- Even together, the two models **miss some earbuds and thin wired earphones** (1 of 4 test
  photos, and the street photo), and both were trained on stock photos, not webcams. So "none
  found" means none *found*, never none *worn*.
- Your own webcam recordings (`headphone-detection-v5`) are the real fix. A 1280×720 camera would
  also give the head crop twice the detail.
- It needs the Face module and checks only the primary face (the candidate).
- Like every module here, it reports an observation for a reviewer, not a verdict.

## Ear check (guided)

A pop-up asks the candidate to look at the camera, then turn the head **right**, then **left**. It
opens by itself when monitoring starts (setting: "Ear check when monitoring starts"), and the
"Check ears" button runs it again. A side view shows an ear, and any earbud in it, far better than
a frontal view.

1. **Head angle:** the face task's smoothed yaw says when the head is turned far enough. Turning
   right (yaw ≤ −25°) shows the candidate's **left** ear; turning left (yaw ≥ +25°) shows the right
   ear. The position must be held for 250 ms. Each step times out after 12 s, and that ear is then
   "not seen".
2. **Ear close-up (ROI):** found from the face landmarks. The outline point at ear level (234
   right, 454 left) is pushed away from the nose tip by 0.2 of their distance and down by 0.05
   face heights, and the square is 1.0 face height across. A tighter 0.75 cut headphone cups in
   half, and the models (trained on head crops) then missed them.
3. **Both views:** for each ear, 3 frames are analysed by the headphone model, in the ear
   close-up **and** in the head crop of the same frame. The best score counts. When only the head
   view finds something (for example, headphones around the neck), the result says so: "device
   seen near the head, not in this close-up".
4. **Verdict:**
   - **device found** (red) if any view found one;
   - **ears clear** (green) only if both ears were seen and nothing was found;
   - otherwise **incomplete** (amber).

   It is shown in the pop-up and on the "Ear check" tile. Like everything here, it is an
   observation for a reviewer, not a verdict on the candidate.
5. **Evidence:** while the camera is on, a JPEG is taken every 500 ms and only the last 10 s are
   kept, in memory. When a check starts, every frame from 10 s before it is held. The frames up to
   10 s after it are added to the ear close-ups and `result.json` (verdict, views, scores, models,
   times). This is listed under "Ear checks" with **Download (.zip)** and **Discard**. Nothing is
   uploaded.

Measured with a fake camera that turns its head (`e2e/run-ear-check.mjs`):

| Scene | Result |
| --- | --- |
| Bare ears, head turned right and left (headphones hanging around the neck) | Close-ups centred on each ear, nothing in them; the head view finds the headphones (0.87 / 0.90): device found |
| Over-ear headphones on, head turned right | Front 0.87; left side 0.65 (head view): device found |
| Evidence zip | 20 frames before (10 s), the frames during the check, 20 frames after (10 s), the ear close-ups, `result.json` |

Limits:
- **Small faces:** when the face is small in the frame, the ear close-up has few pixels.
- **Profile faces:** MediaPipe loses the face beyond about 60° of turn.
- **Body check:** a face the body check rejects (no body in view) gives no head angle, so that
  ear is "not seen".
- **Earbuds:** they are still detected less reliably than headphones (see the model cards).

## Faces in photos and on screens

A face detector finds faces in photos and on phone screens as readily as real ones. Three
cheap checks, all on the outputs the page already has (no extra model), separate them. As with
everything here, they are observations for a reviewer, not verdicts.

1. **Body check** (`face-presence.ts`). Each YOLO person box can account for one face: its own
   head, the largest face inside it with **room for a body below it**. That means the box reaches
   at least 0.6 face heights below the chin (a real person's box reaches the shoulders, ≥ 0.8), or
   runs off the bottom of the frame. Any other face is **"without a visible body"**. Measured on
   `face-on-phone.jpg`: YOLO does not detect the phone, but puts a weak person box (0.42–0.53)
   around it that ends 0.37 face heights below the face on the screen. That box shows as "person?
   face only", and the people count stays at 1. A phone held in front of the chest cannot borrow
   the candidate's body, because the candidate's box already accounts for the candidate's own
   (larger) face.
2. **Screen check.** A face (or a person box) inside a detected cell phone, laptop or TV/monitor is
   "on a screen", unless a person box with a body below the face also holds it (someone sitting in
   front of a monitor). Phones, laptops and monitors are detected from score 0.3 / 0.4 / 0.4.
3. **Liveness** (`liveness.ts`). Per face track, from MediaPipe's blendshapes: a **blink**
   (eye-blink score going open → closed (≥ 0.5) → open (≤ 0.3) within 1 s), or **facial movement**
   (any mouth, brow or eye-widening score varying by ≥ 0.25 within 4 s). Shown as "checking…" for
   the first 20 s, then "confirmed" or "not confirmed" (no evidence in the last 20 s). People blink
   every few seconds on average, so 20 s without any blink or movement is unusual but not proof.

Faces without a body or on a screen are **reported, never hidden**: the faces tile counts only
people in the room and adds a note ("+1 without a visible body (photo or screen?)"). The overlay
draws such faces with a red dashed box.

Known limits:

- **Video replayed on a phone or monitor that YOLO does not detect**, showing a head and
  shoulders, passes the body check and blinks. Catching it needs a dedicated face anti-spoofing
  model (screen moiré, reflections, depth cues). That is a future step, best trained and
  evaluated on the same kind of data as the headphone model (phase 4).
- A **printed photo of a whole upper body** passes the body check. Liveness flags it.
- A **real person hidden behind something** (only the head visible) is also "without a visible
  body". This is why the wording is a question, and the face is still reported.
- Liveness is passive. A candidate who keeps perfectly still for 20 s shows "not confirmed".
  That state is a prompt to look, not an event (durations and events come with the event engine,
  phase 5).

## Backend (`backend/`)

NestJS 12 (ESM). Handles sessions, events and reports; **never receives video**.

| Path | Responsibility |
| --- | --- |
| `src/config/app.config.ts` | Validated env config (`DATABASE_URL`, `FRONTEND_ORIGIN`, …) |
| `src/database/schema.ts` | Tables from the spec: users, candidates, monitoring_sessions, monitoring_events, model_configurations |
| `src/database/database.ts` | PostgreSQL pool (`postgres://`) or embedded PGlite (`pglite://`, development and tests) |
| `drizzle/` | SQL migrations (generated with `npm run db:generate`, applied on startup or `npm run db:migrate`) |
| `src/health/` | `GET /api/health`: 200 when the database answers, 503 otherwise |
| `src/common/filters/` | Uniform JSON errors; no stack traces or SQL in responses |

Events have `review_status` (`pending` / `confirmed` / `dismissed`): the system produces
reviewable evidence, never verdicts. `confidence` is the model's score when one exists, null
otherwise.

## Privacy

- Video stays in the browser and is never uploaded. The e2e tests check this: zero non-GET
  requests and zero third-party hosts. The browser itself contacts no third party: MediaPipe's
  usage logging is blocked (see above).
- Frames are kept only in two cases, both in this browser's memory:
  - a rolling 10 s while the camera is on, discarded continuously;
  - the evidence around an ear check (10 s before to 10 s after, plus ear close-ups), until it is
    downloaded or discarded, or the page is closed.

  The consent notice says so.
- Consent is required before the camera starts; Stop Camera ends every track.
- Detections are signals for human review; single-frame detections are not events (persistence
  over time comes with the event engine).
