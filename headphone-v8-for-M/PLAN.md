# Plan: headphone and earbud detection (v8) in M

**Paths:**
- Paths starting with `Frontend/`, `Backend/` or `.kiro/` are relative to the **M repo root**.
- Paths without those prefixes (`assets/`, `reference-src/`, `parity/`, `model/`) are inside this
  handoff folder, which sits at the M repo root.
- Line numbers are from 2026-12-10 and may have moved. Each one comes with a text to search for.

**Goal.** M's laptop camera finds earbuds and headphones in two places:

1. a guided **ear check** at the end of setup, where the student turns their head to each side;
2. a light **in-test watch** on the student's head.

A detection goes into the proctoring report with photos, for the recruiter to judge. The student is
never shown a verdict, and a detection never ends or blocks a test.

**Not in scope:** the phone camera, desk_tripod report events, and training a new model (see 14).

---

## 1. Decisions (taken by the user's developer; do not change them without asking)

| # | Question | Decision |
| --- | --- | --- |
| D1 | Where does the ear check go? | **The last setup step, after CALIB_B and before `startTest()`.** The student is at the desk, and the check is outside the exam timer. Both setup flows run it. |
| D2 | What does the student see? | Before the check, **everyone** sees the same reminder: "Remove earbuds and headphones now". After it, a neutral "Ear check complete", with no verdict, score or box. The test is never blocked. |
| D3 | Which flows? | **The ear check runs in both flows.** Report events and the in-test watch run in **room_center only**, because only room_center keeps a proctoring report. In desk_tripod, the ear-check photos are still uploaded as files. |
| D4 | Are photos uploaded? | **Yes**, through M's existing evidence outbox (`submitEvidence`), as M already does for `multiple_person` and `looking_away`. |
| D5 | Can it be switched off? | **Yes**, with one constant, `HEADPHONES_ENABLED`. A per-contest setting comes later. |

---

## 2. What v8 can and cannot do, and what that means for the design

The numbers come from [model/MODEL_CARD.md](model/MODEL_CARD.md). Detections are counted only when
the box is on the device.

| Fact | Consequence |
| --- | --- |
| Real-world earbuds 78%, at webcam quality 57%. Headphones at webcam quality 84%. | Headphones are caught reliably. Earbuds are caught about half the time. |
| Small earbuds (about 10 camera px): 14% at head-crop size. In the size test, 33% at head-crop size and 45% in the ear close-up. | **The ear close-up during the ear check is the main earbud detector.** The in-test front view mostly catches headphones. |
| Wired earphones seen from the front scored 0 in the developer's own photos. | Same as above: earbuds need a turned head. |
| Ear close-up at 20 camera px (1280×720): 61%, against 45% at 10 px. | **Always crop from the full-resolution video.** M opens the laptop camera at 1280×720. Never crop from M's 320×320 `grabFrameAI` canvas. |
| False alarms: 6.2% on heads, 3.5% on other objects (per check). | Report only after 2 of 3 checks agree, word findings as "may have been", and leave the decision to the reviewer. |
| v8 was never confirmed live on the developer's black wired earbuds. | The live test (9.3) is required. Record its results in [RESULTS.md](RESULTS.md). |

The **reviewer's own eyes** are the safety net for misses. That is why every ear-check close-up is
uploaded, even when nothing is found.

---

## 3. Architecture

```
                      ┌──────────── M Frontend (Tauri / WebView2) ─────────────┐
 laptopStream 1280x720│                                                        │
   ├─ hidden <video> ─┼─► face_detection (existing, 4 Hz) ─► latestFaces()     │
   │                  │                                         │              │
   │                  │   SETUP: EarCheckStep (new)             │ TEST: headphoneWatch (new)
   │                  │    FaceLandmarker (new, check only)     │  every 3 s: largest fresh face
   │                  │    yaw + ear landmarks                  │  head crop (full res)
   │                  │    ear close-up + head crop             │  2-of-3 → event start/end
   │                  │            │                            │        │
   │                  │            └──────► headphoneDetector ◄─┘        │
   │                  │                     (new Web Worker, own ORT session, v8 640)
   │                  │                                                  │
   │                  │   EAR_CHECK / DEVICE_EVENT (socket)   submitEvidence (outbox)
   └──────────────────┼──────────────┬──────────────────────────────┬────┘
                      │              ▼                              ▼
                      │  Backend proctoring.ws.js          evidence VPS
                      │  → ProctoringReport.events         ear_check/, audio_device/
                      │              ▼
                      │  Recruiter review: checklist item "Earbuds or headphones…"
```

**Rule:** the headphone model gets its **own** ONNX Runtime session in its own worker. Do not touch
`Frontend/src/layer3/ai/model.js` or `Frontend/src/layer3/ai/yolo.js`:

- they hold one shared yolov8n@320 session with one lock;
- they decode the YOLOv8 output `[1,84,N]`, while v8 outputs YOLO26 end-to-end `[1,300,6]`;
- sharing the lock would slow down the person check.

---

## 4. Work package 1: model file and config

- Copy [assets/models/headphones-v8-640-fp32.onnx](assets/models/headphones-v8-640-fp32.onnx) to
  `Frontend/public/models/headphones-v8-640-fp32.onnx`.
  - Size: 9,865,096 bytes.
  - SHA-256: `14d310f056e66b0fe2289c99559c9b0e657504f423ab910ffd470ab6ac7920f7` (see
    [assets/SHA256SUMS.txt](assets/SHA256SUMS.txt)).
  - M already commits `Frontend/public/models/yolov8n.onnx`, and Tauri bundles `public/`.
- New file `Frontend/src/layer3/headphones/headphoneConfig.js`:

```js
export const HEADPHONES_ENABLED = true;

export const HEADPHONE_MODEL = {
  id: 'headphone-detection-v8',
  url: '/models/headphones-v8-640-fp32.onnx',
  sha256: '14d310f056e66b0fe2289c99559c9b0e657504f423ab910ffd470ab6ac7920f7',
  inputSize: 640,
  classes: ['headphones', 'earbuds'],          // class 0, class 1
  decode: {
    minScore: 0.35,                            // headphones (model card)
    classMinScores: { earbuds: 0.25 },         // the model card's sweep found no better value
    includeLabels: ['headphones', 'earbuds'],
  },
  executionProvider: 'auto',                   // WebGPU, else WASM (see WP2)
};

export const HEADPHONE_WATCH = {               // in-test
  intervalMs: 3000,
  faceMaxAgeMs: 1000,
  confirmHits: 2, confirmWindow: 3,            // 2 of the last 3 checks open an event
  clearChecks: 5,                              // 5 clean checks in a row close it (~15 s)
  maxEventsPerTest: 20,
};
```

**Done when:** `/models/headphones-v8-640-fp32.onnx` is served by `npm run dev` and is present in the
`tauri build` output.

---

## 5. Work package 2: the detector, a port of the demo's TypeScript to plain JS

M is plain JS/JSX, so each file is ported by removing the types. The logic stays as it is: the demo
checked it against Ultralytics. See [reference-src/README.md](reference-src/README.md) for the
file-by-file map.

| New file in `Frontend/src/layer3/headphones/` | Ported from | What it holds |
| --- | --- | --- |
| `letterbox.js` | [reference-src/yolo/letterbox.ts](reference-src/yolo/letterbox.ts) | `computeLetterbox`, `rgbaToNchw`, grey padding 114 |
| `decode.js` | [reference-src/yolo/decode.ts](reference-src/yolo/decode.ts) | `decodeEnd2End` for `[1,300,6]`, `iou` |
| `headphones.worker.js` | [reference-src/yolo/yolo.worker.ts](reference-src/yolo/yolo.worker.ts) | ORT session, SHA-256 check, warm-up, `detect` |
| `headphoneDetector.js` | [reference-src/yolo/yolo-detector.ts](reference-src/yolo/yolo-detector.ts) | Main-thread client of the worker |
| `headCrop.js` | [reference-src/analysis/headphones.ts](reference-src/analysis/headphones.ts) + [reference-src/mediapipe/landmark-utils.ts](reference-src/mediapipe/landmark-utils.ts) | `headCropRegion`, `HeadphoneHold`, `landmarkBox`, and an adapter for M's face box |

**Worker**
- Load `onnxruntime-web/wasm`. With `'auto'`, first try a dynamic `import('onnxruntime-web/webgpu')`
  and fall back to WASM if the session fails, as the reference worker does.
  - The model is fp32, so WebGPU works with it. M's yolov8n is int8, which is why M itself is
    WASM-only.
- Set `ort.env.wasm.wasmPaths = '/wasm/'`. `Frontend/vite.config.js` copies the ORT binaries there;
  without this the packaged app cannot find them.
- Threads: `crossOriginIsolated ? 2 : 1`, at most 2, to leave CPU to M's person check (which uses 4).
  The packaged Tauri app is not cross-origin isolated, so it gets 1.
- Fetch the model, check its SHA-256 (`crypto.subtle.digest`), create the session, then do one
  warm-up run.
- Messages:
  - `init` gets back `ready {provider, loadMs}`;
  - `detect {bitmap, letterbox, frame}` gets back `detections {detections, timings}`;
  - errors come back as `error {message}`.

**Client (`headphoneDetector.js`)**
- `const det = await createHeadphoneDetector(HEADPHONE_MODEL)`.
- `await det.detect(video, region)`:
  - crops with `createImageBitmap(video, x, y, side, side)`, at **full resolution**;
  - transfers the bitmap to the worker;
  - returns `{ detections, best, kind, timings }`, with boxes in frame pixels and the highest score
    first.
  - It returns `null` while a detection is still running (one request at a time, no queue).
- `det.dispose()` ends the worker.
- Each page creates its own detector: Security for the ear check, Test for the watch.

**Adapter for M's face box.** M's `latestFaces()` (`Frontend/src/hooks/useFacePresenceSignals.js`)
gives `{cx, cy, w, h}`, normalised and centred. `headCropRegion` expects `{x, y, width, height}`
with a top-left origin. Its head expansion was tuned on a box around the 478 FaceLandmarker points:
- +15% sideways, +35% up, +5% down;
- a crop side twice the head, centred a quarter of a head lower.

M's BlazeFace box is a little different. So the adapter has one scale constant,
`FACE_DETECTION_TO_LANDMARK_BOX`, set in 9.2.

**Done when:**
- ORT 1.23.2 loads the model (risk R3);
- the parity check (9.1) passes;
- the dev overlay (9.6) shows a head crop and a score.

---

## 6. Work package 3: FaceLandmarker, used only during the ear check

M's in-test face model (`@mediapipe/face_detection`) gives no head angle in degrees. Its two ear
points are unreliable when the head is turned. The ear check needs both, so it uses FaceLandmarker
for its ~20 s and then closes it.

- `@mediapipe/tasks-vision` (0.10.32) is **already** in `Frontend/package.json`. Today only the
  commented-out `Frontend/src/layer3/signals/hand.js` uses it.
- `Frontend/vite.config.js`: add a `viteStaticCopy` target
  `node_modules/@mediapipe/tasks-vision/wasm/*` to `mediapipe/tasks-vision/`.
  - This serves the files locally, never from jsdelivr: behind Safe Exam Browser, a CDN fetch fails
    silently. That is the same reason M already vendors `Frontend/public/mediapipe/face_detection/`.
- Copy [assets/mediapipe/face_landmarker/face_landmarker.task](assets/mediapipe/face_landmarker/face_landmarker.task)
  (3,758,596 bytes) to `Frontend/public/mediapipe/face_landmarker/face_landmarker.task`.
- New file `Frontend/src/layer3/headphones/faceLandmarks.js`:
  - `FilesetResolver.forVisionTasks('/mediapipe/tasks-vision')`;
  - `FaceLandmarker.createFromOptions(fileset, { runningMode: 'VIDEO', numFaces: 2,
    outputFacialTransformationMatrixes: true, baseOptions: { modelAssetPath: '/mediapipe/face_landmarker/face_landmarker.task', delegate: 'GPU' } })`,
    retried with `'CPU'` if that fails (as in [reference-src/mediapipe/landmarker.worker.ts](reference-src/mediapipe/landmarker.worker.ts));
  - `detect(video, t)` takes the largest face and returns
    `{ at, landmarks: Float32Array(478*3), box: landmarkBox(...), yaw }`;
  - `close()`.
  - It runs on the main thread at 10 Hz. Move it to a worker only if the step stutters.
- New file `Frontend/src/layer3/headphones/headPose.js`, ported from
  [reference-src/mediapipe/head-pose.ts](reference-src/mediapipe/head-pose.ts): `headPoseFromMatrix`
  and `HeadPoseSmoother(0.5)`.
  - Signs were calibrated on real photos: **yaw > 0 means the head is turned to the student's
    LEFT.**

**Done when:** turning the head shows a yaw from -40° to +40° with the right signs. A FaceLandmarker
that fails to load must be reported within 10 s (risk R7).

---

## 7. Work package 4: the ear check as the last setup step

### 7.1 Logic: `Frontend/src/layer3/headphones/earCheck.js`
Port [reference-src/analysis/ear-check.ts](reference-src/analysis/ear-check.ts) unchanged:
- `earRegion` uses landmarks 234 and 454, pushed outward by 0.2 and down by 0.05 of the face
  height, with a 1.0 face-height square.
  - A tighter 0.75 square was tried and cut headphone cups in half, so the models missed them.
- `EarCheckFlow` runs the steps look → turn right → turn left. Settings: front ≤ 15°, turned ≥ 25°,
  held 250 ms, 3 frames per ear 150 ms apart, 12 s per step before the step is skipped.
- `summarizeEarCheck` gives `device-found`, `clear` or `incomplete`.

### 7.2 UI: `Frontend/src/pages/studentDashboard/EarCheckStep.jsx`
Adapt [reference-src/components/EarCheckDialog.tsx](reference-src/components/EarCheckDialog.tsx) as a
setup panel styled with Tailwind, not a modal.

**Drop from the reference:**
- the evidence recorder (frames 10 s before and after);
- the zip export;
- the verdict text, scores and boxes on screen.

**Keep:** the step flow, the `prompt()` texts and the capture logic.

1. **Intro**, the same for everyone:
   - "Remove earbuds and headphones now. Next you'll turn your head to each side so the camera can
     see your ears."
   - Lighting tip: "Face a light; avoid a bright window behind you."
   - A **Start** button.
2. **Steps**, with a live prompt (for example "Turn further to your right (12° of 25°)") and a
   mirrored preview.
3. **Each capture**, all cut from the same full-resolution frame:
   - the front: one head crop;
   - each ear: the ear close-up **and** the head crop (the models were trained on head crops);
   - the best score per view counts.
4. **If an ear was not seen** (its step timed out), offer **one** retry: "We couldn't see your left
   ear. Try again." After that, continue whatever happens.
5. **End:** "Ear check complete" and **Continue**. A bug or a load failure also continues: it is
   recorded as `unavailable`. **Never block the test.**

### 7.3 Changes in `Frontend/src/pages/studentDashboard/Security.jsx`
- Add `EAR_CHECK: 'EAR_CHECK'` to `const PHASE = {` (about line 426).
- Find the CALIB_B proceed handler (about line 2258; search for
  `phase === PHASE.CALIB_B && (isRoomCenter ? roomReadyForTest : poseDrift?.ok)`). When CALIB_B
  passes:
  - keep `stopAlignment()`;
  - then **`setPhase(PHASE.EAR_CHECK)`** instead of starting the test.
- Move the rest of that handler (`startTest()` and the delayed `navigate(...)`) into a function
  `proceedToTest()`. `EarCheckStep`'s `onDone` calls it, as does the bypass when
  `!HEADPHONES_ENABLED`.
- room_center: the comment there says the laptop's person watch "runs to this click". It must now
  run until `proceedToTest()`. Check where `Frontend/src/hooks/useRoomCenterSetup.js` stops it.
- Render `<EarCheckStep videoRef={…laptop video…} onDone={proceedToTest} />` when
  `phase === PHASE.EAR_CHECK`. It uses the same `laptopStream`.
  - Do not open a new camera. **Never stop the stream's tracks**: the stream is shared with
    recording and WebRTC.

### 7.4 What is sent
- **Photos**, through `submitEvidence` from `Frontend/src/layer3/snapshot/uploadEvidence.js`:
  - fields: `ext: 'jpg'`, `source: 'face'`, `stage: 3`, `escalationId: 0`,
    `eventId: <the ear-check id>`, folder and category `ear_check`;
  - **every** ear close-up (3 per ear), JPEG quality 0.9, uploaded even when nothing was found;
  - one full frame per view (front, left, right).
- **Socket event**: one `EAR_CHECK` per attempt (contract in 10.1). It is sent through a new
  `reportEarCheck()` in `Frontend/src/context/CameraContext.jsx`, next to `reportPersonEvent`
  (about line 459), and exported from the context in the same way.

**Done when:** the full flow works in `tauri dev`. Afterwards the report holds an `ear_check` event,
and the evidence folder holds the close-ups.

---

## 8. Work package 5: the in-test watch (mainly headphones)

New file `Frontend/src/layer3/headphones/headphoneWatch.js`:

```js
createHeadphoneWatch({ videoRef, getFaces, detector, onEvent, onStill }) → { start, stop }
```

- **Each check**, every `HEADPHONE_WATCH.intervalMs` (3 s):
  1. take the largest face from `getFaces()` that is at most 1 s old; with no face, skip this check;
  2. compute `headCropRegion(adapter(face), frame)` on the full-resolution video;
  3. run `detector.detect(video, region)`; if it returns `null` (busy), skip this check.
- **State machine**, written as pure code so it can be unit-tested:
  - *Idle → Open*: a hit in at least 2 of the last 3 checks.
    - Generate an id: `'hp' + Date.now().toString(36) + random`. It must match
      `/^[A-Za-z0-9_-]{1,64}$/`.
    - Call `onEvent({ id, state:'start', phase:'TEST', label, score, box })`, with the box in
      fractions of the frame.
    - Call `onStill` twice: a **full frame** (the reviewer draws the box from the report) and the
      **head crop** (a 10 px earbud is invisible in a full frame).
  - *Open*: keep the highest score and label seen.
  - *Open → Idle*: 5 clean checks in a row. Call `onEvent({ id, state:'end' })`.
  - At most 20 events per test. `stop()` closes an open event.
- Nothing is shown to the student.

**Wiring in `Frontend/src/pages/studentDashboard/Test.jsx`**, in the face-monitoring effect (about
line 394; search for `createLaptopExamFlags({`), next to `createLaptopExamFlags`, and only when
`getProctoringMethod() === "room_center" && HEADPHONES_ENABLED`:
- create `createHeadphoneDetector()`, then
  `createHeadphoneWatch({ videoRef: hiddenLaptopRef, getFaces: () => faceMonitor?.latestFaces?.() ?? null, … })`;
- `onEvent` calls `reportDeviceEvent(event)`, a new function in `CameraContext.jsx` that emits
  `DEVICE_EVENT` (modelled on `reportPersonEvent`);
- `onStill` calls `submitEvidence({ folder:'audio_device', filename:`audio_device_${Date.now()}.jpg`, blob, category:'audio_device', source:'face', ext:'jpg', stage:3, escalationId:0, eventId })`;
- in the effect cleanup: `watch.stop()`, then `detector.dispose()`.

**Done when:**
- putting on headphones during a test opens an event within about 6–9 s;
- taking them off closes it about 15 s later;
- M's person-check timings change by no more than 10% (9.4).

---

## 9. Work package 6: tests and verification

### 9.1 Parity check (the port gives the reference results)
- [parity/](parity/) holds 10 head crops and [parity/expected.json](parity/expected.json), made by
  [parity/make_expected.py](parity/make_expected.py) with the browser pipeline in Python.
- Build a dev-only page (`import.meta.env.DEV`) that runs the M port on each image, using the whole
  image as the region, and compares the results with `expected.json`. Details are in
  [parity/README.md](parity/README.md).
- **Pass:** the same `found` decision and the same best label for all 10. Best box within 2 px,
  best score within 0.02.
- `earbuds_1.jpg` is a **known v8 miss**: the port must find nothing there too.

### 9.2 Crop calibration (M's face box against the landmark box)
- During the ear check both face models run. Take 20 frames at several distances and compare
  `headCropRegion` from the BlazeFace box with the one from the FaceLandmarker box.
- Set `FACE_DETECTION_TO_LANDMARK_BOX` so the crop sides agree within 10% and the centres within 5%
  of the side.
- Save both crops for a visual check: ears and neck must be inside.
- Record the result in [RESULTS.md](RESULTS.md).

### 9.3 Live functional test (required)
The developer runs this on their laptop: the packaged app, 1280×720, room_center. Each case is done
5 times: once in the ear check, once for 2 minutes of the test.

| Case | Expected | Pass bar |
| --- | --- | --- |
| Over-ear headphones | found in both | ≥ 4 / 5 each |
| Headphones around the neck | found (the reviewer decides if it matters) | record only |
| White wireless earbuds | found in the ear check, maybe not in the test | record only |
| Black wired earbuds | the hardest case; also try with a window behind | record only; the photos must show the earbud to a person |
| Nothing worn (also try earrings, glasses, long hair, a hood) | nothing found | 0 in-test events in a **30-minute** session; ≤ 1 false `device-found` in 10 ear checks |

If the false-alarm bar fails, raise `classMinScores.earbuds` to 0.30 (as in the model card's sweep)
or `confirmHits` to 3, then repeat. Record everything in [RESULTS.md](RESULTS.md).

### 9.4 Performance (packaged app, during a test)
- Measure model load time, inference median and p95, the provider used (WebGPU or WASM), and the
  main thread's long tasks.
  - Reference: the demo measured 84–100 ms on 4 CPU threads and 23–29 ms on WebGPU; 1 thread will be
    slower.
- **Pass:**
  - the watch adds no long task over 50 ms to the main thread;
  - M's person-check look time changes by at most 10%.
- If not, set `intervalMs` to 5000 or prefer WebGPU.

### 9.5 Unit tests
- M has no test runner. Add `vitest` to `Frontend` devDependencies and a `"test": "vitest run"`
  script.
- Port these specs, which cover pure functions:
  - [yolo.spec.ts](reference-src/yolo/yolo.spec.ts) (decode, letterbox);
  - [headphones.spec.ts](reference-src/analysis/headphones.spec.ts);
  - [ear-check.spec.ts](reference-src/analysis/ear-check.spec.ts);
  - [head-pose.spec.ts](reference-src/mediapipe/head-pose.spec.ts) (real matrices);
  - [landmark-utils.spec.ts](reference-src/mediapipe/landmark-utils.spec.ts) (only `landmarkBox`).
- New tests:
  - the `headphoneWatch` state machine (2 of 3, closing after 5 clean checks, the cap, `stop()`
    closing an event);
  - the face-box adapter.
- On Windows, run vitest from PowerShell: under Git Bash it failed in the demo with
  "reading 'config'".

### 9.6 Dev overlay
- Shown only with `EXAM_TEST_TOOLS_ENABLED` (`Frontend/src/utils/examTestTools.js`) or
  `import.meta.env.DEV`.
- Shows the crop with boxes, the score and label, the provider and the inference time.
- It must not be in a production build: check the `tauri build` output.

---

## 10. Work package 7: backend and data contracts

### 10.1 Socket events (laptop to server)

```js
// In-test, start / end (modelled on PERSON_EVENT)
DEVICE_EVENT { id: 'hp…', state: 'start', phase: 'TEST',
               label: 'earbuds' | 'headphones', score: 0..1,
               box: { cx, cy, w, h } }               // fractions of the laptop frame
DEVICE_EVENT { id: 'hp…', state: 'end' }

// Setup, one per attempt
EAR_CHECK    { id: 'ec…', attempt: 1 | 2,
               verdict: 'device_found' | 'clear' | 'incomplete' | 'unavailable',
               views: { front: 0.62 | null | 'not-seen', left: …, right: … },
               label: 'earbuds' | 'headphones' | undefined,
               model: 'headphone-detection-v8' }
```

### 10.2 `Backend/websocket/proctoring.ws.js`
- `EVIDENCE_CATEGORIES` (about line 2087; search `const EVIDENCE_CATEGORIES`): add `"ear_check"`
  and `"audio_device"`.
- `PER_FILE_SEQUENCE` (about line 2110): add the same two. Without them, files share one name, and
  the VPS silently drops them as duplicates (see the comment there).
- The sequence branch (about line 2458; search
  `category === "multiple_person" || category === "looking_away"`): add `ear_check` and
  `audio_device`, which use `laptopFlagSequence(category)`.
- Ear-check files are made **before** `TEST_STARTED`. Check what `elapsedSecondsAt` and the
  filename give before the test clock starts. If needed, name them like the setup laptop shots
  (`source === "laptop_cam"`).
- `PERSON_BOX_ROLES` (used by `cleanBox`, about line 3562): add `'device'`.
- New handler **`DEVICE_EVENT`**, a copy of `PERSON_EVENT` (about line 3569):
  - checks: `role === "laptop"`, `isRoomCenter`, the id matches `REPORT_EVENT_ID_RE`, at most 1 per
    second, at most 20 per session;
  - the label must be one of the two classes; the score is clamped to 0..1;
  - `start` → `recordReportEvent(reportSession, { eventId, kind:'audio_device', stage:'test', phase:'TEST', signal: label, confidence: score, boxes:[{role:'device',…}], elapsedSeconds })`;
  - `end` → `closeReportEvent(sessionId, id, new Date())`;
  - Redis counter `test_audio_device`, like `test_multiple_persons`.
- New handler **`EAR_CHECK`**:
  - checks: role laptop, `isRoomCenter`, at most 3 per session;
  - `recordReportEvent(reportSession, { eventId, kind:'ear_check', stage:'setup', phase:'EAR_CHECK', signal: verdict, confidence: <best score or omitted>, earCheck:{…} })`.

### 10.3 `Backend/models/proctoringReport.js`
- `boxSchema.role` enum: add `'device'`.
- `eventSchema`: add
  `earCheck: { verdict: String, attempt: Number, front: Schema.Types.Mixed, left: Schema.Types.Mixed, right: Schema.Types.Mixed, label: String, model: String }`.
- Add `ear_check` and `audio_device` to the kind comment.
- If `Backend/utils/proctoringReport.js` (`recordReportEvent`) whitelists fields, add `earCheck`
  there too.

### 10.4 Evidence VPS (its code is not in M's repo)
- It must accept the new folders `ear_check/` and `audio_device/` from the token's category.
- Check `.kiro/specs/direct-http-evidence-upload/design.md`. **Ask the developer** if a server-side
  allow-list exists.

**Done when:** a test session produces both event kinds in Mongo, and the files land under
`<contest>/<student>/ear_check/` and `…/audio_device/`.

---

## 11. Work package 8: the reviewer's view

- `Frontend/src/pages/recruiterDashboard/Review/checklist.js`, `GROUPS`: add an item right after the
  phone item, since the list runs from most serious to least.

```js
{
  id: 'audio_device', kinds: ['audio_device'], stage: 'test', files: ['audio_device'],
  title: 'Earbuds or headphones may have been worn',
  question: 'Is the student wearing earbuds or headphones?',
  hint: 'Look at the close-up of the head. Earrings, hair, a hand at the ear or a hood can be false alarms. The detector misses many small earbuds, so a missing finding does not mean no earbuds — the ear-check photos show both ears.',
  answers: YES_NO('Yes, a device is worn'),
},
```

- `ear_check` with verdict `device_found` also goes under `audio_device`, as a "during setup"
  sighting.
- `ear_check` with verdict `clear`, `incomplete` or `unavailable` becomes an **optional spot check**,
  "Ear-check photos", like the room sweep and the door photos. It does not count towards "done".
- `Frontend/src/pages/recruiterDashboard/Review/reviewShared.js`: add labels for:
  - the kinds (the lists around lines 106, 119, 129, 227): `audio_device` "Earbuds or headphones
    (laptop)", `ear_check` "Ear check";
  - the phase: `EAR_CHECK` "Ear check" (in `PHASE_LABEL`);
  - the folders (around lines 240 and 252): `audio_device` "Earbuds or headphones (test stills)",
    `ear_check` "Ear-check photos".
- Wherever the review page draws report boxes on a still, draw the `device` role in its own colour.

---

## 12. Order and milestones

| Milestone | Work packages | Result you can see |
| --- | --- | --- |
| **M1: detector runs in M** | WP1, WP2, 9.1, 9.6 | The parity page passes; the dev overlay shows v8 scores on a live head in `tauri dev` |
| **M2: ear check end to end** | WP3, WP4, WP7 (ear-check parts), WP8 (spot check) | Setup ends with the ear check; the review page shows the close-ups |
| **M3: in-test watch** | WP5, WP7 (`DEVICE_EVENT`), WP8 (item) | Headphones put on during a test appear as a timed finding |
| **M4: verified, then switched on** | 9.2–9.5 | [RESULTS.md](RESULTS.md) filled in; `HEADPHONES_ENABLED` stays on |

---

## 13. Risks

| # | Risk | What to do |
| --- | --- | --- |
| R1 | Small or dark earbuds are missed. | Close-ups from the full 1280×720 frame; every close-up uploaded; the wording "may have been"; never an automatic fail. |
| R2 | False alarms: 6.2% of heads per check. | 2 of 3 to open an event; the reviewer confirms; never shown to the student; thresholds tuned in 9.3. |
| R3 | ORT 1.23.2 (M) cannot run the YOLO26 graph (opset 17, tested on 1.31.1/1.32). | Test it first in M1. If it fails, **stop and ask** before upgrading M's onnxruntime-web: M's int8 yolov8n person check must be re-tested after an upgrade. |
| R4 | CPU contention with the person check. | Own worker, ≤ 2 threads, 3 s interval, WebGPU when available; measured in 9.4. |
| R5 | The BlazeFace box differs from the landmark box. | The calibration constant in 9.2. |
| R6 | The room_center lid is tilted forward, so the face sits at the top of the picture. | `headCropRegion` moves the crop inside the frame; check the ears are inside in 9.2. |
| R7 | FaceLandmarker assets fail to load behind SEB or offline. | Vendored through static copy; a 10 s watchdog, then `unavailable` and continue. |
| R8 | Licence: YOLO26 is AGPL-3.0 (Ultralytics). | Same as M's existing yolov8n, so nothing new. |
| R9 | Students are not told about ear photos. | If M has a notice of what is recorded, add "photos of your ears during the ear check". |

---

## 14. Later (not in this plan)

- **Opportunistic ear close-ups during the test.** When `looking_away` fires, the head is turned and
  an ear faces the camera, so the watch takes one ear close-up then.
- **desk_tripod report events.** For now, desk_tripod gets the files only.
- **A per-contest switch** in place of `HEADPHONES_ENABLED`.
- **v9:** fine-tune on real ear-check close-ups collected in M (with consent). This happens in the
  training repo, not in M.
- **fp16 export** (5 MB) to make the bundle smaller, if parity holds.
