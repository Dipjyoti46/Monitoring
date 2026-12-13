# Context: what you need to know before touching M

These are facts found by reading M on 2026-12-10, plus what was learned building v8. Check a fact
against the code before relying on it: M may have changed since.

## 1. Rules (do not break these)

1. **Never show a finding to the student.** Students never see a verdict, score or box. This is how
   all of M's in-test findings work. Read the comment at the top of
   `Frontend/src/layer3/ai/laptopExamFlags.js` ("Nothing here is shown to the student") and in
   `Backend/models/proctoringReport.js` ("Nothing in here is a verdict").
2. **Never block or end a test** because of this feature. A failure, a timeout or a missing asset
   ends in "continue", recorded as `unavailable`.
3. **Do not modify** `Frontend/src/layer3/ai/model.js` or `Frontend/src/layer3/ai/yolo.js` (M's
   person and phone detector). The headphone model gets its own ONNX Runtime session in its own Web
   Worker.
4. **Never stop the laptop stream's tracks.** `laptopStream` (from
   `Frontend/src/context/CameraContext.jsx`) is shared with evidence capture, recording and WebRTC.
   Reuse the existing hidden `<video>`, and do not call `getUserMedia` again.
5. **No CDNs.** Every model, wasm and script is served from the app itself. Safe Exam Browser and
   restricted networks block CDNs silently. M already vendors `Frontend/public/mediapipe/face_detection/`
   for this reason.
6. **Crop from the full-resolution video** (1280×720), never from the 320×320 `grabFrameAI` canvas.
   Earbud detection depends on camera pixels.
7. **Do not invent thresholds.** Use headphones 0.35 and earbuds 0.25 from the model card. Change
   them only after the live test in PLAN 9.3 shows a need, and record why in `RESULTS.md`.
8. **No automatic brightness or darkness gate.** The demo deliberately has none: a brightness
   threshold would flag darker-skinned students more often. A lighting **tip** for everyone is fine.
9. **Ask before you:**
   - upgrade `onnxruntime-web`;
   - change any decision D1–D5 in `PLAN.md`;
   - touch the evidence VPS;
   - commit or push.

## 2. M at a glance

| Area | Fact | Where |
| --- | --- | --- |
| Stack | React 19 + Vite 7 (plain **JS/JSX**, no TypeScript), Tailwind, Redux; desktop app with **Tauri 2** (WebView2 on Windows), `csp: null` | `Frontend/package.json`, `Frontend/src-tauri/tauri.conf.json` |
| Backend | Express + socket.io + MongoDB (mongoose) + Redis | `Backend/index.js`, `Backend/websocket/proctoring.ws.js` (~3800 lines) |
| Tests | **none** (no vitest; backend `test` script is a stub) | add vitest to `Frontend` (PLAN 9.5) |
| ONNX Runtime | `onnxruntime-web` **1.23.2**, WASM, on the main thread. One session (`yolov8n@320`, int8) shared by all callers through `runExclusive`. `ort.env.wasm.wasmPaths = "/wasm/"` | `Frontend/src/layer3/ai/model.js`, `yolo.js` |
| ORT binaries | `vite-plugin-static-copy` copies `node_modules/onnxruntime-web/dist/*.wasm` and `*.mjs` to `/wasm/` | `Frontend/vite.config.js` |
| Dev headers | the dev server sends COOP/COEP (cross-origin isolated, so multi-threaded WASM); the packaged app does not (1 thread) | `Frontend/vite.config.js` |
| Laptop camera | opened at **1280×720** ideal with `resizeMode: 'none'` | `Frontend/src/pages/studentDashboard/Security.jsx` (`LAPTOP_TARGET_WIDTH`, `openLaptopCamera`) |
| Face model | `@mediapipe/face_detection` (BlazeFace short range) on the hidden video at 4 Hz. `latestFaces()` gives `{ t, faces: [{cx, cy, w, h}] }`, normalised and centred. It has **no head angle in degrees**: `headTurn` is a heuristic from eye and nose points | `Frontend/src/hooks/useFacePresenceSignals.js` (`createFacePresenceMonitor`) |
| FaceLandmarker | `@mediapipe/tasks-vision` 0.10.32 is a dependency; it is unused (only in a commented-out hand tracker that loads from a CDN, so don't copy that pattern) | `Frontend/src/layer3/signals/hand.js` |
| Proctoring methods | `room_center` (the default) and `desk_tripod`. Only room_center keeps a `ProctoringReport`; desk_tripod's evidence is files only | `Backend/utils/proctoringMethods.js` |
| Setup flow | `Security.jsx` phases. Desk: CALIB_A → LAPTOP → SCAN → CALIB_B. Room-centre: LAPTOP_ROOM → DOORS → ROOM_SCAN → LAPTOP → CALIB_B. Passing CALIB_B calls `stopAlignment()`, `startTest()` (emits `TEST_STARTED`), then `navigate(...)` after 1.5 s | `Security.jsx`, search `phase === PHASE.CALIB_B && (isRoomCenter` |
| room_center framing | the lid is tilted forward, so the face sits at the **top** of the picture, with body and floor below | `Frontend/src/layer3/ai/faceTop.js` |
| Exam page | `Test.jsx`. `hiddenLaptopRef` is the hidden `<video>` bound to `laptopStream`. One effect starts the face monitor and (room_center) `createLaptopExamFlags` | `Test.jsx`, search `createLaptopExamFlags({` |
| In-test findings, path 1 | `onFlag` → `reportLaptopFlag(kind, {eventId})` → socket `LAPTOP_FLAG` → Redis counter + `recordReportEvent` (a point in time) | `CameraContext.jsx` (`reportLaptopFlag`), `proctoring.ws.js` (`LAPTOP_FLAG`) |
| In-test findings, path 2 | `reportPersonEvent({id, state:'start'|'end', phase, signal, boxes})` → socket `PERSON_EVENT` → `recordReportEvent` and `closeReportEvent` (an event with a start and an end). **Model `DEVICE_EVENT` on this one** | `CameraContext.jsx`, `proctoring.ws.js` (`PERSON_EVENT`, `cleanBox`, `PERSON_BOX_ROLES`) |
| Photos | `submitEvidence({folder, filename, blob, category, source, ext, stage, escalationId, eventId})` saves locally, then the outbox uploads through a signed slot (`EVIDENCE_PREPARE`). The server allow-lists categories | `Frontend/src/layer3/snapshot/uploadEvidence.js`; `proctoring.ws.js` (`EVIDENCE_CATEGORIES`, `PER_FILE_SEQUENCE`, `laptopFlagSequence`) |
| Report model | events: `kind`, `stage` (setup/test), `phase`, `signal`, `startedAt`/`endedAt`, `elapsedSeconds`, `confidence`, `boxes[{role, cx, cy, w, h, score}]`, `evidence[]`. Box roles today: student, other, face | `Backend/models/proctoringReport.js` |
| Event ids | must match `/^[A-Za-z0-9_-]{1,64}$/` (`REPORT_EVENT_ID_RE`) | `Backend/utils/proctoringReport.js` |
| Reviewer | the checklist groups findings by kind, with a question per group; spot checks are optional. Labels for kinds, phases and folders live in `reviewShared.js` | `Frontend/src/pages/recruiterDashboard/Review/checklist.js`, `reviewShared.js` |
| Evidence VPS | a separate server stores the files; its code is **not** in M's repo. It builds the path from token claims | `.kiro/specs/direct-http-evidence-upload/` |
| Test tools | `EXAM_TEST_TOOLS_ENABLED` gates dev-only tools | `Frontend/src/utils/examTestTools.js` |

## 3. The model (v8)

Details are in [model/MODEL_CARD.md](model/MODEL_CARD.md).

- **Architecture:** YOLO26n, 2.5 M parameters, fine-tuned from v6.
- **Input:** `images` `[1,3,640,640]` float32 RGB in 0..1, letterboxed with grey 114.
  - It is trained on **square crops around one head**: twice the head size, centred a quarter of a
    head lower.
  - Feed it a head crop or an ear close-up, **never the whole frame**.
- **Output:** `output0` `[1,300,6]` = x1, y1, x2, y2 (letterboxed input pixels), score, class.
  - End-to-end: **no NMS**.
  - Class 0 = `headphones` (over-ear, on-ear, headsets); class 1 = `earbuds` (anything in the ear,
    wired or wireless).
- **Thresholds:** headphones 0.35, earbuds 0.25.
- **Strengths:**
  - headphones: about 84–90% found;
  - earbuds in normal photos: 78% (57% at webcam quality).
- **Weakness:** small earbuds. At about 10 camera px, a third (head crop) to under half (ear
  close-up) of them are found. Wired earphones seen from the front scored 0. More camera pixels on
  the ear help as much as retraining did: an earbud of 20 px instead of 10 px in the ear close-up
  gives 61% instead of 45%.
- **False alarms:** 6.2% of heads and ear crops, 3.5% of other scenes (per check).
- **Status:** experimental. It was **never confirmed live** on the developer's black wired earbuds,
  so the live test in PLAN 9.3 is required.
- **Licence:** AGPL-3.0 (Ultralytics YOLO26), the same as M's existing yolov8n.

## 4. Lessons from the demo app (already paid for: do not repeat these mistakes)

- **The ear crop size.** It is 1.0 face height. A tighter 0.75 crop cut headphone cups in half, and
  the model missed them. That is why each ear frame is also checked in the head crop.
- **Backlight.** A window behind the student made the face and ears dark; at 640×480 an earbud was
  about 10 px wide and no model saw it. Hence the 1280×720 crops and the lighting tip.
- **No head angle, no ear.** A face that isn't found gives no yaw, so that ear counts as "not seen".
  The check reports `incomplete`, never `clear`.
- **Preprocessing is where the bugs live.** M's own `yolo.js` comments say so, and the demo found
  the same. Run the parity check (`parity/`) before you trust any live result.
- **Warm up the session.** The first inference compiles kernels and is much slower; do one warm-up
  run at load.
- **One request in flight.** An ORT session cannot run twice at once. Skip a tick while busy; don't
  queue.
- **Live results outweigh test-set numbers.** Never call it "working" from tests alone. Record the
  live test in `RESULTS.md`.
