# Tasks

Work through these in order and tick each box when its "done when" holds. Add a short note under a
task when something differed from the plan: a moved line, a changed name, a decision the developer
made. The next session (yours or another agent's) reads this file first to see where things stand.

Section numbers (§) refer to [PLAN.md](PLAN.md).

**Status:** not started

---

## M1: the detector runs in M

- [ ] **T1.1 Assets.**
  - Copy `assets/models/headphones-v8-640-fp32.onnx` to `Frontend/public/models/`.
  - Check its SHA-256 against `assets/SHA256SUMS.txt`.
  - *Done when:* `/models/headphones-v8-640-fp32.onnx` loads in `npm run dev`. (§4)
- [ ] **T1.2 Config.** Create `Frontend/src/layer3/headphones/headphoneConfig.js` as in §4.
- [ ] **T1.3 Port the pure code.** Port `letterbox.js`, `decode.js` and `headCrop.js` (with
  `headCropRegion`, `HeadphoneHold`, `landmarkBox`, and the face-box adapter with
  `FACE_DETECTION_TO_LANDMARK_BOX = 1` for now). (§5, [reference-src/README.md](reference-src/README.md))
- [ ] **T1.4 Worker and client.**
  - Write `headphones.worker.js` and `headphoneDetector.js`: WebGPU → WASM fallback,
    `wasmPaths '/wasm/'`, at most 2 threads, SHA-256 check, warm-up, one request in flight.
  - *Done when:* the console logs the provider and load time. (§5)
- [ ] **T1.5 ORT version check.**
  - Confirm `onnxruntime-web` 1.23.2 creates the session and runs the model.
  - **If it fails: stop and ask the developer** (risk R3).
- [ ] **T1.6 Unit tests.**
  - Add vitest to `Frontend` and port `yolo.spec.ts` and the `headCropRegion`/`HeadphoneHold` cases
    of `headphones.spec.ts`.
  - *Done when:* `npm test` passes. On Windows, run it from PowerShell. (§9.5)
- [ ] **T1.7 Parity page.**
  - Build the dev-only parity page following [parity/README.md](parity/README.md).
  - *Done when:* 10 of 10 images PASS. Record the result in [RESULTS.md](RESULTS.md). (§9.1)
- [ ] **T1.8 Dev overlay.**
  - Behind `import.meta.env.DEV || EXAM_TEST_TOOLS_ENABLED`, show the live head crop, boxes, score,
    provider and ms.
  - *Done when:* the developer sees v8 scores on their own head in `tauri dev`. (§9.6)

## M2: the ear check end to end

- [ ] **T2.1 Vendor FaceLandmarker.**
  - Add the static copy of `@mediapipe/tasks-vision/wasm` to `/mediapipe/tasks-vision/`.
  - Copy `assets/mediapipe/face_landmarker/face_landmarker.task` to
    `Frontend/public/mediapipe/face_landmarker/`. (§6)
- [ ] **T2.2 `faceLandmarks.js` and `headPose.js`.**
  - Port them, with a GPU → CPU fallback and a 10 s load watchdog.
  - Port `head-pose.spec.ts`.
  - *Done when:* turning the head gives a yaw from -40 to +40 with the right sign (left = positive).
- [ ] **T2.3 `earCheck.js`.** Port it, plus `ear-check.spec.ts`. (§7.1)
- [ ] **T2.4 `EarCheckStep.jsx`.**
  - Intro and reminder, the steps with live prompts, captures (ear close-up + head crop), one retry
    for an ear not seen, a neutral end.
  - **No verdict on screen.** (§7.2)
- [ ] **T2.5 `Security.jsx`.**
  - Add `PHASE.EAR_CHECK` after CALIB_B and the `proceedToTest()` refactor.
  - Keep the room_center person watch running until `proceedToTest()`.
  - Add the bypass when `!HEADPHONES_ENABLED`. (§7.3)
- [ ] **T2.6 Send it.**
  - Add `reportEarCheck()` in `CameraContext.jsx` and the `EAR_CHECK` socket event.
  - Upload all close-ups and one full frame per view to `ear_check`. (§7.4)
- [ ] **T2.7 Backend for the ear check.**
  - Add `ear_check` to `EVIDENCE_CATEGORIES`, `PER_FILE_SEQUENCE` and the sequence branch.
  - Write the `EAR_CHECK` handler.
  - Add the `earCheck` field to the report schema.
  - Check the file naming before `TEST_STARTED`. (§10.2, §10.3)
- [ ] **T2.8 Evidence VPS.**
  - **Ask the developer** whether the VPS allow-lists categories. If it does, they add `ear_check`
    and `audio_device`. (§10.4)
- [ ] **T2.9 Reviewer.**
  - Add the "Ear-check photos" spot check, and route `device_found` to the `audio_device` group.
  - Add labels in `reviewShared.js`. (§11)
- [ ] **T2.10 End-to-end run in `tauri dev`.**
  - *Done when:* setup ends with the ear check, the test starts, Mongo holds the `ear_check` event,
    the files are on the VPS, and the review page shows them.

## M3: the in-test watch

- [ ] **T3.1 `headphoneWatch.js`.**
  - The state machine: 2 of 3 to open, 5 clean checks to close, at most 20 events, `stop()` closes.
  - Plus unit tests for it and for the face-box adapter. (§8, §9.5)
- [ ] **T3.2 Wiring in `Test.jsx`.**
  - room_center and `HEADPHONES_ENABLED` only.
  - Add `reportDeviceEvent()` in `CameraContext.jsx`.
  - Upload stills (full frame + head crop) to `audio_device`.
  - Clean up on unmount. (§8)
- [ ] **T3.3 Backend.**
  - Add `audio_device` to the categories and the sequence branch.
  - Add the `'device'` box role.
  - Write the `DEVICE_EVENT` handler (modelled on `PERSON_EVENT`) and the Redis counter. (§10.2)
- [ ] **T3.4 Reviewer.**
  - Add the `audio_device` checklist group, draw `device` boxes in their own colour, and add the
    labels. (§11)
- [ ] **T3.5 End-to-end run.**
  - *Done when:* headphones put on during a test open an event within about 6–9 s, it closes about
    15 s after they come off, and the review page shows the finding with its stills.

## M4: verified, then switched on

- [ ] **T4.1 Crop calibration.**
  - Set `FACE_DETECTION_TO_LANDMARK_BOX` (§9.2).
  - Record it in [RESULTS.md](RESULTS.md).
- [ ] **T4.2 Performance in the packaged app (`tauri build`).**
  - Measure load time, inference median and p95, the provider, long tasks, and the person-check
    look time before and after (§9.4).
  - Record them in [RESULTS.md](RESULTS.md).
- [ ] **T4.3 Live functional test.**
  - The developer runs the cases in §9.3; you help prepare and read the logs.
  - Record them in [RESULTS.md](RESULTS.md).
  - Tune thresholds only if a pass bar fails, and write down why.
- [ ] **T4.4 Clean-up.**
  - Remove or dev-gate the parity page and its images.
  - Confirm no overlay strings are in the production bundle.
  - Ask the developer whether to delete `assets/` from this folder: the model is already in
    `Frontend/public/`, and keeping both commits it twice.
