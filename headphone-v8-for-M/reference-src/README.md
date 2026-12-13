# Reference source: the demo app that v8 was built and tested in

These TypeScript files come from the demo app where v8 was trained, tested and run live. They are
**read-only references**:

- port them to plain JS inside M;
- do not import them from M, and do not copy them into M as `.ts`;
- the import paths inside them point to the demo's own layout, not to M's.

The demo checked its letterbox and decode against Ultralytics, so **keep the logic exactly as it
is**. Remove the types and leave everything else alone.

| Reference file | Port to (in M) | Keep | Drop |
| --- | --- | --- | --- |
| `yolo/letterbox.ts` | `Frontend/src/layer3/headphones/letterbox.js` | everything | — |
| `yolo/decode.ts` | `…/headphones/decode.js` | everything | — |
| `yolo/types.ts` | (types only) | read for the data shapes; write JSDoc if useful | — |
| `yolo/yolo.worker.ts` | `…/headphones/headphones.worker.js` | init (fetch + SHA-256 check, WebGPU → WASM fallback, warm-up), `runPipeline`, `detect` | `benchmark`; `restrictToSameOrigin` is optional (see `network-guard.ts`) |
| `yolo/yolo-protocol.ts` | (message shapes) | `init`, `ready`, `detect`, `detections`, `error` | benchmark messages |
| `yolo/yolo-detector.ts` | `…/headphones/headphoneDetector.js` | worker lifecycle, one request in flight, `offsetDetections` (region → frame pixels) | the registry lookup (`model-registry.ts`): M uses `HEADPHONE_MODEL` from `headphoneConfig.js` |
| `yolo/model-registry.ts` | — | — | not needed (shown only because `yolo-detector.ts` imports it) |
| `analysis/headphones.ts` | `…/headphones/headCrop.js` | `headCropRegion`, `HEAD_CROP_SCALE`, `HeadphoneHold` | `mergeResults`, `untypedAsDevice`, `tellsDevicesApart`, `headphoneCheck`: those merged several older models, and M runs one (v8) |
| `analysis/ear-check.ts` | `…/headphones/earCheck.js` | everything | — |
| `mediapipe/head-pose.ts` | `…/headphones/headPose.js` | `headPoseFromMatrix`, `HEAD_POSE_SIGNS`, `HeadPoseSmoother` | `classifyHeadDirection` (not needed) |
| `mediapipe/landmark-utils.ts` | into `…/headphones/headCrop.js` | `landmarkBox(landmarks, 3)` for the 478 face points | pose helpers |
| `mediapipe/landmark-types.ts` | (types only) | `NormalizedBox` = `{x, y, width, height}`, normalised, top-left | — |
| `mediapipe/landmarker.worker.ts` | `…/headphones/faceLandmarks.js` (main thread) | the FaceLandmarker options (`outputFacialTransformationMatrixes: true`), the GPU → CPU fallback, the VIDEO-mode warm-up | hand and pose tasks, the worker wrapper |
| `components/EarCheckDialog.tsx` | `Frontend/src/pages/studentDashboard/EarCheckStep.jsx` | `STEPS`, `prompt()`, the capture function (ear close-up **and** head crop from one frame, best score), `cropToBlob` | the evidence recorder (10 s before and after), the zip, **the verdict, scores and boxes on screen** (M never shows findings to students) |
| `evidence/ear-check-export.ts` | — | — | M uploads through its evidence outbox instead of a zip |
| `config/monitoring-config.ts` | — | read `V8` and `HEADPHONE_DETECTION` for the thresholds (0.35, earbuds 0.25) and why | the other models |
| `network-guard.ts` | optional | same-origin fetch guard for the worker | — |

## Specs to port (into M, with vitest)

| Spec | Notes |
| --- | --- |
| `yolo/yolo.spec.ts` | decode and letterbox; pure |
| `analysis/headphones.spec.ts` | keep the `headCropRegion`, `HeadphoneHold` and `offsetDetections` cases; drop the cases for removed functions |
| `analysis/ear-check.spec.ts` | pure |
| `mediapipe/head-pose.spec.ts` | uses **real** MediaPipe matrices: the yaw sign must come out the same |
| `mediapipe/landmark-utils.spec.ts` | keep the `landmarkBox` cases only |

## Conventions to keep

- **Yaw:** yaw > 0 means the head is turned to the student's **left**. "Turn right" (yaw < 0) shows
  the student's **left** ear. Left and right are always the student's own.
- **Frames are not mirrored** for analysis. Mirror only the preview the student sees.
- **Boxes:** detections are in frame pixels, as `{x, y, width, height}`. Face boxes from MediaPipe
  are normalised (0..1).
- **Crops:** the head crop is a square of twice the head size, centred a quarter of a head lower,
  and moved inside the frame rather than padded. The ear crop is a square of 1.0 face height.
