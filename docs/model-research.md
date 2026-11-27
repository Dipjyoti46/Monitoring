# Model research

## Decision: YOLO26n for people and phones, MediaPipe for landmarks, Florence-2 removed

The v1 prototype (branch `V1`) used Florence-2-base on a NestJS server. It worked, but cost
1.4–2.6 s per frame on a laptop GPU (5–8 s on CPU), needed a 1.1 GB model, and required
uploading frames. v2 runs small specialised models **in the candidate's browser**:

| Need | Model | Where |
| --- | --- | --- |
| People, mobile phones (COCO classes) | YOLO26n, pretrained | ONNX Runtime Web (WebGPU / WebAssembly) |
| Headphones, earbuds, wired earphones, headsets | YOLO26n, custom-trained | ONNX Runtime Web (planned) |
| Face, hands, body landmarks | MediaPipe Face / Hand / Pose (lite) Landmarker | MediaPipe Tasks Vision 1.2.3 (GPU or CPU delegate) |

## YOLO26n

- Source: [Ultralytics/YOLO26](https://huggingface.co/Ultralytics/YOLO26) (`yolo26n.pt`, 5.5 MB),
  docs at <https://docs.ultralytics.com/models/yolo26/>.
- Exported with Ultralytics 8.4.216 to ONNX opset 17 (`models/scripts/export_yolo26.py`).
- **NMS-free head:** YOLO26 can predict one box per object. Ultralytics only exports that head
  with `nms=False`; the default export produces the raw `[1, 84, N]` head instead. Output used:
  `[1, 300, 6]` (`x1, y1, x2, y2, score, class`), so the browser decodes it with no NMS.
- **Validated:** `models/scripts/reference_detections.py` checks that our letterbox + decode
  matches Ultralytics' `predict` on all test photos. The browser benchmark then matches that
  reference: 25/25 people and phones with a mean score difference of 0.014.

### What the pretrained model sees on the test photos (score ≥ 0.25)

| Photo | Result |
| --- | --- |
| Person holding a phone, facing the camera | person 0.94, **phone 0.38** |
| Phone in the hand, close-up | phone 0.58 |
| Phone on a desk, nobody present | phone 0.80 |
| Two people, two phones on the table | people 0.86 / 0.84, phones **0.40 / 0.32** |
| Person holding a phone tilted in both hands | **phone missed** |
| Over-ear headphones worn, no phone (640×480 camera frame) | person 0.87, **"phone" 0.34 on the ear cup** (false positive above the 0.3 phone threshold) |
| Street portrait with a crowd behind | 10 people ≥ 0.5 (correct: the background people are real) |
| Street portrait with a crowd behind | 12 people found |

Phones are small and often scored below 0.5, so the frontend uses a 0.3 threshold for phones
(0.5 for people). One missed frame is not proof a phone is absent. This is why the spec combines
phone detection with MediaPipe hand landmarks and persistence over time (event-engine phase).

### Formats compared

See [performance-testing.md](performance-testing.md). Summary: FP32 at 640 px is the default.
FP16 and INT8 only shrink the download, and smaller inputs miss phones.

Two export problems were found and fixed on the way:

- `onnxconverter-common`'s FP16 conversion produced a `Resize` cast with mismatched types that
  ONNX Runtime Web refused to load. onnxruntime's own converter (`onnxruntime.transformers.float16`)
  works, and the export script now loads each FP16 file once to prove it.
- Dynamic INT8 quantisation (`quantize_dynamic`) creates `ConvInteger`/`MatMulInteger` operators.
  WebGPU has no kernels for them, so they run on the CPU in the middle of the GPU graph.
  Static (QDQ) quantisation with calibration images is the alternative to try if download size
  ever matters more than it does now.

## MediaPipe landmarkers (phase 3)

| Id | File | Size | Used for |
| --- | --- | --- | --- |
| `face-landmarker-v1` | `face_landmarker.task` (float16) | 3.8 MB | 478 face landmarks, facial transformation matrix → head pose |
| `hand-landmarker-v1` | `hand_landmarker.task` (float16) | 7.8 MB | 21 landmarks per hand, handedness |
| `pose-landmarker-lite-v1` | `pose_landmarker_lite.task` (float16) | 5.8 MB | 33 body landmarks (default) |
| `pose-landmarker-full-v1` | `pose_landmarker_full.task` (float16) | 9.4 MB | More accurate, slower (available, not default) |

Downloaded once from Google's model storage by `models/scripts/download_mediapipe.py` and served
from the app's own origin with SHA-256 checks; MediaPipe's WebAssembly is served the same way.

### Calibration and findings (`npm run landmarks`, photos + mirrored copies + a two-face composite)

- **Matrix layout:** `facialTransformationMatrixes[i].data` is column-major (translation in
  elements 12–14). Camera space is x → image right, y → up, z → towards the camera.
- **Head pose** is computed from direction vectors (where the face points, which way is up), not
  an Euler decomposition, and reported from the candidate's point of view. Checked on real photos:
  frontal portrait yaw 7°; looking down at a phone pitch +38–40°; head turned to his right yaw
  −49°; the mirrored photo +48° (symmetric). GPU and CPU agree within ~3°. These matrices are unit
  tests (`head-pose.spec.ts`).
- **Direction thresholds** (configurable): turned when |yaw| > 25°, down when pitch > 20°, up when
  pitch < −25°, with 5° hysteresis and smoothing across frames, so a head near a threshold does
  not flicker.
- **Head-pose estimates depend on resolution:** the same face read yaw −12° full size and −27°
  when scaled into the composite. Expect single-frame noise of this order; durations and
  persistence (event engine) must decide, not one frame.
- **The face can disappear when looking steeply down:** in a three-quarter view looking down at a
  phone, Face Landmarker found no face (Pose still found the person). So "face not visible" must not
  be read as "candidate left"; the event engine should combine it with pose and YOLO.
- **Multiple faces:** the two-face composite gives 2 faces (configured maximum 3).
- **Handedness** refers to the candidate's own hands for unmirrored frames (as the library
  documents). Confirmed on the photo where the phone is in her left hand (wristwatch side). It is
  not always right: on a mirrored copy both hands came out "Left", and low-confidence calls
  disagreed between GPU and CPU, so handedness below a 0.8 score is shown as "hand".
- **Body pose:** seen from behind, the shoulders swap sides (a naive tilt reads ~180°); this is
  now reported as "facing away". Side views make shoulder tilt unreliable. Pose occasionally
  differs between GPU and CPU on hard photos (close-ups, mirrored images).
- MediaPipe's WebAssembly logs informational lines ("INFO: Created TensorFlow Lite XNNPACK
  delegate") through `console.error`; the worker routes those to `console.debug` so real errors
  stay visible.
- **MediaPipe calls home.** Tasks Vision 1.2.3 posts usage logs (protobuf: task type, timings,
  with a built-in API key; no images) to `https://odml.pa.googleapis.com/v1/log` every 60 s and on
  `close()`. There is no option to disable it. The e2e test caught it, and the workers now block
  it (docs/architecture.md). Re-check after every MediaPipe upgrade: the e2e test fails on any
  third-party request.
- **Faces in photos and on phone screens** are found like real faces (Face Landmarker has no
  liveness), and YOLO did **not** detect a phone held up showing a face. It put a weak "person"
  box around it instead (0.42 on the full-resolution test, 0.53 on the 640×480 camera frame). The
  body check, screen check and blendshape-based liveness that handle this are described in
  docs/architecture.md. Face blendshapes are enabled for this; 14 of the 52 scores are kept
  (eye blinks, mouth, brows, eye widening). Cost: docs/performance-testing.md.
- **Dedicated face anti-spoofing** (a small CNN trained on print and replay attacks, e.g.
  MiniFASNet-style models) is the next step if replayed video on undetected screens has to be
  caught. Its training data and licences need the same review as the headphone model.

## Licensing (spec: "verify model compatibility and licensing")

| Component | Licence | Commercial closed-source use |
| --- | --- | --- |
| Ultralytics YOLO26 (code, weights, exported ONNX) | **AGPL-3.0** | Needs an Ultralytics Enterprise licence, or publishing the app's source under AGPL-3.0 |
| ONNX Runtime Web | MIT | Yes |
| MediaPipe Tasks Vision (library + WebAssembly) | Apache-2.0 (package.json) | Yes |
| MediaPipe landmarker models (`.task`) | Per Google's model card for each model | Record the licence from each model card before release |
| COCO-trained weights in general | Check the dataset terms | — |

**Decide before production.** If the enterprise licence is not an option, Apache-2.0 detectors
with similar speed exist (e.g. YOLOX, RT-DETR, D-FINE, NanoDet, PicoDet). The frontend only
depends on the registry and the `[1, 300, 6]` / decode contract, so a replacement needs an
export script and possibly a different decoder, not a rewrite.

## Custom headphone model (roadmap phase 4)

### Zero-shot first: not good enough

YOLOE-26 (open-vocabulary YOLO, text prompts such as "headphones", "earbuds", "headset"; no
training) was tried on the test photos. On the full frame it found only headphones lying on a
table (0.52-0.63), nothing worn. On head crops it scored worn headphones 0.22-0.55, while a bare
head drew false alarms up to 0.27: no threshold separates them. A trained model is needed.

### `headphone-detection-v1`: public data (done, experimental)

YOLO26n fine-tuned on **head crops** from Open Images V7: 1,198 photos with "Headphones" boxes
plus photos of people without headphones, preferring look-alikes near the head. One class,
`headphones`. 80 epochs, 3.2 h on the RTX 4050. Details, data and full results:
[models/headphone-detection-v1/MODEL_CARD.md](../models/headphone-detection-v1/MODEL_CARD.md).

| Held-out test | Result |
| --- | --- |
| Boxes | precision 0.72, recall 0.70, mAP50 0.72 |
| Worn headphones detected (27 crops), threshold 0.35 | **78%** (uncertain, about +/-15 points) |
| False alarms on heads without headphones, threshold 0.35 | **0.9%** (look-alikes) / **4.3%** (other heads) |
| Our photos: over-ear headphones on ears / around neck | detected, 0.82 / 0.81 |
| Our photos: **wired in-ear earphones** (2 photos) | **missed** (0.00) |
| Our photos: no headphones (3 photos) | no false alarm |

Findings:

- Open Images has few worn headphones (443 training crops) and almost no earbuds: its
  "Headphones" class is mostly over-ear. v1 is a baseline for **over-ear headphones and headsets**.
  Earbuds and wired earphones need our own data.
- The model is kept on its own (`models/headphone-detection-v1/`, registry status
  "experimental"). The app runs it as an optional module on a crop around the head (docs/architecture.md).
- Training on this laptop: CUDA PyTorch (cu132 build on a CUDA 13.1 driver works). Data loading
  without worker processes, because Windows ran out of commit memory (page file on a full C:).
  Ultralytics must not auto-install packages (`YOLO_AUTOINSTALL=false`): with CUDA torch it tried
  to download onnxruntime-gpu (several GB) into %TEMP% on C:.

### `headphone-detection-v2`: public earphone data (done, experimental)

v2 is v1 fine-tuned for 40 epochs (1.1 h) on v1's Open Images crops plus seven Roboflow Universe
datasets of earphones, earbuds and headphones (CC BY 4.0, about 1,160 distinct photos). It has
the same one class and the same input. Details:
[models/headphone-detection-v2/MODEL_CARD.md](../models/headphone-detection-v2/MODEL_CARD.md).

| Same held-out test, threshold 0.35 | v2 | v1 |
| --- | --- | --- |
| Earphones / earbuds worn (9 images) | **56%** | 0% |
| Over-ear headphones, Roboflow photos (82) | **94%** | 28% |
| Worn headphones, Open Images crops (27) | 67% | 78% |
| False alarms on heads without headphones | 2–5% | 1–4% |
| Our wired-earphone photos (side / frontal) | 0.17 / 0.00 (missed) | 0.00 / 0.00 |

- **Gains:** v2 is the first model that finds earbuds and wired earphones at all, and it is far
  better on over-ear headphones in ordinary photos.
- **Costs:** slightly more false alarms, and slightly lower scores on some over-ear crops.
- **Sample size:** the earbud test has only 9 images.
- **Labels:** the public labels were inconsistent ("Headphone" for wired earphones, "earphone" for
  headsets), so all types stay one class.
- **App:** v2 ran together with v1 by default until v3 replaced it (see below). In the
  app's pipeline v1 still found over-ear headphones that v2 missed, and v2 found 3 of 4 frontal
  earbud photos that v1 missed (docs/architecture.md).

### `headphone-detection-v3`: LVIS real-world earphones, input 640 (done, experimental)

**Searching for better public data (2026-11-26):**
- Hugging Face has only robot-grasping earbud data.
- The Mendeley proctoring set has no images.
- Roboflow's webcam proctoring sets ("Online Proctoring System", "General Webcam Dataset", …) look
  promising, but Roboflow refuses automated access, so they must be downloaded by hand.
- **LVIS v1** (CC BY 4.0 labels on COCO photos) has "earphone" in 542 train images, and records
  which images were *verified* earphone-free.

**v3** is v2 fine-tuned at input 640 on v2's data plus 1,068 LVIS earphone crops and 301
verified-negative crops. It trained in 1.3 h. Details:
[models/headphone-detection-v3/MODEL_CARD.md](../models/headphone-detection-v3/MODEL_CARD.md).

| Same held-out test, threshold 0.35 | v3 | v2 | v1 |
| --- | --- | --- | --- |
| Real-world earphones (LVIS, 246 images) | **52%** | 30% | 19% |
| Earbuds worn (Roboflow, 9) | **78%** | 56% | 0% |
| Over-ear (Roboflow, 82) | 95% | 94% | 28% |
| False alarms on heads without headphones | 2–6% | 2–5% | 1–4% |
| Our wired-earphone photos (side / frontal) | **0.43** / 0.20 | 0.17 / 0.00 | 0.00 / 0.00 |
| Our over-ear photo (on the ears) | 0.21 (missed) | 0.46 | **0.82** |

v3 is the best earbud model, but it misses one over-ear photo that v1 finds, so the app runs **v1 +
v3 together** by default.

### `headphone-detection-v4`: one model instead of v1 + v3 (done; optional)

**Goal:** one model instead of running v1 and v3 side by side.

**What failed first:**
- **Weight averaging** ("model soup", 50/50 and 30/70) lost v3's earbud skill: 21–31% of
  real-world earphones, against 52%.
- **The pair itself** has a cost: it adds both models' false alarms (27% on earphone-free LVIS
  photos, against 8% for v3).

**Root cause of v3's over-ear misses:** the datasets box headphones differently, one box per
headset (Open Images, LVIS) or one per ear cup (Roboflow). In one class, each style is a "mistake"
on the other's images.

**v4 (`build_headphone_dataset_v4.py`):**
- On labelled images only, v1 and v3 add the boxes they find confidently (score ≥ 0.5, IoU < 0.3
  with existing labels): 254 boxes on 244 training images, so both styles count as right.
- Worn-headphone head crops are shown twice.
- It is trained from v3 at 640, 30 epochs, 1.4 h.

**Results, on the same held-out test:**

| | **v4** | v1 + v3 | v3 | v1 |
| --- | --- | --- | --- | --- |
| Real-world earphones (LVIS, 246) | **58%** | 57% | 52% | 19% |
| Mixed wired / headset; earbuds on tables | **73%; 75%** | 46%; 50% | 46%; 38% | 0%; 38% |
| Worn headphones, Open Images crops (27) | 70% | **85%** | 78% | 78% |
| False alarms, earphone-free photos (60) | 12% | 27% | **8%** | 20% |
| In the app: over-ear on the ears | **0.77** | 0.60 | ❌ | 0.60 |

v4 looked as good as the pair on the test photos, **but on the user's live webcam it missed what
v1 + v3 found**, so the pair stayed the default and v4 is optional. Its weak spot is the Open Images worn
crops (4 of 27 fewer than the pair). Box-level mAP is lower than v3's (0.49 vs 0.52), because v4
often draws both box styles and the original test labels have one.

### `headphone-detection-v1v3`: v1 and v3 fused into one model (done; app default)

**Goal:** one model that does exactly what v1 + v3 do, after v4 failed on the live webcam.

**How (`fuse_headphone_models.py`):** no retraining. Both trained ONNX graphs go into one graph:
- the 640 input goes to v3 as it is, and through a linear Resize to 416 for v1;
- v1's boxes are scaled back by 640/416;
- both outputs are concatenated into `[1, 600, 6]`.

The app's decoder and `mergeResults` (duplicate boxes, IoU ≥ 0.5) work unchanged.

**Check:** on the 2,488 held-out test crops, it makes the same decision as v1 and v3 run separately
on **99.8%** of them (median score difference 0). The rate per kind of photo is the same within one
image (LVIS earphones 50.0% vs 50.8%). In the app it gives the same result as the pair on all 9
scenes and in the ear check. A check takes 55–66 ms in one worker, against 46 ms for the pair in two
parallel workers.

**Trade-off:** it does the same work as the pair, because both networks run. A *smaller* single
model as good as the pair needs webcam training data (v5).

### `headphone-detection-v5`: two classes, one label scheme (done) and `-v1v5` (fused)

**Goal:** combine every earbud and headphone dataset under one label scheme and train a new model.

**Label scheme:**
- Two classes: `headphones` (over-ear, on-ear, headsets) and `earbuds` (wired and wireless).
- Each box gets its class from its source where the source is consistent, and from CLIP
  (ViT-L/14) where the source is mixed.
- The CLIP set-up was chosen on 96 hand-labelled boxes: 93.5% right. Person-based descriptions
  scored 74–84%, because CLIP reads "headphones" as any device.
- Added: webcam-quality copies, ear close-ups and 2,151 bare-ear negatives.
- Test: v3's test split plus a webcam-quality copy of each image.

**Results** (held-out, any device found, threshold 0.35, earbuds 0.2):

| | v1 + v3 | v5 alone | **v1 + v5** | v5 + v3 |
| --- | --- | --- | --- | --- |
| Worn headphones; webcam quality | 85%; 78% | 89%; 81% | **93%; 85%** | 89%; 89% |
| Real-world earbuds; webcam quality | 57%; 46% | 59%; 50% | **61%; 51%** | 65%; 57% |
| False alarms on heads (easy / hard) | 7% / 3% | 9% / 3% | 11% / 3% | 10% / 3% |

**In the app, over-ear headphones on the ears depend on the crop.** v5 and v3 miss the test photo
in the app's 290 px head crop, while v1 finds it (0.64). On crops of 250–290 px, v1 scored
0.58–0.80 and v5 0.18–0.60. So v5 is fused with v1 (`headphone-detection-v1v5`):
- it found everything v1 + v3 found in the app, and names the device;
- it is in the app as an option, not yet the default, until it is confirmed on a live webcam.

### Next: `headphone-detection-v6` (our own recordings)

- Fine-tune from v5's `best.pt` (two classes) on webcam recordings made with consent: over-ear, earbuds, wired
  earphones, headsets; front and side views; lighting, hairstyles and skin tones; hard negatives
  (hair over ears, hands near ears, glasses, hearing aids). Split by **person**.
- Consider classes `headphones` and `earphones` at least (spec: `headphones`, `earbuds`,
  `wired_earphones`, `headset`); left/right ear crops for small earbuds.
- v1 can pre-label recordings for human correction (as can the Florence-2 pipeline on branch `V1`).
- Report precision, recall, mAP and false-alarm rate, per group. Undetected earbuds mean
  UNCERTAIN, not absent.
