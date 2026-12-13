# Hand-to-ear interaction detection: plan

**Status:** saved 2026-12-11. **Not implemented.**

**Target:** this repo (Ear_phone_Detection). The plan's stack (React + TypeScript, NestJS, PostgreSQL,
`frontend/src/ai/...`) is this repo's stack. To build it into M instead, see the M row in the space
estimate. M is plain JS with Express, socket.io and Mongo, so the module names and backend parts would change.

The file has three parts:
1. Notes on what this repo already has, checked against the code on 2026-12-11.
2. A space estimate.
3. The plan as given, unchanged. Only formatting was added.

---

## Part 1: What already exists (checked 2026-12-11)

Reuse these instead of building them again:

| Plan item | Already in this repo |
| --- | --- |
| Face + Hand Landmarker (§4, Phase 1) | `frontend/src/ai/mediapipe/landmarker.worker.ts` loads Face, Hand and Pose Landmarker, each in its own worker (`hooks/useLandmarkers.ts`). Hands: up to 2, every 200 ms. Face: every 150 ms. The monitor page turns all of them on. Phase 1 means exposing the landmarks to the new module, not adding anything. |
| Head orientation | `ai/mediapipe/head-pose.ts` gives yaw from the face transformation matrix. |
| Ear-side region geometry | `ai/analysis/ear-check.ts`: landmarks 234/454 pushed outward 0.2 and down 0.05 of the face height, in a square 1.0 face height wide. This was calibrated on real webcam images; a 0.75 square cut headphone cups in half. |
| Guided ear check (§6) | `EarCheckFlow` in `ai/analysis/ear-check.ts` plus `components/EarCheckDialog.tsx`: front ≤15°, turned ≥25°, held 250 ms, 12 s timeout per step. |
| 10 s before / 10 s after evidence (§6, §7) | `ai/evidence/evidence-recorder.ts`: JPEG stills at 2 fps, the last 10 s in browser memory; `hold()`/`take()` give 10 s before and after a check. `ai/evidence/ear-check-export.ts` saves a zip download. No video, and nothing is uploaded. |
| Earphone detector (§8) | `ai/analysis/headphones.ts` + `ai/yolo/*`. Leave these unchanged. |
| Events table (§10, §11) | `backend/src/database/schema.ts`: `monitoring_sessions`, plus `monitoring_events` with `event_type` text (new types need no migration), nullable `confidence`, `review_status` pending/confirmed/dismissed, and `metadata` jsonb. |
| File upload support | `multer` is already installed through `@nestjs/platform-express`, so clip uploads need no new package. |

Missing today:
- The backend has only the `health` module. There is no events API, no evidence storage and no reviewer API.
- There is no reviewer dashboard.
- There is no video recording.

Decide these before implementing:
1. **Storing footage on a server is a policy change.** `schema.ts` says *"Raw webcam footage is never
   stored"*, and the evidence recorder says *"never uploaded"*. §7 and §11 need clips stored and played
   back, so decide where they are stored, for how long, and who can see them.
2. **Stills or video.** At 2 fps, a hand movement shorter than 1 s shows in only 1–2 stills. Video at
   15 fps costs about the same bytes (see Part 2), so video is the better trade. One catch: a WebM chunk
   from MediaRecorder can't be played without the file's first chunk. So a rolling 10 s video buffer
   needs two overlapping recorders that restart every ~10 s, keeping the last finished segment and the
   current one. A ring of chunks does not work.
3. **Turn order.** The repo's check goes front → turn right → turn left. The plan says left first.
   Pick one.
4. **Outcomes.** Map the §6 outcomes onto the result kinds the current ear check already produces.

---

## Part 2: Space estimate

### Measured inputs

- **Today's ear-check evidence** (your two exports in Downloads, 2026-12-08): 1280×720 JPEG stills at
  2 fps, quality 0.75, ~52 KB each.

  | Check | Stills | Size | Window | Rate | Zip with ear close-ups |
  | --- | --- | --- | --- | --- | --- |
  | 1 | 88 | 4.70 MB | 43.6 s | 108 KB/s | 4.90 MB |
  | 2 | 76 | 3.84 MB | 37.4 s | 103 KB/s | 3.99 MB |

  That is **~105 KB/s, about 0.84 Mbit/s**, and it stays in the browser.
- **Video bitrates.** These are targets you set with `videoBitsPerSecond`; real files land near or under
  them. Measure one real clip before you size storage.

  | Bitrate | Bytes per second | What it is |
  | --- | --- | --- |
  | 400 kbit/s | 50 KB/s | M's setting for its own clips (640 px wide, VP9, 15 fps) |
  | 1 Mbit/s | 125 KB/s | Good 720p for a reviewer |
  | 2.5 Mbit/s | 312 KB/s | High-quality 720p |

  Audio, if recorded, adds about 4–8 KB/s (Opus 32–64 kbit/s).
- **Clip lengths:**
  - Guided check: ~40 s (10 s before + ~20 s of turning + 10 s after; your two checks took 37 and 44 s).
  - Event clip: ~24 s (10 s before + ~4 s of interaction + 10 s after).
  - Events during the guided check fall inside the check's own recording, so they add **no extra clip**
    (§7 merge rule).

### 1. Server storage (the only big number)

| Per item | 400 kbit/s | 1 Mbit/s | 2.5 Mbit/s |
| --- | --- | --- | --- |
| One guided check (40 s) | 2.0 MB | 5.0 MB | 12.5 MB |
| One event clip during the interview (24 s) | 1.2 MB | 3.0 MB | 7.5 MB |

| Per 1,000 candidates | 400 kbit/s | 1 Mbit/s | 2.5 Mbit/s |
| --- | --- | --- | --- |
| Guided check only (§6, the plan's main goal) | 2 GB | 5 GB | 12.5 GB |
| + 5 interview event clips each | 8 GB | 20 GB | 50 GB |
| + 20 interview event clips each | 26 GB | 65 GB | 162.5 GB |

Storage you hold at any time = candidates per day × MB per candidate × retention days.
For example, 100 a day × 5 MB × 30 days = **15 GB**.

The interview rows depend on how often the HEAD and FACE regions fire. Chin-resting and nose-scratching
are common, so measure the event rate (§14) before turning on clips outside the guided check.

### 2. Database

Rough sizes:
- one event row (with jsonb metadata and index): ~1–2 KB;
- one clip reference: ~0.5 KB;
- each review or audit row: ~0.5 KB.

At 20 events per session this is ~60 KB, so **under 0.1 GB per 1,000 sessions**. That's negligible next
to video.

### 3. Browser memory per candidate

| Item | 400 kbit/s | 1 Mbit/s | 2.5 Mbit/s |
| --- | --- | --- | --- |
| Rolling video buffer (two recorders hold up to ~20 s) | 1.0 MB | 2.5 MB | 6.3 MB |
| Each finished clip waiting to upload (cap the queue) | 1.2 MB | 3.0 MB | 7.5 MB |

Other memory:
- **Today's still buffer:** about 1 MB (10 s × 2 fps × 52 KB). You could drop it once video replaces it.
- **Landmarkers:** nothing new on the monitor page, because hands already run there.
- **Not measured yet:** landmarker and MediaRecorder encoder memory. `docs/performance-testing.md` lists
  long-session memory as untested. Measure it before claiming a figure (§13).

### 4. App download and disk

| | This repo | M |
| --- | --- | --- |
| New model files | **0 MB**: `hand_landmarker.task` (7.8 MB), `face_landmarker.task` (3.8 MB) and the MediaPipe WASM (14.7 MB) are already in the build | **+7.8 MB** (`hand_landmarker.task`) if the v8 handoff is done first. It already copies the MediaPipe WASM (11.5 MB SIMD + 10.6 MB no-SIMD) and `face_landmarker.task`. Otherwise **+34 MB**, or +23 MB if only the SIMD WASM is shipped. M's `layer3/signals/hand.js` loads the hand model and WASM from a CDN, which fails behind Safe Exam Browser, so they must be copied into the app. |
| New frontend code | ~1,500–2,500 lines across the §9 modules, UI and specs. The existing ear check, recorder, head pose and dialog are 719 lines (30 KB). Built JS: **+15–35 KB** minified (~5–12 KB gzipped), less than 0.1% of the 133 MB build, which is mostly models and WASM | about the same, in JS |
| New backend code | events, evidence and review module: **+30–60 KB** of source, no new package | changes in `proctoring.ws.js` and the report model |
| Database migration | one: a clip-reference table plus reviewer notes/audit | Mongo, no migration |

### 5. Test footage for §14 (development only)

There are 25 listed cases (8 positive, 8 negative, 9 edge). At 3 takes of ~20 s each, that's about
25 minutes of video:
- **~190 MB** at 1 Mbit/s;
- **~470 MB** at 2.5 Mbit/s.

Keep it on D: and out of git. C: is nearly full, and both Downloads and the browser profile are on C:.
Each ear-check zip saved today already puts 4–5 MB there.

### In short

| Where | Extra space |
| --- | --- |
| App download (this repo) | ~0 MB of models, +~25 KB of code |
| Server, per candidate | ~5 MB for the guided-check clip (720p, 1 Mbit/s; 2 MB at 400 kbit/s), +~3 MB per interview event clip |
| Server, per 1,000 candidates | ~5 GB for the check only, 20–65 GB if interview clips are on (at 1 Mbit/s) |
| Database | under 0.1 GB per 1,000 sessions |
| Browser memory | +~3–6 MB of video buffers at 1 Mbit/s; landmarker memory not measured |
| Test footage on D: | 0.2–0.5 GB |

---

## Part 3: The plan as given

# Implementation Context: MediaPipe-Based Hand-to-Ear Interaction Detection

## 1. Project Background

We are building an AI-powered online interview and assessment monitoring application.

### Existing technology stack

- Frontend: React + TypeScript
- Backend: NestJS
- Object detection: YOLO
- Face landmarks: Google MediaPipe Face Landmarker
- Hand landmarks: Google MediaPipe Hand Landmarker
- Body landmarks: Google MediaPipe Pose Landmarker (optional for this feature)
- Audio transcription: Existing Whisper integration
- Real-time communication: WebSockets
- Database: PostgreSQL
- Browser-side AI inference: ONNX Runtime Web and MediaPipe Tasks Vision

The application uses the candidate's laptop webcam and microphone to identify observable events that may require human review.

## 2. Existing Functionality

We have successfully developed a custom object detection model that detects earphones/earbuds when they are visibly worn inside the ear.

The existing model is responsible for:
- Detecting visible earphones and earbuds.
- Returning bounding boxes.
- Returning detection confidence when available.
- Identifying the detected accessory and its location.

Do not replace or unnecessarily modify this existing model.

## 3. Problem We Need to Solve

There is a potential weakness in the earphone detection process.

A candidate might remove an earbud before showing their ears to the webcam during the initial verification process.

For example:

1. The candidate is asked to show their ears.
2. Before turning their head toward the camera, they move their hand toward their ear.
3. They potentially remove or adjust an earbud.
4. They show their ears to the camera.
5. The existing earphone detector finds no visible earphone.

The earphone detector alone cannot establish what happened before the ear was shown.

### Required solution

Implement an additional MediaPipe-based hand-to-head interaction detection module.

Its purpose is to detect observable hand movements around the candidate's:
- Left ear
- Right ear
- Head
- Temples
- Face

When an interaction is detected during the guided ear verification process, the system should flag the relevant event and preserve video evidence for human review.

**Important:** This module must detect interactions, not automatically conclude that an earphone was removed or that the candidate cheated.

## 4. Main Feature: Hand-to-Ear Interaction Detection

Use MediaPipe Face Landmarker and Hand Landmarker together.

### A. Face Landmarker

Use face landmarks to estimate:
- Face position and dimensions.
- Face centre.
- Left and right ear-side regions.
- Left and right temple regions.
- Cheek regions.
- Head orientation.
- Face visibility and tracking quality.

Important implementation detail:

MediaPipe Face Landmarker does not provide dedicated, reliable anatomical ear landmarks. Do not assume a particular face landmark index is an exact ear position.

Instead:
- Derive approximate ear-side regions from face geometry.
- Use head orientation to adapt those regions.
- Calibrate the regions using real webcam images.
- Track whether the relevant side of the head is visible.
- Mark the region as uncertain when it cannot be estimated reliably.

### B. Hand Landmarker

Use MediaPipe Hand Landmarker to detect both hands.

Use the 21 hand landmarks to estimate:
- Wrist position.
- Palm centre.
- Thumb tip.
- Index fingertip.
- Middle fingertip.
- Ring fingertip.
- Little fingertip.

Track the hand landmarks over time to estimate movement toward or away from the head.

Both hands must be supported.

### C. Interaction regions

Create configurable regions for:

1. LEFT_EAR
2. RIGHT_EAR
3. LEFT_TEMPLE
4. RIGHT_TEMPLE
5. FACE
6. HEAD

The regions should be based on the current face geometry and should update as the candidate moves their head.

Do not use fixed screen coordinates because the candidate's face may move or rotate.

### D. Interaction detection

Calculate the distance between relevant hand landmarks and the estimated face regions.

Consider:
- Fingertips approaching the region.
- Palm approaching the region.
- Hand entering the region.
- Hand remaining near the region.
- Hand moving away from the region.

Use normalized, face-relative distances rather than relying exclusively on fixed pixel distances.

A useful initial distance calculation is:

```
normalizedDistance = distance(handPoint, regionPoint) / faceWidth
```

The threshold values must be configurable and experimentally calibrated.

Do not treat a single hand landmark or a single frame as sufficient evidence.

## 5. Temporal Detection Logic

Implement a state machine instead of generating an event on every frame.

Suggested states:

- IDLE
- HAND_APPROACHING
- HAND_NEAR_EAR
- HAND_NEAR_HEAD
- HAND_NEAR_FACE
- INTERACTION_CONFIRMED
- INTERACTION_ENDED
- TRACKING_UNCERTAIN

### Example interaction

1. Candidate's hand is detected.
2. Hand moves toward the left ear.
3. Hand enters the left ear interaction region.
4. Interaction persists for the configured number of frames or duration.
5. An interaction event is generated.
6. The hand moves away.
7. The event is closed and its evidence window is finalized.

The system should detect both quick interactions and longer interactions. Avoid requiring a long minimum duration that could miss a quick earbud removal attempt.

Use:
- Temporal smoothing.
- Configurable persistence thresholds.
- Event cooldown.
- Duplicate event suppression.
- Tracking-loss handling.

If a hand or face becomes temporarily undetectable, do not automatically assume the interaction ended.

## 6. Guided Ear Verification Workflow

The initial earphone verification process should use the following workflow.

### Step 1: Start verification

- Notify the candidate about the camera-based ear verification.
- Start the disclosed recording/evidence process.
- Confirm the face is visible.
- Confirm the camera quality is sufficient.

### Step 2: Pre-prompt recording

Maintain a rolling 10-second video buffer before the head-turn instruction.

This is intended to preserve context immediately before the verification prompt.

### Step 3: Ask the candidate to show their ears

The UI should instruct the candidate to:

1. Look straight at the camera.
2. Slowly turn their head left.
3. Return to the centre.
4. Slowly turn their head right.
5. Return to the centre.

The application should track the visibility of both ear-side regions.

### Step 4: Post-prompt recording

Continue collecting video for another 10 seconds after the prompt or relevant verification activity.

### Step 5: Analyze interactions

During the entire verification period, run:
- Face landmark detection.
- Hand landmark detection.
- Hand-to-ear proximity checks.
- Hand-to-head proximity checks.
- Hand-to-face proximity checks.
- Existing earphone detection.

### Step 6: Generate verification outcome

Possible outcomes:

- VERIFIED_NO_ACCESSORY_VISIBLE
- ACCESSORY_DETECTED
- POSSIBLE_HAND_EAR_INTERACTION
- POSSIBLE_HAND_HEAD_INTERACTION
- POSSIBLE_HAND_FACE_INTERACTION
- EAR_NOT_VISIBLE
- POSSIBLE_OCCLUSION
- UNCERTAIN
- VERIFICATION_INCOMPLETE

A hand interaction should trigger human review, not an automatic misconduct verdict.

## 7. Video Evidence Collection

Implement or reuse a reusable evidence-buffer mechanism.

### Required behavior

For an interaction event:

- Preserve 10 seconds of video before the trigger.
- Preserve the interaction itself.
- Continue recording for 10 seconds after the trigger.
- Associate the evidence clip with the generated event.
- Record the event timestamp.
- Record which region was involved.
- Record the verification phase.
- Associate the event with the relevant monitoring session.

Use the browser MediaRecorder API where appropriate.

Maintain a bounded rolling buffer rather than continuously accumulating video in browser memory.

If events overlap:
- Merge or deduplicate overlapping evidence windows.
- Avoid creating excessive duplicate clips.
- Keep all relevant event references associated with the evidence.

Recording must follow the application's disclosed consent, retention and access policies.

Do not upload or retain raw webcam footage unnecessarily.

## 8. Integration With Existing Earphone Detector

The existing earphone detector must continue working independently.

Combine its results with the new interaction observations.

For example, the reviewer should be able to see:

- Earphone detected before interaction: Yes/No/Unknown.
- Hand approached left ear: Yes/No/Unknown.
- Hand approached right ear: Yes/No/Unknown.
- Earphone detected afterward: Yes/No/Unknown.
- Left ear visible: Yes/No/Unknown.
- Right ear visible: Yes/No/Unknown.
- Verification completed: Yes/No.

Example scenario:

- Initially, an earphone is detected.
- A hand approaches the left ear.
- The hand leaves the region.
- The earphone detector no longer detects the earphone.

Generate a review event such as:

POSSIBLE_EAR_ACCESSORY_INTERACTION

Do not automatically conclude that the earphone was removed. The detection may have changed because of head rotation, occlusion, lighting or model uncertainty.

## 9. Suggested Frontend Module Structure

Integrate into the existing project structure where possible. Do not create duplicate infrastructure.

Suggested structure:

```
frontend/src/ai/
  mediapipe/
    face-landmarker.service.ts
    hand-landmarker.service.ts
    face-region-estimator.ts
  interaction/
    hand-proximity-detector.ts
    interaction-state-machine.ts
    interaction-event-manager.ts
    interaction-config.ts
  evidence/
    rolling-video-buffer.ts
    evidence-clip-manager.ts
```

Suggested responsibilities:

### face-region-estimator.ts

- Receives face landmarks.
- Estimates ear-side, temple, head and face regions.
- Uses head orientation.
- Reports visibility and estimation uncertainty.

### hand-proximity-detector.ts

- Receives face regions and hand landmarks.
- Calculates hand-to-region distances.
- Returns proximity observations.

### interaction-state-machine.ts

- Processes observations over time.
- Detects approaching, near and departing interactions.
- Applies temporal smoothing and cooldown.
- Handles missing or uncertain tracking.

### interaction-event-manager.ts

- Creates interaction events.
- Prevents duplicate events.
- Connects events to evidence recording.
- Publishes events to the monitoring system.

### rolling-video-buffer.ts

- Maintains the pre-event recording buffer.
- Supports evidence preservation.

### evidence-clip-manager.ts

- Collects the pre-event, interaction and post-event video.
- Produces the evidence clip.
- Associates the clip with the event ID.

## 10. Suggested Event Data Structure

Use the existing monitoring event architecture if available.

Example TypeScript structure:

```typescript
type EarInteractionEvent = {
  id: string;
  sessionId: string;

  eventType:
    | "POSSIBLE_EAR_ACCESSORY_INTERACTION"
    | "POSSIBLE_HAND_HEAD_INTERACTION"
    | "POSSIBLE_HAND_FACE_INTERACTION";

  timestamp: number;
  startedAt: number;
  endedAt?: number;

  region:
    | "LEFT_EAR"
    | "RIGHT_EAR"
    | "LEFT_TEMPLE"
    | "RIGHT_TEMPLE"
    | "HEAD"
    | "FACE";

  handDetected: boolean;

  leftEarVisible?: boolean;
  rightEarVisible?: boolean;

  earphoneDetectedBefore?: boolean | null;
  earphoneDetectedAfter?: boolean | null;

  verificationPhase:
    | "INITIAL_CHECK"
    | "DURING_INTERVIEW"
    | "PERIODIC_CHECK";

  confidence: number | null;

  evidenceClipId?: string;

  reviewStatus:
    | "PENDING"
    | "CONFIRMED"
    | "DISMISSED";
};
```

Use null when a value is unavailable. Do not invent confidence values.

## 11. NestJS Backend Integration

Integrate with existing session and monitoring modules.

Suggested backend responsibilities:

- Receive interaction events.
- Associate events with the correct monitoring session.
- Store event metadata.
- Store evidence clip references.
- Provide event retrieval for the reviewer dashboard.
- Support reviewer confirmation and dismissal.
- Maintain audit logs.

Do not send raw MediaPipe landmarks for every frame to the backend unless there is a specific requirement. Perform continuous inference locally in the browser and send structured events.

Suggested event names:

- monitoring.hand_near_ear
- monitoring.hand_near_head
- monitoring.hand_near_face
- monitoring.ear_interaction_detected
- monitoring.ear_verification_incomplete
- monitoring.evidence_clip_ready
- monitoring.event_reviewed

Follow the existing naming conventions if the project already has them.

## 12. Human Review Dashboard

The reviewer should be able to:

- See the event type.
- See the timestamp.
- Play the associated evidence clip.
- See whether the interaction involved the left ear, right ear, head or face.
- See the earphone detection result before and after the interaction, when available.
- See whether the ear was visible.
- Confirm the event.
- Dismiss the event.
- Add a reviewer note.

The dashboard must distinguish between:
- Model observation.
- System-generated review flag.
- Human reviewer decision.

Never present an unverified model observation as a confirmed violation.

## 13. Performance Requirements

The feature must not make the browser unusable.

Requirements:

- Reuse initialized MediaPipe instances.
- Do not initialize models repeatedly.
- Avoid running inference on every camera frame if unnecessary.
- Use a scheduler for inference frequency.
- Prevent overlapping inference calls.
- Consider Web Workers where appropriate.
- Handle camera permission failures.
- Handle missing hands and faces.
- Handle low lighting and partial occlusion.
- Support browser cleanup when a session ends.
- Measure actual FPS, inference latency and memory usage.

The application should continue operating if the hand detector temporarily fails.

## 14. Testing Requirements

Test with real webcam recordings and diverse conditions.

### Positive interaction examples

- Hand approaching left ear.
- Hand approaching right ear.
- Hand touching the ear.
- Hand moving around the temple.
- Hand moving through the hair around the ear.
- Hand approaching the side of the head.
- Quick hand movement near the ear.
- Hand obscuring the ear during verification.

### Negative examples

- Candidate scratching their nose.
- Candidate touching their chin.
- Candidate adjusting glasses.
- Candidate brushing hair away from the face.
- Candidate resting their chin on their hand.
- Candidate waving.
- Candidate moving their hand near the camera.
- Normal head turning without hand movement.

### Edge cases

- Ear partially outside camera view.
- Face rotated significantly.
- Both hands visible.
- One hand missing.
- Face landmarks temporarily lost.
- Poor lighting.
- Low-resolution webcam.
- Candidate wearing glasses.
- Long hair covering ears.

Measure:
- Interaction detection precision.
- Interaction detection recall.
- False-positive rate.
- Missed interaction rate.
- Event latency.
- Evidence clip completeness.

Do not claim accuracy until measured on representative test data.

## 15. Privacy and Fairness Requirements

- Inform candidates about webcam analysis and recording.
- Follow applicable consent, privacy and retention requirements.
- Store only the evidence necessary for review.
- Restrict evidence access to authorized reviewers.
- Maintain audit logs.
- Do not infer misconduct from ordinary gestures.
- Do not automatically penalize candidates because an ear is not visible.
- Provide an incomplete or uncertain status when the system cannot reliably inspect a region.
- Consider disability accommodations and camera limitations.

## 16. Implementation Order

Implement the feature incrementally.

### Phase 1: MediaPipe integration

- Check whether Face Landmarker and Hand Landmarker already exist.
- Reuse existing model instances.
- Expose face and hand landmarks to the interaction module.

### Phase 2: Face region estimation

- Estimate both ear-side regions.
- Estimate temples and face region.
- Add visibility and confidence/uncertainty handling.
- Validate the geometry using real webcam images.

### Phase 3: Hand proximity detection

- Calculate distances from hand landmarks to face regions.
- Support both hands.
- Make thresholds configurable.
- Visualize the detected regions and distances for debugging.

### Phase 4: Temporal interaction engine

- Implement the interaction state machine.
- Add persistence and cooldown.
- Handle tracking loss and duplicate events.
- Generate structured interaction observations.

### Phase 5: Guided ear verification integration

- Add the pre-prompt 10-second evidence buffer.
- Add left/right head-turn instructions.
- Run hand-to-ear interaction detection during verification.
- Collect the post-prompt evidence.
- Combine the results with the existing earphone detector.

### Phase 6: Evidence and backend

- Connect interaction events to the rolling video buffer.
- Generate evidence clips.
- Send event metadata to NestJS.
- Persist event and evidence references.

### Phase 7: Reviewer dashboard

- Display flagged interactions.
- Play evidence clips.
- Show related detector observations.
- Implement confirm/dismiss functionality.

### Phase 8: Validation and optimization

- Test positive and negative examples.
- Tune thresholds.
- Measure false positives and false negatives.
- Optimize browser performance.

## 17. Definition of Done

The feature is considered complete when:

1. Both hands can be detected through MediaPipe.
2. Face-relative ear and head regions are estimated.
3. Hand approaches to both ears can be detected.
4. Hand approaches to the head and face can be detected.
5. Interactions are evaluated over time rather than from a single frame.
6. Duplicate alerts are suppressed.
7. The guided ear verification process records relevant interactions.
8. A 10-second pre-event and 10-second post-event evidence clip can be associated with the event.
9. Existing earphone detection continues to work.
10. Events are sent to NestJS and stored.
11. Reviewers can inspect and resolve the flagged events.
12. Uncertain or invisible regions are not treated as confirmed violations.

## 18. Instructions to the Coding Agent

Before writing code:

1. Inspect the existing frontend and backend structure.
2. Identify the existing MediaPipe initialization and webcam processing pipeline.
3. Identify the existing earphone detector and its output format.
4. Identify the existing monitoring event and evidence-recording systems.
5. Reuse existing services, hooks, types and infrastructure.
6. Avoid duplicate MediaPipe initialization or a second independent webcam stream.
7. Propose the implementation plan based on the actual codebase.

Then implement the feature incrementally, keeping existing functionality working.

Do not rewrite the whole application.

**Primary goal:** Detect and preserve evidence of hand interactions near the candidate's ears, head and face during guided ear verification, so a human reviewer can investigate whether an earphone interaction may have occurred.
