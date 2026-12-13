# Headphone and earbud detection (v8) for M: handoff folder

**To the agent:** this folder holds everything you need to add earbud and headphone detection to
M. M is the proctoring app this folder sits in: `Frontend/` (React + Vite + Tauri) and `Backend/`
(Express + socket.io + Mongo + Redis). The model was trained and tested in a separate repo, which
you do not have. Everything you need from it is copied here.

## Read in this order

1. **[CONTEXT.md](CONTEXT.md):** the rules you must not break, what M looks like, what v8 can and
   cannot do, and lessons already learned. Read it in full.
2. **[PLAN.md](PLAN.md):** the full design: decisions, architecture, every file to add or change,
   data contracts, verification and risks.
3. **[TASKS.md](TASKS.md):** the ordered checklist. Start at the first unticked task, tick tasks as
   you finish them, and add notes when something differs from the plan.
4. **[reference-src/README.md](reference-src/README.md):** which demo file ports to which M file,
   and what to keep or drop.

## What is in this folder

```
headphone-v8-for-M/
├── README.md            ← you are here
├── CONTEXT.md           ← rules + facts about M + facts about the model
├── PLAN.md              ← the full plan
├── TASKS.md             ← checklist / progress log (update it)
├── RESULTS.md           ← parity, calibration, performance, live-test results (fill it in)
├── assets/              ← runtime files to COPY into Frontend/public/ (do not serve from here)
│   ├── models/headphones-v8-640-fp32.onnx          → Frontend/public/models/
│   ├── mediapipe/face_landmarker/face_landmarker.task → Frontend/public/mediapipe/face_landmarker/
│   └── SHA256SUMS.txt
├── model/               ← v8 model card + metrics (read-only)
├── reference-src/       ← the demo's TypeScript, to PORT to plain JS (read-only)
│   ├── yolo/            letterbox, decode (YOLO26 [1,300,6]), worker, client, specs
│   ├── analysis/        head crop, ear check logic, specs
│   ├── mediapipe/       head pose (yaw), landmark box, FaceLandmarker setup, specs
│   ├── components/      EarCheckDialog.tsx (UI reference)
│   ├── config/          thresholds and why
│   └── evidence/        (not needed; M uploads instead)
└── parity/              ← 10 test images + expected.json: proves the port matches the reference
    ├── images/
    ├── expected.json
    ├── make_expected.py
    └── README.md
```

## The feature in one paragraph

At the end of setup, after CALIB_B and before the test starts, the student does a guided **ear
check**:
- they look at the camera, then turn right, then turn left;
- FaceLandmarker finds each ear, and v8 checks an ear close-up and a head crop cut from the
  1280×720 frame;
- every close-up is uploaded for the recruiter.

During the test (room_center), a light **watch** runs v8 on the student's head every 3 s and records
a timed finding when a device is seen in 2 of 3 checks. Findings go into the proctoring report and
the recruiter's review checklist. **The student is never shown a result, and nothing ever blocks the
test.**

## How to start

1. Read CONTEXT.md and PLAN.md.
2. Check that M still matches CONTEXT.md §2. The files and names it lists should exist; if any have
   moved, note it in TASKS.md.
3. Do TASKS.md in order, starting with **M1** (assets → port → ORT check → unit tests → parity page
   → dev overlay).
4. Stop and ask the developer in the cases CONTEXT.md §1 rule 9 lists: an onnxruntime upgrade, a
   change to a decision, the evidence VPS, git commits.

## Facts you will need often

| | |
| --- | --- |
| Model file | `assets/models/headphones-v8-640-fp32.onnx`, 9,865,096 bytes, SHA-256 `14d310f056e66b0fe2289c99559c9b0e657504f423ab910ffd470ab6ac7920f7` |
| Input / output | `images` `[1,3,640,640]` float32 RGB 0..1, letterbox grey 114 → `output0` `[1,300,6]` (x1, y1, x2, y2, score, class), **no NMS** |
| Classes | 0 `headphones`, 1 `earbuds` |
| Thresholds | headphones **0.35**, earbuds **0.25** |
| Feed it | a square **head crop** (2× head, centred ¼ head lower) or an **ear close-up** (1.0 face height). Never the whole frame |
| FaceLandmarker | `assets/mediapipe/face_landmarker/face_landmarker.task`, 3,758,596 bytes, SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| Yaw sign | yaw > 0 = head turned to the student's **left** |
