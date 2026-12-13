# Results

Fill this in as the work goes. These results decide whether v8 stays switched on in M, and they go
back into the training repo's v8 model card (its "IN-APP" section).

## 1. Parity (PLAN §9.1)

Date: · onnxruntime-web: · provider: · machine:

| Image | Expected | Actual | Box Δ (px, max edge) | Score Δ | PASS / FAIL |
| --- | --- | --- | --- | --- | --- |
| headphones_1 | headphones 0.83 | | | | |
| headphones_2 | headphones 0.84 | | | | |
| headphones_3 | headphones 0.75 | | | | |
| earbuds_1 | nothing | | | | |
| earbuds_2 | earbuds 0.63 | | | | |
| earbuds_3 | earbuds 0.77 | | | | |
| earbuds_4 | earbuds 0.58 | | | | |
| none_1 | nothing | | | | |
| none_2 | nothing | | | | |
| none_3 | nothing | | | | |

## 2. Crop calibration (PLAN §9.2)

`FACE_DETECTION_TO_LANDMARK_BOX` = · frames compared: · side agreement: · centre agreement:

Notes (ears and neck inside the crop? room_center face at the top of the picture?):

## 3. Performance, packaged app (PLAN §9.4)

Machine: · camera resolution actually delivered:

| Measure | Value |
| --- | --- |
| Provider (WebGPU / WASM), threads | |
| Model load (ms) | |
| Inference median / p95 (ms) | |
| Main-thread long tasks added by the watch | |
| Person-check look time, before / after (ms) | |
| CPU during the test, before / after | |

## 4. Live functional test (PLAN §9.3)

Date: · lighting: · camera: · flow: room_center

| Case | Ear check: verdict, best score, view (5 runs) | In-test: events in 2 min (5 runs) | Pass bar met? |
| --- | --- | --- | --- |
| Over-ear headphones | | | |
| Headphones around the neck | | | (record only) |
| White wireless earbuds | | | (record only) |
| Black wired earbuds | | | (record only) |
| Black wired earbuds, window behind | | | (record only) |
| Nothing worn: 10 ear checks | | — | ≤ 1 false `device-found` |
| Nothing worn: 30-minute test | — | | 0 events |
| Earrings / glasses / long hair / hood | | | |

Do the ear-check photos show the earbud to a person, even where the model missed it?

## 5. Threshold changes (only if a pass bar failed)

| Date | Setting | From → to | Why (which result) |
| --- | --- | --- | --- |
