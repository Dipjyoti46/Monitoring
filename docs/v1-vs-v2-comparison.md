# v1 (Florence-2) vs v2 (YOLO26n + MediaPipe + headphone model)

- **v1** (branch `V1`) runs Microsoft Florence-2-base on the NestJS backend through Transformers.js
  and ONNX Runtime. Frames are uploaded to it one at a time, and it checks headphones and
  earphones only.
- **v2** (this branch) runs everything in the browser:
  - YOLO26n for people and phones;
  - MediaPipe for faces, hands and pose;
  - the experimental custom headphone model on a crop around the head.

**Measured on 2026-11-24** on one laptop: Intel i5-13500HX, NVIDIA RTX 4050 Laptop (6 GB), 16 GB
RAM, plugged in. Both versions got the **same 640×480 frames** of the five test photos. The
script is [`frontend/e2e/run-power.mjs`](../frontend/e2e/run-power.mjs), and the raw results are
in `frontend/e2e/artifacts/power-*.json`.

## At a glance

| | v1 on GPU | v1 on CPU | **v2 on GPU** | **v2 on CPU** |
| --- | --- | --- | --- | --- |
| **Time for one headphone answer** | 1.8 s (1.3–2.2) | 6.5 s (4.8–7.0) | **30 ms** | **49 ms** |
| Headphone answers per second | 0.57 | 0.17 | 2.0 (set by its 500 ms interval) | 2.0 |
| **Extra power above idle** (CPU + NVIDIA GPU) | 34 W | 57 W | **18 W** | **30 W** |
| **Energy per headphone answer** | 60 J | 335 J | **≤ 9 J** | **≤ 15 J** |
| Detection energy per hour, as a share of this laptop's 47 Wh battery | 73% | over 100% | **39%** | **63%** |
| Memory | 0.8 GB (backend process) | 2.3 GB | 1.8 GB (whole browser) | 1.4 GB |
| Model download | 1.1 GB | 1.1 GB | **37 MB** (+ runtimes ~10–20 MB) | 37 MB |
| Start-up | 3.5–3.8 s model load | 3.5 s | 2–13 s for page + five models | 2 s |
| Where it runs | server (frames uploaded) | server | **candidate's browser** | browser |
| What it checks | headphones, earphones | same | people, phones, faces (incl. photo/screen), liveness, head direction, hands, body, headphones | same |

Notes on the table:

- **"≤" for v2:** its power covers all five models (about 19 analyses a second), not only the
  headphone check. So the energy per headphone answer is an upper bound.
- **The battery row is detection only.** The screen and the rest of the laptop come on top.
- **v2 GPU and CPU used the same frame rates.** The CPU path costs more power because the
  processor does all the work.

## How the two compare

- **Speed:** a v2 headphone check is **about 60× faster on GPU** (1.8 s → 30 ms) and **about 130×
  faster on CPU** (6.5 s → 49 ms). v2 answers every 0.5 s. v1 answers every 1.8 s on GPU and every
  6.5 s on CPU, because its frontend waits for each answer.
- **Power:** v2 does far more (five models instead of one), yet draws **about half the extra
  power** (GPU 18 vs 34 W, CPU 30 vs 57 W). Per headphone answer that is **7× less energy on GPU
  and 23× less on CPU**.
- **Size:** v2 downloads **30× less** (37 MB vs 1.1 GB). It needs no server for detection, and no
  frames leave the browser.
- **Caution:** v1 is more cautious. When unsure it answers UNCERTAIN; v2 reports a score or
  "none found" (see accuracy below).
- **Neither is light on a laptop battery at the current rates.** v2's cost scales with how often
  each model runs, so adaptive intervals (roadmap phase 7) are the next big saving: for example,
  people and phones once a second and the headphone check every 2 s.

## Accuracy on the same 640×480 frames

| Photo | v1 (GPU and CPU agree) | v2 headphone model |
| --- | --- | --- |
| Over-ear headphones on the ears | ✅ HEADPHONES_DETECTED | ✅ detected (0.60 GPU / 0.38 CPU) |
| Over-ear headphones around the neck | ✅ HEADPHONES_DETECTED | ✅ detected (0.87) |
| Wired earphones, frontal | ⚠️ UNCERTAIN | ❌ none found |
| Wired earphones, side view | ⚠️ UNCERTAIN | ❌ none found |
| No headphones | ⚠️ UNCERTAIN (v1's own 640×360 test said NO ACCESSORIES) | ✅ none found |

- **Agreement and difference:** both find over-ear headphones. Neither confirms wired earphones.
  v1 says so (UNCERTAIN), while v2 says "none found", with a note that earbuds are often missed.
- **v1's caution is frequent:** on the bare-head photo, v1 also answered UNCERTAIN on these frames.
- **v2's score depends on framing:** it varies with the exact head crop (0.60 vs 0.38 on the same
  photo, from small differences between the GPU and CPU face boxes). Both are above the 0.35
  threshold.
- **The test set is small:** five photos say little about accuracy. Real webcam recordings are
  needed (headphone model v2).

## Mobile (estimated, not measured)

No phone was available, so this section is reasoning, not measurement.

- **v1 cannot run on a phone.** It is a Node server. Even ported to the phone's browser:
  - its 1.1 GB model is beyond what mobile browsers give one page;
  - this fast laptop CPU already needs 6.5 s and 57 W per answer, and a phone CPU is several
    times slower, which means tens of seconds per answer.

  On mobile, v1 therefore means **the phone uploads frames and a server runs Florence**. The phone
  only spends power on the camera and the upload, but the server spends about 1.8 s of GPU time
  per frame per candidate. That is the server cost v2 was designed to avoid.
- **v2 is built to run on the device.** MediaPipe's models are made for phones, and YOLO26n is
  the smallest YOLO (2.4 M parameters for the headphone model). Expect each check to take about
  **2–5× the laptop CPU times** on a mid-range phone: headphone check about 0.1–0.25 s, people and
  phones about 0.25–0.6 s.
  - At today's rates (about 19 analyses a second), a phone would be busy all the time, heat up
    and drain quickly.
  - For phones, the intervals must adapt (roadmap phase 7). Running each model 2–4× less often
    cuts the work, and the power, roughly in proportion.
- **Phone power needs a real device.** Measure on an Android phone over 30 minutes with the same
  scene, using Chrome's battery stats (`adb shell dumpsys batterystats`) or the battery level
  before and after.

## Method and limits

- **Power measured:**
  - CPU package, from Windows' Intel RAPL "Energy Meter" counter. That covers the cores and the
    Intel graphics.
  - NVIDIA GPU, from `nvidia-smi`.
  - Both were sampled once a second over 60 s (120 s for v1 on CPU), and the idle baseline taken
    just before the runs was subtracted: 14.8 W CPU, 8.3 W GPU.
  - The screen, Wi-Fi and the rest of the laptop are not included.
- **v1 setup:** v1 ran from a separate checkout of branch `V1`, using the Florence-2-base fp32
  model already on disk. It was offline, used DirectML (on the NVIDIA GPU) or the CPU, and got one
  frame at a time like its frontend.
- **v2 setup:** v2 ran in Edge with a fake webcam showing the on-ears photo and all modules on:
  YOLO every 400 ms, face every 150 ms, hands every 200 ms, pose every 400 ms, headphones every
  500 ms. WebGPU used the NVIDIA GPU.
- **Noise:** the laptop was in normal use (browsers, VS Code), so each figure carries a few watts
  of noise. Later, another program started using the NVIDIA GPU (about 99 W). A run of v2 with
  hands and pose switched off, and a second idle reading, were affected and are not used. For
  cleaner numbers, close other apps and run the script again.
- **Hardware:** this is a high-performance laptop chip, measured plugged in. On battery, Windows
  slows it down, so times rise and power falls.
