# Model card: `headphone-detection-v1v5`

**Status: experimental, built from models trained on public data only.** It is
`headphone-detection-v1` (steady over-ear detection) and `headphone-detection-v5` (two classes,
headphones and earbuds) **fused into one ONNX file**: one model, one input, one output, one call.
Nothing was retrained. It is in the app as "v1 + v5 in one model". It is **not the default until it
is confirmed on a live webcam** (v4 looked good on tests and failed there).

| | |
| --- | --- |
| Architecture | 2 × YOLO26n in one graph (`scripts/fuse_headphone_models.py --second v5`), ONNX opset 17 |
| Input / output | Square head crop letterboxed to 640×640. Output `[1, 600, 6]`: v5's 300 boxes at 640, v1's 300 boxes from the crop resized to 416 inside the graph, scaled back to 640 |
| Classes | 0 `headphones` (v5's over-ear/on-ear/headsets, and every v1 box), 1 `earbuds` (v5) |
| Thresholds in the app | headphones 0.35, earbuds 0.2 |
| Files | `yolo26n-headphones-v1v5-640-fp32.onnx` (19.6 MB), SHA-256 in `registry.json`; `metrics.json` |
| Parts | [`headphone-detection-v1`](../headphone-detection-v1/MODEL_CARD.md), [`headphone-detection-v5`](../headphone-detection-v5/MODEL_CARD.md) |

## Why v1 + v5

- **v5** brings earbuds as their own class and robustness to webcam quality. It names the device
  in the app ("earbuds (0.74)", "headphones (0.82)").
- **v1** is the steady detector of over-ear headphones on the ears. On the test photo, cut into
  head crops of 250–290 px at three heights, v1 scored 0.58–0.80, where v5 scored 0.18–0.60 and
  v3 0.32–0.65. In the app's 290 px crop, v5 and v3 found nothing and v1 found 0.64.

## Check against v1 and v5 run separately

On v3's 2,488 held-out test crops at threshold 0.35, the fused model makes the **same decision on
99.8%** of them. The median score difference is 0; small differences come from the in-graph
resize to 416.

## Results (held-out test; v1 + v5 with earbuds from 0.2)

| Test images | n | v1 + v3 (before) | **v1 + v5** |
| --- | --- | --- | --- |
| Worn headphones (Open Images) | 27 | 85% | **93%** |
| …webcam quality | 27 | 78% | **85%** |
| Over-ear headphones (Roboflow), webcam quality | 82 | 83% | **88%** |
| Real-world earbuds (LVIS) | 246 | 57% | **61%** |
| …webcam quality | 246 | 46% | **51%** |
| Worn earbuds (Roboflow), webcam quality | 9 | 44% | **67%** |
| False alarms: heads, easy / hard | 626 / 1,304 | 7% / 3% | 11% / 3% |
| …webcam quality | | 8% / 4% | 9% / 4% |
| False alarms: other LVIS photos | 60 | 27% | 25% |

The in-app results are in `docs/architecture.md`. v1 + v3 + v5 together would find a few more
earbuds (67%, webcam 58%) with more false alarms (11–12% / 4–5%, LVIS 30%) and a third network.

## Limitations

- About 40% of real-world earbuds are still missed (half at webcam quality).
- v1's boxes are labelled "headphones". In the rare case v1 finds an earbud, the type shown is
  wrong, but it still counts as a device.
- v5's limitations apply: CLIP-made labels are about 93% right, and it was trained on photos and
  simulated webcam frames.

## Reproduce

```bash
cd models
.venv/Scripts/python -I scripts/fuse_headphone_models.py --second v5
```
