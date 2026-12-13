# Parity check: does M's port give the same results as the reference pipeline?

`expected.json` holds v8's output on the 10 images in `images/`. It was made by `make_expected.py`
with onnxruntime 1.32 (Python), using exactly the browser pipeline:

1. letterbox into a 640×640 square: uniform scale, centred, grey padding 114;
2. float32 NCHW, values divided by 255;
3. decode the `[1,300,6]` output;
4. boxes back to image pixels;
5. headphones from 0.35, earbuds from 0.25.

## Images

Person-level head crops from v8's held-out test split. No image was used in training.

| File | Truth | v8 result (expected.json) |
| --- | --- | --- |
| `headphones_1.jpg` | wearing headphones | headphones 0.83 |
| `headphones_2.jpg` | wearing headphones | headphones 0.84 |
| `headphones_3.jpg` | wearing headphones | headphones 0.75 |
| `earbuds_1.jpg` | wearing earbuds | **nothing found (a real v8 miss; the port must also find nothing)** |
| `earbuds_2.jpg` | wearing earbuds | earbuds 0.63 |
| `earbuds_3.jpg` | wearing earbuds | earbuds 0.77 |
| `earbuds_4.jpg` | wearing earbuds | earbuds 0.58 |
| `none_1.jpg` | not wearing | nothing found |
| `none_2.jpg` | not wearing | nothing found |
| `none_3.jpg` | not wearing | nothing found |

## How to run it in M

1. Copy `images/` to `Frontend/public/dev/headphone-parity/` and `expected.json` beside it. These
   are dev-only files; exclude them from production builds, or delete them after M1.
2. Make a dev-only page or route, shown only when `import.meta.env.DEV`. For each image:
   - load it into an `<img>`;
   - `await createImageBitmap(img)`;
   - call the M detector with the **whole image as the region**;
   - compare with `expected.json`.
3. Pass criteria, per image:
   - `found` is the same;
   - when found, the best `label` is the same;
   - the best box is within **2 px** on each edge (`box_xyxy` = x1, y1, x2, y2 in image pixels);
   - the best score is within **0.02**.
4. Show a table: PASS or FAIL per image, with expected and actual values. Record the outcome in
   `../RESULTS.md`.

`rows` in `expected.json` lists every output row from 0.05, below the app's thresholds too. It is
there to help debug a near miss: for example, a score of 0.24 against an expected 0.26 means a
resize difference, not a decode bug.

**If it fails:**
- Check the letterbox first (scale, rounding, floor of left and top, pad 114).
- Then the channel order: **RGB**, not BGR. Canvas `getImageData` gives RGBA.
- Then the box back-mapping: `(v - left) / scale`.
- The browser resizes with the canvas's own smoothing, not OpenCV's `INTER_LINEAR`. Small score
  differences on images that need a big enlargement (`earbuds_1.jpg` is 256 px) are normal. A
  different decision is not.

## Regenerating

```bash
pip install numpy opencv-python onnxruntime
python parity/make_expected.py      # run from the headphone-v8-for-M folder
```

## Attribution

The images are crops from the Roboflow Universe dataset **"Headphone-Earphone-Detection v2"**
(version 3, by *just-a-guy*), licensed **CC BY 4.0**. The underlying photos are from Unsplash and
Pexels.

| File | Source image in the dataset |
| --- | --- |
| headphones_1.jpg | airiz-UgBC3IMkSks-unsplash |
| headphones_2.jpg | dushawn-jovic-cruUfe5g1Zk-unsplash |
| headphones_3.jpg | kelly-sikkema-_-TwILDnZSU-unsplash |
| earbuds_1.jpg | anthony-wade-zAsTfuDPB14-unsplash |
| earbuds_2.jpg | designtoasty-oNIAZDX82mQ-unsplash |
| earbuds_3.jpg | onur-binay-u4_hfzNH68k-unsplash |
| earbuds_4.jpg | pexels-ketut-subiyanto-4126810 |
| none_1.jpg | alex-suprun-ZHvM3XIOHoE-unsplash |
| none_2.jpg | ayo-ogunseinde-sibVwORYqs0-unsplash |
| none_3.jpg | christin-hume-ipu63PrkHNc-unsplash |
