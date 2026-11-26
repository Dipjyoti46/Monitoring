/**
 * Headphone check (experimental: model headphone-detection-v1, see
 * models/headphone-detection-v1/MODEL_CARD.md). The custom model runs on a square crop around the
 * candidate's head, not on the whole frame: headphones and earbuds are small in a 640x480 frame,
 * and the model was trained on head crops.
 *
 * The crop is framed like the training crops (models/scripts/build_headphone_dataset.py): face box
 * (forehead to chin) -> whole head (hair, ears) -> a square about twice the head size, centred a
 * quarter of the head size lower so the ears and neck are inside.
 *
 * v1 finds over-ear headphones and headsets. It misses most earbuds and wired earphones, so
 * "none seen" means "none found", never "none worn".
 */
import type { NormalizedBox } from '../mediapipe/landmark-types';
import { iou } from '../yolo/decode';
import type { BoundingBox, Detection, DetectionResult, FrameSize } from '../yolo/types';

/** Crop side in head sizes (training crops: 1.7–2.3 at random). */
export const HEAD_CROP_SCALE = 2.0;
/** Below this the head is too small to check. */
const MIN_CROP_PX = 48;

const clamp = (v: number, min: number, max: number) => Math.min(Math.max(v, min), max);

/** Square crop around the head with this face (normalised box), in whole frame pixels. */
export function headCropRegion(face: NormalizedBox, frame: FrameSize): BoundingBox | null {
  const fx = face.x * frame.width;
  const fy = face.y * frame.height;
  const fw = face.width * frame.width;
  const fh = face.height * frame.height;
  // Face -> whole head, exactly as the training script derives a head from a face box.
  const hx1 = fx - 0.15 * fw;
  const hx2 = fx + fw + 0.15 * fw;
  const hy1 = fy - 0.35 * fh;
  const hy2 = fy + fh + 0.05 * fh;
  const size = Math.max(hx2 - hx1, hy2 - hy1);
  const side = Math.floor(Math.min(HEAD_CROP_SCALE * size, frame.width, frame.height));
  if (!(side >= MIN_CROP_PX)) return null;
  const cx = (hx1 + hx2) / 2;
  const cy = (hy1 + hy2) / 2 + 0.25 * size;
  // Moved inside the frame rather than padded (as in training).
  return {
    x: Math.round(clamp(cx - side / 2, 0, frame.width - side)),
    y: Math.round(clamp(cy - side / 2, 0, frame.height - side)),
    width: side,
    height: side,
  };
}

export type HeadphoneCheck = (
  /** The head crop was analysed. Detections are in frame pixels, highest score first. */
  | { status: 'checked'; region: BoundingBox; detections: Detection[]; best: number | null }
  /** No candidate face to crop around (no face, face module off, or a stale face). */
  | { status: 'no-face' }
) & {
  /** When this check found nothing: the last detection, if it was at most `holdMs` ago. */
  recent?: { score: number; msAgo: number };
};

/**
 * Keeps the last detection visible for `holdMs`, so one missed check (head turned, motion blur,
 * a score just under the threshold) does not make headphones flicker on and off.
 */
export class HeadphoneHold {
  private last: { at: number; score: number } | null = null;

  constructor(private readonly holdMs: number) {}

  update(check: HeadphoneCheck, now: number): HeadphoneCheck {
    if (check.status === 'checked' && check.best !== null) {
      this.last = { at: now, score: check.best };
      return check;
    }
    if (this.last && now - this.last.at <= this.holdMs) {
      return { ...check, recent: { score: this.last.score, msAgo: now - this.last.at } };
    }
    return check;
  }
}

/**
 * Combines several models' results on the same head crop: headphones count if any model finds
 * them. Boxes of the same object (IoU ≥ 0.5) are kept once, with the higher score.
 */
export function mergeResults(results: DetectionResult[]): DetectionResult {
  const merged: Detection[] = [];
  for (const d of results.flatMap((r) => r.detections).sort((a, b) => b.score - a.score)) {
    if (!merged.some((m) => iou(m.box, d.box) >= 0.5)) merged.push(d);
  }
  return {
    ...results[0],
    detections: merged,
    // The models run in parallel: the check takes as long as the slowest.
    timings: results.reduce((slowest, r) => (r.timings.inferenceMs > slowest.inferenceMs ? r.timings : slowest), results[0].timings),
  };
}

export function headphoneCheck(result: DetectionResult): HeadphoneCheck {
  if (!result.region) throw new Error('The headphone check needs the analysed head region');
  return {
    status: 'checked',
    region: result.region,
    detections: result.detections,
    best: result.detections[0]?.score ?? null,
  };
}
