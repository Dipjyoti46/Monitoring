import type { Letterbox } from './letterbox';
import type { DecodeOptions, Detection, FrameSize } from './types';

/** Values per row of YOLO26's end-to-end output: x1, y1, x2, y2, score, class. */
export const END2END_ROW = 6;

/**
 * Decodes YOLO26's NMS-free output `[1, N, 6]` into detections in frame pixels.
 * Boxes come in letterboxed input pixels; the padding and scale are undone and boxes clamped to
 * the frame. Rows are already one per object (no NMS needed). Sorted by score, highest first.
 */
export function decodeEnd2End(
  output: Float32Array,
  letterbox: Letterbox,
  frame: FrameSize,
  classes: readonly string[],
  options: DecodeOptions,
): Detection[] {
  if (output.length % END2END_ROW !== 0) {
    throw new RangeError(`Output length ${output.length} is not a multiple of ${END2END_ROW}`);
  }
  const include = options.includeLabels ? new Set(options.includeLabels) : null;
  const detections: Detection[] = [];

  for (let row = 0; row < output.length; row += END2END_ROW) {
    const score = output[row + 4];
    const classId = Math.round(output[row + 5]);
    const label = classes[classId] ?? `class ${classId}`;
    if (include && !include.has(label)) continue;
    const minScore = options.classMinScores?.[label] ?? options.minScore;
    if (!(score >= minScore)) continue;

    const x1 = clamp((output[row] - letterbox.left) / letterbox.scale, 0, frame.width);
    const y1 = clamp((output[row + 1] - letterbox.top) / letterbox.scale, 0, frame.height);
    const x2 = clamp((output[row + 2] - letterbox.left) / letterbox.scale, 0, frame.width);
    const y2 = clamp((output[row + 3] - letterbox.top) / letterbox.scale, 0, frame.height);
    if (x2 - x1 < 1 || y2 - y1 < 1) continue;

    detections.push({
      classId,
      label,
      score,
      box: { x: x1, y: y1, width: x2 - x1, height: y2 - y1 },
    });
  }
  return detections.sort((a, b) => b.score - a.score);
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

/** Intersection over union of two boxes. */
export function iou(a: { x: number; y: number; width: number; height: number }, b: typeof a): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}
