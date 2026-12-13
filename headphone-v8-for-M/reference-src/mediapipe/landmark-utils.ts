import type { NormalizedBox } from './landmark-types';

/** Bounding box of flat landmarks (stride 3 or 4), clamped to the frame (0–1). */
export function landmarkBox(landmarks: ArrayLike<number>, stride: number, minVisibility = 0): NormalizedBox {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i + 1 < landmarks.length; i += stride) {
    if (stride >= 4 && landmarks[i + 3] < minVisibility) continue;
    minX = Math.min(minX, landmarks[i]);
    maxX = Math.max(maxX, landmarks[i]);
    minY = Math.min(minY, landmarks[i + 1]);
    maxY = Math.max(maxY, landmarks[i + 1]);
  }
  if (!Number.isFinite(minX)) return { x: 0, y: 0, width: 0, height: 0 };
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const x = clamp(minX);
  const y = clamp(minY);
  return { x, y, width: clamp(maxX) - x, height: clamp(maxY) - y };
}

/** Grows a box by `factor` of its size on every side. */
export function expandBox(box: NormalizedBox, factor: number): NormalizedBox {
  return {
    x: box.x - box.width * factor,
    y: box.y - box.height * factor,
    width: box.width * (1 + 2 * factor),
    height: box.height * (1 + 2 * factor),
  };
}

export function boxesOverlap(a: NormalizedBox, b: NormalizedBox): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

/** Pose landmark indices used for simple body checks (MediaPipe Pose topology). */
export const POSE = {
  nose: 0,
  leftShoulder: 11,
  rightShoulder: 12,
  leftHip: 23,
  rightHip: 24,
} as const;

export interface ShoulderLine {
  /** Degrees from level; positive when the candidate's left shoulder is higher. */
  tilt: number;
  /** The candidate's left shoulder appears on the image's left: they face away from the camera. */
  facingAway: boolean;
  /** Shoulder width as a fraction of the frame width (small = side-on, tilt unreliable). */
  width: number;
}

/**
 * The line between the shoulders. Null when either shoulder is not visible enough.
 * In an unmirrored frame, a candidate facing the camera has their left shoulder on the image's
 * right; if it is on the left they are seen from behind (a naive tilt would read ~180°).
 */
export function shoulderLine(
  landmarks: ArrayLike<number>,
  aspectRatio: number,
  minVisibility = 0.5,
): ShoulderLine | null {
  const at = (i: number) => ({ x: landmarks[i * 4], y: landmarks[i * 4 + 1], v: landmarks[i * 4 + 3] });
  const left = at(POSE.leftShoulder);
  const right = at(POSE.rightShoulder);
  if (left.v < minVisibility || right.v < minVisibility) return null;
  const dx = (left.x - right.x) * aspectRatio;
  const facingAway = dx < 0;
  const leftHigher = right.y - left.y;
  const tilt = (Math.atan2(facingAway ? -leftHigher : leftHigher, Math.abs(dx)) * 180) / Math.PI;
  return { tilt, facingAway, width: Math.abs(left.x - right.x) };
}

/** Fraction of the given pose landmarks that are visible and inside the frame. */
export function visibleFraction(landmarks: ArrayLike<number>, indices: readonly number[], minVisibility = 0.5): number {
  if (indices.length === 0) return 0;
  let visible = 0;
  for (const i of indices) {
    const x = landmarks[i * 4];
    const y = landmarks[i * 4 + 1];
    const v = landmarks[i * 4 + 3];
    if (v >= minVisibility && x >= 0 && x <= 1 && y >= 0 && y <= 1) visible++;
  }
  return visible / indices.length;
}
