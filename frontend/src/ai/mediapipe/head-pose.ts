/**
 * Head orientation from MediaPipe's facial transformation matrix (4x4, maps the canonical face
 * model into camera space). Angles come from direction vectors instead of an Euler
 * decomposition, so there is no rotation-order ambiguity:
 *
 *   forward = R · (0, 0, 1)   the direction the face points (out of the nose)
 *   up      = R · (0, 1, 0)   the top of the head
 *
 * Conventions are from the CANDIDATE's point of view, on unmirrored camera frames:
 *   yaw   > 0  head turned to the candidate's LEFT   (nose towards the image's right edge)
 *   pitch > 0  looking DOWN
 *   roll  > 0  head tilted towards the candidate's LEFT shoulder
 *
 * Calibrated on real photos (LandmarkCheckPage): the matrix data is column-major and camera space
 * is x → image right, y → up, z → towards the camera. A face turned to the candidate's left
 * points towards +x, a face looking down points towards -y, and a head tilted towards the
 * candidate's left shoulder has its top towards +x. See head-pose.spec.ts for the real matrices.
 */

export interface HeadPose {
  yaw: number;
  pitch: number;
  roll: number;
}

/** Sign calibration from camera-space vectors to the conventions above. */
export const HEAD_POSE_SIGNS = { yaw: 1, pitch: -1, roll: 1 };

type Vec3 = [number, number, number];

/** MediaPipe's Matrix.data is column-major: element (row r, column c) is data[c * 4 + r]. */
function rotate(m: ArrayLike<number>, v: Vec3): Vec3 {
  const at = (r: number, c: number) => m[c * 4 + r];
  return [
    at(0, 0) * v[0] + at(0, 1) * v[1] + at(0, 2) * v[2],
    at(1, 0) * v[0] + at(1, 1) * v[1] + at(1, 2) * v[2],
    at(2, 0) * v[0] + at(2, 1) * v[1] + at(2, 2) * v[2],
  ];
}

const DEG = 180 / Math.PI;

export function headPoseFromMatrix(matrix: ArrayLike<number>): HeadPose {
  if (matrix.length !== 16) throw new RangeError(`Expected a 4x4 matrix, got ${matrix.length} values`);
  const [fx, fy, fz] = rotate(matrix, [0, 0, 1]);
  const [ux, uy] = rotate(matrix, [0, 1, 0]);
  return {
    yaw: HEAD_POSE_SIGNS.yaw * Math.atan2(fx, fz) * DEG,
    pitch: HEAD_POSE_SIGNS.pitch * Math.atan2(fy, Math.hypot(fx, fz)) * DEG,
    roll: HEAD_POSE_SIGNS.roll * Math.atan2(ux, uy) * DEG,
  };
}

export type HeadDirection = 'forward' | 'left' | 'right' | 'down' | 'up';

export interface HeadDirectionThresholds {
  /** |yaw| beyond this (degrees) = turned left/right. */
  yaw: number;
  /** pitch beyond this = looking down. */
  down: number;
  /** pitch below minus this = looking up. */
  up: number;
  /** Degrees an angle must come back past the threshold before the direction changes again. */
  hysteresis: number;
}

export const DEFAULT_HEAD_THRESHOLDS: HeadDirectionThresholds = { yaw: 25, down: 20, up: 25, hysteresis: 5 };

/**
 * Coarse head direction with hysteresis, so a head held near a threshold does not flicker.
 * Turning (yaw) takes priority over looking down.
 */
export function classifyHeadDirection(
  pose: HeadPose,
  thresholds: HeadDirectionThresholds = DEFAULT_HEAD_THRESHOLDS,
  previous: HeadDirection = 'forward',
): HeadDirection {
  const keep = (direction: HeadDirection) => (previous === direction ? thresholds.hysteresis : 0);
  if (pose.yaw > thresholds.yaw - keep('left')) return 'left';
  if (pose.yaw < -(thresholds.yaw - keep('right'))) return 'right';
  if (pose.pitch > thresholds.down - keep('down')) return 'down';
  if (pose.pitch < -(thresholds.up - keep('up'))) return 'up';
  return 'forward';
}

/** Exponential smoothing of head angles across frames (alpha = weight of the newest frame). */
export class HeadPoseSmoother {
  private state: HeadPose | null = null;

  constructor(private readonly alpha = 0.5) {}

  push(pose: HeadPose): HeadPose {
    const s = this.state;
    this.state = s
      ? {
          yaw: s.yaw + this.alpha * (pose.yaw - s.yaw),
          pitch: s.pitch + this.alpha * (pose.pitch - s.pitch),
          roll: s.roll + this.alpha * (pose.roll - s.roll),
        }
      : { ...pose };
    return this.state;
  }

  reset(): void {
    this.state = null;
  }
}
