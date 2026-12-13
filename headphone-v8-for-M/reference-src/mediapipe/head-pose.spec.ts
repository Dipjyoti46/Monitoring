import { describe, expect, it } from 'vitest';
import { classifyHeadDirection, headPoseFromMatrix, HeadPoseSmoother } from './head-pose';

// Real facial transformation matrices from MediaPipe Face Landmarker (LandmarkCheckPage, GPU),
// column-major, with the ground truth of each photo.
const REAL = {
  // Frontal studio portrait (no-accessory.jpg).
  frontal: [0.993, 0.016, -0.114, 0, 0, 0.991, 0.134, 0, 0.115, -0.133, 0.984, 0, 1.145, 8.748, -51.282, 1],
  // Woman looking down at the phone in her hand (phone-in-hand-webcam.jpg).
  lookingDown: [0.97, -0.161, 0.183, 0, 0.006, 0.766, 0.643, 0, -0.244, -0.622, 0.744, 0, 1.557, 15.088, -61.768, 1],
  // Man with his head turned to HIS right, nose towards the image's left (headphones-around-neck.jpg).
  turnedRight: [0.618, 0.276, 0.736, 0, -0.237, 0.958, -0.161, 0, -0.749, -0.075, 0.658, 0, -6.636, 1.673, -28.809, 1],
  // The same photo mirrored: now turned to his left.
  turnedLeftMirrored: [0.632, -0.262, -0.729, 0, 0.222, 0.963, -0.153, 0, 0.742, -0.065, 0.667, 0, 6.753, 1.737, -28.841, 1],
};

describe('headPoseFromMatrix (real MediaPipe matrices)', () => {
  it('frontal face: near-zero angles, facing forward', () => {
    const pose = headPoseFromMatrix(REAL.frontal);
    expect(Math.abs(pose.yaw)).toBeLessThan(10);
    expect(Math.abs(pose.pitch)).toBeLessThan(10);
    expect(classifyHeadDirection(pose)).toBe('forward');
  });

  it('looking down at a phone: positive pitch', () => {
    const pose = headPoseFromMatrix(REAL.lookingDown);
    expect(pose.pitch).toBeGreaterThan(30);
    expect(classifyHeadDirection(pose)).toBe('down');
  });

  it("head turned to the candidate's right: negative yaw", () => {
    const pose = headPoseFromMatrix(REAL.turnedRight);
    expect(pose.yaw).toBeLessThan(-40);
    expect(classifyHeadDirection(pose)).toBe('right');
  });

  it('mirroring the photo flips the yaw sign with the same magnitude', () => {
    const original = headPoseFromMatrix(REAL.turnedRight);
    const mirrored = headPoseFromMatrix(REAL.turnedLeftMirrored);
    expect(mirrored.yaw).toBeGreaterThan(40);
    expect(Math.abs(mirrored.yaw + original.yaw)).toBeLessThan(3);
    expect(classifyHeadDirection(mirrored)).toBe('left');
  });

  it('rejects anything but a 4x4 matrix', () => {
    expect(() => headPoseFromMatrix([1, 0, 0, 1])).toThrow(RangeError);
  });
});

describe('headPoseFromMatrix (synthetic rotations)', () => {
  /** Column-major 4x4 from a 3x3 rotation given as rows. */
  const columnMajor = (r: number[][]) => [
    r[0][0], r[1][0], r[2][0], 0,
    r[0][1], r[1][1], r[2][1], 0,
    r[0][2], r[1][2], r[2][2], 0,
    0, 0, -50, 1,
  ];
  const rad = (deg: number) => (deg * Math.PI) / 180;

  it('rotation about the vertical axis is pure yaw', () => {
    const a = rad(30); // forward vector towards +x (image right) = turned to the candidate's left
    const pose = headPoseFromMatrix(
      columnMajor([
        [Math.cos(a), 0, Math.sin(a)],
        [0, 1, 0],
        [-Math.sin(a), 0, Math.cos(a)],
      ]),
    );
    expect(pose.yaw).toBeCloseTo(30, 5);
    expect(pose.pitch).toBeCloseTo(0, 5);
    expect(pose.roll).toBeCloseTo(0, 5);
  });

  it('rotation about the horizontal axis is pure pitch', () => {
    const a = rad(25); // third column (0, -sin, cos): forward vector towards -y = looking down
    const pose = headPoseFromMatrix(
      columnMajor([
        [1, 0, 0],
        [0, Math.cos(a), -Math.sin(a)],
        [0, Math.sin(a), Math.cos(a)],
      ]),
    );
    expect(pose.pitch).toBeCloseTo(25, 5);
    expect(pose.yaw).toBeCloseTo(0, 5);
  });

  it('rotation about the viewing axis is pure roll', () => {
    const a = rad(15); // top of the head towards +x = towards the candidate's left shoulder
    const pose = headPoseFromMatrix(
      columnMajor([
        [Math.cos(a), Math.sin(a), 0],
        [-Math.sin(a), Math.cos(a), 0],
        [0, 0, 1],
      ]),
    );
    expect(pose.roll).toBeCloseTo(15, 5);
    expect(pose.yaw).toBeCloseTo(0, 5);
  });
});

describe('classifyHeadDirection', () => {
  it('uses hysteresis so a head near the threshold does not flicker', () => {
    expect(classifyHeadDirection({ yaw: 23, pitch: 0, roll: 0 }, undefined, 'forward')).toBe('forward');
    expect(classifyHeadDirection({ yaw: 23, pitch: 0, roll: 0 }, undefined, 'left')).toBe('left');
    expect(classifyHeadDirection({ yaw: 19, pitch: 0, roll: 0 }, undefined, 'left')).toBe('forward');
  });

  it('gives turning priority over looking down', () => {
    expect(classifyHeadDirection({ yaw: -40, pitch: 30, roll: 0 })).toBe('right');
    expect(classifyHeadDirection({ yaw: 0, pitch: -30, roll: 0 })).toBe('up');
  });
});

describe('HeadPoseSmoother', () => {
  it('moves part of the way towards each new value', () => {
    const smoother = new HeadPoseSmoother(0.5);
    expect(smoother.push({ yaw: 40, pitch: 0, roll: 0 }).yaw).toBe(40);
    expect(smoother.push({ yaw: 0, pitch: 0, roll: 0 }).yaw).toBe(20);
    smoother.reset();
    expect(smoother.push({ yaw: 10, pitch: 0, roll: 0 }).yaw).toBe(10);
  });
});
