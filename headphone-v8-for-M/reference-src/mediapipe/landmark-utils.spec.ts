import { describe, expect, it } from 'vitest';
import { boxesOverlap, expandBox, landmarkBox, shoulderLine, visibleFraction, POSE } from './landmark-utils';

/** 33 pose landmarks (stride 4), all invisible except the ones given as [x, y, visibility]. */
function pose(points: Record<number, [number, number, number]>): Float32Array {
  const out = new Float32Array(33 * 4);
  for (const [i, [x, y, v]] of Object.entries(points)) out.set([x, y, 0, v], Number(i) * 4);
  return out;
}

describe('landmarkBox', () => {
  it('bounds the landmarks and ignores invisible pose points', () => {
    const lm = pose({ 0: [0.4, 0.2, 1], 11: [0.6, 0.5, 1], 12: [0.3, 0.5, 1], 23: [0.9, 0.9, 0.1] });
    const box = landmarkBox(lm, 4, 0.5);
    expect(box.x).toBeCloseTo(0.3, 5);
    expect(box.y).toBeCloseTo(0.2, 5);
    expect(box.width).toBeCloseTo(0.3, 5);
    expect(box.height).toBeCloseTo(0.3, 5);
  });

  it('returns an empty box when nothing is visible', () => {
    expect(landmarkBox(new Float32Array(), 3)).toEqual({ x: 0, y: 0, width: 0, height: 0 });
  });
});

describe('shoulderLine', () => {
  it('reads level shoulders for a candidate facing the camera', () => {
    // Facing the camera, the candidate's left shoulder (11) is on the image's right.
    const line = shoulderLine(pose({ [POSE.leftShoulder]: [0.7, 0.6, 1], [POSE.rightShoulder]: [0.3, 0.6, 1] }), 4 / 3);
    expect(line?.facingAway).toBe(false);
    expect(line?.tilt).toBeCloseTo(0, 5);
  });

  it('detects a candidate facing away instead of reporting a ~180° tilt', () => {
    // Seen from behind (two-people-phones-desk.jpg read -180° before this check).
    const line = shoulderLine(pose({ [POSE.leftShoulder]: [0.3, 0.6, 1], [POSE.rightShoulder]: [0.7, 0.62, 1] }), 4 / 3);
    expect(line?.facingAway).toBe(true);
    expect(Math.abs(line!.tilt)).toBeLessThan(10);
  });

  it('is positive when the left shoulder is higher', () => {
    const line = shoulderLine(pose({ [POSE.leftShoulder]: [0.7, 0.5, 1], [POSE.rightShoulder]: [0.3, 0.6, 1] }), 1);
    expect(line!.tilt).toBeGreaterThan(10);
  });

  it('is null when a shoulder is not visible', () => {
    expect(shoulderLine(pose({ [POSE.leftShoulder]: [0.7, 0.6, 0.2], [POSE.rightShoulder]: [0.3, 0.6, 1] }), 1)).toBeNull();
  });
});

describe('visibleFraction, expandBox, boxesOverlap', () => {
  it('counts visible landmarks inside the frame', () => {
    expect(visibleFraction(pose({ 11: [0.5, 0.5, 1], 12: [1.2, 0.5, 1] }), [11, 12])).toBe(0.5);
  });

  it('expands and intersects boxes', () => {
    const face = { x: 0.4, y: 0.2, width: 0.2, height: 0.2 };
    const hand = { x: 0.62, y: 0.3, width: 0.1, height: 0.1 };
    expect(boxesOverlap(face, hand)).toBe(false);
    expect(boxesOverlap(expandBox(face, 0.25), hand)).toBe(true);
  });
});
