import { describe, expect, it } from 'vitest';
import { EarCheckFlow, earRegion, summarizeEarCheck, type EarCapture } from './ear-check';

const FRAME = { width: 640, height: 480 };

/** 478 landmarks with only the points earRegion reads set (pixels → normalised). */
function face(points: Record<number, [number, number]>): Float32Array {
  const lm = new Float32Array(478 * 3);
  for (const [i, [x, y]] of Object.entries(points)) {
    lm[Number(i) * 3] = x / 640;
    lm[Number(i) * 3 + 1] = y / 480;
  }
  return lm;
}

describe('earRegion', () => {
  // Frontal face: nose at 320, outline points at 250 / 390 (ear level), forehead 120, chin 320.
  const frontal = face({ 1: [320, 230], 10: [320, 120], 152: [320, 320], 234: [250, 210], 454: [390, 210] });

  it('puts each ear just outside the face outline, on the candidate’s own side', () => {
    const right = earRegion(frontal, 'right', FRAME)!; // candidate's right = image left
    const left = earRegion(frontal, 'left', FRAME)!;
    expect(right.x + right.width / 2).toBeLessThan(250); // outside the outline
    expect(left.x + left.width / 2).toBeGreaterThan(390);
    expect(right.width).toBe(200); // 1.0 × face height (200 px)
    expect(right.width).toBe(right.height);
  });

  it('follows the ear when the head turns: farther from the nose on the side that faces the camera', () => {
    // Turned right: the left outline point moves away from the nose (towards the image right).
    const turned = face({ 1: [260, 230], 10: [300, 120], 152: [300, 320], 454: [380, 215] });
    const ear = earRegion(turned, 'left', FRAME)!;
    expect(Math.abs(ear.x + ear.width / 2 - (380 + 0.2 * 120))).toBeLessThanOrEqual(1);
    expect(Math.abs(ear.y + ear.height / 2 - (215 + 0.2 * -15 + 0.05 * 200))).toBeLessThanOrEqual(1);
  });

  it('stays inside the frame, and skips faces too small to see an ear', () => {
    const edge = face({ 1: [600, 230], 10: [600, 120], 152: [600, 320], 454: [635, 210] });
    const r = earRegion(edge, 'left', FRAME)!;
    expect(r.x + r.width).toBeLessThanOrEqual(640);
    const tiny = face({ 1: [320, 230], 10: [320, 220], 152: [320, 250], 454: [330, 230] });
    expect(earRegion(tiny, 'left', FRAME)).toBeNull();
  });
});

describe('EarCheckFlow', () => {
  /** Feeds yaw values every 50 ms; returns what was captured when. */
  function run(flow: EarCheckFlow, yaws: Array<number | null>, start = 0) {
    const out: Array<[number, string]> = [];
    yaws.forEach((yaw, i) => {
      const kind = flow.update(start + i * 50, yaw);
      if (kind) out.push([start + i * 50, kind]);
    });
    return out;
  }

  it('front, then 3 frames of the left ear (turned right), then 3 of the right ear (turned left)', () => {
    const flow = new EarCheckFlow();
    const yaws = [...Array(10).fill(3), ...Array(20).fill(-35), ...Array(20).fill(40)];
    const captured = run(flow, yaws).map(([, k]) => k);
    expect(captured).toEqual(['front', 'left', 'left', 'left', 'right', 'right', 'right']);
    expect(flow.step).toBe('done');
    expect(flow.notSeen).toEqual([]);
  });

  it('waits for the position to be held, and frames are spaced out', () => {
    const flow = new EarCheckFlow();
    const captured = run(flow, [...Array(10).fill(0), ...Array(20).fill(-30)]);
    const left = captured.filter(([, k]) => k === 'left').map(([t]) => t);
    expect(left[0] - 500).toBeGreaterThanOrEqual(250); // held 250 ms after reaching the turn at 500 ms
    expect(left[1] - left[0]).toBeGreaterThanOrEqual(150);
  });

  it('a turn that never comes times out: that ear is "not seen" and the check moves on', () => {
    const flow = new EarCheckFlow();
    run(flow, [...Array(10).fill(0), ...Array(260).fill(-5)]); // never turns right (13 s)
    expect(flow.notSeen).toEqual(['left']);
    expect(flow.step).toBe('turn-left');
  });

  it('losing the face (yaw null) resets the hold', () => {
    const flow = new EarCheckFlow();
    const captured = run(flow, [0, 0, 0, null, 0, 0, 0, 0, 0, 0]);
    expect(captured).toEqual([[450, 'front']]); // held again from 200 ms, for 250 ms
  });
});

describe('summarizeEarCheck', () => {
  const capture = (kind: EarCapture['kind'], score: number | null): EarCapture => ({
    kind,
    at: 0,
    score,
    foundIn: score === null ? null : 'ear',
    region: { x: 0, y: 0, width: 100, height: 100 },
    boxes: [],
    image: new Blob(),
  });

  it('device found if any ear (or the front view) shows one', () => {
    const s = summarizeEarCheck([capture('front', null), capture('left', 0.62), capture('left', null), capture('right', null)], []);
    expect(s).toEqual({ verdict: 'device-found', views: { front: null, left: 0.62, right: null } });
  });

  it('clear only when both ears were seen and nothing was found', () => {
    expect(summarizeEarCheck([capture('left', null), capture('right', null)], []).verdict).toBe('clear');
    expect(summarizeEarCheck([capture('left', null)], ['right'])).toEqual({
      verdict: 'incomplete',
      views: { front: 'not-seen', left: null, right: 'not-seen' },
    });
  });
});
