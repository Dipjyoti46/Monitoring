import { describe, expect, it } from 'vitest';
import { FACE_BLENDSHAPES } from '../mediapipe/landmark-types';
import { LivenessTracker } from './liveness';

/** Blendshapes with the given average blink score and optional jawOpen (talking). */
const shapes = (blink: number, jawOpen = 0.05) => {
  const v = new Float32Array(FACE_BLENDSHAPES.length).fill(0.05);
  v[0] = blink;
  v[1] = blink;
  v[2] = jawOpen;
  return v;
};

/** Feeds samples every 150 ms (the face landmarker interval). */
function feed(tracker: LivenessTracker, from: number, to: number, f: (t: number) => Float32Array) {
  let status = tracker.status(from);
  for (let t = from; t <= to; t += 150) status = tracker.push(t, f(t));
  return status;
}

describe('LivenessTracker', () => {
  it('a still photo (no blink, no movement) is "checking", then "not confirmed" after 20 s', () => {
    const tracker = new LivenessTracker();
    expect(feed(tracker, 0, 19_000, () => shapes(0.1)).state).toBe('checking');
    const status = feed(tracker, 19_150, 21_000, () => shapes(0.1));
    expect(status).toMatchObject({ state: 'not-confirmed', evidence: null });
  });

  it('a blink (open → closed → open) confirms a live face', () => {
    const tracker = new LivenessTracker();
    feed(tracker, 0, 3_000, () => shapes(0.1));
    tracker.push(3_150, shapes(0.8)); // closed for one sample (~150–300 ms)
    const status = tracker.push(3_300, shapes(0.1));
    expect(status).toMatchObject({ state: 'live', evidence: 'blink', lastEvidenceAt: 3_300 });
  });

  it('eyes closed for a long time (or looking far down) is not a blink', () => {
    const tracker = new LivenessTracker();
    feed(tracker, 0, 1_000, () => shapes(0.1));
    feed(tracker, 1_150, 3_000, () => shapes(0.9)); // ~2 s closed
    expect(tracker.push(3_150, shapes(0.1)).evidence).toBeNull();
  });

  it('a closure whose start was not seen does not count', () => {
    const tracker = new LivenessTracker();
    tracker.push(0, shapes(0.9));
    expect(tracker.push(150, shapes(0.1)).evidence).toBeNull();
  });

  it('expression change (e.g. talking) confirms a live face', () => {
    const tracker = new LivenessTracker();
    const status = feed(tracker, 0, 3_000, (t) => shapes(0.1, t % 600 < 300 ? 0.05 : 0.45));
    expect(status).toMatchObject({ state: 'live', evidence: 'expression' });
  });

  it('small sensor noise is not expression change', () => {
    const tracker = new LivenessTracker();
    const status = feed(tracker, 0, 21_000, (t) => shapes(0.1 + (t % 300 === 0 ? 0.04 : 0), 0.05 + ((t / 150) % 3) * 0.03));
    expect(status.state).toBe('not-confirmed');
  });

  it('falls back to "not confirmed" when evidence stops (e.g. a photo replaces the candidate)', () => {
    const tracker = new LivenessTracker();
    feed(tracker, 0, 1_000, () => shapes(0.1));
    tracker.push(1_150, shapes(0.8));
    expect(tracker.push(1_300, shapes(0.1)).state).toBe('live');
    expect(feed(tracker, 1_450, 21_000, () => shapes(0.1)).state).toBe('live'); // within 20 s
    expect(feed(tracker, 21_150, 22_000, () => shapes(0.1)).state).toBe('not-confirmed');
  });
});
