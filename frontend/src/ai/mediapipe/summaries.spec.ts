import { describe, expect, it } from 'vitest';
import { sceneBoxes } from '../analysis/face-presence';
import { FACE_BLENDSHAPES, type FaceObservation, type FaceResult, type HandObservation, type HandResult, type PoseResult } from './landmark-types';
import { FaceTracker, summarizeHands, summarizePose } from './summaries';

const still = () => new Float32Array(FACE_BLENDSHAPES.length).fill(0.05);

const face = (
  yaw: number,
  pitch: number,
  box = { x: 0.4, y: 0.2, width: 0.2, height: 0.3 },
  blendshapes: Float32Array | null = null,
): FaceObservation => ({
  landmarks: new Float32Array(),
  box,
  headPose: { yaw, pitch, roll: 0 },
  matrix: null,
  blendshapes,
});

const faces = (...list: FaceObservation[]): FaceResult => ({ kind: 'face', faces: list });

describe('FaceTracker', () => {
  it('follows the largest face and smooths its head pose', () => {
    const tracker = new FaceTracker(undefined, 0.5);
    const small = face(-60, 0, { x: 0, y: 0, width: 0.05, height: 0.05 });
    const first = tracker.update(faces(small, face(44, 0)), null, 0);
    expect(first.faceCount).toBe(2);
    expect(first.primary?.headPose.yaw).toBe(44);
    expect(first.primary?.direction).toBe('left');
    // One frame back at 0° only halves the smoothed yaw (22°): below the 25° threshold but
    // above 20° (threshold - hysteresis), so the direction stays "left" instead of flickering.
    const second = tracker.update(faces(face(0, 0)), null, 150);
    expect(second.primary?.headPose.yaw).toBe(22);
    expect(second.primary?.direction).toBe('left');
    expect(tracker.update(faces(face(0, 0)), null, 300).primary?.direction).toBe('forward');
  });

  it('reports no primary face when none is visible, and starts fresh afterwards', () => {
    const tracker = new FaceTracker();
    tracker.update(faces(face(40, 0)), null, 0);
    expect(tracker.update(faces(), null, 150)).toMatchObject({ faceCount: 0, primary: null });
    expect(tracker.update(faces(face(0, 30)), null, 300).primary?.direction).toBe('down');
  });

  it('does not count a face without a body (photo or phone held up) as a person', () => {
    // The face-on-phone test scene: candidate (person box) + a phone showing a face beside him.
    const scene = sceneBoxes(
      [{ classId: 0, label: 'person', score: 0.95, box: { x: 180, y: 79, width: 730, height: 861 } }],
      { width: 960, height: 949 },
    );
    const candidate = face(5, 5, { x: 0.39, y: 0.18, width: 0.26, height: 0.33 });
    const onPhone = face(0, 0, { x: 0.07, y: 0.63, width: 0.13, height: 0.16 });
    const summary = new FaceTracker().update(faces(candidate, onPhone), scene, 0);
    expect(summary).toMatchObject({ faceCount: 1, noBodyCount: 1, screenCount: 0 });
    expect(summary.primary?.box).toEqual(candidate.box);
    expect(summary.faces.map((f) => f.kind)).toEqual(['person', 'no-body']);
  });

  it('keeps a liveness check per face across frames: a still face is "not confirmed" after 20 s', () => {
    const tracker = new FaceTracker();
    let summary = tracker.update(faces(face(0, 0, undefined, still())), null, 0);
    const id = summary.primary?.trackId;
    expect(summary.primary?.liveness?.state).toBe('checking');
    for (let t = 150; t <= 20_100; t += 150) summary = tracker.update(faces(face(0, 0, undefined, still())), null, t);
    expect(summary.primary?.trackId).toBe(id);
    expect(summary.primary?.liveness?.state).toBe('not-confirmed');
  });

  it('a face that disappears for a while starts a new liveness check', () => {
    const tracker = new FaceTracker();
    const first = tracker.update(faces(face(0, 0, undefined, still())), null, 0).primary?.trackId;
    tracker.update(faces(), null, 1_000);
    const again = tracker.update(faces(face(0, 0, undefined, still())), null, 3_000).primary;
    expect(again?.trackId).not.toBe(first);
    expect(again?.liveness?.observedMs).toBe(0);
  });
});

describe('summarizeHands', () => {
  const hand = (handedness: 'Left' | 'Right', score: number, x: number): HandObservation => ({
    landmarks: new Float32Array(),
    box: { x, y: 0.3, width: 0.1, height: 0.1 },
    handedness,
    handednessScore: score,
  });

  it('reports confident handedness and hands near the face', () => {
    const faceBox = { x: 0.4, y: 0.2, width: 0.2, height: 0.3 };
    const summary = summarizeHands(
      { kind: 'hand', hands: [hand('Left', 0.95, 0.65), hand('Right', 0.97, 0.05)] } as HandResult,
      faceBox,
    );
    expect(summary.handCount).toBe(2);
    expect(summary.hands.map((h) => [h.side, h.nearFace])).toEqual([
      ['left', true],
      ['right', false],
    ]);
  });

  it('marks low-confidence handedness as unknown, and nothing is near a missing face', () => {
    const summary = summarizeHands({ kind: 'hand', hands: [hand('Left', 0.51, 0.4)] } as HandResult, null);
    expect(summary.hands[0]).toMatchObject({ side: 'unknown', nearFace: false });
  });
});

describe('summarizePose', () => {
  it('reports the upper body and shoulders of the first pose', () => {
    const landmarks = new Float32Array(33 * 4);
    landmarks.set([0.5, 0.3, 0, 1], 0); // nose
    landmarks.set([0.65, 0.55, 0, 1], 11 * 4); // left shoulder (image right)
    landmarks.set([0.35, 0.55, 0, 1], 12 * 4); // right shoulder
    const summary = summarizePose({ kind: 'pose', poses: [{ landmarks, box: { x: 0, y: 0, width: 1, height: 1 } }] } as PoseResult, 4 / 3);
    expect(summary.detected).toBe(true);
    expect(summary.upperBodyInFrame).toBe(1);
    expect(summary.shoulders?.facingAway).toBe(false);
  });

  it('reports no body when no pose is found', () => {
    expect(summarizePose({ kind: 'pose', poses: [] }, 1)).toEqual({ detected: false, upperBodyInFrame: 0, shoulders: null });
  });
});
