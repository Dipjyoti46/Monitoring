import { describe, expect, it } from 'vitest';
import type { DetectionResult } from '../yolo/types';
import { offsetDetections } from '../yolo/yolo-detector';
import {
  HeadphoneHold,
  headCropRegion,
  headphoneCheck,
  mergeResults,
  tellsDevicesApart,
  untypedAsDevice,
  type HeadphoneCheck,
} from './headphones';

const FRAME = { width: 640, height: 480 };
const face = (x1: number, y1: number, x2: number, y2: number) => ({
  x: x1 / 640,
  y: y1 / 480,
  width: (x2 - x1) / 640,
  height: (y2 - y1) / 480,
});
const inside = (r: { x: number; y: number; width: number; height: number }) =>
  r.x >= 0 && r.y >= 0 && r.x + r.width <= 640 && r.y + r.height <= 480;

describe('headCropRegion', () => {
  it('frames the head like the training crops: square, ~2x the head, ears and neck inside', () => {
    // Where MediaPipe puts the candidate's face in the face-on-phone test scene.
    const region = headCropRegion(face(265, 109, 388, 241), FRAME)!;
    // Head = face grown by 15% each side, 35% up, 5% down: 160 x 185 px -> square of 2 x 185.
    expect(region).toEqual({ x: 142, y: 17, width: 369, height: 369 });
    expect(region.width).toBe(region.height);
    expect(region.x).toBeLessThan(265 - 0.5 * 123); // room for an ear cup left of the face
    expect(region.x + region.width).toBeGreaterThan(388 + 0.5 * 123); // and right of it
    expect(region.y + region.height).toBeGreaterThan(241 + 0.9 * 132); // neck below the chin
  });

  it('moves the crop inside the frame instead of padding it', () => {
    const region = headCropRegion(face(560, 60, 630, 140), FRAME)!; // face at the right edge
    expect(inside(region)).toBe(true);
    expect(region.x + region.width).toBe(640);
  });

  it('is at most the frame height for a face very close to the camera', () => {
    const region = headCropRegion(face(170, 40, 470, 400), FRAME)!;
    expect(region.width).toBe(480);
    expect(inside(region)).toBe(true);
  });

  it('skips heads too small to check', () => {
    expect(headCropRegion(face(300, 200, 312, 214), FRAME)).toBeNull();
  });
});

describe('headphoneCheck', () => {
  const result = (scores: number[]): DetectionResult => ({
    detections: scores.map((score) => ({ classId: 0, label: 'headphones', score, box: { x: 10, y: 10, width: 5, height: 5 } })),
    frameSize: FRAME,
    timings: { preprocessMs: 0, inferenceMs: 0, postprocessMs: 0, totalMs: 0 },
    region: { x: 100, y: 0, width: 300, height: 300 },
  });

  it('reports the best score, or none', () => {
    expect(headphoneCheck(result([0.84, 0.4]))).toMatchObject({ status: 'checked', best: 0.84 });
    expect(headphoneCheck(result([]))).toMatchObject({ status: 'checked', best: null, detections: [] });
  });

  it('names the device only for models that tell headphones from earbuds', () => {
    const earbuds: DetectionResult = {
      ...result([]),
      detections: [{ classId: 1, label: 'earbuds', score: 0.52, box: { x: 10, y: 10, width: 5, height: 5 } }],
    };
    expect(headphoneCheck(earbuds, true)).toMatchObject({ best: 0.52, kind: 'earbuds' });
    expect(headphoneCheck(result([0.6]))).not.toHaveProperty('kind');
    expect(headphoneCheck(result([]), true)).not.toHaveProperty('kind');
  });

  it('knows which models tell devices apart', () => {
    const model = (classes: string[]) => ({ options: { model: { classes } } });
    expect(tellsDevicesApart([model(['headphones'])])).toBe(false);
    expect(tellsDevicesApart([model(['headphones']), model(['headphones', 'earbuds'])])).toBe(true);
  });

  it('shows a one-class model next to v5 as "device", not "headphones"', () => {
    const model = (classes: string[]) => ({ options: { model: { classes } } });
    const v5 = { ...result([0.4]), detections: [{ ...result([0.4]).detections[0], classId: 1, label: 'earbuds' }] };
    const v3 = result([0.6]);
    const merged = mergeResults(untypedAsDevice([v5, v3], [model(['headphones', 'earbuds']), model(['headphones'])]));
    expect(merged.detections[0].label).toBe('device');
    expect(headphoneCheck(merged, true)).not.toHaveProperty('kind');
    // Only one-class models: labels untouched.
    expect(untypedAsDevice([v3], [model(['headphones'])])[0].detections[0].label).toBe('headphones');
  });
});

describe('mergeResults', () => {
  const det = (score: number, x: number) => ({ classId: 0, label: 'headphones', score, box: { x, y: 100, width: 40, height: 60 } });
  const result = (inferenceMs: number, ...detections: ReturnType<typeof det>[]): DetectionResult => ({
    detections,
    frameSize: FRAME,
    timings: { preprocessMs: 1, inferenceMs, postprocessMs: 1, totalMs: inferenceMs + 2 },
    region: { x: 100, y: 0, width: 300, height: 300 },
  });

  it('keeps what either model finds, the same object once with the higher score', () => {
    // v1 finds an ear cup; v2 finds the same ear cup (overlapping) and an earbud elsewhere.
    const merged = mergeResults([result(30, det(0.6, 100)), result(40, det(0.4, 104), det(0.5, 300))]);
    expect(merged.detections.map((d) => d.score)).toEqual([0.6, 0.5]);
    expect(merged.timings.inferenceMs).toBe(40); // in parallel: the slower one
    expect(merged.region).toEqual({ x: 100, y: 0, width: 300, height: 300 });
  });

  it('nothing found by either model is nothing found', () => {
    expect(mergeResults([result(30), result(40)]).detections).toEqual([]);
  });
});

describe('HeadphoneHold', () => {
  const checked = (best: number | null): HeadphoneCheck => ({
    status: 'checked',
    region: { x: 0, y: 0, width: 300, height: 300 },
    detections: [],
    best,
  });

  it('keeps a detection for holdMs after the check that found it, then lets it go', () => {
    const hold = new HeadphoneHold(1_200);
    expect(hold.update(checked(0.62), 0).recent).toBeUndefined();
    expect(hold.update(checked(null), 500).recent).toEqual({ score: 0.62, msAgo: 500 });
    expect(hold.update({ status: 'no-face' }, 1_000).recent).toEqual({ score: 0.62, msAgo: 1_000 });
    expect(hold.update(checked(null), 1_500).recent).toBeUndefined();
  });

  it('a new detection replaces the held one', () => {
    const hold = new HeadphoneHold(1_200);
    hold.update(checked(0.4), 0);
    hold.update(checked(0.7), 1_000);
    expect(hold.update(checked(null), 2_000).recent).toEqual({ score: 0.7, msAgo: 1_000 });
  });

  it('keeps what kind of device was seen', () => {
    const hold = new HeadphoneHold(1_200);
    hold.update({ ...checked(0.5), kind: 'earbuds' } as HeadphoneCheck, 0);
    expect(hold.update(checked(null), 500).recent).toEqual({ score: 0.5, msAgo: 500, kind: 'earbuds' });
  });
});

describe('offsetDetections', () => {
  it('maps boxes from the analysed region to the whole frame', () => {
    const [d] = offsetDetections(
      [{ classId: 0, label: 'headphones', score: 0.9, box: { x: 20, y: 30, width: 50, height: 60 } }],
      { x: 142, y: 17, width: 369, height: 369 },
    );
    expect(d.box).toEqual({ x: 162, y: 47, width: 50, height: 60 });
  });
});
