import { describe, expect, it } from 'vitest';
import { decodeEnd2End, iou } from './decode';
import { computeLetterbox, rgbaToNchw } from './letterbox';

const CLASSES = ['person', 'bicycle', 'car'];

describe('computeLetterbox', () => {
  it('fits a 4:3 webcam frame into a 640 square, padding top and bottom', () => {
    expect(computeLetterbox(640, 480, 640)).toEqual({
      inputSize: 640,
      scale: 1,
      width: 640,
      height: 480,
      left: 0,
      top: 80,
    });
  });

  it('matches the Python reference for a 960x1438 portrait (floor padding)', () => {
    const lb = computeLetterbox(960, 1438, 640);
    expect(lb.width).toBe(427);
    expect(lb.height).toBe(640);
    expect(lb.left).toBe(106); // (640 - 427) // 2
    expect(lb.top).toBe(0);
  });

  it('rejects empty frames', () => {
    expect(() => computeLetterbox(0, 480, 640)).toThrow(RangeError);
  });
});

describe('rgbaToNchw', () => {
  it('splits RGBA into normalised R, G, B planes', () => {
    // 2x2 image: red, green, blue, white
    const rgba = Uint8ClampedArray.from([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
    const t = rgbaToNchw(rgba, 2);
    expect(Array.from(t.slice(0, 4))).toEqual([1, 0, 0, 1]); // R plane
    expect(Array.from(t.slice(4, 8))).toEqual([0, 1, 0, 1]); // G plane
    expect(Array.from(t.slice(8, 12))).toEqual([0, 0, 1, 1]); // B plane
  });

  it('rejects mismatched sizes', () => {
    expect(() => rgbaToNchw(new Uint8ClampedArray(12), 2)).toThrow(RangeError);
  });
});

describe('decodeEnd2End', () => {
  const lb = computeLetterbox(640, 480, 640); // top padding 80
  const frame = { width: 640, height: 480 };
  const row = (x1: number, y1: number, x2: number, y2: number, score: number, cls: number) => [
    x1, y1, x2, y2, score, cls,
  ];

  it('undoes the letterbox and keeps rows above the threshold, best first', () => {
    const output = Float32Array.from([
      ...row(100, 180, 300, 480, 0.6, 0),
      ...row(10, 90, 50, 130, 0.9, 2),
      ...row(0, 0, 10, 10, 0.1, 0), // below threshold
    ]);
    const detections = decodeEnd2End(output, lb, frame, CLASSES, { minScore: 0.25 });
    expect(detections.map((d) => d.label)).toEqual(['car', 'person']);
    expect(detections[1].box).toEqual({ x: 100, y: 100, width: 200, height: 300 });
    expect(detections[0].box.y).toBe(10);
  });

  it('applies per-class thresholds and label filters', () => {
    const output = Float32Array.from([...row(0, 80, 100, 200, 0.3, 0), ...row(0, 80, 100, 200, 0.3, 2)]);
    expect(
      decodeEnd2End(output, lb, frame, CLASSES, { minScore: 0.5, classMinScores: { car: 0.25 } }).map(
        (d) => d.label,
      ),
    ).toEqual(['car']);
    expect(
      decodeEnd2End(output, lb, frame, CLASSES, { minScore: 0.1, includeLabels: ['person'] }).map(
        (d) => d.label,
      ),
    ).toEqual(['person']);
  });

  it('clamps boxes to the frame and drops empty ones', () => {
    const output = Float32Array.from([...row(-20, 60, 700, 600, 0.8, 0), ...row(5, 30, 6, 40, 0.8, 0)]);
    const [d, ...rest] = decodeEnd2End(output, lb, frame, CLASSES, { minScore: 0.25 });
    expect(d.box).toEqual({ x: 0, y: 0, width: 640, height: 480 });
    expect(rest).toEqual([]); // the second box lies entirely in the padding
  });

  it('rejects malformed outputs', () => {
    expect(() => decodeEnd2End(new Float32Array(7), lb, frame, CLASSES, { minScore: 0 })).toThrow(RangeError);
  });
});

describe('iou', () => {
  it('is 1 for identical and 0 for disjoint boxes', () => {
    const a = { x: 0, y: 0, width: 10, height: 10 };
    expect(iou(a, a)).toBe(1);
    expect(iou(a, { x: 20, y: 20, width: 5, height: 5 })).toBe(0);
  });
});
