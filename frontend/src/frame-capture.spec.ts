import { describe, expect, it } from 'vitest';
import { toCameraError } from './camera';
import { fitWithin } from './frame-capture';

describe('fitWithin', () => {
  it('downscales webcam frames to the upload size, keeping aspect ratio', () => {
    expect(fitWithin(1280, 720, 640)).toEqual({ width: 640, height: 360 });
    expect(fitWithin(1920, 1080, 640)).toEqual({ width: 640, height: 360 });
    expect(fitWithin(720, 1280, 640)).toEqual({ width: 360, height: 640 });
  });

  it('never upscales', () => {
    expect(fitWithin(320, 240, 640)).toEqual({ width: 320, height: 240 });
  });
});

describe('toCameraError', () => {
  it.each([
    ['NotAllowedError', 'PERMISSION_DENIED'],
    ['NotFoundError', 'NOT_FOUND'],
    ['NotReadableError', 'IN_USE'],
    ['SecurityError', 'INSECURE_CONTEXT'],
    ['SomethingElse', 'UNKNOWN'],
  ])('%s -> %s', (name, code) => {
    expect(toCameraError(new DOMException('x', name)).code).toBe(code);
  });
});
