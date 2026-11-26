/**
 * YOLO letterboxing: scale the frame to fit a square input while keeping its aspect ratio, centre
 * it, and pad with grey (114), exactly as Ultralytics does for static-shape exports.
 * Validated against Ultralytics in models/scripts/reference_detections.py.
 */
export interface Letterbox {
  inputSize: number;
  /** Frame pixels → input pixels. */
  scale: number;
  /** Size of the scaled frame inside the square. */
  width: number;
  height: number;
  /** Padding before the scaled frame. */
  left: number;
  top: number;
}

export const LETTERBOX_PAD_VALUE = 114;

export function computeLetterbox(frameWidth: number, frameHeight: number, inputSize: number): Letterbox {
  if (!(frameWidth > 0) || !(frameHeight > 0)) {
    throw new RangeError(`Frame size must be positive (got ${frameWidth}x${frameHeight})`);
  }
  const scale = Math.min(inputSize / frameWidth, inputSize / frameHeight);
  const width = Math.round(frameWidth * scale);
  const height = Math.round(frameHeight * scale);
  return {
    inputSize,
    scale,
    width,
    height,
    left: Math.floor((inputSize - width) / 2),
    top: Math.floor((inputSize - height) / 2),
  };
}

/**
 * RGBA pixels (from canvas getImageData) → float32 NCHW RGB in [0, 1], the input layout YOLO
 * expects. Pass `out` to reuse a buffer across frames.
 */
export function rgbaToNchw(rgba: Uint8ClampedArray, size: number, out?: Float32Array): Float32Array {
  const plane = size * size;
  if (rgba.length !== plane * 4) {
    throw new RangeError(`Expected ${plane * 4} RGBA values for ${size}x${size}, got ${rgba.length}`);
  }
  const tensor = out ?? new Float32Array(plane * 3);
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    tensor[i] = rgba[p] / 255;
    tensor[plane + i] = rgba[p + 1] / 255;
    tensor[2 * plane + i] = rgba[p + 2] / 255;
  }
  return tensor;
}
