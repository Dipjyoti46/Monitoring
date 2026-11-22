import { RawImage } from '@huggingface/transformers';
import sharp from 'sharp';

/** Frames are expected to be well under this; it only stops decompression bombs. */
export const DEFAULT_MAX_PIXELS = 40_000_000;

export class InvalidImageError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'InvalidImageError';
  }
}

/**
 * Decodes an encoded image (JPEG, PNG, WebP, …) into an RGB RawImage.
 * EXIF orientation is applied (Transformers.js calls sharp's `.rotate()`), so phone photos come
 * out upright. Decoding runs on libvips' thread pool, not the event loop.
 */
export async function decodeImage(
  data: Uint8Array,
  maxPixels: number = DEFAULT_MAX_PIXELS,
): Promise<RawImage> {
  if (data.byteLength === 0) {
    throw new InvalidImageError('Image is empty');
  }
  // Check the header before decoding: a small compressed file can expand to gigabytes of pixels.
  let width = 0;
  let height = 0;
  try {
    ({ width = 0, height = 0 } = await sharp(data).metadata());
  } catch (error) {
    throw new InvalidImageError('Could not decode image', { cause: error });
  }
  if (width * height > maxPixels) {
    throw new InvalidImageError(
      `Image is ${width}x${height}; the limit is ${(maxPixels / 1e6).toFixed(0)} megapixels`,
    );
  }
  let image: RawImage;
  try {
    image = await RawImage.fromBlob(new Blob([new Uint8Array(data)]));
  } catch (error) {
    throw new InvalidImageError('Could not decode image', { cause: error });
  }
  if (image.width < 1 || image.height < 1) {
    throw new InvalidImageError(`Image has invalid dimensions ${image.width}x${image.height}`);
  }
  return image.channels === 3 ? image : image.rgb();
}

/**
 * Size that fits inside `maxDimension` on its longest side, keeping aspect ratio.
 * Never upscales.
 */
export function fitWithin(
  width: number,
  height: number,
  maxDimension: number,
): { width: number; height: number } {
  const longest = Math.max(width, height);
  if (longest <= maxDimension) return { width, height };
  const scale = maxDimension / longest;
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

/** Downscales `image` so its longest side is at most `maxDimension`, keeping aspect ratio. */
export async function limitImageSize(image: RawImage, maxDimension: number): Promise<RawImage> {
  const target = fitWithin(image.width, image.height, maxDimension);
  if (target.width === image.width && target.height === image.height) return image;
  // Lanczos (resample 1): the default bilinear affine transform aliases on large downscales.
  return image.resize(target.width, target.height, { resample: 1 });
}
