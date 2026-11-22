import sharp from 'sharp';
import { decodeImage, fitWithin, InvalidImageError, limitImageSize } from './image.utils.js';

describe('fitWithin', () => {
  it('keeps images that already fit', () => {
    expect(fitWithin(640, 480, 1024)).toEqual({ width: 640, height: 480 });
  });

  it('scales the longest side down, keeping aspect ratio', () => {
    expect(fitWithin(1920, 1080, 1024)).toEqual({ width: 1024, height: 576 });
    expect(fitWithin(960, 1438, 1024)).toEqual({ width: 684, height: 1024 });
  });
});

describe('decodeImage', () => {
  it('decodes a JPEG into RGB pixels', async () => {
    const jpeg = await sharp({
      create: { width: 32, height: 16, channels: 3, background: { r: 200, g: 10, b: 10 } },
    })
      .jpeg()
      .toBuffer();
    const image = await decodeImage(jpeg);
    expect(image.size).toEqual([32, 16]);
    expect(image.channels).toBe(3);
  });

  it('converts RGBA to RGB', async () => {
    const png = await sharp({
      create: { width: 8, height: 8, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0.5 } },
    })
      .png()
      .toBuffer();
    expect((await decodeImage(png)).channels).toBe(3);
  });

  it('applies EXIF orientation', async () => {
    // 40x20 stored, orientation 6 (rotate 90°) -> displayed as 20x40.
    const rotated = await sharp({
      create: { width: 40, height: 20, channels: 3, background: '#888' },
    })
      .withMetadata({ orientation: 6 })
      .jpeg()
      .toBuffer();
    expect((await decodeImage(rotated)).size).toEqual([20, 40]);
  });

  it('rejects data that is not an image', async () => {
    await expect(decodeImage(Buffer.from('definitely not an image'))).rejects.toBeInstanceOf(
      InvalidImageError,
    );
    await expect(decodeImage(new Uint8Array())).rejects.toBeInstanceOf(InvalidImageError);
  });
});

describe('limitImageSize', () => {
  it('downscales large images keeping aspect ratio', async () => {
    const png = await sharp({
      create: { width: 2000, height: 1000, channels: 3, background: '#000' },
    })
      .png()
      .toBuffer();
    const limited = await limitImageSize(await decodeImage(png), 1024);
    expect(limited.size).toEqual([1024, 512]);
  });
});
