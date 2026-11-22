import sharp from 'sharp';
import type { FlorenceRegion } from '../ai/florence-output.parser.js';

const COLORS = ['#22c55e', '#f59e0b', '#3b82f6', '#ef4444', '#a855f7', '#14b8a6'];

function escapeXml(text: string): string {
  return text.replace(/[<>&"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

/**
 * Draws labelled boxes onto an image and writes it to `outPath`. Used by the CLI to check
 * visually that coordinates map back onto the original image correctly.
 *
 * `size` is the decoded (EXIF-rotated) size the regions refer to.
 */
export async function writeAnnotatedImage(
  imageData: Uint8Array,
  size: { width: number; height: number },
  regions: Array<FlorenceRegion & { source: string }>,
  outPath: string,
): Promise<void> {
  const { width, height } = size;
  const stroke = Math.max(2, Math.round(Math.max(width, height) / 300));
  const fontSize = Math.max(12, Math.round(Math.max(width, height) / 45));

  const shapes = regions.map((region, i) => {
    const color = COLORS[i % COLORS.length];
    const { x, y, width: w, height: h } = region.box;
    const label = escapeXml(`${region.label || '(no label)'} [${region.source}]`);
    const textY = y > fontSize + 4 ? y - 4 : y + h + fontSize;
    return (
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${color}" stroke-width="${stroke}"/>` +
      `<text x="${x + 2}" y="${textY}" font-family="sans-serif" font-size="${fontSize}" fill="${color}" ` +
      `stroke="black" stroke-width="${Math.max(1, stroke / 2)}" paint-order="stroke">${label}</text>`
    );
  });

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">${shapes.join('')}</svg>`;
  await sharp(imageData)
    .rotate()
    .composite([{ input: Buffer.from(svg), top: 0, left: 0 }])
    .toFile(outPath);
}
