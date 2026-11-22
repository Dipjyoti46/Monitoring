/**
 * Parser for Florence-2's location-token output.
 *
 * Florence-2 encodes coordinates as tokens `<loc_0>` … `<loc_999>`: the image is split into
 * 1000 bins per axis, independently of its aspect ratio. A detection looks like
 *
 *   `headphones<loc_312><loc_80><loc_655><loc_301>`            (one box: x1 y1 x2 y2)
 *   `person<loc_..>x4<loc_..>x4`                               (two boxes, same label)
 *   `headphones<poly><loc_..><loc_..>…<sep><loc_..>…</poly>`   (polygon(s))
 *
 * Transformers.js only post-processes some task types, and `<OPEN_VOCABULARY_DETECTION>` maps to
 * `description_with_bboxes_or_polygons`, which it rejects as "not yet implemented". This parser
 * handles all location-based outputs, so every task returns the same region shape.
 */

/** Florence-2 quantises each axis into this many bins. */
export const FLORENCE_LOCATION_BINS = 1000;

export interface PixelBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FlorenceRegion {
  label: string;
  /** Axis-aligned box in pixels of the original image. */
  box: PixelBox;
  shape: 'box' | 'polygon';
  /** Polygon vertices in pixels (only for `shape: 'polygon'`). */
  polygon?: Array<[number, number]>;
}

export interface ParsedFlorenceOutput {
  /** The output with special and location tokens removed (useful for caption tasks). */
  text: string;
  regions: FlorenceRegion[];
}

const SPECIAL_TOKENS = new Set(['<s>', '</s>', '<pad>', '<unk>']);
const TOKEN_PATTERN = /<loc_(\d+)>|<[^<>]*>|[^<]+|</g;

/** Converts a location bin to a pixel coordinate (centre of the bin), clamped to the image. */
export function dequantize(bin: number, size: number): number {
  const clampedBin = Math.min(Math.max(bin, 0), FLORENCE_LOCATION_BINS - 1);
  // Multiply before dividing: (500.5 / 1000) * 1000 is 500.49999… in floating point.
  return ((clampedBin + 0.5) * size) / FLORENCE_LOCATION_BINS;
}

/** Converts a pixel coordinate to the location bin that contains it. */
export function quantize(value: number, size: number): number {
  const bin = Math.floor((value * FLORENCE_LOCATION_BINS) / size);
  return Math.min(Math.max(bin, 0), FLORENCE_LOCATION_BINS - 1);
}

/** Encodes a pixel box as Florence-2 location tokens, e.g. for `<REGION_TO_CATEGORY>`. */
export function boxToLocationTokens(box: PixelBox, width: number, height: number): string {
  const bins = [
    quantize(box.x, width),
    quantize(box.y, height),
    quantize(box.x + box.width, width),
    quantize(box.y + box.height, height),
  ];
  return bins.map((bin) => `<loc_${bin}>`).join('');
}

function toPixelBox(x1: number, y1: number, x2: number, y2: number): PixelBox {
  const left = Math.round(Math.min(x1, x2));
  const top = Math.round(Math.min(y1, y2));
  const right = Math.round(Math.max(x1, x2));
  const bottom = Math.round(Math.max(y1, y2));
  return { x: left, y: top, width: right - left, height: bottom - top };
}

/**
 * @param raw     Decoded model output, special tokens included (`skip_special_tokens: false`).
 * @param width   Width of the image the coordinates should be mapped to.
 * @param height  Height of the image the coordinates should be mapped to.
 */
export function parseFlorenceOutput(
  raw: string,
  width: number,
  height: number,
): ParsedFlorenceOutput {
  if (!(width > 0) || !(height > 0)) {
    throw new RangeError(`Image size must be positive (got ${width}x${height})`);
  }

  const regions: FlorenceRegion[] = [];
  const textParts: string[] = [];

  let pendingText = '';
  let currentLabel = '';
  let boxBins: number[] = [];
  let inPolygon = false;
  let polygonBins: number[] = [];

  const takeLabel = () => {
    const label = pendingText.replace(/\s+/g, ' ').trim();
    if (label) currentLabel = label;
    pendingText = '';
  };

  const flushPolygon = () => {
    // Pairs of (x, y); a dangling odd coordinate is dropped, as in the reference implementation.
    const usable = polygonBins.length - (polygonBins.length % 2);
    if (usable >= 4) {
      const points: Array<[number, number]> = [];
      for (let i = 0; i < usable; i += 2) {
        points.push([dequantize(polygonBins[i], width), dequantize(polygonBins[i + 1], height)]);
      }
      const xs = points.map(([x]) => x);
      const ys = points.map(([, y]) => y);
      regions.push({
        label: currentLabel,
        shape: 'polygon',
        box: toPixelBox(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)),
        polygon: points.map(([x, y]) => [Math.round(x), Math.round(y)]),
      });
    }
    polygonBins = [];
  };

  for (const match of raw.matchAll(TOKEN_PATTERN)) {
    const token = match[0];

    if (match[1] !== undefined) {
      // <loc_N>
      if (pendingText.trim()) takeLabel();
      pendingText = '';
      const bin = Number(match[1]);
      if (inPolygon) {
        polygonBins.push(bin);
      } else {
        boxBins.push(bin);
        if (boxBins.length === 4) {
          const [x1, y1, x2, y2] = boxBins;
          regions.push({
            label: currentLabel,
            shape: 'box',
            box: toPixelBox(
              dequantize(x1, width),
              dequantize(y1, height),
              dequantize(x2, width),
              dequantize(y2, height),
            ),
          });
          boxBins = [];
        }
      }
      continue;
    }

    if (token === '<poly>') {
      if (pendingText.trim()) takeLabel();
      boxBins = [];
      inPolygon = true;
      polygonBins = [];
      continue;
    }
    if (token === '<sep>') {
      if (inPolygon) flushPolygon();
      continue;
    }
    if (token === '</poly>') {
      if (inPolygon) flushPolygon();
      inPolygon = false;
      continue;
    }
    if (token.startsWith('<') && token.endsWith('>') && token.length > 1) {
      // Special tokens (<s>, </s>, <pad>, …) and unknown tags are separators, never text.
      if (!SPECIAL_TOKENS.has(token) && pendingText.trim()) takeLabel();
      continue;
    }

    // Plain text. A new phrase discards an incomplete box (malformed output).
    boxBins = [];
    pendingText += token;
    textParts.push(token);
  }

  if (inPolygon) flushPolygon();

  return {
    text: textParts.join('').replace(/\s+/g, ' ').trim(),
    regions,
  };
}
