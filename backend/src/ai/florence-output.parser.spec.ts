import {
  boxToLocationTokens,
  dequantize,
  parseFlorenceOutput,
  quantize,
} from './florence-output.parser.js';

describe('quantize / boxToLocationTokens', () => {
  it('maps pixels to bins and back to (nearly) the same pixels', () => {
    expect(quantize(0, 960)).toBe(0);
    expect(quantize(959.9, 960)).toBe(999);
    expect(quantize(5000, 960)).toBe(999);
    expect(quantize(-3, 960)).toBe(0);
    const tokens = boxToLocationTokens({ x: 410, y: 231, width: 403, height: 279 }, 960, 1438);
    expect(tokens).toBe('<loc_427><loc_160><loc_846><loc_354>');
    // Round trip through the parser lands within one bin of the original box.
    const [region] = parseFlorenceOutput(`x${tokens}`, 960, 1438).regions;
    expect(Math.abs(region.box.x - 410)).toBeLessThanOrEqual(1);
    expect(Math.abs(region.box.y - 231)).toBeLessThanOrEqual(2);
  });
});

describe('dequantize', () => {
  it('maps a bin to the centre of its cell', () => {
    expect(dequantize(0, 1000)).toBe(0.5);
    expect(dequantize(999, 1000)).toBe(999.5);
    expect(dequantize(500, 640)).toBeCloseTo(320.32, 2);
  });

  it('clamps out-of-range bins into the image', () => {
    expect(dequantize(-5, 1000)).toBe(0.5);
    expect(dequantize(1500, 1000)).toBe(999.5);
  });
});

describe('parseFlorenceOutput', () => {
  it('parses a real OPEN_VOCABULARY_DETECTION output into original-image pixels', () => {
    // Actual Florence-2-base output for test/fixtures/images/headphones-on-ears.jpg (960x1438).
    const raw = '</s><s>headphones<loc_427><loc_160><loc_846><loc_354></s>';
    const { regions, text } = parseFlorenceOutput(raw, 960, 1438);
    expect(text).toBe('headphones');
    expect(regions).toEqual([
      { label: 'headphones', shape: 'box', box: { x: 410, y: 231, width: 403, height: 279 } },
    ]);
  });

  it('parses several labelled boxes (OD output)', () => {
    const raw =
      '</s><s>headphones<loc_305><loc_546><loc_689><loc_998>human face<loc_239><loc_195><loc_517><loc_707>' +
      'man<loc_103><loc_0><loc_998><loc_998></s>';
    const { regions } = parseFlorenceOutput(raw, 960, 640);
    expect(regions.map((r) => r.label)).toEqual(['headphones', 'human face', 'man']);
    expect(regions[2].box).toEqual({ x: 99, y: 0, width: 860, height: 639 });
  });

  it('reuses the previous label for consecutive boxes without a phrase', () => {
    const raw = '<s>person<loc_0><loc_0><loc_499><loc_999><loc_500><loc_0><loc_999><loc_999></s>';
    const { regions } = parseFlorenceOutput(raw, 1000, 1000);
    expect(regions).toHaveLength(2);
    expect(regions.every((r) => r.label === 'person')).toBe(true);
    expect(regions[1].box.x).toBe(501);
  });

  it('normalises swapped corners', () => {
    const { regions } = parseFlorenceOutput('a<loc_800><loc_900><loc_100><loc_200>', 1000, 1000);
    expect(regions[0].box).toEqual({ x: 101, y: 201, width: 700, height: 700 });
  });

  it('turns polygons into polygon regions with a bounding box', () => {
    const raw =
      '<s>earbud<poly><loc_100><loc_100><loc_200><loc_100><loc_200><loc_300><sep>' +
      '<loc_500><loc_500><loc_600><loc_500><loc_550><loc_700></poly></s>';
    const { regions } = parseFlorenceOutput(raw, 1000, 1000);
    expect(regions).toHaveLength(2);
    expect(regions[0]).toMatchObject({
      label: 'earbud',
      shape: 'polygon',
      box: { x: 101, y: 101, width: 100, height: 200 },
    });
    expect(regions[0].polygon).toHaveLength(3);
    expect(regions[1].label).toBe('earbud');
  });

  it('returns caption text and no regions for pure-text tasks', () => {
    const raw = '</s><s>A woman wearing headphones and playing a record on a turntable.</s>';
    expect(parseFlorenceOutput(raw, 640, 480)).toEqual({
      text: 'A woman wearing headphones and playing a record on a turntable.',
      regions: [],
    });
  });

  it('returns a consistent empty result for empty output', () => {
    expect(parseFlorenceOutput('</s><s></s>', 640, 480)).toEqual({ text: '', regions: [] });
  });

  it('drops an incomplete box instead of inventing coordinates', () => {
    const { regions } = parseFlorenceOutput('<s>headphones<loc_10><loc_20></s>', 640, 480);
    expect(regions).toEqual([]);
  });

  it('rejects non-positive image sizes', () => {
    expect(() => parseFlorenceOutput('x', 0, 480)).toThrow(RangeError);
  });
});
