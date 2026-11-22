import { parseAppConfig } from '../config/app.config.js';
import {
  categoryOf,
  decide,
  earAreas,
  iou,
  isPersonLabel,
  placementOf,
} from './accessory-classifier.js';
import type { Candidate, DetectionSignals } from './detection.types.js';

const config = parseAppConfig({}).detection; // minFaceWidthRatio 0.2

describe('categoryOf', () => {
  it.each([
    ['headphones', 'headphones'],
    ['woman with headphones', 'headphones'],
    ['a gaming headset', 'headphones'],
    ['A woman with curly hair wearing headphones.', 'headphones'],
    ['earphone', 'earphones'],
    ['ear phones', 'earphones'],
    ['in-ear headphones', 'earphones'],
    ['earbuds', 'earbuds'],
    ['AirPods', 'earbuds'],
    ['wireless earphones', 'earbuds'],
    ['human head', null],
    ['human face', null],
    ['human ear', null],
    ['mobile phone', null],
    ['scarf', null],
    ['glasses', null],
    ['', null],
  ])('%s -> %s', (text, expected) => {
    expect(categoryOf(text)).toBe(expected);
  });
});

describe('isPersonLabel', () => {
  it('accepts people and faces but not head-worn objects', () => {
    expect(isPersonLabel('man')).toBe(true);
    expect(isPersonLabel('human face')).toBe(true);
    expect(isPersonLabel('woman')).toBe(true);
    expect(isPersonLabel('headphones')).toBe(false);
    expect(isPersonLabel('jacket')).toBe(false);
  });
});

describe('placementOf', () => {
  const face = { x: 230, y: 125, width: 267, height: 328 };
  it('puts boxes below the chin at the neck', () => {
    expect(placementOf({ x: 293, y: 350, width: 369, height: 289 }, face)).toBe('neck');
  });
  it('puts boxes level with the face on the ears', () => {
    expect(placementOf({ x: 200, y: 150, width: 330, height: 200 }, face)).toBe('ears');
  });
  it('is unknown without a face', () => {
    expect(placementOf({ x: 0, y: 0, width: 10, height: 10 }, null)).toBe('unknown');
  });
});

describe('earAreas', () => {
  it('straddles both sides of the face, clamped to the image', () => {
    const areas = earAreas(
      { x: 304, y: 111, width: 180, height: 247 },
      { width: 640, height: 360 },
    );
    expect(areas).toEqual([
      { side: 'left', box: { x: 259, y: 111, width: 90, height: 247 } },
      { side: 'right', box: { x: 439, y: 111, width: 90, height: 247 } },
    ]);
    const edge = earAreas({ x: 0, y: 10, width: 100, height: 100 }, { width: 110, height: 200 });
    expect(edge[0].box.x).toBe(0);
    expect(edge[1].box.x + edge[1].box.width).toBeLessThanOrEqual(110);
  });
});

describe('iou', () => {
  it('is 1 for identical boxes and 0 for disjoint ones', () => {
    const box = { x: 10, y: 10, width: 20, height: 20 };
    expect(iou(box, box)).toBe(1);
    expect(iou(box, { x: 100, y: 100, width: 5, height: 5 })).toBe(0);
  });

  it('keeps a close-up ear-cup box apart from the whole-head box (regression)', () => {
    // Webcam close-up: the search returned the head and, separately, the ear cups. They overlap
    // by ~0.60; with a 0.6 duplicate threshold the ear-cup box (the only one confirmed as
    // headphones) was discarded. The detector now uses 0.85.
    const head = { x: 275, y: 30, width: 279, height: 329 };
    const cups = { x: 276, y: 155, width: 271, height: 204 };
    expect(iou(head, cups)).toBeGreaterThan(0.6);
    expect(iou(head, cups)).toBeLessThan(0.85);
  });
});

const search = (box: Candidate['box'], verifiedAs: string): Candidate => ({
  kind: 'search',
  source: 'search box for "earphones"',
  box,
  verifiedAs,
});
const ear = (side: string, box: Candidate['box'], verifiedAs: string): Candidate => ({
  kind: 'ear-area',
  source: `${side} ear area`,
  box,
  verifiedAs,
});

// Real Florence-2-base observations (Phase 2 runs on the fixtures and on 640x360
// webcam-style crops of them, which is what the frontend uploads).
const OBSERVED: Record<string, DetectionSignals> = {
  'headphones-on-ears': {
    imageSize: { width: 960, height: 1438 },
    objects: [
      { label: 'human face', box: { x: 456, y: 166, width: 265, height: 373 } },
      { label: 'woman', box: { x: 60, y: 37, width: 884, height: 1075 } },
    ],
    candidates: [search({ x: 410, y: 231, width: 412, height: 279 }, 'headphones')],
    caption: null,
  },
  'headphones-on-ears, webcam crop': {
    imageSize: { width: 640, height: 360 },
    objects: [
      { label: 'human face', box: { x: 304, y: 111, width: 180, height: 247 } },
      { label: 'woman', box: { x: 148, y: 26, width: 437, height: 333 } },
    ],
    candidates: [
      search({ x: 275, y: 30, width: 279, height: 329 }, 'human head'),
      search({ x: 276, y: 155, width: 271, height: 204 }, 'headphones'),
    ],
    caption: null,
  },
  'headphones-around-neck, webcam crop': {
    imageSize: { width: 640, height: 360 },
    objects: [
      { label: 'headphones', box: { x: 215, y: 233, width: 226, height: 126 } },
      { label: 'human face', box: { x: 154, y: 83, width: 179, height: 217 } },
      { label: 'man', box: { x: 114, y: 0, width: 496, height: 359 } },
    ],
    candidates: [
      {
        kind: 'object-detection',
        source: 'object detection box "headphones"',
        box: { x: 215, y: 233, width: 226, height: 126 },
        verifiedAs: 'headphones',
      },
    ],
    caption: null,
  },
  'wired-earphones-side': {
    imageSize: { width: 960, height: 720 },
    objects: [
      { label: 'human face', box: { x: 499, y: 164, width: 88, height: 229 } },
      { label: 'man', box: { x: 68, y: 0, width: 751, height: 719 } },
    ],
    candidates: [
      search({ x: 474, y: 164, width: 171, height: 258 }, 'human face'),
      search({ x: 525, y: 212, width: 89, height: 210 }, 'earphone'),
    ],
    caption: null,
  },
  'wired-earphones-frontal, webcam crop': {
    imageSize: { width: 640, height: 360 },
    objects: [
      { label: 'human face', box: { x: 157, y: 129, width: 117, height: 153 } },
      { label: 'man', box: { x: 59, y: 106, width: 325, height: 253 } },
    ],
    candidates: [
      search({ x: 270, y: 191, width: 34, height: 59 }, 'human ear'),
      ear('left', { x: 128, y: 129, width: 58, height: 153 }, 'human head'),
      ear('right', { x: 245, y: 129, width: 58, height: 153 }, 'human head'),
    ],
    caption: null, // face too small, so the caption check is skipped
  },
  'no-accessory, webcam crop': {
    imageSize: { width: 640, height: 360 },
    objects: [
      { label: 'human face', box: { x: 247, y: 116, width: 165, height: 208 } },
      { label: 'man', box: { x: 141, y: 51, width: 378, height: 308 } },
    ],
    candidates: [
      search({ x: 232, y: 50, width: 191, height: 154 }, 'human head'),
      ear('left', { x: 206, y: 116, width: 82, height: 208 }, 'human head'),
      ear('right', { x: 371, y: 116, width: 82, height: 208 }, 'human face'),
    ],
    caption: 'A man in a purple shirt smiles at the camera.',
  },
};

describe('decide (recorded observations)', () => {
  it('headphones on the ears', () => {
    const out = decide(OBSERVED['headphones-on-ears'], config);
    expect(out).toMatchObject({
      status: 'HEADPHONES_DETECTED',
      personDetected: true,
      accessoryDetected: true,
      category: 'headphones',
    });
    expect(out.detections[0]).toMatchObject({ label: 'headphones', placement: 'ears' });
  });

  it('headphones on the ears, webcam close-up: the ear-cup box wins over the head box', () => {
    const out = decide(OBSERVED['headphones-on-ears, webcam crop'], config);
    expect(out.status).toBe('HEADPHONES_DETECTED');
    expect(out.detections).toHaveLength(1);
    expect(out.detections[0].box).toEqual({ x: 276, y: 155, width: 271, height: 204 });
  });

  it('headphones around the neck are reported, with the placement', () => {
    const out = decide(OBSERVED['headphones-around-neck, webcam crop'], config);
    expect(out.status).toBe('HEADPHONES_DETECTED');
    expect(out.detections[0].placement).toBe('neck');
    expect(out.evidence.join(' ')).toMatch(/around the neck/);
  });

  it('wired earphones from the side', () => {
    const out = decide(OBSERVED['wired-earphones-side'], config);
    expect(out.status).toBe('EARPHONES_DETECTED');
    expect(out.detections.map((d) => d.verifiedAs)).toEqual(['earphone']);
  });

  it('a small face with nothing confirmed is UNCERTAIN, never "no accessories"', () => {
    const out = decide(OBSERVED['wired-earphones-frontal, webcam crop'], config);
    expect(out).toMatchObject({ status: 'UNCERTAIN', personDetected: true, category: null });
    expect(out.evidence.join(' ')).toMatch(/18% of the frame width/);
  });

  it('no accessory: clear face, both ear areas checked, caption agrees', () => {
    const out = decide(OBSERVED['no-accessory, webcam crop'], config);
    expect(out).toMatchObject({
      status: 'NO_ACCESSORIES_DETECTED',
      personDetected: true,
      accessoryDetected: false,
      category: null,
      detections: [],
    });
    expect(out.evidence.at(-1)).toMatch(/both ear areas checked, the caption mentions none/);
  });
});

describe('decide (safety rules)', () => {
  const clear = OBSERVED['no-accessory, webcam crop'];

  it('the caption vetoes "no accessories"', () => {
    const out = decide({ ...clear, caption: 'A man wearing headphones.' }, config);
    expect(out.status).toBe('UNCERTAIN');
    expect(out.evidence.join(' ')).toMatch(/caption .* mentions headphones/);
  });

  it('without the caption check, there is no "no accessories"', () => {
    expect(decide({ ...clear, caption: null }, config).status).toBe('UNCERTAIN');
  });

  it('without the ear-area check, there is no "no accessories"', () => {
    const candidates = clear.candidates.filter((c) => c.kind !== 'ear-area');
    expect(decide({ ...clear, candidates }, config).status).toBe('UNCERTAIN');
  });

  it('an ear area confirmed as an accessory is a detection on the ears', () => {
    const candidates = [ear('left', { x: 259, y: 111, width: 90, height: 247 }, 'headphones')];
    const out = decide({ ...clear, candidates, caption: null }, config);
    expect(out).toMatchObject({ status: 'HEADPHONES_DETECTED', category: 'headphones' });
    expect(out.detections[0].placement).toBe('ears');
  });

  it('no person', () => {
    const out = decide(
      {
        imageSize: { width: 640, height: 480 },
        objects: [{ label: 'chair', box: { x: 0, y: 0, width: 50, height: 50 } }],
        candidates: [],
        caption: null,
      },
      config,
    );
    expect(out).toMatchObject({
      status: 'NO_PERSON_DETECTED',
      personDetected: false,
      detections: [],
    });
  });

  it('a person without a visible face is UNCERTAIN', () => {
    const out = decide(
      {
        imageSize: { width: 640, height: 480 },
        objects: [{ label: 'man', box: { x: 0, y: 0, width: 600, height: 480 } }],
        candidates: [],
        caption: 'A man from behind.',
      },
      config,
    );
    expect(out.status).toBe('UNCERTAIN');
    expect(out.evidence.join(' ')).toMatch(/No face/);
  });

  it('picks the most frequently confirmed category and lists it first', () => {
    const out = decide(
      {
        ...clear,
        candidates: [
          search({ x: 230, y: 180, width: 30, height: 60 }, 'headphones'),
          search({ x: 240, y: 180, width: 20, height: 30 }, 'earbud'),
          search({ x: 440, y: 180, width: 20, height: 30 }, 'earbuds'),
        ],
      },
      config,
    );
    expect(out.status).toBe('EARBUDS_DETECTED');
    expect(out.detections.map((d) => d.category)).toEqual(['earbuds', 'earbuds', 'headphones']);
  });
});
