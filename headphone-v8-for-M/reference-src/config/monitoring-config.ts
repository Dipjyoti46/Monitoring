import type { DecodeOptions, ExecutionProviderPreference } from '../ai/yolo/types';

/**
 * Tunable monitoring settings, kept out of component code. Values are starting points from the
 * spec and the reference runs (test-assets/reference), to be tuned on real laptops.
 */
export const GENERAL_DETECTION = {
  modelId: 'general-detection-v1',
  /** Registry variant; see docs/performance-testing.md for the trade-offs. */
  defaultVariant: '640-fp32',
  defaultExecutionProvider: 'auto' as ExecutionProviderPreference,
  /** Spec: YOLO every 250–500 ms. */
  defaultIntervalMs: 400,
  decode: {
    minScore: 0.5,
    // Phones are small and scored lower than people (0.38 on the frontal webcam test photo).
    // Laptops and monitors ("tv" in COCO) are screens that can show a face (see face-presence.ts).
    classMinScores: { 'cell phone': 0.3, laptop: 0.4, tv: 0.4 },
    includeLabels: ['person', 'cell phone', 'laptop', 'tv'],
  } satisfies DecodeOptions,
};

/**
 * Custom headphone detectors (experimental), run on a crop around the candidate's head, so they
 * need the face module. v1-v4 have one class, "headphones" (any headphones or earphones); v5 has
 * two, "headphones" (over-ear, on-ear, headsets) and "earbuds" (wired and wireless). Each runs at
 * the input size it was trained at. The choice is in Detection settings. Threshold 0.35 from the
 * models' test sets (model cards in models/headphone-detection-v*); `classMinScores` overrides it
 * per class for one model.
 */
const V1 = { id: 'headphone-detection-v1', variant: '416-fp32' } as const;
const V2 = { id: 'headphone-detection-v2', variant: '416-fp32' } as const;
const V3 = { id: 'headphone-detection-v3', variant: '640-fp32' } as const;
const V4 = { id: 'headphone-detection-v4', variant: '640-fp32' } as const;
/** v1 and v3 fused into one ONNX model (models/scripts/fuse_headphone_models.py): one worker, one call. */
const V1V3 = { id: 'headphone-detection-v1v3', variant: '640-fp32' } as const;
const V5 = { id: 'headphone-detection-v5', variant: '640-fp32' } as const;
/**
 * v5 on its own: earbuds count from 0.2. On the held-out test that finds more earbuds than v1 + v3
 * (59% vs 57%; webcam quality 50% vs 46%) with similar false alarms on heads (9% / 3% vs 7% / 3%).
 */
const V5_ALONE = { ...V5, classMinScores: { earbuds: 0.2 } } as const;
/**
 * v1 and v5 fused into one ONNX model (fuse_headphone_models.py --second v5): v1's steady over-ear
 * detection (it finds headphones on the ears where v3 and v5 miss them in the app) plus v5's two
 * classes, earbuds from 0.2.
 */
const V1V5 = { id: 'headphone-detection-v1v5', variant: '640-fp32', classMinScores: { earbuds: 0.2 } } as const;
/**
 * v6: v5's data plus five more Roboflow projects (worn-head crops, real-world earbuds, products);
 * earbuds count from 0.25. On the v6 held-out test, against v1 + v3: earbuds worn on heads 75% vs
 * 67% (webcam quality 75% vs 42%), worn headphones at webcam quality 87% vs 67%, false alarms on
 * heads 9% / 3% vs 7% / 3%, on other objects 3% vs 27% (models/headphone-detection-v6/MODEL_CARD.md).
 */
const V6 = { id: 'headphone-detection-v6', variant: '640-fp32', classMinScores: { earbuds: 0.25 } } as const;
/**
 * v8: v6 fine-tuned with small-scale copies (earbuds 6-20 camera pixels, as the head crop and the
 * ear close-up give them); earbuds count from 0.25. On v8's held-out test against v6, with the box on
 * the device: real-world earbuds 78% vs 65% (webcam quality 57% vs 41%), small earbuds 13% vs 7%,
 * headphones at webcam quality 84% vs 78%; false alarms on heads 6.2% vs 5.7%, elsewhere 3.5% vs
 * 3.7% (models/headphone-detection-v8/MODEL_CARD.md).
 */
const V8 = { id: 'headphone-detection-v8', variant: '640-fp32', classMinScores: { earbuds: 0.25 } } as const;

export const HEADPHONE_CHOICES = [
  {
    // Better than v6 on small and worn earbuds (see V8), same false alarms. Not the default until
    // confirmed on a live webcam.
    id: 'v8',
    label: 'v8: headphones + earbuds, small earbuds (newest)',
    models: [V8],
  },
  {
    // The best single model on the v6 held-out test (see V6). Not the default until confirmed on a
    // live webcam.
    id: 'v6',
    label: 'v6: headphones + earbuds, one model',
    models: [V6],
  },
  {
    // The most found on the v6 test: real-world earbuds 69% (webcam quality 61%) vs 55% / 48% for
    // v6 alone, but more false alarms on heads (12% / 4% vs 9% / 3%).
    id: 'v6+v3',
    label: 'v6 + v3 together (most found, more false alarms)',
    models: [V6, V3],
  },
  {
    // Best balance on the held-out test, against v1 + v3: worn headphones 93% vs 85% (webcam
    // quality 85% vs 78%), real-world earbuds 61% vs 57% (webcam quality 51% vs 46%), false alarms
    // on heads 11% / 3% vs 7% / 3%. Not the default until confirmed on a live webcam (v4 was not).
    id: 'v1v5',
    label: 'v1 + v5 in one model (new: names headphones / earbuds)',
    models: [V1V5],
  },
  {
    // The default since 2026-11-26. v1 and v3 unchanged inside one graph, so it finds what the pair
    // finds (same decision on 99.8% of 2,488 held-out test crops), in one worker and one call.
    id: 'v1v3',
    label: 'v1 + v3 in one model (recommended)',
    models: [V1V3],
  },
  {
    // v3 finds the most earbuds (52% of 246 real-world earphone photos, vs 30% for v2) but missed
    // an over-ear photo that v1 finds (0.82). Together they cover both (docs/architecture.md).
    // The same two networks as 'v1v3', run as two models in two workers.
    id: 'v1+v3',
    label: 'v1 + v3 as two models',
    models: [V1, V3],
  },
  {
    // One model trained from v3 with v1's and v3's boxes combined. On the held-out test it matched
    // the pair on earbuds (58% vs 57%) with fewer false alarms (12% vs 27%), but was weaker on
    // worn over-ear headphones (70% vs 85% of 27 crops), and on a live webcam it missed what the
    // pair found.
    id: 'v4',
    label: 'v4: one combined model (experimental)',
    models: [V4],
  },
  {
    // Two classes from all earbud and headphone datasets under one label scheme, with webcam-quality
    // copies and ear close-ups (models/headphone-detection-v5/MODEL_CARD.md).
    id: 'v5',
    label: 'v5: headphones + earbuds, one model (new)',
    models: [V5_ALONE],
  },
  {
    // The most found on the held-out test: real-world earbuds 65% (webcam quality 57%), worn
    // headphones at webcam quality 89%, against 57% / 46% / 78% for v1 + v3; false alarms on heads
    // 10% / 3% (v1 + v3: 7% / 3%).
    id: 'v5+v3',
    label: 'v5 + v3 together (most earbuds found)',
    models: [V5, V3],
  },
  { id: 'v3', label: 'v3 only', models: [V3] },
  { id: 'both', label: 'v1 + v2 together', models: [V1, V2] },
  { id: 'v2', label: 'v2 only', models: [V2] },
  { id: 'v1', label: 'v1 only: over-ear headphones (no earbuds)', models: [V1] },
] as const;
export type HeadphoneChoiceId = (typeof HEADPHONE_CHOICES)[number]['id'];

export const HEADPHONE_DETECTION = {
  defaultChoice: 'v1v3' as HeadphoneChoiceId,
  defaultIntervalMs: 500,
  /** A face older than this no longer says where the head is. */
  faceMaxAgeMs: 1_000,
  /**
   * A detection is still shown this long after the check that found it: one missed check (head
   * turned, motion blur) should not make headphones flicker on and off.
   */
  holdMs: 1_200,
  // v5 has two classes, headphones and earbuds; v1–v4 only "headphones" (any device).
  decode: { minScore: 0.35, includeLabels: ['headphones', 'earbuds'] } satisfies DecodeOptions,
};

/** Webcam capture constraints (spec: 640x480). */
export const CAMERA_CONSTRAINTS: MediaTrackConstraints = {
  width: { ideal: 640 },
  height: { ideal: 480 },
  facingMode: 'user',
};

/**
 * Camera resolution (Detection settings). 640x480 is the spec; at 1280x720 the head crop and the
 * ear close-ups have twice the detail, so small earbuds are a few pixels wider (the models still
 * see a 640 crop, from more pixels). Ideal values: a camera that cannot do it gives what it can.
 */
export const CAMERA_RESOLUTIONS = {
  '640x480': CAMERA_CONSTRAINTS,
  '1280x720': { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
} as const satisfies Record<string, MediaTrackConstraints>;
export type CameraResolution = keyof typeof CAMERA_RESOLUTIONS;

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '/api';

/**
 * MediaPipe landmarkers. Intervals follow the spec (face 100–200 ms, hands 100–250 ms,
 * pose 250–500 ms); each runs in its own worker on the GPU delegate when available.
 */
export const MEDIAPIPE = {
  delegate: 'auto' as 'auto' | 'GPU' | 'CPU',
  face: { modelId: 'face-landmarker-v1', maxResults: 3, defaultIntervalMs: 150 },
  hand: { modelId: 'hand-landmarker-v1', maxResults: 2, defaultIntervalMs: 200 },
  pose: { modelId: 'pose-landmarker-lite-v1', maxResults: 1, defaultIntervalMs: 400 },
};
