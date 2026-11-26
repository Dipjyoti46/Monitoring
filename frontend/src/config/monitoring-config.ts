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
 * need the face module. All have one class, "headphones" (any headphones or earphones); each runs
 * at the input size it was trained at. The choice is in Detection settings. Threshold 0.35 from the
 * models' test sets (model cards in models/headphone-detection-v*).
 */
const V1 = { id: 'headphone-detection-v1', variant: '416-fp32' } as const;
const V2 = { id: 'headphone-detection-v2', variant: '416-fp32' } as const;
const V3 = { id: 'headphone-detection-v3', variant: '640-fp32' } as const;

export const HEADPHONE_CHOICES = [
  {
    // v3 finds the most earbuds (52% of 246 real-world earphone photos, vs 30% for v2) but missed
    // an over-ear photo that v1 finds (0.82). Together they cover both (docs/architecture.md).
    id: 'v1+v3',
    label: 'v1 + v3 together (recommended)',
    models: [V1, V3],
  },
  { id: 'v3', label: 'v3 only: best for earbuds and wired earphones', models: [V3] },
  { id: 'both', label: 'v1 + v2 together (previous default)', models: [V1, V2] },
  { id: 'v2', label: 'v2 only', models: [V2] },
  { id: 'v1', label: 'v1 only: over-ear headphones (no earbuds)', models: [V1] },
] as const;
export type HeadphoneChoiceId = (typeof HEADPHONE_CHOICES)[number]['id'];

export const HEADPHONE_DETECTION = {
  defaultChoice: 'v1+v3' as HeadphoneChoiceId,
  defaultIntervalMs: 500,
  /** A face older than this no longer says where the head is. */
  faceMaxAgeMs: 1_000,
  /**
   * A detection is still shown this long after the check that found it: one missed check (head
   * turned, motion blur) should not make headphones flicker on and off.
   */
  holdMs: 1_200,
  decode: { minScore: 0.35, includeLabels: ['headphones'] } satisfies DecodeOptions,
};

/** Webcam capture constraints (spec: 640x480). */
export const CAMERA_CONSTRAINTS: MediaTrackConstraints = {
  width: { ideal: 640 },
  height: { ideal: 480 },
  facingMode: 'user',
};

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
