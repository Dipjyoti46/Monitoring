import type { PixelBox } from '../ai/florence-output.parser.js';
import type { ImageSize } from '../ai/florence.types.js';

export const DetectionStatus = {
  HeadphonesDetected: 'HEADPHONES_DETECTED',
  EarbudsDetected: 'EARBUDS_DETECTED',
  EarphonesDetected: 'EARPHONES_DETECTED',
  NoAccessoriesDetected: 'NO_ACCESSORIES_DETECTED',
  Uncertain: 'UNCERTAIN',
  NoPersonDetected: 'NO_PERSON_DETECTED',
} as const;
export type DetectionStatus = (typeof DetectionStatus)[keyof typeof DetectionStatus];

/** headphones = over-ear/on-ear; earbuds = wireless in-ear; earphones = wired in-ear. */
export type AccessoryCategory = 'headphones' | 'earbuds' | 'earphones';

/** Where an accessory sits relative to the face. */
export type Placement = 'ears' | 'neck' | 'unknown';

export interface AccessoryDetection {
  label: AccessoryCategory;
  category: AccessoryCategory;
  /** Pixels of the uploaded image. */
  box: PixelBox;
  placement: Placement;
  /** What the model called the object inside the box when asked to verify it. */
  verifiedAs: string;
}

/**
 * Where a candidate box came from: generic object detection naming an accessory, the
 * open-vocabulary search, or the areas beside the face where ear cups / earbuds sit.
 */
export type CandidateKind = 'object-detection' | 'search' | 'ear-area';

export interface Candidate {
  kind: CandidateKind;
  /** Human-readable origin, used in the evidence text. */
  source: string;
  box: PixelBox;
  /** What the model called the object inside the box when asked about it. */
  verifiedAs: string;
}

/** Raw model observations for one frame; the input to the (pure) decision step. */
export interface DetectionSignals {
  imageSize: ImageSize;
  /** Generic object detection: people, faces and other objects. */
  objects: Array<{ label: string; box: PixelBox }>;
  candidates: Candidate[];
  /** Short whole-image caption, or null if it was not needed (and so not run). */
  caption: string | null;
}

export interface DetectionOutcome {
  status: DetectionStatus;
  personDetected: boolean;
  accessoryDetected: boolean;
  category: AccessoryCategory | null;
  detections: AccessoryDetection[];
  /** Plain-language reasons for the result, in order. */
  evidence: string[];
}
