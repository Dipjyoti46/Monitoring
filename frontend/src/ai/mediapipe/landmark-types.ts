import type { HeadPose } from './head-pose';

export type LandmarkerKind = 'face' | 'hand' | 'pose';

/** Normalised box (0–1 of the frame). */
export interface NormalizedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Connection {
  start: number;
  end: number;
}

/**
 * MediaPipe face blendshapes used for liveness, in this order. The first two detect blinks; the
 * rest measure non-rigid facial movement (a photo or a still on a screen has none).
 */
export const FACE_BLENDSHAPES = [
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthPucker',
  'mouthFunnel',
  'mouthPressLeft',
  'mouthPressRight',
  'browInnerUp',
  'browDownLeft',
  'browDownRight',
  'eyeWideLeft',
  'eyeWideRight',
] as const;

export interface FaceObservation {
  /** 478 landmarks, flat [x, y, z, x, y, z, …]; x/y normalised to the frame. */
  landmarks: Float32Array;
  box: NormalizedBox;
  headPose: HeadPose | null;
  /** Raw 4x4 facial transformation matrix (column-major), for calibration and debugging. */
  matrix: number[] | null;
  /** Scores 0–1 for FACE_BLENDSHAPES, in that order; null if not available. */
  blendshapes: Float32Array | null;
}

export interface HandObservation {
  /** 21 landmarks, flat [x, y, z, …], normalised. */
  landmarks: Float32Array;
  box: NormalizedBox;
  /** The candidate's own hand (frames are not mirrored). */
  handedness: 'Left' | 'Right';
  handednessScore: number;
}

export interface PoseObservation {
  /** 33 landmarks, flat [x, y, z, visibility, …], normalised. */
  landmarks: Float32Array;
  box: NormalizedBox;
}

export interface FaceResult {
  kind: 'face';
  faces: FaceObservation[];
}

export interface HandResult {
  kind: 'hand';
  hands: HandObservation[];
}

export interface PoseResult {
  kind: 'pose';
  poses: PoseObservation[];
}

export type LandmarkResult = FaceResult | HandResult | PoseResult;

export type MediaPipeDelegate = 'GPU' | 'CPU';

/** Values per landmark in each flat array. */
export const LANDMARK_STRIDE: Record<LandmarkerKind, number> = { face: 3, hand: 3, pose: 4 };
