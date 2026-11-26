import type { Connection, LandmarkerKind, LandmarkResult, MediaPipeDelegate } from './landmark-types';

export interface LandmarkerInit {
  type: 'init';
  id: number;
  kind: LandmarkerKind;
  modelUrl: string;
  sha256: string;
  /** Where vision_wasm_module_internal.{js,wasm} are served (same origin). */
  wasmBase: string;
  delegate: MediaPipeDelegate | 'auto';
  /** VIDEO tracks between frames (faster for live video); IMAGE treats each frame independently. */
  runningMode: 'VIDEO' | 'IMAGE';
  /** Max faces / hands / poses to report. */
  maxResults: number;
}

export interface LandmarkerDetect {
  type: 'detect';
  id: number;
  bitmap: ImageBitmap;
  /** Monotonic timestamp in ms (required by VIDEO mode). */
  timestampMs: number;
}

export type LandmarkerRequest = LandmarkerInit | LandmarkerDetect;

export interface LandmarkerReady {
  type: 'ready';
  id: number;
  delegate: MediaPipeDelegate;
  fallbackReason: string | null;
  loadMs: number;
  /** Groups of landmark connections for drawing (e.g. face oval, eyes, lips). */
  connections: Record<string, Connection[]>;
}

export interface LandmarkerOutput {
  type: 'result';
  id: number;
  result: LandmarkResult;
  inferenceMs: number;
}

export interface LandmarkerError {
  type: 'error';
  id: number;
  message: string;
}

export type LandmarkerResponse = LandmarkerReady | LandmarkerOutput | LandmarkerError;
