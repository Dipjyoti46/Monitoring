import type { Letterbox } from './letterbox';
import type {
  DecodeOptions,
  Detection,
  ExecutionProvider,
  ExecutionProviderPreference,
  FrameSize,
  InferenceTimings,
} from './types';

export interface InitRequest {
  type: 'init';
  id: number;
  modelUrl: string;
  /** Expected SHA-256 from the registry; the file is rejected if it differs. */
  sha256: string;
  inputSize: number;
  classes: string[];
  executionProvider: ExecutionProviderPreference;
}

export interface DetectRequest {
  type: 'detect';
  id: number;
  /** Already resized to letterbox.width x letterbox.height (transferred, not copied). */
  bitmap: ImageBitmap;
  letterbox: Letterbox;
  frame: FrameSize;
  decode: DecodeOptions;
}

export interface BenchmarkRequest {
  type: 'benchmark';
  id: number;
  bitmap: ImageBitmap;
  letterbox: Letterbox;
  frame: FrameSize;
  decode: DecodeOptions;
  warmup: number;
  iterations: number;
}

export type WorkerRequest = InitRequest | DetectRequest | BenchmarkRequest;

export interface ReadyResponse {
  type: 'ready';
  id: number;
  executionProvider: ExecutionProvider;
  /** Why the requested provider was not used, if it fell back. */
  fallbackReason: string | null;
  threads: number;
  loadMs: number;
}

export interface DetectResponse {
  type: 'detections';
  id: number;
  detections: Detection[];
  timings: InferenceTimings;
}

export interface BenchmarkResponse {
  type: 'benchmark';
  id: number;
  samples: InferenceTimings[];
  detections: Detection[];
}

export interface ErrorResponse {
  type: 'error';
  id: number;
  message: string;
}

export type WorkerResponse = ReadyResponse | DetectResponse | BenchmarkResponse | ErrorResponse;
