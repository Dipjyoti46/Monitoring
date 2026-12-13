export interface BoundingBox {
  /** Pixels of the analysed frame, top-left origin. */
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  classId: number;
  label: string;
  /** The model's own score (0–1). Not a calibrated probability. */
  score: number;
  box: BoundingBox;
}

export type ExecutionProvider = 'webgpu' | 'wasm';
export type ExecutionProviderPreference = ExecutionProvider | 'auto';

export interface InferenceTimings {
  preprocessMs: number;
  inferenceMs: number;
  postprocessMs: number;
  /** Worker-side total (preprocess + inference + postprocess). */
  totalMs: number;
}

export interface FrameSize {
  width: number;
  height: number;
}

export interface DetectionResult {
  /** Boxes in pixels of the whole frame, also when only a region of it was analysed. */
  detections: Detection[];
  frameSize: FrameSize;
  timings: InferenceTimings;
  /** The part of the frame that was analysed, when not the whole frame (frame pixels). */
  region?: BoundingBox;
}

/** Score thresholds and the classes worth reporting. */
export interface DecodeOptions {
  /** Default minimum score. */
  minScore: number;
  /** Per-class minimum scores, by label (e.g. { 'cell phone': 0.3 }). */
  classMinScores?: Record<string, number>;
  /** Only report these labels; all classes when omitted. */
  includeLabels?: string[];
}
