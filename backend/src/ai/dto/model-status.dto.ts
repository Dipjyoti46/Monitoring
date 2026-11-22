import type { ModelState } from '../florence.types.js';

/** Response body of GET /api/model/status. */
export interface ModelStatusDto {
  loaded: boolean;
  loading: boolean;
  state: ModelState;
  /** Hugging Face model id, e.g. "onnx-community/Florence-2-base". */
  modelName: string;
  /** Execution provider in use (or configured, before the model has loaded). */
  device: string;
  dtype: string;
  loadTimeMs: number | null;
  /** A short, non-sensitive message when loading failed; details go to the server log. */
  error: string | null;
}
