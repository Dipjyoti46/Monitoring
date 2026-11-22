import type { RawImage } from '@huggingface/transformers';
import type { DetectionOutcome } from './detection.types.js';

/**
 * Anything that can decide whether the person in a frame wears headphones. The HTTP API only
 * depends on this interface, so a specialised object detector can replace or complement
 * Florence-2 later without changing the response format.
 */
export interface AccessoryDetector {
  /** Short model name reported in API responses, e.g. "Florence-2-base". */
  readonly modelName: string;
  detect(image: RawImage): Promise<DetectionOutcome>;
}

export const ACCESSORY_DETECTOR = Symbol('ACCESSORY_DETECTOR');
