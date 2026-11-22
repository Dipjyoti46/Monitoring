import type { PixelBox } from '../../ai/florence-output.parser.js';
import type { ImageSize } from '../../ai/florence.types.js';
import type { AccessoryCategory, DetectionStatus, Placement } from '../detection.types.js';

export interface DetectionBoxDto {
  /** Same as `category`; kept as `label` for drawing. */
  label: AccessoryCategory;
  category: AccessoryCategory;
  /** Pixels of the uploaded image (top-left origin). */
  box: PixelBox;
  placement: Placement;
  /** What Florence-2 called the object inside the box when asked to verify it. */
  verifiedAs: string;
}

/** Response body of POST /api/detection/analyze (HTTP 200). */
export interface DetectionResponseDto {
  success: true;
  status: DetectionStatus;
  personDetected: boolean;
  accessoryDetected: boolean;
  category: AccessoryCategory | null;
  /**
   * Always null: Florence-2 produces no calibrated confidence, and Transformers.js does not
   * return generation scores. A made-up number would be misleading.
   */
  confidence: null;
  /** Confirmed accessories; the main one first. Empty when none were confirmed. */
  detections: DetectionBoxDto[];
  /** Plain-language reasons for the result. */
  evidence: string[];
  imageSize: ImageSize;
  model: string;
  /** Server time for this request: upload decode, queue wait and inference. */
  processingTimeMs: number;
  analyzedAt: string;
}

/** Body of every error response (4xx/5xx) from the API. */
export interface ErrorResponseDto {
  success: false;
  status: 'ERROR';
  error: { code: string; message: string };
}
