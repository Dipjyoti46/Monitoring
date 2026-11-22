import type { FlorenceRegion, PixelBox } from './florence-output.parser.js';

/**
 * Florence-2 task tokens used by this application. The model's processor config turns each one
 * into its natural-language prompt (e.g. `<OPEN_VOCABULARY_DETECTION>` + "headphones" becomes
 * "Locate headphones in the image.").
 */
export const FlorenceTask = {
  Caption: '<CAPTION>',
  DetailedCaption: '<DETAILED_CAPTION>',
  MoreDetailedCaption: '<MORE_DETAILED_CAPTION>',
  ObjectDetection: '<OD>',
  DenseRegionCaption: '<DENSE_REGION_CAPTION>',
  OpenVocabularyDetection: '<OPEN_VOCABULARY_DETECTION>',
  CaptionToPhraseGrounding: '<CAPTION_TO_PHRASE_GROUNDING>',
  /** "What is the region <box>?" — names the object inside a box. */
  RegionToCategory: '<REGION_TO_CATEGORY>',
  /** "What does the region <box> describe?" — short description of a box. */
  RegionToDescription: '<REGION_TO_DESCRIPTION>',
} as const;
export type FlorenceTask = (typeof FlorenceTask)[keyof typeof FlorenceTask];

/** Tasks that need extra text (the thing to locate / the caption to ground). */
export const TASKS_REQUIRING_TEXT: ReadonlySet<FlorenceTask> = new Set([
  FlorenceTask.OpenVocabularyDetection,
  FlorenceTask.CaptionToPhraseGrounding,
]);

/** Tasks that ask about one box in the image. */
export const TASKS_REQUIRING_REGION: ReadonlySet<FlorenceTask> = new Set([
  FlorenceTask.RegionToCategory,
  FlorenceTask.RegionToDescription,
]);

export interface FlorenceTaskRequest {
  task: FlorenceTask;
  /** Required for OPEN_VOCABULARY_DETECTION and CAPTION_TO_PHRASE_GROUNDING. */
  text?: string;
  /** Required for REGION_TO_* tasks: the box to ask about, in pixels of the original image. */
  region?: PixelBox;
}

export interface FlorenceTaskResult {
  task: FlorenceTask;
  text?: string;
  region?: PixelBox;
  /** The natural-language prompt actually sent to the model. */
  prompt: string;
  /** Decoded output, special and location tokens included. */
  rawOutput: string;
  /** Output with special and location tokens removed. */
  outputText: string;
  /** Detected regions in pixels of the original image (empty for caption tasks). */
  regions: FlorenceRegion[];
  /** Length of the output sequence, decoder start token included. */
  outputTokens: number;
  durationMs: number;
}

export interface ImageSize {
  width: number;
  height: number;
}

/** An image whose vision-encoder features are held in memory for several rounds of tasks. */
export interface ImageSessionInfo {
  imageId: number;
  /** Size of the image the caller supplied; all region coordinates refer to it. */
  imageSize: ImageSize;
  /** Size actually fed to the processor (after optional aspect-preserving downscale). */
  inferenceSize: ImageSize;
  /** Time spent in preprocessing + the vision encoder. */
  imageEncodingMs: number;
}

export interface ImageAnalysis {
  imageSize: ImageSize;
  inferenceSize: ImageSize;
  imageEncodingMs: number;
  results: FlorenceTaskResult[];
  totalMs: number;
}

export type ModelState = 'idle' | 'loading' | 'ready' | 'error' | 'disposed';

export interface ModelStatus {
  state: ModelState;
  loaded: boolean;
  loading: boolean;
  modelName: string;
  device: string;
  dtype: string;
  loadTimeMs: number | null;
  error: string | null;
}
