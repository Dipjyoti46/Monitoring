import { FlorenceTask, type FlorenceTaskRequest } from './florence.types.js';

/** The open-vocabulary targets from the project brief. */
export const ACCESSORY_TARGETS = [
  'headphones',
  'earbuds',
  'earphones',
  'person wearing headphones',
  'person wearing earbuds',
] as const;

/**
 * A broad set of tasks used to study what Florence-2 sees in an image before committing to a
 * classification strategy: free-form captions, generic object detection, and open-vocabulary
 * detection for each accessory target.
 */
export const EXPLORATION_PROBES: FlorenceTaskRequest[] = [
  { task: FlorenceTask.Caption },
  { task: FlorenceTask.DetailedCaption },
  { task: FlorenceTask.ObjectDetection },
  ...ACCESSORY_TARGETS.map((text) => ({ task: FlorenceTask.OpenVocabularyDetection, text })),
];
