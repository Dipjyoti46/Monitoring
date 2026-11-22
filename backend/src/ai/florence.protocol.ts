import type {
  EngineLoadResult,
  EngineLogLevel,
  EngineOptions,
  RawImageData,
} from './florence.engine.js';
import type {
  FlorenceTaskRequest,
  FlorenceTaskResult,
  ImageSessionInfo,
} from './florence.types.js';

/** Messages from the main thread to the Florence-2 worker. */
export type MainToWorker =
  | { id: number; type: 'load'; options: EngineOptions }
  | { id: number; type: 'openImage'; image: RawImageData; deadline?: number }
  | {
      id: number;
      type: 'runTasks';
      imageId: number;
      requests: FlorenceTaskRequest[];
      deadline?: number;
    }
  | { id: number; type: 'closeImage'; imageId: number }
  | { id: number; type: 'dispose' };

export interface SerializedError {
  name: string;
  message: string;
  stack?: string;
}

export type WorkerResultValue = EngineLoadResult | ImageSessionInfo | FlorenceTaskResult[] | null;

/** Messages from the Florence-2 worker to the main thread. */
export type WorkerToMain =
  | { id: number; type: 'result'; value: WorkerResultValue }
  | { id: number; type: 'error'; error: SerializedError }
  | { type: 'log'; level: EngineLogLevel; message: string };

export function serializeError(error: unknown): SerializedError {
  if (error instanceof Error) {
    const cause = error.cause instanceof Error ? ` (cause: ${error.cause.message})` : '';
    return { name: error.name, message: `${error.message}${cause}`, stack: error.stack };
  }
  return { name: 'Error', message: String(error) };
}
