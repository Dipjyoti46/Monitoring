import {
  BeforeApplicationShutdown,
  Inject,
  Injectable,
  Logger,
  OnApplicationBootstrap,
} from '@nestjs/common';
import { performance } from 'node:perf_hooks';
import type { RawImage } from '@huggingface/transformers';
import { appConfig, type AppConfigType, type ModelDevice } from '../config/app.config.js';
import { SerialQueue } from '../common/utils/serial-queue.js';
import {
  InferenceError,
  InferenceTimeoutError,
  InvalidTaskRequestError,
  ModelNotReadyError,
  ServiceBusyError,
} from './ai.errors.js';
import { describeError, type EngineLog } from './florence.engine.js';
import {
  InlineFlorenceRunner,
  WorkerFlorenceRunner,
  type FlorenceRunner,
} from './florence.runner.js';
import {
  FlorenceTask,
  TASKS_REQUIRING_REGION,
  TASKS_REQUIRING_TEXT,
  type FlorenceTaskRequest,
  type FlorenceTaskResult,
  type ImageAnalysis,
  type ImageSize,
  type ModelState,
  type ModelStatus,
} from './florence.types.js';

const KNOWN_TASKS: ReadonlySet<string> = new Set(Object.values(FlorenceTask));
const MAX_TASKS_PER_IMAGE = 16;

/**
 * Owns the Florence-2 model: loads it once, keeps it in memory, serialises inference, and
 * releases it on shutdown. Nothing outside this service touches model files or ONNX sessions.
 *
 * By default the model runs in a worker thread (see FlorenceEngine for why).
 */
@Injectable()
export class AiService implements OnApplicationBootstrap, BeforeApplicationShutdown {
  private readonly logger = new Logger(AiService.name);
  private readonly queue = new SerialQueue();
  private readonly engineLog: EngineLog = (level, message) => this.logger[level](message);

  private state: ModelState = 'idle';
  private runner: FlorenceRunner | null = null;
  private loadingRunner: FlorenceRunner | null = null;
  private device: ModelDevice | null = null;
  private loadPromise: Promise<void> | null = null;
  private loadTimeMs: number | null = null;
  private lastError: string | null = null;

  constructor(@Inject(appConfig.KEY) private readonly config: AppConfigType) {}

  onApplicationBootstrap(): void {
    if (!this.config.model.loadOnStartup) return;
    // Deliberately not awaited: the HTTP server starts immediately and reports `loading: true`
    // until the model is ready. Failures are recorded in the status and logged.
    this.ensureLoaded().catch(() => undefined);
  }

  async beforeApplicationShutdown(signal?: string): Promise<void> {
    if (this.state === 'disposed') return;
    this.logger.log(
      `Shutting down${signal ? ` (${signal})` : ''}: waiting for in-flight inference`,
    );
    // From here on, queued jobs are rejected; the job already running is allowed to finish.
    this.state = 'disposed';
    // Abort a load in progress (a worker is terminated; an inline load has to run to completion).
    await this.loadingRunner?.dispose().catch(() => undefined);
    if (this.loadPromise) await this.loadPromise.catch(() => undefined);
    await this.queue.drain();
    const runner = this.runner;
    this.runner = null;
    if (runner) {
      await runner
        .dispose()
        .catch((error) => this.logger.warn(`Dispose failed: ${describeError(error)}`));
      this.logger.log('Florence-2 sessions released');
    }
  }

  isReady(): boolean {
    return this.state === 'ready' && this.runner !== null;
  }

  getStatus(): ModelStatus {
    const dtype = this.config.model.dtype;
    return {
      state: this.state,
      loaded: this.isReady(),
      loading: this.state === 'loading',
      modelName: this.config.model.id,
      device: this.device ?? this.config.model.device,
      dtype: typeof dtype === 'string' ? dtype : JSON.stringify(dtype),
      loadTimeMs: this.loadTimeMs,
      error: this.lastError,
    };
  }

  /**
   * Loads the model if needed. Concurrent callers share one load; after a failure (or a worker
   * crash) the next call retries.
   */
  ensureLoaded(): Promise<void> {
    if (this.isReady()) return Promise.resolve();
    if (this.state === 'disposed') return Promise.reject(new ModelNotReadyError(this.state));
    this.loadPromise ??= this.load().finally(() => {
      this.loadPromise = null;
    });
    return this.loadPromise;
  }

  /**
   * Runs one or more Florence-2 tasks on a single image. The vision encoder runs once and every
   * task reuses its output. All coordinates in the result are in pixels of `image`.
   */
  async analyze(
    image: RawImage,
    requests: FlorenceTaskRequest[],
    options?: { timeoutMs?: number },
  ): Promise<ImageAnalysis> {
    this.validateRequests(requests);
    const started = performance.now();
    return this.withImage(
      image,
      async (session) => ({
        imageSize: session.imageSize,
        inferenceSize: session.inferenceSize,
        imageEncodingMs: session.imageEncodingMs,
        results: await session.run(requests),
        totalMs: Math.round(performance.now() - started),
      }),
      options,
    );
  }

  /**
   * Encodes `image` once and hands `fn` a session for running several rounds of tasks against it
   * (e.g. detect, then verify each detected box). The whole callback runs as one queued job, so
   * no other request can touch the model in between, and the features are released afterwards.
   *
   * The deadline (default INFERENCE_TIMEOUT_MS) covers queue time too. It is checked before the
   * image is encoded and between model calls; a single model call is never interrupted.
   */
  async withImage<T>(
    image: RawImage,
    fn: (session: ImageSession) => Promise<T>,
    options?: { timeoutMs?: number },
  ): Promise<T> {
    if (!this.isReady()) throw new ModelNotReadyError(this.state);
    if (this.queue.size >= this.config.maxQueuedRequests) {
      throw new ServiceBusyError(this.queue.size);
    }
    const deadline = Date.now() + (options?.timeoutMs ?? this.config.inferenceTimeoutMs);
    const imageData = {
      data: image.data,
      width: image.width,
      height: image.height,
      channels: image.channels,
    };

    return this.queue.run(async () => {
      // Re-check: shutdown or a worker crash may have happened while this job was queued.
      const runner = this.runner;
      if (!runner || this.state !== 'ready') throw new ModelNotReadyError(this.state);
      if (Date.now() > deadline) throw new InferenceTimeoutError('Timed out waiting in the queue');

      const info = await runner.openImage(imageData, deadline).catch((e) => {
        throw this.toServiceError(e);
      });
      const session: ImageSession = {
        imageSize: info.imageSize,
        inferenceSize: info.inferenceSize,
        imageEncodingMs: info.imageEncodingMs,
        run: async (requests) => {
          this.validateRequests(requests);
          return runner.runTasks(info.imageId, requests, deadline).catch((e) => {
            throw this.toServiceError(e);
          });
        },
      };
      try {
        return await fn(session);
      } finally {
        await runner.closeImage(info.imageId).catch(() => undefined);
      }
    });
  }

  // ---------------------------------------------------------------------------------------------

  private async load(): Promise<void> {
    this.state = 'loading';
    this.lastError = null;
    let runner: FlorenceRunner | null = null;
    try {
      runner = this.config.model.runInWorker
        ? new WorkerFlorenceRunner(this.engineLog)
        : new InlineFlorenceRunner(this.engineLog);
      const self = runner;
      runner.onFatal((error) => this.handleRunnerCrash(self, error));
      this.loadingRunner = runner;
      this.logger.log(
        `Starting Florence-2 (${runner.kind === 'worker' ? 'worker thread' : 'main thread'})`,
      );

      const result = await runner.load({
        model: this.config.model,
        dnsResultOrder: this.config.dnsResultOrder,
      });
      if (this.currentState() !== 'loading') {
        // Shutdown started while an inline load was running.
        await runner.dispose();
        return;
      }
      this.runner = runner;
      this.device = result.device;
      this.loadTimeMs = result.loadTimeMs;
      this.state = 'ready';
    } catch (error) {
      await runner?.dispose().catch(() => undefined);
      if (this.currentState() === 'disposed') throw error; // load aborted by shutdown
      this.state = 'error';
      this.lastError = 'Model failed to load. See server logs for details.';
      this.logger.error(`Failed to load ${this.config.model.id}: ${describeError(error)}`);
      throw error;
    } finally {
      this.loadingRunner = null;
    }
  }

  /** Reads state without TypeScript's narrowing: shutdown can change it across an await. */
  private currentState(): ModelState {
    return this.state;
  }

  /** A worker crash after loading. (During loading, the rejected load call handles it.) */
  private handleRunnerCrash(runner: FlorenceRunner, error: Error): void {
    if (this.runner !== runner) return;
    this.logger.error(`Florence-2 runtime crashed: ${describeError(error)}`);
    this.runner = null;
    if (this.state !== 'disposed') {
      this.state = 'error';
      this.lastError = 'Model runtime stopped unexpectedly. See server logs for details.';
    }
  }

  /** Turns errors from the runner (possibly serialised across the worker) into service errors. */
  private toServiceError(error: unknown): Error {
    if (error instanceof Error && error.name === 'InferenceTimeoutError') {
      return new InferenceTimeoutError();
    }
    this.logger.error(`Inference failed: ${describeError(error)}`);
    return new InferenceError('Florence-2 inference failed', { cause: error });
  }

  private validateRequests(requests: FlorenceTaskRequest[]): void {
    if (requests.length === 0) {
      throw new InvalidTaskRequestError('At least one task is required');
    }
    if (requests.length > MAX_TASKS_PER_IMAGE) {
      throw new InvalidTaskRequestError(`At most ${MAX_TASKS_PER_IMAGE} tasks per image`);
    }
    for (const { task, text, region } of requests) {
      if (!KNOWN_TASKS.has(task)) {
        throw new InvalidTaskRequestError(`Unsupported Florence-2 task: ${task}`);
      }
      const needsText = TASKS_REQUIRING_TEXT.has(task);
      if (needsText && !text?.trim()) {
        throw new InvalidTaskRequestError(`${task} requires a text input`);
      }
      if (!needsText && text !== undefined) {
        throw new InvalidTaskRequestError(`${task} does not take a text input`);
      }
      if (text && (text.length > 200 || /[<>]/.test(text))) {
        throw new InvalidTaskRequestError('Task text must be under 200 characters, without < or >');
      }
      const needsRegion = TASKS_REQUIRING_REGION.has(task);
      if (needsRegion !== (region !== undefined)) {
        throw new InvalidTaskRequestError(
          needsRegion ? `${task} requires a region` : `${task} does not take a region`,
        );
      }
      if (region) {
        const { x, y, width, height } = region;
        if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) {
          throw new InvalidTaskRequestError(
            'Region must have finite coordinates and a positive size',
          );
        }
      }
    }
  }
}

/** A single image held in the model for several rounds of tasks (see AiService.withImage). */
export interface ImageSession {
  readonly imageSize: ImageSize;
  readonly inferenceSize: ImageSize;
  readonly imageEncodingMs: number;
  run(requests: FlorenceTaskRequest[]): Promise<FlorenceTaskResult[]>;
}
