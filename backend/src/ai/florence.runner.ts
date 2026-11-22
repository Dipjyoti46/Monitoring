import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { BACKEND_ROOT } from '../config/app.config.js';
import {
  FlorenceEngine,
  type EngineLoadResult,
  type EngineLog,
  type EngineOptions,
  type RawImageData,
} from './florence.engine.js';
import type { MainToWorker, SerializedError, WorkerToMain } from './florence.protocol.js';
import type {
  FlorenceTaskRequest,
  FlorenceTaskResult,
  ImageSessionInfo,
} from './florence.types.js';

/** Where the Florence-2 engine runs: on the main thread or in a worker thread. */
export interface FlorenceRunner {
  readonly kind: 'inline' | 'worker';
  load(options: EngineOptions): Promise<EngineLoadResult>;
  /** Encodes an image and keeps its features until closeImage (see FlorenceEngine.openImage). */
  openImage(image: RawImageData, deadline?: number): Promise<ImageSessionInfo>;
  runTasks(
    imageId: number,
    requests: FlorenceTaskRequest[],
    deadline?: number,
  ): Promise<FlorenceTaskResult[]>;
  closeImage(imageId: number): Promise<void>;
  dispose(): Promise<void>;
  /** Registers a callback for when the runner dies unexpectedly (e.g. the worker crashed). */
  onFatal(callback: (error: Error) => void): void;
}

/** Runs the engine on the main thread. Simple, but inference blocks the event loop. */
export class InlineFlorenceRunner implements FlorenceRunner {
  readonly kind = 'inline' as const;
  private readonly engine: FlorenceEngine;

  constructor(log: EngineLog) {
    this.engine = new FlorenceEngine(log);
  }

  load(options: EngineOptions) {
    return this.engine.load(options);
  }

  openImage(image: RawImageData, deadline?: number) {
    return this.engine.openImage(image, deadline);
  }

  runTasks(imageId: number, requests: FlorenceTaskRequest[], deadline?: number) {
    return this.engine.runTasks(imageId, requests, deadline);
  }

  async closeImage(imageId: number) {
    this.engine.closeImage(imageId);
  }

  dispose() {
    return this.engine.dispose();
  }

  onFatal(): void {
    // The inline engine cannot die independently of the process.
  }
}

class WorkerCallError extends Error {
  constructor(serialized: SerializedError) {
    super(serialized.message);
    this.name = serialized.name;
    if (serialized.stack) this.stack = serialized.stack;
  }
}

/**
 * Locates the compiled worker script. When running from compiled output it sits next to this
 * file; when running TypeScript sources directly (Vitest), the compiled copy in dist/ is used.
 */
export function resolveWorkerScript(): string {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const candidates = [
    path.join(here, 'florence.worker.js'),
    path.join(BACKEND_ROOT, 'dist', 'ai', 'florence.worker.js'),
  ];
  const found = candidates.find((candidate) => existsSync(candidate));
  if (!found) {
    throw new Error(
      `Florence-2 worker script not found (looked in ${candidates.join(', ')}). Run "npm run build".`,
    );
  }
  return found;
}

/** Runs the engine in a worker thread and talks to it by message passing. */
export class WorkerFlorenceRunner implements FlorenceRunner {
  readonly kind = 'worker' as const;
  private readonly worker: Worker;
  private readonly pending = new Map<
    number,
    { resolve: (value: unknown) => void; reject: (error: Error) => void }
  >();
  private nextId = 1;
  private closed = false;
  private fatalCallback: ((error: Error) => void) | null = null;

  constructor(
    private readonly log: EngineLog,
    workerScript: string = resolveWorkerScript(),
  ) {
    this.worker = new Worker(workerScript, { name: 'florence-2' });
    this.worker.on('message', (message: WorkerToMain) => this.handleMessage(message));
    this.worker.on('error', (error) => this.fail(error));
    this.worker.on('exit', (code) => {
      if (!this.closed)
        this.fail(new Error(`Florence-2 worker exited unexpectedly (code ${code})`));
    });
  }

  load(options: EngineOptions): Promise<EngineLoadResult> {
    return this.call({ type: 'load', options });
  }

  openImage(image: RawImageData, deadline?: number): Promise<ImageSessionInfo> {
    // Copy into a fresh buffer we own, then transfer it (zero-copy) to the worker.
    const data = new Uint8Array(image.data);
    return this.call({ type: 'openImage', image: { ...image, data }, deadline }, [data.buffer]);
  }

  runTasks(
    imageId: number,
    requests: FlorenceTaskRequest[],
    deadline?: number,
  ): Promise<FlorenceTaskResult[]> {
    return this.call({ type: 'runTasks', imageId, requests, deadline });
  }

  async closeImage(imageId: number): Promise<void> {
    await this.call({ type: 'closeImage', imageId });
  }

  /**
   * Releases the model and stops the worker. If a call is still running (e.g. a model download),
   * the worker is terminated and that call is rejected.
   */
  async dispose(): Promise<void> {
    if (this.closed) return;
    try {
      if (this.pending.size === 0) await this.call({ type: 'dispose' });
    } finally {
      this.closed = true;
      await this.worker.terminate();
      const error = new Error('Florence-2 worker was shut down');
      for (const { reject } of this.pending.values()) reject(error);
      this.pending.clear();
    }
  }

  onFatal(callback: (error: Error) => void): void {
    this.fatalCallback = callback;
  }

  private call<T>(
    message: DistributiveOmit<MainToWorker, 'id'>,
    transfer: ArrayBuffer[] = [],
  ): Promise<T> {
    if (this.closed) return Promise.reject(new Error('Florence-2 worker is closed'));
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (value: unknown) => void, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  private handleMessage(message: WorkerToMain): void {
    if (message.type === 'log') {
      this.log(message.level, message.message);
      return;
    }
    const entry = this.pending.get(message.id);
    if (!entry) return;
    this.pending.delete(message.id);
    if (message.type === 'result') entry.resolve(message.value);
    else entry.reject(new WorkerCallError(message.error));
  }

  private fail(error: Error): void {
    if (this.closed) return;
    this.closed = true;
    for (const { reject } of this.pending.values()) reject(error);
    this.pending.clear();
    this.fatalCallback?.(error);
  }
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
