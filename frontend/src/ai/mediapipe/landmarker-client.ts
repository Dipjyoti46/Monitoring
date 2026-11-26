import type { FrameSource } from '../yolo/yolo-detector';
import type { Connection, LandmarkerKind, LandmarkResult, MediaPipeDelegate } from './landmark-types';
import type { LandmarkerRequest, LandmarkerResponse } from './landmarker-protocol';

export interface MediaPipeModelEntry {
  id: string;
  task: LandmarkerKind;
  file: string;
  bytes: number;
  sha256: string;
  source: string;
}

export interface LandmarkerOptions {
  kind: LandmarkerKind;
  model: MediaPipeModelEntry;
  delegate: MediaPipeDelegate | 'auto';
  runningMode: 'VIDEO' | 'IMAGE';
  maxResults: number;
}

export interface LandmarkFrame {
  result: LandmarkResult;
  inferenceMs: number;
  frameSize: { width: number; height: number };
}

function frameSizeOf(source: FrameSource): { width: number; height: number } {
  if (source instanceof HTMLVideoElement) return { width: source.videoWidth, height: source.videoHeight };
  if (source instanceof HTMLImageElement) return { width: source.naturalWidth, height: source.naturalHeight };
  return { width: source.width, height: source.height };
}

/** Main-thread handle to one landmarker worker. One frame in flight at a time. */
export class LandmarkerClient {
  private nextId = 1;
  private pending = new Map<number, { resolve: (r: LandmarkerResponse) => void; reject: (e: Error) => void }>();
  private busy = false;
  private disposed = false;
  /** The worker's warm-up frame uses timestamp 0; VIDEO mode needs strictly increasing ones. */
  private lastTimestamp = 0;

  private constructor(
    private readonly worker: Worker,
    readonly options: LandmarkerOptions,
    readonly delegate: MediaPipeDelegate,
    readonly fallbackReason: string | null,
    readonly loadMs: number,
    readonly connections: Record<string, Connection[]>,
  ) {}

  static async create(options: LandmarkerOptions): Promise<LandmarkerClient> {
    const worker = new Worker(new URL('./landmarker.worker.ts', import.meta.url), {
      type: 'module',
      name: `mediapipe-${options.kind}`,
    });
    const ready = await new Promise<LandmarkerResponse>((resolve, reject) => {
      worker.onmessage = (e: MessageEvent<LandmarkerResponse>) => resolve(e.data);
      worker.onerror = (e) => reject(new Error(`${options.kind} landmarker worker failed to start: ${e.message}`));
      const init: LandmarkerRequest = {
        type: 'init',
        id: 0,
        kind: options.kind,
        modelUrl: `/models/${options.model.file}`,
        sha256: options.model.sha256,
        wasmBase: '/mediapipe-wasm',
        delegate: options.delegate,
        runningMode: options.runningMode,
        maxResults: options.maxResults,
      };
      worker.postMessage(init);
    });
    if (ready.type !== 'ready') {
      worker.terminate();
      throw new Error(ready.type === 'error' ? ready.message : `Unexpected response: ${ready.type}`);
    }
    const client = new LandmarkerClient(
      worker,
      options,
      ready.delegate,
      ready.fallbackReason,
      ready.loadMs,
      ready.connections,
    );
    worker.onmessage = (e: MessageEvent<LandmarkerResponse>) => client.handle(e.data);
    worker.onerror = (e) => client.failAll(new Error(`${options.kind} landmarker crashed: ${e.message}`));
    return client;
  }

  get kind(): LandmarkerKind {
    return this.options.kind;
  }

  async detect(source: FrameSource): Promise<LandmarkFrame> {
    if (this.disposed) throw new Error('Landmarker has been disposed');
    if (this.busy) throw new Error('A frame is already being analysed');
    this.busy = true;
    try {
      const frameSize = frameSizeOf(source);
      const bitmap = await createImageBitmap(source);
      // VIDEO mode requires strictly increasing timestamps.
      const timestampMs = Math.max(performance.now(), this.lastTimestamp + 1);
      this.lastTimestamp = timestampMs;
      const response = await new Promise<LandmarkerResponse>((resolve, reject) => {
        const id = this.nextId++;
        this.pending.set(id, { resolve, reject });
        const request: LandmarkerRequest = { type: 'detect', id, bitmap, timestampMs };
        this.worker.postMessage(request, [bitmap]);
      });
      if (response.type === 'error') throw new Error(response.message);
      if (response.type !== 'result') throw new Error(`Unexpected response: ${response.type}`);
      return { result: response.result, inferenceMs: response.inferenceMs, frameSize };
    } finally {
      this.busy = false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.terminate();
    this.failAll(new Error('Landmarker disposed'));
  }

  private handle(response: LandmarkerResponse): void {
    const entry = this.pending.get(response.id);
    if (!entry) return;
    this.pending.delete(response.id);
    entry.resolve(response);
  }

  private failAll(error: Error): void {
    for (const { reject } of this.pending.values()) reject(error);
    this.pending.clear();
  }
}
