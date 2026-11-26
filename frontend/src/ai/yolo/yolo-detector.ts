import { computeLetterbox } from './letterbox';
import { variantUrl, type ModelVariant, type RegisteredModel } from './model-registry';
import type { WorkerRequest, WorkerResponse } from './yolo-protocol';
import type {
  BoundingBox,
  DecodeOptions,
  DetectionResult,
  ExecutionProvider,
  ExecutionProviderPreference,
  InferenceTimings,
  Detection,
} from './types';

/** A frame source: a playing <video>, an <img>, a canvas or an ImageBitmap. */
export type FrameSource = HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap;

export class DetectorBusyError extends Error {
  constructor() {
    super('A frame is already being analysed');
    this.name = 'DetectorBusyError';
  }
}

/** Detections in pixels of a region -> pixels of the whole frame. */
export function offsetDetections(detections: Detection[], region: BoundingBox): Detection[] {
  return detections.map((d) => ({ ...d, box: { ...d.box, x: d.box.x + region.x, y: d.box.y + region.y } }));
}

function frameSizeOf(source: FrameSource): { width: number; height: number } {
  if (source instanceof HTMLVideoElement) return { width: source.videoWidth, height: source.videoHeight };
  if (source instanceof HTMLImageElement) return { width: source.naturalWidth, height: source.naturalHeight };
  return { width: source.width, height: source.height };
}

export interface YoloDetectorOptions {
  model: RegisteredModel;
  variant: ModelVariant;
  executionProvider: ExecutionProviderPreference;
  decode: DecodeOptions;
}

/**
 * Main-thread handle to a YOLO worker. One frame at a time: calling `detect` while a frame is in
 * flight throws DetectorBusyError (the scheduler normally prevents this).
 */
export class YoloDetector {
  private nextId = 1;
  private pending = new Map<number, { resolve: (r: WorkerResponse) => void; reject: (e: Error) => void }>();
  private busy = false;
  private disposed = false;

  private constructor(
    private readonly worker: Worker,
    readonly options: YoloDetectorOptions,
    readonly executionProvider: ExecutionProvider,
    readonly fallbackReason: string | null,
    readonly threads: number,
    readonly loadMs: number,
  ) {}

  static async create(options: YoloDetectorOptions): Promise<YoloDetector> {
    const worker = new Worker(new URL('./yolo.worker.ts', import.meta.url), {
      type: 'module',
      name: `yolo-${options.model.id}-${options.variant.id}`,
    });
    const placeholder = { pending: new Map<number, (r: WorkerResponse) => void>() };
    worker.onmessage = (e: MessageEvent<WorkerResponse>) => placeholder.pending.get(e.data.id)?.(e.data);
    const ready = await new Promise<WorkerResponse>((resolve, reject) => {
      placeholder.pending.set(0, resolve);
      worker.onerror = (e) => reject(new Error(`YOLO worker failed to start: ${e.message}`));
      const init: WorkerRequest = {
        type: 'init',
        id: 0,
        modelUrl: variantUrl(options.variant),
        sha256: options.variant.sha256,
        inputSize: options.variant.inputSize,
        classes: options.model.classes,
        executionProvider: options.executionProvider,
      };
      worker.postMessage(init);
    });
    if (ready.type === 'error') {
      worker.terminate();
      throw new Error(ready.message);
    }
    if (ready.type !== 'ready') {
      worker.terminate();
      throw new Error(`Unexpected worker response: ${ready.type}`);
    }
    const detector = new YoloDetector(
      worker,
      options,
      ready.executionProvider,
      ready.fallbackReason,
      ready.threads,
      ready.loadMs,
    );
    worker.onmessage = (e: MessageEvent<WorkerResponse>) => detector.handle(e.data);
    worker.onerror = (e) => detector.failAll(new Error(`YOLO worker crashed: ${e.message}`));
    return detector;
  }

  get isBusy(): boolean {
    return this.busy;
  }

  /**
   * Analyses one frame, or only `region` of it (whole pixels inside the frame, e.g. a crop around
   * the head). Detections are always in pixels of the whole `source`.
   */
  async detect(source: FrameSource, region?: BoundingBox): Promise<DetectionResult> {
    if (this.disposed) throw new Error('Detector has been disposed');
    if (this.busy) throw new DetectorBusyError();
    this.busy = true;
    try {
      const full = frameSizeOf(source);
      const analysed = region ? { width: region.width, height: region.height } : full;
      const letterbox = computeLetterbox(analysed.width, analysed.height, this.options.variant.inputSize);
      // The browser crops and scales while creating the bitmap (fast, native) and transfers it.
      const resize = { resizeWidth: letterbox.width, resizeHeight: letterbox.height, resizeQuality: 'medium' } as const;
      const bitmap = region
        ? await createImageBitmap(source, region.x, region.y, region.width, region.height, resize)
        : await createImageBitmap(source, resize);
      const response = await this.call(
        { type: 'detect', id: this.nextId++, bitmap, letterbox, frame: analysed, decode: this.options.decode },
        [bitmap],
      );
      if (response.type !== 'detections') throw new Error(`Unexpected worker response: ${response.type}`);
      return {
        detections: region ? offsetDetections(response.detections, region) : response.detections,
        frameSize: full,
        timings: response.timings,
        ...(region && { region }),
      };
    } finally {
      this.busy = false;
    }
  }

  /** Runs the full pipeline repeatedly on one image inside the worker and returns each timing. */
  async benchmark(
    source: FrameSource,
    warmup: number,
    iterations: number,
  ): Promise<{ samples: InferenceTimings[]; detections: Detection[] }> {
    const frame = frameSizeOf(source);
    const letterbox = computeLetterbox(frame.width, frame.height, this.options.variant.inputSize);
    const bitmap = await createImageBitmap(source, {
      resizeWidth: letterbox.width,
      resizeHeight: letterbox.height,
      resizeQuality: 'medium',
    });
    const response = await this.call(
      {
        type: 'benchmark',
        id: this.nextId++,
        bitmap,
        letterbox,
        frame,
        decode: this.options.decode,
        warmup,
        iterations,
      },
      [bitmap],
    );
    if (response.type !== 'benchmark') throw new Error(`Unexpected worker response: ${response.type}`);
    return { samples: response.samples, detections: response.detections };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.terminate();
    this.failAll(new Error('Detector disposed'));
  }

  private call(request: WorkerRequest, transfer: Transferable[]): Promise<WorkerResponse> {
    return new Promise((resolve, reject) => {
      this.pending.set(request.id, {
        resolve: (response) => (response.type === 'error' ? reject(new Error(response.message)) : resolve(response)),
        reject,
      });
      this.worker.postMessage(request, transfer);
    });
  }

  private handle(response: WorkerResponse): void {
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
