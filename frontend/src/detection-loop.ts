import { ApiError } from './api';
import type { DetectionResponse } from './types';

export interface LoopStats {
  framesSent: number;
  framesAnalysed: number;
  errors: number;
  consecutiveErrors: number;
}

export interface Timers {
  setTimeout: (callback: () => void, ms: number) => unknown;
  clearTimeout: (handle: unknown) => void;
  now: () => number;
}

export interface DetectionLoopOptions {
  /** Minimum time between the starts of two captures. */
  intervalMs: () => number;
  /** Grabs a frame, or null if the camera has none yet. */
  capture: () => Promise<Blob | null>;
  analyze: (frame: Blob, signal: AbortSignal) => Promise<DetectionResponse>;
  onResult: (result: DetectionResponse, stats: LoopStats) => void;
  onError: (error: unknown, stats: LoopStats) => void;
  /** Fires when a frame starts or finishes being analysed. */
  onInFlightChange?: (inFlight: boolean) => void;
  timers?: Timers;
}

const MAX_BACKOFF_MS = 15_000;
const NO_FRAME_RETRY_MS = 200;

const browserTimers: Timers = {
  setTimeout: (callback, ms) => window.setTimeout(callback, ms),
  clearTimeout: (handle) => window.clearTimeout(handle as number),
  now: () => performance.now(),
};

/**
 * Captures and analyses frames one at a time.
 *
 * - Never more than one frame in flight: the next capture is scheduled only after the previous
 *   response arrives, `intervalMs` after the previous capture started (or right away if the
 *   analysis took longer than that).
 * - Errors back off exponentially; a server-sent Retry-After (model loading, busy) is honoured.
 * - `stop()` cancels the request in flight and discards any late result.
 */
export class DetectionLoop {
  private running = false;
  private inFlight = false;
  private generation = 0;
  private timer: unknown = null;
  private controller: AbortController | null = null;
  private readonly timers: Timers;
  readonly stats: LoopStats = { framesSent: 0, framesAnalysed: 0, errors: 0, consecutiveErrors: 0 };

  constructor(private readonly options: DetectionLoopOptions) {
    this.timers = options.timers ?? browserTimers;
  }

  get isRunning(): boolean {
    return this.running;
  }

  get isInFlight(): boolean {
    return this.inFlight;
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.generation++;
    Object.assign(this.stats, { framesSent: 0, framesAnalysed: 0, errors: 0, consecutiveErrors: 0 });
    this.schedule(0);
  }

  stop(): void {
    if (!this.running) return;
    this.running = false;
    this.generation++;
    if (this.timer !== null) this.timers.clearTimeout(this.timer);
    this.timer = null;
    this.controller?.abort();
    this.controller = null;
    this.setInFlight(false);
  }

  private schedule(delayMs: number): void {
    const generation = this.generation;
    this.timer = this.timers.setTimeout(() => {
      this.timer = null;
      void this.tick(generation);
    }, Math.max(0, delayMs));
  }

  private setInFlight(value: boolean): void {
    if (this.inFlight === value) return;
    this.inFlight = value;
    this.options.onInFlightChange?.(value);
  }

  private async tick(generation: number): Promise<void> {
    // In-flight guard: a tick can only start when the previous frame has been answered.
    if (!this.running || generation !== this.generation || this.inFlight) return;
    const startedAt = this.timers.now();
    let nextDelay: number;

    try {
      const frame = await this.options.capture();
      if (generation !== this.generation) return;
      if (!frame) {
        nextDelay = NO_FRAME_RETRY_MS;
      } else {
        this.setInFlight(true);
        const controller = new AbortController();
        this.controller = controller;
        this.stats.framesSent++;
        const result = await this.options.analyze(frame, controller.signal);
        if (generation !== this.generation) return; // stopped while waiting: drop it
        this.stats.framesAnalysed++;
        this.stats.consecutiveErrors = 0;
        this.options.onResult(result, { ...this.stats });
        nextDelay = this.options.intervalMs() - (this.timers.now() - startedAt);
      }
    } catch (error) {
      if (generation !== this.generation) return;
      if (error instanceof ApiError && error.code === 'ABORTED') return;
      this.stats.errors++;
      this.stats.consecutiveErrors++;
      this.options.onError(error, { ...this.stats });
      const backoff = this.options.intervalMs() * 2 ** Math.min(this.stats.consecutiveErrors, 4);
      nextDelay =
        error instanceof ApiError && error.retryAfterMs !== null
          ? error.retryAfterMs
          : Math.min(backoff, MAX_BACKOFF_MS);
    }

    if (generation !== this.generation) return;
    this.controller = null;
    this.setInFlight(false);
    if (this.running) this.schedule(nextDelay);
  }
}
