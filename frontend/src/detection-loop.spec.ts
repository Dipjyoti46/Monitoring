import { describe, expect, it } from 'vitest';
import { ApiError } from './api';
import { DetectionLoop, type DetectionLoopOptions, type Timers } from './detection-loop';
import type { DetectionResponse } from './types';

/** Deterministic clock: timers fire only when `advance` passes their due time. */
class FakeTimers implements Timers {
  time = 0;
  private queue: Array<{ id: number; at: number; callback: () => void }> = [];
  private nextId = 1;
  setTimeout = (callback: () => void, ms: number) => {
    const id = this.nextId++;
    this.queue.push({ id, at: this.time + ms, callback });
    return id;
  };
  clearTimeout = (handle: unknown) => {
    this.queue = this.queue.filter((t) => t.id !== handle);
  };
  now = () => this.time;
  get pending() {
    return this.queue.length;
  }
  async advance(ms: number) {
    const end = this.time + ms;
    for (;;) {
      this.queue.sort((a, b) => a.at - b.at);
      const next = this.queue[0];
      if (!next || next.at > end) break;
      this.queue.shift();
      this.time = next.at;
      next.callback();
      await flush();
    }
    this.time = end;
    await flush();
  }
}

const flush = async () => {
  for (let i = 0; i < 10; i++) await Promise.resolve();
};

const result = (status: DetectionResponse['status'] = 'UNCERTAIN'): DetectionResponse => ({
  success: true,
  status,
  personDetected: true,
  accessoryDetected: false,
  category: null,
  confidence: null,
  detections: [],
  evidence: [],
  imageSize: { width: 640, height: 480 },
  model: 'test',
  processingTimeMs: 1,
  analyzedAt: new Date(0).toISOString(),
});

/** An analyze() whose responses the test releases by hand. */
function controllableAnalyze() {
  const calls: Array<{ resolve: (r: DetectionResponse) => void; reject: (e: unknown) => void; signal: AbortSignal }> = [];
  let maxConcurrent = 0;
  let open = 0;
  const analyze: DetectionLoopOptions['analyze'] = (_frame, signal) =>
    new Promise((resolve, reject) => {
      open++;
      maxConcurrent = Math.max(maxConcurrent, open);
      const done = () => open--;
      calls.push({
        resolve: (r) => (done(), resolve(r)),
        reject: (e) => (done(), reject(e)),
        signal,
      });
      signal.addEventListener('abort', () => (done(), reject(new ApiError('ABORTED', 'aborted'))));
    });
  return { analyze, calls, maxConcurrent: () => maxConcurrent };
}

function makeLoop(overrides: Partial<DetectionLoopOptions> = {}) {
  const timers = new FakeTimers();
  const results: DetectionResponse[] = [];
  const errors: unknown[] = [];
  const control = controllableAnalyze();
  const loop = new DetectionLoop({
    intervalMs: () => 1000,
    capture: async () => new Blob(['frame']),
    analyze: control.analyze,
    onResult: (r) => results.push(r),
    onError: (e) => errors.push(e),
    timers,
    ...overrides,
  });
  return { loop, timers, results, errors, control };
}

describe('DetectionLoop', () => {
  it('never has more than one frame in flight, however slow the backend is', async () => {
    const { loop, timers, control } = makeLoop();
    loop.start();
    await timers.advance(0);
    expect(control.calls).toHaveLength(1);
    // The backend takes 5 intervals to answer: no new frame is sent meanwhile.
    await timers.advance(5000);
    expect(control.calls).toHaveLength(1);
    expect(loop.isInFlight).toBe(true);

    control.calls[0].resolve(result());
    await flush();
    await timers.advance(0);
    // Slower than the interval: the next frame goes immediately, still one at a time.
    expect(control.calls).toHaveLength(2);
    expect(control.maxConcurrent()).toBe(1);
    loop.stop();
  });

  it('keeps the interval between capture starts when the backend is fast', async () => {
    const { loop, timers, control, results } = makeLoop();
    loop.start();
    await timers.advance(0);
    await timers.advance(300); // analysis takes 300 ms
    control.calls[0].resolve(result('HEADPHONES_DETECTED'));
    await flush();
    expect(results.map((r) => r.status)).toEqual(['HEADPHONES_DETECTED']);
    await timers.advance(699);
    expect(control.calls).toHaveLength(1);
    await timers.advance(1); // 1000 ms after the first capture started
    expect(control.calls).toHaveLength(2);
    loop.stop();
  });

  it('honours Retry-After while the model is loading', async () => {
    const { loop, timers, control, errors } = makeLoop();
    loop.start();
    await timers.advance(0);
    control.calls[0].reject(new ApiError('MODEL_NOT_READY', 'loading', 503, 5000));
    await flush();
    expect(errors).toHaveLength(1);
    await timers.advance(4999);
    expect(control.calls).toHaveLength(1);
    await timers.advance(1);
    expect(control.calls).toHaveLength(2);
    loop.stop();
  });

  it('backs off exponentially on repeated errors and resets after a success', async () => {
    const { loop, timers, control } = makeLoop();
    loop.start();
    await timers.advance(0);
    control.calls[0].reject(new ApiError('NETWORK_ERROR', 'down'));
    await flush();
    await timers.advance(1999);
    expect(control.calls).toHaveLength(1);
    await timers.advance(1); // 1000 * 2^1
    expect(control.calls).toHaveLength(2);
    control.calls[1].reject(new ApiError('NETWORK_ERROR', 'down'));
    await flush();
    await timers.advance(3999);
    expect(control.calls).toHaveLength(2);
    await timers.advance(1); // 1000 * 2^2
    expect(control.calls).toHaveLength(3);
    control.calls[2].resolve(result());
    await flush();
    expect(loop.stats.consecutiveErrors).toBe(0);
    loop.stop();
  });

  it('stop() aborts the request in flight and drops its late result', async () => {
    const { loop, timers, control, results, errors } = makeLoop();
    loop.start();
    await timers.advance(0);
    const first = control.calls[0];
    loop.stop();
    expect(first.signal.aborted).toBe(true);
    first.resolve(result('HEADPHONES_DETECTED')); // too late
    await flush();
    expect(results).toEqual([]);
    expect(errors).toEqual([]);
    expect(timers.pending).toBe(0);
    expect(loop.isInFlight).toBe(false);
  });

  it('retries quickly while the camera has no frame yet', async () => {
    let ready = false;
    const { loop, timers, control } = makeLoop({
      capture: async () => (ready ? new Blob(['frame']) : null),
    });
    loop.start();
    await timers.advance(0);
    expect(control.calls).toHaveLength(0);
    ready = true;
    await timers.advance(200);
    expect(control.calls).toHaveLength(1);
    loop.stop();
  });

  it('can be restarted after stopping', async () => {
    const { loop, timers, control } = makeLoop();
    loop.start();
    await timers.advance(0);
    loop.stop();
    loop.start();
    await timers.advance(0);
    expect(control.calls).toHaveLength(2);
    expect(loop.stats.framesSent).toBe(1); // stats restart with the loop
    loop.stop();
  });
});
