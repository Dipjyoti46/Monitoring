import { describe, expect, it } from 'vitest';
import { percentile, RollingStats } from '../../utils/rolling-stats';
import { FrameScheduler, type SchedulerTimers } from './frame-scheduler';

class FakeTimers implements SchedulerTimers {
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
      await flush();
      this.queue.sort((a, b) => a.at - b.at);
      const next = this.queue[0];
      if (!next || next.at > end) break;
      this.queue.shift();
      this.time = next.at;
      next.callback();
    }
    this.time = end;
    await flush();
  }
}

const flush = async () => {
  for (let i = 0; i < 20; i++) await Promise.resolve();
};

/** A task whose runs the test finishes by hand. */
function manualTask(id: string, intervalMs: number) {
  const runs: Array<{ finish: () => void; fail: (e: unknown) => void }> = [];
  let open = 0;
  let maxOpen = 0;
  return {
    task: {
      id,
      intervalMs,
      run: () =>
        new Promise<void>((resolve, reject) => {
          open++;
          maxOpen = Math.max(maxOpen, open);
          runs.push({ finish: () => (open--, resolve()), fail: (e) => (open--, reject(e)) });
        }),
    },
    runs,
    maxOpen: () => maxOpen,
  };
}

describe('FrameScheduler', () => {
  it('never overlaps a task with itself, even when it overruns its interval', async () => {
    const timers = new FakeTimers();
    const scheduler = new FrameScheduler(undefined, timers);
    const yolo = manualTask('yolo', 250);
    scheduler.add(yolo.task);
    scheduler.start();
    await timers.advance(0);
    expect(yolo.runs).toHaveLength(1);
    await timers.advance(2000); // the run takes 8 intervals
    expect(yolo.runs).toHaveLength(1);
    yolo.runs[0].finish();
    await timers.advance(0); // overran: the next run starts right away
    expect(yolo.runs).toHaveLength(2);
    expect(yolo.maxOpen()).toBe(1);
    expect(scheduler.stats('yolo')?.overruns).toBe(1);
  });

  it('keeps the interval between run starts when runs are fast', async () => {
    const timers = new FakeTimers();
    const scheduler = new FrameScheduler(undefined, timers);
    const yolo = manualTask('yolo', 500);
    scheduler.add(yolo.task);
    scheduler.start();
    await timers.advance(0);
    await timers.advance(100);
    yolo.runs[0].finish();
    await timers.advance(399);
    expect(yolo.runs).toHaveLength(1);
    await timers.advance(1);
    expect(yolo.runs).toHaveLength(2);
  });

  it('runs tasks independently at their own rates', async () => {
    const timers = new FakeTimers();
    const scheduler = new FrameScheduler(undefined, timers);
    let fast = 0;
    let slow = 0;
    scheduler.add({ id: 'face', intervalMs: 100, run: async () => void fast++ });
    scheduler.add({ id: 'yolo', intervalMs: 500, run: async () => void slow++ });
    scheduler.start();
    await timers.advance(1000);
    expect(fast).toBe(11); // t = 0, 100, …, 1000
    expect(slow).toBe(3); // t = 0, 500, 1000
  });

  it('backs off after errors and reports them', async () => {
    const timers = new FakeTimers();
    const errors: string[] = [];
    const scheduler = new FrameScheduler((id) => errors.push(id), timers);
    let calls = 0;
    scheduler.add({
      id: 'yolo',
      intervalMs: 100,
      run: async () => {
        calls++;
        throw new Error('boom');
      },
    });
    scheduler.start();
    await timers.advance(0);
    expect(calls).toBe(1);
    await timers.advance(199);
    expect(calls).toBe(1);
    await timers.advance(1); // 100 * 2^1
    expect(calls).toBe(2);
    expect(errors).toEqual(['yolo', 'yolo']);
  });

  it('pause() stops scheduling; start() resumes', async () => {
    const timers = new FakeTimers();
    const scheduler = new FrameScheduler(undefined, timers);
    let calls = 0;
    scheduler.add({ id: 'yolo', intervalMs: 100, run: async () => void calls++ });
    scheduler.start();
    await timers.advance(250);
    scheduler.pause();
    const paused = calls;
    await timers.advance(1000);
    expect(calls).toBe(paused);
    expect(timers.pending).toBe(0);
    scheduler.start();
    await timers.advance(0);
    expect(calls).toBe(paused + 1);
  });
});

describe('RollingStats', () => {
  it('keeps the last N samples', () => {
    const stats = new RollingStats(3);
    [10, 20, 30, 40].forEach((v) => stats.push(v));
    expect(stats.count).toBe(3);
    expect(stats.mean).toBe(30);
    expect(stats.percentile(50)).toBe(30);
  });

  it('computes nearest-rank percentiles', () => {
    const values = Array.from({ length: 100 }, (_, i) => i + 1);
    expect(percentile(values, 50)).toBe(50);
    expect(percentile(values, 95)).toBe(95);
    expect(percentile([], 50)).toBeNull();
  });
});
