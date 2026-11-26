/**
 * Runs inference tasks (YOLO, and later each MediaPipe landmarker) on independent intervals.
 *
 * - A task never overlaps itself: its next run is scheduled only after the current one finishes,
 *   `intervalMs` after it started, or immediately if it overran (frames are skipped, never queued).
 * - Errors back off exponentially (up to 8x the interval) and are reported, not thrown.
 * - pause() stops scheduling but lets running tasks finish; their results are still delivered.
 */

export interface ScheduledTask {
  id: string;
  intervalMs: number;
  run: () => Promise<void>;
}

export interface TaskStats {
  runs: number;
  errors: number;
  consecutiveErrors: number;
  lastDurationMs: number | null;
  /** Runs that started later than planned because the previous one overran. */
  overruns: number;
}

export interface SchedulerTimers {
  setTimeout: (callback: () => void, ms: number) => unknown;
  clearTimeout: (handle: unknown) => void;
  now: () => number;
}

const defaultTimers: SchedulerTimers = {
  setTimeout: (callback, ms) => globalThis.setTimeout(callback, ms),
  clearTimeout: (handle) => globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>),
  now: () => performance.now(),
};

interface TaskState {
  task: ScheduledTask;
  timer: unknown;
  running: boolean;
  stats: TaskStats;
}

export class FrameScheduler {
  private readonly tasks = new Map<string, TaskState>();
  private active = false;

  constructor(
    private readonly onError: (taskId: string, error: unknown) => void = () => undefined,
    private readonly timers: SchedulerTimers = defaultTimers,
  ) {}

  get isActive(): boolean {
    return this.active;
  }

  add(task: ScheduledTask): void {
    if (this.tasks.has(task.id)) throw new Error(`Task "${task.id}" already exists`);
    const state: TaskState = {
      task,
      timer: null,
      running: false,
      stats: { runs: 0, errors: 0, consecutiveErrors: 0, lastDurationMs: null, overruns: 0 },
    };
    this.tasks.set(task.id, state);
    if (this.active) this.schedule(state, 0);
  }

  remove(id: string): void {
    const state = this.tasks.get(id);
    if (!state) return;
    this.timers.clearTimeout(state.timer);
    this.tasks.delete(id);
  }

  setInterval(id: string, intervalMs: number): void {
    const state = this.tasks.get(id);
    if (state) state.task = { ...state.task, intervalMs };
  }

  stats(id: string): TaskStats | null {
    const state = this.tasks.get(id);
    return state ? { ...state.stats } : null;
  }

  start(): void {
    if (this.active) return;
    this.active = true;
    for (const state of this.tasks.values()) {
      if (!state.running) this.schedule(state, 0);
    }
  }

  pause(): void {
    this.active = false;
    for (const state of this.tasks.values()) {
      this.timers.clearTimeout(state.timer);
      state.timer = null;
    }
  }

  private schedule(state: TaskState, delayMs: number): void {
    this.timers.clearTimeout(state.timer);
    state.timer = this.timers.setTimeout(() => {
      state.timer = null;
      void this.execute(state);
    }, Math.max(0, delayMs));
  }

  private async execute(state: TaskState): Promise<void> {
    if (!this.active || state.running || this.tasks.get(state.task.id) !== state) return;
    state.running = true;
    const started = this.timers.now();
    let nextDelay: number;
    try {
      await state.task.run();
      state.stats.runs++;
      state.stats.consecutiveErrors = 0;
      const elapsed = this.timers.now() - started;
      state.stats.lastDurationMs = elapsed;
      if (elapsed > state.task.intervalMs) state.stats.overruns++;
      nextDelay = state.task.intervalMs - elapsed;
    } catch (error) {
      state.stats.errors++;
      state.stats.consecutiveErrors++;
      this.onError(state.task.id, error);
      nextDelay = state.task.intervalMs * 2 ** Math.min(state.stats.consecutiveErrors, 3);
    } finally {
      state.running = false;
    }
    if (this.active && this.tasks.get(state.task.id) === state) this.schedule(state, nextDelay);
  }
}
