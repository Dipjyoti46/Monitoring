/**
 * Runs async jobs one at a time, in submission order.
 *
 * Florence-2 generation keeps per-request state (KV cache, encoder outputs) and saturates the
 * CPU on its own, so running two generations at once is slower than running them in sequence.
 */
export class SerialQueue {
  private tail: Promise<unknown> = Promise.resolve();
  private queued = 0;

  /** Jobs that are running or waiting. */
  get size(): number {
    return this.queued;
  }

  run<T>(job: () => Promise<T>): Promise<T> {
    this.queued++;
    const result = this.tail.then(() => job());
    // Keep the chain alive whatever the job's outcome; the caller still sees the rejection.
    this.tail = result.then(
      () => this.queued--,
      () => this.queued--,
    );
    return result;
  }

  /** Resolves once every job submitted so far has settled. */
  async drain(): Promise<void> {
    await this.tail;
  }
}
