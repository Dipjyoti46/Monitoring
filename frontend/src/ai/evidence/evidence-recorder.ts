/**
 * Rolling evidence frames, kept in this browser's memory only (never uploaded).
 *
 * While monitoring runs, a JPEG of the camera frame is taken every `intervalMs` and only the last
 * `windowMs` are kept, so there is always "10 s before" an event. When an ear check starts,
 * `hold(from)` keeps every frame from 10 s before it; `take(from, to)` returns the frames up to 10 s
 * after it and goes back to rolling.
 */
export interface EvidenceFrame {
  /** performance.now() when taken. */
  at: number;
  /** Date.now() when taken (for file names and the reviewer). */
  wallTime: number;
  image: Blob;
}

/** Frames to keep: the rolling window, or everything from `keepFrom` while held. */
export function pruneFrames(frames: EvidenceFrame[], now: number, windowMs: number, keepFrom: number | null): EvidenceFrame[] {
  const oldest = keepFrom === null ? now - windowMs : Math.min(keepFrom, now - windowMs);
  return frames.filter((f) => f.at >= oldest);
}

export class EvidenceRecorder {
  private frames: EvidenceFrame[] = [];
  private timer: number | null = null;
  private keepFrom: number | null = null;
  private readonly canvas = document.createElement('canvas');

  constructor(
    private readonly video: () => HTMLVideoElement | null,
    readonly intervalMs = 500,
    readonly windowMs = 10_000,
    private readonly quality = 0.75,
  ) {}

  get running(): boolean {
    return this.timer !== null;
  }

  start(): void {
    if (this.timer !== null) return;
    this.timer = window.setInterval(() => void this.capture(), this.intervalMs);
  }

  /** Stops and forgets every frame. */
  stop(): void {
    if (this.timer !== null) window.clearInterval(this.timer);
    this.timer = null;
    this.frames = [];
    this.keepFrom = null;
  }

  /** Keep every frame taken from `from` on, until take(). */
  hold(from: number): void {
    this.keepFrom = from;
  }

  /** The frames taken between `from` and `to`; ends the hold. */
  take(from: number, to: number): EvidenceFrame[] {
    const out = this.frames.filter((f) => f.at >= from && f.at <= to);
    this.release();
    return out;
  }

  /** Ends a hold without keeping anything (a cancelled check). */
  release(): void {
    this.keepFrom = null;
    this.frames = pruneFrames(this.frames, performance.now(), this.windowMs, null);
  }

  private async capture(): Promise<void> {
    const video = this.video();
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) return;
    const at = performance.now();
    const wallTime = Date.now();
    this.canvas.width = video.videoWidth;
    this.canvas.height = video.videoHeight;
    this.canvas.getContext('2d')?.drawImage(video, 0, 0);
    const image = await new Promise<Blob | null>((resolve) => this.canvas.toBlob(resolve, 'image/jpeg', this.quality));
    if (!image || this.timer === null) return;
    this.frames.push({ at, wallTime, image });
    this.frames = pruneFrames(this.frames, performance.now(), this.windowMs, this.keepFrom);
  }
}
