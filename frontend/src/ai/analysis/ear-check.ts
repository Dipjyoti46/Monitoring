/**
 * Guided ear check: the candidate looks at the camera, then turns the head right and left. When an
 * ear faces the camera, MediaPipe's face landmarks locate it, a close-up of it (the ear ROI) is cut
 * from the frame and the headphone models look for earbuds or headphones in it.
 *
 * Head angles follow head-pose.ts: yaw > 0 = turned to the candidate's LEFT. Turning RIGHT
 * (yaw < 0) shows the candidate's LEFT ear; turning LEFT shows the RIGHT ear. "Left" and "right"
 * are always the candidate's own.
 */
import type { BoundingBox, FrameSize } from '../yolo/types';

/** The candidate's own ear. */
export type EarSide = 'left' | 'right';
export type CaptureKind = 'front' | EarSide;
export type EarCheckStep = 'look' | 'turn-right' | 'turn-left' | 'done';

/** MediaPipe face mesh points used to find the ears. */
const LM = {
  noseTip: 1,
  forehead: 10,
  chin: 152,
  /** Face outline at ear level, on the candidate's right / left side. */
  rightEdge: 234,
  leftEdge: 454,
};

/** Ear centre = outline point pushed outwards (away from the nose) by this share of the nose–outline distance. */
const EAR_OUTWARD = 0.2;
/** …and down by this share of the face height (the ear sits a little below the outline point). */
const EAR_DOWN = 0.05;
/**
 * ROI side, in face heights: the whole ear with an earbud stem below it, or a whole headphone cup
 * with some of the head around it. Tighter crops (0.75 was tried) cut headphone cups in half, and
 * the models, trained on head-sized crops, then miss them.
 */
const EAR_ROI_SIZE = 1.0;
const MIN_ROI_PX = 48;

const clamp = (v: number, min: number, max: number) => Math.min(Math.max(v, min), max);

/**
 * Square close-up of one ear (frame pixels), from the 478 face landmarks (flat x, y, z,
 * normalised). Moved inside the frame rather than padded. Null if the face is too small.
 */
export function earRegion(landmarks: Float32Array, side: EarSide, frame: FrameSize): BoundingBox | null {
  const p = (i: number) => [landmarks[i * 3] * frame.width, landmarks[i * 3 + 1] * frame.height] as const;
  const nose = p(LM.noseTip);
  const edge = p(side === 'left' ? LM.leftEdge : LM.rightEdge);
  const top = p(LM.forehead);
  const chin = p(LM.chin);
  const faceHeight = Math.hypot(chin[0] - top[0], chin[1] - top[1]);
  const cx = edge[0] + EAR_OUTWARD * (edge[0] - nose[0]);
  const cy = edge[1] + EAR_OUTWARD * (edge[1] - nose[1]) + EAR_DOWN * faceHeight;
  const size = Math.floor(Math.min(EAR_ROI_SIZE * faceHeight, frame.width, frame.height));
  if (!(size >= MIN_ROI_PX)) return null;
  return {
    x: Math.round(clamp(cx - size / 2, 0, frame.width - size)),
    y: Math.round(clamp(cy - size / 2, 0, frame.height - size)),
    width: size,
    height: size,
  };
}

export interface EarCheckConfig {
  /** "Looking at the camera": |yaw| at most this (degrees). */
  frontMaxYaw: number;
  /** "Turned": |yaw| at least this, in the asked direction. Beyond ~60° the face (and so the ear) is often lost. */
  turnedYaw: number;
  /** The position must be held this long before frames are taken. */
  holdMs: number;
  /** Frames analysed per ear (the best score counts), at least this far apart. */
  capturesPerSide: number;
  captureGapMs: number;
  /** A step that is not completed in time is skipped, and that ear is "not seen". */
  stepTimeoutMs: number;
}

export const DEFAULT_EAR_CHECK: EarCheckConfig = {
  frontMaxYaw: 15,
  turnedYaw: 25,
  holdMs: 250,
  capturesPerSide: 3,
  captureGapMs: 150,
  stepTimeoutMs: 12_000,
};

const NEXT: Record<EarCheckStep, EarCheckStep> = { look: 'turn-right', 'turn-right': 'turn-left', 'turn-left': 'done', done: 'done' };
const CAPTURE: Record<Exclude<EarCheckStep, 'done'>, CaptureKind> = { look: 'front', 'turn-right': 'left', 'turn-left': 'right' };

/**
 * The guided steps. Feed it every face update (yaw null = no face); it says when to take a frame
 * and of what. Taking and analysing the frame is the caller's job.
 */
export class EarCheckFlow {
  step: EarCheckStep = 'look';
  /** Ears whose step timed out without a usable frame. */
  readonly notSeen: EarSide[] = [];
  private stepStarted: number | null = null;
  private heldSince: number | null = null;
  private taken = 0;
  private lastTaken = -Infinity;

  constructor(private readonly config: EarCheckConfig = DEFAULT_EAR_CHECK) {}

  /** Returns what to capture now, if anything. */
  update(at: number, yaw: number | null): CaptureKind | null {
    if (this.step === 'done') return null;
    this.stepStarted ??= at;
    const c = this.config;
    const inPosition =
      yaw !== null &&
      (this.step === 'look' ? Math.abs(yaw) <= c.frontMaxYaw : this.step === 'turn-right' ? yaw <= -c.turnedYaw : yaw >= c.turnedYaw);

    if (!inPosition) {
      this.heldSince = null;
      if (at - this.stepStarted > c.stepTimeoutMs) {
        const kind = CAPTURE[this.step];
        if (kind !== 'front' && this.taken === 0) this.notSeen.push(kind);
        this.advance(at);
      }
      return null;
    }
    this.heldSince ??= at;
    if (at - this.heldSince < c.holdMs || at - this.lastTaken < c.captureGapMs) return null;

    const kind = CAPTURE[this.step];
    this.taken++;
    this.lastTaken = at;
    // One frame of the face looking at the camera; several of each ear (the best one counts).
    if (this.step === 'look' || this.taken >= c.capturesPerSide) this.advance(at);
    return kind;
  }

  private advance(at: number): void {
    this.step = NEXT[this.step];
    this.stepStarted = at;
    this.heldSince = null;
    this.taken = 0;
    this.lastTaken = -Infinity;
  }
}

export type EarCheckVerdict = 'device-found' | 'clear' | 'incomplete';

export interface EarCapture {
  kind: CaptureKind;
  at: number;
  /**
   * Highest headphone/earbud score in this frame, or null if nothing reached the threshold. For an
   * ear, both the ear close-up and the head crop of the same frame are checked.
   */
  score: number | null;
  /** What was found ("headphones" or "earbuds"), from models that tell them apart. */
  label?: string;
  /** Which view gave the score. */
  foundIn: 'ear' | 'head' | null;
  /** The analysed ROI (frame pixels) and the boxes found in it (relative to the ROI). */
  region: BoundingBox;
  boxes: BoundingBox[];
  /** JPEG of the ROI, for the reviewer. */
  image: Blob;
}

export interface EarCheckSummary {
  verdict: EarCheckVerdict;
  /** Best score per view: a number, null (checked, nothing found) or 'not-seen'. */
  views: Record<CaptureKind, number | null | 'not-seen'>;
}

/**
 * Device found if any view found one; clear only if both ears were seen and nothing was found;
 * otherwise incomplete. An observation for a reviewer, never a verdict on the candidate.
 */
export function summarizeEarCheck(captures: EarCapture[], notSeen: EarSide[]): EarCheckSummary {
  const best = (kind: CaptureKind): number | null | 'not-seen' => {
    const own = captures.filter((c) => c.kind === kind);
    if (own.length === 0) return 'not-seen';
    const scores = own.map((c) => c.score).filter((s): s is number => s !== null);
    return scores.length ? Math.max(...scores) : null;
  };
  const views = { front: best('front'), left: best('left'), right: best('right') };
  const found = Object.values(views).some((v) => typeof v === 'number');
  const earsSeen = views.left !== 'not-seen' && views.right !== 'not-seen' && notSeen.length === 0;
  return { verdict: found ? 'device-found' : earsSeen ? 'clear' : 'incomplete', views };
}
