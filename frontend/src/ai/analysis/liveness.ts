/**
 * Passive liveness: is this face a living person, or a photo / a still image on a screen?
 *
 * A real face blinks and makes small non-rigid movements (mouth, brows, eyes); a printed photo
 * or a still on a phone never does, however it is moved. Evidence comes from MediaPipe's face
 * blendshapes over time:
 *   - a blink: both eyes go open → closed → open within maxBlinkMs;
 *   - expression change: any mouth/brow/eye score varying by at least expressionRange within
 *     activityWindowMs.
 *
 * States: "checking" until windowMs has passed; "live" while evidence was seen within the last
 * windowMs; "not-confirmed" when none was. People sometimes go 10–20 s without blinking while
 * concentrating, so "not-confirmed" is a reason for review, never proof of a photo.
 *
 * Not covered: a video of a person played on a screen (it blinks). The face-presence checks catch
 * some of those (no body / on a detected device); the rest needs a face anti-spoofing model.
 */

export type LivenessState = 'checking' | 'live' | 'not-confirmed';

export interface LivenessConfig {
  /** Without blink or expression change for this long: not confirmed. */
  windowMs: number;
  /** Average eye-blink score above which the eyes count as closed… */
  blinkClosed: number;
  /** …and below which they count as open again. */
  blinkOpen: number;
  /** A closure longer than this is not a blink (eyes shut, or looking far down). */
  maxBlinkMs: number;
  /** Range (max − min) of any expression score that counts as facial movement… */
  expressionRange: number;
  /** …within this sliding window. */
  activityWindowMs: number;
}

export const DEFAULT_LIVENESS: LivenessConfig = {
  windowMs: 20_000,
  blinkClosed: 0.5,
  blinkOpen: 0.3,
  maxBlinkMs: 1_000,
  expressionRange: 0.25,
  activityWindowMs: 4_000,
};

export interface LivenessStatus {
  state: LivenessState;
  /** What was last seen that proves a living face, and when (ms timestamps as passed to push). */
  evidence: 'blink' | 'expression' | null;
  lastEvidenceAt: number | null;
  /** How long this face has been observed. */
  observedMs: number;
}

/** Blendshape layout: [eyeBlinkLeft, eyeBlinkRight, …expression scores] (see FACE_BLENDSHAPES). */
export class LivenessTracker {
  private firstAt: number | null = null;
  private lastEvidenceAt: number | null = null;
  private evidence: LivenessStatus['evidence'] = null;
  private eyes: 'unknown' | 'open' | 'closed' = 'unknown';
  private closedAt = 0;
  private history: Array<{ t: number; values: Float32Array }> = [];

  constructor(private readonly config: LivenessConfig = DEFAULT_LIVENESS) {}

  push(t: number, blendshapes: Float32Array): LivenessStatus {
    const c = this.config;
    if (this.firstAt === null) this.firstAt = t;

    // Blink: open → closed → open, short enough to be a blink. A closure first seen without an
    // open state before it does not count (we did not see it start).
    const blink = (blendshapes[0] + blendshapes[1]) / 2;
    if (blink >= c.blinkClosed) {
      if (this.eyes === 'open') this.closedAt = t;
      if (this.eyes !== 'closed') this.eyes = this.eyes === 'open' ? 'closed' : 'unknown';
    } else if (blink <= c.blinkOpen) {
      if (this.eyes === 'closed' && t - this.closedAt <= c.maxBlinkMs) this.found('blink', t);
      this.eyes = 'open';
    }

    // Expression change within the activity window.
    this.history.push({ t, values: blendshapes.slice(2) });
    while (this.history.length > 0 && t - this.history[0].t > c.activityWindowMs) this.history.shift();
    if (this.history.length >= 2) {
      const n = this.history[0].values.length;
      for (let i = 0; i < n; i++) {
        let min = Infinity;
        let max = -Infinity;
        for (const sample of this.history) {
          min = Math.min(min, sample.values[i]);
          max = Math.max(max, sample.values[i]);
        }
        if (max - min >= c.expressionRange) {
          this.found('expression', t);
          break;
        }
      }
    }

    return this.status(t);
  }

  status(t: number): LivenessStatus {
    const observedMs = this.firstAt === null ? 0 : t - this.firstAt;
    let state: LivenessState = 'checking';
    if (this.lastEvidenceAt !== null && t - this.lastEvidenceAt <= this.config.windowMs) state = 'live';
    else if (observedMs >= this.config.windowMs) state = 'not-confirmed';
    return { state, evidence: this.evidence, lastEvidenceAt: this.lastEvidenceAt, observedMs };
  }

  private found(kind: 'blink' | 'expression', t: number): void {
    this.evidence = kind;
    this.lastEvidenceAt = t;
  }
}
