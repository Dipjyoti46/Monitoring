/**
 * Per-frame summaries of the landmark results, as shown on the monitoring page. These are
 * observations for one moment, not events: persistence over time, thresholds on duration and
 * event generation belong to the event engine (roadmap phase 5).
 */
import {
  classifyHeadDirection,
  DEFAULT_HEAD_THRESHOLDS,
  HeadPoseSmoother,
  type HeadDirection,
  type HeadDirectionThresholds,
  type HeadPose,
} from './head-pose';
import { analyseScene, type FaceKind, type SceneBoxes } from '../analysis/face-presence';
import { DEFAULT_LIVENESS, LivenessTracker, type LivenessConfig, type LivenessStatus } from '../analysis/liveness';
import type { FaceResult, HandResult, NormalizedBox, PoseResult } from './landmark-types';
import { boxesOverlap, expandBox, shoulderLine, visibleFraction, POSE, type ShoulderLine } from './landmark-utils';

const area = (b: NormalizedBox) => b.width * b.height;

function iou(a: NormalizedBox, b: NormalizedBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = area(a) + area(b) - inter;
  return union > 0 ? inter / union : 0;
}

export interface TrackedFace {
  /** Stable while the face stays in view (matched frame to frame by box overlap). */
  trackId: number;
  box: NormalizedBox;
  kind: FaceKind;
  liveness: LivenessStatus | null;
}

export interface FaceSummary {
  /** Faces of people actually in the room ('person'). */
  faceCount: number;
  /** Faces with no detected body below them: a photo or a phone/tablet held up, or a hidden person. */
  noBodyCount: number;
  /** Faces inside a detected phone, laptop or monitor. */
  screenCount: number;
  faces: TrackedFace[];
  /**
   * The candidate: the largest face that belongs to a person (in a single-candidate session, the
   * person closest to the camera).
   */
  primary: {
    trackId: number;
    box: NormalizedBox;
    /** Smoothed over recent frames. */
    headPose: HeadPose;
    direction: HeadDirection;
    liveness: LivenessStatus | null;
  } | null;
}

/** Faces not seen for this long are forgotten (a new face there starts a new liveness check). */
const TRACK_TIMEOUT_MS = 1_500;
const MIN_TRACK_IOU = 0.3;

interface Track {
  id: number;
  box: NormalizedBox;
  lastSeen: number;
  liveness: LivenessTracker;
}

/**
 * Follows faces across frames: classifies each one (person / no body / on a screen, using the
 * latest YOLO detections), keeps a liveness check per face, and smooths the candidate's head pose
 * with direction hysteresis.
 */
export class FaceTracker {
  private readonly smoother: HeadPoseSmoother;
  private direction: HeadDirection = 'forward';
  private tracks = new Map<number, Track>();
  private nextId = 1;
  private primaryId: number | null = null;

  constructor(
    private readonly thresholds: HeadDirectionThresholds = DEFAULT_HEAD_THRESHOLDS,
    smoothing = 0.5,
    private readonly livenessConfig: LivenessConfig = DEFAULT_LIVENESS,
  ) {
    this.smoother = new HeadPoseSmoother(smoothing);
  }

  /**
   * @param scene People and screens from the latest YOLO frame, or null when YOLO has not run yet
   *              (faces are then assumed to belong to a person rather than flagged without proof).
   * @param now   Timestamp in ms (monotonic).
   */
  update(result: FaceResult, scene: SceneBoxes | null, now: number): FaceSummary {
    for (const [id, track] of this.tracks) if (now - track.lastSeen > TRACK_TIMEOUT_MS) this.tracks.delete(id);

    // Match faces to tracks, best overlaps first.
    const pairs: Array<{ face: number; track: Track; overlap: number }> = [];
    result.faces.forEach((f, i) => {
      for (const track of this.tracks.values()) {
        const overlap = iou(f.box, track.box);
        if (overlap >= MIN_TRACK_IOU) pairs.push({ face: i, track, overlap });
      }
    });
    pairs.sort((a, b) => b.overlap - a.overlap);
    const assigned = new Map<number, Track>();
    const usedTracks = new Set<number>();
    for (const p of pairs) {
      if (assigned.has(p.face) || usedTracks.has(p.track.id)) continue;
      assigned.set(p.face, p.track);
      usedTracks.add(p.track.id);
    }

    const kinds = scene ? analyseScene(result.faces.map((f) => f.box), scene).faces : null;
    const faces: Array<TrackedFace & { headPose: HeadPose | null }> = result.faces.map((f, i) => {
      let track = assigned.get(i);
      if (!track) {
        track = { id: this.nextId++, box: f.box, lastSeen: now, liveness: new LivenessTracker(this.livenessConfig) };
        this.tracks.set(track.id, track);
      }
      track.box = f.box;
      track.lastSeen = now;
      return {
        trackId: track.id,
        box: f.box,
        kind: kinds?.[i] ?? 'person',
        liveness: f.blendshapes ? track.liveness.push(now, f.blendshapes) : null,
        headPose: f.headPose,
      };
    });

    const people = faces.filter((f) => f.kind === 'person');
    const summary: Omit<FaceSummary, 'primary'> = {
      faceCount: people.length,
      noBodyCount: faces.filter((f) => f.kind === 'no-body').length,
      screenCount: faces.filter((f) => f.kind === 'screen').length,
      faces: faces.map(({ headPose: _headPose, ...face }) => face),
    };

    const primary = [...people].sort((a, b) => area(b.box) - area(a.box))[0];
    if (!primary?.headPose) {
      this.smoother.reset();
      this.direction = 'forward';
      this.primaryId = null;
      return { ...summary, primary: null };
    }
    if (primary.trackId !== this.primaryId) {
      // A different face became the candidate: do not blend its head pose with the previous one.
      this.smoother.reset();
      this.direction = 'forward';
      this.primaryId = primary.trackId;
    }
    const headPose = this.smoother.push(primary.headPose);
    this.direction = classifyHeadDirection(headPose, this.thresholds, this.direction);
    return {
      ...summary,
      primary: {
        trackId: primary.trackId,
        box: primary.box,
        headPose,
        direction: this.direction,
        liveness: primary.liveness,
      },
    };
  }
}

export interface HandSummary {
  handCount: number;
  hands: Array<{
    /** 'unknown' when the model is not confident about which hand it is. */
    side: 'left' | 'right' | 'unknown';
    nearFace: boolean;
    box: NormalizedBox;
  }>;
}

/** Below this, MediaPipe's left/right call is shown as unknown (mirrored tests flipped some). */
export const MIN_HANDEDNESS_SCORE = 0.8;

export function summarizeHands(result: HandResult, faceBox: NormalizedBox | null): HandSummary {
  // "Near the face": overlapping the face box grown by half its size on every side.
  const zone = faceBox ? expandBox(faceBox, 0.5) : null;
  return {
    handCount: result.hands.length,
    hands: result.hands.map((h) => ({
      side: h.handednessScore >= MIN_HANDEDNESS_SCORE ? (h.handedness === 'Left' ? 'left' : 'right') : 'unknown',
      nearFace: zone !== null && boxesOverlap(zone, h.box),
      box: h.box,
    })),
  };
}

export interface BodySummary {
  detected: boolean;
  /** Share of nose + shoulders visible inside the frame (1 = upper body fully in view). */
  upperBodyInFrame: number;
  shoulders: ShoulderLine | null;
}

export function summarizePose(result: PoseResult, aspectRatio: number): BodySummary {
  const pose = result.poses[0];
  if (!pose) return { detected: false, upperBodyInFrame: 0, shoulders: null };
  return {
    detected: true,
    upperBodyInFrame: visibleFraction(pose.landmarks, [POSE.nose, POSE.leftShoulder, POSE.rightShoulder]),
    shoulders: shoulderLine(pose.landmarks, aspectRatio),
  };
}
