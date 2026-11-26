/**
 * Does a detected face belong to a real person in the room?
 *
 * Faces (MediaPipe) are matched with people and screens (YOLO). A person box accounts for at most
 * one face, its own head: the largest face inside it that has room for a body below it (the box
 * reaches the shoulders, or runs off the bottom of the frame). Faces come out as
 *
 *   'person'   the head of a detected person, the normal case;
 *   'no-body'  no detected body below it: a photo or a phone/tablet held up showing a face, or a
 *              person hidden behind something. Tested: YOLO does not see a phone whose screen shows
 *              a face, but may put a weak "person" box around the phone that ends just below the
 *              face on it, which is not a body;
 *   'screen'   inside a detected phone, laptop or monitor, and not the head of a real person who
 *              merely sits in front of that monitor.
 *
 * Person boxes come out as 'in-room', 'on-screen' (inside a detected screen) or 'face-only' (a face
 * with no body below it, as above). These are per-frame observations for the reviewer, never
 * verdicts.
 */
import type { NormalizedBox } from '../mediapipe/landmark-types';
import type { Detection, FrameSize } from '../yolo/types';

export type FaceKind = 'person' | 'no-body' | 'screen';
export type PersonKind = 'in-room' | 'on-screen' | 'face-only';

/** YOLO (COCO) classes whose screen can show a face. "tv" covers computer monitors. */
export const SCREEN_LABELS: ReadonlySet<string> = new Set(['cell phone', 'laptop', 'tv']);

/** Share of a face that must lie inside a person box for the face to belong to that person. */
const FACE_IN_PERSON = 0.7;
/** Share of a face (or person) that must lie inside a screen box to be on that screen. */
const IN_SCREEN = 0.6;
/**
 * How far a person box must reach below the chin, in face heights, to contain a body (neck and
 * shoulders: at least ~0.8 for a real person). Measured on the face-on-phone scene: the "person"
 * box YOLO puts around the phone ends 0.37 face heights below the face on its screen.
 */
export const BODY_BELOW_FACE = 0.6;
/** A person box reaching this far down runs off the frame: the body continues out of view. */
const FRAME_BOTTOM = 0.98;
/**
 * Shoulders: a person box this many face widths wide that reaches at least NECK_BELOW_FACE below
 * the chin also holds a body (close-ups whose body is cut off by the image edge, e.g. a 3:2 photo
 * shown letterboxed: 3.1x and 0.5 face heights). The weak "person" box around a phone showing a
 * face is only 1.6x the face width.
 */
const SHOULDERS_WIDTH = 2.2;
const NECK_BELOW_FACE = 0.25;

export function area(box: NormalizedBox): number {
  return Math.max(0, box.width) * Math.max(0, box.height);
}

/** Fraction of `inner`'s area that lies inside `outer` (0–1). */
export function insideFraction(inner: NormalizedBox, outer: NormalizedBox): number {
  const x1 = Math.max(inner.x, outer.x);
  const y1 = Math.max(inner.y, outer.y);
  const x2 = Math.min(inner.x + inner.width, outer.x + outer.width);
  const y2 = Math.min(inner.y + inner.height, outer.y + outer.height);
  const overlap = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const a = area(inner);
  return a > 0 ? overlap / a : 0;
}

export interface SceneBoxes {
  /** Highest score first (as YOLO's decoder returns them). */
  people: NormalizedBox[];
  screens: NormalizedBox[];
}

/** People and screens from YOLO detections (pixel boxes) as normalised boxes. */
export function sceneBoxes(detections: Detection[], frame: FrameSize): SceneBoxes {
  const norm = (d: Detection): NormalizedBox => ({
    x: d.box.x / frame.width,
    y: d.box.y / frame.height,
    width: d.box.width / frame.width,
    height: d.box.height / frame.height,
  });
  return {
    people: detections.filter((d) => d.label === 'person').map(norm),
    screens: detections.filter((d) => SCREEN_LABELS.has(d.label)).map(norm),
  };
}

/** Whether `person` has room for a body below `face`: neck and shoulders, or out of the frame. */
export function hasRoomForBody(person: NormalizedBox, face: NormalizedBox): boolean {
  const personBottom = person.y + person.height;
  if (personBottom >= FRAME_BOTTOM) return true;
  const below = personBottom - (face.y + face.height);
  if (below >= BODY_BELOW_FACE * face.height) return true;
  return person.width >= SHOULDERS_WIDTH * face.width && below >= NECK_BELOW_FACE * face.height;
}

/** A person that is itself inside a screen (someone shown on a phone/monitor). */
export function isPersonOnScreen(person: NormalizedBox, scene: SceneBoxes): boolean {
  return scene.screens.some((s) => insideFraction(person, s) >= IN_SCREEN);
}

export interface SceneAnalysis {
  /** One per face, in the order given. */
  faces: FaceKind[];
  /** One per `scene.people` box. A person with no face seen (e.g. facing away) is 'in-room'. */
  people: PersonKind[];
}

export function analyseScene(faces: NormalizedBox[], scene: SceneBoxes): SceneAnalysis {
  const owned = new Set<number>();
  const people = scene.people.map((person): PersonKind => {
    if (isPersonOnScreen(person, scene)) return 'on-screen';
    const inside = faces.flatMap((f, i) => (insideFraction(f, person) >= FACE_IN_PERSON ? [i] : []));
    const withBody = inside.filter((i) => hasRoomForBody(person, faces[i]));
    if (inside.length > 0 && withBody.length === 0) return 'face-only';
    // Its own head: the largest face with a body below it not already taken by a stronger box.
    const head = withBody.filter((i) => !owned.has(i)).sort((a, b) => area(faces[b]) - area(faces[a]))[0];
    if (head !== undefined) owned.add(head);
    return 'in-room';
  });
  return {
    faces: faces.map((face, i) => {
      if (owned.has(i)) return 'person';
      return scene.screens.some((s) => insideFraction(face, s) >= IN_SCREEN) ? 'screen' : 'no-body';
    }),
    people,
  };
}
