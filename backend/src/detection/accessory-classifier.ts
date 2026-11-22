/**
 * Turns Florence-2's observations for one frame into a detection status. Pure functions only,
 * so the rules can be tested without the model.
 *
 * The rules follow what testing showed (see README, "Detection strategy"):
 * - Open-vocabulary detection returns a box for any query, so a box alone proves nothing.
 *   A positive answer needs a box the model confirms when asked what it contains.
 * - A confident "no accessories" needs: a large, clearly visible face, both ear areas checked
 *   without finding anything, and a caption that mentions no accessory. Anything less gives
 *   UNCERTAIN, never a confident "no".
 */
import type { PixelBox } from '../ai/florence-output.parser.js';
import type { ImageSize } from '../ai/florence.types.js';
import type { DetectionConfig } from '../config/app.config.js';
import {
  DetectionStatus,
  type AccessoryCategory,
  type AccessoryDetection,
  type Candidate,
  type DetectionOutcome,
  type DetectionSignals,
  type Placement,
} from './detection.types.js';

const PERSON_LABEL =
  /\b(person|people|man|men|woman|women|boy|girl|child|children|kid|lady|guy|human (?:face|head|body|hair|ear)|face|head)\b/i;
const FACE_LABEL = /\b(human face|face)\b/i;

/** Tie-break order when boxes are confirmed as different categories. */
const CATEGORY_PRIORITY: AccessoryCategory[] = ['headphones', 'earbuds', 'earphones'];

const STATUS_BY_CATEGORY: Record<AccessoryCategory, DetectionStatus> = {
  headphones: DetectionStatus.HeadphonesDetected,
  earbuds: DetectionStatus.EarbudsDetected,
  earphones: DetectionStatus.EarphonesDetected,
};

/** Maps free text from the model ("headphones", "earphone", "human head", …) to a category. */
export function categoryOf(text: string): AccessoryCategory | null {
  const t = text.toLowerCase();
  // Order matters: "wireless earphones" are earbuds, "in-ear headphones" are earphones.
  if (/\b(ear ?buds?|air ?pods?|wireless (?:earphones?|earbuds?)|true wireless)\b/.test(t)) {
    return 'earbuds';
  }
  if (/\b(ear ?phones?|ear ?pieces?|in-ear)\b/.test(t)) return 'earphones';
  if (/\b(head ?phones?|head ?sets?)\b/.test(t)) return 'headphones';
  return null;
}

export function isPersonLabel(label: string): boolean {
  return PERSON_LABEL.test(label) && categoryOf(label) === null;
}

export function isFaceLabel(label: string): boolean {
  return FACE_LABEL.test(label);
}

export function hasPerson(objects: DetectionSignals['objects']): boolean {
  return objects.some((o) => isPersonLabel(o.label));
}

/** The largest face (single-person app: the person closest to the camera). */
export function mainFace(objects: DetectionSignals['objects']): PixelBox | null {
  const faces = objects.filter((o) => isFaceLabel(o.label)).map((o) => o.box);
  return faces.sort((a, b) => area(b) - area(a))[0] ?? null;
}

export function area(box: PixelBox): number {
  return Math.max(0, box.width) * Math.max(0, box.height);
}

export function iou(a: PixelBox, b: PixelBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = area(a) + area(b) - intersection;
  return union > 0 ? intersection / union : 0;
}

/**
 * The two areas where ear cups or earbuds sit: vertical strips straddling the left and right
 * edges of the face box (a quarter of the face width outside it, a quarter inside), clamped to
 * the image. Strips narrower than 4 px are dropped.
 */
export function earAreas(
  face: PixelBox,
  imageSize: ImageSize,
): Array<{ side: 'left' | 'right'; box: PixelBox }> {
  const half = face.width / 4;
  const strip = (centerX: number) => {
    const x1 = Math.max(0, Math.round(centerX - half));
    const x2 = Math.min(imageSize.width, Math.round(centerX + half));
    return { x: x1, y: face.y, width: x2 - x1, height: face.height };
  };
  return [
    { side: 'left' as const, box: strip(face.x) },
    { side: 'right' as const, box: strip(face.x + face.width) },
  ].filter((a) => a.box.width >= 4 && a.box.height >= 4);
}

/** Is the face big enough in the frame to rule accessories out? */
export function faceIsClear(
  face: PixelBox | null,
  imageSize: ImageSize,
  config: DetectionConfig,
): boolean {
  return face !== null && face.width / imageSize.width >= config.minFaceWidthRatio;
}

export function isConfirmed(candidate: Candidate): boolean {
  return categoryOf(candidate.verifiedAs) !== null;
}

/** Headphones whose centre is below the chin are around the neck, not on the ears. */
export function placementOf(box: PixelBox, face: PixelBox | null): Placement {
  if (!face) return 'unknown';
  const centerY = box.y + box.height / 2;
  const chinY = face.y + face.height * 0.85;
  return centerY > chinY ? 'neck' : 'ears';
}

function percent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export function decide(signals: DetectionSignals, config: DetectionConfig): DetectionOutcome {
  const evidence: string[] = [];
  const outcome = (
    status: DetectionStatus,
    fields: Partial<DetectionOutcome> = {},
  ): DetectionOutcome => ({
    status,
    personDetected: true,
    accessoryDetected: false,
    category: null,
    detections: [],
    evidence,
    ...fields,
  });

  if (!hasPerson(signals.objects)) {
    evidence.push('Object detection found no person in the frame.');
    return outcome(DetectionStatus.NoPersonDetected, { personDetected: false });
  }
  const people = signals.objects.filter((o) => isPersonLabel(o.label));
  evidence.push(`Person detected (${[...new Set(people.map((p) => p.label))].join(', ')}).`);
  const face = mainFace(signals.objects);
  if (signals.objects.filter((o) => isFaceLabel(o.label)).length > 1) {
    evidence.push('More than one face found; using the largest.');
  }

  const detections: AccessoryDetection[] = [];
  for (const candidate of signals.candidates) {
    const what = candidate.verifiedAs || '(nothing)';
    const category = categoryOf(candidate.verifiedAs);
    if (!category) {
      evidence.push(`${capitalise(candidate.source)}: "${what}", not an accessory.`);
      continue;
    }
    evidence.push(`${capitalise(candidate.source)}: confirmed as "${what}".`);
    detections.push({
      label: category,
      category,
      box: candidate.box,
      placement: candidate.kind === 'ear-area' ? 'ears' : placementOf(candidate.box, face),
      verifiedAs: candidate.verifiedAs,
    });
  }

  if (detections.length > 0) {
    const counts = new Map<AccessoryCategory, number>();
    for (const d of detections) counts.set(d.category, (counts.get(d.category) ?? 0) + 1);
    const category = [...CATEGORY_PRIORITY].sort(
      (a, b) => (counts.get(b) ?? 0) - (counts.get(a) ?? 0),
    )[0];
    const ofCategory = detections.filter((d) => d.category === category);
    if (category === 'headphones' && ofCategory.every((d) => d.placement === 'neck')) {
      evidence.push(
        'The headphones are below the chin: probably around the neck, not on the ears.',
      );
    }
    return outcome(STATUS_BY_CATEGORY[category], {
      accessoryDetected: true,
      category,
      // The chosen category first, so clients can take detections[0] as the main box.
      detections: [...ofCategory, ...detections.filter((d) => d.category !== category)],
    });
  }

  // Nothing confirmed. Only say "no accessories" when every check agrees and the view is clear.
  if (!face) {
    evidence.push('No face is visible, so the ears cannot be checked.');
    return outcome(DetectionStatus.Uncertain);
  }
  const faceRatio = face.width / signals.imageSize.width;
  if (!faceIsClear(face, signals.imageSize, config)) {
    evidence.push(
      `No accessory confirmed, but the face is small (${percent(faceRatio)} of the frame width; ` +
        `needs ${percent(config.minFaceWidthRatio)}). Move closer: small earbuds cannot be ruled out at this distance.`,
    );
    return outcome(DetectionStatus.Uncertain);
  }
  if (signals.caption === null) {
    evidence.push('Not enough checks ran to rule accessories out.');
    return outcome(DetectionStatus.Uncertain);
  }
  const captionCategory = categoryOf(signals.caption);
  if (captionCategory) {
    evidence.push(
      `The caption ("${signals.caption}") mentions ${captionCategory}, but no box could be confirmed.`,
    );
    return outcome(DetectionStatus.Uncertain);
  }
  const earAreasChecked = signals.candidates.filter((c) => c.kind === 'ear-area').length;
  if (earAreasChecked === 0) {
    evidence.push('The ear areas could not be checked.');
    return outcome(DetectionStatus.Uncertain);
  }
  evidence.push(
    `No accessory found: ${earAreasChecked === 2 ? 'both ear areas' : 'the visible ear area'} checked, ` +
      `the caption mentions none, and the face is clearly visible (${percent(faceRatio)} of the frame width).`,
  );
  return outcome(DetectionStatus.NoAccessoriesDetected);
}

function capitalise(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
