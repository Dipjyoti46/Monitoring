import { Inject, Injectable } from '@nestjs/common';
import type { RawImage } from '@huggingface/transformers';
import type { ImageSession } from '../ai/ai.service.js';
import { AiService } from '../ai/ai.service.js';
import { FlorenceTask } from '../ai/florence.types.js';
import { appConfig, modelDisplayName, type AppConfigType } from '../config/app.config.js';
import {
  categoryOf,
  decide,
  earAreas,
  faceIsClear,
  hasPerson,
  iou,
  isConfirmed,
  mainFace,
} from './accessory-classifier.js';
import type { AccessoryDetector } from './accessory-detector.js';
import type { Candidate, DetectionOutcome, DetectionSignals } from './detection.types.js';

/**
 * The phrase used to search for accessories. In testing, "earphones" found over-ear headphones,
 * wired earphones (where "headphones" returned the person's glasses) and false candidates alike,
 * and the verification step then sorted them out, so one search covers every category.
 */
export const ACCESSORY_SEARCH_PHRASE = 'earphones';

/**
 * Boxes overlapping more than this are the same candidate. Must stay high: on a close-up the
 * search returns a whole-head box and a separate ear-cup box that overlap by ~0.6, and only the
 * second one is confirmed as headphones.
 */
const DUPLICATE_IOU = 0.85;
/** Boxes smaller than this (px) are noise. */
const MIN_BOX_SIDE = 4;

/**
 * Florence-2 pipeline, all on one encoding of the image, stopping as soon as the answer is clear:
 *
 *   1. `<OD>`: find the person and face (and any accessory it names). No person: stop.
 *   2. `<OPEN_VOCABULARY_DETECTION>` "earphones" proposes boxes; `<REGION_TO_CATEGORY>` asks what
 *      each one contains. Open-vocabulary detection always returns a box, so only boxes the model
 *      confirms count. Confirmed: stop.
 *   3. `<REGION_TO_CATEGORY>` on the two areas beside the face, where ear cups and earbuds sit.
 *      Confirmed: stop.
 *   4. Only if about to answer "no accessories" (clear face, nothing found): `<CAPTION>`, which
 *      vetoes that answer if it mentions an accessory.
 *
 * Model calls per frame: 1 (no person), 3–4 (accessory found), up to 8 (clear "no").
 */
@Injectable()
export class FlorenceAccessoryDetector implements AccessoryDetector {
  readonly modelName: string;

  constructor(
    private readonly ai: AiService,
    @Inject(appConfig.KEY) private readonly config: AppConfigType,
  ) {
    this.modelName = modelDisplayName(config.model.id);
  }

  detect(image: RawImage): Promise<DetectionOutcome> {
    return this.ai.withImage(image, (session) => this.run(session));
  }

  private async run(session: ImageSession): Promise<DetectionOutcome> {
    const cfg = this.config.detection;
    const signals: DetectionSignals = {
      imageSize: session.imageSize,
      objects: [],
      candidates: [],
      caption: null,
    };
    const finish = () => decide(signals, cfg);
    const found = () => signals.candidates.some(isConfirmed);

    // 1. People and faces.
    const [od] = await session.run([{ task: FlorenceTask.ObjectDetection }]);
    signals.objects = od.regions.map(({ label, box }) => ({ label, box }));
    if (!hasPerson(signals.objects)) return finish();

    // 2. Search, then verify each proposed box.
    const [search] = await session.run([
      { task: FlorenceTask.OpenVocabularyDetection, text: ACCESSORY_SEARCH_PHRASE },
    ]);
    const proposals: Array<Omit<Candidate, 'verifiedAs'>> = [
      // Accessories that object detection named by itself go first.
      ...signals.objects
        .filter((o) => categoryOf(o.label))
        .map((o) => ({
          kind: 'object-detection' as const,
          source: `object detection box "${o.label}"`,
          box: o.box,
        })),
      ...search.regions.map((r) => ({
        kind: 'search' as const,
        source: `search box for "${ACCESSORY_SEARCH_PHRASE}"`,
        box: r.box,
      })),
    ].filter((p) => p.box.width >= MIN_BOX_SIDE && p.box.height >= MIN_BOX_SIDE);
    const unique: typeof proposals = [];
    for (const proposal of proposals) {
      if (!unique.some((u) => iou(u.box, proposal.box) > DUPLICATE_IOU)) unique.push(proposal);
    }
    signals.candidates.push(...(await this.verify(session, unique.slice(0, cfg.maxCandidates))));
    if (found()) return finish();

    // 3. The areas beside the face.
    const face = mainFace(signals.objects);
    if (!face) return finish();
    const ears = earAreas(face, session.imageSize).map(({ side, box }) => ({
      kind: 'ear-area' as const,
      source: `${side} ear area`,
      box,
    }));
    signals.candidates.push(...(await this.verify(session, ears)));
    if (found()) return finish();

    // 4. About to say "no accessories": let the caption veto it.
    if (faceIsClear(face, session.imageSize, cfg)) {
      const [caption] = await session.run([{ task: FlorenceTask.Caption }]);
      signals.caption = caption.outputText.trim();
    }
    return finish();
  }

  private async verify(
    session: ImageSession,
    proposals: Array<Omit<Candidate, 'verifiedAs'>>,
  ): Promise<Candidate[]> {
    if (proposals.length === 0) return [];
    const answers = await session.run(
      proposals.map((p) => ({ task: FlorenceTask.RegionToCategory, region: p.box })),
    );
    return proposals.map((p, i) => ({ ...p, verifiedAs: answers[i].outputText.trim() }));
  }
}
