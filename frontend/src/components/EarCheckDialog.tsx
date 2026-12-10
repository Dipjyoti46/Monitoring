import { useEffect, useRef, useState, type RefObject } from 'react';
import {
  DEFAULT_EAR_CHECK,
  EarCheckFlow,
  earRegion,
  summarizeEarCheck,
  type CaptureKind,
  type EarCapture,
  type EarCheckStep,
  type EarCheckSummary,
} from '../ai/analysis/ear-check';
import { headCropRegion, mergeResults, tellsDevicesApart, untypedAsDevice } from '../ai/analysis/headphones';
import type { EvidenceFrame, EvidenceRecorder } from '../ai/evidence/evidence-recorder';
import type { NormalizedBox } from '../ai/mediapipe/landmark-types';
import type { YoloDetector } from '../ai/yolo/yolo-detector';

/** The candidate's face as the face task last saw it. */
export interface FaceSnapshot {
  at: number;
  /** Smoothed head yaw in degrees; null if no face. */
  yaw: number | null;
  landmarks: Float32Array | null;
  box: NormalizedBox | null;
}

export interface EarCheckRecord {
  id: number;
  startedWall: number;
  startedAt: number;
  endedAt: number;
  summary: EarCheckSummary;
  captures: EarCapture[];
  /** Frames from 10 s before the check to 10 s after it (this browser only). */
  frames: EvidenceFrame[];
  models: string[];
}

/** Evidence kept around a check, before and after it. */
export const EVIDENCE_MARGIN_MS = 10_000;
/** A face older than this does not say where the ears are now. */
const FACE_MAX_AGE_MS = 400;

const STEPS: Array<{ step: Exclude<EarCheckStep, 'done'>; text: string }> = [
  { step: 'look', text: 'Look at the camera' },
  { step: 'turn-right', text: 'Slowly turn your head to your right' },
  { step: 'turn-left', text: 'Now slowly turn your head to your left' },
];
const KIND_TEXT: Record<CaptureKind, string> = { front: 'Front', left: 'Left ear', right: 'Right ear' };
const VERDICT_TEXT = {
  clear: 'No earbuds or headphones seen',
  'device-found': 'Earbuds or headphones detected',
  incomplete: 'Check incomplete',
} as const;

function cropToBlob(bitmap: ImageBitmap, r: { x: number; y: number; width: number; height: number }): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = r.width;
  canvas.height = r.height;
  canvas.getContext('2d')?.drawImage(bitmap, r.x, r.y, r.width, r.height, 0, 0, r.width, r.height);
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('JPEG encoding failed'))), 'image/jpeg', 0.9));
}

function prompt(step: EarCheckStep, yaw: number | null): string {
  if (step === 'done') return 'Done';
  if (yaw === null) return 'Face the camera so your face can be found';
  const need = DEFAULT_EAR_CHECK.turnedYaw;
  if (step === 'turn-right') return yaw <= -need ? 'Hold still…' : `Turn further to your right (${Math.round(Math.max(0, -yaw))}° of ${need}°)`;
  if (step === 'turn-left') return yaw >= need ? 'Hold still…' : `Turn further to your left (${Math.round(Math.max(0, yaw))}° of ${need}°)`;
  return Math.abs(yaw) <= DEFAULT_EAR_CHECK.frontMaxYaw ? 'Hold still…' : 'Look straight at the camera';
}

/**
 * The ear check pop-up: guides the candidate through looking at the camera and turning right and
 * left, analyses a close-up of each ear with the headphone models, and keeps the evidence frames
 * from 10 s before to 10 s after the check (in this browser only).
 */
export function EarCheckDialog({
  videoRef,
  latestFace,
  detectors,
  recorder,
  models,
  onFinished,
  onClose,
}: {
  videoRef: RefObject<HTMLVideoElement | null>;
  latestFace: RefObject<FaceSnapshot | null>;
  detectors: YoloDetector[];
  recorder: EvidenceRecorder;
  models: string[];
  onFinished: (record: EarCheckRecord) => void;
  onClose: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const previewRef = useRef<HTMLVideoElement>(null);
  const [step, setStep] = useState<EarCheckStep>('look');
  const [yaw, setYaw] = useState<number | null>(null);
  const [captures, setCaptures] = useState<EarCapture[]>([]);
  const [summary, setSummary] = useState<EarCheckSummary | null>(null);
  const [afterLeft, setAfterLeft] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const finish = useRef<(() => void) | null>(null);
  const finished = useRef(false);

  useEffect(() => {
    if (dialogRef.current && !dialogRef.current.open) dialogRef.current.showModal();
    const preview = previewRef.current;
    if (preview && videoRef.current?.srcObject) {
      preview.srcObject = videoRef.current.srcObject;
      void preview.play().catch(() => undefined);
    }

    const flow = new EarCheckFlow();
    const startedAt = performance.now();
    const startedWall = Date.now();
    const taken: EarCapture[] = [];
    let queue = Promise.resolve();
    let endedAt: number | null = null;
    let afterTimer: number | null = null;
    recorder.hold(startedAt - EVIDENCE_MARGIN_MS);

    const capture = (kind: CaptureKind, face: FaceSnapshot) => {
      queue = queue.then(async () => {
        const video = videoRef.current;
        if (!video?.videoWidth || !face.landmarks || !face.box) return;
        const frame = { width: video.videoWidth, height: video.videoHeight };
        const head = headCropRegion(face.box, frame);
        const ear = kind === 'front' ? null : earRegion(face.landmarks, kind, frame);
        const region = ear ?? head;
        if (!region || !head) return;
        const at = performance.now();
        const bitmap = await createImageBitmap(video);
        try {
          // The live headphone task pauses during the check; let any analysis it started finish.
          for (let i = 0; i < 50 && detectors.some((d) => d.isBusy); i++) await new Promise((r) => setTimeout(r, 20));
          // Every headphone model, in parallel; found by any = found. For an ear, both the ear
          // close-up and the head crop of the same frame (the models were trained on head crops).
          const analyse = async (r: typeof region) => {
            const results = await Promise.all(detectors.map((d) => d.detect(bitmap, r)));
            return mergeResults(untypedAsDevice(results, detectors)); // also removes duplicates within one result
          };
          const earResult = await analyse(region);
          const headResult = ear ? await analyse(head) : null;
          const earScore = earResult.detections[0]?.score ?? null;
          const headScore = headResult?.detections[0]?.score ?? null;
          const score = Math.max(earScore ?? -1, headScore ?? -1);
          // The close-up shows boxes from the close-up, or (if only the head crop found something)
          // the parts of those boxes that fall inside it.
          const shown = earScore !== null || !headResult ? earResult : headResult;
          const bestDetection = (earScore !== null && earScore >= (headScore ?? -1) ? earResult : headResult)?.detections[0];
          const shot: EarCapture = {
            kind,
            at,
            score: score >= 0 ? score : null,
            ...(score >= 0 && tellsDevicesApart(detectors) && bestDetection && bestDetection.label !== 'device'
              ? { label: bestDetection.label }
              : {}),
            foundIn: score < 0 ? null : earScore !== null && earScore >= (headScore ?? -1) ? (ear ? 'ear' : 'head') : 'head',
            region,
            boxes: shown.detections.map((d) => ({ ...d.box, x: d.box.x - region.x, y: d.box.y - region.y })),
            image: await cropToBlob(bitmap, region),
          };
          taken.push(shot);
          setCaptures([...taken]);
        } finally {
          bitmap.close();
        }
      });
      queue = queue.catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
    };

    const complete = () => {
      if (finished.current) return;
      finished.current = true;
      if (afterTimer !== null) window.clearInterval(afterTimer);
      const end = endedAt ?? performance.now();
      const result = summarizeEarCheck(taken, flow.notSeen);
      const frames = recorder.take(startedAt - EVIDENCE_MARGIN_MS, end + EVIDENCE_MARGIN_MS);
      setSaved(`${frames.length} camera frames and ${taken.length} ear close-ups`);
      onFinished({ id: startedWall, startedWall, startedAt, endedAt: end, summary: result, captures: taken, frames, models });
    };
    finish.current = complete;

    const tick = window.setInterval(() => {
      if (endedAt !== null) return;
      const now = performance.now();
      const face = latestFace.current;
      const fresh = face && now - face.at < FACE_MAX_AGE_MS && face.yaw !== null ? face : null;
      setYaw(fresh ? fresh.yaw : null);
      const kind = flow.update(now, fresh ? fresh.yaw : null);
      if (kind && fresh) capture(kind, fresh);
      setStep(flow.step);
      if (flow.step === 'done') {
        // Wait for the last analyses, show the result, then keep 10 s more of evidence.
        endedAt = now;
        void queue.then(() => {
          setSummary(summarizeEarCheck(taken, flow.notSeen));
          const until = (endedAt ?? now) + EVIDENCE_MARGIN_MS;
          afterTimer = window.setInterval(() => {
            const left = until - performance.now();
            setAfterLeft(Math.max(0, Math.ceil(left / 1000)));
            if (left <= 0) complete();
          }, 250);
        });
      }
    }, 100);

    return () => {
      window.clearInterval(tick);
      if (afterTimer !== null) window.clearInterval(afterTimer);
      // Closed before the check finished: nothing is kept.
      if (!finished.current) recorder.release();
    };
    // The dialog runs one check per mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const best = (kind: CaptureKind) =>
    captures.filter((c) => c.kind === kind).sort((a, b) => (b.score ?? 0) - (a.score ?? 0))[0];
  const doneSteps = STEPS.findIndex((s) => s.step === step);

  return (
    <dialog ref={dialogRef} className="ear-dialog" aria-labelledby="ear-check-title" onCancel={(e) => e.preventDefault()}>
      <h2 id="ear-check-title">Ear check</h2>
      <p className="muted">
        Checks both ears for earbuds or headphones. The camera frames from 10 s before to 10 s after the check are
        kept in this browser only.
      </p>
      <p className="muted" data-testid="ear-lighting-tip">
        For a reliable check, face a light and avoid a bright window behind you: small earbuds in a dark ear can be
        missed.
      </p>
      <div className="ear-dialog-body">
        <video ref={previewRef} className="ear-preview" muted playsInline aria-label="Camera preview" />
        <div>
          <ol className="ear-steps">
            {STEPS.map((s, i) => (
              <li key={s.step} data-state={step === 'done' || i < doneSteps ? 'done' : i === doneSteps ? 'current' : 'todo'}>
                {s.text}
              </li>
            ))}
          </ol>
          {!summary && (
            <p className="ear-prompt" data-testid="ear-prompt" aria-live="polite">
              {prompt(step, yaw)}
            </p>
          )}
          {summary && (
            <p className="ear-verdict" data-testid="ear-verdict" data-verdict={summary.verdict} role="status">
              {VERDICT_TEXT[summary.verdict]}
            </p>
          )}
          {summary?.verdict === 'clear' && (
            // "Not seen" is not "not worn": the models miss some earbuds, more in dim or backlit images.
            <p className="muted" data-testid="ear-clear-note">
              Not a guarantee: small or dark earbuds can be missed, especially with a light behind you. Look at the
              close-ups below.
            </p>
          )}
        </div>
      </div>

      <div className="ear-shots">
        {(['left', 'right', 'front'] as CaptureKind[]).map((kind) => {
          const shot = best(kind);
          const view = summary?.views[kind];
          return (
            <figure key={kind} className="ear-shot" data-testid={`ear-shot-${kind}`} data-found={shot?.score != null}>
              {shot ? <ShotImage shot={shot} /> : <div className="ear-shot-empty">{view === 'not-seen' ? 'not seen' : '…'}</div>}
              <figcaption>
                {KIND_TEXT[kind]}:{' '}
                {shot
                  ? shot.score !== null
                    ? kind !== 'front' && shot.foundIn === 'head'
                      ? `${shot.label ?? 'device'} seen near the head (${shot.score.toFixed(2)}), not in this close-up`
                      : `${shot.label ?? 'detected'} (${shot.score.toFixed(2)})`
                    : 'nothing found'
                  : view === 'not-seen'
                    ? 'not seen'
                    : 'waiting'}
              </figcaption>
            </figure>
          );
        })}
      </div>

      {error && (
        <p className="message error" role="alert">
          {error}
        </p>
      )}
      {summary && !saved && (
        <p className="muted" data-testid="ear-after">
          Keeping the next {afterLeft ?? 10} s of frames as evidence…
        </p>
      )}
      {saved && (
        <p className="muted" data-testid="ear-saved">
          Kept {saved} in this browser. Download or discard them under “Ear checks” on the page.
        </p>
      )}
      <div className="controls">
        {summary ? (
          <button type="button" className="primary" onClick={() => (finish.current?.(), onClose())}>
            Close
          </button>
        ) : (
          <button type="button" onClick={onClose}>
            Cancel
          </button>
        )}
      </div>
    </dialog>
  );
}

/** An ear close-up with the boxes found in it. */
function ShotImage({ shot }: { shot: EarCapture }) {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    const u = URL.createObjectURL(shot.image);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [shot.image]);
  return (
    <div className="ear-shot-image">
      {url && <img src={url} alt="" />}
      {shot.boxes.map((b, i) => (
        <span
          key={i}
          className="ear-shot-box"
          style={{
            left: `${(100 * b.x) / shot.region.width}%`,
            top: `${(100 * b.y) / shot.region.height}%`,
            width: `${(100 * b.width) / shot.region.width}%`,
            height: `${(100 * b.height) / shot.region.height}%`,
          }}
        />
      ))}
    </div>
  );
}
