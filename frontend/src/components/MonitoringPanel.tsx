import { analyseScene, sceneBoxes, type PersonKind } from '../ai/analysis/face-presence';
import type { EarCheckVerdict } from '../ai/analysis/ear-check';
import type { HeadphoneCheck } from '../ai/analysis/headphones';
import { HEADPHONE_DETECTION } from '../config/monitoring-config';
import type { LivenessState, LivenessStatus } from '../ai/analysis/liveness';
import { summarizeHands } from '../ai/mediapipe/summaries';
import type { MonitoringState, Snapshot, TaskId, TaskStats } from '../hooks/useMonitoring';

const ms = (value: number | null | undefined) => (value === null || value === undefined ? '–' : `${value.toFixed(0)} ms`);
const deg = (value: number) => `${value > 0 ? '+' : ''}${value.toFixed(0)}°`;

const HEAD_TEXT = {
  forward: 'forward',
  left: 'turned left',
  right: 'turned right',
  down: 'looking down',
  up: 'looking up',
} as const;

const TASK_NAMES: Record<TaskId, string> = {
  yolo: 'People & phones (YOLO26n)',
  face: 'Face (MediaPipe)',
  hand: 'Hands (MediaPipe)',
  pose: 'Body pose (MediaPipe)',
  headphones: 'Headphones (custom YOLO26n, experimental)',
};

function describeHeadphones(check: HeadphoneCheck | undefined): { value: string; note?: string; found: boolean } {
  if (!check) return { value: '–', found: false };
  if (check.status === 'checked' && check.best !== null) {
    return { value: `detected (${check.best.toFixed(2)})`, note: 'experimental model', found: true };
  }
  if (check.recent) {
    // Found by a check less than a second ago; this check missed it.
    const ago = `${(check.recent.msAgo / 1000).toFixed(1)} s ago`;
    return { value: `detected (${check.recent.score.toFixed(2)})`, note: `seen ${ago}`, found: true };
  }
  if (check.status === 'no-face') return { value: 'not checked', note: 'no face to check', found: false };
  return { value: 'none found', note: 'experimental: small earbuds can still be missed', found: false };
}

function Tile({
  label,
  value,
  testId,
  alert,
  note,
}: {
  label: string;
  value: string;
  testId: string;
  alert?: boolean;
  note?: string;
}) {
  return (
    <div className="tile" data-testid={testId} data-alert={alert ?? false}>
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      {note && <span className="tile-note">{note}</span>}
    </div>
  );
}

const count = (kinds: PersonKind[], kind: PersonKind, text: string) => {
  const n = kinds.filter((k) => k === kind).length;
  return n > 0 ? `+${n} ${text}` : '';
};
const joinNotes = (notes: string[]) => notes.filter(Boolean).join(', ');

const LIVENESS_TEXT: Record<LivenessState, string> = {
  checking: 'checking…',
  live: 'confirmed',
  'not-confirmed': 'not confirmed',
};

function describeLiveness(status: LivenessStatus | null | undefined, now: number): string {
  if (!status) return '–';
  const seconds = (ms: number) => `${Math.max(0, Math.round(ms / 1000))} s`;
  if (status.state === 'live' && status.lastEvidenceAt !== null) {
    return `${status.evidence === 'blink' ? 'blink' : 'facial movement'} seen ${seconds(now - status.lastEvidenceAt)} ago`;
  }
  if (status.state === 'not-confirmed') {
    return `no blink or facial movement for ${seconds(status.lastEvidenceAt === null ? status.observedMs : now - status.lastEvidenceAt)}: possibly a photo or a screen`;
  }
  return `watching for a blink (${seconds(status.observedMs)})`;
}

const EAR_CHECK_TEXT: Record<EarCheckVerdict, string> = {
  clear: 'ears clear',
  'device-found': 'device found',
  incomplete: 'incomplete',
};

export function MonitoringPanel({
  state,
  snapshot,
  stats,
  lastError,
  lastEarCheck,
}: {
  state: MonitoringState;
  snapshot: Snapshot;
  stats: Partial<Record<TaskId, TaskStats>>;
  lastError: string | null;
  lastEarCheck: { verdict: EarCheckVerdict; at: number } | null;
}) {
  const live = state !== 'stopped';
  const yolo = live ? snapshot.yolo : undefined;
  const face = live ? snapshot.face?.summary : undefined;
  const handFrame = live ? snapshot.hand?.frame.result : undefined;
  const body = live ? snapshot.pose?.summary : undefined;

  // People shown on a detected screen, and "people" that are only a face with no body below it
  // (a photo or a phone held up), are reported apart from the people in the room.
  const personKinds = yolo
    ? analyseScene(face?.faces.map((f) => f.box) ?? [], sceneBoxes(yolo.detections, yolo.frameSize)).people
    : [];
  const people = personKinds.filter((k) => k === 'in-room').length;
  const otherPeople = joinNotes([
    count(personKinds, 'on-screen', 'on a screen'),
    count(personKinds, 'face-only', 'face only (photo or screen?)'),
  ]);
  const phones = yolo?.detections.filter((d) => d.label === 'cell phone') ?? [];
  const hands = handFrame?.kind === 'hand' ? summarizeHands(handFrame, face?.primary?.box ?? null) : undefined;
  const otherFaces = joinNotes([
    face?.noBodyCount ? `+${face.noBodyCount} without a visible body (photo or screen?)` : '',
    face?.screenCount ? `+${face.screenCount} on a screen` : '',
  ]);
  const liveness = face?.primary?.liveness;
  const headphoneCheck = live ? snapshot.headphones : undefined;
  const headphones = describeHeadphones(headphoneCheck);
  const now = performance.now();

  return (
    <section className="panel" aria-labelledby="monitoring-heading">
      <h2 id="monitoring-heading">Monitoring</h2>
      <div className="tiles">
        <Tile
          testId="people-count"
          label="People visible"
          value={yolo ? String(people) : '–'}
          alert={people > 1 || otherPeople !== ''}
          note={otherPeople || undefined}
        />
        <Tile
          testId="phone-status"
          label="Mobile phone"
          value={yolo ? (phones.length > 0 ? `detected (${phones.length})` : 'none seen') : '–'}
          alert={phones.length > 0}
        />
        <Tile
          testId="face-count"
          label="Faces visible"
          value={face ? String(face.faceCount) : '–'}
          alert={face !== undefined && (face.faceCount !== 1 || otherFaces !== '')}
          note={otherFaces || undefined}
        />
        <Tile
          testId="headphones"
          label="Headphones"
          value={headphones.value}
          alert={headphones.found}
          note={headphones.note}
        />
        <Tile
          testId="ear-check"
          label="Ear check"
          value={lastEarCheck ? EAR_CHECK_TEXT[lastEarCheck.verdict] : 'not done'}
          alert={lastEarCheck !== null && lastEarCheck.verdict !== 'clear'}
          note={lastEarCheck ? `at ${new Date(lastEarCheck.at).toLocaleTimeString()}` : undefined}
        />
        <Tile
          testId="liveness"
          label="Liveness"
          value={face ? (liveness ? LIVENESS_TEXT[liveness.state] : 'no face') : '–'}
          alert={liveness?.state === 'not-confirmed'}
        />
        <Tile
          testId="head-direction"
          label="Head"
          value={face ? (face.primary ? HEAD_TEXT[face.primary.direction] : 'no face') : '–'}
          alert={face?.primary !== undefined && face.primary !== null && face.primary.direction !== 'forward'}
        />
        <Tile
          testId="hands"
          label="Hands visible"
          value={hands ? String(hands.handCount) : '–'}
          alert={hands?.hands.some((h) => h.nearFace)}
        />
        <Tile
          testId="body"
          label="Body"
          value={body ? (body.detected ? (body.upperBodyInFrame === 1 ? 'in frame' : 'partly out of frame') : 'not visible') : '–'}
          alert={body !== undefined && (!body.detected || body.upperBodyInFrame < 1)}
        />
      </div>
      <p className="note">
        Observations for the current moment only. A single frame proves nothing: durations, tracking and
        events come with the event engine (roadmap phase 5).
      </p>

      <h3>Details</h3>
      <dl className="details" data-testid="details">
        <dt>Liveness</dt>
        <dd data-testid="liveness-details">{describeLiveness(liveness, now)}</dd>
        <dt>Head angles</dt>
        <dd>
          {face?.primary
            ? `yaw ${deg(face.primary.headPose.yaw)} · pitch ${deg(face.primary.headPose.pitch)} · roll ${deg(face.primary.headPose.roll)}`
            : '–'}
        </dd>
        <dt>Hands</dt>
        <dd data-testid="hand-details">
          {hands && hands.hands.length > 0
            ? hands.hands.map((h) => `${h.side === 'unknown' ? 'hand' : `${h.side} hand`}${h.nearFace ? ' (near face)' : ''}`).join(', ')
            : '–'}
        </dd>
        <dt>Shoulders</dt>
        <dd>
          {body?.shoulders
            ? body.shoulders.facingAway
              ? 'facing away from the camera'
              : `tilt ${deg(body.shoulders.tilt)}`
            : '–'}
        </dd>
        <dt>Headphones</dt>
        <dd data-testid="headphone-details">
          {headphoneCheck?.status === 'checked'
            ? `head area ${headphoneCheck.region.width}×${headphoneCheck.region.height} px checked: ${
                headphoneCheck.detections.length > 0
                  ? headphoneCheck.detections.map((d) => d.score.toFixed(2)).join(', ')
                  : `nothing above ${HEADPHONE_DETECTION.decode.minScore}`
              }`
            : headphoneCheck?.status === 'no-face'
              ? 'no face, so no head area to check'
              : '–'}
        </dd>
        <dt>Detections</dt>
        <dd data-testid="detections">
          {yolo && yolo.detections.length > 0
            ? yolo.detections.map((d) => `${d.label} ${d.score.toFixed(2)}`).join(', ')
            : '–'}
        </dd>
      </dl>

      <h3>Performance</h3>
      <table className="perf" data-testid="performance">
        <thead>
          <tr>
            <th>Model</th>
            <th>Runs on</th>
            <th>Every</th>
            <th>Inference median (p95)</th>
            <th>Updates/s</th>
          </tr>
        </thead>
        <tbody>
          {(Object.keys(TASK_NAMES) as TaskId[])
            .filter((id) => stats[id])
            .map((id) => {
              const s = stats[id]!;
              return (
                <tr key={id} data-task={id} data-frames={s.framesAnalysed}>
                  <td>{TASK_NAMES[id]}</td>
                  <td>{s.runsOn}</td>
                  <td>{s.intervalMs} ms</td>
                  <td>
                    {ms(s.inferenceMs)} <span className="muted">({ms(s.inferenceP95Ms)})</span>
                  </td>
                  <td data-testid={`ups-${id}`}>{s.updatesPerSecond === null ? '–' : s.updatesPerSecond.toFixed(1)}</td>
                </tr>
              );
            })}
        </tbody>
      </table>
      <p className="muted">
        Frames analysed (YOLO): <span data-testid="frames-analysed">{stats.yolo?.framesAnalysed ?? 0}</span>
      </p>
      {lastError && (
        <p className="message error" role="alert">
          {lastError}
        </p>
      )}
    </section>
  );
}
