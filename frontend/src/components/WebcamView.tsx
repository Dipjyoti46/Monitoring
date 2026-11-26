import { useEffect, useRef, type RefObject } from 'react';
import { analyseScene, sceneBoxes } from '../ai/analysis/face-presence';
import type { Connection, LandmarkerKind } from '../ai/mediapipe/landmark-types';
import { MIN_HANDEDNESS_SCORE } from '../ai/mediapipe/summaries';
import type { Snapshot } from '../hooks/useMonitoring';

const BOX_COLORS: Record<string, string> = {
  person: '#3b82f6',
  'cell phone': '#f97316',
  laptop: '#6b7280',
  tv: '#6b7280',
};
const SUSPECT_FACE_COLOR = '#dc2626';
const FACE_KIND_TEXT = { 'no-body': 'no body seen: photo or screen?', screen: 'face on a screen' } as const;
const PERSON_KIND_TEXT = { 'face-only': 'face only', 'on-screen': 'on a screen' } as const;
const LIVENESS_LABEL = { checking: 'checking liveness…', live: 'live', 'not-confirmed': 'liveness not confirmed' } as const;
const FACE_COLOR = '#22d3ee';
const HAND_COLOR = '#22c55e';
const POSE_COLOR = '#eab308';
const HEADPHONE_COLOR = '#c026d3';

const DIRECTION_TEXT = {
  forward: 'facing forward',
  left: 'turned left',
  right: 'turned right',
  down: 'looking down',
  up: 'looking up',
} as const;

export type OverlayLayers = Record<LandmarkerKind | 'headphones', boolean>;

/**
 * Live video with all detections drawn on a canvas overlay: YOLO boxes, face contours and head
 * direction, hand and body skeletons. The canvas uses the frame's own pixel size and is stretched
 * over the video by CSS, so landmarks (normalised 0–1) only need scaling by the frame size.
 */
export function WebcamView({
  videoRef,
  snapshot,
  active,
  layers,
  connections,
}: {
  videoRef: RefObject<HTMLVideoElement | null>;
  snapshot: Snapshot;
  active: boolean;
  layers: OverlayLayers;
  connections: Partial<Record<LandmarkerKind, Record<string, Connection[]>>>;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    const video = videoRef.current;
    if (!canvas || !ctx) return;
    if (!active || !video?.videoWidth) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.clearRect(0, 0, width, height);
    const line = Math.max(2, Math.round(width / 260));
    const font = Math.max(12, Math.round(width / 42));
    ctx.font = `600 ${font}px system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    ctx.lineJoin = 'round';

    const label = (text: string, x: number, y: number, color: string) => {
      const w = ctx.measureText(text).width + 8;
      const top = y >= font + 6 ? y - font - 6 : y;
      ctx.fillStyle = color;
      ctx.fillRect(x, top, w, font + 6);
      ctx.fillStyle = '#fff';
      ctx.fillText(text, x + 4, top + 3);
    };

    /** Lines between landmark pairs; `stride` 3 or 4 (pose has visibility). */
    const drawConnections = (
      points: Float32Array,
      stride: number,
      pairs: Connection[],
      color: string,
      minVisibility = 0,
      skip?: (i: number) => boolean,
    ) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1, line - 1);
      ctx.beginPath();
      for (const { start, end } of pairs) {
        if (skip?.(start) || skip?.(end)) continue;
        if (stride === 4 && (points[start * 4 + 3] < minVisibility || points[end * 4 + 3] < minVisibility)) continue;
        ctx.moveTo(points[start * stride] * width, points[start * stride + 1] * height);
        ctx.lineTo(points[end * stride] * width, points[end * stride + 1] * height);
      }
      ctx.stroke();
    };

    // Body skeleton first (underneath), without the face points: the face mesh covers those.
    const pose = snapshot.pose?.frame.result;
    if (layers.pose && pose?.kind === 'pose' && connections.pose) {
      for (const p of pose.poses) {
        drawConnections(p.landmarks, 4, connections.pose.body ?? [], POSE_COLOR, 0.5, (i) => i < 11);
      }
    }

    // YOLO boxes. "People" that are only a face with no body (a photo or a phone held up) or that
    // are shown on a screen are labelled as such, as in the panel.
    const yolo = snapshot.yolo;
    const faceBoxes = snapshot.face?.summary.faces.map((f) => f.box) ?? [];
    const personKinds = yolo ? analyseScene(faceBoxes, sceneBoxes(yolo.detections, yolo.frameSize)).people : [];
    let personIndex = 0;
    let roomIndex = 0;
    for (const d of yolo?.detections ?? []) {
      const kind = d.label === 'person' ? personKinds[personIndex++] : undefined;
      const suspect = kind !== undefined && kind !== 'in-room';
      const color = suspect ? SUSPECT_FACE_COLOR : (BOX_COLORS[d.label] ?? '#a855f7');
      ctx.save();
      if (suspect) ctx.setLineDash([line * 3, line * 2]);
      ctx.strokeStyle = color;
      ctx.lineWidth = line;
      ctx.strokeRect(d.box.x, d.box.y, d.box.width, d.box.height);
      ctx.restore();
      const name = kind === undefined ? d.label : suspect ? `person? ${PERSON_KIND_TEXT[kind]}` : `person ${++roomIndex}`;
      label(`${name} ${d.score.toFixed(2)}`, d.box.x, d.box.y, color);
    }

    // Face contours; faces that do not belong to a person in the room get a red dashed box and the
    // reason; the candidate's face gets head direction and liveness.
    const face = snapshot.face;
    if (layers.face && face?.frame.result.kind === 'face' && connections.face) {
      face.frame.result.faces.forEach((f, i) => {
        const kind = face.summary.faces[i]?.kind ?? 'person';
        const color = kind === 'person' ? FACE_COLOR : SUSPECT_FACE_COLOR;
        for (const group of Object.values(connections.face!)) drawConnections(f.landmarks, 3, group, color);
        if (kind !== 'person') {
          ctx.save();
          ctx.setLineDash([line * 3, line * 2]);
          ctx.strokeStyle = SUSPECT_FACE_COLOR;
          ctx.lineWidth = line;
          ctx.strokeRect(f.box.x * width, f.box.y * height, f.box.width * width, f.box.height * height);
          ctx.restore();
          label(FACE_KIND_TEXT[kind], f.box.x * width, f.box.y * height, SUSPECT_FACE_COLOR);
        }
      });
      const primary = face.summary.primary;
      if (primary) {
        const below = (primary.box.y + primary.box.height) * height + font + 8;
        label(`head: ${DIRECTION_TEXT[primary.direction]}`, primary.box.x * width, below, '#0e7490');
        if (primary.liveness) {
          const state = primary.liveness.state;
          label(LIVENESS_LABEL[state], primary.box.x * width, below + font + 8, state === 'not-confirmed' ? SUSPECT_FACE_COLOR : '#0e7490');
        }
      }
    }

    // Headphones (experimental): the head area that was checked (dotted) and what was found in it.
    const headphones = snapshot.headphones;
    if (layers.headphones && headphones?.status === 'checked') {
      const r = headphones.region;
      ctx.save();
      ctx.setLineDash([2, line * 2]);
      ctx.strokeStyle = 'rgba(217, 70, 239, 0.7)';
      ctx.lineWidth = Math.max(1, line - 1);
      ctx.strokeRect(r.x, r.y, r.width, r.height);
      ctx.restore();
      for (const d of headphones.detections) {
        ctx.strokeStyle = HEADPHONE_COLOR;
        ctx.lineWidth = line;
        ctx.strokeRect(d.box.x, d.box.y, d.box.width, d.box.height);
        label(`headphones ${d.score.toFixed(2)}`, d.box.x, d.box.y, HEADPHONE_COLOR);
      }
    }

    // Hands.
    const hands = snapshot.hand?.frame.result;
    if (layers.hand && hands?.kind === 'hand' && connections.hand) {
      for (const h of hands.hands) {
        drawConnections(h.landmarks, 3, connections.hand.hand ?? [], HAND_COLOR);
        ctx.fillStyle = HAND_COLOR;
        for (let i = 0; i < h.landmarks.length; i += 3) {
          ctx.beginPath();
          ctx.arc(h.landmarks[i] * width, h.landmarks[i + 1] * height, line, 0, Math.PI * 2);
          ctx.fill();
        }
        const side = h.handednessScore >= MIN_HANDEDNESS_SCORE ? `${h.handedness.toLowerCase()} hand` : 'hand';
        label(side, h.box.x * width, h.box.y * height, '#15803d');
      }
    }
  }, [snapshot, active, layers, connections, videoRef]);

  return (
    <div className="video-frame">
      <video ref={videoRef} playsInline muted aria-label="Live webcam preview" />
      <canvas ref={canvasRef} className="overlay" aria-hidden="true" />
      {!active && <p className="video-placeholder">Camera is off</p>}
    </div>
  );
}
