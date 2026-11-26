/**
 * Development tool: runs the MediaPipe face, hand and pose landmarkers on the test photos with
 * both delegates (GPU, CPU), plus mirrored copies (head turn must flip sign) and a two-face
 * composite (multiple faces). Reports what each model found and how fast it is.
 *
 * Open #/landmarks on the dev server; ?autorun starts immediately (used by e2e/run-landmarks.mjs).
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { classifyHeadDirection } from '../ai/mediapipe/head-pose';
import type { LandmarkerKind, LandmarkResult, MediaPipeDelegate } from '../ai/mediapipe/landmark-types';
import { shoulderLine, visibleFraction, POSE } from '../ai/mediapipe/landmark-utils';
import { LandmarkerClient } from '../ai/mediapipe/landmarker-client';
import { findMediaPipeModel, loadRegistry } from '../ai/yolo/model-registry';
import { percentile } from '../utils/rolling-stats';
import { MEDIAPIPE } from '../config/monitoring-config';

const PHOTOS = [
  'no-accessory.jpg',
  'phone-in-hand-webcam.jpg',
  'phone-in-hand-desk.jpg',
  'headphones-around-neck.jpg',
  'headphones-on-ears.jpg',
  'phone-hand-closeup.jpg',
  'phone-on-desk.jpg',
  'two-people-phones-desk.jpg',
  'wired-earphones-side.jpg',
];
const MIRRORED = ['no-accessory.jpg', 'headphones-around-neck.jpg', 'phone-in-hand-webcam.jpg'];
const TIMING_PHOTO = 'phone-in-hand-webcam.jpg';
const WARMUP = 3;
const ITERATIONS = 20;
const KINDS: LandmarkerKind[] = ['face', 'hand', 'pose'];

export interface ImageCheck {
  image: string;
  kind: LandmarkerKind;
  delegate: MediaPipeDelegate;
  summary: string;
  faces?: Array<{ yaw: number; pitch: number; roll: number; direction: string; centerX: number; matrix: number[] | null }>;
  hands?: Array<{ handedness: string; score: number; centerX: number }>;
  poses?: Array<{ shoulders: number; tilt: number | null; facingAway: boolean; centerX: number }>;
}

export interface TimingRow {
  kind: LandmarkerKind;
  requested: MediaPipeDelegate;
  delegate: MediaPipeDelegate | null;
  loadMs?: number;
  meanMs?: number;
  p95Ms?: number;
  error?: string;
}

declare global {
  interface Window {
    __landmarkCheck?: { status: 'running' | 'done' | 'error'; checks: ImageCheck[]; timings: TimingRow[]; error?: string };
  }
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

function mirrored(img: HTMLImageElement): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d')!;
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(img, 0, 0);
  return canvas;
}

/** Two portraits side by side, each scaled to the same height. */
function composite(a: HTMLImageElement, b: HTMLImageElement): HTMLCanvasElement {
  const height = 480;
  const wa = Math.round((a.naturalWidth / a.naturalHeight) * height);
  const wb = Math.round((b.naturalWidth / b.naturalHeight) * height);
  const canvas = document.createElement('canvas');
  canvas.width = wa + wb;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(a, 0, 0, wa, height);
  ctx.drawImage(b, wa, 0, wb, height);
  return canvas;
}

function describe(image: string, kind: LandmarkerKind, delegate: MediaPipeDelegate, result: LandmarkResult, aspect: number): ImageCheck {
  const check: ImageCheck = { image, kind, delegate, summary: '' };
  if (result.kind === 'face') {
    check.faces = result.faces.map((f) => ({
      yaw: f.headPose?.yaw ?? NaN,
      pitch: f.headPose?.pitch ?? NaN,
      roll: f.headPose?.roll ?? NaN,
      direction: f.headPose ? classifyHeadDirection(f.headPose) : 'unknown',
      centerX: f.box.x + f.box.width / 2,
      matrix: f.matrix,
    }));
    check.summary =
      `${result.faces.length} face(s)` +
      check.faces.map((f) => ` · ${f.direction} (yaw ${f.yaw.toFixed(0)}°, pitch ${f.pitch.toFixed(0)}°, roll ${f.roll.toFixed(0)}°)`).join('');
  } else if (result.kind === 'hand') {
    check.hands = result.hands.map((h) => ({
      handedness: h.handedness,
      score: h.handednessScore,
      centerX: h.box.x + h.box.width / 2,
    }));
    check.summary =
      `${result.hands.length} hand(s)` +
      check.hands.map((h) => ` · ${h.handedness} (${h.score.toFixed(2)}) at x=${h.centerX.toFixed(2)}`).join('');
  } else {
    check.poses = result.poses.map((p) => {
      const line = shoulderLine(p.landmarks, aspect);
      return {
        shoulders: visibleFraction(p.landmarks, [POSE.leftShoulder, POSE.rightShoulder]),
        tilt: line?.tilt ?? null,
        facingAway: line?.facingAway ?? false,
        centerX: p.box.x + p.box.width / 2,
      };
    });
    check.summary =
      `${result.poses.length} pose(s)` +
      check.poses
        .map(
          (p) =>
            ` · shoulders visible ${Math.round(p.shoulders * 100)}%` +
            (p.tilt === null ? '' : `, tilt ${p.tilt.toFixed(0)}°`) +
            (p.facingAway ? ', facing away' : ''),
        )
        .join('');
  }
  return check;
}

async function run(onUpdate: (checks: ImageCheck[], timings: TimingRow[]) => void) {
  const registry = await loadRegistry();
  const images = new Map<string, HTMLImageElement | HTMLCanvasElement>();
  for (const name of PHOTOS) images.set(name, await loadImage(`/test-assets/images/${name}`));
  for (const name of MIRRORED) images.set(`${name} (mirrored)`, mirrored(images.get(name) as HTMLImageElement));
  images.set(
    'two-face composite',
    composite(images.get('no-accessory.jpg') as HTMLImageElement, images.get('headphones-on-ears.jpg') as HTMLImageElement),
  );

  const checks: ImageCheck[] = [];
  const timings: TimingRow[] = [];
  for (const requested of ['GPU', 'CPU'] as MediaPipeDelegate[]) {
    for (const kind of KINDS) {
      const row: TimingRow = { kind, requested, delegate: null };
      timings.push(row);
      console.info(`[landmarks] ${kind} on ${requested}: loading`);
      let client: LandmarkerClient | null = null;
      try {
        client = await LandmarkerClient.create({
          kind,
          model: findMediaPipeModel(registry, MEDIAPIPE[kind].modelId),
          delegate: requested,
          runningMode: 'IMAGE',
          maxResults: MEDIAPIPE[kind].maxResults,
        });
        row.delegate = client.delegate;
        row.loadMs = client.loadMs;
        for (const [name, source] of images) {
          const frame = await client.detect(source);
          checks.push(describe(name, kind, client.delegate, frame.result, frame.frameSize.width / frame.frameSize.height));
        }
        const timingSource = images.get(TIMING_PHOTO)!;
        for (let i = 0; i < WARMUP; i++) await client.detect(timingSource);
        const samples: number[] = [];
        for (let i = 0; i < ITERATIONS; i++) samples.push((await client.detect(timingSource)).inferenceMs);
        row.meanMs = samples.reduce((a, b) => a + b, 0) / samples.length;
        row.p95Ms = percentile(samples, 95) ?? undefined;
        console.info(`[landmarks] ${kind} on ${requested}: done (${client.delegate}, ${row.meanMs.toFixed(1)} ms)`);
      } catch (e) {
        row.error = e instanceof Error ? e.message : String(e);
        console.info(`[landmarks] ${kind} on ${requested}: error: ${row.error}`);
      } finally {
        client?.dispose();
      }
      onUpdate([...checks], [...timings]);
    }
  }
  return { checks, timings };
}

export function LandmarkCheckPage() {
  const [checks, setChecks] = useState<ImageCheck[]>([]);
  const [timings, setTimings] = useState<TimingRow[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const runningRef = useRef(false); // StrictMode runs effects twice in development

  const start = useCallback(async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    setRunning(true);
    setError(null);
    window.__landmarkCheck = { status: 'running', checks: [], timings: [] };
    try {
      const result = await run((c, t) => {
        setChecks(c);
        setTimings(t);
      });
      window.__landmarkCheck = { status: 'done', ...result };
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      window.__landmarkCheck = { status: 'error', checks: [], timings: [], error: message };
    } finally {
      runningRef.current = false;
      setRunning(false);
    }
  }, []);

  useEffect(() => {
    if (new URLSearchParams(window.location.search).has('autorun')) void start();
  }, [start]);

  return (
    <main className="benchmark">
      <h1>Landmark check</h1>
      <p>MediaPipe face, hand and pose landmarkers on the test photos, mirrored copies and a two-face composite.</p>
      <button type="button" className="primary" onClick={() => void start()} disabled={running}>
        {running ? 'Running…' : 'Run check'}
      </button>
      {error && <p className="message error">{error}</p>}
      <h2>Speed ({TIMING_PHOTO}, {ITERATIONS} runs)</h2>
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Requested</th>
            <th>Runs on</th>
            <th>Load</th>
            <th>Mean / p95</th>
          </tr>
        </thead>
        <tbody>
          {timings.map((t) => (
            <tr key={`${t.kind}-${t.requested}`}>
              <td>{t.kind}</td>
              <td>{t.requested}</td>
              <td>{t.error ?? t.delegate ?? '…'}</td>
              <td>{t.loadMs ?? '–'} ms</td>
              <td>
                {t.meanMs?.toFixed(1) ?? '–'} / {t.p95Ms?.toFixed(1) ?? '–'} ms
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Results</h2>
      <table>
        <thead>
          <tr>
            <th>Image</th>
            <th>Model</th>
            <th>On</th>
            <th>Found</th>
          </tr>
        </thead>
        <tbody>
          {checks.map((c, i) => (
            <tr key={i}>
              <td>{c.image}</td>
              <td>{c.kind}</td>
              <td>{c.delegate}</td>
              <td>{c.summary}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        <a href="#/">Back to monitoring</a>
      </p>
    </main>
  );
}
