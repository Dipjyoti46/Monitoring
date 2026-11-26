/**
 * Development tool: compares every model variant on WebGPU and on the WebAssembly CPU backend.
 * For each: load time, speed on a fixed photo, and agreement with the Python/Ultralytics
 * reference detections (test-assets/reference) for people and phones, so a faster or smaller
 * variant is only chosen if it still finds the same things.
 *
 * Open #/benchmark (dev server only). Add ?autorun to start immediately (used by e2e/run-benchmark).
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { iou } from '../ai/yolo/decode';
import { findModel, loadRegistry } from '../ai/yolo/model-registry';
import type { Detection, ExecutionProvider } from '../ai/yolo/types';
import { YoloDetector } from '../ai/yolo/yolo-detector';
import { percentile } from '../utils/rolling-stats';

const MODEL_ID = 'general-detection-v1';
const LABELS = ['person', 'cell phone'];
const TIMING_IMAGE = 'phone-in-hand-webcam.jpg';
const WARMUP = 5;
const ITERATIONS = 30;
/** A configuration that takes longer than this is reported as an error instead of hanging. */
const CONFIG_TIMEOUT_MS = 120_000;

function withTimeout<T>(promise: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  return Promise.race([
    promise.finally(() => clearTimeout(timer)),
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`${what} timed out after ${ms / 1000}s`)), ms);
    }),
  ]);
}

interface ReferenceFile {
  confThreshold: number;
  images: Record<string, { width: number; height: number; detections: Array<{ label: string; score: number; box: number[] }> }>;
}

export interface BenchmarkRow {
  variant: string;
  requestedProvider: ExecutionProvider;
  provider: ExecutionProvider | null;
  status: 'ok' | 'unavailable' | 'error';
  message?: string;
  sizeMb: number;
  loadMs?: number;
  inferenceMeanMs?: number;
  inferenceP50Ms?: number;
  inferenceP95Ms?: number;
  totalMeanMs?: number;
  /** Reference people/phones found (same label, IoU >= 0.5). */
  matched?: number;
  referenceCount?: number;
  /** Detections not in the reference. */
  extra?: number;
  /** Mean |score - reference score| over matched detections. */
  meanScoreDiff?: number;
  missed?: string[];
}

declare global {
  interface Window {
    __benchmark?: { status: 'running' | 'done' | 'error'; rows: BenchmarkRow[]; error?: string };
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

function compare(found: Detection[], reference: ReferenceFile['images'][string]['detections']) {
  const refs = reference
    .filter((r) => LABELS.includes(r.label))
    .map((r) => ({ ...r, box: { x: r.box[0], y: r.box[1], width: r.box[2] - r.box[0], height: r.box[3] - r.box[1] } }));
  const unused = [...found];
  let matched = 0;
  let scoreDiff = 0;
  const missed: string[] = [];
  for (const ref of refs) {
    let best = -1;
    let bestIou = 0.5;
    unused.forEach((d, i) => {
      const overlap = d.label === ref.label ? iou(d.box, ref.box) : 0;
      if (overlap >= bestIou) {
        best = i;
        bestIou = overlap;
      }
    });
    if (best >= 0) {
      matched++;
      scoreDiff += Math.abs(unused[best].score - ref.score);
      unused.splice(best, 1);
    } else {
      missed.push(`${ref.label} ${ref.score.toFixed(2)}`);
    }
  }
  return { matched, referenceCount: refs.length, extra: unused.length, scoreDiff, missed };
}

async function runBenchmark(onRow: (rows: BenchmarkRow[]) => void): Promise<BenchmarkRow[]> {
  const registry = await loadRegistry();
  const model = findModel(registry, MODEL_ID);
  const reference = (await (await fetch('/test-assets/reference/general-detection-v1.json')).json()) as ReferenceFile;
  const names = Object.keys(reference.images);
  const images = new Map(await Promise.all(names.map(async (n) => [n, await loadImage(`/test-assets/images/${n}`)] as const)));
  const rows: BenchmarkRow[] = [];

  for (const requestedProvider of ['webgpu', 'wasm'] as ExecutionProvider[]) {
    for (const variant of model.variants) {
      const row: BenchmarkRow = {
        variant: variant.id,
        requestedProvider,
        provider: null,
        status: 'ok',
        sizeMb: variant.bytes / 1e6,
      };
      rows.push(row);
      onRow([...rows]);
      let detector: YoloDetector | null = null;
      const label = `${variant.id} on ${requestedProvider}`;
      console.info(`[benchmark] ${label}: loading`);
      try {
        await withTimeout((async () => {
        detector = await YoloDetector.create({
          model,
          variant,
          executionProvider: requestedProvider,
          decode: { minScore: reference.confThreshold, includeLabels: LABELS },
        });
        row.provider = detector.executionProvider;
        row.loadMs = detector.loadMs;

        let matched = 0;
        let referenceCount = 0;
        let extra = 0;
        let scoreDiff = 0;
        const missed: string[] = [];
        for (const name of names) {
          const { detections } = await detector.detect(images.get(name)!);
          const c = compare(detections, reference.images[name].detections);
          matched += c.matched;
          referenceCount += c.referenceCount;
          extra += c.extra;
          scoreDiff += c.scoreDiff;
          missed.push(...c.missed.map((m) => `${name}: ${m}`));
        }
        Object.assign(row, {
          matched,
          referenceCount,
          extra,
          meanScoreDiff: matched ? scoreDiff / matched : undefined,
          missed,
        });

        const { samples } = await detector.benchmark(images.get(TIMING_IMAGE)!, WARMUP, ITERATIONS);
        const inference = samples.map((s) => s.inferenceMs);
        Object.assign(row, {
          inferenceMeanMs: inference.reduce((a, b) => a + b, 0) / inference.length,
          inferenceP50Ms: percentile(inference, 50) ?? undefined,
          inferenceP95Ms: percentile(inference, 95) ?? undefined,
          totalMeanMs: samples.reduce((a, s) => a + s.totalMs, 0) / samples.length,
        });
        })(), CONFIG_TIMEOUT_MS, label);
        console.info(`[benchmark] ${label}: done (${row.provider}, ${row.inferenceMeanMs?.toFixed(1)} ms)`);
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        row.status = /not available/i.test(message) ? 'unavailable' : 'error';
        row.message = message;
        console.info(`[benchmark] ${label}: ${row.status}: ${message}`);
      } finally {
        // Assigned inside the timed closure, which TypeScript cannot see.
        (detector as YoloDetector | null)?.dispose();
      }
      onRow([...rows]);
    }
  }
  return rows;
}

const fmt = (v: number | undefined, digits = 0) => (v === undefined ? '–' : v.toFixed(digits));

export function BenchmarkPage() {
  const [rows, setRows] = useState<BenchmarkRow[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // React StrictMode runs effects twice in development; two benchmarks at once would compete for
  // the GPU/CPU and skew every timing.
  const runningRef = useRef(false);

  const start = useCallback(async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    setRunning(true);
    setError(null);
    window.__benchmark = { status: 'running', rows: [] };
    try {
      const result = await runBenchmark((r) => {
        setRows(r);
        window.__benchmark = { status: 'running', rows: r };
      });
      window.__benchmark = { status: 'done', rows: result };
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(message);
      window.__benchmark = { status: 'error', rows: [], error: message };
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
      <h1>Model benchmark</h1>
      <p>
        Each variant of <code>{MODEL_ID}</code> on GPU (WebGPU) and CPU (WebAssembly): load time, speed on{' '}
        <code>{TIMING_IMAGE}</code> ({WARMUP} warm-up + {ITERATIONS} timed runs, full pipeline in the worker),
        and how many of the reference people and phones (Python/Ultralytics, score ≥ 0.25) it still finds.
      </p>
      <button type="button" className="primary" onClick={() => void start()} disabled={running}>
        {running ? 'Running…' : 'Run benchmark'}
      </button>
      {error && <p className="message error">{error}</p>}
      <table>
        <thead>
          <tr>
            <th>Variant</th>
            <th>Size</th>
            <th>Runs on</th>
            <th>Load</th>
            <th>Inference mean / p95</th>
            <th>Pipeline</th>
            <th>Reference found</th>
            <th>Extra</th>
            <th>Score Δ</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={`${r.requestedProvider}-${r.variant}`} data-status={r.status}>
              <td>{r.variant}</td>
              <td>{r.sizeMb.toFixed(1)} MB</td>
              <td>{r.status === 'ok' ? (r.provider === 'webgpu' ? 'GPU' : 'CPU') : r.message ?? r.status}</td>
              <td>{fmt(r.loadMs)} ms</td>
              <td>
                {fmt(r.inferenceMeanMs, 1)} / {fmt(r.inferenceP95Ms, 1)} ms
              </td>
              <td>{fmt(r.totalMeanMs, 1)} ms</td>
              <td title={r.missed?.join('\n')}>{r.referenceCount === undefined ? '–' : `${r.matched}/${r.referenceCount}`}</td>
              <td>{fmt(r.extra)}</td>
              <td>{fmt(r.meanScoreDiff, 3)}</td>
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
