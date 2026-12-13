/// <reference lib="webworker" />
/**
 * Runs YOLO in a Web Worker so preprocessing and inference never block the UI thread.
 *
 * Execution provider: WebGPU when the browser exposes a GPU adapter, otherwise ONNX Runtime's
 * WebAssembly CPU backend. Each needs a different ONNX Runtime build (WebGPU's is ~2x larger), so
 * only the one in use is downloaded.
 */
import type * as OrtNamespace from 'onnxruntime-web';
import { decodeEnd2End } from './decode';
import { LETTERBOX_PAD_VALUE, rgbaToNchw } from './letterbox';
import type {
  BenchmarkRequest,
  DetectRequest,
  InitRequest,
  WorkerRequest,
  WorkerResponse,
} from './yolo-protocol';
import type { ExecutionProvider, InferenceTimings } from './types';
import { restrictToSameOrigin } from '../network-guard';

// ONNX Runtime loads only same-origin files; keep it that way.
restrictToSameOrigin();

declare const self: DedicatedWorkerGlobalScope;

type Ort = typeof OrtNamespace;

interface Loaded {
  ort: Ort;
  session: OrtNamespace.InferenceSession;
  inputName: string;
  outputName: string;
  inputSize: number;
  classes: string[];
  canvas: OffscreenCanvas;
  context: OffscreenCanvasRenderingContext2D;
  tensorBuffer: Float32Array;
}

let loaded: Loaded | null = null;

const post = (message: WorkerResponse) => self.postMessage(message);

async function hasWebGpu(): Promise<boolean> {
  if (!('gpu' in navigator) || !navigator.gpu) return false;
  try {
    return (await navigator.gpu.requestAdapter()) !== null;
  } catch {
    return false;
  }
}

async function importOrt(provider: ExecutionProvider): Promise<{ ort: Ort; threads: number }> {
  const ort: Ort =
    provider === 'webgpu' ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web/wasm');
  // The .wasm binary is located via import.meta.url; Vite serves/emits it from the same origin.
  // ORT logs informational warnings (e.g. "shape ops assigned to CPU") through console.error.
  ort.env.logLevel = 'error';
  // Multi-threading needs cross-origin isolation (COOP/COEP headers); otherwise use one thread.
  const threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
  ort.env.wasm.numThreads = threads;
  return { ort, threads };
}

async function fetchVerified(url: string, expectedSha256: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Model download failed: HTTP ${response.status} for ${url}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const actual = Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
  if (actual !== expectedSha256) {
    throw new Error(`Model file ${url} does not match the registry (SHA-256 ${actual.slice(0, 12)}…)`);
  }
  return bytes;
}

async function init(request: InitRequest): Promise<void> {
  const started = performance.now();
  const modelBytes = await fetchVerified(request.modelUrl, request.sha256);

  let provider: ExecutionProvider =
    request.executionProvider === 'wasm' ? 'wasm' : (await hasWebGpu()) ? 'webgpu' : 'wasm';
  let fallbackReason: string | null = null;
  if (request.executionProvider === 'webgpu' && provider !== 'webgpu') {
    throw new Error('WebGPU is not available in this browser');
  }
  if (request.executionProvider === 'auto' && provider === 'wasm') {
    fallbackReason = 'WebGPU not available';
  }

  let { ort, threads } = await importOrt(provider);
  let session: OrtNamespace.InferenceSession;
  try {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: [provider],
      graphOptimizationLevel: 'all',
      logSeverityLevel: 3, // errors only: ORT's native warnings otherwise arrive as console.error
    });
  } catch (error) {
    if (provider !== 'webgpu' || request.executionProvider === 'webgpu') throw error;
    // WebGPU adapter present but session creation failed (driver, limits…): fall back to CPU.
    fallbackReason = `WebGPU session failed: ${error instanceof Error ? error.message : String(error)}`;
    provider = 'wasm';
    ({ ort, threads } = await importOrt('wasm'));
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      logSeverityLevel: 3, // errors only: ORT's native warnings otherwise arrive as console.error
    });
  }

  const size = request.inputSize;
  const canvas = new OffscreenCanvas(size, size);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('OffscreenCanvas 2D context is not available');

  loaded = {
    ort,
    session,
    inputName: session.inputNames[0],
    outputName: session.outputNames[0],
    inputSize: size,
    classes: request.classes,
    canvas,
    context,
    tensorBuffer: new Float32Array(3 * size * size),
  };

  // One warm-up run: the first inference compiles shaders / kernels and is much slower.
  const warmup = new ort.Tensor('float32', loaded.tensorBuffer, [1, 3, size, size]);
  await session.run({ [loaded.inputName]: warmup });

  post({
    type: 'ready',
    id: request.id,
    executionProvider: provider,
    fallbackReason,
    threads,
    loadMs: Math.round(performance.now() - started),
  });
}

async function runPipeline(model: Loaded, request: DetectRequest | BenchmarkRequest) {
  const t0 = performance.now();
  const { context, inputSize } = model;
  const { letterbox } = request;
  context.fillStyle = `rgb(${LETTERBOX_PAD_VALUE}, ${LETTERBOX_PAD_VALUE}, ${LETTERBOX_PAD_VALUE})`;
  context.fillRect(0, 0, inputSize, inputSize);
  context.drawImage(request.bitmap, letterbox.left, letterbox.top, letterbox.width, letterbox.height);
  const pixels = context.getImageData(0, 0, inputSize, inputSize).data;
  rgbaToNchw(pixels, inputSize, model.tensorBuffer);
  const input = new model.ort.Tensor('float32', model.tensorBuffer, [1, 3, inputSize, inputSize]);
  const t1 = performance.now();

  const outputs = await model.session.run({ [model.inputName]: input });
  const output = outputs[model.outputName];
  const data = (await output.getData()) as Float32Array;
  const t2 = performance.now();

  const detections = decodeEnd2End(data, letterbox, request.frame, model.classes, request.decode);
  output.dispose();
  const t3 = performance.now();

  const timings: InferenceTimings = {
    preprocessMs: t1 - t0,
    inferenceMs: t2 - t1,
    postprocessMs: t3 - t2,
    totalMs: t3 - t0,
  };
  return { detections, timings };
}

async function detect(request: DetectRequest): Promise<void> {
  if (!loaded) throw new Error('Model is not loaded');
  try {
    const { detections, timings } = await runPipeline(loaded, request);
    post({ type: 'detections', id: request.id, detections, timings });
  } finally {
    request.bitmap.close();
  }
}

async function benchmark(request: BenchmarkRequest): Promise<void> {
  if (!loaded) throw new Error('Model is not loaded');
  try {
    for (let i = 0; i < request.warmup; i++) await runPipeline(loaded, request);
    const samples: InferenceTimings[] = [];
    let last = await runPipeline(loaded, request);
    samples.push(last.timings);
    for (let i = 1; i < request.iterations; i++) {
      last = await runPipeline(loaded, request);
      samples.push(last.timings);
    }
    post({ type: 'benchmark', id: request.id, samples, detections: last.detections });
  } finally {
    request.bitmap.close();
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  try {
    if (request.type === 'init') await init(request);
    else if (request.type === 'detect') await detect(request);
    else if (request.type === 'benchmark') await benchmark(request);
  } catch (error) {
    post({ type: 'error', id: request.id, message: error instanceof Error ? error.message : String(error) });
  }
};
