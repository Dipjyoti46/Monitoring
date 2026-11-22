import { ApiClient, ApiError } from './api';
import { Camera, CameraError } from './camera';
import { appSettings } from './config';
import { DetectionLoop, type LoopStats } from './detection-loop';
import { captureFrame } from './frame-capture';
import type { DetectionResponse, DetectionStatus, ModelStatusResponse } from './types';

function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing #${id} in index.html`);
  return found as T;
}

const ui = {
  video: element<HTMLVideoElement>('video'),
  placeholder: element('video-placeholder'),
  canvas: element<HTMLCanvasElement>('capture-canvas'),
  startButton: element<HTMLButtonElement>('start-button'),
  stopButton: element<HTMLButtonElement>('stop-button'),
  cameraMessage: element('camera-message'),
  backendStatus: element('backend-status'),
  modelStatus: element('model-status'),
  modelName: element('model-name'),
  status: element('detection-status'),
  category: element('detail-category'),
  time: element('detail-time'),
  last: element('detail-last'),
  frames: element('detail-frames'),
  evidence: element('detail-evidence'),
  error: element('detection-error'),
};

const STATUS_TEXT: Record<DetectionStatus, string> = {
  HEADPHONES_DETECTED: 'HEADPHONES DETECTED',
  EARBUDS_DETECTED: 'EARBUDS DETECTED',
  EARPHONES_DETECTED: 'EARPHONES DETECTED',
  NO_ACCESSORIES_DETECTED: 'NO ACCESSORIES DETECTED',
  UNCERTAIN: 'UNCERTAIN',
  NO_PERSON_DETECTED: 'NO PERSON DETECTED',
};

// Settings served by the backend (GET /api/config); defaults until it answers.
let frameIntervalMs = appSettings.defaultFrameIntervalMs;
let inferenceTimeoutMs = appSettings.defaultInferenceTimeoutMs;
let backendConfigLoaded = false;

const api = new ApiClient(appSettings.apiBaseUrl);

const camera = new Camera(ui.video, () => {
  loop.stop();
  setCameraUi(false);
  showCameraMessage('The camera stopped (unplugged, or permission was revoked).', true);
});

const loop = new DetectionLoop({
  intervalMs: () => frameIntervalMs,
  capture: () =>
    captureFrame(ui.video, ui.canvas, appSettings.maxFrameDimension, appSettings.jpegQuality),
  // Allow a little longer than the server's own limit, so its 504 arrives before ours.
  analyze: (frame, signal) => api.analyzeFrame(frame, inferenceTimeoutMs + 5_000, signal),
  onResult: renderResult,
  onError: renderError,
  onInFlightChange: (inFlight) => {
    ui.status.dataset.busy = String(inFlight);
  },
});

function setCameraUi(active: boolean): void {
  ui.startButton.disabled = active;
  ui.stopButton.disabled = !active;
  ui.placeholder.hidden = active;
}

function showCameraMessage(text: string, isError = false): void {
  ui.cameraMessage.textContent = text;
  ui.cameraMessage.classList.toggle('error', isError);
}

function setPill(pill: HTMLElement, state: 'ok' | 'pending' | 'error', text: string): void {
  pill.dataset.state = state;
  pill.textContent = text;
}

function renderResult(result: DetectionResponse, stats: LoopStats): void {
  ui.status.textContent = STATUS_TEXT[result.status] ?? result.status;
  ui.status.dataset.status = result.status;
  ui.category.textContent = result.category ?? '–';
  ui.time.textContent = `${result.processingTimeMs} ms`;
  ui.last.textContent = new Date(result.analyzedAt).toLocaleTimeString();
  ui.frames.textContent = String(stats.framesAnalysed);
  ui.evidence.replaceChildren(
    ...result.evidence.map((line) => {
      const item = document.createElement('li');
      item.textContent = line;
      return item;
    }),
  );
  ui.error.textContent = '';
}

function describeError(error: unknown): string {
  if (!(error instanceof ApiError)) return 'Something went wrong while analysing the frame.';
  switch (error.code) {
    case 'NETWORK_ERROR':
      return `Cannot reach the backend at ${appSettings.apiBaseUrl}. Is it running?`;
    case 'MODEL_NOT_READY':
      return 'The model is still loading. Frames will be analysed as soon as it is ready.';
    case 'BUSY':
      return 'The backend is busy with other frames; retrying shortly.';
    case 'INFERENCE_TIMEOUT':
    case 'TIMEOUT':
      return 'Analysing the frame took too long; retrying.';
    default:
      return error.message;
  }
}

function renderError(error: unknown, stats: LoopStats): void {
  // Keep the last good result on screen; only report the problem.
  ui.error.textContent = describeError(error);
  ui.frames.textContent = String(stats.framesAnalysed);
}

function describeModel(status: ModelStatusResponse): [state: 'ok' | 'pending' | 'error', text: string] {
  if (status.loaded) return ['ok', `Model: ready (${status.device})`];
  if (status.loading) return ['pending', 'Model: loading…'];
  if (status.state === 'error') return ['error', 'Model: failed to load'];
  return ['pending', `Model: ${status.state}`];
}

async function pollBackend(): Promise<void> {
  try {
    const health = await api.health();
    setPill(ui.backendStatus, 'ok', 'Backend: connected');
    ui.modelName.textContent = health.model;
    const status = await api.modelStatus();
    setPill(ui.modelStatus, ...describeModel(status));
    if (!backendConfigLoaded) {
      const config = await api.config();
      frameIntervalMs = config.frameIntervalMs;
      inferenceTimeoutMs = config.inferenceTimeoutMs;
      backendConfigLoaded = true;
    }
  } catch {
    setPill(ui.backendStatus, 'error', 'Backend: offline');
    setPill(ui.modelStatus, 'pending', 'Model: unknown');
  } finally {
    window.setTimeout(() => void pollBackend(), appSettings.statusPollMs);
  }
}

ui.startButton.addEventListener('click', async () => {
  ui.startButton.disabled = true;
  showCameraMessage('Requesting camera access…');
  try {
    await camera.start();
  } catch (error) {
    setCameraUi(false);
    showCameraMessage(
      error instanceof CameraError ? error.message : 'The camera could not be started.',
      true,
    );
    return;
  }
  setCameraUi(true);
  showCameraMessage('');
  ui.status.textContent = 'Analysing…';
  delete ui.status.dataset.status;
  ui.error.textContent = '';
  loop.start();
});

ui.stopButton.addEventListener('click', () => {
  loop.stop();
  camera.stop();
  setCameraUi(false);
  ui.status.textContent = 'Camera stopped';
  delete ui.status.dataset.status;
  showCameraMessage('');
});

// Background tabs get throttled timers and may stop rendering video: pause analysis meanwhile.
document.addEventListener('visibilitychange', () => {
  if (document.hidden) loop.stop();
  else if (camera.isActive) loop.start();
});

// Release the camera when the page goes away.
window.addEventListener('pagehide', () => {
  loop.stop();
  camera.stop();
});

void pollBackend();
