/// <reference lib="webworker" />
/**
 * Runs one MediaPipe landmarker (face, hand or pose) in its own Web Worker, so each model is an
 * independent service and none of them blocks the UI thread. GPU delegate (WebGL on an
 * OffscreenCanvas) when it initialises, otherwise CPU (WebAssembly).
 */
import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type FaceLandmarkerResult,
  type HandLandmarkerResult,
  type PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import { restrictToSameOrigin } from '../network-guard';
import { headPoseFromMatrix } from './head-pose';
import {
  FACE_BLENDSHAPES,
  type Connection,
  type FaceResult,
  type HandResult,
  type LandmarkResult,
  type MediaPipeDelegate,
  type PoseResult,
} from './landmark-types';
import { landmarkBox } from './landmark-utils';
import type { LandmarkerInit, LandmarkerRequest, LandmarkerResponse } from './landmarker-protocol';

declare const self: DedicatedWorkerGlobalScope;

// MediaPipe posts usage logs to Google; nothing leaves this origin.
restrictToSameOrigin();

// MediaPipe's WebAssembly writes informational lines ("INFO: Created TensorFlow Lite XNNPACK
// delegate for CPU.") to stderr, which reaches the page as console.error. Keep real errors.
const consoleError = console.error.bind(console);
console.error = (...args: unknown[]) => {
  if (typeof args[0] === 'string' && /^(INFO:|I\d{4} )/.test(args[0])) console.debug(...args);
  else consoleError(...args);
};

type Landmarker = FaceLandmarker | HandLandmarker | PoseLandmarker;

let landmarker: Landmarker | null = null;
let config: LandmarkerInit | null = null;

const post = (message: LandmarkerResponse, transfer: Transferable[] = []) => self.postMessage(message, transfer);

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

async function create(request: LandmarkerInit, model: Uint8Array, delegate: MediaPipeDelegate): Promise<Landmarker> {
  const fileset = await FilesetResolver.forVisionTasks(request.wasmBase, true);
  const common = {
    baseOptions: { modelAssetBuffer: model, delegate },
    runningMode: request.runningMode,
    // The GPU delegate needs a WebGL context; a worker has no DOM, so give it an OffscreenCanvas.
    ...(delegate === 'GPU' ? { canvas: new OffscreenCanvas(1, 1) } : {}),
  };
  switch (request.kind) {
    case 'face':
      return FaceLandmarker.createFromOptions(fileset, {
        ...common,
        numFaces: request.maxResults,
        outputFacialTransformationMatrixes: true,
        // Blink and expression scores, used for liveness (a photo never blinks).
        outputFaceBlendshapes: true,
      });
    case 'hand':
      return HandLandmarker.createFromOptions(fileset, { ...common, numHands: request.maxResults });
    case 'pose':
      return PoseLandmarker.createFromOptions(fileset, {
        ...common,
        numPoses: request.maxResults,
        outputSegmentationMasks: false,
      });
  }
}

function connectionsFor(kind: LandmarkerInit['kind']): Record<string, Connection[]> {
  const plain = (list: Array<{ start: number; end: number }>) => list.map(({ start, end }) => ({ start, end }));
  switch (kind) {
    case 'face':
      return {
        oval: plain(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL),
        leftEye: plain(FaceLandmarker.FACE_LANDMARKS_LEFT_EYE),
        rightEye: plain(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE),
        leftEyebrow: plain(FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW),
        rightEyebrow: plain(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW),
        lips: plain(FaceLandmarker.FACE_LANDMARKS_LIPS),
      };
    case 'hand':
      return { hand: plain(HandLandmarker.HAND_CONNECTIONS) };
    case 'pose':
      return { body: plain(PoseLandmarker.POSE_CONNECTIONS) };
  }
}

async function init(request: LandmarkerInit): Promise<void> {
  const started = performance.now();
  const model = await fetchVerified(request.modelUrl, request.sha256);
  let delegate: MediaPipeDelegate = request.delegate === 'CPU' ? 'CPU' : 'GPU';
  let fallbackReason: string | null = null;
  try {
    landmarker = await create(request, model, delegate);
  } catch (error) {
    if (request.delegate === 'GPU' || delegate === 'CPU') throw error;
    fallbackReason = `GPU delegate failed: ${error instanceof Error ? error.message : String(error)}`;
    delegate = 'CPU';
    landmarker = await create(request, model, delegate);
  }
  config = request;
  // Warm-up on a blank frame: the first inference compiles GPU shaders / sets up kernels and can
  // take seconds. Doing it now keeps that delay out of the first monitored frames.
  const blank = new ImageData(640, 480);
  if (request.runningMode === 'VIDEO') landmarker.detectForVideo(blank, 0);
  else landmarker.detect(blank);
  post({
    type: 'ready',
    id: request.id,
    delegate,
    fallbackReason,
    loadMs: Math.round(performance.now() - started),
    connections: connectionsFor(request.kind),
  });
}

function flatten(points: Array<{ x: number; y: number; z: number; visibility?: number }>, stride: 3 | 4): Float32Array {
  const out = new Float32Array(points.length * stride);
  points.forEach((p, i) => {
    out[i * stride] = p.x;
    out[i * stride + 1] = p.y;
    out[i * stride + 2] = p.z;
    if (stride === 4) out[i * stride + 3] = p.visibility ?? 0;
  });
  return out;
}

function toFaceResult(r: FaceLandmarkerResult): FaceResult {
  return {
    kind: 'face',
    faces: r.faceLandmarks.map((points, i) => {
      const landmarks = flatten(points, 3);
      const matrix = r.facialTransformationMatrixes?.[i]?.data ?? null;
      const categories = r.faceBlendshapes?.[i]?.categories;
      let blendshapes: Float32Array | null = null;
      if (categories) {
        const scores = new Map(categories.map((c) => [c.categoryName, c.score]));
        blendshapes = Float32Array.from(FACE_BLENDSHAPES, (name) => scores.get(name) ?? 0);
      }
      return {
        landmarks,
        box: landmarkBox(landmarks, 3),
        headPose: matrix ? headPoseFromMatrix(matrix) : null,
        matrix: matrix ? Array.from(matrix) : null,
        blendshapes,
      };
    }),
  };
}

function toHandResult(r: HandLandmarkerResult): HandResult {
  return {
    kind: 'hand',
    hands: r.landmarks.map((points, i) => {
      const landmarks = flatten(points, 3);
      const category = r.handedness[i]?.[0];
      return {
        landmarks,
        box: landmarkBox(landmarks, 3),
        // MediaPipe reports the subject's own hand for unmirrored input, which is what we pass.
        handedness: category?.categoryName === 'Left' ? 'Left' : 'Right',
        handednessScore: category?.score ?? 0,
      };
    }),
  };
}

function toPoseResult(r: PoseLandmarkerResult): PoseResult {
  return {
    kind: 'pose',
    poses: r.landmarks.map((points) => {
      const landmarks = flatten(points, 4);
      return { landmarks, box: landmarkBox(landmarks, 4, 0.5) };
    }),
  };
}

function transferables(result: LandmarkResult): Transferable[] {
  const list = result.kind === 'face' ? result.faces : result.kind === 'hand' ? result.hands : result.poses;
  return list.map((item) => item.landmarks.buffer);
}

function detect(bitmap: ImageBitmap, timestampMs: number, id: number): void {
  if (!landmarker || !config) throw new Error('Landmarker is not loaded');
  const started = performance.now();
  let result: LandmarkResult;
  try {
    const raw =
      config.runningMode === 'VIDEO' ? landmarker.detectForVideo(bitmap, timestampMs) : landmarker.detect(bitmap);
    result =
      config.kind === 'face'
        ? toFaceResult(raw as FaceLandmarkerResult)
        : config.kind === 'hand'
          ? toHandResult(raw as HandLandmarkerResult)
          : toPoseResult(raw as PoseLandmarkerResult);
  } finally {
    bitmap.close();
  }
  post({ type: 'result', id, result, inferenceMs: performance.now() - started }, transferables(result));
}

self.onmessage = async (event: MessageEvent<LandmarkerRequest>) => {
  const request = event.data;
  try {
    if (request.type === 'init') await init(request);
    else detect(request.bitmap, request.timestampMs, request.id);
  } catch (error) {
    post({ type: 'error', id: request.id, message: error instanceof Error ? error.message : String(error) });
  }
};
