import path from 'node:path';
import { registerAs, type ConfigType } from '@nestjs/config';

/** Data types that Transformers.js can map to an ONNX file suffix. */
export const MODEL_DTYPES = [
  'auto',
  'fp32',
  'fp16',
  'q8',
  'int8',
  'uint8',
  'q4',
  'q4f16',
  'bnb4',
] as const;
export type ModelDtype = (typeof MODEL_DTYPES)[number];

/** Execution providers that onnxruntime-node can use (availability depends on the machine). */
export const MODEL_DEVICES = ['cpu', 'dml', 'cuda', 'webgpu', 'coreml', 'auto', 'gpu'] as const;
export type ModelDevice = (typeof MODEL_DEVICES)[number];

/** The ONNX sessions Florence-2 is split into. A dtype can be set per session. */
export const FLORENCE_SESSIONS = [
  'embed_tokens',
  'vision_encoder',
  'encoder_model',
  'decoder_model_merged',
] as const;
export type FlorenceSession = (typeof FLORENCE_SESSIONS)[number];

export type DtypeSetting = ModelDtype | Partial<Record<FlorenceSession, ModelDtype>>;

export interface ModelConfig {
  /** Hugging Face model id, e.g. onnx-community/Florence-2-base. */
  id: string;
  revision: string;
  device: ModelDevice;
  /** If the configured device fails to initialise, retry on CPU. */
  fallbackToCpu: boolean;
  dtype: DtypeSetting;
  /** Absolute path of the directory where model files are cached. */
  cacheDir: string;
  /** Never touch the network; the model must already be in `cacheDir`. */
  localFilesOnly: boolean;
  loadOnStartup: boolean;
  maxNewTokens: number;
  /** Frames larger than this (longest side, px) are downscaled before inference, keeping aspect ratio. */
  maxInputDimension: number;
  /** ONNX Runtime intra-op threads. 0 lets ONNX Runtime decide. */
  intraOpThreads: number;
  /**
   * Run the model in a worker thread. onnxruntime-node runs inference synchronously, so on the
   * main thread every request would freeze the HTTP server while the model works.
   */
  runInWorker: boolean;
}

export interface AppConfig {
  port: number;
  frontendOrigins: string[];
  maxImageSizeBytes: number;
  frameIntervalMs: number;
  dnsResultOrder: 'ipv4first' | 'verbatim';
  /** Per-request limit, queue time included. */
  inferenceTimeoutMs: number;
  /** Requests running or waiting for the model before new ones get 503 Busy. */
  maxQueuedRequests: number;
  model: ModelConfig;
  detection: DetectionConfig;
}

export interface DetectionConfig {
  /**
   * "No accessories" is only reported when the face is at least this wide, as a fraction of the
   * image width. Smaller faces give UNCERTAIN: earbuds are too small to rule out at that size.
   */
  minFaceWidthRatio: number;
  /** Candidate boxes verified per frame (each costs one model call). */
  maxCandidates: number;
}

type Env = Record<string, string | undefined>;

/** The backend package root (works from both `src/config` and `dist/config`). */
export const BACKEND_ROOT = path.resolve(import.meta.dirname, '..', '..');

export class ConfigValidationError extends Error {
  constructor(public readonly problems: string[]) {
    super(`Invalid configuration:\n  - ${problems.join('\n  - ')}`);
    this.name = 'ConfigValidationError';
  }
}

/**
 * Parses and validates environment variables into a typed config object.
 * Collects every problem before throwing so a bad `.env` is fixed in one pass.
 */
export function parseAppConfig(env: Env): AppConfig {
  const problems: string[] = [];

  const str = (key: string, fallback: string): string => {
    const value = env[key]?.trim();
    return value ? value : fallback;
  };

  const int = (key: string, fallback: number, min: number, max: number): number => {
    const raw = env[key]?.trim();
    if (!raw) return fallback;
    const value = Number(raw);
    if (!Number.isInteger(value) || value < min || value > max) {
      problems.push(`${key} must be an integer between ${min} and ${max} (got "${raw}")`);
      return fallback;
    }
    return value;
  };

  const num = (key: string, fallback: number, min: number, max: number): number => {
    const raw = env[key]?.trim();
    if (!raw) return fallback;
    const value = Number(raw);
    if (!Number.isFinite(value) || value < min || value > max) {
      problems.push(`${key} must be a number between ${min} and ${max} (got "${raw}")`);
      return fallback;
    }
    return value;
  };

  const bool = (key: string, fallback: boolean): boolean => {
    const raw = env[key]?.trim().toLowerCase();
    if (!raw) return fallback;
    if (['true', '1', 'yes', 'on'].includes(raw)) return true;
    if (['false', '0', 'no', 'off'].includes(raw)) return false;
    problems.push(`${key} must be true or false (got "${raw}")`);
    return fallback;
  };

  const oneOf = <T extends string>(key: string, allowed: readonly T[], fallback: T): T => {
    const raw = env[key]?.trim();
    if (!raw) return fallback;
    if ((allowed as readonly string[]).includes(raw)) return raw as T;
    problems.push(`${key} must be one of ${allowed.join(', ')} (got "${raw}")`);
    return fallback;
  };

  const parseDtype = (): DtypeSetting => {
    const raw = env.MODEL_DTYPE?.trim();
    if (!raw) return 'fp32';
    if (!raw.includes(':')) {
      return oneOf('MODEL_DTYPE', MODEL_DTYPES, 'fp32');
    }
    // Per-session form: "vision_encoder:fp16,decoder_model_merged:q4,..."
    const result: Partial<Record<FlorenceSession, ModelDtype>> = {};
    for (const part of raw.split(',')) {
      const [session, dtype] = part.split(':').map((s) => s.trim());
      if (!(FLORENCE_SESSIONS as readonly string[]).includes(session)) {
        problems.push(
          `MODEL_DTYPE: unknown session "${session}" (use ${FLORENCE_SESSIONS.join(', ')})`,
        );
        continue;
      }
      if (!(MODEL_DTYPES as readonly string[]).includes(dtype)) {
        problems.push(
          `MODEL_DTYPE: unknown dtype "${dtype}" for ${session} (use ${MODEL_DTYPES.join(', ')})`,
        );
        continue;
      }
      result[session as FlorenceSession] = dtype as ModelDtype;
    }
    return result;
  };

  const frontendOrigins = str('FRONTEND_ORIGIN', 'http://localhost:5173')
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);
  for (const origin of frontendOrigins) {
    try {
      const url = new URL(origin);
      if (url.origin !== origin) {
        problems.push(
          `FRONTEND_ORIGIN entries must be bare origins like http://localhost:5173 (got "${origin}")`,
        );
      }
    } catch {
      problems.push(`FRONTEND_ORIGIN contains an invalid URL: "${origin}"`);
    }
  }

  const config: AppConfig = {
    port: int('PORT', 3000, 1, 65535),
    frontendOrigins,
    maxImageSizeBytes: Math.round(num('MAX_IMAGE_SIZE_MB', 5, 0.1, 50) * 1024 * 1024),
    frameIntervalMs: int('FRAME_INTERVAL_MS', 1500, 250, 60_000),
    dnsResultOrder: oneOf('DNS_RESULT_ORDER', ['ipv4first', 'verbatim'] as const, 'verbatim'),
    inferenceTimeoutMs: int('INFERENCE_TIMEOUT_MS', 20_000, 1_000, 300_000),
    maxQueuedRequests: int('MAX_QUEUED_REQUESTS', 2, 1, 50),
    detection: {
      minFaceWidthRatio: num('DETECTION_MIN_FACE_WIDTH_RATIO', 0.2, 0, 1),
      maxCandidates: int('DETECTION_MAX_CANDIDATES', 3, 1, 8),
    },
    model: {
      id: str('MODEL_ID', 'onnx-community/Florence-2-base'),
      revision: str('MODEL_REVISION', 'main'),
      device: oneOf('MODEL_DEVICE', MODEL_DEVICES, 'cpu'),
      fallbackToCpu: bool('MODEL_DEVICE_FALLBACK_CPU', true),
      dtype: parseDtype(),
      cacheDir: path.resolve(BACKEND_ROOT, str('MODEL_CACHE_DIR', '.model-cache')),
      localFilesOnly: bool('MODEL_LOCAL_FILES_ONLY', false),
      loadOnStartup: bool('MODEL_LOAD_ON_STARTUP', true),
      maxNewTokens: int('MODEL_MAX_NEW_TOKENS', 256, 8, 2048),
      maxInputDimension: int('MODEL_MAX_INPUT_DIMENSION', 1024, 256, 4096),
      intraOpThreads: int('ORT_INTRA_OP_THREADS', 0, 0, 256),
      runInWorker: bool('MODEL_RUN_IN_WORKER', true),
    },
  };

  if (problems.length > 0) throw new ConfigValidationError(problems);
  return config;
}

/** Namespaced, typed config. Inject with `@Inject(appConfig.KEY) config: AppConfigType`. */
export const appConfig = registerAs('app', () => parseAppConfig(process.env));
export type AppConfigType = ConfigType<typeof appConfig>;

/** "onnx-community/Florence-2-base" -> "Florence-2-base" */
export function modelDisplayName(modelId: string): string {
  return modelId.split('/').filter(Boolean).at(-1) ?? modelId;
}
