/**
 * Model registry (models/registry.json, served at /models/registry.json). Model paths, versions
 * and file hashes live there, not in frontend code, so a model can be swapped without a rebuild.
 */

export interface ModelVariant {
  /** e.g. "640-fp32" */
  id: string;
  /** Path relative to /models/. */
  file: string;
  inputSize: number;
  precision: 'fp32' | 'fp16' | 'int8' | string;
  bytes: number;
  sha256: string;
  inputs: Record<string, Array<number | string>>;
  outputs: Record<string, Array<number | string>>;
}

export interface RegisteredModel {
  id: string;
  description: string;
  architecture: string;
  licence: string;
  outputFormat: 'yolo26-end2end' | string;
  classes: string[];
  defaultVariant: string;
  variants: ModelVariant[];
}

export interface MediaPipeRegistryEntry {
  id: string;
  task: 'face' | 'hand' | 'pose';
  /** Path relative to /models/. */
  file: string;
  bytes: number;
  sha256: string;
  source: string;
}

export interface ModelRegistry {
  /** YOLO (ONNX) models. */
  models: RegisteredModel[];
  /** MediaPipe landmarker (.task) models. */
  mediapipe?: MediaPipeRegistryEntry[];
}

export function findMediaPipeModel(registry: ModelRegistry, id: string): MediaPipeRegistryEntry {
  const entry = registry.mediapipe?.find((m) => m.id === id);
  if (!entry) {
    throw new Error(`MediaPipe model "${id}" is not in the registry. Run models/scripts/download_mediapipe.py.`);
  }
  return entry;
}

export const MODELS_BASE_URL = '/models/';

export async function loadRegistry(fetchImpl: typeof fetch = fetch): Promise<ModelRegistry> {
  const response = await fetchImpl(`${MODELS_BASE_URL}registry.json`);
  if (!response.ok) {
    throw new Error(
      `Model registry not found (HTTP ${response.status}). Export the models first: see models/README.md.`,
    );
  }
  return (await response.json()) as ModelRegistry;
}

export function findModel(registry: ModelRegistry, modelId: string): RegisteredModel {
  const model = registry.models.find((m) => m.id === modelId);
  if (!model) throw new Error(`Model "${modelId}" is not in the registry`);
  if (model.outputFormat !== 'yolo26-end2end') {
    throw new Error(`Model "${modelId}" has unsupported output format "${model.outputFormat}"`);
  }
  return model;
}

export function findVariant(model: RegisteredModel, variantId?: string): ModelVariant {
  const id = variantId ?? model.defaultVariant;
  const variant = model.variants.find((v) => v.id === id);
  if (!variant) throw new Error(`Model "${model.id}" has no variant "${id}"`);
  return variant;
}

export function variantUrl(variant: ModelVariant): string {
  return `${MODELS_BASE_URL}${variant.file}`;
}
