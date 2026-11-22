// Mirrors the backend's response DTOs (backend/src/**/dto). Keep in sync.

export type DetectionStatus =
  | 'HEADPHONES_DETECTED'
  | 'EARBUDS_DETECTED'
  | 'EARPHONES_DETECTED'
  | 'NO_ACCESSORIES_DETECTED'
  | 'UNCERTAIN'
  | 'NO_PERSON_DETECTED';

export type AccessoryCategory = 'headphones' | 'earbuds' | 'earphones';

export interface PixelBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectionBox {
  label: AccessoryCategory;
  category: AccessoryCategory;
  box: PixelBox;
  placement: 'ears' | 'neck' | 'unknown';
  verifiedAs: string;
}

export interface DetectionResponse {
  success: true;
  status: DetectionStatus;
  personDetected: boolean;
  accessoryDetected: boolean;
  category: AccessoryCategory | null;
  confidence: null;
  detections: DetectionBox[];
  evidence: string[];
  imageSize: { width: number; height: number };
  model: string;
  processingTimeMs: number;
  analyzedAt: string;
}

export interface ErrorResponse {
  success: false;
  status: 'ERROR';
  error: { code: string; message: string };
}

export interface HealthResponse {
  status: 'ok';
  modelLoaded: boolean;
  model: string;
}

export interface ModelStatusResponse {
  loaded: boolean;
  loading: boolean;
  state: 'idle' | 'loading' | 'ready' | 'error' | 'disposed';
  modelName: string;
  device: string;
  dtype: string;
  loadTimeMs: number | null;
  error: string | null;
}

export interface ClientConfigResponse {
  frameIntervalMs: number;
  maxImageSizeBytes: number;
  acceptedImageTypes: string[];
  inferenceTimeoutMs: number;
}
