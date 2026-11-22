function numberFromEnv(value: string | undefined, fallback: number, min: number, max: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= min && parsed <= max ? parsed : fallback;
}

/** Build-time settings (Vite `VITE_*` variables; see .env.example). */
export const appSettings = {
  apiBaseUrl: (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:3000/api',
  maxFrameDimension: numberFromEnv(import.meta.env.VITE_MAX_FRAME_DIMENSION, 640, 160, 1920),
  jpegQuality: numberFromEnv(import.meta.env.VITE_JPEG_QUALITY, 0.85, 0.3, 1),
  /** Used until the backend's GET /api/config answers. */
  defaultFrameIntervalMs: 1500,
  defaultInferenceTimeoutMs: 20_000,
  statusPollMs: 3_000,
};
