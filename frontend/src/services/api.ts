import { API_BASE_URL } from '../config/monitoring-config';

export interface HealthResponse {
  status: 'ok' | 'degraded';
  database: { status: 'up' | 'down'; driver: 'postgres' | 'pglite' };
  uptimeSeconds: number;
}

/** GET /api/health. A 503 still carries a health body (database down). */
export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/health`, {
    signal: signal ?? AbortSignal.timeout(5_000),
  });
  if (response.status !== 200 && response.status !== 503) {
    throw new Error(`Health check failed: HTTP ${response.status}`);
  }
  return (await response.json()) as HealthResponse;
}
