import type {
  ClientConfigResponse,
  DetectionResponse,
  ErrorResponse,
  HealthResponse,
  ModelStatusResponse,
} from './types';

/** A failed API call. `code` is the backend's error code, or NETWORK_ERROR / TIMEOUT / ABORTED. */
export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly httpStatus: number | null = null,
    /** From the Retry-After header (503 MODEL_NOT_READY / BUSY), in milliseconds. */
    readonly retryAfterMs: number | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export class ApiClient {
  constructor(
    private readonly baseUrl: string,
    private readonly fetchImpl: typeof fetch = (...args) => fetch(...args),
  ) {}

  health(signal?: AbortSignal): Promise<HealthResponse> {
    return this.request('/health', { signal }, 5_000);
  }

  modelStatus(signal?: AbortSignal): Promise<ModelStatusResponse> {
    return this.request('/model/status', { signal }, 5_000);
  }

  config(signal?: AbortSignal): Promise<ClientConfigResponse> {
    return this.request('/config', { signal }, 5_000);
  }

  /** Uploads one frame as multipart/form-data (field "image"). */
  analyzeFrame(frame: Blob, timeoutMs: number, signal?: AbortSignal): Promise<DetectionResponse> {
    const body = new FormData();
    body.append('image', frame, 'frame.jpg');
    return this.request('/detection/analyze', { method: 'POST', body, signal }, timeoutMs);
  }

  private async request<T>(path: string, init: RequestInit, timeoutMs: number): Promise<T> {
    const timeout = AbortSignal.timeout(timeoutMs);
    const signal = init.signal ? AbortSignal.any([init.signal, timeout]) : timeout;
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}${path}`, { ...init, signal });
    } catch (error) {
      if (init.signal?.aborted) throw new ApiError('ABORTED', 'Request cancelled');
      if (timeout.aborted) throw new ApiError('TIMEOUT', `No response within ${timeoutMs / 1000}s`);
      throw new ApiError('NETWORK_ERROR', 'Cannot reach the backend', null, null);
    }

    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      // Non-JSON body; handled below.
    }
    if (response.ok && payload !== null) return payload as T;

    const error = (payload as ErrorResponse | null)?.error;
    const retryAfter = Number(response.headers.get('Retry-After'));
    throw new ApiError(
      error?.code ?? `HTTP_${response.status}`,
      error?.message ?? `Unexpected response (HTTP ${response.status})`,
      response.status,
      Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter * 1000 : null,
    );
  }
}
