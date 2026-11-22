import { describe, expect, it } from 'vitest';
import { ApiClient, ApiError } from './api';

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });

describe('ApiClient', () => {
  it('posts the frame as multipart field "image"', async () => {
    let sent: { url: string; init: RequestInit } | null = null;
    const client = new ApiClient('http://backend/api', async (url, init) => {
      sent = { url: String(url), init: init! };
      return json({ success: true, status: 'UNCERTAIN' });
    });
    const res = await client.analyzeFrame(new Blob(['x'], { type: 'image/jpeg' }), 1000);
    expect(res.status).toBe('UNCERTAIN');
    expect(sent!.url).toBe('http://backend/api/detection/analyze');
    expect(sent!.init.method).toBe('POST');
    const body = sent!.init.body as FormData;
    expect(body.get('image')).toBeInstanceOf(Blob);
  });

  it('turns backend error bodies into ApiError with code and Retry-After', async () => {
    const client = new ApiClient('http://backend/api', async () =>
      json(
        { success: false, status: 'ERROR', error: { code: 'MODEL_NOT_READY', message: 'loading' } },
        503,
        { 'Retry-After': '5' },
      ),
    );
    const error = await client.analyzeFrame(new Blob(['x']), 1000).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      code: 'MODEL_NOT_READY',
      message: 'loading',
      httpStatus: 503,
      retryAfterMs: 5000,
    });
  });

  it('reports network failures, timeouts and cancellation distinctly', async () => {
    const down = new ApiClient('http://backend/api', async () => {
      throw new TypeError('fetch failed');
    });
    await expect(down.health()).rejects.toMatchObject({ code: 'NETWORK_ERROR' });

    const hanging = new ApiClient('http://backend/api', (_url, init) =>
      new Promise((_resolve, reject) =>
        init!.signal!.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))),
      ),
    );
    await expect(hanging.analyzeFrame(new Blob(['x']), 20)).rejects.toMatchObject({ code: 'TIMEOUT' });

    const controller = new AbortController();
    const pending = hanging.analyzeFrame(new Blob(['x']), 10_000, controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ code: 'ABORTED' });
  });

  it('handles non-JSON error pages', async () => {
    const client = new ApiClient('http://backend/api', async () => new Response('<html>502</html>', { status: 502 }));
    await expect(client.health()).rejects.toMatchObject({ code: 'HTTP_502', httpStatus: 502 });
  });
});
