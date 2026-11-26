import { describe, expect, it, vi } from 'vitest';
import { restrictToSameOrigin } from './network-guard';

function fakeScope() {
  const fetch = vi.fn(async () => new Response('ok'));
  const scope = { fetch, location: { href: 'http://localhost:5173/src/worker.ts', origin: 'http://localhost:5173' } };
  restrictToSameOrigin(scope as unknown as typeof globalThis);
  return { scope: scope as unknown as typeof globalThis, original: fetch };
}

describe('restrictToSameOrigin', () => {
  it('lets same-origin, relative, blob and data requests through', async () => {
    const { scope, original } = fakeScope();
    await scope.fetch('/models/registry.json');
    await scope.fetch('http://localhost:5173/mediapipe-wasm/vision_wasm_module_internal.wasm');
    await scope.fetch('blob:http://localhost:5173/0b6d1c2e');
    await scope.fetch('data:application/octet-stream;base64,AAAA');
    expect(original).toHaveBeenCalledTimes(4);
  });

  it("refuses MediaPipe's usage logging and any other third party, without sending anything", async () => {
    const { scope, original } = fakeScope();
    const info = vi.spyOn(console, 'info').mockImplementation(() => undefined);
    await expect(scope.fetch('https://odml.pa.googleapis.com/v1/log', { method: 'POST' })).rejects.toThrow(TypeError);
    await expect(scope.fetch(new Request('https://example.com/x'))).rejects.toThrow(TypeError);
    await expect(scope.fetch('http://localhost:3000/api/health')).rejects.toThrow(TypeError); // other port
    expect(original).not.toHaveBeenCalled();
    expect(info).toHaveBeenCalledTimes(3);
    info.mockRestore();
  });
});
