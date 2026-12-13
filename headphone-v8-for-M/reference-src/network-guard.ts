/**
 * Keeps a worker's requests on its own origin.
 *
 * MediaPipe Tasks Vision (1.2.x) posts usage logs (task type, model timings; no images) to
 * https://odml.pa.googleapis.com/v1/log every 60 s and when a task closes, and has no option to
 * turn that off. This project sends nothing to third parties, so the inference workers refuse
 * any request to another origin. The Content-Security-Policy header (`connect-src 'self'`, see
 * vite.config.ts) enforces the same in the browser; this guard does not depend on the web server.
 */
export function restrictToSameOrigin(scope: typeof globalThis = globalThis): void {
  const original = scope.fetch.bind(scope);
  const reported = new Set<string>();
  const guarded: typeof fetch = (input, init) => {
    const href = input instanceof Request ? input.url : String(input);
    const url = new URL(href, scope.location.href);
    if (url.origin !== scope.location.origin && url.protocol !== 'blob:' && url.protocol !== 'data:') {
      if (!reported.has(url.origin)) {
        reported.add(url.origin);
        console.info(`Blocked a request to ${url.origin}: this app does not contact third parties.`);
      }
      return Promise.reject(new TypeError(`Request to ${url.origin} blocked (third party)`));
    }
    return original(input, init);
  };
  Object.defineProperty(scope, 'fetch', { value: guarded, writable: true, configurable: true });
}
