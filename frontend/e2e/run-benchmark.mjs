/**
 * Runs the in-browser model benchmark (#/benchmark) in the installed Edge/Chrome and saves the
 * results to e2e/artifacts/benchmark.json.
 *
 *   npm run benchmark
 *
 * No backend needed. WebGPU rows show "unavailable" if the browser exposes no GPU adapter.
 */
import { mkdir, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { ARTIFACTS, launchBrowser, startVite } from './lib.mjs';

await mkdir(ARTIFACTS, { recursive: true });
const vite = await startVite();
const browser = await launchBrowser();
let exitCode = 0;

try {
  const page = await browser.newPage();
  const consoleErrors = [];
  page.on('console', (m) => m.type() === 'error' && consoleErrors.push(m.text()));
  page.on('pageerror', (e) => consoleErrors.push(String(e)));
  page.on('console', (m) => m.text().startsWith('[benchmark]') && console.log(m.text()));

  await page.goto('http://localhost:5173/?autorun#/benchmark');
  const environment = await page.evaluate(async () => {
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
    const info = adapter?.info ?? null;
    return {
      userAgent: navigator.userAgent,
      crossOriginIsolated: self.crossOriginIsolated,
      hardwareConcurrency: navigator.hardwareConcurrency,
      webgpuAdapter: info ? `${info.vendor} ${info.architecture} ${info.description}`.trim() : null,
    };
  });
  console.log(`Browser: ${environment.userAgent}`);
  console.log(`Cross-origin isolated: ${environment.crossOriginIsolated}; WebGPU adapter: ${environment.webgpuAdapter ?? 'none'}`);

  await page.waitForFunction(() => window.__benchmark && window.__benchmark.status !== 'running', null, {
    timeout: 15 * 60_000,
    polling: 1000,
  });
  const result = await page.evaluate(() => window.__benchmark);
  if (result.status !== 'done') throw new Error(`Benchmark failed: ${result.error}`);

  console.log('\nvariant    size    runs on  load    inference mean/p95   pipeline   found   extra  score Δ');
  for (const r of result.rows) {
    if (r.status !== 'ok') {
      console.log(`${r.variant.padEnd(10)} ${r.requestedProvider.padEnd(7)} ${r.status}: ${r.message}`);
      continue;
    }
    console.log(
      `${r.variant.padEnd(10)} ${r.sizeMb.toFixed(1).padStart(4)}MB  ${(r.provider === 'webgpu' ? 'GPU' : 'CPU').padEnd(7)} ` +
        `${String(Math.round(r.loadMs)).padStart(5)}ms  ${r.inferenceMeanMs.toFixed(1).padStart(6)} / ${r.inferenceP95Ms.toFixed(1).padStart(6)} ms  ` +
        `${r.totalMeanMs.toFixed(1).padStart(6)} ms  ${`${r.matched}/${r.referenceCount}`.padStart(5)}  ${String(r.extra).padStart(5)}  ${r.meanScoreDiff?.toFixed(3) ?? '–'}`,
    );
    if (r.missed?.length) console.log(`           missed: ${r.missed.join('; ')}`);
  }
  if (consoleErrors.length) console.log(`\nBrowser console errors:\n  ${consoleErrors.join('\n  ')}`);

  const out = path.join(ARTIFACTS, 'benchmark.json');
  await writeFile(
    out,
    JSON.stringify({ date: new Date().toISOString(), machine: { cpus: os.cpus()[0]?.model, cores: os.cpus().length }, environment, ...result }, null, 2),
  );
  console.log(`\nSaved ${out}`);
} catch (error) {
  console.error(error);
  exitCode = 1;
} finally {
  await browser.close();
  await vite.close();
}
process.exit(exitCode);
