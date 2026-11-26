/**
 * Runs the MediaPipe landmark check (#/landmarks) in the installed Edge/Chrome and prints what
 * each landmarker found, on GPU and CPU, plus timings. Saves e2e/artifacts/landmarks.json.
 *
 *   npm run landmarks          (no backend needed)
 */
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { ARTIFACTS, launchBrowser, startVite } from './lib.mjs';

await mkdir(ARTIFACTS, { recursive: true });
const vite = await startVite();
const browser = await launchBrowser();
let exitCode = 0;
try {
  const page = await browser.newPage();
  const consoleErrors = [];
  page.on('console', (m) => {
    if (m.text().startsWith('[landmarks]')) console.log(m.text());
    else if (m.type() === 'error') consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => consoleErrors.push(String(e)));
  await page.goto('http://localhost:5173/?autorun#/landmarks');
  await page.waitForFunction(() => window.__landmarkCheck && window.__landmarkCheck.status !== 'running', null, {
    timeout: 10 * 60_000,
    polling: 1000,
  });
  const result = await page.evaluate(() => window.__landmarkCheck);
  if (result.status !== 'done') throw new Error(`Landmark check failed: ${result.error}`);

  console.log('\nmodel  requested  runs on  load      mean / p95');
  for (const t of result.timings) {
    console.log(`${t.kind.padEnd(6)} ${t.requested.padEnd(10)} ${(t.error ?? t.delegate).padEnd(8)} ${String(t.loadMs ?? '–').padStart(5)} ms  ${t.meanMs?.toFixed(1) ?? '–'} / ${t.p95Ms?.toFixed(1) ?? '–'} ms`);
  }
  for (const kind of ['face', 'hand', 'pose']) {
    console.log(`\n--- ${kind}`);
    for (const c of result.checks.filter((c) => c.kind === kind)) {
      console.log(`${c.delegate}  ${c.image.padEnd(40)} ${c.summary}`);
    }
  }
  if (process.env.SHOW_MATRICES) {
    for (const c of result.checks.filter((c) => c.kind === 'face' && c.delegate === 'GPU')) {
      for (const f of c.faces ?? []) console.log(`${c.image}: ${JSON.stringify(f.matrix?.map((v) => +v.toFixed(3)))}`);
    }
  }
  if (consoleErrors.length) console.log(`\nBrowser console errors:\n  ${consoleErrors.join('\n  ')}`);
  const out = path.join(ARTIFACTS, 'landmarks.json');
  await writeFile(out, JSON.stringify(result, null, 2));
  console.log(`\nSaved ${out}`);
} catch (error) {
  console.error(error);
  exitCode = 1;
} finally {
  await browser.close();
  await vite.close();
}
process.exit(exitCode);
