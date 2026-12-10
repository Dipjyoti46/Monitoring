/**
 * Browser end-to-end test of the monitoring page with a fake webcam.
 *
 *   npm run test:e2e [-- <image> <people> <phone: yes|no> [<head: forward|left|right|down|up|none>] [<min hands>]]
 *   E2E_PROVIDER=wasm npm run test:e2e   (YOLO on the CPU/WebAssembly path)
 *   E2E_PREVIEW=1 npm run test:e2e       (test the production build; run `npm run build` first)
 *   E2E_EXPECT_FACE_NOTE="without a visible body"  (the "Faces visible" tile must show this note)
 *   E2E_EXPECT_LIVENESS="not confirmed"     (wait up to 35 s for this liveness verdict)
 *   E2E_EXPECT_HEADPHONES=yes|no            (the experimental headphone check must / must not find any)
 *   E2E_MODULES='{"headphones":false}'     (switch modules off)
 *   E2E_HEADPHONE_MODELS=v8|v6|v6+v3|v1v3|v1v5|v1+v3|v4|v5|v5+v3|v3|both|v2|v1  (choose the headphone model(s))
 *   E2E_SAMPLE_PHONE=15                     (report how often a phone is found over 15 s of YOLO frames)
 *
 * Starts the backend (from ../backend/dist, in-memory database) unless one already answers on
 * :3000, starts Vite, and drives the installed Edge/Chrome. Checks consent gating, live detection
 * by all five models, each model's rate, main-thread responsiveness, pause/stop, camera release,
 * and that nothing is uploaded: no POST requests, no third-party hosts.
 */
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';
import { ARTIFACTS, FRONTEND_ROOT, TEST_IMAGES, fakeCameraArgs, launchBrowser, makeFakeCamera, startVite } from './lib.mjs';

const [imageArg = 'phone-in-hand-webcam.jpg', peopleArg = '1', phoneArg = 'yes', headArg, handsArg] =
  process.argv.slice(2);
const expectedPeople = Number(peopleArg);
const expectPhone = phoneArg === 'yes';
const HEAD_TEXT = { forward: 'forward', left: 'turned left', right: 'turned right', down: 'looking down', up: 'looking up', none: 'no face' };

const failures = [];
const check = (ok, message) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${message}`);
  if (!ok) failures.push(message);
};

async function backendUp() {
  try {
    return (await fetch('http://localhost:3000/api/health')).ok;
  } catch {
    return false;
  }
}

async function ensureBackend() {
  if (await backendUp()) return null;
  const main = path.resolve(FRONTEND_ROOT, '..', 'backend', 'dist', 'main.js');
  if (!existsSync(main)) throw new Error('Backend not built: run "npm run build" in backend/ first');
  const child = spawn(process.execPath, [main], {
    env: { ...process.env, DATABASE_URL: 'pglite://memory', PORT: '3000' },
    stdio: 'ignore',
  });
  for (let i = 0; i < 60 && !(await backendUp()); i++) await new Promise((r) => setTimeout(r, 500));
  if (!(await backendUp())) throw new Error('Backend did not start');
  return child;
}

await mkdir(ARTIFACTS, { recursive: true });
const video = path.join(ARTIFACTS, 'fake-camera.y4m');
await makeFakeCamera(path.isAbsolute(imageArg) ? imageArg : path.join(TEST_IMAGES, imageArg), video);
console.log(
  `Fake webcam: ${imageArg} (expect ${expectedPeople} people, phone ${expectPhone ? 'yes' : 'no'}` +
    `${headArg ? `, head ${headArg}` : ''}${handsArg ? `, ≥${handsArg} hands` : ''})`,
);

const backend = await ensureBackend();
const vite = await startVite();
const browser = await launchBrowser(fakeCameraArgs(video));

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
  const consoleErrors = [];
  page.on('console', (m) => m.type() === 'error' && consoleErrors.push(m.text()));
  page.on('pageerror', (e) => consoleErrors.push(String(e)));
  const requests = [];
  page.on('request', (r) => requests.push({ method: r.method(), url: r.url() }));
  if (process.env.E2E_PROVIDER) {
    await page.addInitScript((p) => localStorage.setItem('proctoring.executionProvider', p), process.env.E2E_PROVIDER);
  }
  // E2E_MEDIAPIPE_DELEGATE=CPU|GPU forces where the MediaPipe landmarkers run.
  if (process.env.E2E_MEDIAPIPE_DELEGATE) {
    await page.addInitScript(
      (d) => localStorage.setItem('proctoring.mediapipeDelegate', d),
      process.env.E2E_MEDIAPIPE_DELEGATE,
    );
  }
  // The ear check pop-up would cover the page these checks click on; it has its own test
  // (run-ear-check.mjs).
  await page.addInitScript(() => localStorage.setItem('proctoring.earCheckOnStart', 'no'));
  // E2E_HEADPHONE_MODELS=v8|v6|v6+v3|v1v3|v1v5|v1+v3|v4|v5|v5+v3|v3|both|v2|v1 picks the headphone model(s) (default: the app's).
  if (process.env.E2E_HEADPHONE_MODELS) {
    await page.addInitScript((m) => localStorage.setItem('proctoring.headphoneModels', m), process.env.E2E_HEADPHONE_MODELS);
  }
  // E2E_MODULES='{"headphones":false}' switches modules off (merged over the defaults).
  if (process.env.E2E_MODULES) {
    await page.addInitScript((m) => localStorage.setItem('proctoring.modules', m), process.env.E2E_MODULES);
  }
  await page.addInitScript(() => {
    // Camera streams, to verify their tracks end on Stop.
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.__streams = [];
    navigator.mediaDevices.getUserMedia = async (c) => {
      const s = await original(c);
      window.__streams.push(s);
      return s;
    };
    // Main-thread tasks over 50 ms (the browser's "long task" definition).
    window.__longTasks = [];
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) window.__longTasks.push({ start: e.startTime, duration: e.duration });
    }).observe({ type: 'longtask', buffered: true });
  });

  await page.goto('http://localhost:5173/');
  const text = (selector) => page.locator(selector).innerText();

  await page.getByText('Backend connected').waitFor({ timeout: 20_000 });
  await page.locator('.pill', { hasText: 'AI model' }).filter({ hasText: /(\d)\/\1 ready/ }).waitFor({ timeout: 90_000 });
  const modelPill = (await page.locator('.pill', { hasText: 'AI model' }).innerText()).replace(/\s+/g, ' ');
  check(true, `header: backend connected, ${modelPill}`);

  const startCamera = page.getByRole('button', { name: 'Start Camera' });
  check(await startCamera.isDisabled(), 'Start Camera is disabled until consent is given');
  await page.getByLabel(/I understand and agree/).check();
  await startCamera.click();
  await page.locator('.pill', { hasText: 'Camera' }).filter({ hasText: 'on' }).waitFor({ timeout: 15_000 });
  check(true, 'camera started after consent');

  await page.getByRole('button', { name: 'Start Monitoring' }).click();
  await page.waitForFunction(() => Number(document.querySelector('[data-testid="frames-analysed"]')?.textContent) >= 4, null, {
    timeout: 60_000,
  });
  // Let every model settle, then measure a steady-state window with all models running.
  await page.waitForTimeout(6_000);
  const framesPerTask = () =>
    page.$$eval('[data-testid="performance"] tbody tr', (rows) =>
      Object.fromEntries(rows.map((r) => [r.dataset.task, Number(r.dataset.frames)])),
    );
  const framesBefore = await framesPerTask();
  const windowStart = await page.evaluate(() => performance.now());
  const frames = await page.evaluate(
    () =>
      new Promise((resolve) => {
        let count = 0;
        const end = performance.now() + 5_000;
        const tick = (t) => (t < end ? (count++, requestAnimationFrame(tick)) : resolve(count));
        requestAnimationFrame(tick);
      }),
  );
  const longTasks = await page.evaluate((from) => window.__longTasks.filter((t) => t.start >= from), windowStart);
  const framesAfter = await framesPerTask();

  const tile = (id) => text(`[data-testid="${id}"] .tile-value`);
  const people = await tile('people-count');
  const phone = await tile('phone-status');
  const faces = await tile('face-count');
  const head = await tile('head-direction');
  const hands = await tile('hands');
  const body = await tile('body');
  const live = await tile('liveness');
  const headphones = await tile('headphones');
  const note = (id) => page.$$eval(`[data-testid="${id}"] .tile-note`, (els) => els[0]?.textContent ?? '');
  const faceNote = await note('face-count');
  const peopleNote = await note('people-count');
  console.log(`      tiles: people ${people}${peopleNote ? ` (${peopleNote})` : ''} | phone ${phone} | faces ${faces}${faceNote ? ` (${faceNote})` : ''} | liveness ${live} | headphones ${headphones} | head ${head} | hands ${hands} | body ${body}`);
  console.log(`      details: ${(await text('[data-testid="details"]')).split('\n').join(' | ')}`);
  const perfRows = await page.$$eval('[data-testid="performance"] tbody tr', (rows) =>
    rows.map((r) => Array.from(r.querySelectorAll('td'), (td) => td.textContent?.trim())),
  );
  for (const row of perfRows) console.log(`      perf: ${row.join(' | ')}`);

  check(Number(people) === expectedPeople, `people visible = ${people} (expected ${expectedPeople})`);
  check(phone.startsWith('detected') === expectPhone, `mobile phone: "${phone}"`);
  if (headArg) check(head === HEAD_TEXT[headArg], `head: "${head}" (expected "${HEAD_TEXT[headArg]}")`);
  if (process.env.E2E_EXPECT_FACE_NOTE) {
    const current = await note('face-count');
    check(current.includes(process.env.E2E_EXPECT_FACE_NOTE), `faces tile note: "${current}" (expected "${process.env.E2E_EXPECT_FACE_NOTE}")`);
  }
  if (handsArg) check(Number(hands) >= Number(handsArg), `hands visible = ${hands} (expected ≥ ${handsArg})`);
  if (process.env.E2E_EXPECT_HEADPHONES) {
    const expected = process.env.E2E_EXPECT_HEADPHONES === 'yes';
    const detail = await text('[data-testid="headphone-details"]');
    // One-class models show "detected (0.64)"; two-class models (v5, v6) name the device.
    check(/^(detected|headphones|earbuds) \(/.test(headphones) === expected, `headphones: "${headphones}" (expected ${expected ? 'detected' : 'none'}; ${detail})`);
  }
  // E2E_SAMPLE_PHONE=<seconds>: how often a phone is found over many YOLO frames (one snapshot
  // says little when scores sit near the 0.3 threshold).
  if (process.env.E2E_SAMPLE_PHONE) {
    const seconds = Number(process.env.E2E_SAMPLE_PHONE);
    const samples = await page.evaluate(async (ms) => {
      const out = [];
      const end = performance.now() + ms;
      let last = null;
      while (performance.now() < end) {
        const frames = document.querySelector('[data-testid="frames-analysed"]')?.textContent;
        if (frames !== last) {
          last = frames;
          out.push(document.querySelector('[data-testid="detections"]')?.textContent ?? '');
        }
        await new Promise((resolve) => setTimeout(resolve, 40));
      }
      return out;
    }, seconds * 1000);
    const best = samples.map((s) => Math.max(0, ...[...s.matchAll(/cell phone ([\d.]+)/g)].map((m) => Number(m[1]))));
    const seen = best.filter((s) => s > 0);
    const stat = (f) => (seen.length ? f(seen).toFixed(2) : '–');
    console.log(
      `      phone over ${samples.length} YOLO frames (${seconds} s): found in ${((100 * seen.length) / Math.max(1, samples.length)).toFixed(0)}%` +
        `, score min ${stat((a) => Math.min(...a))} / mean ${stat((a) => a.reduce((x, y) => x + y, 0) / a.length)} / max ${stat((a) => Math.max(...a))}`,
    );
  }

  // Every model kept running during the 5 s window, and none ran more often than its interval
  // allows (runs start at least one interval apart: at most 5000/interval + 1 in the window).
  const intervals = { yolo: 400, face: 150, hand: 200, pose: 400, headphones: 500 };
  for (const [id, interval] of Object.entries(intervals).filter(([id]) => id in framesAfter)) {
    const count = (framesAfter[id] ?? 0) - (framesBefore[id] ?? 0);
    const max = Math.floor(5000 / interval) + 1;
    check(count > 0 && count <= max, `${id}: ${count} frames in 5 s (${(count / 5).toFixed(1)}/s; interval ${interval} ms allows ≤ ${max})`);
  }
  const maxLongTask = longTasks.reduce((m, t) => Math.max(m, t.duration), 0);
  console.log(`      main thread: ${frames} animation frames in 5 s (${(frames / 5).toFixed(0)} fps), ${longTasks.length} long tasks, longest ${maxLongTask.toFixed(0)} ms`);
  check(maxLongTask < 200, `UI stays responsive with all models running (longest main-thread task ${maxLongTask.toFixed(0)} ms)`);

  const drawn = await page.evaluate(() => {
    const canvas = document.querySelector('canvas.overlay');
    const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let painted = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] > 0) painted++;
    return { width: canvas.width, height: canvas.height, painted };
  });
  check(drawn.painted > 0 && drawn.width === 640, `overlay drawn on a ${drawn.width}x${drawn.height} canvas`);
  await page.screenshot({ path: path.join(ARTIFACTS, 'monitoring.png'), fullPage: true });

  if (process.env.E2E_EXPECT_LIVENESS) {
    const expected = process.env.E2E_EXPECT_LIVENESS;
    const started = Date.now();
    await page
      .waitForFunction((text) => document.querySelector('[data-testid="liveness"] .tile-value')?.textContent === text, expected, { timeout: 35_000 })
      .catch(() => undefined);
    const verdict = await tile('liveness');
    const detail = await text('[data-testid="liveness-details"]');
    check(verdict === expected, `liveness: "${verdict}" after ${((Date.now() - started) / 1000).toFixed(0)} s more (${detail})`);
    await page.screenshot({ path: path.join(ARTIFACTS, 'monitoring-liveness.png'), fullPage: true });
  }

  await page.getByRole('button', { name: 'Pause Monitoring' }).click();
  const pausedAt = Number(await text('[data-testid="frames-analysed"]'));
  await page.waitForTimeout(2_000);
  const afterPause = Number(await text('[data-testid="frames-analysed"]'));
  check(afterPause - pausedAt <= 1, `pause stops analysis (${afterPause - pausedAt} frames after pause)`);

  await page.getByRole('button', { name: 'Stop Camera' }).click();
  const ended = await page.evaluate(() => window.__streams.flatMap((s) => s.getTracks()).every((t) => t.readyState === 'ended'));
  check(ended, 'Stop Camera ended every webcam track');

  const posts = requests.filter((r) => r.method !== 'GET');
  const foreign = requests.filter((r) => !r.url.startsWith('http://localhost:5173/') && !r.url.startsWith('data:'));
  check(posts.length === 0, `no uploads: ${posts.length} non-GET requests`);
  check(foreign.length === 0, `no third-party requests${foreign.length ? `: ${foreign.map((r) => r.url).join(', ')}` : ''}`);
  check(consoleErrors.length === 0, `no console errors${consoleErrors.length ? `: ${consoleErrors.join(' | ')}` : ''}`);
} catch (error) {
  failures.push(String(error));
  console.error(error);
} finally {
  await browser.close();
  await vite.close();
  backend?.kill();
}

console.log(failures.length ? `\n${failures.length} check(s) failed` : '\nAll browser checks passed');
console.log(`Screenshot: ${path.join(ARTIFACTS, 'monitoring.png')}`);
process.exit(failures.length ? 1 : 0);
