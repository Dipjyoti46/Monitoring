/**
 * Browser end-to-end test: a real Chromium browser (Edge or Chrome already installed on the
 * machine) with a fake webcam that shows a test photo, against the real backend and model.
 *
 *   1. Start the backend first:   cd ../backend && npm run start:prod
 *   2. Then run:                  npm run test:e2e [-- <image> <expected status>]
 *
 * Defaults: backend/test/fixtures/images/headphones-on-ears.jpg, HEADPHONES_DETECTED.
 * Env: E2E_BROWSER=msedge|chrome (default msedge), E2E_API=http://localhost:3000/api
 */
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { createServer } from 'vite';

const here = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(here, '..');
const artifacts = path.join(here, 'artifacts');
const api = process.env.E2E_API ?? 'http://localhost:3000/api';
const [imageArg, expectedArg] = process.argv.slice(2);
const image = path.resolve(
  imageArg ?? path.join(frontendRoot, '..', 'backend', 'test', 'fixtures', 'images', 'headphones-on-ears.jpg'),
);
const expectedStatus = expectedArg ?? 'HEADPHONES_DETECTED';
const STATUS_TEXT = expectedStatus.replaceAll('_', ' ');

const failures = [];
const check = (ok, message) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${message}`);
  if (!ok) failures.push(message);
};

/** Writes a 1280x720 Y4M video (BT.601 limited range, 4:2:0) showing `image`, for Chromium's fake camera. */
async function makeFakeCamera(source, target) {
  const width = 1280;
  const height = 720;
  const rgb = await sharp(source)
    .rotate()
    // Crop to 16:9 from the top, like a person sitting in front of a laptop webcam. Letterboxing
    // a portrait photo instead makes the face ~11% of the frame width, which (correctly) gives
    // UNCERTAIN rather than a detection.
    .resize(width, height, { fit: 'cover', position: 'north' })
    .removeAlpha()
    .raw()
    .toBuffer();
  const yPlane = Buffer.alloc(width * height);
  const uPlane = Buffer.alloc((width / 2) * (height / 2));
  const vPlane = Buffer.alloc((width / 2) * (height / 2));
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      const [r, g, b] = [rgb[i] / 255, rgb[i + 1] / 255, rgb[i + 2] / 255];
      yPlane[y * width + x] = Math.round(16 + 65.481 * r + 128.553 * g + 24.966 * b);
    }
  }
  for (let y = 0; y < height; y += 2) {
    for (let x = 0; x < width; x += 2) {
      let [r, g, b] = [0, 0, 0];
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const i = ((y + dy) * width + (x + dx)) * 3;
        r += rgb[i] / 255 / 4;
        g += rgb[i + 1] / 255 / 4;
        b += rgb[i + 2] / 255 / 4;
      }
      const c = (y / 2) * (width / 2) + x / 2;
      uPlane[c] = Math.round(128 - 37.797 * r - 74.203 * g + 112 * b);
      vPlane[c] = Math.round(128 + 112 * r - 93.786 * g - 18.214 * b);
    }
  }
  const frame = Buffer.concat([Buffer.from('FRAME\n'), yPlane, uPlane, vPlane]);
  const header = Buffer.from(`YUV4MPEG2 W${width} H${height} F30:1 Ip A1:1 C420jpeg\n`);
  await writeFile(target, Buffer.concat([header, frame, frame]));
}

async function waitForModel() {
  for (let i = 0; i < 120; i++) {
    try {
      const status = await (await fetch(`${api}/model/status`)).json();
      if (status.loaded) return status;
    } catch {
      // backend not up yet
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  throw new Error(`Backend at ${api} did not report a loaded model within 2 minutes. Is it running?`);
}

await mkdir(artifacts, { recursive: true });
const model = await waitForModel();
console.log(`Backend ready: ${model.modelName} on ${model.device}`);

const fakeCamera = path.join(artifacts, 'fake-camera.y4m');
await makeFakeCamera(image, fakeCamera);
console.log(`Fake camera: ${path.basename(image)} -> expecting ${expectedStatus}`);

const vite = await createServer({ root: frontendRoot, logLevel: 'warn', server: { port: 5173, strictPort: true } });
await vite.listen();

const browser = await chromium.launch({
  channel: process.env.E2E_BROWSER ?? 'msedge',
  headless: true,
  args: [
    '--use-fake-ui-for-media-stream', // auto-accept the camera permission prompt
    '--use-fake-device-for-media-stream',
    `--use-file-for-fake-video-capture=${fakeCamera}`,
  ],
});

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
  const consoleErrors = [];
  page.on('console', (msg) => msg.type() === 'error' && consoleErrors.push(msg.text()));
  page.on('pageerror', (err) => consoleErrors.push(String(err)));

  // Track analyze requests to verify the in-flight guard from the outside.
  let open = 0;
  let maxOpen = 0;
  let sent = 0;
  const isAnalyze = (req) => req.url().endsWith('/detection/analyze') && req.method() === 'POST';
  page.on('request', (req) => isAnalyze(req) && (sent++, open++, (maxOpen = Math.max(maxOpen, open))));
  page.on('requestfinished', (req) => isAnalyze(req) && open--);
  page.on('requestfailed', (req) => isAnalyze(req) && open--);

  // Keep a handle on every camera stream so we can check its tracks are stopped later.
  await page.addInitScript(() => {
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.__streams = [];
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      const stream = await original(constraints);
      window.__streams.push(stream);
      return stream;
    };
  });

  /** On a failed wait, print what the page shows and keep a screenshot. */
  const dumpState = async (label) => {
    const read = (sel) => page.textContent(sel).catch(() => '?');
    console.log(`--- page state (${label}) ---`);
    for (const sel of ['#detection-status', '#detection-error', '#camera-message', '#detail-frames', '#detail-time']) {
      console.log(`  ${sel}: ${(await read(sel))?.trim()}`);
    }
    console.log(`  evidence: ${(await page.$$eval('#detail-evidence li', (els) => els.map((e) => e.textContent))).join(' | ')}`);
    console.log(`  video: ${JSON.stringify(await page.evaluate(() => { const v = document.querySelector('video'); return { w: v.videoWidth, h: v.videoHeight, ready: v.readyState }; }))}`);
    console.log(`  requests sent: ${sent}, console errors: ${consoleErrors.join(' | ') || 'none'}`);
    await page.screenshot({ path: path.join(artifacts, `failure-${label}.png`) });
  };
  const waitOrDump = async (label, fn, arg, timeout) => {
    try {
      await page.waitForFunction(fn, arg, { timeout });
    } catch (error) {
      await dumpState(label);
      throw error;
    }
  };

  await page.goto('http://localhost:5173/');
  await page.waitForFunction(
    () => document.querySelector('#model-status')?.textContent?.includes('ready'),
    null,
    { timeout: 15_000 },
  );
  check(true, `header shows "${await page.textContent('#backend-status')}" / "${await page.textContent('#model-status')}"`);

  const startedAt = Date.now();
  await page.click('#start-button');
  await waitOrDump(
    'status',
    (text) => document.querySelector('#detection-status')?.textContent === text,
    STATUS_TEXT,
    60_000,
  );
  check(true, `status became "${STATUS_TEXT}" ${((Date.now() - startedAt) / 1000).toFixed(1)}s after Start`);

  await waitOrDump('frames', () => Number(document.querySelector('#detail-frames')?.textContent) >= 3, null, 60_000);
  const frames = Number(await page.textContent('#detail-frames'));
  check(frames >= 3, `kept analysing: ${frames} frames, ${sent} requests sent`);
  check(maxOpen === 1, `never more than one request in flight (max ${maxOpen})`);
  console.log(`      last processing time: ${await page.textContent('#detail-time')}`);
  console.log(`      evidence: ${(await page.$$eval('#detail-evidence li', (els) => els.map((e) => e.textContent))).join(' | ')}`);
  await page.screenshot({ path: path.join(artifacts, 'live.png') });

  await page.click('#stop-button');
  const sentAtStop = sent;
  const tracksEnded = await page.evaluate(() =>
    window.__streams.flatMap((s) => s.getTracks()).every((t) => t.readyState === 'ended'),
  );
  check(tracksEnded, 'Stop Camera ended every webcam track');
  check((await page.textContent('#detection-status')) === 'Camera stopped', 'status shows "Camera stopped"');
  await page.waitForTimeout(3000);
  check(sent === sentAtStop, `no frames sent after Stop (${sent - sentAtStop})`);
  check(consoleErrors.length === 0, `no browser console errors${consoleErrors.length ? `: ${consoleErrors.join(' | ')}` : ''}`);
} finally {
  await browser.close();
  await vite.close();
}

console.log(failures.length ? `\n${failures.length} check(s) failed` : '\nAll browser checks passed');
console.log(`Screenshot: ${path.join(artifacts, 'live.png')}`);
process.exit(failures.length ? 1 : 0);
