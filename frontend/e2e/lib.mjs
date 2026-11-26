// Shared helpers for the browser scripts: Vite server, installed Edge/Chrome, fake webcam video.
import { writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import sharp from 'sharp';
import { createServer, preview } from 'vite';

export const E2E_DIR = path.dirname(fileURLToPath(import.meta.url));
export const FRONTEND_ROOT = path.resolve(E2E_DIR, '..');
export const ARTIFACTS = path.join(E2E_DIR, 'artifacts');
export const TEST_IMAGES = path.resolve(FRONTEND_ROOT, '..', 'test-assets', 'images');

/**
 * Dev server, or the production build (`vite preview` of dist/) with E2E_PREVIEW=1. If a dev
 * server is already running on :5173 (e.g. `npm run dev` in another terminal), it is reused and
 * left running.
 */
export async function startVite() {
  if (!process.env.E2E_PREVIEW) {
    try {
      const response = await fetch('http://localhost:5173/', { signal: AbortSignal.timeout(2_000) });
      if (response.ok) {
        console.log('Using the dev server already running on http://localhost:5173');
        return { close: async () => undefined };
      }
    } catch {
      // Not running: start one below.
    }
  }
  if (process.env.E2E_PREVIEW) {
    const server = await preview({ root: FRONTEND_ROOT, logLevel: 'warn', preview: { port: 5173, strictPort: true } });
    return { close: () => new Promise((resolve) => server.httpServer.close(resolve)) };
  }
  const server = await createServer({
    root: FRONTEND_ROOT,
    logLevel: 'warn',
    server: { port: 5173, strictPort: true },
  });
  await server.listen();
  return server;
}

/**
 * Launches the installed Edge (or Chrome with E2E_BROWSER=chrome), headless, with WebGPU allowed.
 * No browser download is needed.
 */
export function launchBrowser(extraArgs = []) {
  return chromium.launch({
    channel: process.env.E2E_BROWSER ?? 'msedge',
    headless: process.env.E2E_HEADED ? false : true,
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', ...extraArgs],
  });
}

/** Chromium flags that replace the webcam with a looping video file (auto-accepting the prompt). */
export function fakeCameraArgs(videoFile) {
  return [
    '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream',
    `--use-file-for-fake-video-capture=${videoFile}`,
  ];
}

/** Writes a 640x480 Y4M video (BT.601 limited range, 4:2:0) of `image`, letterboxed so nothing is cropped. */
export async function makeFakeCamera(image, target, width = 640, height = 480) {
  const frame = await y4mFrame(image, width, height);
  await writeFile(target, Buffer.concat([Buffer.from(`YUV4MPEG2 W${width} H${height} F30:1 Ip A1:1 C420jpeg\n`), frame, frame]));
}

/**
 * A looping fake-camera video made of still segments, e.g. facing the camera, then turned right,
 * then turned left: [{ image, seconds, mirror }]. Low frame rate keeps the file small.
 */
export async function makeFakeCameraSequence(segments, target, fps = 10, width = 640, height = 480) {
  const parts = [Buffer.from(`YUV4MPEG2 W${width} H${height} F${fps}:1 Ip A1:1 C420jpeg\n`)];
  for (const { image, seconds, mirror } of segments) {
    const frame = await y4mFrame(image, width, height, mirror);
    for (let i = 0; i < Math.round(seconds * fps); i++) parts.push(frame);
  }
  await writeFile(target, Buffer.concat(parts));
}

async function y4mFrame(image, width, height, mirror = false) {
  let pipeline = sharp(image).rotate();
  if (mirror) pipeline = pipeline.flop();
  const rgb = await pipeline
    .resize(width, height, { fit: 'contain', background: '#000' })
    .removeAlpha()
    .raw()
    .toBuffer();
  const y = Buffer.alloc(width * height);
  const u = Buffer.alloc((width / 2) * (height / 2));
  const v = Buffer.alloc((width / 2) * (height / 2));
  for (let i = 0, p = 0; i < width * height; i++, p += 3) {
    y[i] = Math.round(16 + (65.481 * rgb[p] + 128.553 * rgb[p + 1] + 24.966 * rgb[p + 2]) / 255);
  }
  for (let row = 0; row < height; row += 2) {
    for (let col = 0; col < width; col += 2) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const p = ((row + dy) * width + col + dx) * 3;
        r += rgb[p] / 1020;
        g += rgb[p + 1] / 1020;
        b += rgb[p + 2] / 1020;
      }
      const c = (row / 2) * (width / 2) + col / 2;
      u[c] = Math.round(128 - 37.797 * r - 74.203 * g + 112 * b);
      v[c] = Math.round(128 + 112 * r - 93.786 * g - 18.214 * b);
    }
  }
  return Buffer.concat([Buffer.from('FRAME\n'), y, u, v]);
}
