/**
 * Measures power, speed and memory of a detection pipeline on this laptop, for comparing
 * versions. Windows only (Intel RAPL "Energy Meter" counters + nvidia-smi).
 *
 *   node e2e/run-power.mjs idle [seconds]
 *       Baseline: nothing running.
 *   node e2e/run-power.mjs v2 [seconds] [image]
 *       This app (all models, fake webcam). E2E_PROVIDER=wasm E2E_MEDIAPIPE_DELEGATE=CPU for the
 *       CPU-only path; E2E_MODULES='{"hand":false,"pose":false}' to switch modules off.
 *   node e2e/run-power.mjs v1 <backend url> [seconds]
 *       Version 1 (Florence-2 on the NestJS backend, branch V1): sends the test photos as 640x480
 *       JPEG frames to POST /api/detection/analyze, one at a time like its frontend did.
 *
 * Power is sampled once a second during the window: CPU package (cores + Intel graphics) from
 * RAPL, and the NVIDIA GPU from nvidia-smi. The screen, Wi-Fi and the rest of the laptop are not
 * included. Results go to e2e/artifacts/power-<label>.json.
 */
import { spawn, execFileSync } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { ARTIFACTS, TEST_IMAGES, fakeCameraArgs, launchBrowser, makeFakeCamera, startVite } from './lib.mjs';

const [mode = 'idle', ...rest] = process.argv.slice(2);
const label = process.env.POWER_LABEL ?? mode;
const PHOTOS = ['headphones-on-ears.jpg', 'headphones-around-neck.jpg', 'wired-earphones-frontal.jpg', 'wired-earphones-side.jpg', 'no-accessory.jpg'];

const median = (a) => {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor((s.length - 1) / 2)];
};
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const round = (v, d = 1) => (v === null || v === undefined ? null : Number(v.toFixed(d)));

/** Samples power for `seconds`: resolves with averages once the window is over. */
function samplePower(seconds) {
  const counters = [
    '\\Energy Meter(RAPL_Package0_PKG)\\Power',
    '\\Energy Meter(RAPL_Package0_PP0)\\Power',
    '\\Processor(_Total)\\% Processor Time',
  ];
  const ps = spawn('powershell.exe', [
    '-NoProfile',
    '-Command',
    `Get-Counter -Counter '${counters.join("','")}' -SampleInterval 1 -MaxSamples ${seconds} | ForEach-Object { ($_.CounterSamples | ForEach-Object { $_.CookedValue }) -join ',' }`,
  ]);
  const gpu = spawn('nvidia-smi', ['--query-gpu=power.draw,utilization.gpu', '--format=csv,noheader,nounits', '-lms', '1000']);
  let psOut = '';
  let gpuOut = '';
  ps.stdout.on('data', (d) => (psOut += d));
  gpu.stdout.on('data', (d) => (gpuOut += d));
  return new Promise((resolve) => {
    ps.on('close', () => {
      gpu.kill();
      const rows = psOut.trim().split(/\r?\n/).map((l) => l.split(',').map(Number)).filter((r) => r.length === 3);
      const gpuRows = gpuOut.trim().split(/\r?\n/).map((l) => l.split(',').map((v) => Number(v.trim()))).filter((r) => r.length === 2 && !r.some(Number.isNaN));
      resolve({
        seconds: rows.length,
        cpuPackageW: round(mean(rows.map((r) => r[0] / 1000)), 2),
        cpuCoresW: round(mean(rows.map((r) => r[1] / 1000)), 2),
        cpuUtilisationPct: round(mean(rows.map((r) => r[2])), 1),
        nvidiaW: round(mean(gpuRows.map((r) => r[0])), 2),
        nvidiaUtilisationPct: round(mean(gpuRows.map((r) => r[1])), 1),
      });
    });
  });
}

/** Working set (MB) of a process and all its descendants. */
function memoryOfTree(rootPid) {
  const out = execFileSync('powershell.exe', [
    '-NoProfile',
    '-Command',
    `$all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, WorkingSetSize; $ids = @(${rootPid}); $i = 0; while ($i -lt $ids.Count) { $ids += @($all | Where-Object { $_.ParentProcessId -eq $ids[$i] } | ForEach-Object { $_.ProcessId }); $i++ }; [math]::Round((($all | Where-Object { $ids -contains $_.ProcessId } | Measure-Object WorkingSetSize -Sum).Sum) / 1MB)`,
  ]);
  return Number(String(out).trim());
}

/** The test browser's root process: the only Edge/Chrome started with a debugging pipe. */
function automatedBrowserPid() {
  const out = execFileSync('powershell.exe', [
    '-NoProfile',
    '-Command',
    `(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(msedge|chrome)\\.exe$' -and $_.CommandLine -like '*--remote-debugging-pipe*' } | Select-Object -First 1).ProcessId`,
  ]);
  return Number(String(out).trim());
}

function pidListeningOn(port) {
  const out = execFileSync('powershell.exe', [
    '-NoProfile',
    '-Command',
    `(Get-NetTCPConnection -State Listen -LocalPort ${port} | Select-Object -First 1).OwningProcess`,
  ]);
  return Number(String(out).trim());
}

async function measureIdle(seconds) {
  return { power: await samplePower(seconds) };
}

/** Version 1: Florence-2 behind HTTP. */
async function measureV1(baseUrl, seconds) {
  const status = await (await fetch(`${baseUrl}/api/model/status`)).json();
  if (status.state !== 'ready') throw new Error(`v1 model not ready: ${JSON.stringify(status)}`);
  // The same 640x480 frames the fake webcam gives version 2 (letterboxed, JPEG like an upload).
  const frames = await Promise.all(
    PHOTOS.map(async (name) => ({
      name,
      jpeg: await sharp(path.join(TEST_IMAGES, name)).rotate().resize(640, 480, { fit: 'contain', background: '#000' }).jpeg({ quality: 90 }).toBuffer(),
    })),
  );
  const analyse = async (frame) => {
    const form = new FormData();
    form.append('image', new Blob([frame.jpeg], { type: 'image/jpeg' }), frame.name);
    const started = performance.now();
    const response = await fetch(`${baseUrl}/api/detection/analyze`, { method: 'POST', body: form });
    const body = await response.json();
    if (!body.success) throw new Error(`${frame.name}: ${JSON.stringify(body.error)}`);
    return { photo: frame.name, status: body.status, serverMs: body.processingTimeMs, wallMs: Math.round(performance.now() - started) };
  };
  for (const frame of frames) await analyse(frame); // warm-up
  const results = [];
  const power = samplePower(seconds);
  const end = performance.now() + seconds * 1000;
  for (let i = 0; performance.now() < end; i++) results.push(await analyse(frames[i % frames.length]));
  const perPhoto = Object.fromEntries(
    PHOTOS.map((name) => {
      const r = results.filter((x) => x.photo === name);
      return [name, { runs: r.length, answers: [...new Set(r.map((x) => x.status))], medianMs: median(r.map((x) => x.serverMs)) }];
    }),
  );
  return {
    device: status.device,
    dtype: status.dtype,
    modelLoadMs: status.loadTimeMs,
    power: await power,
    results: results.length,
    resultsPerSecond: round(results.length / seconds, 2),
    medianServerMs: median(results.map((r) => r.serverMs)),
    perPhoto,
    memoryMB: memoryOfTree(pidListeningOn(new URL(baseUrl).port)),
  };
}

/** Version 2: this app in the browser. */
async function measureV2(seconds, image) {
  const video = path.join(ARTIFACTS, 'fake-camera.y4m');
  await makeFakeCamera(path.join(TEST_IMAGES, image), video);
  const vite = await startVite();
  const browser = await launchBrowser(fakeCameraArgs(video));
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
    for (const [key, env] of [['executionProvider', 'E2E_PROVIDER'], ['mediapipeDelegate', 'E2E_MEDIAPIPE_DELEGATE'], ['modules', 'E2E_MODULES']]) {
      if (process.env[env]) await page.addInitScript(([k, v]) => localStorage.setItem(`proctoring.${k}`, v), [key, process.env[env]]);
    }
    const loadStarted = Date.now();
    await page.goto('http://localhost:5173/');
    await page.locator('.pill', { hasText: 'AI model' }).filter({ hasText: /(\d)\/\1 ready/ }).waitFor({ timeout: 120_000 });
    const modelLoadMs = Date.now() - loadStarted;
    const modelPill = (await page.locator('.pill', { hasText: 'AI model' }).innerText()).replace(/\s+/g, ' ');
    const adapter = await page.evaluate(async () => {
      const a = await navigator.gpu?.requestAdapter();
      return a ? `${a.info.vendor} ${a.info.architecture}`.trim() : 'no WebGPU adapter';
    });
    await page.getByLabel(/I understand and agree/).check();
    await page.getByRole('button', { name: 'Start Camera' }).click();
    await page.getByRole('button', { name: 'Start Monitoring' }).click();
    await page.waitForTimeout(10_000); // warm-up
    const frames = () =>
      page.$$eval('[data-testid="performance"] tbody tr', (rows) => Object.fromEntries(rows.map((r) => [r.dataset.task, Number(r.dataset.frames)])));
    const before = await frames();
    const power = await samplePower(seconds);
    const after = await frames();
    const perf = await page.$$eval('[data-testid="performance"] tbody tr', (rows) =>
      rows.map((r) => Array.from(r.querySelectorAll('td'), (td) => td.textContent?.trim())),
    );
    const tiles = await page.$$eval('.tile', (ts) => ts.map((t) => `${t.querySelector('.tile-label')?.textContent}: ${t.querySelector('.tile-value')?.textContent}`));
    return {
      image,
      modelPill,
      webgpuAdapter: adapter,
      modelLoadMs,
      power,
      resultsPerSecond: Object.fromEntries(Object.keys(after).map((k) => [k, round((after[k] - (before[k] ?? 0)) / seconds, 2)])),
      perf,
      tiles,
      memoryMB: memoryOfTree(automatedBrowserPid()),
    };
  } finally {
    await browser.close();
    await vite.close();
  }
}

let report;
if (mode === 'idle') report = await measureIdle(Number(rest[0] ?? 60));
else if (mode === 'v1') report = await measureV1(rest[0], Number(rest[1] ?? 60));
else if (mode === 'v2') report = await measureV2(Number(rest[0] ?? 60), rest[1] ?? 'headphones-on-ears.jpg');
else throw new Error(`Unknown mode ${mode}`);

report = { label, mode, measuredAt: new Date().toISOString(), ...report };
await mkdir(ARTIFACTS, { recursive: true });
await writeFile(path.join(ARTIFACTS, `power-${label}.json`), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
