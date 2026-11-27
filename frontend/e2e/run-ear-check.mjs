/**
 * Browser test of the ear check pop-up, with a fake webcam that "turns its head": a few seconds
 * facing the camera, then turned right, then turned left (looping).
 *
 *   node e2e/run-ear-check.mjs [front image] [turned-right image] [--expect clear|device-found|incomplete]
 *
 * The turned-left view is the turned-right image mirrored. Checks that the pop-up opens when
 * monitoring starts, walks through the steps, gives a verdict, keeps the evidence (10 s before to
 * 10 s after) and offers it as a zip. Screenshots go to e2e/artifacts/ear-check-*.png.
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { ARTIFACTS, TEST_IMAGES, fakeCameraArgs, launchBrowser, makeFakeCameraSequence, startVite } from './lib.mjs';

const args = process.argv.slice(2);
const expectAt = args.indexOf('--expect');
const expected = expectAt >= 0 ? args.splice(expectAt, 2)[1] : null;
const [front = 'no-accessory.jpg', turned = 'headphones-around-neck.jpg'] = args;
const image = (name) => (path.isAbsolute(name) ? name : path.join(TEST_IMAGES, name));

const failures = [];
const check = (ok, message) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${message}`);
  if (!ok) failures.push(message);
};

const video = path.join(ARTIFACTS, 'fake-camera-ear-check.y4m');
await makeFakeCameraSequence(
  [
    { image: image(front), seconds: 4 },
    { image: image(turned), seconds: 4 },
    { image: image(turned), seconds: 4, mirror: true },
  ],
  video,
);
console.log(`Fake webcam: ${front} (front) → ${turned} (turned right) → mirrored (turned left), looping`);

const vite = await startVite();
const browser = await launchBrowser(fakeCameraArgs(video));
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, acceptDownloads: true });
  const consoleErrors = [];
  page.on('console', (m) => m.type() === 'error' && consoleErrors.push(m.text()));
  page.on('pageerror', (e) => consoleErrors.push(String(e)));
  const requests = [];
  page.on('request', (r) => requests.push({ method: r.method(), url: r.url() }));
  await page.addInitScript(() => localStorage.setItem('proctoring.earCheckOnStart', 'yes'));
  // E2E_HEADPHONE_MODELS=v1v5|v1v3|… picks the headphone model(s), as in run-e2e.mjs.
  if (process.env.E2E_HEADPHONE_MODELS) {
    await page.addInitScript((m) => localStorage.setItem('proctoring.headphoneModels', m), process.env.E2E_HEADPHONE_MODELS);
  }

  await page.goto('http://localhost:5173/');
  await page.locator('.pill', { hasText: 'AI model' }).filter({ hasText: /(\d)\/\1 ready/ }).waitFor({ timeout: 120_000 });
  await page.getByLabel(/I understand and agree/).check();
  await page.getByRole('button', { name: 'Start Camera' }).click();
  // Like a candidate getting ready: the rolling 10 s of evidence fills before monitoring starts.
  await page.waitForTimeout(11_000);
  await page.getByRole('button', { name: 'Start Monitoring' }).click();

  const dialog = page.locator('dialog.ear-dialog');
  await dialog.waitFor({ state: 'visible', timeout: 30_000 });
  check(true, 'ear check pop-up opened when monitoring started');

  // Follow the prompts until a verdict appears.
  const started = Date.now();
  const prompts = [];
  while (Date.now() - started < 90_000) {
    if (await page.locator('[data-testid="ear-verdict"]').count()) break;
    const text = await page.locator('[data-testid="ear-prompt"]').textContent().catch(() => null);
    if (text && prompts.at(-1) !== text.replace(/\(\d+° of/, '(…° of')) prompts.push(text.replace(/\(\d+° of/, '(…° of'));
    await page.waitForTimeout(300);
  }
  console.log(`      prompts seen: ${prompts.join(' → ')}`);
  const verdictEl = page.locator('[data-testid="ear-verdict"]');
  check((await verdictEl.count()) === 1, `verdict after ${((Date.now() - started) / 1000).toFixed(0)} s`);
  const verdict = await verdictEl.getAttribute('data-verdict');
  const shots = await page.$$eval('.ear-shot figcaption', (els) => els.map((e) => e.textContent));
  console.log(`      verdict: ${verdict} — ${await verdictEl.textContent()}`);
  console.log(`      views: ${shots.join(' | ')}`);
  if (expected) check(verdict === expected, `verdict "${verdict}" (expected "${expected}")`);
  await page.screenshot({ path: path.join(ARTIFACTS, 'ear-check-result.png') });

  // Evidence: the pop-up keeps 10 s more, then reports what it kept.
  await page.locator('[data-testid="ear-saved"]').waitFor({ timeout: 20_000 });
  const saved = await page.locator('[data-testid="ear-saved"]').textContent();
  console.log(`      ${saved}`);
  const frames = Number(saved.match(/(\d+) camera frames/)?.[1] ?? 0);
  // 2 frames/s from 10 s before to 10 s after a check of several seconds: well over 40.
  check(frames >= 40, `evidence frames kept: ${frames}`);
  await page.getByRole('button', { name: 'Close' }).click();
  await dialog.waitFor({ state: 'hidden' });

  const tile = await page.locator('[data-testid="ear-check"] .tile-value').textContent();
  check(tile !== 'not done', `panel tile "Ear check": ${tile}`);
  const record = page.locator('[data-testid="ear-check-record"]').first();
  check(await record.isVisible(), `listed under "Ear checks": ${(await record.textContent()).replace(/\s+/g, ' ').trim()}`);

  const [download] = await Promise.all([page.waitForEvent('download'), record.getByRole('button', { name: 'Download (.zip)' }).click()]);
  const zipPath = path.join(ARTIFACTS, download.suggestedFilename());
  await download.saveAs(zipPath);
  const zip = await readFile(zipPath);
  const entries = zip.readUInt16LE(zip.length - 22 + 10);
  check(zip.readUInt32LE(zip.length - 22) === 0x06054b50 && entries > frames, `zip ${download.suggestedFilename()}: ${entries} files (${(zip.length / 1e6).toFixed(1)} MB)`);
  console.log(`      saved to ${zipPath}`);
  // result.json is the last stored entry: read it through its local header.
  let at = zip.readUInt32LE(zip.length - 22 + 16);
  let result = null;
  for (let i = 0; i < entries; i++) {
    const nameLength = zip.readUInt16LE(at + 28);
    if (zip.toString('utf8', at + 46, at + 46 + nameLength) === 'result.json') {
      const local = zip.readUInt32LE(at + 42);
      const size = zip.readUInt32LE(at + 20);
      const start = local + 30 + zip.readUInt16LE(local + 26);
      result = JSON.parse(zip.toString('utf8', start, start + size));
    }
    at += 46 + nameLength;
  }
  const phases = { before: 0, during: 0, after: 0 };
  for (const f of result?.frames ?? []) phases[f.phase]++;
  console.log(`      zip frames: ${phases.before} before, ${phases.during} during, ${phases.after} after (2 per second)`);
  check(phases.before >= 18 && phases.after >= 18, 'zip holds about 10 s before and 10 s after the check');

  const uploads = requests.filter((r) => r.method !== 'GET');
  const thirdParty = requests.filter((r) => !r.url.startsWith('http://localhost:5173') && !r.url.startsWith('blob:') && !r.url.startsWith('data:'));
  check(uploads.length === 0, `no uploads: ${uploads.length} non-GET requests`);
  check(thirdParty.length === 0, `no third-party requests${thirdParty.length ? `: ${thirdParty[0].url}` : ''}`);
  check(consoleErrors.length === 0, `no console errors${consoleErrors.length ? `: ${consoleErrors.join(' | ')}` : ''}`);
} catch (error) {
  console.error(error);
  failures.push(String(error));
} finally {
  await browser.close();
  await vite.close();
}
console.log(failures.length ? `\n${failures.length} check(s) failed` : '\nAll ear check checks passed');
process.exit(failures.length ? 1 : 0);
