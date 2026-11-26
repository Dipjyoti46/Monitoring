import type { EarCheckRecord } from '../../components/EarCheckDialog';
import { createZip, type ZipEntry } from '../../utils/zip';

const seconds = (ms: number) => `${ms >= 0 ? '+' : '-'}${(Math.abs(ms) / 1000).toFixed(1)}s`;

/** One ear check as a zip: camera frames (before/during/after), ear close-ups and result.json. */
export async function earCheckZip(record: EarCheckRecord): Promise<{ blob: Blob; filename: string }> {
  const wall = (at: number) => new Date(record.startedWall + (at - record.startedAt));
  const entries: ZipEntry[] = [];
  const frames = [];
  for (const [i, f] of record.frames.entries()) {
    const phase = f.at < record.startedAt ? 'before' : f.at <= record.endedAt ? 'during' : 'after';
    const name = `frames/${String(i + 1).padStart(3, '0')}-${phase}-${seconds(f.at - record.startedAt)}.jpg`;
    entries.push({ name, data: new Uint8Array(await f.image.arrayBuffer()), date: new Date(f.wallTime) });
    frames.push({ file: name, phase, offsetSeconds: Number(((f.at - record.startedAt) / 1000).toFixed(2)) });
  }
  const captures = [];
  for (const [i, c] of record.captures.entries()) {
    const name = `ears/${String(i + 1).padStart(2, '0')}-${c.kind}-${c.score === null ? 'nothing' : c.score.toFixed(2)}.jpg`;
    entries.push({ name, data: new Uint8Array(await c.image.arrayBuffer()), date: wall(c.at) });
    captures.push({
      file: name,
      view: c.kind,
      offsetSeconds: Number(((c.at - record.startedAt) / 1000).toFixed(2)),
      score: c.score,
      foundIn: c.foundIn,
      regionInFrame: c.region,
      boxesInImage: c.boxes,
    });
  }
  const result = {
    verdict: record.summary.verdict,
    views: record.summary.views,
    startedAt: new Date(record.startedWall).toISOString(),
    endedAt: wall(record.endedAt).toISOString(),
    models: record.models,
    scoreThreshold: 0.35,
    note: 'Observations for a human reviewer, not a verdict. Left/right are the candidate’s own. "not-seen" = that ear was never turned towards the camera.',
    captures,
    frames,
  };
  entries.push({ name: 'result.json', data: new TextEncoder().encode(JSON.stringify(result, null, 2)) });
  const stamp = new Date(record.startedWall).toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '-');
  return { blob: createZip(entries), filename: `ear-check-${stamp}.zip` };
}
