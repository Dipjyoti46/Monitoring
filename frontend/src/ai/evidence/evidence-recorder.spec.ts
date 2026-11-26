import { describe, expect, it } from 'vitest';
import { pruneFrames, type EvidenceFrame } from './evidence-recorder';

const frames = (...ats: number[]): EvidenceFrame[] => ats.map((at) => ({ at, wallTime: at, image: new Blob() }));

describe('pruneFrames', () => {
  it('keeps only the last 10 s while rolling', () => {
    expect(pruneFrames(frames(0, 5_000, 15_000, 20_000), 20_000, 10_000, null).map((f) => f.at)).toEqual([15_000, 20_000]);
  });

  it('keeps everything from the hold point while an ear check needs it', () => {
    // Check started at 20 s: frames from 10 s on are kept, even 30 s later.
    expect(pruneFrames(frames(5_000, 10_000, 25_000, 50_000), 50_000, 10_000, 10_000).map((f) => f.at)).toEqual([
      10_000, 25_000, 50_000,
    ]);
  });
});
