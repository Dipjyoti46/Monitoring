import { earCheckZip } from '../ai/evidence/ear-check-export';
import type { EarCheckRecord } from './EarCheckDialog';

const VERDICT = { clear: 'ears clear', 'device-found': 'device found', incomplete: 'incomplete' } as const;

/** Ear checks of this session, with their evidence (kept in this browser only). */
export function EarCheckList({ records, onDiscard }: { records: EarCheckRecord[]; onDiscard: (id: number) => void }) {
  if (records.length === 0) return null;
  const download = async (record: EarCheckRecord) => {
    const { blob, filename } = await earCheckZip(record);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  };
  return (
    <section className="ear-checks" aria-labelledby="ear-checks-heading">
      <h3 id="ear-checks-heading">Ear checks</h3>
      <p className="muted">Kept in this browser only. Nothing is uploaded; discarding deletes it.</p>
      <ul>
        {records.map((r) => (
          <li key={r.id} data-testid="ear-check-record">
            <span className="ear-verdict-pill" data-verdict={r.summary.verdict}>
              {VERDICT[r.summary.verdict]}
            </span>{' '}
            {new Date(r.startedWall).toLocaleTimeString()} · {r.frames.length} frames · {r.captures.length} close-ups{' '}
            <button type="button" onClick={() => void download(r)}>
              Download (.zip)
            </button>{' '}
            <button type="button" onClick={() => onDiscard(r.id)}>
              Discard
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
