export type PillTone = 'ok' | 'pending' | 'error' | 'neutral';

export function StatusPill({ label, value, tone }: { label: string; value: string; tone: PillTone }) {
  return (
    <span className="pill" data-tone={tone} aria-label={`${label}: ${value}`}>
      <span className="pill-label">{label}</span> {value}
    </span>
  );
}
