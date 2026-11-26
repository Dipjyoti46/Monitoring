import { useEffect, useState } from 'react';
import { fetchHealth, type HealthResponse } from '../services/api';

export type BackendStatus = 'connecting' | 'online' | 'degraded' | 'offline';

/** Polls GET /api/health. "degraded" = server up, database down. */
export function useBackendHealth(pollMs = 5_000): { status: BackendStatus; health: HealthResponse | null } {
  const [status, setStatus] = useState<BackendStatus>('connecting');
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const result = await fetchHealth();
        if (cancelled) return;
        setHealth(result);
        setStatus(result.status === 'ok' ? 'online' : 'degraded');
      } catch {
        if (cancelled) return;
        setHealth(null);
        setStatus('offline');
      }
      if (!cancelled) timer = setTimeout(poll, pollMs);
    };
    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [pollMs]);

  return { status, health };
}
