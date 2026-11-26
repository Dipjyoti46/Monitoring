// Per-browser UI conveniences only (selected model variant, intervals, toggles). Storage can be
// blocked (private windows, policies), so every access is guarded and defaults always work.
const PREFIX = 'proctoring.';

export function loadPreference<T extends string>(key: string, fallback: T): T {
  try {
    return (localStorage.getItem(PREFIX + key) as T | null) ?? fallback;
  } catch {
    return fallback;
  }
}

export function savePreference(key: string, value: string): void {
  try {
    localStorage.setItem(PREFIX + key, value);
  } catch {
    // Not persisted; the setting still applies for this page.
  }
}

/** Object preferences (merged over the fallback so new keys get defaults). */
export function loadJsonPreference<T extends object>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(PREFIX + key);
    return raw ? { ...fallback, ...(JSON.parse(raw) as Partial<T>) } : fallback;
  } catch {
    return fallback;
  }
}

export function saveJsonPreference(key: string, value: object): void {
  savePreference(key, JSON.stringify(value));
}
