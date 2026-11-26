import path from 'node:path';
import { registerAs, type ConfigType } from '@nestjs/config';

/** The backend package root (works from both `src/config` and `dist/config`). */
export const BACKEND_ROOT = path.resolve(import.meta.dirname, '..', '..');

export interface DatabaseConfig {
  /**
   * `postgres://user:pass@host:5432/db` for PostgreSQL, or `pglite://<dir>` / `pglite://memory`
   * for the embedded PGlite engine (development and tests only).
   */
  url: string;
  /** Apply pending migrations when the server starts. */
  migrateOnStartup: boolean;
  /** Max connections in the PostgreSQL pool. */
  poolSize: number;
}

export interface AppConfig {
  port: number;
  /** Browser origins allowed by CORS. */
  frontendOrigins: string[];
  database: DatabaseConfig;
}

type Env = Record<string, string | undefined>;

export class ConfigValidationError extends Error {
  constructor(public readonly problems: string[]) {
    super(`Invalid configuration:\n  - ${problems.join('\n  - ')}`);
    this.name = 'ConfigValidationError';
  }
}

/**
 * Parses and validates environment variables into a typed config object.
 * Collects every problem before throwing so a bad `.env` is fixed in one pass.
 */
export function parseAppConfig(env: Env): AppConfig {
  const problems: string[] = [];

  const str = (key: string, fallback: string): string => env[key]?.trim() || fallback;

  const int = (key: string, fallback: number, min: number, max: number): number => {
    const raw = env[key]?.trim();
    if (!raw) return fallback;
    const value = Number(raw);
    if (!Number.isInteger(value) || value < min || value > max) {
      problems.push(`${key} must be an integer between ${min} and ${max} (got "${raw}")`);
      return fallback;
    }
    return value;
  };

  const bool = (key: string, fallback: boolean): boolean => {
    const raw = env[key]?.trim().toLowerCase();
    if (!raw) return fallback;
    if (['true', '1', 'yes', 'on'].includes(raw)) return true;
    if (['false', '0', 'no', 'off'].includes(raw)) return false;
    problems.push(`${key} must be true or false (got "${raw}")`);
    return fallback;
  };

  const frontendOrigins = str('FRONTEND_ORIGIN', 'http://localhost:5173')
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);
  for (const origin of frontendOrigins) {
    try {
      if (new URL(origin).origin !== origin) {
        problems.push(
          `FRONTEND_ORIGIN entries must be bare origins like http://localhost:5173 (got "${origin}")`,
        );
      }
    } catch {
      problems.push(`FRONTEND_ORIGIN contains an invalid URL: "${origin}"`);
    }
  }

  const databaseUrl = env.DATABASE_URL?.trim() ?? '';
  if (!databaseUrl) {
    problems.push(
      'DATABASE_URL is required, e.g. postgres://user:password@localhost:5432/proctoring ' +
        '(or pglite://.pglite for an embedded development database)',
    );
  } else if (!/^(postgres|postgresql|pglite):\/\//.test(databaseUrl)) {
    problems.push('DATABASE_URL must start with postgres://, postgresql:// or pglite://');
  }

  const config: AppConfig = {
    port: int('PORT', 3000, 1, 65535),
    frontendOrigins,
    database: {
      url: databaseUrl,
      migrateOnStartup: bool('DB_MIGRATE_ON_STARTUP', true),
      poolSize: int('DB_POOL_SIZE', 10, 1, 100),
    },
  };

  if (problems.length > 0) throw new ConfigValidationError(problems);
  return config;
}

/** Hides the password in a database URL, for logs. */
export function redactDatabaseUrl(url: string): string {
  return url.replace(/(\/\/[^:/@]+:)[^@]*@/, '$1***@');
}

/** Namespaced, typed config. Inject with `@Inject(appConfig.KEY) config: AppConfigType`. */
export const appConfig = registerAs('app', () => parseAppConfig(process.env));
export type AppConfigType = ConfigType<typeof appConfig>;
