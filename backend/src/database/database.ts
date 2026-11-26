import path from 'node:path';
import { PGlite } from '@electric-sql/pglite';
import { sql } from 'drizzle-orm';
import { drizzle as drizzleNodePg } from 'drizzle-orm/node-postgres';
import { migrate as migrateNodePg } from 'drizzle-orm/node-postgres/migrator';
import { drizzle as drizzlePglite } from 'drizzle-orm/pglite';
import { migrate as migratePglite } from 'drizzle-orm/pglite/migrator';
import type { NodePgDatabase } from 'drizzle-orm/node-postgres';
import pg from 'pg';
import { BACKEND_ROOT, type DatabaseConfig } from '../config/app.config.js';
import * as schema from './schema.js';

export const MIGRATIONS_FOLDER = path.join(BACKEND_ROOT, 'drizzle');

/**
 * The query API is identical for both drivers; the node-postgres type is used throughout so
 * services are written once.
 */
export type Database = NodePgDatabase<typeof schema>;

export interface DatabaseHandle {
  readonly db: Database;
  readonly driver: 'postgres' | 'pglite';
  /** Round-trip check used by the health endpoint. */
  ping(): Promise<void>;
  /** Applies pending migrations from drizzle/. */
  migrate(): Promise<void>;
  close(): Promise<void>;
}

/**
 * `postgres://…` → PostgreSQL connection pool.
 * `pglite://memory` → in-memory PGlite; `pglite://<dir>` → PGlite persisted in <dir> (relative
 * to the backend folder). PGlite is real PostgreSQL compiled to WebAssembly, for development and
 * tests only.
 */
export function createDatabase(config: DatabaseConfig): DatabaseHandle {
  if (config.url.startsWith('pglite://')) {
    const location = config.url.slice('pglite://'.length);
    const client =
      location === '' || location === 'memory'
        ? new PGlite()
        : new PGlite(path.resolve(BACKEND_ROOT, location));
    const db = drizzlePglite(client, { schema }) as unknown as Database;
    return {
      db,
      driver: 'pglite',
      ping: async () => {
        await db.execute(sql`select 1`);
      },
      migrate: () => migratePglite(db as never, { migrationsFolder: MIGRATIONS_FOLDER }),
      close: () => client.close(),
    };
  }

  const pool = new pg.Pool({ connectionString: config.url, max: config.poolSize });
  const db = drizzleNodePg(pool, { schema });
  return {
    db,
    driver: 'postgres',
    ping: async () => {
      await db.execute(sql`select 1`);
    },
    migrate: () => migrateNodePg(db, { migrationsFolder: MIGRATIONS_FOLDER }),
    close: () => pool.end(),
  };
}
