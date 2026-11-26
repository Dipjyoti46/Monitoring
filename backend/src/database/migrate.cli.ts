/**
 * Applies pending migrations without starting the server: `npm run db:migrate`.
 * Reads DATABASE_URL from the environment or backend/.env.
 */
import path from 'node:path';
import { BACKEND_ROOT, parseAppConfig, redactDatabaseUrl } from '../config/app.config.js';
import { createDatabase } from './database.js';

try {
  process.loadEnvFile(path.join(BACKEND_ROOT, '.env'));
} catch {
  // No .env file: rely on the real environment.
}

const config = parseAppConfig(process.env);
const handle = createDatabase(config.database);
try {
  await handle.migrate();
  console.log(`Migrations applied to ${redactDatabaseUrl(config.database.url)}`);
} finally {
  await handle.close();
}
