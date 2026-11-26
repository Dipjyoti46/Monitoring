import { defineConfig } from 'drizzle-kit';

// `npm run db:generate` compares src/database/schema.ts with drizzle/ and writes a new SQL migration.
export default defineConfig({
  dialect: 'postgresql',
  schema: './src/database/schema.ts',
  out: './drizzle',
});
