# Backend: NestJS API

This is the server side of the proctoring system. It will store **monitoring sessions** and
**structured events**, such as "second person detected, 4.2 s, score 0.81", for human review.
**No video, image or AI inference ever reaches the backend.** All analysis runs in the
candidate's browser (see [../frontend](../frontend/README.md)).

**Status:** the foundation is in place, but the session, event and report APIs are not built yet
(roadmap phases 5–6). What exists:
- configuration, validated at startup;
- the database (PostgreSQL, or the embedded PGlite for development), with the full schema and
  migrations;
- `GET /api/health`;
- one JSON format for every error;
- CORS for the frontend's origin;
- tests against an in-memory database.

## Run

```bash
npm ci
cp .env.example .env      # then set DATABASE_URL (below)
npm run start:dev         # http://localhost:3000/api, restarts on changes
```

For a quick development database with no PostgreSQL server, set
`DATABASE_URL=pglite://.pglite`. PGlite is real PostgreSQL compiled to WebAssembly, and stores its
data in `backend/.pglite/`. It is not for production.

For PostgreSQL, create the database first (for example `createdb proctoring`), then set
`DATABASE_URL=postgres://USER:PASSWORD@localhost:5432/proctoring`.

Pending migrations run at startup, unless `DB_MIGRATE_ON_STARTUP=false`.

The frontend's dev server forwards `/api` to `http://localhost:3000`, so CORS only matters when the
frontend is served from another origin.

## Configuration (`.env`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | 3000 | HTTP port |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | Origins allowed by CORS; comma-separate several. Bare origins only (no path) |
| `DATABASE_URL` | none (required) | `postgres://…`, `postgresql://…`, `pglite://<folder>` or `pglite://memory` |
| `DB_MIGRATE_ON_STARTUP` | `true` | Apply pending migrations from `drizzle/` at startup |
| `DB_POOL_SIZE` | 10 | Max PostgreSQL connections (1–100) |

Real environment variables take precedence over `.env`. `src/config/app.config.ts` validates
everything and reports every problem at once, so a bad `.env` is fixed in one pass. Passwords are
hidden in the logs.

## API

All routes are under `/api`.

| Route | Response |
| --- | --- |
| `GET /api/health` | `200 { status: 'ok', database: { status: 'up', driver }, uptimeSeconds }`, or `503` with `status: 'degraded'` when the database does not answer within 2 s |

Every error has the same shape: `{ success: false, error: { code, message } }`. For 5xx errors the
message is generic; stack traces and SQL go only to the server log.

## Database

The schema is in `src/database/schema.ts` (Drizzle ORM), and its migrations are in `drizzle/`.

| Table | Holds |
| --- | --- |
| `users` | Name, email, role (`admin`, `reviewer`, `candidate`) |
| `candidates` | A user who takes exams, with an external candidate reference |
| `monitoring_sessions` | One exam, interview or assessment: status (`created` … `completed`), start and end |
| `monitoring_events` | What the browser observed: event type (free text, for example `PHONE_IN_HAND`), start, end, duration, model score (null when there is none, never invented), evidence quality, **review status** (`pending` / `confirmed` / `dismissed`), JSON metadata |
| `model_configurations` | Which model name, version and format produced events, with its settings |

Events are **never verdicts**: a reviewer confirms or dismisses each one. Raw webcam footage is
never stored.

To change the schema:
1. Edit `schema.ts`.
2. Run `npm run db:generate` to write a migration to `drizzle/`. Commit it.
3. Restart the server to apply it, or run `npm run db:migrate`.

## Source layout

```
src/
├── main.ts                     starts the server (enables shutdown hooks so the pool closes cleanly)
├── app.module.ts               config (global), database, health; the global error filter
├── app.setup.ts                /api prefix and CORS, shared with the tests
├── config/app.config.ts        reads and validates the environment
├── database/
│   ├── database.ts             PostgreSQL pool or PGlite, behind one interface (db, ping, migrate, close)
│   ├── database.module.ts      provides the database; migrates at startup
│   ├── schema.ts               the tables (above)
│   └── migrate.cli.ts          `npm run db:migrate` without starting the server
├── health/                     GET /api/health
└── common/filters/             the JSON error format
drizzle/                        SQL migrations (generated, committed)
test/app.e2e-spec.ts            end-to-end tests
```

## Scripts

| Command | Does |
| --- | --- |
| `npm run start:dev` | Development server with restart on changes |
| `npm run build` / `npm run start:prod` | Compile to `dist/`, then run it. The frontend's browser test also starts `dist/` |
| `npm test` | Vitest: config validation, plus the app against an in-memory PGlite database |
| `npm run typecheck` | TypeScript check |
| `npm run db:generate` | New migration from `schema.ts` |
| `npm run db:migrate` | Apply migrations only |
| `npm run format` | Prettier |

## Tests

`npm test` needs no database server. The tests check:
- configuration validation (`src/config/app.config.spec.ts`);
- the app on an **in-memory** PostgreSQL (`test/app.e2e-spec.ts`):
  - health;
  - the migrations are applied;
  - a session and a structured event can be stored (no media);
  - CORS allows only the configured origin;
  - unknown routes return the JSON error format.

## Next (roadmap)

- **Phase 5:** the browser's event engine turns per-frame observations into events (for example
  "a phone visible for more than 3 s").
- **Phase 6:**
  - REST endpoints for sessions and events, and a WebSocket for live updates;
  - reviewer accounts, a dashboard and reports;
  - the reviewer workflow that sets `review_status`.
