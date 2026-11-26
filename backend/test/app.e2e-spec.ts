import type { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import { sql } from 'drizzle-orm';
import request from 'supertest';
import type { App } from 'supertest/types.js';
import { AppModule } from '../src/app.module.js';
import { configureApp } from '../src/app.setup.js';
import { DATABASE } from '../src/database/database.module.js';
import type { DatabaseHandle } from '../src/database/database.js';
import { candidates, monitoringEvents, monitoringSessions, users } from '../src/database/schema.js';

// Runs the real app against an in-memory PostgreSQL (PGlite), migrations included.
describe('Backend (e2e, in-memory PostgreSQL)', () => {
  let app: INestApplication<App>;
  let database: DatabaseHandle;

  beforeAll(async () => {
    // Real env vars override .env, so these tests never touch a developer database.
    process.env.DATABASE_URL = 'pglite://memory';
    process.env.DB_MIGRATE_ON_STARTUP = 'true';
    process.env.FRONTEND_ORIGIN = 'http://localhost:5173';
    const moduleRef = await Test.createTestingModule({ imports: [AppModule] }).compile();
    app = moduleRef.createNestApplication();
    configureApp(app);
    await app.init();
    database = app.get(DATABASE);
  });

  afterAll(async () => {
    await app.close();
  });

  it('GET /api/health reports the database', async () => {
    const res = await request(app.getHttpServer()).get('/api/health').expect(200);
    expect(res.body).toMatchObject({
      status: 'ok',
      database: { status: 'up', driver: 'pglite' },
    });
  });

  it('applied the schema migrations', async () => {
    const result = await database.db.execute(
      sql`select table_name from information_schema.tables where table_schema = 'public' order by table_name`,
    );
    const tables = result.rows.map((r) => (r as { table_name: string }).table_name);
    expect(tables).toEqual(
      expect.arrayContaining([
        'candidates',
        'model_configurations',
        'monitoring_events',
        'monitoring_sessions',
        'users',
      ]),
    );
  });

  it('stores a session and a structured event (no media)', async () => {
    const { db } = database;
    const [user] = await db
      .insert(users)
      .values({ name: 'Test Candidate', email: 'candidate@example.com' })
      .returning();
    const [candidate] = await db
      .insert(candidates)
      .values({ userId: user.id, candidateReference: 'CAND-001' })
      .returning();
    const [session] = await db
      .insert(monitoringSessions)
      .values({ candidateId: candidate.id, sessionType: 'exam' })
      .returning();
    const [event] = await db
      .insert(monitoringEvents)
      .values({
        sessionId: session.id,
        eventType: 'PHONE_DETECTED',
        startedAt: new Date('2026-11-23T10:00:00Z'),
        confidence: 0.81,
        evidenceQuality: 'medium',
        metadata: { box: [10, 20, 30, 40], model: 'general-detection-v1' },
      })
      .returning();

    expect(session.status).toBe('created');
    expect(event).toMatchObject({ reviewStatus: 'pending', eventType: 'PHONE_DETECTED' });
    expect(event.metadata).toEqual({ box: [10, 20, 30, 40], model: 'general-detection-v1' });
  });

  it('allows CORS only for the configured frontend origin', async () => {
    const allowed = await request(app.getHttpServer())
      .get('/api/health')
      .set('Origin', 'http://localhost:5173');
    expect(allowed.headers['access-control-allow-origin']).toBe('http://localhost:5173');
    const other = await request(app.getHttpServer())
      .get('/api/health')
      .set('Origin', 'http://evil.example');
    expect(other.headers['access-control-allow-origin']).toBeUndefined();
  });

  it('formats unknown routes as JSON errors', async () => {
    const res = await request(app.getHttpServer()).get('/api/nope').expect(404);
    expect(res.body).toEqual({
      success: false,
      error: { code: 'NOT_FOUND', message: expect.any(String) },
    });
  });
});
