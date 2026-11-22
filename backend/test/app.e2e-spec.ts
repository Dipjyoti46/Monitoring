import type { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import type { App } from 'supertest/types.js';
import { AppModule } from '../src/app.module.js';
import { configureApp } from '../src/app.setup.js';

// HTTP-level tests. The model is not loaded (MODEL_LOAD_ON_STARTUP=false), so this runs in
// milliseconds and needs no model files.
describe('HTTP API (e2e, model not loaded)', () => {
  let app: INestApplication<App>;

  beforeAll(async () => {
    // Real env vars override .env, so these tests do not depend on the machine's settings.
    process.env.MODEL_LOAD_ON_STARTUP = 'false';
    process.env.FRONTEND_ORIGIN = 'http://localhost:5173';
    process.env.MODEL_DEVICE = 'cpu';
    process.env.MODEL_DTYPE = 'fp32';
    const moduleRef = await Test.createTestingModule({ imports: [AppModule] }).compile();
    app = moduleRef.createNestApplication();
    configureApp(app);
    await app.init();
  });

  afterAll(async () => {
    await app.close();
  });

  it('GET /api/health reports the server up and the model not loaded', async () => {
    const res = await request(app.getHttpServer()).get('/api/health').expect(200);
    expect(res.body).toEqual({ status: 'ok', modelLoaded: false, model: 'Florence-2-base' });
  });

  it('GET /api/model/status reports the loading state', async () => {
    const res = await request(app.getHttpServer()).get('/api/model/status').expect(200);
    expect(res.body).toEqual({
      loaded: false,
      loading: false,
      state: 'idle',
      modelName: 'onnx-community/Florence-2-base',
      device: 'cpu',
      dtype: 'fp32',
      loadTimeMs: null,
      error: null,
    });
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

  it('returns 404 for unknown routes', async () => {
    await request(app.getHttpServer()).get('/api/nope').expect(404);
  });
});
