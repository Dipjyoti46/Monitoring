import { readFile } from 'node:fs/promises';
import path from 'node:path';
import type { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import type { App } from 'supertest/types.js';
import type { RawImage } from '@huggingface/transformers';
import { AppModule } from '../src/app.module.js';
import { configureApp } from '../src/app.setup.js';
import {
  InferenceError,
  InferenceTimeoutError,
  ModelNotReadyError,
  ServiceBusyError,
} from '../src/ai/ai.errors.js';
import { BACKEND_ROOT } from '../src/config/app.config.js';
import { ACCESSORY_DETECTOR, type AccessoryDetector } from '../src/detection/accessory-detector.js';
import type { DetectionOutcome } from '../src/detection/detection.types.js';

// HTTP behaviour of POST /api/detection/analyze with a scripted detector (no model needed).
// The real Florence-2 pipeline is covered by test/florence.model-spec.ts.

const fixture = (name: string) => path.join(BACKEND_ROOT, 'test', 'fixtures', 'images', name);

class FakeDetector implements AccessoryDetector {
  readonly modelName = 'Fake-Detector';
  next: (image: RawImage) => Promise<DetectionOutcome> = async () => ({
    status: 'HEADPHONES_DETECTED',
    personDetected: true,
    accessoryDetected: true,
    category: 'headphones',
    detections: [
      {
        label: 'headphones',
        category: 'headphones',
        box: { x: 10, y: 20, width: 30, height: 40 },
        placement: 'ears',
        verifiedAs: 'headphones',
      },
    ],
    evidence: ['Person detected (woman).'],
  });
  lastImageSize: [number, number] | null = null;
  detect(image: RawImage) {
    this.lastImageSize = image.size;
    return this.next(image);
  }
}

describe('POST /api/detection/analyze (e2e, scripted detector)', () => {
  let app: INestApplication<App>;
  const detector = new FakeDetector();
  const post = () => request(app.getHttpServer()).post('/api/detection/analyze');

  beforeAll(async () => {
    process.env.MODEL_LOAD_ON_STARTUP = 'false';
    process.env.MAX_IMAGE_SIZE_MB = '0.2'; // 200 KB: one fixture fits, a larger one does not
    const moduleRef = await Test.createTestingModule({ imports: [AppModule] })
      .overrideProvider(ACCESSORY_DETECTOR)
      .useValue(detector)
      .compile();
    app = moduleRef.createNestApplication();
    configureApp(app);
    await app.init();
  });

  afterAll(async () => {
    await app.close();
    delete process.env.MAX_IMAGE_SIZE_MB;
  });

  it('returns the normalised detection result', async () => {
    const res = await post().attach('image', fixture('headphones-around-neck.jpg')).expect(200);
    expect(res.body).toMatchObject({
      success: true,
      status: 'HEADPHONES_DETECTED',
      personDetected: true,
      accessoryDetected: true,
      category: 'headphones',
      confidence: null,
      detections: [{ label: 'headphones', box: { x: 10, y: 20, width: 30, height: 40 } }],
      evidence: ['Person detected (woman).'],
      imageSize: { width: 960, height: 640 },
      model: 'Fake-Detector',
    });
    expect(res.body.processingTimeMs).toBeGreaterThanOrEqual(0);
    expect(new Date(res.body.analyzedAt).toString()).not.toBe('Invalid Date');
    expect(detector.lastImageSize).toEqual([960, 640]);
  });

  it('keeps the same shape when nothing is detected', async () => {
    detector.next = async () => ({
      status: 'NO_PERSON_DETECTED',
      personDetected: false,
      accessoryDetected: false,
      category: null,
      detections: [],
      evidence: ['Object detection found no person in the frame.'],
    });
    const res = await post().attach('image', fixture('headphones-around-neck.jpg')).expect(200);
    expect(res.body).toMatchObject({
      success: true,
      status: 'NO_PERSON_DETECTED',
      category: null,
      confidence: null,
      detections: [],
    });
  });

  it('400 IMAGE_REQUIRED without a file', async () => {
    const res = await post().expect(400);
    expect(res.body).toEqual({
      success: false,
      status: 'ERROR',
      error: { code: 'IMAGE_REQUIRED', message: expect.any(String) },
    });
  });

  it('400 for a file under the wrong field name', async () => {
    const res = await post().attach('file', fixture('headphones-around-neck.jpg')).expect(400);
    expect(res.body.success).toBe(false);
  });

  it('415 for non-images, even with an image MIME type', async () => {
    const text = Buffer.from('definitely not an image');
    await post()
      .attach('image', text, { filename: 'a.txt', contentType: 'text/plain' })
      .expect(415);
    const res = await post()
      .attach('image', text, { filename: 'a.jpg', contentType: 'image/jpeg' })
      .expect(415);
    expect(res.body.error.code).toBe('UNSUPPORTED_IMAGE_TYPE');
  });

  it('400 INVALID_IMAGE for a corrupt JPEG', async () => {
    const corrupt = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.from('garbage')]);
    const res = await post()
      .attach('image', corrupt, { filename: 'a.jpg', contentType: 'image/jpeg' })
      .expect(400);
    expect(res.body.error.code).toBe('INVALID_IMAGE');
  });

  it('413 IMAGE_TOO_LARGE above MAX_IMAGE_SIZE_MB', async () => {
    const big = await readFile(fixture('no-accessory.jpg')); // ~254 KB > 200 KB limit
    const res = await post()
      .attach('image', big, { filename: 'big.jpg', contentType: 'image/jpeg' })
      .expect(413);
    expect(res.body.error.code).toBe('IMAGE_TOO_LARGE');
  });

  it.each([
    [new ModelNotReadyError('loading'), 503, 'MODEL_NOT_READY', '5'],
    [new ServiceBusyError(2), 503, 'BUSY', '2'],
    [new InferenceTimeoutError(), 504, 'INFERENCE_TIMEOUT', undefined],
    [new InferenceError('boom at C:\\secret\\path'), 500, 'INFERENCE_FAILED', undefined],
    [new Error('unexpected at C:\\secret\\path'), 500, 'INTERNAL_ERROR', undefined],
  ])('maps %s to %i %s', async (error, status, code, retryAfter) => {
    detector.next = async () => {
      throw error;
    };
    const res = await post().attach('image', fixture('headphones-around-neck.jpg')).expect(status);
    expect(res.body.error.code).toBe(code);
    expect(res.headers['retry-after']).toBe(retryAfter);
    expect(JSON.stringify(res.body)).not.toContain('secret');
  });

  it('GET /api/config serves the frontend settings', async () => {
    const res = await request(app.getHttpServer()).get('/api/config').expect(200);
    expect(res.body).toEqual({
      frameIntervalMs: expect.any(Number),
      maxImageSizeBytes: Math.round(0.2 * 1024 * 1024),
      acceptedImageTypes: ['image/jpeg', 'image/png', 'image/webp'],
      inferenceTimeoutMs: expect.any(Number),
    });
  });
});
