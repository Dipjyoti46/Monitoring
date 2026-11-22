/**
 * Integration tests against the real Florence-2 model (`npm run test:model`).
 * The first run downloads the model; later runs read it from MODEL_CACHE_DIR.
 */
import path from 'node:path';
import { readFile } from 'node:fs/promises';
import { monitorEventLoopDelay } from 'node:perf_hooks';
import {
  AutoProcessor,
  Florence2ForConditionalGeneration,
  env as transformersEnv,
  type Florence2Processor,
  type Tensor,
} from '@huggingface/transformers';
import type { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import sharp from 'sharp';
import type { App } from 'supertest/types.js';
import { AppModule } from '../src/app.module.js';
import { configureApp } from '../src/app.setup.js';
import { AiService } from '../src/ai/ai.service.js';
import { FlorenceEngine } from '../src/ai/florence.engine.js';
import { FlorenceTask, type FlorenceTaskRequest } from '../src/ai/florence.types.js';
import type { PixelBox } from '../src/ai/florence-output.parser.js';
import { decodeImage } from '../src/common/utils/image.utils.js';
import { BACKEND_ROOT, parseAppConfig } from '../src/config/app.config.js';

try {
  process.loadEnvFile(path.join(BACKEND_ROOT, '.env'));
} catch {
  // No .env: defaults apply.
}
process.env.MODEL_LOAD_ON_STARTUP = 'false';
const config = parseAppConfig(process.env);
const fixture = (name: string) => path.join(BACKEND_ROOT, 'test', 'fixtures', 'images', name);

function iou(a: PixelBox, b: PixelBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.width * a.height + b.width * b.height - inter);
}

describe('Florence-2: shared image features match the documented Transformers.js API', () => {
  // 960x640: below MODEL_MAX_INPUT_DIMENSION, so both paths see identical pixels.
  const file = fixture('headphones-around-neck.jpg');
  const tasks: FlorenceTaskRequest[] = [
    { task: FlorenceTask.Caption },
    { task: FlorenceTask.OpenVocabularyDetection, text: 'headphones' },
  ];

  it('produces identical generated text for every task', async () => {
    const image = await decodeImage(await readFile(file));

    // Reference: the documented API, one full forward pass (vision encoder included) per task.
    transformersEnv.cacheDir = config.model.cacheDir;
    transformersEnv.allowRemoteModels = !config.model.localFilesOnly;
    const processor = (await AutoProcessor.from_pretrained(config.model.id, {
      cache_dir: config.model.cacheDir,
    })) as Florence2Processor;
    const model = (await Florence2ForConditionalGeneration.from_pretrained(config.model.id, {
      dtype: config.model.dtype,
      device: 'cpu',
      cache_dir: config.model.cacheDir,
    })) as Florence2ForConditionalGeneration;
    const reference: string[] = [];
    try {
      for (const { task, text } of tasks) {
        const inputs = await processor(image, text ? `${task}${text}` : task);
        const ids = (await model.generate({
          ...inputs,
          max_new_tokens: config.model.maxNewTokens,
          num_beams: 1,
          do_sample: false,
        })) as Tensor;
        reference.push(processor.tokenizer!.batch_decode(ids, { skip_special_tokens: false })[0]);
      }
    } finally {
      await model.dispose();
    }

    // Ours: vision encoder once, features reused by every task.
    const engine = new FlorenceEngine();
    await engine.load({
      model: { ...config.model, device: 'cpu' },
      dnsResultOrder: config.dnsResultOrder,
    });
    try {
      const analysis = await engine.analyze(image, tasks);
      expect(analysis.results.map((r) => r.rawOutput)).toEqual(reference);
      expect(reference[0]).toMatch(/headphones/i);
    } finally {
      await engine.dispose();
    }
  });
});

describe('AiService (worker thread) and detection API end to end', () => {
  let ai: AiService;
  let app: INestApplication<App>;
  let close: () => Promise<void>;

  beforeAll(async () => {
    const moduleRef = await Test.createTestingModule({ imports: [AppModule] }).compile();
    app = moduleRef.createNestApplication();
    configureApp(app);
    await app.init();
    ai = app.get(AiService);
    close = () => app.close();
    expect(ai.getStatus().state).toBe('idle');
    await ai.ensureLoaded();
  });

  afterAll(async () => {
    await close?.();
    expect(ai.getStatus().state).toBe('disposed');
  });

  it('reports the loaded model', () => {
    expect(ai.getStatus()).toMatchObject({
      state: 'ready',
      loaded: true,
      loading: false,
      modelName: config.model.id,
      error: null,
    });
  });

  it('describes and locates over-ear headphones without blocking the event loop', async () => {
    const image = await decodeImage(await readFile(fixture('headphones-on-ears.jpg')));
    const histogram = monitorEventLoopDelay({ resolution: 10 });
    histogram.enable();
    const analysis = await ai.analyze(image, [
      { task: FlorenceTask.Caption },
      { task: FlorenceTask.OpenVocabularyDetection, text: 'headphones' },
    ]);
    histogram.disable();

    expect(analysis.imageSize).toEqual({ width: 960, height: 1438 });
    expect(analysis.inferenceSize).toEqual({ width: 684, height: 1024 });
    const [caption, ovd] = analysis.results;
    expect(caption.outputText).toMatch(/headphones/i);
    expect(caption.regions).toEqual([]);
    expect(ovd.regions).toHaveLength(1);
    expect(ovd.regions[0].label).toBe('headphones');
    // Both ear cups, checked visually on the annotated image.
    expect(iou(ovd.regions[0].box, { x: 410, y: 231, width: 403, height: 279 })).toBeGreaterThan(
      0.8,
    );

    // Inline, ONNX Runtime blocks the loop for ~1 s per call; in the worker it stays responsive.
    const maxDelayMs = histogram.max / 1e6;
    expect(maxDelayMs).toBeLessThan(250);
  });

  it('serialises concurrent requests instead of failing them', async () => {
    const image = await decodeImage(await readFile(fixture('no-accessory.jpg')));
    const request = [{ task: FlorenceTask.Caption }];
    const [a, b] = await Promise.all([ai.analyze(image, request), ai.analyze(image, request)]);
    expect(a.results[0].rawOutput).toBe(b.results[0].rawOutput);
    expect(a.results[0].outputText).not.toMatch(/headphone|earphone|earbud/i);
  });

  // Phase 2 pipeline through the real HTTP endpoint, on the original photos and on 640x360
  // "webcam" crops of them (16:9 from the top, like a person at a laptop), which is what the
  // frontend uploads. UNCERTAIN is the intended answer where the earphones are too small to
  // confirm: "no accessories" would be an unjustified claim there.
  it.each([
    ['headphones-on-ears.jpg', false, 'HEADPHONES_DETECTED', 'headphones', 'ears'],
    ['headphones-around-neck.jpg', false, 'HEADPHONES_DETECTED', 'headphones', 'neck'],
    ['wired-earphones-side.jpg', false, 'EARPHONES_DETECTED', 'earphones', 'ears'],
    ['wired-earphones-frontal.jpg', false, 'UNCERTAIN', null, null],
    ['no-accessory.jpg', false, 'NO_ACCESSORIES_DETECTED', null, null],
    // Regression: this close-up returned NO_ACCESSORIES_DETECTED before the duplicate-box fix.
    ['headphones-on-ears.jpg', true, 'HEADPHONES_DETECTED', 'headphones', 'ears'],
    ['headphones-around-neck.jpg', true, 'HEADPHONES_DETECTED', 'headphones', 'neck'],
    ['wired-earphones-side.jpg', true, 'UNCERTAIN', null, null],
    ['wired-earphones-frontal.jpg', true, 'UNCERTAIN', null, null],
    ['no-accessory.jpg', true, 'NO_ACCESSORIES_DETECTED', null, null],
  ])(
    'POST /api/detection/analyze %s (webcam crop: %s) -> %s',
    async (file, webcam, status, category, placement) => {
      const image = webcam
        ? await sharp(fixture(file))
            .rotate()
            .resize(1280, 720, { fit: 'cover', position: 'north' })
            .resize(640, 360)
            .jpeg({ quality: 85 })
            .toBuffer()
        : await readFile(fixture(file));
      const res = await request(app.getHttpServer())
        .post('/api/detection/analyze')
        .attach('image', image, { filename: 'frame.jpg', contentType: 'image/jpeg' })
        .expect(200);
      expect(res.body).toMatchObject({
        success: true,
        status,
        personDetected: true,
        accessoryDetected: category !== null,
        category,
        confidence: null,
        model: 'Florence-2-base',
      });
      if (placement) expect(res.body.detections[0].placement).toBe(placement);
      else expect(res.body.detections).toEqual([]);
    },
  );
});
