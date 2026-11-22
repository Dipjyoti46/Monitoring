import path from 'node:path';
import {
  BACKEND_ROOT,
  ConfigValidationError,
  modelDisplayName,
  parseAppConfig,
} from './app.config.js';

describe('parseAppConfig', () => {
  it('applies defaults for an empty environment', () => {
    const config = parseAppConfig({});
    expect(config).toMatchObject({
      port: 3000,
      frontendOrigins: ['http://localhost:5173'],
      maxImageSizeBytes: 5 * 1024 * 1024,
      frameIntervalMs: 1500,
      dnsResultOrder: 'verbatim',
      model: {
        id: 'onnx-community/Florence-2-base',
        device: 'cpu',
        dtype: 'fp32',
        fallbackToCpu: true,
        localFilesOnly: false,
        loadOnStartup: true,
        runInWorker: true,
        cacheDir: path.join(BACKEND_ROOT, '.model-cache'),
      },
    });
  });

  it('reads overrides', () => {
    const config = parseAppConfig({
      PORT: '4000',
      FRONTEND_ORIGIN: 'http://localhost:5173, http://127.0.0.1:5173',
      MAX_IMAGE_SIZE_MB: '2.5',
      MODEL_DEVICE: 'dml',
      MODEL_DTYPE: 'q8',
      MODEL_LOCAL_FILES_ONLY: 'true',
      MODEL_RUN_IN_WORKER: 'false',
      DNS_RESULT_ORDER: 'ipv4first',
    });
    expect(config.port).toBe(4000);
    expect(config.frontendOrigins).toEqual(['http://localhost:5173', 'http://127.0.0.1:5173']);
    expect(config.maxImageSizeBytes).toBe(Math.round(2.5 * 1024 * 1024));
    expect(config.model).toMatchObject({
      device: 'dml',
      dtype: 'q8',
      localFilesOnly: true,
      runInWorker: false,
    });
    expect(config.dnsResultOrder).toBe('ipv4first');
  });

  it('parses per-session dtypes', () => {
    const config = parseAppConfig({
      MODEL_DTYPE: 'vision_encoder:fp16, decoder_model_merged:q4',
    });
    expect(config.model.dtype).toEqual({ vision_encoder: 'fp16', decoder_model_merged: 'q4' });
  });

  it('reports every invalid value at once', () => {
    let error: unknown;
    try {
      parseAppConfig({
        PORT: 'abc',
        MODEL_DEVICE: 'tpu',
        MODEL_DTYPE: 'vision:fp16',
        FRONTEND_ORIGIN: 'localhost:5173/app',
        MODEL_LOAD_ON_STARTUP: 'maybe',
      });
    } catch (e) {
      error = e;
    }
    expect(error).toBeInstanceOf(ConfigValidationError);
    const problems = (error as ConfigValidationError).problems;
    expect(problems).toHaveLength(5);
    expect(problems.join('\n')).toMatch(/PORT[\s\S]*MODEL_DEVICE|MODEL_DEVICE[\s\S]*PORT/);
  });
});

describe('modelDisplayName', () => {
  it('drops the organisation prefix', () => {
    expect(modelDisplayName('onnx-community/Florence-2-base')).toBe('Florence-2-base');
    expect(modelDisplayName('Florence-2-base')).toBe('Florence-2-base');
  });
});
