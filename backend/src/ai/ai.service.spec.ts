import { RawImage } from '@huggingface/transformers';
import { parseAppConfig } from '../config/app.config.js';
import { InvalidTaskRequestError, ModelNotReadyError } from './ai.errors.js';
import { AiService } from './ai.service.js';
import { FlorenceTask, type FlorenceTaskRequest } from './florence.types.js';

// These tests never load the model: they cover request validation and state reporting.
describe('AiService (without a model)', () => {
  const image = new RawImage(new Uint8ClampedArray(4 * 4 * 3), 4, 4, 3);
  let service: AiService;

  beforeEach(() => {
    service = new AiService(parseAppConfig({ MODEL_LOAD_ON_STARTUP: 'false' }));
  });

  it('reports an idle, unloaded model', () => {
    expect(service.isReady()).toBe(false);
    expect(service.getStatus()).toEqual({
      state: 'idle',
      loaded: false,
      loading: false,
      modelName: 'onnx-community/Florence-2-base',
      device: 'cpu',
      dtype: 'fp32',
      loadTimeMs: null,
      error: null,
    });
  });

  it('does not start loading when MODEL_LOAD_ON_STARTUP=false', () => {
    service.onApplicationBootstrap();
    expect(service.getStatus().state).toBe('idle');
  });

  it.each<[string, FlorenceTaskRequest[]]>([
    ['no tasks', []],
    ['an unknown task', [{ task: '<VQA>' as FlorenceTask }]],
    ['OVD without text', [{ task: FlorenceTask.OpenVocabularyDetection }]],
    ['OVD with blank text', [{ task: FlorenceTask.OpenVocabularyDetection, text: '  ' }]],
    ['text on a caption task', [{ task: FlorenceTask.Caption, text: 'headphones' }]],
    ['special tokens in text', [{ task: FlorenceTask.OpenVocabularyDetection, text: '<loc_1>' }]],
    ['too many tasks', Array.from({ length: 17 }, () => ({ task: FlorenceTask.Caption }))],
    ['a region task without a region', [{ task: FlorenceTask.RegionToCategory }]],
    [
      'a region on a non-region task',
      [{ task: FlorenceTask.Caption, region: { x: 0, y: 0, width: 5, height: 5 } }],
    ],
    [
      'an empty region',
      [{ task: FlorenceTask.RegionToCategory, region: { x: 0, y: 0, width: 0, height: 5 } }],
    ],
    [
      'a non-finite region',
      [{ task: FlorenceTask.RegionToCategory, region: { x: NaN, y: 0, width: 5, height: 5 } }],
    ],
  ])('rejects %s', async (_name, requests) => {
    await expect(service.analyze(image, requests)).rejects.toBeInstanceOf(InvalidTaskRequestError);
  });

  it('refuses valid requests until the model is loaded', async () => {
    await expect(
      service.analyze(image, [{ task: FlorenceTask.OpenVocabularyDetection, text: 'headphones' }]),
    ).rejects.toBeInstanceOf(ModelNotReadyError);
  });

  it('refuses to load after shutdown', async () => {
    await service.beforeApplicationShutdown();
    expect(service.getStatus().state).toBe('disposed');
    await expect(service.ensureLoaded()).rejects.toBeInstanceOf(ModelNotReadyError);
  });
});
