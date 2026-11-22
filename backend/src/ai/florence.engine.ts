import dns from 'node:dns';
import { performance } from 'node:perf_hooks';
import {
  AutoProcessor,
  Florence2ForConditionalGeneration,
  Florence2Processor,
  RawImage,
  env as transformersEnv,
  type PretrainedModelOptions,
  type ProgressInfo,
  type Tensor,
} from '@huggingface/transformers';
import type { ModelConfig, ModelDevice } from '../config/app.config.js';
import { limitImageSize } from '../common/utils/image.utils.js';
import { InferenceTimeoutError } from './ai.errors.js';
import { boxToLocationTokens, parseFlorenceOutput } from './florence-output.parser.js';
import type {
  FlorenceTaskRequest,
  FlorenceTaskResult,
  ImageAnalysis,
  ImageSessionInfo,
  ImageSize,
} from './florence.types.js';

/**
 * Plain (framework-free) Florence-2 runtime: loading, inference, disposal.
 *
 * It has no NestJS dependencies so it can run inside a worker thread. onnxruntime-node executes
 * `session.run()` and session creation synchronously, so on the main thread every inference
 * would block the HTTP server for seconds at a time.
 */

export interface EngineOptions {
  model: ModelConfig;
  dnsResultOrder: 'ipv4first' | 'verbatim';
}

export type EngineLogLevel = 'log' | 'warn' | 'error';
export type EngineLog = (level: EngineLogLevel, message: string) => void;

/** Decoded pixels, in a form that can be transferred to a worker thread. */
export interface RawImageData {
  data: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
  channels: 1 | 2 | 3 | 4;
}

export interface EngineLoadResult {
  device: ModelDevice;
  loadTimeMs: number;
}

type Tokenizer = NonNullable<Florence2Processor['tokenizer']>;
type ImageProcessor = NonNullable<Florence2Processor['image_processor']>;

interface LoadedModel {
  model: Florence2ForConditionalGeneration;
  processor: Florence2Processor;
  tokenizer: Tokenizer;
  imageProcessor: ImageProcessor;
  device: ModelDevice;
  maxNewTokens: number;
  maxInputDimension: number;
}

/** At most this many images keep their features in memory (one active request + slack). */
const MAX_OPEN_IMAGES = 2;

function checkDeadline(deadline: number | undefined): void {
  if (deadline !== undefined && Date.now() > deadline) throw new InferenceTimeoutError();
}

export class FlorenceEngine {
  private loaded: LoadedModel | null = null;
  private readonly images = new Map<number, { features: Tensor; imageSize: ImageSize }>();
  private nextImageId = 1;

  constructor(private readonly log: EngineLog = () => undefined) {}

  async load({ model: cfg, dnsResultOrder }: EngineOptions): Promise<EngineLoadResult> {
    if (this.loaded) throw new Error('Florence-2 is already loaded');
    const started = performance.now();

    // Only affects how hostnames resolve for the model download. On networks with broken IPv6
    // routes to the Hugging Face CDN, `ipv4first` avoids ECONNRESET during the TLS handshake.
    dns.setDefaultResultOrder(dnsResultOrder);
    transformersEnv.cacheDir = cfg.cacheDir;
    transformersEnv.allowRemoteModels = !cfg.localFilesOnly;

    this.log(
      'log',
      `Loading ${cfg.id} (device=${cfg.device}, dtype=${JSON.stringify(cfg.dtype)}, ` +
        `cache=${cfg.cacheDir}${cfg.localFilesOnly ? ', offline' : ''})`,
    );

    const processor = await AutoProcessor.from_pretrained(cfg.id, {
      revision: cfg.revision,
      cache_dir: cfg.cacheDir,
      local_files_only: cfg.localFilesOnly,
      progress_callback: this.progressLogger(),
    });
    if (!(processor instanceof Florence2Processor)) {
      throw new Error(
        `${cfg.id} did not load a Florence-2 processor (got ${processor.constructor.name})`,
      );
    }
    const { tokenizer, image_processor: imageProcessor } = processor;
    if (!tokenizer || !imageProcessor) {
      throw new Error(`${cfg.id} processor is missing its tokenizer or image processor`);
    }

    const { model, device } = await this.loadModelWithFallback(cfg);
    this.loaded = {
      model,
      processor,
      tokenizer,
      imageProcessor,
      device,
      maxNewTokens: cfg.maxNewTokens,
      maxInputDimension: cfg.maxInputDimension,
    };
    const loadTimeMs = Math.round(performance.now() - started);
    this.log('log', `Florence-2 ready on ${device} in ${(loadTimeMs / 1000).toFixed(1)}s`);
    return { device, loadTimeMs };
  }

  /**
   * Preprocesses an image and runs the vision encoder once. The features stay in memory until
   * `closeImage`, so several rounds of tasks (e.g. detect, then verify each box) share them.
   * Coordinates in all results refer to the image as supplied.
   */
  async openImage(imageData: RawImageData, deadline?: number): Promise<ImageSessionInfo> {
    const loaded = this.requireLoaded();
    checkDeadline(deadline);
    if (this.images.size >= MAX_OPEN_IMAGES) {
      // Only reachable if a caller forgot closeImage; never let features pile up.
      const oldest = this.images.keys().next().value!;
      this.log('warn', `Closing image ${oldest}: too many open images`);
      this.closeImage(oldest);
    }

    const started = performance.now();
    const image = new RawImage(
      imageData.data,
      imageData.width,
      imageData.height,
      imageData.channels,
    );
    const imageSize = { width: image.width, height: image.height };

    // Bound the work for very large uploads, keeping aspect ratio. Florence-2's processor then
    // resizes to 768x768 (non-uniformly, as in training), so location bins stay relative to the
    // whole image and map straight back to `imageSize`.
    const input = await limitImageSize(
      image.channels === 3 ? image : image.rgb(),
      loaded.maxInputDimension,
    );
    const visionInputs = await loaded.imageProcessor(input);
    const pixelValues: Tensor = visionInputs.pixel_values;
    let features: Tensor;
    try {
      features = await loaded.model.encode_image({ pixel_values: pixelValues });
    } finally {
      disposeAll([pixelValues]);
    }

    const imageId = this.nextImageId++;
    this.images.set(imageId, { features, imageSize });
    return {
      imageId,
      imageSize,
      inferenceSize: { width: input.width, height: input.height },
      imageEncodingMs: Math.round(performance.now() - started),
    };
  }

  /** Runs tasks against an open image, in order. Stops between tasks once `deadline` passes. */
  async runTasks(
    imageId: number,
    requests: FlorenceTaskRequest[],
    deadline?: number,
  ): Promise<FlorenceTaskResult[]> {
    const loaded = this.requireLoaded();
    const image = this.images.get(imageId);
    if (!image) throw new Error(`Image ${imageId} is not open`);
    const results: FlorenceTaskResult[] = [];
    for (const request of requests) {
      checkDeadline(deadline);
      results.push(await this.runTask(loaded, image.features, request, image.imageSize));
    }
    return results;
  }

  /** Releases an image's features. Safe to call more than once. */
  closeImage(imageId: number): void {
    const image = this.images.get(imageId);
    this.images.delete(imageId);
    if (image) disposeAll([image.features]);
  }

  /** Convenience: open, run all tasks, close. */
  async analyze(
    imageData: RawImageData,
    requests: FlorenceTaskRequest[],
    deadline?: number,
  ): Promise<ImageAnalysis> {
    const started = performance.now();
    const info = await this.openImage(imageData, deadline);
    try {
      const results = await this.runTasks(info.imageId, requests, deadline);
      return {
        imageSize: info.imageSize,
        inferenceSize: info.inferenceSize,
        imageEncodingMs: info.imageEncodingMs,
        results,
        totalMs: Math.round(performance.now() - started),
      };
    } finally {
      this.closeImage(info.imageId);
    }
  }

  async dispose(): Promise<void> {
    for (const imageId of [...this.images.keys()]) this.closeImage(imageId);
    const loaded = this.loaded;
    this.loaded = null;
    if (loaded) await loaded.model.dispose();
  }

  private requireLoaded(): LoadedModel {
    if (!this.loaded) throw new Error('Florence-2 is not loaded');
    return this.loaded;
  }

  // ---------------------------------------------------------------------------------------------

  private async loadModelWithFallback(
    cfg: ModelConfig,
  ): Promise<{ model: Florence2ForConditionalGeneration; device: ModelDevice }> {
    try {
      return { model: await this.loadModel(cfg, cfg.device), device: cfg.device };
    } catch (error) {
      if (cfg.device === 'cpu' || !cfg.fallbackToCpu) throw error;
      this.log(
        'warn',
        `Could not initialise Florence-2 on "${cfg.device}" (${describeError(error)}). Falling back to CPU.`,
      );
      return { model: await this.loadModel(cfg, 'cpu'), device: 'cpu' };
    }
  }

  private async loadModel(
    cfg: ModelConfig,
    device: ModelDevice,
  ): Promise<Florence2ForConditionalGeneration> {
    const options: PretrainedModelOptions = {
      revision: cfg.revision,
      cache_dir: cfg.cacheDir,
      local_files_only: cfg.localFilesOnly,
      device,
      dtype: cfg.dtype,
      progress_callback: this.progressLogger(),
    };
    if (cfg.intraOpThreads > 0) {
      options.session_options = { intraOpNumThreads: cfg.intraOpThreads };
    }
    const model = await Florence2ForConditionalGeneration.from_pretrained(cfg.id, options);
    return model as Florence2ForConditionalGeneration;
  }

  /**
   * Logs large-file downloads in 25% steps. Cached ONNX files report a single 100% "progress"
   * event, so they are not logged; small files (tokenizer, configs) are never logged.
   */
  private progressLogger(): (info: ProgressInfo) => void {
    const reported = new Map<string, number>();
    return (info) => {
      if (info.status !== 'progress' || info.total < 5_000_000) return;
      const step = Math.floor(info.progress / 25) * 25;
      const previous = reported.get(info.file);
      if (previous === undefined && step === 100) return; // served from cache
      if ((previous ?? -1) < step) {
        reported.set(info.file, step);
        this.log(
          'log',
          `Downloading ${info.file}: ${step}% of ${(info.total / 1_000_000).toFixed(0)} MB`,
        );
      }
    };
  }

  private async runTask(
    { model, processor, tokenizer, maxNewTokens }: LoadedModel,
    imageFeatures: Tensor,
    request: FlorenceTaskRequest,
    imageSize: ImageSize,
  ): Promise<FlorenceTaskResult> {
    const started = performance.now();
    const disposables: Tensor[] = [];
    try {
      const text = request.text?.trim();
      // Region tasks take the box as location tokens: "What is the region <loc_..>x4?"
      const input = request.region
        ? boxToLocationTokens(request.region, imageSize.width, imageSize.height)
        : text;
      const [prompt] = processor.construct_prompts(
        input ? `${request.task}${input}` : request.task,
      );

      const textInputs: { input_ids: Tensor; attention_mask: Tensor } = tokenizer(prompt);
      disposables.push(textInputs.input_ids, textInputs.attention_mask);

      // Same steps as Florence2ForConditionalGeneration._prepare_inputs_embeds, but reusing the
      // image features computed once for this image.
      const textEmbeds: Tensor = await model.encode_text({ input_ids: textInputs.input_ids });
      disposables.push(textEmbeds);
      const merged = model._merge_input_ids_with_image_features({
        inputs_embeds: textEmbeds,
        image_features: imageFeatures,
        input_ids: textInputs.input_ids,
        attention_mask: textInputs.attention_mask,
      });
      disposables.push(merged.inputs_embeds, merged.attention_mask);

      const sequences = (await model.generate({
        inputs_embeds: merged.inputs_embeds,
        attention_mask: merged.attention_mask,
        max_new_tokens: maxNewTokens,
        // generation_config.json asks for 3 beams, but Transformers.js keeps only the top beam,
        // so decoding is greedy either way. Say so explicitly.
        num_beams: 1,
        do_sample: false,
      })) as Tensor;
      disposables.push(sequences);

      const [rawOutput] = tokenizer.batch_decode(sequences, { skip_special_tokens: false });
      const parsed = parseFlorenceOutput(rawOutput, imageSize.width, imageSize.height);

      return {
        task: request.task,
        ...(text !== undefined ? { text } : {}),
        ...(request.region ? { region: request.region } : {}),
        prompt,
        rawOutput,
        outputText: parsed.text,
        regions: parsed.regions,
        outputTokens: sequences.dims.at(-1) ?? 0,
        durationMs: Math.round(performance.now() - started),
      };
    } finally {
      disposeAll(disposables);
    }
  }
}

function disposeAll(tensors: Tensor[]): void {
  for (const tensor of tensors) {
    try {
      tensor?.dispose?.();
    } catch {
      // Best effort: a tensor that was already released must not mask the real result.
    }
  }
}

export function describeError(error: unknown): string {
  if (error instanceof Error) {
    const cause = error.cause instanceof Error ? ` (cause: ${error.cause.message})` : '';
    return `${error.message}${cause}`;
  }
  return String(error);
}
