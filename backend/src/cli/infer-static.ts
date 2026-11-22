/**
 * Runs Florence-2 on one or more static images and prints what the model sees.
 *
 *   npm run infer -- <image> [more images…] [options]
 *
 * Options
 *   --task <name>      caption | detailed-caption | more-detailed-caption | od | dense-caption |
 *                      ovd | grounding. Repeatable. Default: the exploration probe set (captions,
 *                      object detection, and open-vocabulary detection for each accessory).
 *   --text <query>     Text for ovd / grounding (repeatable; pairs with each ovd/grounding task).
 *   --annotate <dir>   Write a copy of each image with all detected boxes drawn on it.
 *   --json             Print the full analysis as JSON instead of the readable report.
 */
import path from 'node:path';
import { mkdir, readFile } from 'node:fs/promises';
import { monitorEventLoopDelay } from 'node:perf_hooks';
import { parseArgs } from 'node:util';
import {
  FlorenceTask,
  TASKS_REQUIRING_TEXT,
  type FlorenceTaskRequest,
  type ImageAnalysis,
} from '../ai/florence.types.js';
import { EXPLORATION_PROBES } from '../ai/probes.js';
import { decodeImage } from '../common/utils/image.utils.js';
import { writeAnnotatedImage } from './annotate.js';
import { createCliContext } from './cli-context.js';

const TASK_ALIASES: Record<string, FlorenceTask> = {
  caption: FlorenceTask.Caption,
  'detailed-caption': FlorenceTask.DetailedCaption,
  'more-detailed-caption': FlorenceTask.MoreDetailedCaption,
  od: FlorenceTask.ObjectDetection,
  'dense-caption': FlorenceTask.DenseRegionCaption,
  ovd: FlorenceTask.OpenVocabularyDetection,
  grounding: FlorenceTask.CaptionToPhraseGrounding,
};

function buildRequests(tasks: string[], texts: string[]): FlorenceTaskRequest[] {
  if (tasks.length === 0) return EXPLORATION_PROBES;
  const queue = [...texts];
  const requests: FlorenceTaskRequest[] = [];
  for (const name of tasks) {
    const task = TASK_ALIASES[name];
    if (!task)
      throw new Error(`Unknown --task "${name}". Use: ${Object.keys(TASK_ALIASES).join(', ')}`);
    if (TASKS_REQUIRING_TEXT.has(task)) {
      const text = queue.shift();
      if (!text) throw new Error(`--task ${name} needs a matching --text`);
      requests.push({ task, text });
    } else {
      requests.push({ task });
    }
  }
  return requests;
}

function printReport(
  file: string,
  analysis: ImageAnalysis,
  loopDelay: { p99: number; max: number },
) {
  const { imageSize, inferenceSize } = analysis;
  console.log(`\n=== ${file} ===`);
  console.log(
    `image ${imageSize.width}x${imageSize.height}` +
      (inferenceSize.width !== imageSize.width
        ? ` (inference at ${inferenceSize.width}x${inferenceSize.height})`
        : '') +
      ` | image encoding ${analysis.imageEncodingMs} ms | total ${analysis.totalMs} ms` +
      ` | event-loop delay p99 ${loopDelay.p99.toFixed(1)} ms, max ${loopDelay.max.toFixed(1)} ms`,
  );
  for (const r of analysis.results) {
    const title = r.text ? `${r.task} "${r.text}"` : r.task;
    console.log(`\n${title}  (${r.durationMs} ms, ${r.outputTokens} tokens)`);
    console.log(`  prompt : ${r.prompt}`);
    console.log(
      `  raw    : ${r.rawOutput.length > 300 ? `${r.rawOutput.slice(0, 300)}…` : r.rawOutput}`,
    );
    if (r.regions.length === 0) {
      console.log(`  text   : ${r.outputText || '(empty)'}`);
      if (r.task === FlorenceTask.OpenVocabularyDetection) console.log('  regions: none');
    } else {
      for (const { label, box, shape } of r.regions) {
        console.log(
          `  region : ${label || '(no label)'} ${shape} x=${box.x} y=${box.y} w=${box.width} h=${box.height}`,
        );
      }
    }
  }
}

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    task: { type: 'string', multiple: true, default: [] },
    text: { type: 'string', multiple: true, default: [] },
    annotate: { type: 'string' },
    json: { type: 'boolean', default: false },
  },
});

if (positionals.length === 0) {
  console.error(
    'Usage: npm run infer -- <image> [more images…] [--task ovd --text headphones] [--annotate out-dir] [--json]',
  );
  process.exit(2);
}

const requests = buildRequests(values.task, values.text);
const { app, ai } = await createCliContext();
let exitCode = 0;

try {
  await ai.ensureLoaded();
  const status = ai.getStatus();
  console.log(
    `Model: ${status.modelName} on ${status.device} (${status.dtype}), loaded in ${status.loadTimeMs} ms`,
  );
  if (values.annotate) await mkdir(values.annotate, { recursive: true });

  const allAnalyses: Array<{ file: string } & ImageAnalysis> = [];
  for (const file of positionals) {
    const data = await readFile(file);
    const image = await decodeImage(data);

    // Measure how long the event loop is blocked while inference runs (worker-thread decision).
    const histogram = monitorEventLoopDelay({ resolution: 10 });
    histogram.enable();
    const analysis = await ai.analyze(image, requests);
    histogram.disable();
    const loopDelay = { p99: histogram.percentile(99) / 1e6, max: histogram.max / 1e6 };

    allAnalyses.push({ file, ...analysis });
    if (!values.json) printReport(file, analysis, loopDelay);

    if (values.annotate) {
      const regions = analysis.results.flatMap((r) =>
        r.regions.map((region) => ({
          ...region,
          source: r.text ? `ovd:${r.text}` : r.task.replace(/[<>]/g, '').toLowerCase(),
        })),
      );
      const out = path.join(values.annotate, `${path.parse(file).name}.annotated.jpg`);
      await writeAnnotatedImage(data, analysis.imageSize, regions, out);
      if (!values.json) console.log(`\n  annotated image: ${out}`);
    }
  }
  if (values.json) console.log(JSON.stringify(allAnalyses, null, 2));
} catch (error) {
  console.error('\nInference failed:', error);
  exitCode = 1;
} finally {
  await app.close();
}
process.exit(exitCode);
