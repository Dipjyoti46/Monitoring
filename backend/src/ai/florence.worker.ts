/**
 * Worker-thread entry point. Owns the FlorenceEngine so that ONNX Runtime's synchronous session
 * creation and `run()` calls never block the HTTP server's event loop.
 */
import { parentPort } from 'node:worker_threads';
import { FlorenceEngine } from './florence.engine.js';
import {
  serializeError,
  type MainToWorker,
  type WorkerResultValue,
  type WorkerToMain,
} from './florence.protocol.js';

if (!parentPort) {
  throw new Error('florence.worker must be started as a worker thread');
}
const port = parentPort;
const post = (message: WorkerToMain) => port.postMessage(message);

const engine = new FlorenceEngine((level, message) => post({ type: 'log', level, message }));

async function handle(message: MainToWorker): Promise<WorkerResultValue> {
  switch (message.type) {
    case 'load':
      return engine.load(message.options);
    case 'openImage':
      return engine.openImage(message.image, message.deadline);
    case 'runTasks':
      return engine.runTasks(message.imageId, message.requests, message.deadline);
    case 'closeImage':
      engine.closeImage(message.imageId);
      return null;
    case 'dispose':
      await engine.dispose();
      return null;
  }
}

port.on('message', async (message: MainToWorker) => {
  try {
    post({ id: message.id, type: 'result', value: await handle(message) });
  } catch (error) {
    post({ id: message.id, type: 'error', error: serializeError(error) });
  }
});
