/**
 * Downloads Florence-2 into MODEL_CACHE_DIR and verifies that every ONNX session initialises.
 * After this has run once, the server can be started with MODEL_LOCAL_FILES_ONLY=true and never
 * contacts the network.
 *
 *   npm run model:download
 */
import { createCliContext } from './cli-context.js';

const { app, ai } = await createCliContext();
let exitCode = 0;
try {
  await ai.ensureLoaded();
  const status = ai.getStatus();
  console.log(
    `\nModel ready: ${status.modelName} (device=${status.device}, dtype=${status.dtype}, ` +
      `load ${((status.loadTimeMs ?? 0) / 1000).toFixed(1)}s)`,
  );
} catch (error) {
  console.error('\nModel download / initialisation failed:', error);
  exitCode = 1;
} finally {
  await app.close();
}
process.exit(exitCode);
