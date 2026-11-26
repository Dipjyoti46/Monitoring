import { createReadStream, existsSync, statSync } from 'node:fs';
import { cp, mkdir } from 'node:fs/promises';
import path from 'node:path';
import react from '@vitejs/plugin-react';
import type { Connect, Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

const root = import.meta.dirname;

/**
 * Cross-origin isolation enables SharedArrayBuffer, which ONNX Runtime Web needs for
 * multi-threaded WebAssembly. The production web server must send the same two headers.
 */
const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  // The page and its workers may only talk to this origin. MediaPipe posts usage logs to Google
  // (odml.pa.googleapis.com) with no opt-out; the workers also refuse that themselves
  // (src/ai/network-guard.ts). The production web server must send this header too.
  'Content-Security-Policy': "connect-src 'self' blob: data:",
};

/**
 * Same-origin static files the app needs at runtime, served in dev/preview and copied into
 * dist/ by `vite build`. Nothing is loaded from a CDN, so the candidate's browser only ever talks
 * to this origin.
 */
const STATIC_DIRS: Array<{
  prefix: string;
  dir: string;
  build: boolean;
  /** Only files whose name matches. */
  include?: RegExp;
  /** Folders never served or copied (anywhere below `dir`). */
  skipDirs?: ReadonlySet<string>;
}> = [
  // Model registry, exported ONNX files and MediaPipe .task files (see models/README.md). Not the
  // training data, training runs or charts that also live in models/.
  {
    prefix: '/models/',
    dir: path.resolve(root, '../models'),
    build: true,
    include: /^(registry\.json|.+\.onnx|.+\.task)$/,
    skipDirs: new Set(['datasets', 'runs', 'scripts', 'training']),
  },
  // MediaPipe Tasks Vision's WebAssembly (ES-module loader, usable from module workers).
  {
    prefix: '/mediapipe-wasm/',
    dir: path.resolve(root, 'node_modules/@mediapipe/tasks-vision/wasm'),
    build: true,
    include: /^vision_wasm_module_internal\.(js|wasm)$/,
  },
  // Test photos and reference detections, for the benchmark page only (never in production).
  { prefix: '/test-assets/', dir: path.resolve(root, '../test-assets'), build: false },
];

const CONTENT_TYPES: Record<string, string> = {
  '.json': 'application/json',
  '.onnx': 'application/octet-stream',
  '.task': 'application/octet-stream',
  '.wasm': 'application/wasm',
  '.mjs': 'text/javascript',
  '.js': 'text/javascript',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
};

/** Only these file types are exposed from the static directories. */
const SERVED_EXTENSIONS = new Set(Object.keys(CONTENT_TYPES));

/** Whether `file` is in (or is) one of the entry's skipped folders. */
function inSkippedDir(entry: (typeof STATIC_DIRS)[number], file: string): boolean {
  if (!entry.skipDirs) return false;
  return path.relative(entry.dir, file).split(path.sep).some((part) => entry.skipDirs!.has(part));
}

function staticFiles(): Plugin {
  const middleware: Connect.NextHandleFunction = (req, res, next) => {
    const url = decodeURIComponent((req.url ?? '').split('?')[0]);
    const entry = STATIC_DIRS.find((d) => url.startsWith(d.prefix));
    if (!entry) return next();
    const file = path.resolve(entry.dir, '.' + url.slice(entry.prefix.length - 1));
    const extension = path.extname(file);
    // Refuse path traversal, unexpected file types (.py, .pt, .venv …) and missing files.
    if (
      !file.startsWith(entry.dir + path.sep) ||
      inSkippedDir(entry, file) ||
      (entry.include && !entry.include.test(path.basename(file))) ||
      !SERVED_EXTENSIONS.has(extension) ||
      file.includes(`${path.sep}.`) ||
      !existsSync(file) ||
      !statSync(file).isFile()
    ) {
      res.statusCode = 404;
      return res.end('Not found');
    }
    res.setHeader('Content-Type', CONTENT_TYPES[extension]);
    res.setHeader('Content-Length', statSync(file).size);
    res.setHeader('Cache-Control', 'no-cache');
    // Keep every same-origin response cross-origin isolated (needed by any worker script).
    for (const [name, value] of Object.entries(isolationHeaders)) res.setHeader(name, value);
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    createReadStream(file).pipe(res);
  };

  return {
    name: 'proctoring-static-files',
    configureServer: (server) => void server.middlewares.use(middleware),
    configurePreviewServer: (server) => void server.middlewares.use(middleware),
    async writeBundle(options) {
      const outDir = options.dir ?? path.resolve(root, 'dist');
      for (const entry of STATIC_DIRS.filter((d) => d.build)) {
        const target = path.join(outDir, entry.prefix);
        await mkdir(target, { recursive: true });
        await cp(entry.dir, target, {
          recursive: true,
          filter: (source) => {
            const relative = path.relative(entry.dir, source);
            if (relative.split(path.sep).some((part) => part.startsWith('.'))) return false;
            if (inSkippedDir(entry, source)) return false;
            if (statSync(source).isDirectory()) return true;
            if (entry.include && !entry.include.test(path.basename(source))) return false;
            return SERVED_EXTENSIONS.has(path.extname(source));
          },
        });
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), staticFiles()],
  server: {
    port: 5173,
    strictPort: true,
    headers: isolationHeaders,
    // The browser calls /api on its own origin; Vite forwards to NestJS (no CORS needed in dev).
    proxy: { '/api': { target: 'http://localhost:3000', changeOrigin: true, ws: true } },
  },
  preview: {
    port: 5173,
    strictPort: true,
    headers: isolationHeaders,
    proxy: { '/api': { target: 'http://localhost:3000', changeOrigin: true, ws: true } },
  },
  // ONNX Runtime Web finds its .wasm via import.meta.url; Vite emits those files itself (dev and
  // build), but pre-bundling would break the relative paths.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  worker: { format: 'es' },
  test: {
    include: ['src/**/*.spec.ts'],
  },
});
