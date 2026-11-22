import { defineConfig } from 'vitest/config';

// Integration tests that load the real Florence-2 model and run inference.
// Run with `npm run test:model`. The first run downloads the model (~1.1 GB for fp32).
export default defineConfig({
  resolve: { tsconfigPaths: true },
  test: {
    globals: true,
    root: './',
    include: ['test/**/*.model-spec.ts'],
    testTimeout: 10 * 60_000,
    hookTimeout: 30 * 60_000,
    fileParallelism: false,
  },
});
