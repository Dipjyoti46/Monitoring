import { defineConfig } from 'vitest/config';

// Fast unit + e2e tests. These never load the real Florence-2 model.
export default defineConfig({
  resolve: { tsconfigPaths: true },
  test: {
    globals: true,
    root: './',
    include: ['src/**/*.spec.ts', 'test/**/*.e2e-spec.ts'],
  },
});
