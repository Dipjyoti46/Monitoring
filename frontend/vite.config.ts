import { defineConfig } from 'vitest/config';

export default defineConfig({
  server: {
    // Must match the backend's FRONTEND_ORIGIN (CORS). strictPort: fail instead of silently
    // moving to another port that CORS would then reject.
    port: 5173,
    strictPort: true,
  },
  preview: {
    port: 5173,
    strictPort: true,
  },
  test: {
    include: ['src/**/*.spec.ts'],
  },
});
