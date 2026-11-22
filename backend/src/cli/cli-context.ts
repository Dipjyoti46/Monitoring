import 'reflect-metadata';
import { NestFactory } from '@nestjs/core';
import type { INestApplicationContext } from '@nestjs/common';
import { AppModule } from '../app.module.js';
import { AiService } from '../ai/ai.service.js';

/**
 * Boots the real Nest application context (no HTTP server), so the CLI exercises exactly the
 * same AiService, config and model loading as the API.
 */
export async function createCliContext(): Promise<{ app: INestApplicationContext; ai: AiService }> {
  const app = await NestFactory.createApplicationContext(AppModule, {
    logger: ['log', 'warn', 'error'],
  });
  return { app, ai: app.get(AiService) };
}
