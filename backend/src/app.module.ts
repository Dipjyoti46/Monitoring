import path from 'node:path';
import { Module } from '@nestjs/common';
import { APP_FILTER } from '@nestjs/core';
import { ConfigModule } from '@nestjs/config';
import { appConfig, BACKEND_ROOT } from './config/app.config.js';
import { ClientConfigController } from './config/client-config.controller.js';
import { ApiExceptionFilter } from './common/filters/api-exception.filter.js';
import { AiModule } from './ai/ai.module.js';
import { DetectionModule } from './detection/detection.module.js';
import { HealthModule } from './health/health.module.js';

@Module({
  imports: [
    ConfigModule.forRoot({
      isGlobal: true,
      cache: true,
      // Real environment variables take precedence over values in .env.
      envFilePath: [path.join(BACKEND_ROOT, '.env')],
      load: [appConfig],
    }),
    AiModule,
    HealthModule,
    DetectionModule,
  ],
  controllers: [ClientConfigController],
  providers: [{ provide: APP_FILTER, useClass: ApiExceptionFilter }],
})
export class AppModule {}
