import { Controller, Get, Inject } from '@nestjs/common';
import { ACCEPTED_IMAGE_TYPES } from '../common/utils/image-type.js';
import { appConfig, type AppConfigType } from './app.config.js';

export interface ClientConfigDto {
  frameIntervalMs: number;
  maxImageSizeBytes: number;
  acceptedImageTypes: readonly string[];
  inferenceTimeoutMs: number;
}

/** Settings the frontend needs, so they are configured in one place (the backend .env). */
@Controller('config')
export class ClientConfigController {
  constructor(@Inject(appConfig.KEY) private readonly config: AppConfigType) {}

  /** GET /api/config */
  @Get()
  get(): ClientConfigDto {
    return {
      frameIntervalMs: this.config.frameIntervalMs,
      maxImageSizeBytes: this.config.maxImageSizeBytes,
      acceptedImageTypes: ACCEPTED_IMAGE_TYPES,
      inferenceTimeoutMs: this.config.inferenceTimeoutMs,
    };
  }
}
