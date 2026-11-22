import { Controller, Get, Inject } from '@nestjs/common';
import { appConfig, modelDisplayName, type AppConfigType } from '../config/app.config.js';
import { AiService } from '../ai/ai.service.js';

export interface HealthResponse {
  status: 'ok';
  modelLoaded: boolean;
  model: string;
}

@Controller('health')
export class HealthController {
  constructor(
    private readonly ai: AiService,
    @Inject(appConfig.KEY) private readonly config: AppConfigType,
  ) {}

  /**
   * GET /api/health. `status` reports that the HTTP server is up; whether the model can serve
   * requests yet is reported separately in `modelLoaded`.
   */
  @Get()
  check(): HealthResponse {
    return {
      status: 'ok',
      modelLoaded: this.ai.isReady(),
      model: modelDisplayName(this.config.model.id),
    };
  }
}
