import { Controller, Get } from '@nestjs/common';
import { AiService } from './ai.service.js';
import type { ModelStatusDto } from './dto/model-status.dto.js';

@Controller('model')
export class AiController {
  constructor(private readonly ai: AiService) {}

  /** GET /api/model/status */
  @Get('status')
  getStatus(): ModelStatusDto {
    const status = this.ai.getStatus();
    return {
      loaded: status.loaded,
      loading: status.loading,
      state: status.state,
      modelName: status.modelName,
      device: status.device,
      dtype: status.dtype,
      loadTimeMs: status.loadTimeMs,
      error: status.error,
    };
  }
}
