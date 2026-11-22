import { Module } from '@nestjs/common';
import { MulterModule } from '@nestjs/platform-express';
import { AiModule } from '../ai/ai.module.js';
import { appConfig, type AppConfigType } from '../config/app.config.js';
import { ACCESSORY_DETECTOR } from './accessory-detector.js';
import { DetectionController } from './detection.controller.js';
import { DetectionService } from './detection.service.js';
import { FlorenceAccessoryDetector } from './florence-accessory.detector.js';

@Module({
  imports: [
    AiModule,
    // No `dest`/`storage`: multer keeps uploads in memory, so frames never touch the disk.
    MulterModule.registerAsync({
      inject: [appConfig.KEY],
      useFactory: (config: AppConfigType) => ({
        limits: { fileSize: config.maxImageSizeBytes, files: 1, fields: 4 },
      }),
    }),
  ],
  controllers: [DetectionController],
  providers: [
    DetectionService,
    // Swap this provider to use a different (e.g. specialised) detector; the API stays the same.
    { provide: ACCESSORY_DETECTOR, useClass: FlorenceAccessoryDetector },
  ],
})
export class DetectionModule {}
