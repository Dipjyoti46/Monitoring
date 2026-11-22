import { Controller, HttpCode, Post, UploadedFile, UseInterceptors } from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { DetectionService, type UploadedImageFile } from './detection.service.js';
import type { DetectionResponseDto } from './dto/detection-response.dto.js';

@Controller('detection')
export class DetectionController {
  constructor(private readonly detection: DetectionService) {}

  /**
   * POST /api/detection/analyze — multipart/form-data with one JPEG, PNG or WebP in "image".
   * Size limit: MAX_IMAGE_SIZE_MB (413 above it). See ErrorResponseDto for error bodies.
   */
  @Post('analyze')
  @HttpCode(200)
  @UseInterceptors(FileInterceptor('image'))
  analyze(@UploadedFile() file: UploadedImageFile | undefined): Promise<DetectionResponseDto> {
    return this.detection.analyze(file);
  }
}
