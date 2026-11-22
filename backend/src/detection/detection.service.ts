import {
  BadRequestException,
  Inject,
  Injectable,
  UnsupportedMediaTypeException,
} from '@nestjs/common';
import { performance } from 'node:perf_hooks';
import { ACCEPTED_IMAGE_TYPES, sniffImageType } from '../common/utils/image-type.js';
import { decodeImage } from '../common/utils/image.utils.js';
import { ACCESSORY_DETECTOR, type AccessoryDetector } from './accessory-detector.js';
import type { DetectionResponseDto } from './dto/detection-response.dto.js';

/** The parts of a multer upload this service uses (memory storage: nothing is on disk). */
export interface UploadedImageFile {
  buffer: Buffer;
  mimetype: string;
  size: number;
}

@Injectable()
export class DetectionService {
  constructor(@Inject(ACCESSORY_DETECTOR) private readonly detector: AccessoryDetector) {}

  /**
   * Validates an uploaded frame, runs the detector and builds the API response. The image only
   * ever exists in memory and is released when the request ends.
   */
  async analyze(file: UploadedImageFile | undefined): Promise<DetectionResponseDto> {
    const started = performance.now();
    if (!file || file.size === 0) {
      throw new BadRequestException({
        code: 'IMAGE_REQUIRED',
        message: 'Send the frame as multipart/form-data in a field named "image".',
      });
    }
    const accepted: readonly string[] = ACCEPTED_IMAGE_TYPES;
    if (!accepted.includes(file.mimetype) || !sniffImageType(file.buffer)) {
      throw new UnsupportedMediaTypeException({
        code: 'UNSUPPORTED_IMAGE_TYPE',
        message: `Only ${ACCEPTED_IMAGE_TYPES.join(', ')} images are accepted.`,
      });
    }

    const image = await decodeImage(file.buffer);
    const outcome = await this.detector.detect(image);

    return {
      success: true,
      status: outcome.status,
      personDetected: outcome.personDetected,
      accessoryDetected: outcome.accessoryDetected,
      category: outcome.category,
      confidence: null,
      detections: outcome.detections.map((d) => ({
        label: d.label,
        category: d.category,
        box: d.box,
        placement: d.placement,
        verifiedAs: d.verifiedAs,
      })),
      evidence: outcome.evidence,
      imageSize: { width: image.width, height: image.height },
      model: this.detector.modelName,
      processingTimeMs: Math.round(performance.now() - started),
      analyzedAt: new Date().toISOString(),
    };
  }
}
