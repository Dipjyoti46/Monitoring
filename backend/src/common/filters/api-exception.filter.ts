import {
  Catch,
  HttpException,
  HttpStatus,
  Logger,
  type ArgumentsHost,
  type ExceptionFilter,
} from '@nestjs/common';
import type { Response } from 'express';
import {
  InferenceError,
  InferenceTimeoutError,
  ModelNotReadyError,
  ServiceBusyError,
} from '../../ai/ai.errors.js';
import type { ErrorResponseDto } from '../../detection/dto/detection-response.dto.js';
import { InvalidImageError } from '../utils/image.utils.js';

interface Mapped {
  status: number;
  code: string;
  message: string;
  retryAfterSeconds?: number;
}

const CODE_BY_STATUS: Record<number, string> = {
  400: 'BAD_REQUEST',
  404: 'NOT_FOUND',
  405: 'METHOD_NOT_ALLOWED',
  413: 'IMAGE_TOO_LARGE',
  415: 'UNSUPPORTED_IMAGE_TYPE',
  429: 'TOO_MANY_REQUESTS',
};

/**
 * Formats every error as `{ success: false, status: "ERROR", error: { code, message } }`.
 * Messages for 5xx errors are generic; details (stack traces, file paths) only go to the log.
 */
@Catch()
export class ApiExceptionFilter implements ExceptionFilter {
  private readonly logger = new Logger('ApiError');

  catch(exception: unknown, host: ArgumentsHost): void {
    const response = host.switchToHttp().getResponse<Response>();
    const mapped = this.map(exception);
    if (mapped.status >= 500 && !(exception instanceof HttpException)) {
      const detail =
        exception instanceof Error ? (exception.stack ?? exception.message) : String(exception);
      if (exception instanceof ModelNotReadyError || exception instanceof ServiceBusyError) {
        this.logger.warn(mapped.message);
      } else {
        this.logger.error(`${mapped.code}: ${detail}`);
      }
    }
    if (mapped.retryAfterSeconds)
      response.setHeader('Retry-After', String(mapped.retryAfterSeconds));
    const body: ErrorResponseDto = {
      success: false,
      status: 'ERROR',
      error: { code: mapped.code, message: mapped.message },
    };
    response.status(mapped.status).json(body);
  }

  private map(exception: unknown): Mapped {
    if (exception instanceof InvalidImageError) {
      return { status: 400, code: 'INVALID_IMAGE', message: exception.message };
    }
    if (exception instanceof ModelNotReadyError) {
      return {
        status: 503,
        code: 'MODEL_NOT_READY',
        message: `The model is not ready yet (${exception.state}).`,
        retryAfterSeconds: 5,
      };
    }
    if (exception instanceof ServiceBusyError) {
      return {
        status: 503,
        code: 'BUSY',
        message: 'The model is busy with other frames. Try again shortly.',
        retryAfterSeconds: 2,
      };
    }
    if (exception instanceof InferenceTimeoutError) {
      return { status: 504, code: 'INFERENCE_TIMEOUT', message: 'Inference took too long.' };
    }
    if (exception instanceof InferenceError) {
      return { status: 500, code: 'INFERENCE_FAILED', message: 'The model failed on this frame.' };
    }
    if (exception instanceof HttpException) {
      const status = exception.getStatus();
      const body = exception.getResponse();
      let code = CODE_BY_STATUS[status] ?? HttpStatus[status] ?? 'HTTP_ERROR';
      let message = exception.message;
      if (typeof body === 'object' && body !== null) {
        const record = body as Record<string, unknown>;
        if (typeof record.code === 'string') code = record.code;
        if (typeof record.message === 'string') message = record.message;
        else if (Array.isArray(record.message)) message = record.message.join('; ');
      }
      if (status === 413)
        message = 'The image is larger than the upload limit (MAX_IMAGE_SIZE_MB).';
      if (status >= 500) message = 'Unexpected server error.';
      return { status, code, message };
    }
    return { status: 500, code: 'INTERNAL_ERROR', message: 'Unexpected server error.' };
  }
}
