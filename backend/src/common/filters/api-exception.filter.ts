import {
  Catch,
  HttpException,
  HttpStatus,
  Logger,
  type ArgumentsHost,
  type ExceptionFilter,
} from '@nestjs/common';
import type { Response } from 'express';

/** Body of every error response from the API. */
export interface ErrorResponseDto {
  success: false;
  error: { code: string; message: string };
}

/**
 * Formats every error as `{ success: false, error: { code, message } }`. 5xx messages are
 * generic; details (stack traces, file paths, SQL) only go to the server log.
 */
@Catch()
export class ApiExceptionFilter implements ExceptionFilter {
  private readonly logger = new Logger('ApiError');

  catch(exception: unknown, host: ArgumentsHost): void {
    const response = host.switchToHttp().getResponse<Response>();
    let status = HttpStatus.INTERNAL_SERVER_ERROR;
    let code = 'INTERNAL_ERROR';
    let message = 'Unexpected server error.';

    if (exception instanceof HttpException) {
      status = exception.getStatus();
      code = HttpStatus[status] ?? 'HTTP_ERROR';
      message = exception.message;
      const body = exception.getResponse();
      if (typeof body === 'object' && body !== null) {
        const record = body as Record<string, unknown>;
        if (typeof record.code === 'string') code = record.code;
        if (typeof record.message === 'string') message = record.message;
        else if (Array.isArray(record.message)) message = record.message.join('; ');
      }
      if (status >= 500) message = 'Unexpected server error.';
    }

    if (status >= 500) {
      const detail =
        exception instanceof Error ? (exception.stack ?? exception.message) : String(exception);
      this.logger.error(`${code}: ${detail}`);
    }
    const body: ErrorResponseDto = { success: false, error: { code, message } };
    response.status(status).json(body);
  }
}
