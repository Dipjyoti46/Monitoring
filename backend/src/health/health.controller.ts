import { Controller, Get, Inject, Res } from '@nestjs/common';
import type { Response } from 'express';
import { DATABASE } from '../database/database.module.js';
import type { DatabaseHandle } from '../database/database.js';

export interface HealthResponse {
  status: 'ok' | 'degraded';
  database: { status: 'up' | 'down'; driver: 'postgres' | 'pglite' };
  uptimeSeconds: number;
}

const DB_PING_TIMEOUT_MS = 2_000;

@Controller('health')
export class HealthController {
  constructor(@Inject(DATABASE) private readonly database: DatabaseHandle) {}

  /** GET /api/health: 200 when everything is up, 503 when the database is unreachable. */
  @Get()
  async check(@Res({ passthrough: true }) res: Response): Promise<HealthResponse> {
    const databaseUp = await this.pingDatabase();
    res.status(databaseUp ? 200 : 503);
    return {
      status: databaseUp ? 'ok' : 'degraded',
      database: { status: databaseUp ? 'up' : 'down', driver: this.database.driver },
      uptimeSeconds: Math.round(process.uptime()),
    };
  }

  private async pingDatabase(): Promise<boolean> {
    let timer: NodeJS.Timeout | undefined;
    try {
      await Promise.race([
        this.database.ping(),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error('timeout')), DB_PING_TIMEOUT_MS);
        }),
      ]);
      return true;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }
}
