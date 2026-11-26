import type { INestApplication } from '@nestjs/common';
import { appConfig, type AppConfigType } from './config/app.config.js';

/** HTTP-level setup shared by main.ts and the e2e tests. */
export function configureApp(app: INestApplication): AppConfigType {
  const config = app.get<AppConfigType>(appConfig.KEY);
  app.setGlobalPrefix('api');
  app.enableCors({
    origin: config.frontendOrigins,
    methods: ['GET', 'POST', 'PATCH', 'DELETE'],
  });
  return config;
}
