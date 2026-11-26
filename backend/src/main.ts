import 'reflect-metadata';
import { Logger } from '@nestjs/common';
import { NestFactory } from '@nestjs/core';
import { AppModule } from './app.module.js';
import { configureApp } from './app.setup.js';

async function bootstrap(): Promise<void> {
  const app = await NestFactory.create(AppModule);
  const config = configureApp(app);
  // Closes the database pool cleanly on SIGINT/SIGTERM.
  app.enableShutdownHooks();

  await app.listen(config.port);
  Logger.log(
    `Listening on http://localhost:${config.port}/api (CORS: ${config.frontendOrigins.join(', ')})`,
    'Bootstrap',
  );
}

await bootstrap();
