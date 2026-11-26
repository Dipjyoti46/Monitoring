import { Global, Inject, Logger, Module, type OnApplicationShutdown } from '@nestjs/common';
import { appConfig, redactDatabaseUrl, type AppConfigType } from '../config/app.config.js';
import { createDatabase, type DatabaseHandle } from './database.js';

/** Injection token for the DatabaseHandle. */
export const DATABASE = Symbol('DATABASE');

@Global()
@Module({
  providers: [
    {
      provide: DATABASE,
      inject: [appConfig.KEY],
      useFactory: async (config: AppConfigType): Promise<DatabaseHandle> => {
        const logger = new Logger('Database');
        const handle = createDatabase(config.database);
        logger.log(`Using ${handle.driver} (${redactDatabaseUrl(config.database.url)})`);
        if (config.database.migrateOnStartup) {
          try {
            await handle.migrate();
            logger.log('Migrations up to date');
          } catch (error) {
            await handle.close().catch(() => undefined);
            throw new Error(
              `Could not migrate the database at ${redactDatabaseUrl(config.database.url)}: ` +
                (error instanceof Error ? error.message : String(error)),
              { cause: error },
            );
          }
        }
        return handle;
      },
    },
  ],
  exports: [DATABASE],
})
export class DatabaseModule implements OnApplicationShutdown {
  constructor(@Inject(DATABASE) private readonly database: DatabaseHandle) {}

  async onApplicationShutdown(): Promise<void> {
    await this.database.close();
  }
}
