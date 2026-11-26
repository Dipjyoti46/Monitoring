import { ConfigValidationError, parseAppConfig, redactDatabaseUrl } from './app.config.js';

const DB = 'postgres://app:secret@localhost:5432/proctoring';

describe('parseAppConfig', () => {
  it('applies defaults', () => {
    expect(parseAppConfig({ DATABASE_URL: DB })).toEqual({
      port: 3000,
      frontendOrigins: ['http://localhost:5173'],
      database: { url: DB, migrateOnStartup: true, poolSize: 10 },
    });
  });

  it('accepts an embedded PGlite database for development', () => {
    expect(parseAppConfig({ DATABASE_URL: 'pglite://.pglite' }).database.url).toBe(
      'pglite://.pglite',
    );
  });

  it('reads overrides', () => {
    const config = parseAppConfig({
      DATABASE_URL: DB,
      PORT: '4000',
      FRONTEND_ORIGIN: 'http://localhost:5173, https://exam.example.com',
      DB_MIGRATE_ON_STARTUP: 'false',
      DB_POOL_SIZE: '5',
    });
    expect(config.port).toBe(4000);
    expect(config.frontendOrigins).toEqual(['http://localhost:5173', 'https://exam.example.com']);
    expect(config.database).toMatchObject({ migrateOnStartup: false, poolSize: 5 });
  });

  it('reports every problem at once', () => {
    let error: unknown;
    try {
      parseAppConfig({ PORT: 'abc', FRONTEND_ORIGIN: 'localhost:5173/app', DB_POOL_SIZE: '0' });
    } catch (e) {
      error = e;
    }
    expect(error).toBeInstanceOf(ConfigValidationError);
    const problems = (error as ConfigValidationError).problems;
    expect(problems).toHaveLength(4);
    expect(problems.join('\n')).toMatch(/DATABASE_URL is required/);
  });

  it('rejects unsupported database URLs', () => {
    expect(() => parseAppConfig({ DATABASE_URL: 'mysql://x' })).toThrow(/must start with/);
  });
});

describe('redactDatabaseUrl', () => {
  it('hides the password', () => {
    expect(redactDatabaseUrl(DB)).toBe('postgres://app:***@localhost:5432/proctoring');
    expect(redactDatabaseUrl('pglite://.pglite')).toBe('pglite://.pglite');
  });
});
