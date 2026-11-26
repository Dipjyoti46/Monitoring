/**
 * Database schema (spec section 10). Change it here, then run `npm run db:generate` to create a
 * migration in drizzle/. Raw webcam footage is never stored: events carry structured metadata only.
 */
import {
  index,
  integer,
  jsonb,
  pgEnum,
  pgTable,
  real,
  text,
  timestamp,
  uniqueIndex,
  uuid,
} from 'drizzle-orm/pg-core';

export const userRole = pgEnum('user_role', ['admin', 'reviewer', 'candidate']);
export const sessionType = pgEnum('session_type', ['exam', 'interview', 'assessment']);
export const sessionStatus = pgEnum('session_status', [
  'created',
  'active',
  'paused',
  'completed',
  'cancelled',
]);
export const evidenceQuality = pgEnum('evidence_quality', ['low', 'medium', 'high']);
/** Events are never verdicts: a human reviewer confirms or dismisses each one. */
export const reviewStatus = pgEnum('review_status', ['pending', 'confirmed', 'dismissed']);

const createdAt = () => timestamp('created_at', { withTimezone: true }).notNull().defaultNow();

export const users = pgTable('users', {
  id: uuid('id').primaryKey().defaultRandom(),
  name: text('name').notNull(),
  email: text('email').notNull().unique(),
  role: userRole('role').notNull().default('candidate'),
  createdAt: createdAt(),
});

export const candidates = pgTable('candidates', {
  id: uuid('id').primaryKey().defaultRandom(),
  userId: uuid('user_id')
    .notNull()
    .references(() => users.id, { onDelete: 'cascade' }),
  candidateReference: text('candidate_reference').notNull().unique(),
  createdAt: createdAt(),
});

export const monitoringSessions = pgTable(
  'monitoring_sessions',
  {
    id: uuid('id').primaryKey().defaultRandom(),
    candidateId: uuid('candidate_id')
      .notNull()
      .references(() => candidates.id, { onDelete: 'cascade' }),
    sessionType: sessionType('session_type').notNull(),
    status: sessionStatus('status').notNull().default('created'),
    startedAt: timestamp('started_at', { withTimezone: true }),
    endedAt: timestamp('ended_at', { withTimezone: true }),
    createdAt: createdAt(),
  },
  (t) => [index('monitoring_sessions_candidate_idx').on(t.candidateId)],
);

export const monitoringEvents = pgTable(
  'monitoring_events',
  {
    id: uuid('id').primaryKey().defaultRandom(),
    sessionId: uuid('session_id')
      .notNull()
      .references(() => monitoringSessions.id, { onDelete: 'cascade' }),
    /** e.g. ADDITIONAL_PERSON_DETECTED, PHONE_IN_HAND. Text, so new event types need no migration. */
    eventType: text('event_type').notNull(),
    startedAt: timestamp('started_at', { withTimezone: true }).notNull(),
    endedAt: timestamp('ended_at', { withTimezone: true }),
    durationMs: integer('duration_ms'),
    /** Model score when one exists; null otherwise (never invented). */
    confidence: real('confidence'),
    evidenceQuality: evidenceQuality('evidence_quality'),
    reviewStatus: reviewStatus('review_status').notNull().default('pending'),
    metadata: jsonb('metadata').$type<Record<string, unknown>>().notNull().default({}),
    createdAt: createdAt(),
  },
  (t) => [index('monitoring_events_session_time_idx').on(t.sessionId, t.startedAt)],
);

export const modelConfigurations = pgTable(
  'model_configurations',
  {
    id: uuid('id').primaryKey().defaultRandom(),
    modelName: text('model_name').notNull(),
    modelVersion: text('model_version').notNull(),
    modelFormat: text('model_format').notNull(),
    configuration: jsonb('configuration').$type<Record<string, unknown>>().notNull().default({}),
    createdAt: createdAt(),
  },
  (t) => [
    uniqueIndex('model_configurations_version_idx').on(t.modelName, t.modelVersion, t.modelFormat),
  ],
);
