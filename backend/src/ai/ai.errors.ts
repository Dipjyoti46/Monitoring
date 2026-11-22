// Plain error classes (no NestJS imports) so the worker thread can use them too.
// Errors cross the worker boundary by `name`, so every class sets a unique one.

/** The model is not loaded yet (still loading, failed, or shut down). */
export class ModelNotReadyError extends Error {
  constructor(public readonly state: string) {
    super(`Florence-2 model is not ready (state: ${state})`);
    this.name = 'ModelNotReadyError';
  }
}

/** The caller asked for something the AI service cannot do (bad task / missing input). */
export class InvalidTaskRequestError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InvalidTaskRequestError';
  }
}

/** Florence-2 failed while running inference. */
export class InferenceError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'InferenceError';
  }
}

/** The request's deadline passed (while queued or between model calls). */
export class InferenceTimeoutError extends Error {
  constructor(message = 'Inference did not finish within the time limit') {
    super(message);
    this.name = 'InferenceTimeoutError';
  }
}

/** Too many requests are already queued for the model. */
export class ServiceBusyError extends Error {
  constructor(public readonly queued: number) {
    super(`The model is busy (${queued} request(s) queued)`);
    this.name = 'ServiceBusyError';
  }
}
