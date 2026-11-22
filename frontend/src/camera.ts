export type CameraErrorCode =
  | 'PERMISSION_DENIED'
  | 'NOT_FOUND'
  | 'IN_USE'
  | 'INSECURE_CONTEXT'
  | 'UNSUPPORTED'
  | 'UNKNOWN';

export class CameraError extends Error {
  constructor(
    readonly code: CameraErrorCode,
    message: string,
  ) {
    super(message);
    this.name = 'CameraError';
  }
}

/** Translates getUserMedia failures into messages a user can act on. */
export function toCameraError(error: unknown): CameraError {
  const name = error instanceof DOMException || error instanceof Error ? error.name : '';
  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return new CameraError(
        'PERMISSION_DENIED',
        'Camera access was blocked. Allow the camera for this site in the browser address bar, then try again.',
      );
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return new CameraError('NOT_FOUND', 'No usable camera was found on this computer.');
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return new CameraError(
        'IN_USE',
        'The camera could not be started. Close other apps that may be using it (video calls, camera app) and try again.',
      );
    case 'SecurityError':
      return new CameraError(
        'INSECURE_CONTEXT',
        'The browser blocked camera access. Open the app over http://localhost or https.',
      );
    default:
      return new CameraError(
        'UNKNOWN',
        `The camera could not be started${error instanceof Error && error.message ? `: ${error.message}` : '.'}`,
      );
  }
}

/** Owns the webcam stream shown in a <video> element. */
export class Camera {
  private stream: MediaStream | null = null;

  constructor(
    private readonly video: HTMLVideoElement,
    /** Called if the camera stops on its own (unplugged, revoked permission, …). */
    private readonly onEnded: () => void,
  ) {}

  get isActive(): boolean {
    return this.stream !== null;
  }

  async start(): Promise<void> {
    if (this.stream) return;
    if (!window.isSecureContext) {
      throw new CameraError(
        'INSECURE_CONTEXT',
        'Camera access needs a secure page. Open the app over http://localhost or https.',
      );
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new CameraError('UNSUPPORTED', 'This browser does not support camera access.');
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      });
    } catch (error) {
      throw toCameraError(error);
    }
    this.stream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener('ended', () => {
        if (this.stream === stream) {
          this.stop();
          this.onEnded();
        }
      });
    }
    this.video.srcObject = stream;
    await this.video.play();
  }

  /** Stops every track, which turns the camera (and its indicator light) off. */
  stop(): void {
    const stream = this.stream;
    this.stream = null;
    stream?.getTracks().forEach((track) => track.stop());
    this.video.pause();
    this.video.srcObject = null;
  }
}
