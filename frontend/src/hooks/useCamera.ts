import { useCallback, useEffect, useRef, useState } from 'react';
import { CAMERA_CONSTRAINTS } from '../config/monitoring-config';

export type CameraState = 'off' | 'requesting' | 'on' | 'error';

/** Turns getUserMedia failures into messages a candidate can act on. */
export function describeCameraError(error: unknown): string {
  const name = error instanceof DOMException || error instanceof Error ? error.name : '';
  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'Camera access was blocked. Allow the camera for this site in the browser address bar, then try again.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No usable camera was found on this computer.';
    case 'NotReadableError':
    case 'AbortError':
      return 'The camera could not be started. Close other apps that may be using it (video calls, camera app) and try again.';
    case 'SecurityError':
      return 'The browser blocked camera access. Open the app over https (or http://localhost).';
    default:
      return 'The camera could not be started.';
  }
}

/**
 * Owns the webcam stream for a <video> element. Stopping ends every track (camera light off).
 * `constraints` apply when the camera starts (a running camera keeps its resolution).
 */
export function useCamera(constraints: MediaTrackConstraints = CAMERA_CONSTRAINTS) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [state, setState] = useState<CameraState>('off');
  const [error, setError] = useState<string | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setState('off');
  }, []);

  const start = useCallback(async () => {
    if (streamRef.current) return;
    setError(null);
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setState('error');
      setError('Camera access needs a secure page (https or http://localhost) and a supported browser.');
      return;
    }
    setState('requesting');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: constraints });
      streamRef.current = stream;
      for (const track of stream.getVideoTracks()) {
        track.addEventListener('ended', () => {
          if (streamRef.current !== stream) return;
          stop();
          setState('error');
          setError('The camera stopped (unplugged, or permission was revoked).');
        });
      }
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
      }
      setState('on');
    } catch (e) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setState('error');
      setError(describeCameraError(e));
    }
  }, [stop, constraints]);

  // Release the camera when the component unmounts or the page goes away.
  useEffect(() => {
    window.addEventListener('pagehide', stop);
    return () => {
      window.removeEventListener('pagehide', stop);
      stop();
    };
  }, [stop]);

  return { videoRef, state, error, start, stop };
}
