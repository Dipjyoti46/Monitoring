import type { BackendStatus } from '../hooks/useBackendHealth';
import type { CameraState } from '../hooks/useCamera';
import type { DetectorStatus } from '../hooks/useYoloDetector';
import { StatusPill, type PillTone } from './StatusPill';

interface HeaderProps {
  backend: BackendStatus;
  camera: CameraState;
  model: { status: DetectorStatus; detail: string };
}

const BACKEND: Record<BackendStatus, [PillTone, string]> = {
  connecting: ['pending', 'connecting…'],
  online: ['ok', 'connected'],
  degraded: ['error', 'database down'],
  offline: ['error', 'offline'],
};

const CAMERA: Record<CameraState, [PillTone, string]> = {
  off: ['neutral', 'off'],
  requesting: ['pending', 'requesting…'],
  on: ['ok', 'on'],
  error: ['error', 'error'],
};

export function Header({ backend, camera, model }: HeaderProps) {
  const modelTone: PillTone = model.status === 'ready' ? 'ok' : model.status === 'loading' ? 'pending' : 'error';
  return (
    <header className="app-header">
      <div className="brand">
        <h1>AI Proctoring Monitor</h1>
        <dl className="session-meta">
          <dt>Candidate</dt>
          <dd>—</dd>
          <dt>Session</dt>
          <dd>not started</dd>
        </dl>
      </div>
      <div className="pills">
        <StatusPill label="Camera" value={CAMERA[camera][1]} tone={CAMERA[camera][0]} />
        <StatusPill label="AI model" value={model.detail} tone={modelTone} />
        <StatusPill label="Backend" value={BACKEND[backend][1]} tone={BACKEND[backend][0]} />
      </div>
    </header>
  );
}
