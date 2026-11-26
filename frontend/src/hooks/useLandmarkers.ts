import { useEffect, useState } from 'react';
import type { LandmarkerKind, MediaPipeDelegate } from '../ai/mediapipe/landmark-types';
import { LandmarkerClient } from '../ai/mediapipe/landmarker-client';
import { findMediaPipeModel, loadRegistry } from '../ai/yolo/model-registry';
import { MEDIAPIPE } from '../config/monitoring-config';

export interface LandmarkerState {
  status: 'off' | 'loading' | 'ready' | 'error';
  client: LandmarkerClient | null;
  error: string | null;
}

const OFF: LandmarkerState = { status: 'off', client: null, error: null };

/** Loads one MediaPipe landmarker in its own worker while `enabled`; disposes it otherwise. */
function useLandmarker(
  kind: LandmarkerKind,
  enabled: boolean,
  delegate: MediaPipeDelegate | 'auto',
  modelId: string,
): LandmarkerState {
  const [state, setState] = useState<LandmarkerState>(OFF);

  useEffect(() => {
    if (!enabled) {
      setState(OFF);
      return;
    }
    let cancelled = false;
    let created: LandmarkerClient | null = null;
    setState({ status: 'loading', client: null, error: null });
    (async () => {
      try {
        const registry = await loadRegistry();
        created = await LandmarkerClient.create({
          kind,
          model: findMediaPipeModel(registry, modelId),
          delegate,
          runningMode: 'VIDEO',
          maxResults: MEDIAPIPE[kind].maxResults,
        });
        if (cancelled) {
          created.dispose();
          return;
        }
        setState({ status: 'ready', client: created, error: null });
      } catch (e) {
        if (!cancelled) setState({ status: 'error', client: null, error: e instanceof Error ? e.message : String(e) });
      }
    })();
    return () => {
      cancelled = true;
      created?.dispose();
    };
  }, [kind, enabled, delegate, modelId]);

  return state;
}

export function useLandmarkers(
  enabled: Record<LandmarkerKind, boolean>,
  delegate: MediaPipeDelegate | 'auto',
  poseModelId: string = MEDIAPIPE.pose.modelId,
): Record<LandmarkerKind, LandmarkerState> {
  return {
    face: useLandmarker('face', enabled.face, delegate, MEDIAPIPE.face.modelId),
    hand: useLandmarker('hand', enabled.hand, delegate, MEDIAPIPE.hand.modelId),
    pose: useLandmarker('pose', enabled.pose, delegate, poseModelId),
  };
}
