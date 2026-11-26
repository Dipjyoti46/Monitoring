import { useEffect, useState } from 'react';
import { findModel, findVariant, loadRegistry } from '../ai/yolo/model-registry';
import type { DecodeOptions, ExecutionProviderPreference } from '../ai/yolo/types';
import { YoloDetector } from '../ai/yolo/yolo-detector';

export type DetectorStatus = 'off' | 'loading' | 'ready' | 'error';

export interface DetectorSettings {
  modelId: string;
  variantId: string;
  executionProvider: ExecutionProviderPreference;
  decode: DecodeOptions;
}

/**
 * Loads a YOLO model into a worker; reloads when the settings change; disposes on unmount.
 * `null` settings mean the module is switched off: nothing is loaded.
 */
export function useYoloDetector(settings: DetectorSettings | null) {
  const [status, setStatus] = useState<DetectorStatus>(settings ? 'loading' : 'off');
  const [detector, setDetector] = useState<YoloDetector | null>(null);
  const [error, setError] = useState<string | null>(null);
  const enabled = settings !== null;
  const modelId = settings?.modelId;
  const variantId = settings?.variantId;
  const executionProvider = settings?.executionProvider;
  const decodeKey = JSON.stringify(settings?.decode ?? null);

  useEffect(() => {
    setDetector(null);
    setError(null);
    if (!enabled || !modelId || !variantId || !executionProvider) {
      setStatus('off');
      return;
    }
    let cancelled = false;
    let created: YoloDetector | null = null;
    setStatus('loading');
    (async () => {
      try {
        const registry = await loadRegistry();
        const model = findModel(registry, modelId);
        const variant = findVariant(model, variantId);
        created = await YoloDetector.create({
          model,
          variant,
          executionProvider,
          decode: JSON.parse(decodeKey) as DecodeOptions,
        });
        if (cancelled) {
          created.dispose();
          return;
        }
        setDetector(created);
        setStatus('ready');
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        setStatus('error');
      }
    })();
    return () => {
      cancelled = true;
      created?.dispose();
    };
  }, [enabled, modelId, variantId, executionProvider, decodeKey]);

  return { status, detector, error };
}
