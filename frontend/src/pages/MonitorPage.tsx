import { useEffect, useMemo, useRef, useState } from 'react';
import { sceneBoxes } from '../ai/analysis/face-presence';
import {
  HeadphoneHold,
  headCropRegion,
  headphoneCheck,
  mergeResults,
  tellsDevicesApart,
  untypedAsDevice,
  type HeadphoneCheck,
} from '../ai/analysis/headphones';
import { EvidenceRecorder } from '../ai/evidence/evidence-recorder';
import type { LandmarkerKind, MediaPipeDelegate, NormalizedBox } from '../ai/mediapipe/landmark-types';
import { FaceTracker, summarizePose } from '../ai/mediapipe/summaries';
import { findModel, loadRegistry, type ModelVariant } from '../ai/yolo/model-registry';
import type { DetectionResult, ExecutionProviderPreference } from '../ai/yolo/types';
import { ConsentNotice } from '../components/ConsentNotice';
import { EarCheckDialog, type EarCheckRecord, type FaceSnapshot } from '../components/EarCheckDialog';
import { EarCheckList } from '../components/EarCheckList';
import { Header } from '../components/Header';
import { MonitoringPanel } from '../components/MonitoringPanel';
import { WebcamView, type OverlayLayers } from '../components/WebcamView';
import {
  GENERAL_DETECTION,
  CAMERA_RESOLUTIONS,
  HEADPHONE_CHOICES,
  type CameraResolution,
  HEADPHONE_DETECTION,
  MEDIAPIPE,
  type HeadphoneChoiceId,
} from '../config/monitoring-config';
import { useBackendHealth } from '../hooks/useBackendHealth';
import { useCamera } from '../hooks/useCamera';
import { useLandmarkers } from '../hooks/useLandmarkers';
import { useMonitoring, type MonitoringTask, type TaskValues } from '../hooks/useMonitoring';
import { useYoloDetector } from '../hooks/useYoloDetector';
import { loadJsonPreference, loadPreference, saveJsonPreference, savePreference } from '../utils/preferences';

const KINDS: LandmarkerKind[] = ['face', 'hand', 'pose'];
/** Optional modules: the MediaPipe landmarkers and the (experimental) headphone detector. */
type ModuleId = LandmarkerKind | 'headphones';
const MODULES: ModuleId[] = [...KINDS, 'headphones'];
/** YOLO runs every ~400 ms; an older result no longer describes the scene. */
const YOLO_SCENE_MAX_AGE_MS = 1_500;
const MODULE_NAMES: Record<ModuleId, string> = {
  face: 'Face',
  hand: 'Hands',
  pose: 'Body pose',
  headphones: 'Headphones (experimental)',
};
const LAYER_NAMES: Record<ModuleId, string> = {
  face: 'Face landmarks',
  hand: 'Hand landmarks',
  pose: 'Body pose',
  headphones: 'Headphones and the area checked',
};

type Intervals = { yolo: number } & Record<ModuleId, number>;
const DEFAULT_INTERVALS: Intervals = {
  yolo: GENERAL_DETECTION.defaultIntervalMs,
  face: MEDIAPIPE.face.defaultIntervalMs,
  hand: MEDIAPIPE.hand.defaultIntervalMs,
  pose: MEDIAPIPE.pose.defaultIntervalMs,
  headphones: HEADPHONE_DETECTION.defaultIntervalMs,
};
const INTERVAL_CHOICES: Record<keyof Intervals, number[]> = {
  yolo: [250, 400, 500, 1000],
  face: [100, 150, 200, 500],
  hand: [100, 200, 250, 500],
  pose: [250, 400, 500, 1000],
  headphones: [250, 500, 1000, 2000],
};
const ALL_ON: Record<ModuleId, boolean> = { face: true, hand: true, pose: true, headphones: true };

export function MonitorPage() {
  const backend = useBackendHealth();
  const [cameraResolution, setCameraResolution] = useState<CameraResolution>(() => {
    const saved = loadPreference('cameraResolution', '640x480');
    return saved in CAMERA_RESOLUTIONS ? (saved as CameraResolution) : '640x480';
  });
  const camera = useCamera(CAMERA_RESOLUTIONS[cameraResolution]);
  const [consent, setConsent] = useState(false);

  // --- settings (per-browser preferences) ---
  const [variants, setVariants] = useState<ModelVariant[]>([]);
  const [variantId, setVariantId] = useState(() => loadPreference('variant', GENERAL_DETECTION.defaultVariant));
  const [executionProvider, setExecutionProvider] = useState<ExecutionProviderPreference>(() =>
    loadPreference('executionProvider', GENERAL_DETECTION.defaultExecutionProvider),
  );
  const [mediapipeDelegate, setMediapipeDelegate] = useState<MediaPipeDelegate | 'auto'>(() =>
    loadPreference('mediapipeDelegate', MEDIAPIPE.delegate),
  );
  const [intervals, setIntervals] = useState<Intervals>(() => loadJsonPreference('intervals', DEFAULT_INTERVALS));
  // Saved preferences are merged over these defaults, so new modules start switched on.
  const [modules, setModules] = useState<Record<ModuleId, boolean>>(() => loadJsonPreference('modules', ALL_ON));
  const [layers, setLayers] = useState<OverlayLayers>(() => loadJsonPreference('layers', ALL_ON));
  const [headphoneChoice, setHeadphoneChoice] = useState<HeadphoneChoiceId>(() => {
    const saved = loadPreference('headphoneModels', HEADPHONE_DETECTION.defaultChoice);
    return HEADPHONE_CHOICES.some((c) => c.id === saved) ? saved : HEADPHONE_DETECTION.defaultChoice;
  });

  useEffect(() => {
    loadRegistry()
      .then((registry) => setVariants(findModel(registry, GENERAL_DETECTION.modelId).variants))
      .catch(() => setVariants([]));
  }, []);

  // --- models (each in its own worker) ---
  const detectorSettings = useMemo(
    () => ({ modelId: GENERAL_DETECTION.modelId, variantId, executionProvider, decode: GENERAL_DETECTION.decode }),
    [variantId, executionProvider],
  );
  const yolo = useYoloDetector(detectorSettings);
  const landmarkers = useLandmarkers(modules, mediapipeDelegate);
  // One or two headphone models (each in its own worker), on the same head crop.
  const [modelA, modelB] = HEADPHONE_CHOICES.find((c) => c.id === headphoneChoice)!.models as ReadonlyArray<{
    id: string;
    variant: string;
    classMinScores?: Readonly<Record<string, number>>;
  }>;
  const headphoneModelA = modelA.id;
  const headphoneModelB = modelB?.id;
  // Each model at the input size it was trained at (v1/v2 416, v3 640).
  const headphoneSettings = (model: (typeof modelA) | undefined) =>
    modules.headphones && model
      ? {
          modelId: model.id,
          variantId: model.variant,
          executionProvider,
          // A model's own per-class thresholds (v5 alone: earbuds from 0.2).
          decode: { ...HEADPHONE_DETECTION.decode, classMinScores: model.classMinScores },
        }
      : null;
  const headphonesA = useYoloDetector(
    useMemo(() => headphoneSettings(modelA), [modules.headphones, modelA, executionProvider]),
  );
  const headphonesB = useYoloDetector(
    useMemo(() => headphoneSettings(modelB), [modules.headphones, modelB, executionProvider]),
  );
  const headphoneLoaders = headphoneModelB ? [headphonesA, headphonesB] : [headphonesA];

  // Task functions are rebuilt only when their model changes, so changing an interval or loading
  // another model does not restart the others.
  const yoloDetector = yolo.detector;
  const faceClient = landmarkers.face.client;
  const handClient = landmarkers.hand.client;
  const poseClient = landmarkers.pose.client;
  const headphoneDetectorA = headphonesA.detector;
  const headphoneDetectorB = headphonesB.detector;
  const needsSecondHeadphoneModel = Boolean(headphoneModelB);

  // Latest YOLO frame, shared with the face task: a face only counts as a person in the room if a
  // detected person contains it (photos and phones held up do not), and faces inside a detected
  // phone/laptop/monitor are reported as on a screen.
  const latestYolo = useRef<{ result: DetectionResult; at: number } | null>(null);
  // Latest candidate face, shared with the headphone task: it checks a crop around this head.
  const latestFace = useRef<{ box: NormalizedBox; at: number } | null>(null);
  // The same face with landmarks and head yaw, for the ear check.
  const faceSnapshot = useRef<FaceSnapshot | null>(null);
  // While an ear check runs it uses the headphone models; the live headphone task pauses.
  const earCheckActive = useRef(false);

  const tasks = useMemo(() => {
    const list: MonitoringTask[] = [];
    if (yoloDetector) {
      list.push({
        id: 'yolo',
        intervalMs: intervals.yolo,
        runsOn: yoloDetector.executionProvider === 'webgpu' ? 'GPU' : 'CPU',
        run: async (video) => {
          const value = await yoloDetector.detect(video);
          latestYolo.current = { result: value, at: performance.now() };
          return { value, inferenceMs: value.timings.inferenceMs };
        },
      });
    }
    if (faceClient) {
      const tracker = new FaceTracker();
      list.push({
        id: 'face',
        intervalMs: intervals.face,
        runsOn: faceClient.delegate,
        run: async (video) => {
          const frame = await faceClient.detect(video);
          if (frame.result.kind !== 'face') throw new Error('Unexpected face result');
          const now = performance.now();
          // Without a recent YOLO frame, faces are not flagged (no proof either way).
          const yoloFrame = latestYolo.current;
          const scene =
            yoloFrame && now - yoloFrame.at < YOLO_SCENE_MAX_AGE_MS
              ? sceneBoxes(yoloFrame.result.detections, yoloFrame.result.frameSize)
              : null;
          const value: TaskValues['face'] = { frame, summary: tracker.update(frame.result, scene, now) };
          const primary = value.summary.primary;
          latestFace.current = primary ? { box: primary.box, at: now } : null;
          // For the ear check: the candidate's landmarks (ear positions) and smoothed head yaw.
          const index = primary ? value.summary.faces.findIndex((f) => f.trackId === primary.trackId) : -1;
          faceSnapshot.current = {
            at: now,
            yaw: primary ? primary.headPose.yaw : null,
            landmarks: index >= 0 ? frame.result.faces[index].landmarks : null,
            box: primary ? primary.box : null,
          };
          return { value, inferenceMs: frame.inferenceMs };
        },
      });
    }
    // Starts once every chosen headphone model is loaded.
    const headphoneDetectors = needsSecondHeadphoneModel
      ? headphoneDetectorA && headphoneDetectorB
        ? [headphoneDetectorA, headphoneDetectorB]
        : []
      : headphoneDetectorA
        ? [headphoneDetectorA]
        : [];
    if (headphoneDetectors.length > 0) {
      const hold = new HeadphoneHold(HEADPHONE_DETECTION.holdMs);
      const typed = tellsDevicesApart(headphoneDetectors);
      let last: HeadphoneCheck = { status: 'no-face' };
      list.push({
        id: 'headphones',
        intervalMs: intervals.headphones,
        runsOn: headphoneDetectors[0].executionProvider === 'webgpu' ? 'GPU' : 'CPU',
        run: async (video) => {
          if (earCheckActive.current) return { value: last, inferenceMs: null };
          // Only the candidate's head is checked; without a recent face there is nothing to crop.
          const face = latestFace.current;
          const region =
            face && performance.now() - face.at < HEADPHONE_DETECTION.faceMaxAgeMs
              ? headCropRegion(face.box, { width: video.videoWidth, height: video.videoHeight })
              : null;
          if (!region) {
            last = hold.update({ status: 'no-face' }, performance.now());
            return { value: last, inferenceMs: null };
          }
          // Every chosen model on the same crop, in parallel (separate workers); found by any = found.
          const results = await Promise.all(headphoneDetectors.map((d) => d.detect(video, region)));
          // Always merged: also removes duplicate boxes within one result (the fused v1 + v3 model).
          const result = mergeResults(untypedAsDevice(results, headphoneDetectors));
          last = hold.update(headphoneCheck(result, typed), performance.now());
          return { value: last, inferenceMs: result.timings.inferenceMs };
        },
      });
    }
    if (handClient) {
      list.push({
        id: 'hand',
        intervalMs: intervals.hand,
        runsOn: handClient.delegate,
        run: async (video) => {
          const frame = await handClient.detect(video);
          return { value: { frame }, inferenceMs: frame.inferenceMs };
        },
      });
    }
    if (poseClient) {
      list.push({
        id: 'pose',
        intervalMs: intervals.pose,
        runsOn: poseClient.delegate,
        run: async (video) => {
          const frame = await poseClient.detect(video);
          if (frame.result.kind !== 'pose') throw new Error('Unexpected pose result');
          const summary = summarizePose(frame.result, frame.frameSize.width / frame.frameSize.height);
          return { value: { frame, summary }, inferenceMs: frame.inferenceMs };
        },
      });
    }
    return list;
    // Deliberately not depending on `intervals`: tasksWithIntervals below applies them, and
    // useMonitoring updates running tasks in place instead of restarting them.
  }, [yoloDetector, faceClient, handClient, poseClient, headphoneDetectorA, headphoneDetectorB, needsSecondHeadphoneModel]);

  const tasksWithIntervals = useMemo(
    () => tasks.map((t) => ({ ...t, intervalMs: intervals[t.id] })) as MonitoringTask[],
    [tasks, intervals],
  );
  const monitoring = useMonitoring(camera.videoRef, tasksWithIntervals);

  // --- header summary of every model ---
  const enabledKinds = KINDS.filter((k) => modules[k]);
  const statuses = [
    yolo.status,
    ...enabledKinds.map((k) => landmarkers[k].status),
    ...(modules.headphones ? headphoneLoaders.map((h) => h.status) : []),
  ];
  const ready = statuses.filter((s) => s === 'ready').length;
  const devices = new Set(tasks.map((t) => t.runsOn));
  const modelStatus = statuses.includes('error') ? 'error' : statuses.includes('loading') ? 'loading' : 'ready';
  const modelDetail =
    modelStatus === 'error'
      ? `${ready}/${statuses.length} ready (error)`
      : modelStatus === 'loading'
        ? `${ready}/${statuses.length} loading…`
        : `${ready}/${statuses.length} ready · ${[...devices].sort().join('+')}`;
  const modelErrors = [
    yolo.error && `People & phones: ${yolo.error}`,
    ...enabledKinds.map((k) => landmarkers[k].error && `${MODULE_NAMES[k]}: ${landmarkers[k].error}`),
    ...(modules.headphones ? headphoneLoaders.map((h) => h.error && `${MODULE_NAMES.headphones}: ${h.error}`) : []),
  ].filter(Boolean);

  const connections = useMemo(
    () => ({ face: faceClient?.connections, hand: handClient?.connections, pose: poseClient?.connections }),
    [faceClient, handClient, poseClient],
  );

  const cameraOn = camera.state === 'on';
  const stopCamera = () => {
    monitoring.stop();
    camera.stop();
  };

  // --- ear check: evidence frames (10 s rolling while monitoring), the pop-up, its records ---
  const [recorder] = useState(() => new EvidenceRecorder(() => camera.videoRef.current));
  const [earChecks, setEarChecks] = useState<EarCheckRecord[]>([]);
  const [earCheckOpen, setEarCheckOpen] = useState(false);
  const [earCheckOnStart, setEarCheckOnStart] = useState(() => loadPreference('earCheckOnStart', 'yes') === 'yes');
  const headphoneDetectorList = [headphoneDetectorA, ...(needsSecondHeadphoneModel ? [headphoneDetectorB] : [])];
  const earCheckReady =
    monitoring.state === 'running' && Boolean(faceClient) && headphoneDetectorList.every((d) => d !== null);
  const autoChecked = useRef(false);
  useEffect(() => {
    // The rolling 10 s runs while the camera is on, so "10 s before" exists even for a check that
    // opens as soon as monitoring starts. It is memory only and discarded continuously.
    if (cameraOn) recorder.start();
    else recorder.stop();
  }, [cameraOn, recorder]);
  useEffect(() => {
    if (monitoring.state === 'stopped') autoChecked.current = false;
  }, [monitoring.state]);
  useEffect(() => () => recorder.stop(), [recorder]);
  useEffect(() => {
    // The pop-up opens by itself once per monitoring session (setting), when everything is ready.
    if (earCheckReady && earCheckOnStart && !autoChecked.current) {
      autoChecked.current = true;
      setEarCheckOpen(true);
    }
  }, [earCheckReady, earCheckOnStart]);
  useEffect(() => {
    earCheckActive.current = earCheckOpen;
  }, [earCheckOpen]);
  const updateIntervals = (key: keyof Intervals, value: number) => {
    const next = { ...intervals, [key]: value };
    setIntervals(next);
    saveJsonPreference('intervals', next);
  };

  return (
    <>
      <Header backend={backend.status} camera={camera.state} model={{ status: modelStatus, detail: modelDetail }} />
      <main className="layout">
        <section className="panel camera-panel" aria-labelledby="camera-heading">
          <h2 id="camera-heading">Webcam</h2>
          {!cameraOn && <ConsentNotice accepted={consent} onChange={setConsent} />}
          <WebcamView
            videoRef={camera.videoRef}
            snapshot={monitoring.snapshot}
            active={cameraOn}
            layers={layers}
            connections={connections}
          />

          <div className="controls" role="group" aria-label="Camera">
            <button
              type="button"
              className="primary"
              disabled={!consent || cameraOn || camera.state === 'requesting'}
              onClick={() => void camera.start()}
            >
              Start Camera
            </button>
            <button type="button" disabled={!cameraOn} onClick={stopCamera}>
              Stop Camera
            </button>
          </div>
          <div className="controls" role="group" aria-label="Monitoring">
            <button
              type="button"
              className="primary"
              disabled={!cameraOn || tasks.length === 0 || monitoring.state === 'running'}
              onClick={monitoring.start}
            >
              {monitoring.state === 'paused' ? 'Resume Monitoring' : 'Start Monitoring'}
            </button>
            <button type="button" disabled={monitoring.state !== 'running'} onClick={monitoring.pause}>
              Pause Monitoring
            </button>
            <button type="button" disabled={monitoring.state === 'stopped'} onClick={monitoring.stop}>
              Stop Monitoring
            </button>
            <button
              type="button"
              disabled={!earCheckReady || earCheckOpen}
              title={earCheckReady ? undefined : 'Needs monitoring running with the Face and Headphones modules'}
              onClick={() => setEarCheckOpen(true)}
            >
              Check ears
            </button>
          </div>
          {earCheckOpen && (
            <EarCheckDialog
              videoRef={camera.videoRef}
              latestFace={faceSnapshot}
              detectors={headphoneDetectorList.filter((d): d is NonNullable<typeof d> => d !== null)}
              recorder={recorder}
              models={headphoneModelB ? [headphoneModelA, headphoneModelB] : [headphoneModelA]}
              onFinished={(record) => setEarChecks((list) => [record, ...list])}
              onClose={() => setEarCheckOpen(false)}
            />
          )}
          <EarCheckList records={earChecks} onDiscard={(id) => setEarChecks((list) => list.filter((r) => r.id !== id))} />
          {camera.error && (
            <p className="message error" role="alert">
              {camera.error}
            </p>
          )}
          {modelErrors.map((message) => (
            <p key={message as string} className="message error" role="alert">
              Model failed to load: {message}
            </p>
          ))}
          {yolo.detector?.fallbackReason && executionProvider === 'auto' && (
            <p className="message">People & phones run on the CPU: {yolo.detector.fallbackReason}.</p>
          )}

          <details className="settings">
            <summary>Detection settings</summary>
            <fieldset>
              <legend>Modules</legend>
              {MODULES.map((k) => (
                <label key={k} className="check">
                  <input
                    type="checkbox"
                    checked={modules[k]}
                    onChange={(e) => {
                      const next = { ...modules, [k]: e.target.checked };
                      setModules(next);
                      saveJsonPreference('modules', next);
                    }}
                  />
                  {MODULE_NAMES[k]}
                </label>
              ))}
              <label className="check">
                <input
                  type="checkbox"
                  checked={earCheckOnStart}
                  onChange={(e) => {
                    setEarCheckOnStart(e.target.checked);
                    savePreference('earCheckOnStart', e.target.checked ? 'yes' : 'no');
                  }}
                />
                Ear check when monitoring starts
              </label>
            </fieldset>
            <fieldset>
              <legend>Draw on video</legend>
              {MODULES.map((k) => (
                <label key={k} className="check">
                  <input
                    type="checkbox"
                    checked={layers[k]}
                    onChange={(e) => {
                      const next = { ...layers, [k]: e.target.checked };
                      setLayers(next);
                      saveJsonPreference('layers', next);
                    }}
                  />
                  {LAYER_NAMES[k]}
                </label>
              ))}
            </fieldset>
            {modules.headphones && !modules.face && (
              <p className="message">The headphone check looks around the candidate's head, so it needs the Face module.</p>
            )}
            <label>
              YOLO variant
              <select
                value={variantId}
                onChange={(e) => {
                  setVariantId(e.target.value);
                  savePreference('variant', e.target.value);
                }}
              >
                {variants.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.id} ({(v.bytes / 1e6).toFixed(1)} MB)
                  </option>
                ))}
              </select>
            </label>
            <label>
              YOLO runs on
              <select
                value={executionProvider}
                onChange={(e) => {
                  const value = e.target.value as ExecutionProviderPreference;
                  setExecutionProvider(value);
                  savePreference('executionProvider', value);
                }}
              >
                <option value="auto">Automatic (GPU if available)</option>
                <option value="webgpu">GPU (WebGPU)</option>
                <option value="wasm">CPU (WebAssembly)</option>
              </select>
            </label>
            <label>
              Headphone models
              <select
                value={headphoneChoice}
                onChange={(e) => {
                  const value = e.target.value as HeadphoneChoiceId;
                  setHeadphoneChoice(value);
                  savePreference('headphoneModels', value);
                }}
              >
                {HEADPHONE_CHOICES.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Camera resolution
              <select
                value={cameraResolution}
                onChange={(e) => {
                  const value = e.target.value as CameraResolution;
                  setCameraResolution(value);
                  savePreference('cameraResolution', value);
                }}
              >
                <option value="640x480">640×480 (standard)</option>
                <option value="1280x720">1280×720 (sharper ears; small earbuds easier to see)</option>
              </select>
              {cameraOn ? <small> applies when the camera is started again</small> : null}
            </label>
            <label>
              MediaPipe runs on
              <select
                value={mediapipeDelegate}
                onChange={(e) => {
                  const value = e.target.value as MediaPipeDelegate | 'auto';
                  setMediapipeDelegate(value);
                  savePreference('mediapipeDelegate', value);
                }}
              >
                <option value="auto">Automatic (GPU if available)</option>
                <option value="GPU">GPU (WebGL)</option>
                <option value="CPU">CPU (WebAssembly)</option>
              </select>
            </label>
            {(Object.keys(INTERVAL_CHOICES) as Array<keyof Intervals>).map((key) => (
              <label key={key}>
                {key === 'yolo' ? 'People & phones' : key === 'headphones' ? 'Headphones' : MODULE_NAMES[key]} every
                <select value={intervals[key]} onChange={(e) => updateIntervals(key, Number(e.target.value))}>
                  {INTERVAL_CHOICES[key].map((v) => (
                    <option key={v} value={v}>
                      {v} ms
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </details>
        </section>

        <MonitoringPanel
          state={monitoring.state}
          snapshot={monitoring.snapshot}
          stats={monitoring.stats}
          lastError={monitoring.lastError}
          lastEarCheck={earChecks[0] ? { verdict: earChecks[0].summary.verdict, at: earChecks[0].startedWall } : null}
        />
      </main>
      <footer className="app-footer">
        Video is analysed in this browser only; no frames are sent to the server.
        {import.meta.env.DEV && (
          <>
            {' '}
            · <a href="#/benchmark">YOLO benchmark</a> · <a href="#/landmarks">Landmark check</a>
          </>
        )}
      </footer>
    </>
  );
}
