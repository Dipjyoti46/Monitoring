import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import type { HeadphoneCheck } from '../ai/analysis/headphones';
import type { LandmarkFrame } from '../ai/mediapipe/landmarker-client';
import type { BodySummary, FaceSummary } from '../ai/mediapipe/summaries';
import { FrameScheduler } from '../ai/scheduler/frame-scheduler';
import type { DetectionResult } from '../ai/yolo/types';
import { RollingStats } from '../utils/rolling-stats';

export type MonitoringState = 'stopped' | 'running' | 'paused';
export type TaskId = 'yolo' | 'face' | 'hand' | 'pose' | 'headphones';

/** What each task produces per frame. */
export interface TaskValues {
  yolo: DetectionResult;
  face: { frame: LandmarkFrame; summary: FaceSummary };
  hand: { frame: LandmarkFrame };
  pose: { frame: LandmarkFrame; summary: BodySummary };
  headphones: HeadphoneCheck;
}

export type MonitoringTask = {
  [K in TaskId]: {
    id: K;
    intervalMs: number;
    runsOn: 'GPU' | 'CPU';
    /** `inferenceMs` is null when the run had nothing to analyse (e.g. no face to crop around). */
    run: (video: HTMLVideoElement) => Promise<{ value: TaskValues[K]; inferenceMs: number | null }>;
  };
}[TaskId];

export interface TaskStats {
  runsOn: 'GPU' | 'CPU';
  intervalMs: number;
  /** Median worker-side inference over the last 30 frames (robust to occasional slow frames). */
  inferenceMs: number | null;
  inferenceP95Ms: number | null;
  /** Mean time for the whole frame (bitmap + worker + transfer). */
  frameMs: number | null;
  updatesPerSecond: number | null;
  framesAnalysed: number;
  errors: number;
}

export type Snapshot = Partial<TaskValues>;

interface TaskRecord {
  task: MonitoringTask;
  inference: RollingStats;
  frame: RollingStats;
  completions: number[];
  framesAnalysed: number;
  errors: number;
}

/**
 * Runs every analysis task (YOLO, face, hands, pose, headphones) on the live video through one
 * FrameScheduler: each at its own interval, never overlapping itself, frames skipped rather than
 * queued. Results are collected as they arrive and pushed to React at most once per animation
 * frame. Nothing leaves the browser.
 */
export function useMonitoring(videoRef: RefObject<HTMLVideoElement | null>, tasks: MonitoringTask[]) {
  const [state, setState] = useState<MonitoringState>('stopped');
  const [snapshot, setSnapshot] = useState<Snapshot>({});
  const [stats, setStats] = useState<Partial<Record<TaskId, TaskStats>>>({});
  const [lastError, setLastError] = useState<string | null>(null);

  const records = useRef(new Map<TaskId, TaskRecord>());
  const latest = useRef<Snapshot>({});
  const flushPending = useRef(false);
  const schedulerRef = useRef<FrameScheduler | null>(null);

  const flush = useCallback(() => {
    if (flushPending.current) return;
    flushPending.current = true;
    requestAnimationFrame(() => {
      flushPending.current = false;
      setSnapshot({ ...latest.current });
      const next: Partial<Record<TaskId, TaskStats>> = {};
      for (const [id, r] of records.current) {
        const c = r.completions;
        const span = c.length > 1 ? (c[c.length - 1] - c[0]) / 1000 : 0;
        next[id] = {
          runsOn: r.task.runsOn,
          intervalMs: r.task.intervalMs,
          inferenceMs: r.inference.percentile(50),
          inferenceP95Ms: r.inference.percentile(95),
          frameMs: r.frame.mean,
          updatesPerSecond: span > 0 ? (c.length - 1) / span : null,
          framesAnalysed: r.framesAnalysed,
          errors: r.errors,
        };
      }
      setStats(next);
    });
  }, []);

  // One scheduler for the component's lifetime.
  if (!schedulerRef.current) {
    schedulerRef.current = new FrameScheduler((id, error) => {
      const record = records.current.get(id as TaskId);
      if (record) record.errors++;
      setLastError(`${id}: ${error instanceof Error ? error.message : String(error)}`);
      flush();
    });
  }

  // Add, replace or remove tasks as detectors load or settings change, without stopping the
  // tasks that did not change.
  useEffect(() => {
    const scheduler = schedulerRef.current!;
    const wanted = new Map(tasks.map((t) => [t.id, t]));
    for (const [id, record] of records.current) {
      const next = wanted.get(id);
      if (!next || next.run !== record.task.run) {
        scheduler.remove(id);
        records.current.delete(id);
        delete latest.current[id];
      } else if (next.intervalMs !== record.task.intervalMs) {
        scheduler.setInterval(id, next.intervalMs);
        record.task = next;
      }
    }
    for (const task of tasks) {
      if (records.current.has(task.id)) continue;
      const record: TaskRecord = {
        task,
        inference: new RollingStats(30),
        frame: new RollingStats(30),
        completions: [],
        framesAnalysed: 0,
        errors: 0,
      };
      records.current.set(task.id, record);
      scheduler.add({
        id: task.id,
        intervalMs: task.intervalMs,
        run: async () => {
          const video = videoRef.current;
          if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) return;
          const started = performance.now();
          const output = await record.task.run(video);
          if (records.current.get(task.id) !== record) return; // replaced meanwhile
          const now = performance.now();
          record.framesAnalysed++;
          if (output.inferenceMs !== null) {
            record.inference.push(output.inferenceMs);
            record.frame.push(now - started);
          }
          record.completions.push(now);
          while (record.completions.length > 0 && now - record.completions[0] > 5_000) record.completions.shift();
          (latest.current as Record<TaskId, unknown>)[task.id] = output.value;
          flush();
        },
      });
    }
    flush();
  }, [tasks, videoRef, flush]);

  useEffect(() => () => schedulerRef.current?.pause(), []);

  const start = useCallback(() => {
    schedulerRef.current?.start();
    setLastError(null);
    setState('running');
  }, []);

  const pause = useCallback(() => {
    schedulerRef.current?.pause();
    setState('paused');
  }, []);

  const stop = useCallback(() => {
    schedulerRef.current?.pause();
    latest.current = {};
    for (const record of records.current.values()) {
      Object.assign(record, { framesAnalysed: 0, errors: 0, completions: [] });
      record.inference.clear();
      record.frame.clear();
    }
    setState('stopped');
    setLastError(null);
    flush();
  }, [flush]);

  return { state, snapshot, stats, lastError, start, pause, stop };
}
