import { describe, expect, it } from 'vitest';
import type { Detection } from '../yolo/types';
import { analyseScene, hasRoomForBody, insideFraction, isPersonOnScreen, sceneBoxes } from './face-presence';

const det = (label: string, x1: number, y1: number, x2: number, y2: number, score = 0.9): Detection => ({
  classId: 0,
  label,
  score,
  box: { x: x1, y: y1, width: x2 - x1, height: y2 - y1 },
});
const FRAME = { width: 640, height: 480 };
const box = (x1: number, y1: number, x2: number, y2: number) => ({
  x: x1 / 640,
  y: y1 / 480,
  width: (x2 - x1) / 640,
  height: (y2 - y1) / 480,
});

// The face-on-phone test scene as the 640x480 camera sees it. YOLO boxes are real model output
// (yolo26n-640-fp32): the candidate (0.96, running off the bottom of the frame) and a weak "person"
// box around the phone (0.42 here, 0.53 in the browser), which ends just below the face on the
// phone. The phone itself is not detected. Face boxes are where MediaPipe puts them.
const candidate = det('person', 171, 39, 537, 477, 0.96);
const phonePerson = det('person', 98, 290, 205, 432, 0.53);
const candidateFace = box(265, 109, 388, 241);
const phoneFace = box(118, 320, 184, 402);

describe('insideFraction', () => {
  it('is the share of the inner box covered by the outer box', () => {
    const outer = { x: 0, y: 0, width: 1, height: 1 };
    expect(insideFraction({ x: 0.5, y: 0.5, width: 0.2, height: 0.2 }, outer)).toBeCloseTo(1);
    expect(insideFraction({ x: 0.9, y: 0, width: 0.2, height: 0.2 }, outer)).toBeCloseTo(0.5);
    expect(insideFraction({ x: 2, y: 2, width: 0.1, height: 0.1 }, outer)).toBe(0);
  });
});

describe('hasRoomForBody', () => {
  it('needs the person box to reach the shoulders, or to run off the bottom of the frame', () => {
    const face = box(300, 100, 400, 220); // 120 px high
    expect(hasRoomForBody(box(250, 60, 450, 280), face)).toBe(false); // 60 px (0.5 face) below the chin
    expect(hasRoomForBody(box(250, 60, 450, 320), face)).toBe(true); // 100 px
    expect(hasRoomForBody(box(250, 60, 450, 480), face)).toBe(true); // off the frame
    expect(hasRoomForBody(box(200, 300, 360, 478), box(240, 380, 320, 470))).toBe(true); // face at the bottom edge
  });

  it('counts shoulders: a box much wider than the face, even when the image edge cuts the body off', () => {
    // headphones-around-neck.jpg (3:2) in the 4:3 camera: letterbox bars, so the person box ends
    // at y 452, not at the frame bottom, 0.5 face heights below his chin; but it is 3x his face wide.
    const face = box(150, 100, 340, 335);
    expect(hasRoomForBody(box(59, 27, 640, 452), face)).toBe(true);
    // The weak "person" box around a phone showing a face: only 1.6x the face wide.
    expect(hasRoomForBody(box(98, 290, 205, 432), phoneFace)).toBe(false);
    // Wide but ending at the chin: not a body.
    expect(hasRoomForBody(box(59, 27, 640, 350), face)).toBe(false);
  });
});

describe('analyseScene', () => {
  it('a face on a phone held up beside the candidate has no body, even inside a weak person box', () => {
    const scene = sceneBoxes([candidate, phonePerson], FRAME);
    expect(analyseScene([candidateFace, phoneFace], scene)).toEqual({
      faces: ['person', 'no-body'],
      people: ['in-room', 'face-only'],
    });
  });

  it('the same without the weak person box', () => {
    const scene = sceneBoxes([candidate], FRAME);
    expect(analyseScene([candidateFace, phoneFace], scene).faces).toEqual(['person', 'no-body']);
  });

  it('a phone held in front of the chest does not borrow the candidate’s body', () => {
    // Fully inside the candidate's box, with the body below it, but the candidate's box already
    // accounts for the candidate's own (larger) face.
    const chestPhoneFace = box(300, 300, 360, 380);
    const scene = sceneBoxes([candidate], FRAME);
    expect(analyseScene([chestPhoneFace, candidateFace], scene).faces).toEqual(['no-body', 'person']);
  });

  it('two real people are two people', () => {
    const second = det('person', 450, 60, 640, 480, 0.8);
    const secondFace = box(500, 90, 580, 190);
    const scene = sceneBoxes([candidate, second], FRAME);
    expect(analyseScene([candidateFace, secondFace], scene)).toEqual({
      faces: ['person', 'person'],
      people: ['in-room', 'in-room'],
    });
  });

  it('a face inside a detected phone is on a screen', () => {
    const scene = sceneBoxes([candidate, det('cell phone', 95, 285, 210, 440, 0.6)], FRAME);
    expect(analyseScene([candidateFace, phoneFace], scene).faces).toEqual(['person', 'screen']);
  });

  it('a real candidate sitting in front of a monitor is still a person', () => {
    // The monitor behind the candidate covers the face; the person box extends far below it.
    const scene = sceneBoxes([det('tv', 200, 20, 450, 260), candidate], FRAME);
    expect(analyseScene([candidateFace], scene).faces).toEqual(['person']);
  });

  it('a face on a monitor with nobody in front of it is on a screen', () => {
    const scene = sceneBoxes([det('tv', 200, 20, 450, 260)], FRAME);
    expect(analyseScene([candidateFace], scene).faces).toEqual(['screen']);
  });

  it('a person shown on a laptop is on a screen, and so is their face', () => {
    const scene = sceneBoxes([candidate, det('laptop', 380, 250, 620, 470), det('person', 430, 270, 560, 460, 0.7)], FRAME);
    expect(analyseScene([candidateFace, box(470, 290, 520, 350)], scene)).toEqual({
      faces: ['person', 'screen'],
      people: ['in-room', 'on-screen'],
    });
  });

  it('a person with no face seen (e.g. facing away) still counts as in the room', () => {
    const scene = sceneBoxes([candidate], FRAME);
    expect(analyseScene([], scene)).toEqual({ faces: [], people: ['in-room'] });
  });
});

describe('isPersonOnScreen', () => {
  it('flags a person detected inside a laptop screen, not one holding a phone', () => {
    const scene = sceneBoxes([det('laptop', 100, 100, 400, 300), det('cell phone', 500, 350, 560, 440)], FRAME);
    expect(isPersonOnScreen(box(150, 120, 300, 280), scene)).toBe(true);
    expect(isPersonOnScreen(box(420, 60, 640, 480), scene)).toBe(false);
  });
});
