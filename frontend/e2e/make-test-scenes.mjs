/**
 * Builds composite test scenes from the photos in test-assets/images (run once; output committed).
 *
 *   node e2e/make-test-scenes.mjs
 *
 * face-on-phone.jpg: a real person (no-accessory.jpg) with a phone held up beside him whose screen
 * shows another face (from headphones-on-ears.jpg; the phone from phone-on-desk.jpg). Used to check
 * that a face shown on a phone is not counted as a person in the room. Listed in
 * test-assets/images/SOURCES.md.
 */
import path from 'node:path';
import sharp from 'sharp';
import { TEST_IMAGES } from './lib.mjs';

const img = (name) => path.join(TEST_IMAGES, name);

// Phone from phone-on-desk.jpg (960x640): body ~x25–197, y300–540.
const phone = sharp(img('phone-on-desk.jpg')).extract({ left: 22, top: 296, width: 180, height: 248 });
// The face to show on its screen.
const face = await sharp(img('headphones-on-ears.jpg'))
  .extract({ left: 400, top: 120, width: 380, height: 480 })
  .resize(150, 186, { fit: 'cover' })
  .toBuffer();
const phoneWithFace = await sharp(await phone.composite([{ input: face, left: 14, top: 30 }]).toBuffer())
  .resize(216, 298)
  .toBuffer();

await sharp(img('no-accessory.jpg'))
  .composite([{ input: phoneWithFace, left: 40, top: 560 }])
  .jpeg({ quality: 90 })
  .toFile(img('face-on-phone.jpg'));
console.log(`wrote ${img('face-on-phone.jpg')}`);
