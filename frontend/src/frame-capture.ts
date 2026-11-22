/** Size that fits inside `max` on its longest side, keeping aspect ratio. Never upscales. */
export function fitWithin(
  width: number,
  height: number,
  max: number,
): { width: number; height: number } {
  const longest = Math.max(width, height);
  if (longest <= max) return { width, height };
  const scale = max / longest;
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

/**
 * Grabs the current video frame, downscaled to at most `maxDimension` px, as a JPEG.
 * Returns null while the video has no frame yet. The frame is not mirrored, even if the preview
 * is, so coordinates from the backend match what the camera sees.
 */
export function captureFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  maxDimension: number,
  quality: number,
): Promise<Blob | null> {
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) {
    return Promise.resolve(null);
  }
  const { width, height } = fitWithin(video.videoWidth, video.videoHeight, maxDimension);
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) return Promise.resolve(null);
  context.drawImage(video, 0, 0, width, height);
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality));
}
