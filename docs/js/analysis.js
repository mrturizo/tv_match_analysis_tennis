/** Muestreo cuadro a cuadro, inferencia ONNX y armado de piques. */

import { bounceFromWorld, summarizeBounces } from "./metrics.js";
import { detectInflections } from "./bounces.js";
import { decodeDetections } from "./postprocess.js";
import { preprocessImageData } from "./preprocess.js";
import { selectBestBallTrack } from "./spare-ball.js";
import { projectPoint } from "./homography.js";
import { runBallModel } from "./onnx-runtime.js";

function waitSeek(video, timeS) {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
      resolve();
    };
    const onError = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
      reject(new Error("No se pudo leer el cuadro del video."));
    };
    video.addEventListener("seeked", onSeeked);
    video.addEventListener("error", onError);
    video.currentTime = Math.min(timeS, Math.max(0, video.duration - 0.001));
  });
}

export async function analyzeVideo({
  video,
  runtime,
  sampleFps,
  threshold,
  spareFilter,
  imageToWorld,
  onProgress,
  shouldCancel,
}) {
  const duration = video.duration;
  const width = video.videoWidth;
  const height = video.videoHeight;
  const step = 1 / sampleFps;
  const times = [];
  for (let t = 0; t < duration; t += step) {
    times.push(t);
  }
  if (!times.length) {
    times.push(0);
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const frameDetections = [];
  const trajectory = [];

  for (let index = 0; index < times.length; index += 1) {
    if (shouldCancel?.()) {
      throw new Error("cancelled");
    }
    await waitSeek(video, times[index]);
    ctx.drawImage(video, 0, 0, width, height);
    const imageData = ctx.getImageData(0, 0, width, height);
    const input = preprocessImageData(imageData);
    const outputs = await runBallModel(runtime, input);
    const detections = decodeDetections(outputs.dets, outputs.labels, width, height, threshold);
    frameDetections.push(detections);
    if (onProgress) {
      onProgress((index + 1) / times.length, index + 1, times.length);
    }
  }

  const selected = selectBestBallTrack(frameDetections, {
    enabled: spareFilter,
    imageToWorld,
  });
  selected.forEach((point, index) => {
    trajectory.push({
      frameIndex: index,
      timeS: times[index],
      x: point.x,
      y: point.y,
      visible: point.visible,
      score: point.score,
    });
  });

  const minSeparation = Math.max(2, Math.round(sampleFps * 0.18));
  const candidates = detectInflections(trajectory, {
    smoothWindow: 1,
    minSeparationFrames: minSeparation,
    minProminencePx: 4,
  });
  const bounces = [];
  if (imageToWorld) {
    for (const candidate of candidates) {
      try {
        const [xM, yM] = projectPoint(imageToWorld, candidate.xPx, candidate.yPx);
        bounces.push(
          bounceFromWorld(
            candidate.frameIndex,
            candidate.xPx,
            candidate.yPx,
            xM,
            yM,
            candidate.timeS ?? times[candidate.frameIndex],
          ),
        );
      } catch {
        // punto degenerado
      }
    }
  }

  return {
    width,
    height,
    fps: sampleFps,
    durationS: duration,
    trajectory,
    bounces,
    summary: summarizeBounces(bounces),
    calibrated: Boolean(imageToWorld),
  };
}
