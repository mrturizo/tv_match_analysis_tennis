/** Postproceso ONNX: sigmoid del canal 0 y cajas cxcywh normalizadas. */

export function sigmoid(logit) {
  if (logit >= 0) {
    const z = Math.exp(-logit);
    return 1 / (1 + z);
  }
  const z = Math.exp(logit);
  return z / (1 + z);
}

export function ballConfidence(labels, detectionIndex, numClasses = 2) {
  const logit = labels[detectionIndex * numClasses];
  return sigmoid(logit);
}

export function decodeDetections(dets, labels, width, height, threshold = 0.3, maxDetections = 300) {
  const detections = [];
  const count = Math.min(maxDetections, Math.floor(dets.length / 4), Math.floor(labels.length / 2));
  for (let index = 0; index < count; index += 1) {
    const score = ballConfidence(labels, index);
    if (score < threshold) {
      continue;
    }
    const cx = dets[index * 4];
    const cy = dets[index * 4 + 1];
    const w = dets[index * 4 + 2];
    const h = dets[index * 4 + 3];
    detections.push({
      index,
      score,
      cx,
      cy,
      w,
      h,
      x: cx * width,
      y: cy * height,
      widthPx: w * width,
      heightPx: h * height,
    });
  }
  detections.sort((a, b) => b.score - a.score);
  return detections;
}

export function bestDetection(detections) {
  if (!detections.length) {
    return null;
  }
  return detections[0];
}
