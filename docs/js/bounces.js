/** Piques por inflexión vertical, igual que stages/bounces/heuristic.py. */

function visibleRuns(points) {
  const ordered = [...points].sort((a, b) => a.frameIndex - b.frameIndex);
  const runs = [];
  let current = [];
  for (const point of ordered) {
    if (point.visible && point.x != null && point.y != null) {
      current.push(point);
      continue;
    }
    if (current.length) {
      runs.push(current);
      current = [];
    }
  }
  if (current.length) {
    runs.push(current);
  }
  return runs;
}

function smooth(values, window) {
  if (window <= 1 || values.length < 2) {
    return values.map((value) => Number(value));
  }
  const radius = Math.floor(window / 2);
  return values.map((_, index) => {
    const start = Math.max(0, index - radius);
    const end = Math.min(values.length, index + radius + 1);
    const chunk = values.slice(start, end);
    return chunk.reduce((sum, value) => sum + value, 0) / chunk.length;
  });
}

function isInflection(ys, index) {
  const previousY = ys[index - 1];
  const currentY = ys[index];
  const nextY = ys[index + 1];
  const localMax =
    currentY >= previousY && currentY >= nextY && (currentY > previousY || currentY > nextY);
  const vyIn = currentY - previousY;
  const vyOut = nextY - currentY;
  const signChange = vyIn > 0 && vyOut < 0;
  return localMax || signChange;
}

function rawPeakIndex(rawY, index) {
  const start = Math.max(0, index - 1);
  const end = Math.min(rawY.length, index + 2);
  let best = start;
  for (let cursor = start; cursor < end; cursor += 1) {
    if (rawY[cursor] > rawY[best]) {
      best = cursor;
    }
  }
  return best;
}

function prominence(ys, index) {
  const leftMin = Math.min(...ys.slice(0, index + 1));
  const rightMin = Math.min(...ys.slice(index));
  const valley = Math.max(leftMin, rightMin);
  return ys[index] - valley;
}

export const DEFAULT_DETECT = {
  smoothWindow: 1,
  minSeparationFrames: 4,
  minProminencePx: 4,
};

export function detectInflections(points, thresholds = DEFAULT_DETECT) {
  const candidates = [];
  let lastFrame = null;
  for (const segment of visibleRuns(points)) {
    if (segment.length < 3) {
      continue;
    }
    const rawY = segment.map((point) => Number(point.y));
    const ys = smooth(rawY, thresholds.smoothWindow);
    for (let index = 1; index < segment.length - 1; index += 1) {
      if (!isInflection(ys, index)) {
        continue;
      }
      if (prominence(ys, index) < thresholds.minProminencePx) {
        continue;
      }
      const rawIndex = rawPeakIndex(rawY, index);
      const point = segment[rawIndex];
      if (
        lastFrame != null &&
        point.frameIndex - lastFrame < thresholds.minSeparationFrames
      ) {
        continue;
      }
      candidates.push({
        frameIndex: point.frameIndex,
        xPx: Number(point.x),
        yPx: Number(point.y),
        timeS: point.timeS ?? null,
      });
      lastFrame = point.frameIndex;
    }
  }
  return candidates;
}
