/**
 * Filtro de pelota de recambio: descarta detecciones quietas y las que caen
 * fuera del margen de la cancha. En 23/106 cuadros de Copa Davis hay una
 * pelota extra al lado de la cancha.
 */

import { HALF_DOUBLES_M, HALF_LENGTH_M } from "./geometry.js";
import { projectPoint } from "./homography.js";

export const DEFAULT_SPARE = {
  radiusPx: 12,
  minFrames: 4,
  courtMarginM: 1.2,
};

export const DEFAULT_TOP_CANDIDATES = 5;

export function keepTopCandidates(detections, limit = DEFAULT_TOP_CANDIDATES) {
  if (!Array.isArray(detections) || !detections.length) {
    return [];
  }
  const cap = Number.isFinite(limit) ? Math.max(0, Math.floor(limit)) : DEFAULT_TOP_CANDIDATES;
  return detections
    .slice()
    .sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
    .slice(0, cap);
}

export function outsideCourtMargin(xPx, yPx, imageToWorld, marginM = DEFAULT_SPARE.courtMarginM) {
  if (!imageToWorld) {
    return false;
  }
  try {
    const [xM, yM] = projectPoint(imageToWorld, xPx, yPx);
    return Math.abs(xM) > HALF_DOUBLES_M + marginM || Math.abs(yM) > HALF_LENGTH_M + marginM;
  } catch {
    return true;
  }
}

function clusterStationary(frameDetections, radiusPx, minFrames) {
  const observations = [];
  frameDetections.forEach((detections, frameIndex) => {
    detections.forEach((detection, detIndex) => {
      observations.push({ frameIndex, detIndex, x: detection.x, y: detection.y });
    });
  });
  const stationary = new Set();
  const used = new Array(observations.length).fill(false);
  for (let i = 0; i < observations.length; i += 1) {
    if (used[i]) {
      continue;
    }
    const seed = observations[i];
    const cluster = [i];
    used[i] = true;
    let grew = true;
    while (grew) {
      grew = false;
      let cx = 0;
      let cy = 0;
      for (const idx of cluster) {
        cx += observations[idx].x;
        cy += observations[idx].y;
      }
      cx /= cluster.length;
      cy /= cluster.length;
      for (let j = 0; j < observations.length; j += 1) {
        if (used[j]) {
          continue;
        }
        if (Math.hypot(observations[j].x - cx, observations[j].y - cy) <= radiusPx) {
          used[j] = true;
          cluster.push(j);
          grew = true;
        }
      }
    }
    const frames = new Set(cluster.map((idx) => observations[idx].frameIndex));
    if (frames.size >= minFrames) {
      let cx = 0;
      let cy = 0;
      for (const idx of cluster) {
        cx += observations[idx].x;
        cy += observations[idx].y;
      }
      cx /= cluster.length;
      cy /= cluster.length;
      const spread = Math.max(
        ...cluster.map((idx) => Math.hypot(observations[idx].x - cx, observations[idx].y - cy)),
      );
      if (spread <= radiusPx) {
        for (const idx of cluster) {
          stationary.add(`${observations[idx].frameIndex}:${observations[idx].detIndex}`);
        }
      }
    }
  }
  return stationary;
}

export function filterSpareBalls(frameDetections, options = {}) {
  const radiusPx = options.radiusPx ?? DEFAULT_SPARE.radiusPx;
  const minFrames = options.minFrames ?? DEFAULT_SPARE.minFrames;
  const courtMarginM = options.courtMarginM ?? DEFAULT_SPARE.courtMarginM;
  const imageToWorld = options.imageToWorld ?? null;
  const enabled = options.enabled !== false;

  const trimmed = frameDetections.map((detections) =>
    detections.filter((detection) => {
      if (!enabled) {
        return true;
      }
      return !outsideCourtMargin(detection.x, detection.y, imageToWorld, courtMarginM);
    }),
  );

  if (!enabled) {
    return trimmed.map((detections) => detections.slice());
  }

  const stationary = clusterStationary(trimmed, radiusPx, minFrames);
  return trimmed.map((detections, frameIndex) =>
    detections.filter((_, detIndex) => !stationary.has(`${frameIndex}:${detIndex}`)),
  );
}

export function selectBestBallTrack(frameDetections, options = {}) {
  const topK = options.topK ?? DEFAULT_TOP_CANDIDATES;
  const candidates = frameDetections.map((detections) => keepTopCandidates(detections, topK));
  const filtered = filterSpareBalls(candidates, options);
  return filtered.map((detections, frameIndex) => {
    if (!detections.length) {
      return {
        frameIndex,
        x: null,
        y: null,
        score: 0,
        visible: false,
      };
    }
    const best = detections.reduce((winner, current) =>
      current.score > winner.score ? current : winner,
    );
    return {
      frameIndex,
      x: best.x,
      y: best.y,
      score: best.score,
      visible: true,
    };
  });
}
