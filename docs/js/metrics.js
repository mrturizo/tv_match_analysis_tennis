/** Márgenes, profundidad y zonas tácticas, iguales que stages/bounces/metrics.py. */

import { HALF_LENGTH_M, HALF_SINGLES_M, DEFAULT_THRESHOLDS } from "./geometry.js";

export const ZONE_DEEP_SAFE = "deep_safe";
export const ZONE_DEEP_RISKY = "deep_risky";
export const ZONE_MID_SAFE = "mid_safe";
export const ZONE_MID_RISKY = "mid_risky";
export const ZONE_SHORT = "short";
export const ZONE_OUT = "out";

export const RISKY_ZONES = new Set([ZONE_DEEP_RISKY, ZONE_MID_RISKY, ZONE_OUT]);

export const ZONE_LABELS = {
  deep_safe: "Profundo con margen",
  deep_risky: "Profundo cerca de línea",
  mid_safe: "Medio con margen",
  mid_risky: "Medio cerca de línea",
  short: "Corto",
  out: "Fuera",
};

export function courtSide(yM) {
  return yM < 0 ? "far" : "near";
}

export function inSinglesBounds(xM, yM) {
  return Math.abs(xM) <= HALF_SINGLES_M && Math.abs(yM) <= HALF_LENGTH_M;
}

export function lateralMarginM(xM) {
  return Math.min(Math.abs(xM - -HALF_SINGLES_M), Math.abs(xM - HALF_SINGLES_M));
}

export function baselineMarginM(yM) {
  return Math.min(Math.abs(yM - -HALF_LENGTH_M), Math.abs(yM - HALF_LENGTH_M));
}

export function depthBand(depthFromNetM, thresholds = DEFAULT_THRESHOLDS) {
  if (depthFromNetM < thresholds.shortMaxDepthM) {
    return "short";
  }
  if (depthFromNetM >= thresholds.deepMinDepthM) {
    return "deep";
  }
  return "mid";
}

export const DEPTH_BAND_LABELS = {
  short: "Corta",
  mid: "Media",
  deep: "Profunda",
};

export function classifyZone({
  inBounds,
  depthFromNetM,
  minLineMarginM,
  thresholds = DEFAULT_THRESHOLDS,
}) {
  if (!inBounds) {
    return ZONE_OUT;
  }
  if (depthFromNetM < thresholds.shortMaxDepthM) {
    return ZONE_SHORT;
  }
  const safe = minLineMarginM >= thresholds.safeMarginM;
  if (depthFromNetM >= thresholds.deepMinDepthM) {
    return safe ? ZONE_DEEP_SAFE : ZONE_DEEP_RISKY;
  }
  return safe ? ZONE_MID_SAFE : ZONE_MID_RISKY;
}

export function bounceFromWorld(frameIndex, xPx, yPx, xM, yM, timeS, thresholds = DEFAULT_THRESHOLDS) {
  const inside = inSinglesBounds(xM, yM);
  const lateral = lateralMarginM(xM);
  const baseline = baselineMarginM(yM);
  const minMargin = Math.min(lateral, baseline);
  const depth = Math.abs(yM);
  const zone = classifyZone({
    inBounds: inside,
    depthFromNetM: depth,
    minLineMarginM: minMargin,
    thresholds,
  });
  return {
    frameIndex,
    timeS,
    xPx,
    yPx,
    xM,
    yM,
    inBounds: inside,
    side: courtSide(yM),
    lateralMarginM: lateral,
    baselineMarginM: baseline,
    minLineMarginM: minMargin,
    marginCm: minMargin * 100,
    depthFromNetM: depth,
    distanceFromBaselineM: HALF_LENGTH_M - depth,
    depthBand: depthBand(depth, thresholds),
    zone,
  };
}

function pct(part, total) {
  if (total <= 0) {
    return 0;
  }
  return (100 * part) / total;
}

function mean(values) {
  if (!values.length) {
    return null;
  }
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function summarizeSide(bounces) {
  const total = bounces.length;
  const inside = bounces.filter((bounce) => bounce.inBounds).length;
  const deepSafe = bounces.filter((bounce) => bounce.zone === ZONE_DEEP_SAFE).length;
  const risky = bounces.filter((bounce) => RISKY_ZONES.has(bounce.zone)).length;
  return {
    count: total,
    inBoundsPct: pct(inside, total),
    outPct: pct(total - inside, total),
    deepSafePct: pct(deepSafe, total),
    lineRiskyPct: pct(risky, total),
    meanMinLineMarginM: mean(bounces.map((bounce) => bounce.minLineMarginM)),
    meanDepthFromNetM: mean(bounces.map((bounce) => bounce.depthFromNetM)),
  };
}

export function summarizeBounces(bounces) {
  const far = bounces.filter((bounce) => bounce.side === "far");
  const near = bounces.filter((bounce) => bounce.side === "near");
  return {
    total: bounces.length,
    overall: summarizeSide(bounces),
    far: summarizeSide(far),
    near: summarizeSide(near),
  };
}

export function bounceColor(zone) {
  if (zone === ZONE_DEEP_SAFE) {
    return "#46be46";
  }
  if (RISKY_ZONES.has(zone)) {
    return "#dc3232";
  }
  return "#e6b428";
}
