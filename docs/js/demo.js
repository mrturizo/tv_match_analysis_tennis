/** Rally de demostración con homografía de TV, trayectoria y piques precalculados. */

import {
  COURT_SEGMENTS,
  HALF_DOUBLES_M,
  HALF_LENGTH_M,
  OUTER_WORLD,
  WORLD_POINTS,
} from "./geometry.js";
import { estimateHomography, invertHomography, projectPoint, projectPoints } from "./homography.js";
import { bounceFromWorld, summarizeBounces } from "./metrics.js";
import { detectInflections } from "./bounces.js";

export const DEMO_WIDTH = 960;
export const DEMO_HEIGHT = 540;
export const DEMO_FPS = 30;
export const DEMO_DURATION_S = 8;

const DEMO_CORNERS_640 = [
  [180, 50],
  [460, 50],
  [600, 320],
  [40, 320],
];

const BOUNCE_MARKS = [
  { t: 0.7, xM: 0.15, yM: -10.15 },
  { t: 1.85, xM: 3.42, yM: -8.95 },
  { t: 3.05, xM: -0.28, yM: 3.35 },
  { t: 4.25, xM: 0.38, yM: 10.05 },
  { t: 5.45, xM: -2.85, yM: -9.55 },
  { t: 6.65, xM: 4.35, yM: 8.4 },
  { t: 7.55, xM: 0.1, yM: -4.2 },
];

export function demoCorners(width = DEMO_WIDTH, height = DEMO_HEIGHT) {
  return DEMO_CORNERS_640.map(([x, y]) => [(x * width) / 640, (y * height) / 360]);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function ballState(timeS) {
  const marks = [
    { t: 0, xM: BOUNCE_MARKS[0].xM - 1.1, yM: BOUNCE_MARKS[0].yM + 2.2 },
    ...BOUNCE_MARKS,
    { t: DEMO_DURATION_S, xM: BOUNCE_MARKS[BOUNCE_MARKS.length - 1].xM, yM: 7.8 },
  ];
  for (let i = 0; i < marks.length - 1; i += 1) {
    const start = marks[i];
    const end = marks[i + 1];
    if (timeS >= start.t && timeS <= end.t) {
      const span = Math.max(end.t - start.t, 1e-6);
      const progress = (timeS - start.t) / span;
      const xM = lerp(start.xM, end.xM, progress);
      const yM = lerp(start.yM, end.yM, progress);
      const atBounce =
        (Math.abs(timeS - start.t) < 1e-6 && BOUNCE_MARKS.includes(start)) ||
        (Math.abs(timeS - end.t) < 1e-6 && BOUNCE_MARKS.includes(end));
      const height = atBounce ? 0 : 28 * Math.sin(Math.PI * progress);
      return { xM, yM, heightPx: height };
    }
  }
  const last = marks[marks.length - 1];
  return { xM: last.xM, yM: last.yM, heightPx: 0 };
}

export function buildDemoRally() {
  const width = DEMO_WIDTH;
  const height = DEMO_HEIGHT;
  const corners = demoCorners(width, height);
  const worldToImage = estimateHomography(OUTER_WORLD, corners);
  const imageToWorld = invertHomography(worldToImage);
  const frameCount = Math.round(DEMO_DURATION_S * DEMO_FPS);
  const trajectory = [];
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex += 1) {
    const timeS = frameIndex / DEMO_FPS;
    const state = ballState(timeS);
    const [x, y] = projectPoint(worldToImage, state.xM, state.yM);
    trajectory.push({
      frameIndex,
      timeS,
      x,
      y: y - state.heightPx,
      xM: state.xM,
      yM: state.yM,
      visible: true,
      score: 0.92,
    });
  }

  const spare = projectPoint(worldToImage, HALF_DOUBLES_M + 0.85, 1.4);
  const candidates = detectInflections(
    trajectory.map((point) => ({
      frameIndex: point.frameIndex,
      x: point.x,
      y: point.y,
      visible: true,
      timeS: point.timeS,
    })),
    { smoothWindow: 1, minSeparationFrames: 8, minProminencePx: 6 },
  );

  const bounceByMark = BOUNCE_MARKS.map((mark) => {
    const frameIndex = Math.round(mark.t * DEMO_FPS);
    const [xPx, yPx] = projectPoint(worldToImage, mark.xM, mark.yM);
    return bounceFromWorld(frameIndex, xPx, yPx, mark.xM, mark.yM, mark.t);
  });

  const detected = candidates
    .map((candidate) => {
      try {
        const [xM, yM] = projectPoint(imageToWorld, candidate.xPx, candidate.yPx);
        return bounceFromWorld(
          candidate.frameIndex,
          candidate.xPx,
          candidate.yPx,
          xM,
          yM,
          candidate.timeS ?? candidate.frameIndex / DEMO_FPS,
        );
      } catch {
        return null;
      }
    })
    .filter(Boolean);

  const bounces = bounceByMark.length ? bounceByMark : detected;
  return {
    mode: "demo",
    width,
    height,
    fps: DEMO_FPS,
    durationS: DEMO_DURATION_S,
    corners,
    worldToImage,
    imageToWorld,
    worldPointsPx: projectPoints(worldToImage, WORLD_POINTS),
    courtSegments: COURT_SEGMENTS,
    trajectory,
    bounces,
    summary: summarizeBounces(bounces),
    spareBallPx: spare,
    calibrated: true,
  };
}

export function drawDemoFrame(ctx, rally, timeS) {
  const { width, height, worldToImage } = rally;
  ctx.fillStyle = "#1d4a28";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#163820";
  ctx.fillRect(0, 0, width, 36);
  ctx.fillStyle = "#d7e6d4";
  ctx.font = "600 16px 'Segoe UI', sans-serif";
  ctx.fillText("DEMO  ·  Copa Davis  ·  cámara alta", 16, 24);

  ctx.strokeStyle = "#f4f7f2";
  ctx.lineWidth = 2;
  for (const [start, end] of COURT_SEGMENTS) {
    const a = projectPoint(worldToImage, WORLD_POINTS[start][0], WORLD_POINTS[start][1]);
    const b = projectPoint(worldToImage, WORLD_POINTS[end][0], WORLD_POINTS[end][1]);
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
  const netA = projectPoint(worldToImage, -HALF_DOUBLES_M, 0);
  const netB = projectPoint(worldToImage, HALF_DOUBLES_M, 0);
  ctx.strokeStyle = "#d0d8cc";
  ctx.beginPath();
  ctx.moveTo(netA[0], netA[1]);
  ctx.lineTo(netB[0], netB[1]);
  ctx.stroke();

  const farPlayer = projectPoint(worldToImage, -1.8, -8.2);
  const nearPlayer = projectPoint(worldToImage, 1.9, 8.1);
  for (const player of [farPlayer, nearPlayer]) {
    ctx.fillStyle = "#141820";
    ctx.beginPath();
    ctx.ellipse(player[0], player[1], 10, 18, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  const frameIndex = Math.min(
    rally.trajectory.length - 1,
    Math.max(0, Math.round(timeS * rally.fps)),
  );
  const ball = rally.trajectory[frameIndex];
  ctx.fillStyle = "#f2e14a";
  ctx.beginPath();
  ctx.arc(ball.x, ball.y, 5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#efe36a";
  ctx.beginPath();
  ctx.arc(rally.spareBallPx[0], rally.spareBallPx[1], 4, 0, Math.PI * 2);
  ctx.fill();
}
