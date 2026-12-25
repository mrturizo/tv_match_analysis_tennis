/** Dibujo de cancha, trayectoria, piques y mini-cancha 2D. */

import {
  COURT_SEGMENTS,
  DEFAULT_THRESHOLDS,
  HALF_DOUBLES_M,
  HALF_LENGTH_M,
  HALF_SINGLES_M,
  SERVICE_LINE_FROM_NET_M,
  WORLD_POINTS,
} from "./geometry.js";
import { projectPoint } from "./homography.js";
import { bounceColor } from "./metrics.js";

export function drawCourtWireframe(ctx, worldToImage, options = {}) {
  const color = options.color ?? "rgba(244, 247, 242, 0.92)";
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = options.lineWidth ?? 2;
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
  ctx.strokeStyle = options.netColor ?? "rgba(210, 220, 205, 0.95)";
  ctx.beginPath();
  ctx.moveTo(netA[0], netA[1]);
  ctx.lineTo(netB[0], netB[1]);
  ctx.stroke();
  ctx.restore();
}

export function drawCorners(ctx, corners, activeIndex = -1) {
  corners.forEach(([x, y], index) => {
    ctx.beginPath();
    ctx.fillStyle = index === activeIndex ? "#f2c14e" : "#7ee0a3";
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#0b1210";
    ctx.lineWidth = 2;
    ctx.stroke();
  });
}

export function drawTrail(ctx, trajectory, untilIndex) {
  ctx.save();
  ctx.strokeStyle = "rgba(242, 225, 74, 0.85)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  let started = false;
  const last = Math.min(untilIndex, trajectory.length - 1);
  for (let i = 0; i <= last; i += 1) {
    const point = trajectory[i];
    if (!point || point.x == null) {
      started = false;
      continue;
    }
    if (!started) {
      ctx.moveTo(point.x, point.y);
      started = true;
    } else {
      ctx.lineTo(point.x, point.y);
    }
  }
  ctx.stroke();
  ctx.restore();
}

export function drawBounceMarks(ctx, bounces) {
  for (const bounce of bounces) {
    ctx.beginPath();
    ctx.fillStyle = bounce.inBounds ? "#3dcc6f" : "#e23d3d";
    ctx.arc(bounce.xPx, bounce.yPx, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#0b1210";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function worldToMinimap(xM, yM, layout) {
  const x =
    layout.left + ((xM - layout.xMin) / (layout.xMax - layout.xMin)) * layout.width;
  const y =
    layout.top + ((yM - layout.yMin) / (layout.yMax - layout.yMin)) * layout.height;
  return [x, y];
}

export function minimapLayout(canvas) {
  const padM = 1.6;
  return {
    left: 28,
    top: 36,
    width: canvas.width - 56,
    height: canvas.height - 64,
    xMin: -HALF_SINGLES_M - padM,
    xMax: HALF_SINGLES_M + padM,
    yMin: -HALF_LENGTH_M - padM,
    yMax: HALF_LENGTH_M + padM,
  };
}

export function drawMinimap(canvas, { bounces, trajectory, imageToWorld, playhead, thresholds }) {
  const ctx = canvas.getContext("2d");
  const layout = minimapLayout(canvas);
  const zone = thresholds ?? DEFAULT_THRESHOLDS;
  ctx.fillStyle = "#122016";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const fillBand = (y0, y1, color) => {
    const a = worldToMinimap(-HALF_SINGLES_M, Math.min(y0, y1), layout);
    const b = worldToMinimap(HALF_SINGLES_M, Math.max(y0, y1), layout);
    ctx.fillStyle = color;
    ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
  };
  fillBand(-zone.shortMaxDepthM, zone.shortMaxDepthM, "#244624");
  fillBand(-zone.deepMinDepthM, -zone.shortMaxDepthM, "#284e30");
  fillBand(zone.shortMaxDepthM, zone.deepMinDepthM, "#284e30");
  fillBand(-HALF_LENGTH_M, -zone.deepMinDepthM, "#22582a");
  fillBand(zone.deepMinDepthM, HALF_LENGTH_M, "#22582a");

  const line = (x0, y0, x1, y1, color = "#e8eee6", width = 2) => {
    const a = worldToMinimap(x0, y0, layout);
    const b = worldToMinimap(x1, y1, layout);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  };
  line(-HALF_SINGLES_M, -HALF_LENGTH_M, HALF_SINGLES_M, -HALF_LENGTH_M);
  line(HALF_SINGLES_M, -HALF_LENGTH_M, HALF_SINGLES_M, HALF_LENGTH_M);
  line(HALF_SINGLES_M, HALF_LENGTH_M, -HALF_SINGLES_M, HALF_LENGTH_M);
  line(-HALF_SINGLES_M, HALF_LENGTH_M, -HALF_SINGLES_M, -HALF_LENGTH_M);
  line(-HALF_SINGLES_M, 0, HALF_SINGLES_M, 0, "#d5ddd2");
  line(-HALF_SINGLES_M, -SERVICE_LINE_FROM_NET_M, HALF_SINGLES_M, -SERVICE_LINE_FROM_NET_M, "#dce4d8", 1);
  line(-HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M, HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M, "#dce4d8", 1);
  line(0, -SERVICE_LINE_FROM_NET_M, 0, SERVICE_LINE_FROM_NET_M, "#dce4d8", 1);

  const inset = zone.safeMarginM;
  ctx.setLineDash([6, 5]);
  line(-HALF_SINGLES_M + inset, -HALF_LENGTH_M + inset, HALF_SINGLES_M - inset, -HALF_LENGTH_M + inset, "#b4dcb4", 1);
  line(HALF_SINGLES_M - inset, -HALF_LENGTH_M + inset, HALF_SINGLES_M - inset, HALF_LENGTH_M - inset, "#b4dcb4", 1);
  line(HALF_SINGLES_M - inset, HALF_LENGTH_M - inset, -HALF_SINGLES_M + inset, HALF_LENGTH_M - inset, "#b4dcb4", 1);
  line(-HALF_SINGLES_M + inset, HALF_LENGTH_M - inset, -HALF_SINGLES_M + inset, -HALF_LENGTH_M + inset, "#b4dcb4", 1);
  ctx.setLineDash([]);

  if (trajectory && imageToWorld) {
    ctx.strokeStyle = "rgba(242, 225, 74, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    for (const point of trajectory) {
      if (point.x == null) {
        started = false;
        continue;
      }
      try {
        const [xM, yM] = projectPoint(imageToWorld, point.x, point.y);
        const [px, py] = worldToMinimap(xM, yM, layout);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      } catch {
        started = false;
      }
    }
    ctx.stroke();
  }

  for (const bounce of bounces) {
    const [px, py] = worldToMinimap(bounce.xM, bounce.yM, layout);
    ctx.beginPath();
    ctx.fillStyle = bounceColor(bounce.zone);
    ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#101410";
    ctx.stroke();
  }

  if (playhead && playhead.xM != null) {
    const [px, py] = worldToMinimap(playhead.xM, playhead.yM, layout);
    ctx.beginPath();
    ctx.fillStyle = "#f2e14a";
    ctx.arc(px, py, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = "#d7e6d4";
  ctx.font = "600 14px 'Segoe UI', sans-serif";
  ctx.fillText("Mini-cancha ITF (sencillos)", 16, 22);
}
