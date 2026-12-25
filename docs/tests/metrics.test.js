import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { HALF_LENGTH_M, HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M } from "../js/geometry.js";
import {
  baselineMarginM,
  bounceFromWorld,
  classifyZone,
  depthBand,
  inSinglesBounds,
  lateralMarginM,
  summarizeBounces,
} from "../js/metrics.js";
import { detectInflections } from "../js/bounces.js";
import { buildDemoRally } from "../js/demo.js";

describe("piques, margen y profundidad", () => {
  it("detecta la inflexión vertical en y de imagen", () => {
    const points = [
      { frameIndex: 0, x: 100, y: 40, visible: true },
      { frameIndex: 1, x: 102, y: 70, visible: true },
      { frameIndex: 2, x: 104, y: 110, visible: true },
      { frameIndex: 3, x: 106, y: 72, visible: true },
      { frameIndex: 4, x: 108, y: 44, visible: true },
    ];
    const found = detectInflections(points, {
      smoothWindow: 1,
      minSeparationFrames: 4,
      minProminencePx: 8,
    });
    assert.equal(found.length, 1);
    assert.equal(found[0].frameIndex, 2);
    assert.equal(found[0].yPx, 110);
  });

  it("clasifica zonas tácticas y márgenes como el pipeline Python", () => {
    assert.equal(lateralMarginM(0), HALF_SINGLES_M);
    assert.equal(baselineMarginM(0), HALF_LENGTH_M);
    assert.equal(inSinglesBounds(0, -10), true);
    assert.equal(inSinglesBounds(5, -10), false);
    assert.equal(
      classifyZone({ inBounds: true, depthFromNetM: 10, minLineMarginM: 1.2 }),
      "deep_safe",
    );
    assert.equal(
      classifyZone({ inBounds: true, depthFromNetM: 10, minLineMarginM: 0.3 }),
      "deep_risky",
    );
    assert.equal(
      classifyZone({ inBounds: true, depthFromNetM: 2.5, minLineMarginM: 1.5 }),
      "short",
    );
    assert.equal(
      classifyZone({ inBounds: false, depthFromNetM: 12, minLineMarginM: 0.4 }),
      "out",
    );
    assert.equal(depthBand(2.5), "short");
    assert.equal(depthBand(5.0), "mid");
    assert.equal(depthBand(SERVICE_LINE_FROM_NET_M), "deep");
  });

  it("publica margen en centímetros y resume dentro/fuera", () => {
    const bounce = bounceFromWorld(12, 10, 20, 0, -10, 0.4);
    assert.equal(bounce.inBounds, true);
    assert.equal(bounce.side, "far");
    assert.ok(Math.abs(bounce.depthFromNetM - 10) < 1e-9);
    assert.ok(Math.abs(bounce.marginCm - bounce.minLineMarginM * 100) < 1e-9);
    const summary = summarizeBounces([
      bounceFromWorld(1, 0, 0, 0, -10, 0.1),
      bounceFromWorld(2, 0, 0, 3.8, -9.5, 0.2),
      bounceFromWorld(3, 0, 0, 0.2, 9.8, 0.3),
      bounceFromWorld(4, 0, 0, 5.0, 10.0, 0.4),
    ]);
    assert.equal(summary.total, 4);
    assert.equal(summary.overall.inBoundsPct, 75);
    assert.equal(summary.far.count, 2);
    assert.equal(summary.near.count, 2);
  });

  it("el demo trae homografía, trayectoria y piques con margen", () => {
    const rally = buildDemoRally();
    assert.equal(rally.calibrated, true);
    assert.ok(rally.trajectory.length > 100);
    assert.ok(rally.bounces.length >= 6);
    assert.ok(rally.summary.total >= 6);
    assert.ok(rally.bounces.every((bounce) => Number.isFinite(bounce.marginCm)));
    assert.ok(rally.bounces.some((bounce) => bounce.inBounds));
  });
});
