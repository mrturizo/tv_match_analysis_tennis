import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { OUTER_WORLD } from "../js/geometry.js";
import { estimateHomography, invertHomography, projectPoint } from "../js/homography.js";
import { demoCorners } from "../js/demo.js";
import {
  filterSpareBalls,
  keepTopCandidates,
  outsideCourtMargin,
  selectBestBallTrack,
} from "../js/spare-ball.js";

describe("filtro de pelota de recambio", () => {
  const corners = demoCorners();
  const imageToWorld = invertHomography(estimateHomography(OUTER_WORLD, corners));
  const worldToImage = estimateHomography(OUTER_WORLD, corners);

  it("marca como fuera una pelota al lado de la cancha", () => {
    const [x, y] = projectPoint(worldToImage, 7.2, 1.2);
    assert.equal(outsideCourtMargin(x, y, imageToWorld, 1.2), true);
    const inside = projectPoint(worldToImage, 0.2, -8);
    assert.equal(outsideCourtMargin(inside[0], inside[1], imageToWorld, 1.2), false);
  });

  it("descarta una detección quieta y conserva la pelota en juego", () => {
    const spare = projectPoint(worldToImage, 6.3, 0.4);
    const frames = [];
    for (let i = 0; i < 8; i += 1) {
      const moving = projectPoint(worldToImage, -1 + i * 0.3, -9 + i * 0.4);
      frames.push([
        { x: spare[0], y: spare[1], score: 0.91 },
        { x: moving[0], y: moving[1], score: 0.8 },
      ]);
    }
    const filtered = filterSpareBalls(frames, {
      enabled: true,
      imageToWorld,
      radiusPx: 12,
      minFrames: 4,
      courtMarginM: 1.2,
    });
    for (const detections of filtered) {
      assert.equal(detections.length, 1);
      assert.ok(detections[0].score === 0.8);
    }
    const track = selectBestBallTrack(frames, { enabled: true, imageToWorld });
    assert.equal(track.filter((point) => point.visible).length, 8);
  });

  it("si el filtro está apagado deja pasar la detección quieta", () => {
    const spare = { x: 40, y: 40, score: 0.95 };
    const frames = Array.from({ length: 6 }, () => [spare]);
    const filtered = filterSpareBalls(frames, { enabled: false });
    assert.equal(filtered[0].length, 1);
  });

  it("conserva solo los mejores candidatos por cuadro", () => {
    const detections = [
      { x: 1, y: 1, score: 0.4 },
      { x: 2, y: 2, score: 0.95 },
      { x: 3, y: 3, score: 0.7 },
      { x: 4, y: 4, score: 0.2 },
      { x: 5, y: 5, score: 0.81 },
      { x: 6, y: 6, score: 0.66 },
    ];
    const top = keepTopCandidates(detections, 5);
    assert.equal(top.length, 5);
    assert.deepEqual(
      top.map((detection) => detection.score),
      [0.95, 0.81, 0.7, 0.66, 0.4],
    );
  });

  it("si la top-1 es una pelota quieta y la top-2 es la pelota en juego, conserva la pelota en juego", () => {
    const spare = projectPoint(worldToImage, 6.3, 0.4);
    const frames = [];
    const movingPoints = [];
    for (let i = 0; i < 8; i += 1) {
      const moving = projectPoint(worldToImage, -1 + i * 0.3, -9 + i * 0.4);
      movingPoints.push(moving);
      frames.push([
        { x: spare[0], y: spare[1], score: 0.94 },
        { x: moving[0], y: moving[1], score: 0.71 },
        { x: moving[0] + 40, y: moving[1] + 30, score: 0.22 },
      ]);
    }

    const onlyTop1 = frames.map((detections) => keepTopCandidates(detections, 1));
    const lostTrack = selectBestBallTrack(onlyTop1, {
      enabled: true,
      imageToWorld,
      topK: 1,
    });
    assert.equal(
      lostTrack.filter((point) => point.visible).length,
      0,
      "si solo se guarda la top-1 quieta, el filtro deja el cuadro sin pelota",
    );

    const track = selectBestBallTrack(frames, { enabled: true, imageToWorld, topK: 5 });
    assert.equal(track.filter((point) => point.visible).length, 8);
    track.forEach((point, index) => {
      assert.equal(point.visible, true);
      assert.ok(Math.abs(point.x - movingPoints[index][0]) < 1e-6);
      assert.ok(Math.abs(point.y - movingPoints[index][1]) < 1e-6);
      assert.equal(point.score, 0.71);
    });
  });
});
