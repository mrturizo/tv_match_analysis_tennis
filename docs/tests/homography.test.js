import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { OUTER_WORLD } from "../js/geometry.js";
import {
  estimateHomography,
  invertHomography,
  projectPoint,
  projectPoints,
} from "../js/homography.js";
import { demoCorners } from "../js/demo.js";

describe("homografía", () => {
  it("recupera una afinidad y reproyecta el centro", () => {
    const src = [
      [0, 0],
      [2, 0],
      [2, 4],
      [0, 4],
    ];
    const dst = [
      [100, 50],
      [120, 50],
      [120, 90],
      [100, 90],
    ];
    const homography = estimateHomography(src, dst);
    const projected = projectPoint(homography, 1, 2);
    assert.ok(Math.abs(projected[0] - 110) < 1e-6);
    assert.ok(Math.abs(projected[1] - 70) < 1e-6);
  });

  it("reproyecta puntos en perspectiva", () => {
    const src = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0.5, 0.2],
      [0.2, 0.8],
    ];
    const known = [
      [2, 0.3, 10],
      [0.2, 3, 20],
      [0.001, 0.002, 1],
    ];
    const dst = projectPoints(known, src);
    const estimated = estimateHomography(src, dst);
    const roundtrip = projectPoints(estimated, src);
    for (let i = 0; i < dst.length; i += 1) {
      assert.ok(Math.abs(roundtrip[i][0] - dst[i][0]) < 1e-5);
      assert.ok(Math.abs(roundtrip[i][1] - dst[i][1]) < 1e-5);
    }
  });

  it("invierte la homografía de la cancha demo", () => {
    const corners = demoCorners();
    const worldToImage = estimateHomography(OUTER_WORLD, corners);
    const imageToWorld = invertHomography(worldToImage);
    const image = projectPoint(worldToImage, 0.2, -10.2);
    const world = projectPoint(imageToWorld, image[0], image[1]);
    assert.ok(Math.abs(world[0] - 0.2) < 1e-6);
    assert.ok(Math.abs(world[1] + 10.2) < 1e-6);
  });
});
