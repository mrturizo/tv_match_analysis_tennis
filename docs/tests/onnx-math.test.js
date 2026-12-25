import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { INPUT_SIZE } from "../js/geometry.js";
import { imagenetNormalize, preprocessRgb } from "../js/preprocess.js";
import { ballConfidence, decodeDetections, sigmoid } from "../js/postprocess.js";

describe("preproceso y postproceso ONNX", () => {
  it("aplica sigmoide estable y el canal 0 de labels", () => {
    assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
    assert.ok(sigmoid(20) > 0.999);
    assert.ok(sigmoid(-20) < 0.001);
    const labels = new Float32Array([0, 4, 2.2, -3]);
    assert.ok(Math.abs(ballConfidence(labels, 0) - 0.5) < 1e-6);
    assert.ok(ballConfidence(labels, 1) > 0.9);
  });

  it("normaliza un cuadro sólido con ImageNet y deja NCHW 1x3x640x640", () => {
    const width = 8;
    const height = 4;
    const rgb = new Uint8Array(width * height * 3);
    for (let i = 0; i < rgb.length; i += 3) {
      rgb[i] = 255;
      rgb[i + 1] = 0;
      rgb[i + 2] = 0;
    }
    const tensor = preprocessRgb(rgb, width, height);
    assert.equal(tensor.length, 3 * INPUT_SIZE * INPUT_SIZE);
    const plane = INPUT_SIZE * INPUT_SIZE;
    const r = tensor[10];
    const g = tensor[plane + 10];
    const b = tensor[2 * plane + 10];
    assert.ok(Math.abs(r - imagenetNormalize(1, 0)) < 1e-5);
    assert.ok(Math.abs(g - imagenetNormalize(0, 1)) < 1e-5);
    assert.ok(Math.abs(b - imagenetNormalize(0, 2)) < 1e-5);
  });

  it("decodifica cxcywh normalizado y filtra por umbral", () => {
    const dets = new Float32Array(300 * 4);
    const labels = new Float32Array(300 * 2).fill(-8);
    dets[0] = 0.5;
    dets[1] = 0.25;
    dets[2] = 0.02;
    dets[3] = 0.03;
    labels[0] = 2.0;
    labels[2] = -4;
    const kept = decodeDetections(dets, labels, 200, 100, 0.3);
    assert.equal(kept.length, 1);
    assert.ok(Math.abs(kept[0].x - 100) < 1e-6);
    assert.ok(Math.abs(kept[0].y - 25) < 1e-6);
    assert.ok(kept[0].score > 0.8);
  });
});
