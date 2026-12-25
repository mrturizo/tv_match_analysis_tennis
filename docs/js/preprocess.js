/** Preproceso ONNX: estirado bilineal 640×640, RGB [0,1], ImageNet, NCHW. */

import { IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE } from "./geometry.js";

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

export function sampleBilinearRgb(rgb, width, height, x, y) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = x0 + 1;
  const y1 = y0 + 1;
  const wx = x - x0;
  const wy = y - y0;
  const read = (px, py, channel) => {
    const cx = clamp(px, 0, width - 1);
    const cy = clamp(py, 0, height - 1);
    return rgb[(cy * width + cx) * 3 + channel];
  };
  const out = [0, 0, 0];
  for (let channel = 0; channel < 3; channel += 1) {
    const v00 = read(x0, y0, channel);
    const v10 = read(x1, y0, channel);
    const v01 = read(x0, y1, channel);
    const v11 = read(x1, y1, channel);
    const top = v00 * (1 - wx) + v10 * wx;
    const bottom = v01 * (1 - wx) + v11 * wx;
    out[channel] = top * (1 - wy) + bottom * wy;
  }
  return out;
}

export function rgbaToRgb(rgba, width, height) {
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return rgb;
}

export function imagenetNormalize(channel01, channel) {
  return (channel01 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel];
}

export function preprocessRgb(rgb, width, height, size = INPUT_SIZE) {
  const tensor = new Float32Array(1 * 3 * size * size);
  const plane = size * size;
  for (let y = 0; y < size; y += 1) {
    const srcY = ((y + 0.5) * height) / size - 0.5;
    for (let x = 0; x < size; x += 1) {
      const srcX = ((x + 0.5) * width) / size - 0.5;
      const sample = sampleBilinearRgb(rgb, width, height, srcX, srcY);
      const offset = y * size + x;
      for (let channel = 0; channel < 3; channel += 1) {
        tensor[channel * plane + offset] = imagenetNormalize(sample[channel] / 255, channel);
      }
    }
  }
  return tensor;
}

export function preprocessImageData(imageData, size = INPUT_SIZE) {
  const rgb = rgbaToRgb(imageData.data, imageData.width, imageData.height);
  return preprocessRgb(rgb, imageData.width, imageData.height, size);
}
