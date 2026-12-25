/** Pista automática de esquinas a partir de pintura blanca, como opencv_lines. */

function whiteMask(imageData) {
  const { data, width, height } = imageData;
  const mask = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const sat = max === 0 ? 0 : (max - min) / max;
    if (max >= 200 && sat <= 0.28) {
      mask[p] = 1;
    }
  }
  return mask;
}

function quadArea(corners) {
  let sum = 0;
  for (let i = 0; i < 4; i += 1) {
    const [x1, y1] = corners[i];
    const [x2, y2] = corners[(i + 1) % 4];
    sum += x1 * y2 - x2 * y1;
  }
  return Math.abs(sum) / 2;
}

export function hintOuterCorners(imageData) {
  const { width, height } = imageData;
  const mask = whiteMask(imageData);
  const points = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (mask[y * width + x]) {
        points.push([x, y]);
      }
    }
  }
  if (points.length < 80) {
    return null;
  }
  if (points.length / (width * height) > 0.2) {
    return null;
  }
  let farLeft = points[0];
  let farRight = points[0];
  let nearRight = points[0];
  let nearLeft = points[0];
  let minSum = Infinity;
  let maxSum = -Infinity;
  let maxDiff = -Infinity;
  let minDiff = Infinity;
  for (const point of points) {
    const sum = point[0] + point[1];
    const diff = point[0] - point[1];
    if (sum < minSum) {
      minSum = sum;
      farLeft = point;
    }
    if (sum > maxSum) {
      maxSum = sum;
      nearRight = point;
    }
    if (diff > maxDiff) {
      maxDiff = diff;
      farRight = point;
    }
    if (diff < minDiff) {
      minDiff = diff;
      nearLeft = point;
    }
  }
  const corners = [farLeft, farRight, nearRight, nearLeft];
  if (quadArea(corners) < 0.08 * width * height) {
    return null;
  }
  return corners.map(([x, y]) => [x, y]);
}

export function defaultTvCorners(width, height) {
  return [
    [width * 0.28, height * 0.16],
    [width * 0.72, height * 0.16],
    [width * 0.92, height * 0.88],
    [width * 0.08, height * 0.88],
  ];
}
