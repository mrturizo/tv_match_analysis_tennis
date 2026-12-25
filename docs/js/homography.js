/** Homografía 3×3 por DLT normalizado, igual que core/homography.py. */

function matMul(a, b) {
  const rows = a.length;
  const cols = b[0].length;
  const inner = b.length;
  const out = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (let i = 0; i < rows; i += 1) {
    for (let k = 0; k < inner; k += 1) {
      const aik = a[i][k];
      for (let j = 0; j < cols; j += 1) {
        out[i][j] += aik * b[k][j];
      }
    }
  }
  return out;
}

function invert3(matrix) {
  const a = matrix[0][0];
  const b = matrix[0][1];
  const c = matrix[0][2];
  const d = matrix[1][0];
  const e = matrix[1][1];
  const f = matrix[1][2];
  const g = matrix[2][0];
  const h = matrix[2][1];
  const i = matrix[2][2];
  const A = e * i - f * h;
  const B = f * g - d * i;
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) {
    throw new Error("matriz singular");
  }
  const invDet = 1 / det;
  return [
    [A * invDet, (c * h - b * i) * invDet, (b * f - c * e) * invDet],
    [B * invDet, (a * i - c * g) * invDet, (c * d - a * f) * invDet],
    [C * invDet, (b * g - a * h) * invDet, (a * e - b * d) * invDet],
  ];
}

function normalizePoints(points) {
  const n = points.length;
  let cx = 0;
  let cy = 0;
  for (const [x, y] of points) {
    cx += x;
    cy += y;
  }
  cx /= n;
  cy /= n;
  let meanDistance = 0;
  for (const [x, y] of points) {
    meanDistance += Math.hypot(x - cx, y - cy);
  }
  meanDistance /= n;
  if (meanDistance < 1e-12) {
    throw new Error("conjunto de puntos degenerado");
  }
  const scale = Math.SQRT2 / meanDistance;
  const transform = [
    [scale, 0, -scale * cx],
    [0, scale, -scale * cy],
    [0, 0, 1],
  ];
  const normalized = points.map(([x, y]) => [scale * (x - cx), scale * (y - cy)]);
  return { normalized, transform };
}

function columnNorms(columns) {
  return columns.map((column) => {
    let sum = 0;
    for (const value of column) {
      sum += value * value;
    }
    return Math.sqrt(sum);
  });
}

function smallestSingularVector(design) {
  const rows = design.length;
  const cols = design[0].length;
  const work = Array.from({ length: cols }, (_, col) => {
    const column = Array(rows);
    for (let row = 0; row < rows; row += 1) {
      column[row] = design[row][col];
    }
    return column;
  });
  const vectors = Array.from({ length: cols }, (_, i) => {
    const row = Array(cols).fill(0);
    row[i] = 1;
    return row;
  });

  for (let sweep = 0; sweep < 40; sweep += 1) {
    let rotated = false;
    for (let p = 0; p < cols - 1; p += 1) {
      for (let q = p + 1; q < cols; q += 1) {
        let app = 0;
        let aqq = 0;
        let apq = 0;
        for (let row = 0; row < rows; row += 1) {
          const wp = work[p][row];
          const wq = work[q][row];
          app += wp * wp;
          aqq += wq * wq;
          apq += wp * wq;
        }
        if (Math.abs(apq) <= 1e-15 * Math.sqrt(app * aqq + 1e-30)) {
          continue;
        }
        rotated = true;
        const tau = (aqq - app) / (2 * apq);
        const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        for (let row = 0; row < rows; row += 1) {
          const wp = work[p][row];
          const wq = work[q][row];
          work[p][row] = c * wp - s * wq;
          work[q][row] = s * wp + c * wq;
        }
        for (let k = 0; k < cols; k += 1) {
          const vip = vectors[k][p];
          const viq = vectors[k][q];
          vectors[k][p] = c * vip - s * viq;
          vectors[k][q] = s * vip + c * viq;
        }
      }
    }
    if (!rotated) {
      break;
    }
  }

  const norms = columnNorms(work);
  let minIndex = 0;
  for (let i = 1; i < norms.length; i += 1) {
    if (norms[i] < norms[minIndex]) {
      minIndex = i;
    }
  }
  return vectors.map((row) => row[minIndex]);
}

export function estimateHomography(src, dst) {
  if (!Array.isArray(src) || !Array.isArray(dst) || src.length !== dst.length) {
    throw new Error("src y dst deben ser arreglos Nx2 del mismo tamaño");
  }
  if (src.length < 4) {
    throw new Error("se requieren al menos 4 pares de puntos");
  }
  const srcN = normalizePoints(src);
  const dstN = normalizePoints(dst);
  const rows = [];
  for (let index = 0; index < srcN.normalized.length; index += 1) {
    const [x, y] = srcN.normalized[index];
    const [u, v] = dstN.normalized[index];
    rows.push([-x, -y, -1, 0, 0, 0, u * x, u * y, u]);
    rows.push([0, 0, 0, -x, -y, -1, v * x, v * y, v]);
  }
  const vector = smallestSingularVector(rows);
  const normalized = [vector.slice(0, 3), vector.slice(3, 6), vector.slice(6, 9)];
  const homography = matMul(invert3(dstN.transform), matMul(normalized, srcN.transform));
  const scale = homography[2][2];
  if (Math.abs(scale) < 1e-12) {
    throw new Error("homografía degenerada");
  }
  return homography.map((row) => row.map((value) => value / scale));
}

export function invertHomography(homography) {
  return invert3(homography);
}

export function projectPoint(homography, x, y) {
  const w = homography[2][0] * x + homography[2][1] * y + homography[2][2];
  if (Math.abs(w) < 1e-12) {
    throw new Error("el punto se proyecta al infinito");
  }
  return [
    (homography[0][0] * x + homography[0][1] * y + homography[0][2]) / w,
    (homography[1][0] * x + homography[1][1] * y + homography[1][2]) / w,
  ];
}

export function projectPoints(homography, points) {
  return points.map(([x, y]) => projectPoint(homography, x, y));
}

export function homographyFromCorners(imageCorners, worldCorners) {
  return estimateHomography(imageCorners, worldCorners);
}
