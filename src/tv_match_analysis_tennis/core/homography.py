"""Homografía por DLT normalizado, sin depender de OpenCV."""

import math
from typing import cast

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.types import Homography

FloatArray = NDArray[np.float64]


def _normalize(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    centroid = points.mean(axis=0)
    shifted = points - centroid
    mean_distance = float(np.linalg.norm(shifted, axis=1).mean())
    if mean_distance < 1e-12:
        raise ValueError("degenerate point set")
    scale = math.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0.0, -scale * float(centroid[0])],
            [0.0, scale, -scale * float(centroid[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    homogeneous = np.column_stack((points, np.ones(points.shape[0], dtype=np.float64)))
    normalized = (transform @ homogeneous.T).T
    return normalized, transform


def estimate_homography(src: FloatArray, dst: FloatArray) -> FloatArray:
    """Estima la homografía 3x3 que lleva ``src`` (Nx2) a ``dst`` (Nx2)."""

    src64 = np.asarray(src, dtype=np.float64)
    dst64 = np.asarray(dst, dtype=np.float64)
    if src64.ndim != 2 or src64.shape != dst64.shape or src64.shape[1] != 2:
        raise ValueError("src and dst must be Nx2 arrays of the same shape")
    if src64.shape[0] < 4:
        raise ValueError("at least 4 point pairs are required")

    src_n, transform_src = _normalize(src64)
    dst_n, transform_dst = _normalize(dst64)
    rows: list[list[float]] = []
    for index in range(src_n.shape[0]):
        x = float(src_n[index, 0])
        y = float(src_n[index, 1])
        u = float(dst_n[index, 0])
        v = float(dst_n[index, 1])
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    design = np.asarray(rows, dtype=np.float64)
    _u, _s, vh = np.linalg.svd(design)
    normalized = vh[-1].reshape(3, 3)
    homography = np.linalg.inv(transform_dst) @ normalized @ transform_src
    scale = float(homography[2, 2])
    if abs(scale) < 1e-12:
        raise ValueError("degenerate homography")
    scaled = np.asarray(homography / scale, dtype=np.float64)
    return cast(FloatArray, scaled)


def project_points(homography: FloatArray, points: FloatArray) -> FloatArray:
    """Aplica una homografía 3x3 a puntos Nx2."""

    matrix = np.asarray(homography, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("homography must be 3x3")
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be Nx2")
    homogeneous = np.column_stack((pts, np.ones(pts.shape[0], dtype=np.float64)))
    projected = (matrix @ homogeneous.T).T
    weight = projected[:, 2:3]
    if np.any(np.abs(weight) < 1e-12):
        raise ValueError("point projects to infinity")
    return projected[:, :2] / weight


def homography_to_tuple(homography: FloatArray) -> Homography:
    """Convierte una matriz 3x3 a una tupla congelable."""

    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("homography must be 3x3")
    rows: list[tuple[float, float, float]] = []
    for index in range(3):
        rows.append((float(matrix[index, 0]), float(matrix[index, 1]), float(matrix[index, 2])))
    return (rows[0], rows[1], rows[2])


def homography_from_tuple(homography: Homography) -> FloatArray:
    """Reconstruye la matriz a partir de la tupla guardada en los artefactos."""

    return np.array(homography, dtype=np.float64)
