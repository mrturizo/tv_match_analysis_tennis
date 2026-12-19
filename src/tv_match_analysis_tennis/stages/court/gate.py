"""Compuerta de validez. Lógica pura sobre una máscara de líneas ya extraída.

Mide qué fracción de las muestras cae sobre píxeles de línea pintada. Si no
pasa el umbral, el llamador no debe calcular ni guardar una homografía.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.geometry import COURT_SEGMENTS
from tv_match_analysis_tennis.core.types import Point2D

Mask = NDArray[np.uint8]


@dataclass(frozen=True)
class GateResult:
    """Resultado de la compuerta. ``line_support`` está entre 0 y 1."""

    passed: bool
    line_support: float
    sampled: int
    on_line: int
    threshold: float


def _on_line(mask: Mask, x: float, y: float, radius: int) -> bool:
    height, width = mask.shape[:2]
    ix = int(round(x))
    iy = int(round(y))
    if ix < 0 or iy < 0 or ix >= width or iy >= height:
        return False
    x0 = max(0, ix - radius)
    x1 = min(width, ix + radius + 1)
    y0 = max(0, iy - radius)
    y1 = min(height, iy + radius + 1)
    window = mask[y0:y1, x0:x1]
    return bool(np.any(window > 0))


def _segment_samples(start: Point2D, end: Point2D, step: float) -> list[tuple[float, float]]:
    dx = end.x - start.x
    dy = end.y - start.y
    length = float(np.hypot(dx, dy))
    if length < 1e-6:
        return [(start.x, start.y)]
    count = max(int(length // step), 1)
    return [(start.x + dx * i / count, start.y + dy * i / count) for i in range(count + 1)]


def evaluate_gate(
    points: Sequence[Point2D],
    line_mask: Mask,
    *,
    threshold: float = 0.55,
    radius: int = 3,
    min_span_px: float = 40.0,
    segments: Sequence[tuple[int, int]] = COURT_SEGMENTS,
    sample_step: float = 4.0,
) -> GateResult:
    """Acepta los puntos solo si cubren la cancha y caen sobre la pintura."""

    if len(points) != 14:
        return GateResult(False, 0.0, 0, 0, threshold)
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    span_ok = (max(xs) - min(xs) >= min_span_px) and (max(ys) - min(ys) >= min_span_px)
    if not _outer_quad_convex(points):
        return GateResult(False, 0.0, 0, 0, threshold)
    samples: list[tuple[float, float]] = []
    for start_index, end_index in segments:
        samples.extend(_segment_samples(points[start_index], points[end_index], sample_step))
    on_line = sum(1 for x, y in samples if _on_line(line_mask, x, y, radius))
    sampled = len(samples)
    support = float(on_line) / float(sampled) if sampled else 0.0
    passed = span_ok and sampled > 0 and support >= threshold
    return GateResult(passed, support, sampled, on_line, threshold)


def _outer_quad_convex(points: Sequence[Point2D]) -> bool:
    """El cuadrilátero de dobles tiene que ser convexo y no degenerado."""

    outer = np.array(
        [
            [points[0].x, points[0].y],
            [points[1].x, points[1].y],
            [points[3].x, points[3].y],
            [points[2].x, points[2].y],
        ],
        dtype=np.float32,
    )
    if not np.isfinite(outer).all():
        return False
    return bool(cv2.isContourConvex(outer.reshape(-1, 1, 2)))
