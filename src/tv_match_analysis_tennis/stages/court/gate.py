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


def _baseline_width(left: Point2D, right: Point2D) -> float:
    return float(np.hypot(right.x - left.x, right.y - left.y))


def _polygon_area(points: Sequence[Point2D]) -> float:
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    return 0.5 * abs(
        sum(xs[index] * ys[(index + 1) % 4] - xs[(index + 1) % 4] * ys[index] for index in range(4))
    )


def court_geometry_ok(
    points: Sequence[Point2D],
    frame_width: int,
    frame_height: int,
) -> bool:
    """Rechaza canchas diminutas, vallas y perspectivas que no son de TV.

    Una toma de cámara alta muestra la línea de fondo cercana más ancha y más
    abajo que la lejana, y la cancha ocupa una fracción real del cuadro. Un
    rectángulo de 90–150 px sobre un anuncio no pasa estos mínimos.
    """

    if len(points) != 14 or frame_width <= 0 or frame_height <= 0:
        return False
    far_left, far_right = points[0], points[1]
    near_left, near_right = points[2], points[3]
    near_width = _baseline_width(near_left, near_right)
    far_width = _baseline_width(far_left, far_right)
    if near_width < 0.25 * frame_width:
        return False
    if far_width < 0.12 * frame_width:
        return False
    ys = [point.y for point in points]
    if (max(ys) - min(ys)) < 0.18 * frame_height:
        return False
    outer = (far_left, far_right, near_right, near_left)
    if _polygon_area(outer) < 0.06 * float(frame_width * frame_height):
        return False
    far_y = 0.5 * (far_left.y + far_right.y)
    near_y = 0.5 * (near_left.y + near_right.y)
    if near_y <= far_y:
        return False
    if near_width <= far_width * 1.05:
        return False
    center_y = 0.5 * (far_y + near_y)
    return center_y >= 0.25 * frame_height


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
    height, width = line_mask.shape[:2]
    if not _outer_quad_convex(points) or not court_geometry_ok(points, width, height):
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
