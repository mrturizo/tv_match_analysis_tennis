"""Detector placeholder: líneas blancas con OpenCV y plantilla de 14 puntos.

Sirve para una cancha limpia, como la de las pruebas sintéticas. No es un
modelo entrenado y no carga pesos. Asume que el fondo lejano está arriba.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import CourtConfig
from tv_match_analysis_tennis.core.geometry import outer_world_array, world_points_array
from tv_match_analysis_tennis.core.homography import estimate_homography, project_points
from tv_match_analysis_tennis.core.registry import Registry
from tv_match_analysis_tennis.core.types import Point2D
from tv_match_analysis_tennis.stages.court.farin import farin_factory
from tv_match_analysis_tennis.stages.court.protocol import CourtDetector

Mask = NDArray[np.uint8]


def white_line_mask(frame_bgr: NDArray[np.uint8]) -> Mask:
    """Píxeles claros y poco saturados: la pintura blanca de las líneas."""

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 200), (180, 55, 255))


def _quad_area(corners: NDArray[np.float64]) -> float:
    x = corners[:, 0]
    y = corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _outer_corners(mask: Mask) -> NDArray[np.float64] | None:
    ys, xs = np.nonzero(mask)
    if xs.size < 80:
        return None
    height, width = mask.shape[:2]
    if xs.size / float(height * width) > 0.2:
        return None
    points = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    sums = points[:, 0] + points[:, 1]
    diffs = points[:, 0] - points[:, 1]
    far_left = points[int(np.argmin(sums))]
    near_right = points[int(np.argmax(sums))]
    far_right = points[int(np.argmax(diffs))]
    near_left = points[int(np.argmin(diffs))]
    corners = np.vstack([far_left, far_right, near_right, near_left])
    if _quad_area(corners) < 0.08 * height * width:
        return None
    return corners


def _window_has_line(mask: Mask, x: float, y: float, radius: int) -> bool:
    height, width = mask.shape[:2]
    ix = int(round(x))
    iy = int(round(y))
    if ix < 0 or iy < 0 or ix >= width or iy >= height:
        return False
    x0 = max(0, ix - radius)
    x1 = min(width, ix + radius + 1)
    y0 = max(0, iy - radius)
    y1 = min(height, iy + radius + 1)
    return bool(np.any(mask[y0:y1, x0:x1] > 0))


def _snap(mask: Mask, x: float, y: float, radius: int) -> tuple[float, float]:
    height, width = mask.shape[:2]
    ix = int(round(x))
    iy = int(round(y))
    x0 = max(0, ix - radius)
    x1 = min(width, ix + radius + 1)
    y0 = max(0, iy - radius)
    y1 = min(height, iy + radius + 1)
    window = mask[y0:y1, x0:x1]
    local_y, local_x = np.nonzero(window)
    if local_x.size == 0:
        return x, y
    return float(local_x.mean() + x0), float(local_y.mean() + y0)


class OpenCVLineCourtDetector:
    """Propone 14 puntos a partir de las esquinas de las líneas blancas."""

    def detect(self, frame_bgr: NDArray[np.uint8]) -> tuple[Point2D, ...] | None:
        mask = white_line_mask(frame_bgr)
        corners = _outer_corners(mask)
        if corners is None:
            return None
        try:
            world_to_image = estimate_homography(outer_world_array(), corners)
            projected = project_points(world_to_image, world_points_array())
        except ValueError:
            return None
        snapped: list[Point2D] = []
        for x_coord, y_coord in projected:
            x_value = float(x_coord)
            y_value = float(y_coord)
            if _window_has_line(mask, x_value, y_value, radius=2):
                snapped.append(Point2D(x_value, y_value))
                continue
            sx, sy = _snap(mask, x_value, y_value, radius=14)
            snapped.append(Point2D(sx, sy))
        return tuple(snapped)


def _factory(_config: CourtConfig) -> OpenCVLineCourtDetector:
    return OpenCVLineCourtDetector()


def court_detector_registry() -> Registry[CourtDetector, CourtConfig]:
    """Registro de detectores de cancha.

    ``farin`` es el ajuste real. ``placeholder``, ``synthetic`` y
    ``opencv_lines`` dejan el detector rápido de las pruebas.
    """

    registry: Registry[CourtDetector, CourtConfig] = Registry()
    registry.register("opencv_lines", _factory)
    registry.register("placeholder", _factory)
    registry.register("synthetic", _factory)
    registry.register("farin", farin_factory)
    return registry
