"""Pelota por movimiento, color y continuidad. Sin pesos.

Tres cuadros de diferencia temporal, máscara de fondo estático (logos tipo
``tdp``), blob amarillo/verde pequeño dentro de la cancha expandida y un
Kalman 2D para no saltar a un anuncio quieto.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import BallConfig
from tv_match_analysis_tennis.core.types import BallPoint, CourtModel

Gray = NDArray[np.uint8]


class _Kalman2D:
    """Filtro de velocidad constante en píxeles."""

    def __init__(self) -> None:
        self._x = np.zeros(4, dtype=np.float64)
        self._p = np.eye(4, dtype=np.float64) * 50.0
        self._ready = False

    def reset(self) -> None:
        self._ready = False
        self._p = np.eye(4, dtype=np.float64) * 50.0

    def predict(self) -> tuple[float, float] | None:
        if not self._ready:
            return None
        transition = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        process = np.eye(4, dtype=np.float64) * 0.8
        self._x = transition @ self._x
        self._p = transition @ self._p @ transition.T + process
        return float(self._x[0]), float(self._x[1])

    def position(self) -> tuple[float, float] | None:
        if not self._ready:
            return None
        return float(self._x[0]), float(self._x[1])

    def update(self, x: float, y: float) -> None:
        measurement = np.array([x, y], dtype=np.float64)
        if not self._ready:
            self._x[:] = (x, y, 0.0, 0.0)
            self._ready = True
            return
        observe = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        noise = np.eye(2, dtype=np.float64) * 4.0
        innovation = measurement - observe @ self._x
        cov = observe @ self._p @ observe.T + noise
        gain = self._p @ observe.T @ np.linalg.inv(cov)
        self._x = self._x + gain @ innovation
        self._p = (np.eye(4) - gain @ observe) @ self._p


def _court_polygon(court: CourtModel | None, expand: float = 1.18) -> NDArray[np.float32] | None:
    if court is None or not court.valid or len(court.points) != 14:
        return None
    outer = np.array(
        [
            [court.points[0].x, court.points[0].y],
            [court.points[1].x, court.points[1].y],
            [court.points[3].x, court.points[3].y],
            [court.points[2].x, court.points[2].y],
        ],
        dtype=np.float32,
    )
    center = outer.mean(axis=0)
    expanded = center + (outer - center) * expand
    return expanded.astype(np.float32)


def _inside_polygon(polygon: NDArray[np.float32] | None, x: float, y: float) -> bool:
    if polygon is None:
        return True
    return cv2.pointPolygonTest(polygon.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0


class MotionBallDetector:
    """Backend por defecto de TV: movimiento + color, sin checkpoint."""

    def __init__(self, config: BallConfig) -> None:
        self._config = config
        self._prev: list[Gray] = []
        self._static_hits: NDArray[np.uint16] | None = None
        self._kalman = _Kalman2D()
        self._court: CourtModel | None = None
        self._misses = 0

    def set_court(self, court: CourtModel | None) -> None:
        """La etapa llama esto en cada cuadro muestreado."""

        self._court = court

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self._update_static(gray)
        self._prev.append(gray)
        if len(self._prev) > 3:
            self._prev = self._prev[-3:]
        if len(self._prev) < 3:
            return (BallPoint(frame_index, None, None, 0.0, False),)
        candidate = self._best_blob(frame_bgr, gray)
        predicted = self._kalman.predict()
        if candidate is None:
            self._misses += 1
            if self._misses > 4:
                self._kalman.reset()
            return (BallPoint(frame_index, None, None, 0.0, False),)
        x, y, score = candidate
        if predicted is not None:
            jump = float(np.hypot(x - predicted[0], y - predicted[1]))
            if jump > 80.0 and score < 0.7:
                self._misses += 1
                return (BallPoint(frame_index, None, None, 0.0, False),)
        self._kalman.update(x, y)
        self._misses = 0
        return (
            BallPoint(
                frame_index=frame_index,
                x=x,
                y=y,
                confidence=score,
                visible=True,
            ),
        )

    def _update_static(self, gray: Gray) -> None:
        if self._static_hits is None or self._static_hits.shape != gray.shape:
            self._static_hits = np.zeros(gray.shape, dtype=np.uint16)
            return
        previous = self._prev[-1] if self._prev else gray
        still = cv2.absdiff(gray, previous) < 8
        hits = self._static_hits
        hits[still] = np.minimum(hits[still] + 1, 1000)
        hits[~still] = 0

    def _best_blob(
        self,
        frame_bgr: NDArray[np.uint8],
        gray: Gray,
    ) -> tuple[float, float, float] | None:
        prev1 = self._prev[-2]
        prev2 = self._prev[-3]
        motion = (cv2.absdiff(gray, prev1) > 12) & (cv2.absdiff(gray, prev2) > 12)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (15, 70, 80), (45, 255, 255))
        bright = cv2.inRange(hsv, (0, 0, 190), (180, 70, 255))
        color = cv2.bitwise_or(yellow, bright)
        static = np.zeros(gray.shape, dtype=bool)
        if self._static_hits is not None:
            static = self._static_hits >= 4
        keep = motion & (color > 0) & (~static)
        mask = keep.astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        _count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        polygon = _court_polygon(self._court)
        predicted = self._kalman.position()
        best: tuple[float, float, float, float] | None = None
        for label in range(1, stats.shape[0]):
            _x, _y, width, height, area = (int(value) for value in stats[label])
            if area < 4 or area > 180 or width < 2 or height < 2:
                continue
            aspect = width / float(height)
            if aspect < 0.4 or aspect > 2.5:
                continue
            cx = float(centroids[label][0])
            cy = float(centroids[label][1])
            if not _inside_polygon(polygon, cx, cy):
                continue
            score = 0.55 + min(area, 40) / 100.0
            rank = score
            if predicted is not None:
                dist = float(np.hypot(cx - predicted[0], cy - predicted[1]))
                rank = score + max(0.0, 1.0 - dist / 80.0)
            if best is None or rank > best[0]:
                best = (rank, cx, cy, min(score, 0.95))
        if best is None:
            return None
        return best[1], best[2], best[3]


def motion_factory(config: BallConfig) -> MotionBallDetector:
    """Fábrica del backend ``motion``."""

    return MotionBallDetector(config)
