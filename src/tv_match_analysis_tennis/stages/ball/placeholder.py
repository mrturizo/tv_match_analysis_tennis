"""Pelota sintética: un blob amarillo pequeño. No es un modelo entrenado."""

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import BallConfig
from tv_match_analysis_tennis.core.types import BallPoint


class PlaceholderBallDetector:
    """Busca un círculo amarillo. Si no hay, deja el cuadro sin pelota visible."""

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (15, 80, 80), (40, 255, 255))
        _count, _labels, stats, centroids = cv2.connectedComponentsWithStats(yellow)
        best: tuple[int, int, int] | None = None
        for label in range(1, stats.shape[0]):
            _x, _y, width, height, area = (int(value) for value in stats[label])
            if area < 8 or area > 500 or width < 2 or height < 2:
                continue
            aspect = width / height if height else 0.0
            if aspect < 0.5 or aspect > 2.0:
                continue
            if best is None or area < best[0]:
                best = (area, label, int(area))
        if best is None:
            return (
                BallPoint(
                    frame_index=frame_index,
                    x=None,
                    y=None,
                    confidence=0.0,
                    visible=False,
                ),
            )
        label = best[1]
        center = centroids[label]
        return (
            BallPoint(
                frame_index=frame_index,
                x=float(center[0]),
                y=float(center[1]),
                confidence=0.8,
                visible=True,
            ),
        )


def placeholder_factory(_config: BallConfig) -> PlaceholderBallDetector:
    """Fábrica del backend ``placeholder``."""

    return PlaceholderBallDetector()
