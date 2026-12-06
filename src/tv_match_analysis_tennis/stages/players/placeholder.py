"""Detector placeholder: manchas oscuras que no son cancha ni línea.

No es un detector de personas. El de producción puede sustituirlo por el
registro sin cambiar la selección por lado de la red.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import PlayersConfig
from tv_match_analysis_tennis.core.types import Detection


class PlaceholderPlayerDetector:
    """Encuentra blobs oscuros de tamaño compatible con un jugador sintético."""

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[Detection, ...]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 70))
        _count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(dark)
        found: list[Detection] = []
        for label in range(1, stats.shape[0]):
            x, y, width, height, area = (int(value) for value in stats[label])
            if area < 80 or area > 8000 or height < 8 or width < 6:
                continue
            found.append(
                Detection(
                    frame_index=frame_index,
                    class_name="player",
                    confidence=0.9,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + width),
                    y2=float(y + height),
                )
            )
        return tuple(found)


def placeholder_factory(_config: PlayersConfig) -> PlaceholderPlayerDetector:
    """Fábrica registrada con el nombre ``placeholder``."""

    return PlaceholderPlayerDetector()
