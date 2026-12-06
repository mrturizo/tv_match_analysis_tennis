"""Contrato del detector de 14 puntos. El backend real se puede sustituir."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.types import Point2D


@runtime_checkable
class CourtDetector(Protocol):
    """Devuelve los 14 puntos en el orden canónico, o None si no hay cancha."""

    def detect(self, frame_bgr: NDArray[np.uint8]) -> tuple[Point2D, ...] | None:
        """Detecta intersecciones de líneas. No calcula la homografía publicada."""
