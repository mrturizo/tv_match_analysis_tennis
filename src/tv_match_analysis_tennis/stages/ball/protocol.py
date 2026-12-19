"""Contrato del detector de pelota."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.types import BallPoint


@runtime_checkable
class BallDetector(Protocol):
    """Devuelve la pelota de un cuadro. Una tupla vacía significa que no se buscó."""

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        """Una pelota visible trae coordenadas; si no se ve, ``visible`` es falso."""
