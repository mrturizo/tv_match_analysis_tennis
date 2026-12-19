"""Contrato del detector de jugadores."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.types import Detection


@runtime_checkable
class PlayerDetector(Protocol):
    """Devuelve cajas de personas candidatas en un cuadro."""

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[Detection, ...]:
        """No asigna lado ni identidad. Eso lo hace la selección por homografía."""
