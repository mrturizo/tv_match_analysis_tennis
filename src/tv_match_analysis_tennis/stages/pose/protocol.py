"""Contrato del estimador de pose."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.types import Pose2D, Track


@runtime_checkable
class PoseEstimator(Protocol):
    """Estima una pose por jugador en un cuadro."""

    def estimate(
        self,
        frame_bgr: NDArray[np.uint8],
        frame_index: int,
        tracks: tuple[Track, ...],
    ) -> tuple[Pose2D, ...]:
        """Puede devolver una tupla vacía si el backend es un placeholder."""
