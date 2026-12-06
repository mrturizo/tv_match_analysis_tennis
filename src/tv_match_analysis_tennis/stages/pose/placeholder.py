"""Backend vacío. Mantiene el contrato cuando la pose está apagada."""

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import PoseConfig
from tv_match_analysis_tennis.core.types import Pose2D, Track


class PlaceholderPoseEstimator:
    """No estima keypoints. El reporte queda sin poses."""

    def estimate(
        self,
        frame_bgr: NDArray[np.uint8],
        frame_index: int,
        tracks: tuple[Track, ...],
    ) -> tuple[Pose2D, ...]:
        del frame_bgr, frame_index, tracks
        return ()


def placeholder_factory(_config: PoseConfig) -> PlaceholderPoseEstimator:
    """Fábrica del backend ``placeholder``."""

    return PlaceholderPoseEstimator()
