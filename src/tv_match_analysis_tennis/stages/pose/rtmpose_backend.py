"""RTMPose vía rtmlib (Apache-2.0). El ONNX lo pone el usuario en caché.

No se descargan pesos al construir el backend. Sirven los ONNX de OpenMMLab
publicados con Apache-2.0; no sirven pesos de solo investigación.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.accel import preferred_device
from tv_match_analysis_tennis.config import PoseConfig, Settings
from tv_match_analysis_tennis.core.types import Point2D, Pose2D, Track
from tv_match_analysis_tennis.errors import PipelineError

try:
    from rtmlib import Body
except ImportError:
    Body = None


class RTMPoseBackend:
    """Pose de cuerpo completo sobre el cuadro, en CPU o CUDA según torch."""

    def __init__(self, settings: Settings) -> None:
        if Body is None:
            raise PipelineError("rtmlib no está instalado. Usa uv sync --extra pose.")
        model = settings.rtmpose_onnx
        if model is None or not Path(model).is_file():
            raise PipelineError(
                "Define RTMPOSE_ONNX con un modelo ONNX de RTMPose bajo licencia Apache-2.0."
            )
        device = preferred_device()
        backend = "onnxruntime"
        self._body = Body(to_openpose=False, backend=backend, device=device, mode=str(model))

    def estimate(
        self,
        frame_bgr: NDArray[np.uint8],
        frame_index: int,
        tracks: tuple[Track, ...],
    ) -> tuple[Pose2D, ...]:
        keypoints, scores = self._body(frame_bgr)
        if keypoints is None or len(keypoints) == 0:
            return ()
        track_id = tracks[0].track_id if tracks else -1
        points = tuple(Point2D(float(x), float(y)) for x, y in keypoints[0])
        point_scores = tuple(float(score) for score in scores[0])
        return (Pose2D(frame_index, track_id, points, point_scores),)


def rtmpose_factory(_config: PoseConfig, settings: Settings) -> RTMPoseBackend:
    """Fábrica del backend ``rtmpose``."""

    return RTMPoseBackend(settings)
