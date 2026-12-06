"""MediaPipe Pose (Apache-2.0). El modelo embebido de solutions también lo es.

Si la rueda solo trae la API de tasks, hace falta ``MEDIAPIPE_POSE_MODEL``
apuntando a un ``.task`` con licencia Apache-2.0. Este módulo no lo descarga.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import PoseConfig, Settings
from tv_match_analysis_tennis.core.types import Point2D, Pose2D, Track
from tv_match_analysis_tennis.errors import PipelineError

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core import base_options as base_options_lib
except ImportError:
    vision = None
    base_options_lib = None


class MediaPipePoseBackend:
    """Una pose de cuerpo completo por cuadro, asociada al primer track si hay."""

    def __init__(self, settings: Settings) -> None:
        if mp is None:
            raise PipelineError("MediaPipe no está instalado. Usa uv sync --extra pose.")
        solutions = getattr(mp, "solutions", None)
        pose_api = getattr(solutions, "pose", None) if solutions is not None else None
        self._mode = "empty"
        self._pose = None
        self._landmarker = None
        if pose_api is not None:
            self._mode = "solutions"
            self._pose = pose_api.Pose(static_image_mode=False, model_complexity=1)
            return
        model_path = settings.mediapipe_pose_model
        if model_path is None or not Path(model_path).is_file():
            raise PipelineError(
                "Esta rueda de MediaPipe no trae solutions.pose. "
                "Define MEDIAPIPE_POSE_MODEL con un landmarker Apache-2.0."
            )
        if vision is None or base_options_lib is None:
            raise PipelineError("La API de tasks de MediaPipe no está disponible.")
        options = vision.PoseLandmarkerOptions(
            base_options=base_options_lib.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
        )
        self._mode = "tasks"
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def estimate(
        self,
        frame_bgr: NDArray[np.uint8],
        frame_index: int,
        tracks: tuple[Track, ...],
    ) -> tuple[Pose2D, ...]:
        track_id = tracks[0].track_id if tracks else -1
        if self._mode == "solutions" and self._pose is not None:
            rgb = frame_bgr[:, :, ::-1]
            result = self._pose.process(rgb)
            landmarks = getattr(result, "pose_landmarks", None)
            if landmarks is None:
                return ()
            height, width = frame_bgr.shape[:2]
            keypoints = tuple(
                Point2D(float(landmark.x) * width, float(landmark.y) * height)
                for landmark in landmarks.landmark
            )
            scores = tuple(
                float(getattr(landmark, "visibility", 0.0)) for landmark in landmarks.landmark
            )
            return (Pose2D(frame_index, track_id, keypoints, scores),)
        if self._mode == "tasks" and self._landmarker is not None and mp is not None:
            rgb = frame_bgr[:, :, ::-1]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = self._landmarker.detect(image)
            poses = getattr(result, "pose_landmarks", None)
            if not poses:
                return ()
            height, width = frame_bgr.shape[:2]
            keypoints = tuple(
                Point2D(float(landmark.x) * width, float(landmark.y) * height)
                for landmark in poses[0]
            )
            scores = tuple(
                float(getattr(landmark, "visibility", 0.0) or 0.0) for landmark in poses[0]
            )
            return (Pose2D(frame_index, track_id, keypoints, scores),)
        return ()


def mediapipe_factory(_config: PoseConfig, settings: Settings) -> MediaPipePoseBackend:
    """Fábrica del backend ``mediapipe``."""

    return MediaPipePoseBackend(settings)
