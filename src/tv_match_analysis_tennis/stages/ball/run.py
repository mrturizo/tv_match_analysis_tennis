"""Elige el backend de pelota y escribe un punto por cuadro muestreado."""

import logging
import os
from pathlib import Path

from tv_match_analysis_tennis.config import BallConfig, Settings
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.registry import Registry
from tv_match_analysis_tennis.core.types import BallPoint
from tv_match_analysis_tennis.errors import PipelineError
from tv_match_analysis_tennis.stages.ball.motion import motion_factory
from tv_match_analysis_tennis.stages.ball.placeholder import placeholder_factory
from tv_match_analysis_tennis.stages.ball.protocol import BallDetector
from tv_match_analysis_tennis.stages.ball.rfdetr import RFDetrBallDetector
from tv_match_analysis_tennis.stages.ball.roboflow import roboflow_factory
from tv_match_analysis_tennis.stages.court.assemble import load_courts
from tv_match_analysis_tennis.stages.ingest.file import load_video_meta
from tv_match_analysis_tennis.video_io import read_frames

LOGGER = logging.getLogger("tvma.ball")


def ball_registry(settings: Settings) -> Registry[BallDetector, BallConfig]:
    """Registro de detectores de pelota."""

    registry: Registry[BallDetector, BallConfig] = Registry()
    registry.register("placeholder", placeholder_factory)
    registry.register("synthetic", placeholder_factory)
    registry.register("motion", motion_factory)
    registry.register("roboflow", lambda config: roboflow_factory(config, settings))

    def rfdetr_factory(config: BallConfig) -> RFDetrBallDetector:
        checkpoint = config.weights_path
        if checkpoint is None:
            raw = os.environ.get("RFDETR_CHECKPOINT")
            if raw:
                checkpoint = Path(raw)
        if checkpoint is None:
            raise PipelineError(
                "El backend rfdetr necesita ball.weights_path o RFDETR_CHECKPOINT "
                "con un checkpoint local Apache-2.0."
            )
        return RFDetrBallDetector(Path(checkpoint), config)

    registry.register("rfdetr", rfdetr_factory)
    return registry


def ball_from_record(row: dict[str, object]) -> BallPoint:
    """Reconstruye un punto de pelota."""

    raw_x = row["x"]
    raw_y = row["y"]
    return BallPoint(
        frame_index=int(row["frame_index"]),
        x=float(raw_x) if isinstance(raw_x, (int, float)) else None,
        y=float(raw_y) if isinstance(raw_y, (int, float)) else None,
        confidence=float(row["confidence"]),
        visible=bool(row["visible"]),
    )


def load_ball_points(store: ArtifactStore) -> list[BallPoint]:
    """Lee la serie de la pelota."""

    return [ball_from_record(row) for row in store.read_jsonl("ball", "points.jsonl")]


def run_ball(
    store: ArtifactStore,
    config: BallConfig,
    settings: Settings,
    *,
    fmt: str,
) -> list[BallPoint]:
    """Detecta la pelota en los mismos cuadros que la cancha."""

    meta = load_video_meta(store)
    courts = load_courts(store)
    indexes = [model.frame_index for model in courts]
    frames = read_frames(Path(meta.path), set(indexes))
    detector = ball_registry(settings).create(config.detector, config)
    courts_by_frame = {model.frame_index: model for model in courts}
    points: list[BallPoint] = []
    for index in indexes:
        frame = frames.get(index)
        if frame is None:
            points.append(BallPoint(index, None, None, 0.0, False))
            continue
        setter = getattr(detector, "set_court", None)
        if callable(setter):
            setter(courts_by_frame.get(index))
        detected = detector.detect(frame, index)
        points.append(detected[0] if detected else BallPoint(index, None, None, 0.0, False))
    store.clear_stage("ball")
    store.write_records("ball", "points", points, fmt=fmt)
    visible = sum(1 for point in points if point.visible)
    store.write_meta(
        "ball",
        {
            "status": "complete",
            "format": fmt,
            "frames": len(points),
            "visible_frames": visible,
            "detector": config.detector,
        },
    )
    LOGGER.info("ball detector=%s visible=%s/%s", config.detector, visible, len(points))
    return points
