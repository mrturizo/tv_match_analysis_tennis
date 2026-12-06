"""Ejecuta el backend de pose configurado. Por defecto no hace nada."""

import logging
from pathlib import Path

from tv_match_analysis_tennis.config import PoseConfig, Settings
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.registry import Registry
from tv_match_analysis_tennis.core.types import Point2D, Pose2D, Track
from tv_match_analysis_tennis.stages.court.assemble import load_courts
from tv_match_analysis_tennis.stages.ingest.file import load_video_meta
from tv_match_analysis_tennis.stages.players.tracker import load_tracks
from tv_match_analysis_tennis.stages.pose.mediapipe_backend import mediapipe_factory
from tv_match_analysis_tennis.stages.pose.placeholder import placeholder_factory
from tv_match_analysis_tennis.stages.pose.protocol import PoseEstimator
from tv_match_analysis_tennis.stages.pose.rtmpose_backend import rtmpose_factory
from tv_match_analysis_tennis.video_io import read_frames

LOGGER = logging.getLogger("tvma.pose")


def pose_registry(settings: Settings) -> Registry[PoseEstimator, PoseConfig]:
    """Registro de estimadores de pose."""

    registry: Registry[PoseEstimator, PoseConfig] = Registry()
    registry.register("placeholder", placeholder_factory)
    registry.register("mediapipe", lambda config: mediapipe_factory(config, settings))
    registry.register("rtmpose", lambda config: rtmpose_factory(config, settings))
    return registry


def pose_from_record(row: dict[str, object]) -> Pose2D:
    """Reconstruye una pose."""

    raw_points = row["keypoints"]
    raw_scores = row["scores"]
    keypoints: list[Point2D] = []
    if isinstance(raw_points, list):
        for item in raw_points:
            if isinstance(item, dict):
                keypoints.append(Point2D(float(item["x"]), float(item["y"])))
    scores = tuple(float(score) for score in raw_scores) if isinstance(raw_scores, list) else ()
    return Pose2D(
        frame_index=int(row["frame_index"]),
        track_id=int(row["track_id"]),
        keypoints=tuple(keypoints),
        scores=scores,
    )


def load_poses(store: ArtifactStore) -> list[Pose2D]:
    """Lee las poses de la corrida."""

    return [pose_from_record(row) for row in store.read_jsonl("pose", "poses.jsonl")]


def _tracks_for_frame(tracks: list[Track], frame_index: int) -> tuple[Track, ...]:
    selected: list[Track] = []
    for track in tracks:
        detections = tuple(item for item in track.detections if item.frame_index == frame_index)
        if detections:
            selected.append(
                Track(
                    track_id=track.track_id,
                    class_name=track.class_name,
                    side=track.side,
                    detections=detections,
                )
            )
    return tuple(selected)


def run_pose(
    store: ArtifactStore,
    config: PoseConfig,
    settings: Settings,
    *,
    fmt: str,
) -> list[Pose2D]:
    """Escribe poses vacías si la etapa está apagada."""

    meta = load_video_meta(store)
    courts = load_courts(store)
    tracks = load_tracks(store)
    indexes = [model.frame_index for model in courts]
    poses: list[Pose2D] = []
    backend_name = config.backend if config.enabled else "placeholder"
    if config.enabled:
        frames = read_frames(Path(meta.path), set(indexes))
        estimator = pose_registry(settings).create(backend_name, config)
        for index in indexes:
            frame = frames.get(index)
            if frame is None:
                continue
            poses.extend(estimator.estimate(frame, index, _tracks_for_frame(tracks, index)))
    store.clear_stage("pose")
    store.write_records("pose", "poses", poses, fmt=fmt)
    store.write_meta(
        "pose",
        {
            "status": "complete",
            "format": fmt,
            "enabled": config.enabled,
            "backend": backend_name,
            "poses": len(poses),
        },
    )
    LOGGER.info("pose enabled=%s backend=%s poses=%s", config.enabled, backend_name, len(poses))
    return poses
