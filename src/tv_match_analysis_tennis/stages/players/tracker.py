"""Seguimiento con ByteTrack de supervision (MIT) y asignación por lado."""

import logging
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import supervision as sv
from supervision.tracker.byte_tracker.core import ByteTrack

from tv_match_analysis_tennis.config import PlayersConfig
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.geometry import HALF_DOUBLES_M, HALF_LENGTH_M
from tv_match_analysis_tennis.core.homography import homography_from_tuple, project_points
from tv_match_analysis_tennis.core.registry import Registry
from tv_match_analysis_tennis.core.types import CourtModel, Detection, Track
from tv_match_analysis_tennis.stages.court.assemble import load_courts
from tv_match_analysis_tennis.stages.ingest.file import load_video_meta
from tv_match_analysis_tennis.stages.players.placeholder import placeholder_factory
from tv_match_analysis_tennis.stages.players.protocol import PlayerDetector
from tv_match_analysis_tennis.stages.players.rfdetr import rfdetr_person_factory
from tv_match_analysis_tennis.stages.players.select import (
    PlayerCandidate,
    select_players_by_net_side,
)
from tv_match_analysis_tennis.stages.players.torchvision_backend import (
    torchvision_person_factory,
)
from tv_match_analysis_tennis.video_io import read_frames

LOGGER = logging.getLogger("tvma.players")


def player_registry() -> Registry[PlayerDetector, PlayersConfig]:
    """Registro de detectores de jugadores."""

    registry: Registry[PlayerDetector, PlayersConfig] = Registry()
    registry.register("placeholder", placeholder_factory)
    registry.register("synthetic", placeholder_factory)
    registry.register("rfdetr", rfdetr_person_factory)
    registry.register("torchvision", torchvision_person_factory)
    return registry


def _empty_detections() -> sv.Detections:
    return sv.Detections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros((0,), dtype=np.float32),
        class_id=np.zeros((0,), dtype=int),
    )


def track_frame_detections(frames: list[tuple[Detection, ...]]) -> list[Track]:
    """Asocia cajas entre cuadros. El id que salga no se interpreta como lado."""

    # supervision 0.29 marca ByteTrack como obsoleto y 0.30 lo elimina.
    # El sucesor, el paquete trackers, exige opencv-python.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The `ByteTrack` was deprecated",
            category=FutureWarning,
        )
        tracker = ByteTrack(minimum_consecutive_frames=1)
    grouped: dict[int, list[Detection]] = {}
    for detections in frames:
        if not detections:
            tracker.update_with_detections(_empty_detections())
            continue
        xyxy = np.array(
            [[item.x1, item.y1, item.x2, item.y2] for item in detections],
            dtype=np.float32,
        )
        confidence = np.array([item.confidence for item in detections], dtype=np.float32)
        class_id = np.zeros(len(detections), dtype=int)
        updated = tracker.update_with_detections(
            sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
        )
        if updated.tracker_id is None or len(updated.tracker_id) == 0:
            continue
        frame_index = detections[0].frame_index
        for index, track_id in enumerate(updated.tracker_id):
            box = updated.xyxy[index]
            score = float(updated.confidence[index]) if updated.confidence is not None else 0.0
            grouped.setdefault(int(track_id), []).append(
                Detection(
                    frame_index=frame_index,
                    class_name="player",
                    confidence=score,
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )
    return [
        Track(track_id=track_id, class_name="player", side=None, detections=tuple(items))
        for track_id, items in sorted(grouped.items())
    ]


def _near_court(
    detections: tuple[Detection, ...],
    courts: list[CourtModel],
    frame_index: int,
    margin_m: float,
) -> tuple[Detection, ...]:
    """Deja personas cuyo pie cae cerca de la cancha. Sin calibración, no filtra."""

    valid = {
        model.frame_index: model for model in courts if model.valid and model.homography is not None
    }
    court = _nearest_court(valid, frame_index)
    if court is None or court.homography is None:
        return detections
    kept: list[Detection] = []
    for detection in detections:
        foot = np.array(
            [[(detection.x1 + detection.x2) / 2.0, detection.y2]],
            dtype=np.float64,
        )
        world = project_points(homography_from_tuple(court.homography), foot)[0]
        x_m = float(world[0])
        y_m = float(world[1])
        if abs(x_m) <= HALF_DOUBLES_M + margin_m and abs(y_m) <= HALF_LENGTH_M + margin_m:
            kept.append(detection)
    return tuple(kept)


def _nearest_court(courts: dict[int, CourtModel], frame_index: int) -> CourtModel | None:
    if not courts:
        return None
    return min(courts.values(), key=lambda model: abs(model.frame_index - frame_index))


def assign_sides(tracks: list[Track], courts: list[CourtModel]) -> list[Track]:
    """Proyecta el pie y deja un track por lado. Sin cancha válida no hay lado."""

    valid = {
        model.frame_index: model for model in courts if model.valid and model.homography is not None
    }
    if not valid:
        return tracks
    candidates: list[PlayerCandidate] = []
    for track in tracks:
        feet: list[tuple[float, float]] = []
        for detection in track.detections:
            court = _nearest_court(valid, detection.frame_index)
            if court is None or court.homography is None:
                continue
            foot = np.array(
                [[(detection.x1 + detection.x2) / 2.0, detection.y2]],
                dtype=np.float64,
            )
            world = project_points(homography_from_tuple(court.homography), foot)[0]
            feet.append((float(world[0]), float(world[1])))
        if not feet:
            continue
        candidates.append(
            PlayerCandidate(
                track_id=track.track_id,
                x_m=sum(point[0] for point in feet) / len(feet),
                y_m=sum(point[1] for point in feet) / len(feet),
                samples=len(feet),
            )
        )
    far, near = select_players_by_net_side(candidates)
    sides: dict[int, str] = {}
    if far is not None:
        sides[far.track_id] = "far"
    if near is not None:
        sides[near.track_id] = "near"
    return [replace(track, side=sides.get(track.track_id)) for track in tracks]


def detection_from_record(row: dict[str, object]) -> Detection:
    """Reconstruye una caja."""

    return Detection(
        frame_index=int(row["frame_index"]),
        class_name=str(row["class_name"]),
        confidence=float(row["confidence"]),
        x1=float(row["x1"]),
        y1=float(row["y1"]),
        x2=float(row["x2"]),
        y2=float(row["y2"]),
    )


def track_from_record(row: dict[str, object]) -> Track:
    """Reconstruye un track."""

    raw = row["detections"]
    detections: list[Detection] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                detections.append(detection_from_record(item))
    side = row["side"]
    return Track(
        track_id=int(row["track_id"]),
        class_name=str(row["class_name"]),
        side=str(side) if isinstance(side, str) else None,
        detections=tuple(detections),
    )


def load_tracks(store: ArtifactStore) -> list[Track]:
    """Lee los tracks de jugadores."""

    return [track_from_record(row) for row in store.read_jsonl("players", "tracks.jsonl")]


def run_players(store: ArtifactStore, config: PlayersConfig, *, fmt: str) -> list[Track]:
    """Detecta, sigue y se queda con un jugador a cada lado de la red."""

    meta = load_video_meta(store)
    courts = load_courts(store)
    indexes = [model.frame_index for model in courts]
    frames = read_frames(Path(meta.path), set(indexes))
    detector = player_registry().create(config.detector, config)
    per_frame: list[tuple[Detection, ...]] = []
    for index in indexes:
        frame = frames.get(index)
        if frame is None:
            per_frame.append(())
            continue
        detections = detector.detect(frame, index)
        per_frame.append(_near_court(detections, courts, index, config.court_margin_m))
    if config.tracker != "bytetrack":
        raise KeyError(f"unknown tracker {config.tracker!r}; known: bytetrack")
    tracks = assign_sides(track_frame_detections(per_frame), courts)
    store.clear_stage("players")
    store.write_records("players", "tracks", tracks, fmt=fmt)
    sides = {track.side for track in tracks if track.side}
    store.write_meta(
        "players",
        {
            "status": "complete",
            "format": fmt,
            "tracks": len(tracks),
            "sides": sorted(sides),
        },
    )
    LOGGER.info("players tracks=%s sides=%s", len(tracks), sorted(sides))
    return tracks
