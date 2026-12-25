"""Arma el modelo de cancha. La homografía solo existe si la compuerta pasó."""

import logging
from pathlib import Path

import numpy as np

from tv_match_analysis_tennis.config import CourtConfig
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.geometry import POINT_NAMES, world_points_array
from tv_match_analysis_tennis.core.homography import (
    estimate_homography,
    homography_to_tuple,
    project_points,
)
from tv_match_analysis_tennis.core.types import CourtModel, Point2D, Segment
from tv_match_analysis_tennis.stages.court.gate import evaluate_gate
from tv_match_analysis_tennis.stages.court.opencv_lines import (
    court_detector_registry,
    white_line_mask,
)
from tv_match_analysis_tennis.stages.court.protocol import CourtDetector
from tv_match_analysis_tennis.stages.ingest.file import load_video_meta
from tv_match_analysis_tennis.stages.shots.detect import load_segments
from tv_match_analysis_tennis.video_io import read_frames

LOGGER = logging.getLogger("tvma.court")


def metrics_allowed(model: CourtModel) -> bool:
    """True solo cuando hay homografía publicada."""

    return model.valid and model.homography is not None


def _line_mask(detector: CourtDetector, frame: np.ndarray) -> np.ndarray:
    """Usa la máscara del backend si la tiene; si no, la de píxeles blancos."""

    mask_fn = getattr(detector, "line_mask", None)
    if callable(mask_fn):
        return np.asarray(mask_fn(frame))
    return white_line_mask(frame)


def assemble_court_model(
    points: tuple[Point2D, ...] | None,
    line_mask: np.ndarray,
    frame_index: int,
    config: CourtConfig,
) -> CourtModel:
    """Publica la homografía únicamente si la compuerta acepta los puntos."""

    if points is None or len(points) != 14:
        return CourtModel((), POINT_NAMES, None, False, 0.0, frame_index)
    gate = evaluate_gate(
        points,
        line_mask,
        threshold=config.gate_threshold,
        radius=config.sample_radius,
        min_span_px=config.min_span_px,
    )
    if not gate.passed:
        return CourtModel(tuple(points), POINT_NAMES, None, False, gate.line_support, frame_index)
    src = np.array([[point.x, point.y] for point in points], dtype=np.float64)
    try:
        homography = estimate_homography(src, world_points_array())
        inverse = np.linalg.inv(homography)
        reprojected = project_points(inverse, world_points_array())
    except (ValueError, np.linalg.LinAlgError):
        return CourtModel(tuple(points), POINT_NAMES, None, False, gate.line_support, frame_index)
    errors = np.hypot(reprojected[:, 0] - src[:, 0], reprojected[:, 1] - src[:, 1])
    if float(np.mean(errors)) > config.max_reprojection_px:
        return CourtModel(tuple(points), POINT_NAMES, None, False, gate.line_support, frame_index)
    if gate.line_support < config.min_line_support:
        return CourtModel(tuple(points), POINT_NAMES, None, False, gate.line_support, frame_index)
    return CourtModel(
        tuple(points),
        POINT_NAMES,
        homography_to_tuple(homography),
        True,
        gate.line_support,
        frame_index,
    )


def court_from_record(row: dict[str, object]) -> CourtModel:
    """Reconstruye un ``CourtModel`` desde JSONL."""

    raw_points = row["points"]
    points: list[Point2D] = []
    if isinstance(raw_points, list):
        for item in raw_points:
            if isinstance(item, dict):
                points.append(Point2D(float(item["x"]), float(item["y"])))
    raw_names = row["point_names"]
    names = tuple(str(name) for name in raw_names) if isinstance(raw_names, list) else POINT_NAMES
    homography = None
    raw_h = row["homography"]
    if isinstance(raw_h, list):
        rows: list[tuple[float, float, float]] = []
        for raw_row in raw_h:
            if isinstance(raw_row, list) and len(raw_row) == 3:
                rows.append((float(raw_row[0]), float(raw_row[1]), float(raw_row[2])))
        if len(rows) == 3:
            homography = (rows[0], rows[1], rows[2])
    return CourtModel(
        points=tuple(points),
        point_names=names,
        homography=homography,
        valid=bool(row["valid"]),
        line_support=float(row["line_support"]),
        frame_index=int(row["frame_index"]),
    )


def load_courts(store: ArtifactStore) -> list[CourtModel]:
    """Lee los modelos de cancha de la corrida."""

    return [court_from_record(row) for row in store.read_jsonl("court", "frames.jsonl")]


def sample_indexes(segments: list[Segment], sample_every: int, frame_count: int) -> list[int]:
    """Índices de los planos aceptados. ``sample_every`` es al menos 1."""

    step = max(sample_every, 1)
    chosen: list[int] = []
    for segment in segments:
        if not segment.accepted:
            continue
        frame = segment.start_frame
        while frame < segment.end_frame and frame < frame_count:
            chosen.append(frame)
            frame += step
    return chosen


def run_court(store: ArtifactStore, config: CourtConfig, *, fmt: str) -> list[CourtModel]:
    """Detecta la cancha en los cuadros de cámara alta y aplica la compuerta."""

    meta = load_video_meta(store)
    segments = load_segments(store)
    indexes = sample_indexes(segments, config.sample_every, meta.frame_count)
    frames = read_frames(Path(meta.path), set(indexes))
    detector = court_detector_registry().create(config.detector, config)
    models: list[CourtModel] = []
    for index in indexes:
        frame = frames.get(index)
        if frame is None:
            models.append(CourtModel((), POINT_NAMES, None, False, 0.0, index))
            continue
        points = detector.detect(frame)
        model = assemble_court_model(points, _line_mask(detector, frame), index, config)
        models.append(model)
        LOGGER.info(
            "court frame=%s valid=%s support=%.3f",
            index,
            model.valid,
            model.line_support,
        )
    store.clear_stage("court")
    store.write_records("court", "frames", models, fmt=fmt)
    valid = sum(1 for model in models if model.valid)
    store.write_meta(
        "court",
        {
            "status": "complete",
            "format": fmt,
            "frames": len(models),
            "valid_frames": valid,
            "metrics_enabled": valid > 0,
        },
    )
    return models
