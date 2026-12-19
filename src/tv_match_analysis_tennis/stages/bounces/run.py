"""Orquesta la detección de piques y escribe los artefactos de la etapa."""

import logging
from collections.abc import Sequence

from tv_match_analysis_tennis.config import BouncesConfig
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.registry import Registry
from tv_match_analysis_tennis.core.types import BallPoint, Bounce, CourtModel
from tv_match_analysis_tennis.stages.ball.run import load_ball_points
from tv_match_analysis_tennis.stages.bounces.heuristic import heuristic_factory
from tv_match_analysis_tennis.stages.bounces.metrics import summarize_bounces, summary_payload
from tv_match_analysis_tennis.stages.bounces.protocol import BounceDetector
from tv_match_analysis_tennis.stages.court.assemble import load_courts

LOGGER = logging.getLogger("tvma.bounces")


def bounce_registry() -> Registry[BounceDetector, BouncesConfig]:
    """Registro de detectores de piques."""

    registry: Registry[BounceDetector, BouncesConfig] = Registry()
    registry.register("heuristic", heuristic_factory)
    return registry


def _as_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    return float(value)


def _as_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def bounce_from_record(row: dict[str, object]) -> Bounce:
    """Reconstruye un pique desde JSONL."""

    return Bounce(
        frame_index=_as_int(row["frame_index"], "frame_index"),
        x_px=_as_float(row["x_px"], "x_px"),
        y_px=_as_float(row["y_px"], "y_px"),
        x_m=_as_float(row["x_m"], "x_m"),
        y_m=_as_float(row["y_m"], "y_m"),
        in_bounds=bool(row["in_bounds"]),
        side=str(row["side"]),
        lateral_margin_m=_as_float(row["lateral_margin_m"], "lateral_margin_m"),
        baseline_margin_m=_as_float(row["baseline_margin_m"], "baseline_margin_m"),
        min_line_margin_m=_as_float(row["min_line_margin_m"], "min_line_margin_m"),
        depth_from_net_m=_as_float(row["depth_from_net_m"], "depth_from_net_m"),
        distance_from_baseline_m=_as_float(
            row["distance_from_baseline_m"],
            "distance_from_baseline_m",
        ),
        zone=str(row["zone"]),
    )


def load_bounces(store: ArtifactStore) -> list[Bounce]:
    """Lee los piques publicados por la etapa."""

    return [bounce_from_record(row) for row in store.read_jsonl("bounces", "events.jsonl")]


def detect_bounces(
    points: Sequence[BallPoint],
    courts: Sequence[CourtModel],
    config: BouncesConfig,
) -> list[Bounce]:
    """Detecta inflexiones y publica solo los piques con cancha válida."""

    detector = bounce_registry().create(config.detector, config)
    return list(detector.detect(points, courts))


def run_bounces(store: ArtifactStore, config: BouncesConfig, *, fmt: str) -> list[Bounce]:
    """Escribe ``bounces/events.jsonl``, el resumen y ``meta.json``."""

    points = load_ball_points(store)
    courts = load_courts(store)
    bounces = detect_bounces(points, courts, config)
    summary = summarize_bounces(bounces)
    store.clear_stage("bounces")
    store.write_records("bounces", "events", bounces, fmt=fmt)
    store.write_json("bounces/summary.json", summary_payload(summary))
    store.write_meta(
        "bounces",
        {
            "status": "complete",
            "format": fmt,
            "detector": config.detector,
            "bounces": len(bounces),
            "in_bounds": sum(1 for bounce in bounces if bounce.in_bounds),
        },
    )
    LOGGER.info("bounces detector=%s count=%s", config.detector, len(bounces))
    return bounces
