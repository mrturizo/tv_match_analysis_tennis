"""Piques por inflexión vertical de la pelota en imagen.

Un pique es un máximo local de ``y`` (eje de imagen hacia abajo) o un cambio
de signo de ``vy`` de bajada a subida. El suavizado, la prominencia mínima y
la separación entre piques son heurísticas configurables, no un modelo.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from tv_match_analysis_tennis.config import BouncesConfig
from tv_match_analysis_tennis.core.types import BallPoint, Bounce, CourtModel
from tv_match_analysis_tennis.stages.bounces.metrics import (
    bounce_from_candidate,
    tactical_thresholds,
)
from tv_match_analysis_tennis.stages.court.assemble import metrics_allowed


@dataclass(frozen=True)
class BounceCandidate:
    """Candidato en píxeles, todavía sin proyectar ni aplicar la compuerta."""

    frame_index: int
    x_px: float
    y_px: float


@dataclass(frozen=True)
class BounceDetectThresholds:
    """Umbrales de la heurística. Los valores salen de ``BouncesConfig``."""

    smooth_window: int = 1
    min_separation_frames: int = 4
    min_prominence_px: float = 4.0


def thresholds_from_config(config: BouncesConfig) -> BounceDetectThresholds:
    """Copia los umbrales de detección desde la configuración de la corrida."""

    return BounceDetectThresholds(
        smooth_window=config.smooth_window,
        min_separation_frames=config.min_separation_frames,
        min_prominence_px=config.min_prominence_px,
    )


def _visible_runs(points: Sequence[BallPoint]) -> list[list[BallPoint]]:
    ordered = sorted(points, key=lambda point: point.frame_index)
    runs: list[list[BallPoint]] = []
    current: list[BallPoint] = []
    for point in ordered:
        if point.visible and point.x is not None and point.y is not None:
            current.append(point)
            continue
        if current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _smooth(values: Sequence[float], window: int) -> list[float]:
    if window <= 1 or len(values) < 2:
        return [float(value) for value in values]
    radius = window // 2
    smoothed: list[float] = []
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        chunk = values[start:end]
        smoothed.append(sum(chunk) / float(len(chunk)))
    return smoothed


def _is_inflection(ys: Sequence[float], index: int) -> bool:
    previous_y = ys[index - 1]
    current_y = ys[index]
    next_y = ys[index + 1]
    local_max = (
        current_y >= previous_y
        and current_y >= next_y
        and (current_y > previous_y or current_y > next_y)
    )
    vy_in = current_y - previous_y
    vy_out = next_y - current_y
    sign_change = vy_in > 0.0 and vy_out < 0.0
    return local_max or sign_change


def _raw_peak_index(raw_y: Sequence[float], index: int) -> int:
    start = max(0, index - 1)
    end = min(len(raw_y), index + 2)
    best = start
    for cursor in range(start, end):
        if raw_y[cursor] > raw_y[best]:
            best = cursor
    return best


def _prominence(ys: Sequence[float], index: int) -> float:
    left_min = min(ys[: index + 1])
    right_min = min(ys[index:])
    valley = max(left_min, right_min)
    return ys[index] - valley


def detect_inflections(
    points: Sequence[BallPoint],
    thresholds: BounceDetectThresholds,
) -> list[BounceCandidate]:
    """Candidatos de pique. Todavía no mira la compuerta de cancha."""

    candidates: list[BounceCandidate] = []
    last_frame: int | None = None
    for segment in _visible_runs(points):
        if len(segment) < 3:
            continue
        raw_y = [float(point.y) for point in segment if point.y is not None]
        ys = _smooth(raw_y, thresholds.smooth_window)
        for index in range(1, len(segment) - 1):
            if not _is_inflection(ys, index):
                continue
            if _prominence(ys, index) < thresholds.min_prominence_px:
                continue
            raw_index = _raw_peak_index(raw_y, index)
            point = segment[raw_index]
            if point.x is None or point.y is None:
                continue
            if (
                last_frame is not None
                and point.frame_index - last_frame < thresholds.min_separation_frames
            ):
                continue
            candidates.append(
                BounceCandidate(
                    frame_index=point.frame_index,
                    x_px=float(point.x),
                    y_px=float(point.y),
                )
            )
            last_frame = point.frame_index
    return candidates


class HeuristicBounceDetector:
    """Inflexión vertical, proyección y filtro de la compuerta de cancha."""

    def __init__(self, config: BouncesConfig) -> None:
        self._config = config

    def detect(
        self,
        points: Sequence[BallPoint],
        courts: Sequence[CourtModel],
    ) -> tuple[Bounce, ...]:
        """Publica un pique solo si ese cuadro tiene homografía válida."""

        courts_by_frame = {court.frame_index: court for court in courts}
        detect_thresholds = thresholds_from_config(self._config)
        zone_thresholds = tactical_thresholds(self._config)
        published: list[Bounce] = []
        for candidate in detect_inflections(points, detect_thresholds):
            court = courts_by_frame.get(candidate.frame_index)
            if court is None or not metrics_allowed(court):
                continue
            bounce = bounce_from_candidate(
                candidate.frame_index,
                candidate.x_px,
                candidate.y_px,
                court,
                zone_thresholds,
            )
            if bounce is not None:
                published.append(bounce)
        return tuple(published)


def heuristic_factory(config: BouncesConfig) -> HeuristicBounceDetector:
    """Fábrica del backend ``heuristic``."""

    return HeuristicBounceDetector(config)
