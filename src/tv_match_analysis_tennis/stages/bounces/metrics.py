"""Proyección del pique a metros y zonas tácticas de margen y profundidad.

Las medidas usan la cancha de sencillos: 8,23 m de ancho y 23,77 m de largo,
con origen en el centro de la red. Los umbrales de zona son heurísticas.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tv_match_analysis_tennis.config import BouncesConfig
from tv_match_analysis_tennis.core.geometry import HALF_LENGTH_M, HALF_SINGLES_M
from tv_match_analysis_tennis.core.homography import homography_from_tuple, project_points
from tv_match_analysis_tennis.core.types import Bounce, CourtModel
from tv_match_analysis_tennis.stages.court.assemble import metrics_allowed

ZONE_DEEP_SAFE = "deep_safe"
ZONE_DEEP_RISKY = "deep_risky"
ZONE_MID_SAFE = "mid_safe"
ZONE_MID_RISKY = "mid_risky"
ZONE_SHORT = "short"
ZONE_OUT = "out"

TACTICAL_ZONES: tuple[str, ...] = (
    ZONE_DEEP_SAFE,
    ZONE_DEEP_RISKY,
    ZONE_MID_SAFE,
    ZONE_MID_RISKY,
    ZONE_SHORT,
    ZONE_OUT,
)

RISKY_ZONES: frozenset[str] = frozenset({ZONE_DEEP_RISKY, ZONE_MID_RISKY, ZONE_OUT})


@dataclass(frozen=True)
class BounceThresholds:
    """Umbrales tácticos. Los valores salen de ``BouncesConfig``."""

    safe_margin_m: float = 0.75
    deep_min_depth_m: float = 6.40
    short_max_depth_m: float = 4.0


@dataclass(frozen=True)
class SideSummary:
    """Agregados de un lado de la red, o del total."""

    count: int
    in_bounds_pct: float
    out_pct: float
    deep_safe_pct: float
    line_risky_pct: float
    mean_min_line_margin_m: float | None
    mean_depth_from_net_m: float | None


@dataclass(frozen=True)
class BounceSummary:
    """Resumen global y por lado ``far`` / ``near``."""

    total: int
    overall: SideSummary
    far: SideSummary
    near: SideSummary


def tactical_thresholds(config: BouncesConfig) -> BounceThresholds:
    """Copia los umbrales de zona desde la configuración de la corrida."""

    return BounceThresholds(
        safe_margin_m=config.safe_margin_m,
        deep_min_depth_m=config.deep_min_depth_m,
        short_max_depth_m=config.short_max_depth_m,
    )


def court_side(y_m: float) -> str:
    """``far`` si el pique queda al otro lado de la red; si no, ``near``."""

    return "far" if y_m < 0.0 else "near"


def in_singles_bounds(x_m: float, y_m: float) -> bool:
    """Dentro de individuales, líneas incluidas."""

    return abs(x_m) <= HALF_SINGLES_M and abs(y_m) <= HALF_LENGTH_M


def lateral_margin_m(x_m: float) -> float:
    """Distancia a la línea lateral de sencillos más cercana."""

    left = abs(x_m - (-HALF_SINGLES_M))
    right = abs(x_m - HALF_SINGLES_M)
    return min(left, right)


def baseline_margin_m(y_m: float) -> float:
    """Distancia a la línea de fondo más cercana."""

    far = abs(y_m - (-HALF_LENGTH_M))
    near = abs(y_m - HALF_LENGTH_M)
    return min(far, near)


def classify_zone(
    *,
    in_bounds: bool,
    depth_from_net_m: float,
    min_line_margin_m: float,
    thresholds: BounceThresholds,
) -> str:
    """Zona táctica. Fuera de sencillos siempre es ``out``."""

    if not in_bounds:
        return ZONE_OUT
    if depth_from_net_m < thresholds.short_max_depth_m:
        return ZONE_SHORT
    safe = min_line_margin_m >= thresholds.safe_margin_m
    if depth_from_net_m >= thresholds.deep_min_depth_m:
        return ZONE_DEEP_SAFE if safe else ZONE_DEEP_RISKY
    return ZONE_MID_SAFE if safe else ZONE_MID_RISKY


def project_bounce(
    x_px: float,
    y_px: float,
    court: CourtModel,
) -> tuple[float, float] | None:
    """Pasa el pique de píxeles a metros. None si no hay homografía válida."""

    if not metrics_allowed(court) or court.homography is None:
        return None
    try:
        world = project_points(
            homography_from_tuple(court.homography),
            np.array([[x_px, y_px]], dtype=np.float64),
        )[0]
    except ValueError:
        return None
    return float(world[0]), float(world[1])


def bounce_from_candidate(
    frame_index: int,
    x_px: float,
    y_px: float,
    court: CourtModel,
    thresholds: BounceThresholds,
) -> Bounce | None:
    """Publica el pique solo si la cancha de ese cuadro pasó la compuerta."""

    if court.frame_index != frame_index or not metrics_allowed(court):
        return None
    world = project_bounce(x_px, y_px, court)
    if world is None:
        return None
    x_m, y_m = world
    inside = in_singles_bounds(x_m, y_m)
    lateral = lateral_margin_m(x_m)
    baseline = baseline_margin_m(y_m)
    min_margin = min(lateral, baseline)
    depth = abs(y_m)
    zone = classify_zone(
        in_bounds=inside,
        depth_from_net_m=depth,
        min_line_margin_m=min_margin,
        thresholds=thresholds,
    )
    return Bounce(
        frame_index=frame_index,
        x_px=x_px,
        y_px=y_px,
        x_m=x_m,
        y_m=y_m,
        in_bounds=inside,
        side=court_side(y_m),
        lateral_margin_m=lateral,
        baseline_margin_m=baseline,
        min_line_margin_m=min_margin,
        depth_from_net_m=depth,
        distance_from_baseline_m=HALF_LENGTH_M - depth,
        zone=zone,
    )


def _pct(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return 100.0 * float(part) / float(total)


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / float(len(values))


def summarize_side(bounces: Sequence[Bounce]) -> SideSummary:
    """Porcentajes y medias de un conjunto de piques."""

    total = len(bounces)
    inside = sum(1 for bounce in bounces if bounce.in_bounds)
    deep_safe = sum(1 for bounce in bounces if bounce.zone == ZONE_DEEP_SAFE)
    risky = sum(1 for bounce in bounces if bounce.zone in RISKY_ZONES)
    return SideSummary(
        count=total,
        in_bounds_pct=_pct(inside, total),
        out_pct=_pct(total - inside, total),
        deep_safe_pct=_pct(deep_safe, total),
        line_risky_pct=_pct(risky, total),
        mean_min_line_margin_m=_mean([bounce.min_line_margin_m for bounce in bounces]),
        mean_depth_from_net_m=_mean([bounce.depth_from_net_m for bounce in bounces]),
    )


def summarize_bounces(bounces: Sequence[Bounce]) -> BounceSummary:
    """Resumen global y por mitad de cancha."""

    far = [bounce for bounce in bounces if bounce.side == "far"]
    near = [bounce for bounce in bounces if bounce.side == "near"]
    return BounceSummary(
        total=len(bounces),
        overall=summarize_side(bounces),
        far=summarize_side(far),
        near=summarize_side(near),
    )


def summary_payload(summary: BounceSummary) -> dict[str, object]:
    """JSON del resumen, listo para artefactos y para el reporte."""

    def side_payload(side: SideSummary) -> dict[str, object]:
        return {
            "count": side.count,
            "in_bounds_pct": side.in_bounds_pct,
            "out_pct": side.out_pct,
            "deep_safe_pct": side.deep_safe_pct,
            "line_risky_pct": side.line_risky_pct,
            "mean_min_line_margin_m": side.mean_min_line_margin_m,
            "mean_depth_from_net_m": side.mean_depth_from_net_m,
        }

    return {
        "total": summary.total,
        "overall": side_payload(summary.overall),
        "far": side_payload(summary.far),
        "near": side_payload(summary.near),
    }
