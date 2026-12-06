"""Elige un jugador por lado de la red. No usa ids fijos del tracker."""

from dataclasses import dataclass

from tv_match_analysis_tennis.core.geometry import HALF_DOUBLES_M


@dataclass(frozen=True)
class PlayerCandidate:
    """Pie de un track ya proyectado a metros."""

    track_id: int
    x_m: float
    y_m: float
    samples: int


def select_players_by_net_side(
    candidates: tuple[PlayerCandidate, ...] | list[PlayerCandidate],
) -> tuple[PlayerCandidate | None, PlayerCandidate | None]:
    """Devuelve ``(fondo, cerca)``.

    Descarta a quien queda fuera del ancho de dobles (juez de línea) y a quien
    está sobre la red. Si hay varios en un lado, se queda el que más cuadros
    aportó y, a igualdad, el más centrado.
    """

    far = [
        candidate
        for candidate in candidates
        if candidate.y_m < -1.0 and abs(candidate.x_m) <= HALF_DOUBLES_M + 0.5
    ]
    near = [
        candidate
        for candidate in candidates
        if candidate.y_m > 1.0 and abs(candidate.x_m) <= HALF_DOUBLES_M + 0.5
    ]
    return _pick(far), _pick(near)


def _pick(group: list[PlayerCandidate]) -> PlayerCandidate | None:
    if not group:
        return None
    return min(group, key=lambda candidate: (-candidate.samples, abs(candidate.x_m)))
