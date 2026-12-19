"""Contrato del detector de piques."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from tv_match_analysis_tennis.core.types import BallPoint, Bounce, CourtModel


@runtime_checkable
class BounceDetector(Protocol):
    """Devuelve piques a partir de la trayectoria 2D y de la cancha por cuadro."""

    def detect(
        self,
        points: Sequence[BallPoint],
        courts: Sequence[CourtModel],
    ) -> tuple[Bounce, ...]:
        """Solo publica un pique si la compuerta de cancha pasó en ese cuadro."""
