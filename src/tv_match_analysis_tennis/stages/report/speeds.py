"""Velocidad a partir de metros y tiempo. No se publica si la compuerta falló.

La conversión es distancia en la cancha dividida por el tiempo entre cuadros,
pasada a km/h. Las muestras por encima del tope se omiten: un número absurdo
no entra al reporte.
"""

from collections.abc import Sequence


def instantaneous_speeds_kmh(
    samples: Sequence[tuple[float, float, float]],
    *,
    max_kmh: float = 250.0,
    max_gap_s: float = 0.5,
) -> list[float]:
    """``samples`` son ``(t_segundos, x_metros, y_metros)`` ordenables por tiempo."""

    ordered = sorted(samples, key=lambda item: item[0])
    speeds: list[float] = []
    for previous, current in zip(ordered, ordered[1:], strict=False):
        t0, x0, y0 = previous
        t1, x1, y1 = current
        dt = t1 - t0
        if dt <= 1e-3 or dt > max_gap_s:
            continue
        distance_m = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        kmh = (distance_m / dt) * 3.6
        if kmh > max_kmh:
            continue
        speeds.append(kmh)
    return speeds


def speeds_for_report(
    metrics_enabled: bool,
    samples: Sequence[tuple[float, float, float]],
    *,
    max_kmh: float,
    max_gap_s: float,
    bounce_count: int = 0,
    min_visible_frames: int = 4,
) -> list[float] | None:
    """None si no hay calibración. Lista vacía si no hay trayectoria ni piques.

    Un puñado de detecciones sobre una valla no autoriza una velocidad distinta
    de cero: hace falta cancha válida, pelota visible en varios cuadros y al
    menos un pique publicado.
    """

    if not metrics_enabled:
        return None
    visible = len(samples)
    if bounce_count < 1 or visible < min_visible_frames:
        return []
    return instantaneous_speeds_kmh(samples, max_kmh=max_kmh, max_gap_s=max_gap_s)
