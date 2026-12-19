"""Mapa 2D de piques sobre la cancha de sencillos.

Verde: profundo con margen. Ámbar: medio o corto. Rojo: cerca de la línea o
fuera. Las bandas de profundidad y el recuadro de margen seguro son guías
visuales de las mismas heurísticas que clasifican cada pique.
"""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from tv_match_analysis_tennis.core.geometry import (
    HALF_LENGTH_M,
    HALF_SINGLES_M,
    SERVICE_LINE_FROM_NET_M,
)
from tv_match_analysis_tennis.core.types import Bounce
from tv_match_analysis_tennis.stages.bounces.metrics import (
    RISKY_ZONES,
    ZONE_DEEP_SAFE,
    ZONE_SHORT,
    BounceSummary,
    BounceThresholds,
)

CANVAS_WIDTH = 860
CANVAS_HEIGHT = 980
COURT_LEFT = 40
COURT_TOP = 48
COURT_RIGHT = 500
COURT_BOTTOM = 900
WORLD_PAD_M = 1.6
_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
_INVALID_TEXT = "Calibración no válida. Sin mapa de piques."
_INVALID_TEXT_ASCII = "Calibracion no valida. Sin mapa de piques."

_GREEN = (70, 190, 70)
_AMBER = (40, 180, 230)
_RED = (50, 50, 220)
_BAND_SHORT = (36, 70, 36)
_BAND_MID = (40, 78, 48)
_BAND_DEEP = (34, 88, 42)


def _world_to_canvas(x_m: float, y_m: float) -> tuple[int, int]:
    x_min = -HALF_SINGLES_M - WORLD_PAD_M
    x_max = HALF_SINGLES_M + WORLD_PAD_M
    y_min = -HALF_LENGTH_M - WORLD_PAD_M
    y_max = HALF_LENGTH_M + WORLD_PAD_M
    usable_w = COURT_RIGHT - COURT_LEFT
    usable_h = COURT_BOTTOM - COURT_TOP
    px = COURT_LEFT + (x_m - x_min) / (x_max - x_min) * usable_w
    py = COURT_TOP + (y_m - y_min) / (y_max - y_min) * usable_h
    return int(round(px)), int(round(py))


def _put_text(
    image: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    *,
    size: int = 20,
    fill: tuple[int, int, int] = (240, 240, 240),
) -> None:
    if _FONT.is_file():
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(rgb)
        font = ImageFont.truetype(str(_FONT), size)
        draw.text(origin, text, fill=fill, font=font)
        image[:] = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        return
    cv2.putText(
        image,
        _INVALID_TEXT_ASCII if text == _INVALID_TEXT else text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        fill,
        1,
        cv2.LINE_AA,
    )


def _dashed_line(
    image: NDArray[np.uint8],
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    *,
    dash: int = 10,
    gap: int = 7,
) -> None:
    x0, y0 = start
    x1, y1 = end
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length < 1.0:
        return
    dx = (x1 - x0) / length
    dy = (y1 - y0) / length
    drawn = 0.0
    paint = True
    while drawn < length:
        step = float(dash if paint else gap)
        nxt = min(length, drawn + step)
        if paint:
            p0 = (int(round(x0 + dx * drawn)), int(round(y0 + dy * drawn)))
            p1 = (int(round(x0 + dx * nxt)), int(round(y0 + dy * nxt)))
            cv2.line(image, p0, p1, color, 1, cv2.LINE_AA)
        drawn = nxt
        paint = not paint


def _fill_band(
    image: NDArray[np.uint8],
    y0_m: float,
    y1_m: float,
    color: tuple[int, int, int],
) -> None:
    top_left = _world_to_canvas(-HALF_SINGLES_M, min(y0_m, y1_m))
    bottom_right = _world_to_canvas(HALF_SINGLES_M, max(y0_m, y1_m))
    cv2.rectangle(image, top_left, bottom_right, color, -1, cv2.LINE_AA)


def _draw_court(image: NDArray[np.uint8], thresholds: BounceThresholds) -> None:
    _fill_band(image, -thresholds.short_max_depth_m, thresholds.short_max_depth_m, _BAND_SHORT)
    _fill_band(image, -thresholds.deep_min_depth_m, -thresholds.short_max_depth_m, _BAND_MID)
    _fill_band(image, thresholds.short_max_depth_m, thresholds.deep_min_depth_m, _BAND_MID)
    _fill_band(image, -HALF_LENGTH_M, -thresholds.deep_min_depth_m, _BAND_DEEP)
    _fill_band(image, thresholds.deep_min_depth_m, HALF_LENGTH_M, _BAND_DEEP)

    corners = (
        (-HALF_SINGLES_M, -HALF_LENGTH_M),
        (HALF_SINGLES_M, -HALF_LENGTH_M),
        (HALF_SINGLES_M, HALF_LENGTH_M),
        (-HALF_SINGLES_M, HALF_LENGTH_M),
    )
    for index, start in enumerate(corners):
        end = corners[(index + 1) % 4]
        cv2.line(
            image,
            _world_to_canvas(*start),
            _world_to_canvas(*end),
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )
    cv2.line(
        image,
        _world_to_canvas(-HALF_SINGLES_M, 0.0),
        _world_to_canvas(HALF_SINGLES_M, 0.0),
        (210, 210, 210),
        2,
        cv2.LINE_AA,
    )
    for y_m in (-SERVICE_LINE_FROM_NET_M, SERVICE_LINE_FROM_NET_M):
        cv2.line(
            image,
            _world_to_canvas(-HALF_SINGLES_M, y_m),
            _world_to_canvas(HALF_SINGLES_M, y_m),
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    cv2.line(
        image,
        _world_to_canvas(0.0, -SERVICE_LINE_FROM_NET_M),
        _world_to_canvas(0.0, SERVICE_LINE_FROM_NET_M),
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    inset = thresholds.safe_margin_m
    safe = (
        (-HALF_SINGLES_M + inset, -HALF_LENGTH_M + inset),
        (HALF_SINGLES_M - inset, -HALF_LENGTH_M + inset),
        (HALF_SINGLES_M - inset, HALF_LENGTH_M - inset),
        (-HALF_SINGLES_M + inset, HALF_LENGTH_M - inset),
    )
    for index, start in enumerate(safe):
        end = safe[(index + 1) % 4]
        _dashed_line(
            image,
            _world_to_canvas(*start),
            _world_to_canvas(*end),
            (180, 220, 180),
        )


def bounce_color(zone: str) -> tuple[int, int, int]:
    """Color BGR del pique según la zona táctica."""

    if zone == ZONE_DEEP_SAFE:
        return _GREEN
    if zone in RISKY_ZONES:
        return _RED
    if zone == ZONE_SHORT:
        return _AMBER
    return _AMBER


def _fmt_pct(value: float) -> str:
    return f"{value:.0f}%"


def _fmt_m(value: float | None) -> str:
    if value is None:
        return "n/d"
    return f"{value:.2f} m"


def render_bounce_map(
    path: Path,
    *,
    metrics_enabled: bool,
    bounces: list[Bounce],
    summary: BounceSummary,
    thresholds: BounceThresholds,
) -> None:
    """PNG del mapa de piques. Si la compuerta falló, solo va el aviso."""

    image = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
    image[:] = (28, 42, 28)
    if not metrics_enabled:
        _put_text(image, _INVALID_TEXT, (24, 40), size=22)
        cv2.imwrite(str(path), image)
        return

    _draw_court(image, thresholds)
    for bounce in bounces:
        center = _world_to_canvas(bounce.x_m, bounce.y_m)
        cv2.circle(image, center, 8, bounce_color(bounce.zone), -1, cv2.LINE_AA)
        cv2.circle(image, center, 8, (20, 20, 20), 1, cv2.LINE_AA)

    _put_text(image, "Mapa de piques (sencillos)", (COURT_LEFT, 12), size=22)
    legend_x = 530
    _put_text(image, "Leyenda", (legend_x, 48), size=22)
    legend = (
        (_GREEN, "Profundo con margen"),
        (_AMBER, "Medio o corto"),
        (_RED, "Cerca de línea o fuera"),
    )
    for index, (color, label) in enumerate(legend):
        y = 96 + index * 36
        cv2.circle(image, (legend_x + 12, y + 8), 8, color, -1, cv2.LINE_AA)
        _put_text(image, label, (legend_x + 30, y), size=18)

    overall = summary.overall
    lines = (
        f"Piques: {summary.total}",
        f"Dentro: {_fmt_pct(overall.in_bounds_pct)}",
        f"Fuera: {_fmt_pct(overall.out_pct)}",
        f"Profundo seguro: {_fmt_pct(overall.deep_safe_pct)}",
        f"Cerca de línea: {_fmt_pct(overall.line_risky_pct)}",
        f"Margen medio: {_fmt_m(overall.mean_min_line_margin_m)}",
        f"Profundidad media: {_fmt_m(overall.mean_depth_from_net_m)}",
        f"Lejos: {summary.far.count}  Cerca: {summary.near.count}",
        f"Margen seguro: {thresholds.safe_margin_m:.2f} m",
        f"Profundo desde: {thresholds.deep_min_depth_m:.2f} m",
    )
    for index, line in enumerate(lines):
        _put_text(image, line, (legend_x, 230 + index * 32), size=18)
    cv2.imwrite(str(path), image)
