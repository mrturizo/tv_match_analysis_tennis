"""Dibuja la mini-cancha y el mapa de calor. Sin calibración no hay líneas ni cifras."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from tv_match_analysis_tennis.core.geometry import (
    COURT_SEGMENTS,
    HALF_DOUBLES_M,
    HALF_LENGTH_M,
    WORLD_POINTS,
)

CANVAS_WIDTH = 480
CANVAS_HEIGHT = 900
MARGIN = 36
_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
_INVALID_TEXT = "Calibración no válida. Sin métricas."
_INVALID_TEXT_ASCII = "Calibracion no valida. Sin metricas."


def _world_to_canvas(x_m: float, y_m: float) -> tuple[int, int]:
    usable_w = CANVAS_WIDTH - 2 * MARGIN
    usable_h = CANVAS_HEIGHT - 2 * MARGIN
    px = MARGIN + (x_m + HALF_DOUBLES_M) / (2.0 * HALF_DOUBLES_M) * usable_w
    py = MARGIN + (y_m + HALF_LENGTH_M) / (2.0 * HALF_LENGTH_M) * usable_h
    return int(round(px)), int(round(py))


def _put_text(image: NDArray[np.uint8], text: str, origin: tuple[int, int]) -> None:
    if _FONT.is_file():
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(rgb)
        font = ImageFont.truetype(str(_FONT), 22)
        draw.text(origin, text, fill=(240, 240, 240), font=font)
        image[:] = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        return
    cv2.putText(
        image,
        _INVALID_TEXT_ASCII if text == _INVALID_TEXT else text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def render_mini_court(
    path: Path,
    *,
    metrics_enabled: bool,
    player_points_m: list[tuple[float, float]],
    ball_points_m: list[tuple[float, float]],
) -> None:
    """PNG de la mini-cancha. Si la compuerta falló, solo va el aviso."""

    image = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
    image[:] = (32, 48, 32)
    if not metrics_enabled:
        _put_text(image, _INVALID_TEXT, (24, 40))
        cv2.imwrite(str(path), image)
        return
    for start, end in COURT_SEGMENTS:
        p0 = _world_to_canvas(WORLD_POINTS[start].x, WORLD_POINTS[start].y)
        p1 = _world_to_canvas(WORLD_POINTS[end].x, WORLD_POINTS[end].y)
        cv2.line(image, p0, p1, (235, 235, 235), 2, cv2.LINE_AA)
    for x_m, y_m in player_points_m:
        cv2.circle(image, _world_to_canvas(x_m, y_m), 7, (40, 180, 255), -1, cv2.LINE_AA)
    for x_m, y_m in ball_points_m:
        cv2.circle(image, _world_to_canvas(x_m, y_m), 4, (0, 220, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(path), image)


def render_heatmap(path: Path, points_m: list[tuple[float, float]]) -> None:
    """Mapa de calor en metros. El llamador solo lo pide si hay calibración."""

    grid_w, grid_h = 48, 90
    heat = np.zeros((grid_h, grid_w), dtype=np.float32)
    for x_m, y_m in points_m:
        px, py = _world_to_canvas(x_m, y_m)
        gx = int(px / CANVAS_WIDTH * grid_w)
        gy = int(py / CANVAS_HEIGHT * grid_h)
        if 0 <= gx < grid_w and 0 <= gy < grid_h:
            heat[gy, gx] += 1.0
    if float(heat.max()) > 0:
        heat = heat / float(heat.max())
    heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_VIRIDIS)
    color = cv2.resize(color, (CANVAS_WIDTH, CANVAS_HEIGHT), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), color)
