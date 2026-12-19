"""Clasificación de un plano a partir de medidas, sin leer el video."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.stages.court.opencv_lines import white_line_mask


@dataclass(frozen=True)
class FrameCues:
    """Medidas de un cuadro representativo del plano."""

    court_color_ratio: float
    line_pixel_ratio: float
    center_subject_ratio: float
    duration_s: float


@dataclass(frozen=True)
class ShotThresholds:
    """Umbrales de la heurística. Los valores salen de ``ShotsConfig``."""

    cut_max_s: float = 0.4
    court_color_min: float = 0.25
    line_ratio_min: float = 0.003
    closeup_center_max: float = 0.5
    closeup_color_max: float = 0.18


def frame_cues(frame_bgr: NDArray[np.uint8], duration_s: float) -> FrameCues:
    """Mide color de cancha, líneas blancas y cuánto sujeto hay en el centro."""

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (25, 40, 40), (95, 255, 255))
    blue = cv2.inRange(hsv, (95, 40, 40), (130, 255, 255))
    clay = cv2.inRange(hsv, (5, 50, 70), (25, 180, 230))
    court = cv2.bitwise_or(green, cv2.bitwise_or(blue, clay))
    lines = white_line_mask(frame_bgr)
    total = int(frame_bgr.shape[0] * frame_bgr.shape[1])
    court_ratio = float(np.count_nonzero(court)) / float(total)
    line_ratio = float(np.count_nonzero(lines)) / float(total)
    height, width = frame_bgr.shape[:2]
    y0, y1 = int(height * 0.25), int(height * 0.75)
    x0, x1 = int(width * 0.25), int(width * 0.75)
    center_court = court[y0:y1, x0:x1]
    center_lines = lines[y0:y1, x0:x1]
    center_total = int(center_court.size)
    if center_total == 0:
        center_subject = 1.0
    else:
        subject = (center_court == 0) & (center_lines == 0)
        center_subject = float(np.count_nonzero(subject)) / float(center_total)
    return FrameCues(court_ratio, line_ratio, center_subject, duration_s)


def classify_shot(
    cues: FrameCues,
    thresholds: ShotThresholds,
    *,
    previous_accepted: bool,
) -> str:
    """Devuelve ``broadcast``, ``cut``, ``closeup``, ``replay`` u ``other``.

    Solo ``broadcast`` se acepta para medir. Un plano corto es un corte. Un
    plano con poca cancha o con el centro ocupado es un primer plano. Si el
    plano anterior era de cámara alta y este ya no muestra líneas, se trata
    como repetición.
    """

    if cues.duration_s < thresholds.cut_max_s:
        return "cut"
    broadcast = (
        cues.court_color_ratio >= thresholds.court_color_min
        and cues.line_pixel_ratio >= thresholds.line_ratio_min
        and cues.center_subject_ratio <= thresholds.closeup_center_max
    )
    if broadcast:
        return "broadcast"
    closeup = (
        cues.center_subject_ratio >= thresholds.closeup_center_max
        or cues.court_color_ratio < thresholds.closeup_color_max
    )
    if closeup:
        return "closeup"
    if previous_accepted and cues.line_pixel_ratio < thresholds.line_ratio_min:
        return "replay"
    return "other"
