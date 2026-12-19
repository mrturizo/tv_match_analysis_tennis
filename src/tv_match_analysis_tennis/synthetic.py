"""Cancha dibujada para pruebas y para ``tvma smoke``. No es un modelo."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.geometry import (
    COURT_SEGMENTS,
    outer_world_array,
    world_points_array,
)
from tv_match_analysis_tennis.core.homography import estimate_homography, project_points
from tv_match_analysis_tennis.core.types import Point2D

Frame = NDArray[np.uint8]


def _image_homography(width: int, height: int) -> NDArray[np.float64]:
    dst = np.array(
        [[180.0, 50.0], [460.0, 50.0], [600.0, 320.0], [40.0, 320.0]],
        dtype=np.float64,
    )
    dst[:, 0] *= width / 640.0
    dst[:, 1] *= height / 360.0
    return estimate_homography(outer_world_array(), dst)


def render_court(
    width: int = 640,
    height: int = 360,
) -> tuple[Frame, tuple[Point2D, ...]]:
    """Dibuja las líneas ITF en perspectiva y devuelve los 14 puntos en píxeles."""

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (40, 120, 45)
    pixels = project_points(_image_homography(width, height), world_points_array())
    for start, end in COURT_SEGMENTS:
        p0 = (int(round(float(pixels[start, 0]))), int(round(float(pixels[start, 1]))))
        p1 = (int(round(float(pixels[end, 0]))), int(round(float(pixels[end, 1]))))
        cv2.line(image, p0, p1, (255, 255, 255), 3, cv2.LINE_8)
    points = tuple(Point2D(float(x), float(y)) for x, y in pixels)
    return image, points


def render_blank(width: int = 640, height: int = 360) -> Frame:
    """Cancha de color sin líneas. La compuerta tiene que rechazarla."""

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (40, 120, 45)
    return image


# Piques del clip sintético, en metros. Entre piques la pelota sube en imagen.
_BOUNCE_MARKS: tuple[tuple[int, float, float], ...] = (
    (5, 0.2, -10.2),
    (11, 3.55, -9.0),
    (16, -0.3, 3.4),
    (21, 0.4, 10.1),
)
_MIN_BOUNCE_HEIGHT_PX = 34.0


def _scaled_marks(count: int) -> list[tuple[int, float, float]]:
    last = 23
    scaled: list[tuple[int, float, float]] = []
    for frame, x_m, y_m in _BOUNCE_MARKS:
        index = int(round(frame * (count - 1) / last))
        index = min(max(index, 1), count - 2)
        if scaled and index <= scaled[-1][0]:
            index = min(count - 2, scaled[-1][0] + 1)
        scaled.append((index, x_m, y_m))
    return scaled


def _peak_height_px(
    homography: NDArray[np.float64],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    first = project_points(homography, np.array([[start[0], start[1]]], dtype=np.float64))[0]
    second = project_points(homography, np.array([[end[0], end[1]]], dtype=np.float64))[0]
    travel = abs(float(second[1]) - float(first[1]))
    room = min(float(first[1]), float(second[1])) - 10.0
    wanted = max(_MIN_BOUNCE_HEIGHT_PX, 0.45 * travel + 24.0)
    return max(16.0, min(wanted, max(room, 16.0)))


def _ball_state(
    index: int,
    count: int,
    marks: list[tuple[int, float, float]],
    homography: NDArray[np.float64],
) -> tuple[float, float, float]:
    points = [(0, marks[0][1] - 1.2, marks[0][2] + 2.4), *marks, (count - 1, marks[-1][1], 8.6)]
    for start, end in zip(points, points[1:], strict=False):
        if start[0] <= index <= end[0]:
            span = max(end[0] - start[0], 1)
            progress = (index - start[0]) / float(span)
            x_m = start[1] + (end[1] - start[1]) * progress
            y_m = start[2] + (end[2] - start[2]) * progress
            at_bounce = index == start[0] and start in marks
            at_bounce = at_bounce or (index == end[0] and end in marks)
            if at_bounce:
                return x_m, y_m, 0.0
            peak = _peak_height_px(homography, (start[1], start[2]), (end[1], end[2]))
            height = peak * float(np.sin(np.pi * progress))
            return x_m, y_m, height
    last = marks[-1]
    return last[1], last[2], 0.0


def render_clip_frames(
    count: int = 24,
    width: int = 640,
    height: int = 360,
) -> list[Frame]:
    """Clip corto: cancha, dos jugadores oscuros y una pelota con piques claros."""

    if count < 2:
        raise ValueError("count must be at least 2")
    court, _points = render_court(width, height)
    homography = _image_homography(width, height)
    world = np.array(
        [
            [-2.2, -8.0],
            [2.2, 8.0],
        ],
        dtype=np.float64,
    )
    players = project_points(homography, world)
    marks = _scaled_marks(count)
    frames: list[Frame] = []
    for index in range(count):
        frame = court.copy()
        for x_coord, y_coord in players:
            center = (int(round(float(x_coord))), int(round(float(y_coord))))
            cv2.ellipse(frame, center, (8, 16), 0, 0, 360, (20, 20, 30), -1, cv2.LINE_8)
        x_m, y_m, height_px = _ball_state(index, count, marks, homography)
        ball = project_points(homography, np.array([[x_m, y_m]], dtype=np.float64))[0]
        cv2.circle(
            frame,
            (int(round(float(ball[0]))), int(round(float(ball[1]) - height_px))),
            4,
            (0, 220, 255),
            -1,
            cv2.LINE_8,
        )
        frames.append(frame)
    return frames


def write_clip(path: Path, frames: list[Frame], fps: float = 10.0) -> None:
    """Escribe un AVI MJPG, legible con OpenCV sin un codec extra."""

    if not frames:
        raise ValueError("frames is empty")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"No se pudo crear el video sintético: {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
