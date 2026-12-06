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


def render_clip_frames(
    count: int = 8,
    width: int = 640,
    height: int = 360,
) -> list[Frame]:
    """Clip corto: cancha, dos jugadores oscuros y una pelota que se mueve."""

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
    frames: list[Frame] = []
    for index in range(count):
        frame = court.copy()
        for x_coord, y_coord in players:
            center = (int(round(float(x_coord))), int(round(float(y_coord))))
            cv2.ellipse(frame, center, (8, 16), 0, 0, 360, (20, 20, 30), -1, cv2.LINE_8)
        progress = index / (count - 1)
        ball_world = np.array([[1.6, -8.0 + 4.0 * progress]], dtype=np.float64)
        ball = project_points(homography, ball_world)[0]
        cv2.circle(
            frame,
            (int(round(float(ball[0]))), int(round(float(ball[1])))),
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
