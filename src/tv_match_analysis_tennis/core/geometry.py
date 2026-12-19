"""Geometría ITF de la cancha y los 14 puntos que usa el pipeline.

El origen está en el centro de la red. El eje x crece hacia la derecha de la
transmisión y el eje y crece hacia la línea de fondo cercana. Las medidas son
las oficiales: 23,77 m de largo, 10,97 m de dobles, 8,23 m de individuales y
6,40 m del saque a la red.
"""

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.core.types import Point2D

FloatArray = NDArray[np.float64]

COURT_LENGTH_M = 23.77
DOUBLES_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
SERVICE_LINE_FROM_NET_M = 6.40

HALF_LENGTH_M = COURT_LENGTH_M / 2.0
HALF_DOUBLES_M = DOUBLES_WIDTH_M / 2.0
HALF_SINGLES_M = SINGLES_WIDTH_M / 2.0

POINT_NAMES: tuple[str, ...] = (
    "far_doubles_left",
    "far_doubles_right",
    "near_doubles_left",
    "near_doubles_right",
    "far_singles_left",
    "far_singles_right",
    "near_singles_left",
    "near_singles_right",
    "far_service_left",
    "far_service_right",
    "near_service_left",
    "near_service_right",
    "far_service_center",
    "near_service_center",
)

WORLD_POINTS: tuple[Point2D, ...] = (
    Point2D(-HALF_DOUBLES_M, -HALF_LENGTH_M),
    Point2D(HALF_DOUBLES_M, -HALF_LENGTH_M),
    Point2D(-HALF_DOUBLES_M, HALF_LENGTH_M),
    Point2D(HALF_DOUBLES_M, HALF_LENGTH_M),
    Point2D(-HALF_SINGLES_M, -HALF_LENGTH_M),
    Point2D(HALF_SINGLES_M, -HALF_LENGTH_M),
    Point2D(-HALF_SINGLES_M, HALF_LENGTH_M),
    Point2D(HALF_SINGLES_M, HALF_LENGTH_M),
    Point2D(-HALF_SINGLES_M, -SERVICE_LINE_FROM_NET_M),
    Point2D(HALF_SINGLES_M, -SERVICE_LINE_FROM_NET_M),
    Point2D(-HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M),
    Point2D(HALF_SINGLES_M, SERVICE_LINE_FROM_NET_M),
    Point2D(0.0, -SERVICE_LINE_FROM_NET_M),
    Point2D(0.0, SERVICE_LINE_FROM_NET_M),
)

# Segmentos pintados que unen esos puntos, en el orden canónico.
COURT_SEGMENTS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (8, 9),
    (10, 11),
    (12, 13),
    (8, 10),
    (9, 11),
)

# Esquinas exteriores de dobles: fondo lejano izquierdo, derecho, fondo cercano derecho, izquierdo.
OUTER_CORNER_INDEXES: tuple[int, int, int, int] = (0, 1, 3, 2)


def world_points_array() -> FloatArray:
    """Devuelve los 14 puntos del mundo como un arreglo Nx2."""

    return np.array([[point.x, point.y] for point in WORLD_POINTS], dtype=np.float64)


def outer_world_array() -> FloatArray:
    """Esquinas de dobles en el orden que usa el detector de líneas."""

    points = world_points_array()
    return np.stack([points[index] for index in OUTER_CORNER_INDEXES])
