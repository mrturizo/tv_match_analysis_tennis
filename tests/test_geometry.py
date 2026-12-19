"""Geometría ITF y los 14 puntos."""

import pytest

from tv_match_analysis_tennis.core.geometry import (
    COURT_LENGTH_M,
    COURT_SEGMENTS,
    DOUBLES_WIDTH_M,
    HALF_DOUBLES_M,
    HALF_LENGTH_M,
    HALF_SINGLES_M,
    POINT_NAMES,
    SERVICE_LINE_FROM_NET_M,
    SINGLES_WIDTH_M,
    WORLD_POINTS,
    outer_world_array,
    world_points_array,
)


def test_fourteen_named_points_match_itf_dimensions() -> None:
    assert len(POINT_NAMES) == 14
    assert len(set(POINT_NAMES)) == 14
    assert len(WORLD_POINTS) == 14
    assert world_points_array().shape == (14, 2)
    far_left, far_right, near_left, near_right = WORLD_POINTS[:4]
    assert far_left.y == near_left.y * -1
    assert far_left.y == pytest.approx(-HALF_LENGTH_M)
    assert near_right.y == pytest.approx(HALF_LENGTH_M)
    assert far_right.x - far_left.x == pytest.approx(DOUBLES_WIDTH_M)
    assert near_right.y - far_right.y == pytest.approx(COURT_LENGTH_M)
    assert WORLD_POINTS[5].x - WORLD_POINTS[4].x == pytest.approx(SINGLES_WIDTH_M)
    assert abs(WORLD_POINTS[4].x) == pytest.approx(HALF_SINGLES_M)
    assert abs(WORLD_POINTS[0].x) == pytest.approx(HALF_DOUBLES_M)
    assert WORLD_POINTS[12].y == pytest.approx(-SERVICE_LINE_FROM_NET_M)
    assert WORLD_POINTS[13].y == pytest.approx(SERVICE_LINE_FROM_NET_M)
    assert WORLD_POINTS[12].x == 0
    assert all(0 <= start < 14 and 0 <= end < 14 for start, end in COURT_SEGMENTS)
    corners = outer_world_array()
    assert corners.shape == (4, 2)
