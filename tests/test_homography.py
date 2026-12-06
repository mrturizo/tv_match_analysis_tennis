"""Homografía DLT con correspondencias sintéticas."""

import numpy as np

from tv_match_analysis_tennis.core.homography import (
    estimate_homography,
    homography_from_tuple,
    homography_to_tuple,
    project_points,
)


def test_affine_homography_roundtrip() -> None:
    src = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0]], dtype=np.float64)
    dst = np.array(
        [[100.0, 50.0], [120.0, 50.0], [120.0, 90.0], [100.0, 90.0]],
        dtype=np.float64,
    )
    homography = estimate_homography(src, dst)
    projected = project_points(homography, np.array([[1.0, 2.0]], dtype=np.float64))
    np.testing.assert_allclose(projected, [[110.0, 70.0]], atol=1e-6)


def test_perspective_points_reproject() -> None:
    src = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.2], [0.2, 0.8]],
        dtype=np.float64,
    )
    known = np.array(
        [[2.0, 0.3, 10.0], [0.2, 3.0, 20.0], [0.001, 0.002, 1.0]],
        dtype=np.float64,
    )
    dst = project_points(known, src)
    estimated = estimate_homography(src, dst)
    np.testing.assert_allclose(project_points(estimated, src), dst, atol=1e-5)
    restored = homography_from_tuple(homography_to_tuple(estimated))
    np.testing.assert_allclose(project_points(restored, src), dst, atol=1e-5)
