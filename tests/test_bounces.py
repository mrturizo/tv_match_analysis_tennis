"""Detección de piques, márgenes, zonas tácticas y mapa 2D."""

from pathlib import Path

import numpy as np
import pytest

from tv_match_analysis_tennis.config import BouncesConfig, CourtConfig
from tv_match_analysis_tennis.core.geometry import (
    HALF_LENGTH_M,
    HALF_SINGLES_M,
    POINT_NAMES,
    SERVICE_LINE_FROM_NET_M,
)
from tv_match_analysis_tennis.core.homography import homography_to_tuple
from tv_match_analysis_tennis.core.types import BallPoint, Bounce, CourtModel
from tv_match_analysis_tennis.stages.bounces.heuristic import (
    BounceDetectThresholds,
    HeuristicBounceDetector,
    detect_inflections,
)
from tv_match_analysis_tennis.stages.bounces.metrics import (
    BounceThresholds,
    baseline_margin_m,
    bounce_from_candidate,
    classify_zone,
    in_singles_bounds,
    lateral_margin_m,
    summarize_bounces,
)
from tv_match_analysis_tennis.stages.bounces.protocol import BounceDetector
from tv_match_analysis_tennis.stages.bounces.run import detect_bounces
from tv_match_analysis_tennis.stages.court.assemble import assemble_court_model
from tv_match_analysis_tennis.stages.court.opencv_lines import white_line_mask
from tv_match_analysis_tennis.stages.report.bounce_map import render_bounce_map
from tv_match_analysis_tennis.synthetic import render_court


def _ball(frame: int, x: float, y: float) -> BallPoint:
    return BallPoint(frame, x, y, 0.9, True)


def _valid_court(frame_index: int = 2) -> CourtModel:
    image, points = render_court()
    model = assemble_court_model(points, white_line_mask(image), frame_index, CourtConfig())
    assert model.valid
    assert model.homography is not None
    return model


def _invalid_court(frame_index: int = 2) -> CourtModel:
    return CourtModel((), POINT_NAMES, None, False, 0.1, frame_index)


def _bounce(
    *,
    x_m: float,
    y_m: float,
    zone: str,
    side: str,
    in_bounds: bool = True,
) -> Bounce:
    lateral = lateral_margin_m(x_m)
    baseline = baseline_margin_m(y_m)
    return Bounce(
        frame_index=1,
        x_px=10.0,
        y_px=20.0,
        x_m=x_m,
        y_m=y_m,
        in_bounds=in_bounds,
        side=side,
        lateral_margin_m=lateral,
        baseline_margin_m=baseline,
        min_line_margin_m=min(lateral, baseline),
        depth_from_net_m=abs(y_m),
        distance_from_baseline_m=HALF_LENGTH_M - abs(y_m),
        zone=zone,
    )


def test_detects_vertical_inflection_on_image_y() -> None:
    points = [
        _ball(0, 100.0, 40.0),
        _ball(1, 102.0, 70.0),
        _ball(2, 104.0, 110.0),
        _ball(3, 106.0, 72.0),
        _ball(4, 108.0, 44.0),
    ]
    found = detect_inflections(
        points,
        BounceDetectThresholds(smooth_window=1, min_prominence_px=8.0),
    )
    assert len(found) == 1
    assert found[0].frame_index == 2
    assert found[0].y_px == pytest.approx(110.0)


def test_noise_below_prominence_is_ignored() -> None:
    points = [
        _ball(0, 10.0, 50.0),
        _ball(1, 10.0, 52.0),
        _ball(2, 10.0, 50.5),
        _ball(3, 10.0, 51.0),
    ]
    found = detect_inflections(
        points,
        BounceDetectThresholds(smooth_window=1, min_prominence_px=4.0),
    )
    assert found == []


def test_court_gate_rejects_bounce_publication() -> None:
    points = [
        _ball(0, 100.0, 40.0),
        _ball(1, 102.0, 80.0),
        _ball(2, 104.0, 120.0),
        _ball(3, 106.0, 78.0),
        _ball(4, 108.0, 42.0),
    ]
    published = detect_bounces(points, [_invalid_court(2)], BouncesConfig(smooth_window=1))
    assert published == []
    detector = HeuristicBounceDetector(BouncesConfig(smooth_window=1))
    assert isinstance(detector, BounceDetector)
    assert detector.detect(points, [_invalid_court(2)]) == ()


def test_projection_and_line_margins() -> None:
    court = _valid_court(2)
    image, pixels = render_court()
    del image
    # El punto de sencillos lejano izquierdo está sobre la línea: margen lateral ~ 0.
    far_left = pixels[4]
    bounce = bounce_from_candidate(
        2,
        far_left.x,
        far_left.y,
        court,
        BounceThresholds(),
    )
    assert bounce is not None
    assert bounce.x_m == pytest.approx(-HALF_SINGLES_M, abs=0.15)
    assert bounce.y_m == pytest.approx(-HALF_LENGTH_M, abs=0.15)
    assert bounce.lateral_margin_m == pytest.approx(0.0, abs=0.2)
    assert bounce.baseline_margin_m == pytest.approx(0.0, abs=0.2)

    center = bounce_from_candidate(2, pixels[12].x, pixels[12].y, court, BounceThresholds())
    assert center is not None
    assert center.lateral_margin_m == pytest.approx(HALF_SINGLES_M, abs=0.25)
    assert center.depth_from_net_m == pytest.approx(SERVICE_LINE_FROM_NET_M, abs=0.25)
    assert lateral_margin_m(0.0) == pytest.approx(HALF_SINGLES_M)
    assert baseline_margin_m(0.0) == pytest.approx(HALF_LENGTH_M)
    assert in_singles_bounds(0.0, -10.0) is True
    assert in_singles_bounds(5.0, -10.0) is False


def test_tactical_zones_deep_safe_risky_short_and_out() -> None:
    thresholds = BounceThresholds()
    assert (
        classify_zone(
            in_bounds=True,
            depth_from_net_m=10.0,
            min_line_margin_m=1.2,
            thresholds=thresholds,
        )
        == "deep_safe"
    )
    assert (
        classify_zone(
            in_bounds=True,
            depth_from_net_m=10.0,
            min_line_margin_m=0.3,
            thresholds=thresholds,
        )
        == "deep_risky"
    )
    assert (
        classify_zone(
            in_bounds=True,
            depth_from_net_m=2.5,
            min_line_margin_m=1.5,
            thresholds=thresholds,
        )
        == "short"
    )
    assert (
        classify_zone(
            in_bounds=False,
            depth_from_net_m=12.0,
            min_line_margin_m=0.4,
            thresholds=thresholds,
        )
        == "out"
    )


def test_aggregate_metrics_global_and_by_side() -> None:
    bounces = [
        _bounce(x_m=0.0, y_m=-10.0, zone="deep_safe", side="far"),
        _bounce(x_m=3.8, y_m=-9.5, zone="deep_risky", side="far"),
        _bounce(x_m=0.2, y_m=9.8, zone="deep_safe", side="near"),
        _bounce(x_m=5.0, y_m=10.0, zone="out", side="near", in_bounds=False),
    ]
    summary = summarize_bounces(bounces)
    assert summary.total == 4
    assert summary.overall.in_bounds_pct == pytest.approx(75.0)
    assert summary.overall.out_pct == pytest.approx(25.0)
    assert summary.overall.deep_safe_pct == pytest.approx(50.0)
    assert summary.far.count == 2
    assert summary.near.count == 2
    assert summary.far.deep_safe_pct == pytest.approx(50.0)
    assert summary.overall.mean_depth_from_net_m == pytest.approx((10.0 + 9.5 + 9.8 + 10.0) / 4.0)
    assert summary.overall.mean_min_line_margin_m is not None


def test_bounce_map_png_is_written(tmp_path: Path) -> None:
    path = tmp_path / "bounce_map.png"
    summary = summarize_bounces([_bounce(x_m=0.1, y_m=-10.0, zone="deep_safe", side="far")])
    render_bounce_map(
        path,
        metrics_enabled=True,
        bounces=[_bounce(x_m=0.1, y_m=-10.0, zone="deep_safe", side="far")],
        summary=summary,
        thresholds=BounceThresholds(),
    )
    assert path.is_file()
    assert path.stat().st_size > 0
    invalid = tmp_path / "bounce_map_invalid.png"
    render_bounce_map(
        invalid,
        metrics_enabled=False,
        bounces=[],
        summary=summarize_bounces([]),
        thresholds=BounceThresholds(),
    )
    assert invalid.is_file()


def test_valid_court_publishes_projected_bounce() -> None:
    court = _valid_court(2)
    _image, pixels = render_court()
    target = pixels[12]
    points = [
        _ball(0, float(target.x), float(target.y) - 40.0),
        _ball(1, float(target.x), float(target.y) - 18.0),
        _ball(2, float(target.x), float(target.y)),
        _ball(3, float(target.x), float(target.y) - 16.0),
        _ball(4, float(target.x), float(target.y) - 36.0),
    ]
    published = detect_bounces(
        points,
        [
            _invalid_court(0),
            _invalid_court(1),
            court,
            _invalid_court(3),
            _invalid_court(4),
        ],
        BouncesConfig(smooth_window=1, min_prominence_px=4.0),
    )
    assert len(published) == 1
    assert published[0].frame_index == 2
    assert published[0].depth_from_net_m == pytest.approx(SERVICE_LINE_FROM_NET_M, abs=0.3)


def test_homography_tuple_roundtrip_not_required_for_invalid() -> None:
    court = _invalid_court()
    assert bounce_from_candidate(2, 10.0, 10.0, court, BounceThresholds()) is None
    valid = _valid_court()
    assert valid.homography is not None
    restored = homography_to_tuple(np.array(valid.homography, dtype=np.float64))
    assert restored == valid.homography
