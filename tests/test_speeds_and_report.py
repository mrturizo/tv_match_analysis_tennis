"""Velocidades solo cuando la compuerta dejó homografía."""

from tv_match_analysis_tennis.core.geometry import POINT_NAMES
from tv_match_analysis_tennis.core.types import CourtModel, VideoMeta
from tv_match_analysis_tennis.stages.report.build import build_report_payload
from tv_match_analysis_tennis.stages.report.speeds import (
    instantaneous_speeds_kmh,
    speeds_for_report,
)


def test_speed_is_distance_over_time_and_drops_absurd_samples() -> None:
    speeds = instantaneous_speeds_kmh([(0.0, 0.0, 0.0), (0.1, 2.0, 0.0)])
    assert speeds == [72.0]
    assert instantaneous_speeds_kmh([(0.0, 0.0, 0.0), (0.1, 100.0, 0.0)]) == []
    assert (
        speeds_for_report(False, [(0.0, 0.0, 0.0), (0.1, 2.0, 0.0)], max_kmh=250, max_gap_s=0.5)
        is None
    )
    jitter = [(0.0, 0.0, 0.0), (0.1, 1.5, 0.0), (0.2, 3.0, 0.0), (0.3, 4.4, 0.0)]
    assert speeds_for_report(True, jitter, max_kmh=250, max_gap_s=0.5, bounce_count=0) == []
    published = speeds_for_report(True, jitter, max_kmh=250, max_gap_s=0.5, bounce_count=1)
    assert published
    assert all(speed > 0 for speed in published)


def test_invalid_court_report_has_no_speeds() -> None:
    video = VideoMeta("clip.avi", 640, 360, 10.0, 8, 0.8, "file")
    court = CourtModel((), POINT_NAMES, None, False, 0.1, 0)
    payload = build_report_payload(
        run_id="run",
        video=video,
        shot_counts={"broadcast": 0},
        courts=[court],
        tracks=[],
        ball=[],
        pose_count=0,
        speeds_kmh=None,
        mini_court=None,
        heatmap=None,
    )
    assert payload["speeds_kmh"] is None
    court_payload = payload["court"]
    assert isinstance(court_payload, dict)
    assert court_payload["metrics_enabled"] is False
    players = payload["players"]
    assert isinstance(players, dict)
    assert players["sides"] is None
    assert payload["bounces"] is None
    artifacts = payload["artifacts"]
    assert isinstance(artifacts, dict)
    assert artifacts["bounce_map"] is None
