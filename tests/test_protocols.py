"""Los backends cumplen el Protocol de su etapa."""

import numpy as np

from tv_match_analysis_tennis.config import (
    BallConfig,
    BouncesConfig,
    CourtConfig,
    PlayersConfig,
    PoseConfig,
)
from tv_match_analysis_tennis.core.registry import Registry
from tv_match_analysis_tennis.stages.ball.motion import MotionBallDetector
from tv_match_analysis_tennis.stages.ball.placeholder import PlaceholderBallDetector
from tv_match_analysis_tennis.stages.ball.protocol import BallDetector
from tv_match_analysis_tennis.stages.ball.run import ball_registry
from tv_match_analysis_tennis.stages.bounces.heuristic import HeuristicBounceDetector
from tv_match_analysis_tennis.stages.bounces.protocol import BounceDetector
from tv_match_analysis_tennis.stages.bounces.run import bounce_registry
from tv_match_analysis_tennis.stages.court.farin import FarinCourtDetector
from tv_match_analysis_tennis.stages.court.opencv_lines import (
    OpenCVLineCourtDetector,
    court_detector_registry,
)
from tv_match_analysis_tennis.stages.court.protocol import CourtDetector
from tv_match_analysis_tennis.stages.players.placeholder import PlaceholderPlayerDetector
from tv_match_analysis_tennis.stages.players.protocol import PlayerDetector
from tv_match_analysis_tennis.stages.players.tracker import player_registry
from tv_match_analysis_tennis.stages.pose.placeholder import PlaceholderPoseEstimator
from tv_match_analysis_tennis.stages.pose.protocol import PoseEstimator
from tv_match_analysis_tennis.stages.pose.run import pose_registry


def test_placeholders_satisfy_protocols() -> None:
    assert isinstance(OpenCVLineCourtDetector(), CourtDetector)
    assert isinstance(FarinCourtDetector(CourtConfig()), CourtDetector)
    assert isinstance(PlaceholderPlayerDetector(), PlayerDetector)
    assert isinstance(PlaceholderBallDetector(), BallDetector)
    assert isinstance(MotionBallDetector(BallConfig()), BallDetector)
    assert isinstance(PlaceholderPoseEstimator(), PoseEstimator)
    assert isinstance(HeuristicBounceDetector(BouncesConfig()), BounceDetector)


def test_registries_resolve_configured_names() -> None:
    assert isinstance(
        court_detector_registry().create("opencv_lines", CourtConfig()), CourtDetector
    )
    assert isinstance(court_detector_registry().create("farin", CourtConfig()), CourtDetector)
    assert isinstance(court_detector_registry().create("placeholder", CourtConfig()), CourtDetector)
    assert isinstance(player_registry().create("placeholder", PlayersConfig()), PlayerDetector)
    settings = _settings()
    assert isinstance(ball_registry(settings).create("placeholder", BallConfig()), BallDetector)
    assert isinstance(ball_registry(settings).create("motion", BallConfig()), BallDetector)
    assert isinstance(pose_registry(settings).create("placeholder", PoseConfig()), PoseEstimator)
    assert isinstance(bounce_registry().create("heuristic", BouncesConfig()), BounceDetector)


def test_registry_unknown_name_lists_known() -> None:
    registry: Registry[str, CourtConfig] = Registry()
    registry.register("opencv_lines", lambda _config: "ok")
    try:
        registry.create("missing", CourtConfig())
    except KeyError as exc:
        assert "missing" in str(exc)
        assert "opencv_lines" in str(exc)
    else:
        raise AssertionError("expected KeyError")


def _settings():
    from tv_match_analysis_tennis.config import Settings

    return Settings(_env_file=None)


def test_placeholder_ball_on_empty_frame_is_not_visible() -> None:
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    point = PlaceholderBallDetector().detect(frame, 4)[0]
    assert point.visible is False
    assert point.x is None
