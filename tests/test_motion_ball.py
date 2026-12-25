"""La pelota por movimiento ignora logos amarillos quietos y deja ver piques."""

from tv_match_analysis_tennis.config import BallConfig, BouncesConfig, CourtConfig
from tv_match_analysis_tennis.stages.ball.motion import MotionBallDetector
from tv_match_analysis_tennis.stages.bounces.heuristic import HeuristicBounceDetector
from tv_match_analysis_tennis.stages.court.assemble import assemble_court_model
from tv_match_analysis_tennis.stages.court.farin import FarinCourtDetector
from tv_match_analysis_tennis.synthetic import (
    paint_broadcast_overlays,
    render_clip_frames,
    render_court,
)


def test_motion_ignores_static_yellow_logo_and_finds_bounces() -> None:
    frames = [paint_broadcast_overlays(frame) for frame in render_clip_frames(count=24)]
    court_config = CourtConfig(detector="farin", tau_w=4)
    court_detector = FarinCourtDetector(court_config)
    ball = MotionBallDetector(BallConfig(detector="motion"))
    courts = []
    points = []
    for index, frame in enumerate(frames):
        detected = court_detector.detect(frame)
        model = assemble_court_model(
            detected,
            court_detector.line_mask(frame),
            index,
            court_config,
        )
        courts.append(model)
        ball.set_court(model)
        points.append(ball.detect(frame, index)[0])

    assert all(model.valid for model in courts)
    visible = [point for point in points if point.visible]
    assert len(visible) >= 16
    logo_hits = [
        point
        for point in visible
        if point.x is not None and point.y is not None and point.x > 560 and point.y < 80
    ]
    assert logo_hits == []
    bounces = HeuristicBounceDetector(BouncesConfig()).detect(points, courts)
    assert len(bounces) >= 3


def test_motion_rejects_static_tdp_overlay() -> None:
    court, _points = render_court()
    frame = paint_broadcast_overlays(court)
    detector = MotionBallDetector(BallConfig(detector="motion"))
    visible = 0
    for index in range(8):
        point = detector.detect(frame, index)[0]
        visible += int(point.visible)
    assert visible == 0
