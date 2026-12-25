"""La compuerta acepta líneas pintadas y no publica homografía si falla."""

import numpy as np

from tv_match_analysis_tennis.config import CourtConfig
from tv_match_analysis_tennis.core.types import Point2D
from tv_match_analysis_tennis.stages.court.assemble import assemble_court_model
from tv_match_analysis_tennis.stages.court.gate import evaluate_gate
from tv_match_analysis_tennis.stages.court.opencv_lines import (
    OpenCVLineCourtDetector,
    white_line_mask,
)
from tv_match_analysis_tennis.synthetic import render_blank, render_court


def test_gate_accepts_drawn_court_and_rejects_empty_mask() -> None:
    image, points = render_court()
    mask = white_line_mask(image)
    accepted = evaluate_gate(points, mask, threshold=0.55, min_span_px=40)
    assert accepted.passed
    assert accepted.line_support > 0.8

    blank = np.zeros(mask.shape, dtype=np.uint8)
    rejected = evaluate_gate(points, blank, threshold=0.55, min_span_px=40)
    assert not rejected.passed
    assert rejected.line_support == 0


def test_failed_gate_drops_homography() -> None:
    _image, points = render_court()
    mask = np.zeros((360, 640), dtype=np.uint8)
    model = assemble_court_model(points, mask, frame_index=3, config=CourtConfig())
    assert model.valid is False
    assert model.homography is None
    assert len(model.points) == 14


def test_detector_accepts_synthetic_court_and_rejects_blank() -> None:
    image, _points = render_court()
    detector = OpenCVLineCourtDetector()
    detected = detector.detect(image)
    assert detected is not None
    model = assemble_court_model(detected, white_line_mask(image), 0, CourtConfig())
    assert model.valid
    assert model.homography is not None

    blank = render_blank()
    assert detector.detect(blank) is None
    rejected = assemble_court_model(None, white_line_mask(blank), 1, CourtConfig())
    assert not rejected.valid
    assert rejected.homography is None


def test_scoreboard_does_not_publish_homography() -> None:
    frame = render_blank()
    frame[10:50, 10:90] = (255, 255, 255)
    detected = OpenCVLineCourtDetector().detect(frame)
    model = assemble_court_model(detected, white_line_mask(frame), 0, CourtConfig())
    assert model.valid is False
    assert model.homography is None


def test_gate_rejects_short_point_list() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)
    result = evaluate_gate((Point2D(0, 0),), mask)
    assert not result.passed


def test_gate_rejects_tiny_ad_board_rectangle() -> None:
    _image, points = render_court()
    mask = np.full((1080, 1920), 255, dtype=np.uint8)
    tiny = tuple(Point2D(80.0 + point.x * 0.18, 40.0 + point.y * 0.12) for point in points)
    result = evaluate_gate(tiny, mask, threshold=0.55, min_span_px=40)
    assert not result.passed
    model = assemble_court_model(tiny, mask, 0, CourtConfig())
    assert model.valid is False
    assert model.homography is None
