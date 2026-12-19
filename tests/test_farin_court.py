"""Farin 2004: ignora logos de TV y la compuerta sigue siendo estricta."""

import numpy as np

from tv_match_analysis_tennis.config import CourtConfig
from tv_match_analysis_tennis.stages.court.assemble import assemble_court_model
from tv_match_analysis_tennis.stages.court.farin import FarinCourtDetector, farin_line_mask
from tv_match_analysis_tennis.synthetic import (
    render_blank,
    render_broadcast_court,
    render_court,
)


def _config() -> CourtConfig:
    return CourtConfig(detector="farin", tau_w=4)


def test_farin_accepts_drawn_court_and_rejects_blank() -> None:
    image, points = render_court()
    detector = FarinCourtDetector(_config())
    detected = detector.detect(image)
    assert detected is not None
    model = assemble_court_model(detected, detector.line_mask(image), 0, _config())
    assert model.valid
    assert model.homography is not None
    errors = [
        float(np.hypot(found.x - expected.x, found.y - expected.y))
        for found, expected in zip(detected, points, strict=True)
    ]
    assert sum(errors) / len(errors) < 4.0

    blank = render_blank()
    blank_detector = FarinCourtDetector(_config())
    assert blank_detector.detect(blank) is None
    rejected = assemble_court_model(None, farin_line_mask(blank, tau_w=4), 1, _config())
    assert not rejected.valid
    assert rejected.homography is None


def test_farin_ignores_broadcast_logos_and_passes_gate() -> None:
    frame, _points = render_broadcast_court()
    mask = farin_line_mask(frame, tau_w=4)
    logo = mask[24:62, 8:118]
    tdp = mask[26:70, frame.shape[1] - 78 : frame.shape[1] - 10]
    banner = mask[frame.shape[0] - 48 : frame.shape[0] - 16, :]
    assert int(np.count_nonzero(logo)) < 80
    assert int(np.count_nonzero(tdp)) < 80
    assert int(np.count_nonzero(banner)) < 0.15 * banner.size

    detector = FarinCourtDetector(_config())
    detected = detector.detect(frame)
    assert detected is not None
    model = assemble_court_model(detected, detector.line_mask(frame), 2, _config())
    assert model.valid
    assert model.homography is not None
    assert model.line_support >= _config().min_line_support


def test_farin_gate_rejects_logo_only_frame() -> None:
    frame = render_blank()
    frame[10:50, 10:90] = (255, 255, 255)
    detector = FarinCourtDetector(_config())
    detected = detector.detect(frame)
    model = assemble_court_model(detected, detector.line_mask(frame), 0, _config())
    assert model.valid is False
    assert model.homography is None
