"""Heurística de planos: cámara alta, corte, primer plano y repetición."""

from tv_match_analysis_tennis.stages.shots.heuristic import (
    FrameCues,
    ShotThresholds,
    classify_shot,
    frame_cues,
)
from tv_match_analysis_tennis.synthetic import render_blank, render_court


def test_classify_broadcast_cut_closeup_and_replay() -> None:
    thresholds = ShotThresholds()
    broadcast = FrameCues(0.6, 0.02, 0.1, 2.0)
    assert classify_shot(broadcast, thresholds, previous_accepted=False) == "broadcast"
    cut = FrameCues(0.6, 0.02, 0.1, 0.1)
    assert classify_shot(cut, thresholds, previous_accepted=True) == "cut"
    closeup = FrameCues(0.05, 0.0, 0.8, 1.5)
    assert classify_shot(closeup, thresholds, previous_accepted=True) == "closeup"
    replay = FrameCues(0.4, 0.0005, 0.2, 1.2)
    assert classify_shot(replay, thresholds, previous_accepted=True) == "replay"
    assert classify_shot(replay, thresholds, previous_accepted=False) == "other"


def test_synthetic_court_frame_is_broadcast() -> None:
    image, _points = render_court()
    cues = frame_cues(image, duration_s=1.0)
    assert classify_shot(cues, ShotThresholds(), previous_accepted=False) == "broadcast"
    blank = frame_cues(render_blank(), duration_s=1.0)
    assert classify_shot(blank, ShotThresholds(), previous_accepted=False) != "broadcast"
