"""El backend de pelota carga un fine-tune RF-DETR de una sola clase."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tv_match_analysis_tennis.config import BallConfig
from tv_match_analysis_tennis.errors import PipelineError
from tv_match_analysis_tennis.stages.ball.rfdetr import (
    RFDetrBallDetector,
    ball_class_indexes,
    is_tennis_ball_class,
)


class _FakeDetections:
    def __init__(self) -> None:
        self.xyxy = np.array([[10.0, 20.0, 30.0, 40.0], [1.0, 1.0, 5.0, 5.0]], dtype=np.float32)
        self.confidence = np.array([0.91, 0.40], dtype=np.float32)
        self.class_id = np.array([0, 0], dtype=int)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class RFDETRNano:
    def __init__(self, class_names: list[str] | None = None) -> None:
        self.class_names = class_names or ["tennis-ball"]

    def predict(self, image: np.ndarray, threshold: float) -> _FakeDetections:
        del image, threshold
        return _FakeDetections()


def test_one_class_names_map_to_tennis_ball() -> None:
    assert is_tennis_ball_class("tennis-ball")
    assert is_tennis_ball_class("tennis ball")
    assert is_tennis_ball_class("tennis_ball")
    assert ball_class_indexes(["tennis-ball"]) == (0,)
    assert ball_class_indexes(["pelota"]) == (0,)
    assert ball_class_indexes(["objeto"]) == (0,)
    assert ball_class_indexes(["person", "tennis-ball"]) == (1,)
    assert ball_class_indexes(["person", "racket"]) is None


def test_from_checkpoint_loads_one_class_nano(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint_best_total.pth"
    checkpoint.write_bytes(b"fake-rfdetr-checkpoint")
    loaded: dict[str, str] = {}

    class _RFDETR:
        @staticmethod
        def from_checkpoint(path: str) -> RFDETRNano:
            loaded["path"] = path
            return RFDETRNano(["tennis-ball"])

    fake = SimpleNamespace(RFDETR=_RFDETR, RFDETRNano=RFDETRNano)
    monkeypatch.setitem(sys.modules, "rfdetr", fake)

    detector = RFDetrBallDetector(
        checkpoint,
        BallConfig(detector="rfdetr", model_size="nano", confidence=0.30),
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    point = detector.detect(frame, 7)[0]
    assert loaded["path"] == str(checkpoint)
    assert point.visible
    assert point.frame_index == 7
    assert point.x == 20.0
    assert point.y == 30.0
    assert point.confidence == pytest.approx(0.91)


def test_constructor_fallback_keeps_pretrain_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "rfdetr_nano_tennis_ball.pth"
    checkpoint.write_bytes(b"fake-rfdetr-checkpoint")
    seen: dict[str, object] = {}

    class RFDETRNano:
        def __init__(self, pretrain_weights: str) -> None:
            seen["pretrain_weights"] = pretrain_weights
            seen["kwargs_has_num_classes"] = False
            self.class_names = ["tennis-ball"]

        def predict(self, image: np.ndarray, threshold: float) -> _FakeDetections:
            del image, threshold
            return _FakeDetections()

    fake = SimpleNamespace(RFDETRNano=RFDETRNano)
    monkeypatch.setitem(sys.modules, "rfdetr", fake)
    detector = RFDetrBallDetector(checkpoint, BallConfig(detector="rfdetr", model_size="nano"))
    point = detector.detect(np.zeros((16, 16, 3), dtype=np.uint8), 0)[0]
    assert seen["pretrain_weights"] == str(checkpoint)
    assert point.visible


def test_checkpoint_size_must_match_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "checkpoint_best_ema.pth"
    checkpoint.write_bytes(b"fake")

    class RFDETRSmall(RFDETRNano):
        pass

    class _RFDETR:
        @staticmethod
        def from_checkpoint(path: str) -> RFDETRSmall:
            del path
            return RFDETRSmall(["tennis-ball"])

    fake = SimpleNamespace(RFDETR=_RFDETR)
    monkeypatch.setitem(sys.modules, "rfdetr", fake)
    with pytest.raises(PipelineError, match="no coincide"):
        RFDetrBallDetector(checkpoint, BallConfig(detector="rfdetr", model_size="nano"))
