"""Los backends RF-DETR rechazan tallas PML y no exigen pesos en CI."""

import pytest

from tv_match_analysis_tennis.config import BallConfig, PlayersConfig
from tv_match_analysis_tennis.errors import PipelineError
from tv_match_analysis_tennis.stages.ball.run import ball_registry
from tv_match_analysis_tennis.stages.players.rfdetr import _load_rfdetr_class


def test_ball_config_rejects_pml_sizes() -> None:
    with pytest.raises(ValueError, match="PML"):
        BallConfig(detector="rfdetr", model_size="2xl")


def test_players_config_rejects_pml_sizes() -> None:
    with pytest.raises(ValueError, match="PML"):
        PlayersConfig(detector="rfdetr", model_size="xlarge")


def test_rfdetr_loader_rejects_plus_sizes() -> None:
    with pytest.raises(PipelineError, match="PML"):
        _load_rfdetr_class("atto")


def test_rfdetr_ball_backend_needs_local_weights() -> None:
    from tv_match_analysis_tennis.config import Settings

    registry = ball_registry(Settings(_env_file=None))
    with pytest.raises(PipelineError, match="weights_path"):
        registry.create("rfdetr", BallConfig(detector="rfdetr"))


def test_ball_backend_alias_selects_motion() -> None:
    config = BallConfig(backend="motion")
    assert config.detector == "motion"
