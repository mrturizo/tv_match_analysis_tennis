"""Smoke de punta a punta y reanudación por etapa."""

import json
from pathlib import Path

import pytest

from tv_match_analysis_tennis.config import (
    BallConfig,
    CourtConfig,
    PlayersConfig,
    RunConfig,
    Settings,
    ShotsConfig,
)
from tv_match_analysis_tennis.pipeline import run_pipeline
from tv_match_analysis_tennis.smoke import run_smoke
from tv_match_analysis_tennis.synthetic import render_clip_frames, write_clip


def test_smoke_accepts_drawn_court_and_rejects_blank(tmp_path: Path) -> None:
    summary = run_smoke(tmp_path)
    assert summary["court_accepted"] is True
    assert summary["blank_rejected"] is True
    assert summary["metrics_enabled"] is True
    assert summary["speeds_present"] is True
    assert summary["bounce_map_present"] is True
    assert int(summary["bounce_count"]) >= 1
    report_path = summary["report"]
    assert isinstance(report_path, str)
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    assert isinstance(report["speeds_kmh"], list)
    assert report["speeds_kmh"]
    assert all(0 <= speed <= 250 for speed in report["speeds_kmh"])
    artifacts = report["artifacts"]
    assert isinstance(artifacts, dict)
    bounce_map = artifacts["bounce_map"]
    assert isinstance(bounce_map, str)
    assert Path(bounce_map).is_file()
    bounces = report["bounces"]
    assert isinstance(bounces, dict)
    assert int(bounces["total"]) >= 1
    players = report["players"]
    assert isinstance(players, dict)
    sides = players["sides"]
    assert isinstance(sides, dict)
    assert set(sides) == {"far", "near"}


def test_resume_from_report_reuses_run(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    videos.mkdir()
    clip = videos / "rally.avi"
    write_clip(clip, render_clip_frames(count=4), fps=10.0)
    settings = Settings(_env_file=None)
    config = RunConfig(
        runs_dir=tmp_path / "runs",
        court=CourtConfig(detector="placeholder", sample_every=1),
        players=PlayersConfig(detector="placeholder"),
        ball=BallConfig(detector="placeholder"),
        shots=ShotsConfig(cut_max_s=0.05, scene_threshold=60),
    )
    root = run_pipeline(config, settings, str(clip))
    again = run_pipeline(
        config,
        settings,
        str(clip),
        from_stage="report",
        run_id=root.name,
    )
    assert again == root
    assert (root / "report" / "report.json").is_file()
    assert (root / "config.resolved.json").is_file()


@pytest.mark.slow
def test_longer_clip_still_calibrates(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    videos.mkdir()
    clip = videos / "long.avi"
    write_clip(clip, render_clip_frames(count=30), fps=10.0)
    root = run_pipeline(
        RunConfig(
            runs_dir=tmp_path / "runs",
            court=CourtConfig(detector="placeholder", sample_every=1),
            players=PlayersConfig(detector="placeholder"),
            ball=BallConfig(detector="placeholder"),
            shots=ShotsConfig(cut_max_s=0.05, scene_threshold=60),
        ),
        Settings(_env_file=None),
        str(clip),
    )
    report = json.loads((root / "report" / "report.json").read_text(encoding="utf-8"))
    court = report["court"]
    assert isinstance(court, dict)
    assert court["metrics_enabled"] is True


@pytest.mark.gpu
def test_cuda_helper_matches_torch() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA no está disponible")
    from tv_match_analysis_tennis.accel import cuda_available

    assert cuda_available() is True
