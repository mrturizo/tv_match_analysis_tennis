"""Diagnóstico y códigos de salida del CLI."""

from pathlib import Path

from typer.testing import CliRunner

from tv_match_analysis_tennis.cli import app

runner = CliRunner()


def test_doctor_is_ready(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TVMA_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "resultado: listo" in result.output
    assert "opencv-python-headless: ok" in result.output


def test_missing_config_exits_2(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["run", "--config", str(tmp_path / "missing.yaml"), "--input", "clip.avi"],
    )
    assert result.exit_code == 2
