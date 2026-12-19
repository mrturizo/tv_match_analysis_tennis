"""Artefactos JSONL, configuración y redacción de secretos."""

import json

import pytest

from tv_match_analysis_tennis.config import load_run_config, resolved_payload
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.types import Point2D
from tv_match_analysis_tennis.errors import ConfigError


def test_jsonl_roundtrip_and_stage_meta(tmp_path) -> None:
    store = ArtifactStore(tmp_path, "run-1")
    store.write_records("court", "frames", [Point2D(1.5, 2.5)], fmt="jsonl")
    store.write_meta("court", {"status": "complete", "format": "jsonl"})
    rows = store.read_jsonl("court", "frames.jsonl")
    assert rows == [{"x": 1.5, "y": 2.5}]
    assert store.stage_complete("court")
    assert not store.stage_complete("ball")


def test_parquet_without_extra_raises(tmp_path) -> None:
    store = ArtifactStore(tmp_path, "run-1")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="parquet"):
            store.write_records("court", "frames", [Point2D(1, 2)], fmt="parquet")


def test_yaml_config_and_redacted_env(tmp_path, monkeypatch) -> None:
    path = tmp_path / "run.yaml"
    path.write_text("court:\n  detector: opencv_lines\n", encoding="utf-8")
    monkeypatch.setenv("ROBOFLOW_API_KEY", "secret-value")
    monkeypatch.setenv("TVMA_RUNS_DIR", str(tmp_path / "salidas"))
    from tv_match_analysis_tennis.config import Settings

    settings = Settings(_env_file=None)
    config = load_run_config(path, settings)
    assert config.court.detector == "opencv_lines"
    assert config.runs_dir == tmp_path / "salidas"
    payload = resolved_payload(config, settings)
    encoded = json.dumps(payload)
    assert "secret-value" not in encoded
    env = payload["env"]
    assert isinstance(env, dict)
    assert env["roboflow_api_key"] == "set"


def test_unknown_yaml_key_is_a_config_error(tmp_path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text("not_a_field: 1\n", encoding="utf-8")
    from tv_match_analysis_tennis.config import Settings

    with pytest.raises(ConfigError):
        load_run_config(path, Settings(_env_file=None))
