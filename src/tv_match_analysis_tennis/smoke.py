"""Smoke de punta a punta con un clip sintético. No usa videos de televisión."""

import json
import tempfile
from pathlib import Path

from tv_match_analysis_tennis.config import CourtConfig, RunConfig, Settings, ShotsConfig
from tv_match_analysis_tennis.pipeline import run_pipeline
from tv_match_analysis_tennis.stages.court.assemble import assemble_court_model
from tv_match_analysis_tennis.stages.court.opencv_lines import (
    OpenCVLineCourtDetector,
    white_line_mask,
)
from tv_match_analysis_tennis.synthetic import render_blank, render_clip_frames, write_clip


def run_smoke(work_dir: Path | None = None) -> dict[str, object]:
    """Corre el pipeline sobre una cancha dibujada y rechaza un cuadro vacío.

    Devuelve un resumen. ``court_accepted`` y ``blank_rejected`` tienen que
    ser verdaderos para dar el smoke por bueno.
    """

    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="tvma-smoke-") as temporary:
            return _run(Path(temporary))
    return _run(work_dir)


def _run(work_dir: Path) -> dict[str, object]:
    videos = work_dir / "videos"
    runs = work_dir / "runs"
    videos.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    frames = render_clip_frames()
    clip = videos / "rally.avi"
    write_clip(clip, frames, fps=10.0)
    config = RunConfig(
        runs_dir=runs,
        court=CourtConfig(sample_every=1),
        shots=ShotsConfig(cut_max_s=0.05, scene_threshold=60),
    )
    root = run_pipeline(config, Settings(_env_file=None), str(clip))
    report_path = root / "report" / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    court = report["court"]
    accepted = bool(court["metrics_enabled"]) and int(court["valid_frames"]) > 0
    blank = render_blank()
    detected = OpenCVLineCourtDetector().detect(blank)
    rejected = assemble_court_model(detected, white_line_mask(blank), 0, CourtConfig())
    blank_rejected = (not rejected.valid) and rejected.homography is None
    speeds = report["speeds_kmh"]
    return {
        "run_id": root.name,
        "court_accepted": accepted,
        "blank_rejected": blank_rejected,
        "metrics_enabled": bool(court["metrics_enabled"]),
        "speeds_present": isinstance(speeds, list),
        "valid_frames": int(court["valid_frames"]),
        "report": str(report_path),
    }
