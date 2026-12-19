"""Smoke de punta a punta con un clip sintético. No usa videos de televisión."""

import json
import tempfile
from pathlib import Path

from tv_match_analysis_tennis.config import (
    BallConfig,
    CourtConfig,
    PlayersConfig,
    RunConfig,
    Settings,
    ShotsConfig,
)
from tv_match_analysis_tennis.pipeline import run_pipeline
from tv_match_analysis_tennis.stages.court.assemble import assemble_court_model
from tv_match_analysis_tennis.stages.court.farin import FarinCourtDetector, farin_line_mask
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
    # Smoke y CI usan placeholders rápidos. Farin se comprueba aparte, sin
    # descargar pesos ni abrir un detector de personas.
    config = RunConfig(
        runs_dir=runs,
        court=CourtConfig(detector="placeholder", sample_every=1),
        players=PlayersConfig(detector="placeholder"),
        ball=BallConfig(detector="placeholder"),
        shots=ShotsConfig(cut_max_s=0.05, scene_threshold=60),
    )
    root = run_pipeline(config, Settings(_env_file=None), str(clip))
    report_path = root / "report" / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    court = report["court"]
    accepted = bool(court["metrics_enabled"]) and int(court["valid_frames"]) > 0
    blank = render_blank()
    detected = OpenCVLineCourtDetector().detect(blank)
    rejected = assemble_court_model(
        detected,
        white_line_mask(blank),
        0,
        CourtConfig(detector="placeholder"),
    )
    farin_blank = FarinCourtDetector(CourtConfig(detector="farin")).detect(blank)
    farin_rejected = assemble_court_model(
        farin_blank,
        farin_line_mask(blank),
        0,
        CourtConfig(detector="farin"),
    )
    blank_rejected = (
        (not rejected.valid)
        and rejected.homography is None
        and (not farin_rejected.valid)
        and farin_rejected.homography is None
    )
    speeds = report["speeds_kmh"]
    bounce_map = root / "report" / "bounce_map.png"
    bounces_meta = root / "bounces" / "meta.json"
    bounce_count = 0
    if bounces_meta.is_file():
        meta = json.loads(bounces_meta.read_text(encoding="utf-8"))
        bounce_count = int(meta.get("bounces", 0))
    return {
        "run_id": root.name,
        "court_accepted": accepted,
        "blank_rejected": blank_rejected,
        "metrics_enabled": bool(court["metrics_enabled"]),
        "speeds_present": isinstance(speeds, list),
        "valid_frames": int(court["valid_frames"]),
        "bounce_map": str(bounce_map),
        "bounce_map_present": bounce_map.is_file(),
        "bounce_count": bounce_count,
        "report": str(report_path),
    }
