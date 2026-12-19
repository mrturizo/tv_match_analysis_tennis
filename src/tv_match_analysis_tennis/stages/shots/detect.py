"""Cortes de escena con PySceneDetect y filtro de cámara alta."""

import logging
from pathlib import Path

from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector

from tv_match_analysis_tennis.config import ShotsConfig
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.types import Segment, VideoMeta
from tv_match_analysis_tennis.stages.ingest.file import load_video_meta
from tv_match_analysis_tennis.stages.shots.heuristic import (
    ShotThresholds,
    classify_shot,
    frame_cues,
)
from tv_match_analysis_tennis.video_io import read_frames

LOGGER = logging.getLogger("tvma.shots")


def _scene_spans(path: Path, threshold: float, frame_count: int) -> list[tuple[int, int]]:
    try:
        video = open_video(str(path))
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=threshold))
        manager.detect_scenes(video)
        scenes = manager.get_scene_list()
    except Exception as exc:
        LOGGER.warning("PySceneDetect no pudo leer el video (%s); se usa un solo tramo", exc)
        return [(0, frame_count)]
    spans = [(start.get_frames(), end.get_frames()) for start, end in scenes]
    spans = [(start, end) for start, end in spans if end > start]
    if not spans:
        return [(0, frame_count)]
    return spans


def _thresholds(config: ShotsConfig) -> ShotThresholds:
    return ShotThresholds(
        cut_max_s=config.cut_max_s,
        court_color_min=config.court_color_min,
        line_ratio_min=config.line_ratio_min,
        closeup_center_max=config.closeup_center_max,
        closeup_color_max=config.closeup_color_max,
    )


def segment_from_record(row: dict[str, object]) -> Segment:
    """Reconstruye un segmento desde JSONL."""

    return Segment(
        start_frame=int(row["start_frame"]),
        end_frame=int(row["end_frame"]),
        start_s=float(row["start_s"]),
        end_s=float(row["end_s"]),
        kind=str(row["kind"]),
        score=float(row["score"]),
        accepted=bool(row["accepted"]),
    )


def load_segments(store: ArtifactStore) -> list[Segment]:
    """Lee los planos escritos por la etapa de shots."""

    return [segment_from_record(row) for row in store.read_jsonl("shots", "segments.jsonl")]


def detect_segments(meta: VideoMeta, config: ShotsConfig) -> list[Segment]:
    """Parte el video en planos y se queda con la cámara alta."""

    path = Path(meta.path)
    spans = _scene_spans(path, config.scene_threshold, meta.frame_count)
    mids = {(start + end - 1) // 2 for start, end in spans}
    frames = read_frames(path, mids)
    thresholds = _thresholds(config)
    fps = meta.fps if meta.fps > 0 else 25.0
    segments: list[Segment] = []
    previous_accepted = False
    for start, end in spans:
        duration_s = (end - start) / fps
        mid = (start + end - 1) // 2
        frame = frames.get(mid)
        if frame is None:
            kind = "other"
            score = 0.0
        else:
            cues = frame_cues(frame, duration_s)
            kind = classify_shot(cues, thresholds, previous_accepted=previous_accepted)
            score = cues.line_pixel_ratio
        accepted = kind == "broadcast"
        segments.append(
            Segment(
                start_frame=start,
                end_frame=end,
                start_s=start / fps,
                end_s=end / fps,
                kind=kind,
                score=score,
                accepted=accepted,
            )
        )
        previous_accepted = accepted
    return segments


def run_shots(store: ArtifactStore, config: ShotsConfig, *, fmt: str) -> list[Segment]:
    """Escribe ``shots/segments.jsonl`` y su ``meta.json``."""

    meta = load_video_meta(store)
    segments = detect_segments(meta, config)
    store.clear_stage("shots")
    store.write_records("shots", "segments", segments, fmt=fmt)
    accepted = sum(1 for segment in segments if segment.accepted)
    store.write_meta(
        "shots",
        {
            "status": "complete",
            "format": fmt,
            "segments": len(segments),
            "accepted": accepted,
        },
    )
    LOGGER.info("shots segments=%s accepted=%s", len(segments), accepted)
    return segments
