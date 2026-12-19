"""Abre un video local y registra sus metadatos. No copia el archivo."""

import logging

from tv_match_analysis_tennis.config import RunConfig, Settings
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.types import VideoMeta
from tv_match_analysis_tennis.errors import IngestError
from tv_match_analysis_tennis.stages.ingest.ytdlp import resolve_input
from tv_match_analysis_tennis.video_io import probe_video

LOGGER = logging.getLogger("tvma.ingest")


def video_from_record(payload: dict[str, object]) -> VideoMeta:
    """Reconstruye ``VideoMeta`` desde el ``meta.json`` de ingest."""

    raw = payload.get("video")
    if not isinstance(raw, dict):
        raise IngestError("El artefacto de ingest no tiene metadatos de video")
    return VideoMeta(
        path=str(raw["path"]),
        width=int(raw["width"]),
        height=int(raw["height"]),
        fps=float(raw["fps"]),
        frame_count=int(raw["frame_count"]),
        duration_s=float(raw["duration_s"]),
        source=str(raw["source"]),
    )


def load_video_meta(store: ArtifactStore) -> VideoMeta:
    """Lee el video resuelto por la etapa de ingest."""

    return video_from_record(store.read_json("ingest/meta.json"))


def run_ingest(
    store: ArtifactStore,
    config: RunConfig,
    settings: Settings,
    source: str,
) -> VideoMeta:
    """Resuelve la entrada y escribe ``ingest/meta.json``."""

    del settings
    download_dir = store.stage_dir("ingest")
    path, origin = resolve_input(
        source,
        download_dir,
        allow_youtube=config.ingest.allow_youtube,
    )
    width, height, fps, frame_count = probe_video(path)
    meta = VideoMeta(
        path=str(path.resolve()),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        source=origin,
    )
    store.write_meta(
        "ingest",
        {
            "status": "complete",
            "video": meta,
        },
    )
    LOGGER.info(
        "ingest source=%s frames=%s fps=%.3f path=%s",
        origin,
        frame_count,
        fps,
        meta.path,
    )
    return meta
