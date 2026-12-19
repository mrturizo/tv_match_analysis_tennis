"""Arma el JSON del reporte y los PNG. Las velocidades dependen de la compuerta."""

import logging
from pathlib import Path

import numpy as np

from tv_match_analysis_tennis.config import BouncesConfig, ReportConfig
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.core.homography import homography_from_tuple, project_points
from tv_match_analysis_tennis.core.types import BallPoint, Bounce, CourtModel, Track, VideoMeta
from tv_match_analysis_tennis.stages.ball.run import load_ball_points
from tv_match_analysis_tennis.stages.bounces.metrics import (
    BounceSummary,
    summarize_bounces,
    summary_payload,
    tactical_thresholds,
)
from tv_match_analysis_tennis.stages.bounces.run import load_bounces
from tv_match_analysis_tennis.stages.court.assemble import load_courts, metrics_allowed
from tv_match_analysis_tennis.stages.ingest.file import load_video_meta
from tv_match_analysis_tennis.stages.players.tracker import load_tracks
from tv_match_analysis_tennis.stages.pose.run import load_poses
from tv_match_analysis_tennis.stages.report.bounce_map import render_bounce_map
from tv_match_analysis_tennis.stages.report.render import render_heatmap, render_mini_court
from tv_match_analysis_tennis.stages.report.speeds import speeds_for_report
from tv_match_analysis_tennis.stages.shots.detect import load_segments

LOGGER = logging.getLogger("tvma.report")


def _nearest(courts: list[CourtModel], frame_index: int) -> CourtModel | None:
    if not courts:
        return None
    return min(courts, key=lambda model: abs(model.frame_index - frame_index))


def _project(court: CourtModel, x: float, y: float) -> tuple[float, float] | None:
    if not metrics_allowed(court) or court.homography is None:
        return None
    world = project_points(
        homography_from_tuple(court.homography),
        np.array([[x, y]], dtype=np.float64),
    )[0]
    return float(world[0]), float(world[1])


def ball_samples(
    points: list[BallPoint],
    courts: list[CourtModel],
    fps: float,
) -> list[tuple[float, float, float]]:
    """Muestras en metros solo de cuadros con homografía válida."""

    if fps <= 0:
        return []
    samples: list[tuple[float, float, float]] = []
    for point in points:
        if not point.visible or point.x is None or point.y is None:
            continue
        court = _nearest(courts, point.frame_index)
        if court is None:
            continue
        world = _project(court, point.x, point.y)
        if world is None:
            continue
        samples.append((point.frame_index / fps, world[0], world[1]))
    return samples


def player_points_m(tracks: list[Track], courts: list[CourtModel]) -> list[tuple[float, float]]:
    """Pies de los jugadores que quedaron de un lado, en metros."""

    points: list[tuple[float, float]] = []
    for track in tracks:
        if track.side not in {"far", "near"}:
            continue
        for detection in track.detections:
            court = _nearest(courts, detection.frame_index)
            if court is None:
                continue
            world = _project(court, (detection.x1 + detection.x2) / 2.0, detection.y2)
            if world is not None:
                points.append(world)
    return points


def build_report_payload(
    *,
    run_id: str,
    video: VideoMeta,
    shot_counts: dict[str, int],
    courts: list[CourtModel],
    tracks: list[Track],
    ball: list[BallPoint],
    pose_count: int,
    speeds_kmh: list[float] | None,
    mini_court: str | None,
    heatmap: str | None,
    bounces: BounceSummary | None = None,
    bounce_map: str | None = None,
) -> dict[str, object]:
    """JSON del reporte. ``speeds_kmh`` es None si no hubo calibración válida."""

    valid = sum(1 for court in courts if metrics_allowed(court))
    support_values = [court.line_support for court in courts]
    mean_support = sum(support_values) / len(support_values) if support_values else 0.0
    sides = {
        track.side: track.track_id
        for track in tracks
        if track.side in {"far", "near"} and valid > 0
    }
    return {
        "run_id": run_id,
        "video": {
            "path": video.path,
            "width": video.width,
            "height": video.height,
            "fps": video.fps,
            "frame_count": video.frame_count,
            "source": video.source,
        },
        "shots": shot_counts,
        "court": {
            "frames": len(courts),
            "valid_frames": valid,
            "mean_line_support": mean_support,
            "metrics_enabled": valid > 0,
        },
        "players": {
            "tracks": len(tracks),
            "sides": sides if valid > 0 else None,
        },
        "ball": {"visible_frames": sum(1 for point in ball if point.visible)},
        "pose": {"count": pose_count},
        "speeds_kmh": speeds_kmh,
        "bounces": summary_payload(bounces) if bounces is not None else None,
        "artifacts": {
            "mini_court": mini_court,
            "heatmap": heatmap,
            "bounce_map": bounce_map,
        },
    }


def run_report(
    store: ArtifactStore,
    config: ReportConfig,
    *,
    fmt: str,
    bounces_config: BouncesConfig | None = None,
) -> dict[str, object]:
    """Escribe el reporte. ``fmt`` se anota en la meta; el JSON siempre es JSON."""

    del fmt
    video = load_video_meta(store)
    segments = load_segments(store)
    courts = load_courts(store)
    tracks = load_tracks(store)
    ball = load_ball_points(store)
    poses = load_poses(store)
    bounce_events: list[Bounce] = load_bounces(store) if store.stage_complete("bounces") else []
    metrics = any(metrics_allowed(court) for court in courts)
    samples = ball_samples(ball, courts, video.fps) if metrics else []
    speeds = speeds_for_report(
        metrics,
        samples,
        max_kmh=config.max_speed_kmh,
        max_gap_s=config.max_gap_s,
        bounce_count=len(bounce_events) if metrics else 0,
    )
    feet = player_points_m(tracks, courts) if metrics else []
    ball_xy = [(sample[1], sample[2]) for sample in samples] if metrics else []
    bounce_summary = summarize_bounces(bounce_events) if metrics else None
    zone_thresholds = tactical_thresholds(bounces_config or BouncesConfig())
    store.clear_stage("report")
    stage = store.stage_dir("report")
    mini_path = stage / "mini_court.png"
    render_mini_court(
        mini_path,
        metrics_enabled=metrics,
        player_points_m=feet,
        ball_points_m=ball_xy,
    )
    heatmap_path: Path | None = None
    if metrics:
        heatmap_path = stage / "heatmap.png"
        render_heatmap(heatmap_path, feet + ball_xy)
    bounce_map_path = stage / "bounce_map.png"
    render_bounce_map(
        bounce_map_path,
        metrics_enabled=metrics,
        bounces=bounce_events if metrics else [],
        summary=bounce_summary or summarize_bounces([]),
        thresholds=zone_thresholds,
    )
    counts: dict[str, int] = {}
    for segment in segments:
        counts[segment.kind] = counts.get(segment.kind, 0) + 1
    payload = build_report_payload(
        run_id=store.run_id,
        video=video,
        shot_counts=counts,
        courts=courts,
        tracks=tracks,
        ball=ball,
        pose_count=len(poses),
        speeds_kmh=speeds,
        mini_court=str(mini_path),
        heatmap=str(heatmap_path) if heatmap_path else None,
        bounces=bounce_summary,
        bounce_map=str(bounce_map_path),
    )
    store.write_json("report/report.json", payload)
    store.write_meta(
        "report",
        {
            "status": "complete",
            "format": "json",
            "metrics_enabled": metrics,
        },
    )
    LOGGER.info("report metrics_enabled=%s speeds=%s", metrics, speeds)
    return payload
