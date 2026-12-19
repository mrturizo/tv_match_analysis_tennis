"""Orquesta las etapas, guarda la config resuelta y puede reanudar con ``--from``."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from tv_match_analysis_tennis.config import RunConfig, Settings, resolved_payload
from tv_match_analysis_tennis.core.artifacts import ArtifactStore
from tv_match_analysis_tennis.errors import ConfigError, StageError
from tv_match_analysis_tennis.stages.ball.run import run_ball
from tv_match_analysis_tennis.stages.bounces.run import run_bounces
from tv_match_analysis_tennis.stages.court.assemble import run_court
from tv_match_analysis_tennis.stages.ingest.file import run_ingest
from tv_match_analysis_tennis.stages.players.tracker import run_players
from tv_match_analysis_tennis.stages.pose.run import run_pose
from tv_match_analysis_tennis.stages.report.build import run_report
from tv_match_analysis_tennis.stages.shots.detect import run_shots

LOGGER = logging.getLogger("tvma.pipeline")

STAGE_ORDER: tuple[str, ...] = (
    "ingest",
    "shots",
    "court",
    "players",
    "ball",
    "pose",
    "bounces",
    "report",
)


def new_run_id() -> str:
    """Identificador de corrida, ordenable y sin datos del video."""

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid4().hex[:6]}"


@dataclass
class RunContext:
    """Lo que cada etapa necesita además de sus artefactos previos."""

    config: RunConfig
    settings: Settings
    store: ArtifactStore
    source: str


def _require_stage(name: str) -> None:
    if name not in STAGE_ORDER:
        known = ", ".join(STAGE_ORDER)
        raise ConfigError(f"Etapa desconocida: {name}. Etapas: {known}")


def _execute(stage: str, context: RunContext) -> None:
    fmt = context.config.artifact_format
    if stage == "ingest":
        run_ingest(context.store, context.config, context.settings, context.source)
        return
    if stage == "shots":
        run_shots(context.store, context.config.shots, fmt=fmt)
        return
    if stage == "court":
        run_court(context.store, context.config.court, fmt=fmt)
        return
    if stage == "players":
        run_players(context.store, context.config.players, fmt=fmt)
        return
    if stage == "ball":
        run_ball(context.store, context.config.ball, context.settings, fmt=fmt)
        return
    if stage == "pose":
        run_pose(context.store, context.config.pose, context.settings, fmt=fmt)
        return
    if stage == "bounces":
        run_bounces(context.store, context.config.bounces, fmt=fmt)
        return
    if stage == "report":
        run_report(
            context.store,
            context.config.report,
            fmt=fmt,
            bounces_config=context.config.bounces,
        )
        return
    raise ConfigError(f"Etapa desconocida: {stage}")


def run_pipeline(
    config: RunConfig,
    settings: Settings,
    source: str,
    *,
    from_stage: str | None = None,
    run_id: str | None = None,
) -> Path:
    """Corre el pipeline. Con ``from_stage`` rehace esa etapa y las siguientes."""

    if from_stage is not None:
        _require_stage(from_stage)
        if run_id is None:
            raise ConfigError("Reanudar con --from exige --run-id de una corrida existente.")
    active_id = run_id or new_run_id()
    store = ArtifactStore(config.runs_dir, active_id)
    store.root.mkdir(parents=True, exist_ok=True)
    if from_stage is not None and not store.root.is_dir():
        raise StageError(f"No existe la corrida {active_id}")
    store.write_json("config.resolved.json", resolved_payload(config, settings))
    context = RunContext(config=config, settings=settings, store=store, source=source)
    start = 0 if from_stage is None else STAGE_ORDER.index(from_stage)
    if from_stage is not None:
        for previous in STAGE_ORDER[:start]:
            if not store.stage_complete(previous):
                raise StageError(
                    f"No se puede reanudar desde {from_stage}: falta la etapa {previous}."
                )
    LOGGER.info("run_id=%s from=%s", active_id, from_stage or STAGE_ORDER[0])
    for stage in STAGE_ORDER[start:]:
        LOGGER.info("stage start %s", stage)
        _execute(stage, context)
        LOGGER.info("stage done %s", stage)
    LOGGER.info("run_id=%s dir=%s", active_id, store.root)
    return store.root


def run_stage(
    config: RunConfig,
    settings: Settings,
    source: str,
    stage: str,
    run_id: str,
) -> Path:
    """Ejecuta una sola etapa. Las anteriores tienen que estar completas."""

    _require_stage(stage)
    store = ArtifactStore(config.runs_dir, run_id)
    if not store.root.is_dir() and stage != "ingest":
        raise StageError(f"No existe la corrida {run_id}")
    store.root.mkdir(parents=True, exist_ok=True)
    index = STAGE_ORDER.index(stage)
    for previous in STAGE_ORDER[:index]:
        if not store.stage_complete(previous):
            raise StageError(f"La etapa {stage} necesita {previous} completa.")
    store.write_json("config.resolved.json", resolved_payload(config, settings))
    context = RunContext(config=config, settings=settings, store=store, source=source)
    LOGGER.info("stage only %s run_id=%s", stage, run_id)
    _execute(stage, context)
    return store.root
