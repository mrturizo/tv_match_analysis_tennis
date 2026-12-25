"""Configuración de una corrida (YAML) y del entorno (``.env``)."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from tv_match_analysis_tennis.errors import ConfigError


class IngestConfig(BaseModel):
    """Entrada por archivo local o, si el extra está instalado, por enlace."""

    model_config = ConfigDict(extra="forbid")

    allow_youtube: bool = True


class ShotsConfig(BaseModel):
    """Umbrales de la heurística de planos. No son un modelo entrenado."""

    model_config = ConfigDict(extra="forbid")

    scene_threshold: float = 27.0
    cut_max_s: float = 0.4
    court_color_min: float = 0.25
    line_ratio_min: float = 0.003
    closeup_center_max: float = 0.5
    closeup_color_max: float = 0.18


class CourtConfig(BaseModel):
    """Detector de 14 puntos y compuerta de validez.

    ``farin`` ajusta el modelo ITF. ``placeholder``, ``synthetic`` y
    ``opencv_lines`` son el modo rápido de pruebas y de ``tvma smoke``.
    """

    model_config = ConfigDict(extra="forbid")

    detector: str = "farin"
    gate_threshold: float = 0.55
    min_line_support: float = 0.55
    sample_radius: int = 3
    min_span_px: float = 40.0
    sample_every: int = 1
    tau_w: int = 8
    tau_l: float = 128.0
    tau_d: float = 20.0
    max_line_width: int = 12
    max_reprojection_px: float = 12.0
    temporal_smooth: float = 0.65

    @model_validator(mode="after")
    def _court_thresholds(self) -> Self:
        if self.tau_w < 1:
            raise ValueError("tau_w must be at least 1")
        if self.max_line_width < 1:
            raise ValueError("max_line_width must be at least 1")
        if self.min_line_support < 0.0 or self.min_line_support > 1.0:
            raise ValueError("min_line_support must be between 0 and 1")
        if self.temporal_smooth < 0.0 or self.temporal_smooth > 1.0:
            raise ValueError("temporal_smooth must be between 0 and 1")
        return self


class PlayersConfig(BaseModel):
    """Detector y tracker. El lado se decide con la homografía, no con ids fijos."""

    model_config = ConfigDict(extra="forbid")

    detector: str = "placeholder"
    tracker: str = "bytetrack"
    model_size: str = "nano"
    confidence: float = 0.4
    court_margin_m: float = 2.5

    @model_validator(mode="after")
    def _apache_person_model(self) -> Self:
        size = self.model_size.strip().lower()
        if size in {"atto", "femto", "pico", "xl", "xlarge", "2xl", "2xlarge"}:
            raise ValueError(
                "RF-DETR Atto/Femto/Pico/XL/2XL usan PML; solo Nano/Small/Medium/Large"
            )
        object.__setattr__(self, "model_size", size)
        return self


_PML_SIZES = frozenset({"atto", "femto", "pico", "xl", "xlarge", "2xl", "2xlarge", "xxl"})
_APACHE_RFDETR_SIZES = frozenset({"nano", "small", "medium", "large"})


class BallConfig(BaseModel):
    """``motion``, ``placeholder``, ``roboflow`` o ``rfdetr``.

    ``backend`` es un alias de ``detector``. ``weights_path`` apunta a un
    checkpoint local Apache-2.0; no se descarga nada solo.
    """

    model_config = ConfigDict(extra="forbid")

    detector: str = "motion"
    backend: str | None = None
    confidence: float = 0.4
    timeout_s: float = 20.0
    weights_path: Path | None = None
    model_size: str = "nano"

    @model_validator(mode="after")
    def _resolve_backend(self) -> Self:
        if self.backend:
            object.__setattr__(self, "detector", self.backend)
        size = self.model_size.strip().lower()
        if size in _PML_SIZES:
            raise ValueError(
                "RF-DETR Atto/Femto/Pico/XL/2XL usan PML; solo Nano/Small/Medium/Large"
            )
        if self.detector == "rfdetr" and size not in _APACHE_RFDETR_SIZES:
            raise ValueError("model_size tiene que ser nano, small, medium o large")
        object.__setattr__(self, "model_size", size)
        return self


class PoseConfig(BaseModel):
    """Pose opcional. El backend real exige el extra ``pose``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    backend: str = "placeholder"


class BouncesConfig(BaseModel):
    """Heurísticas de piques, margen y profundidad. No son un modelo entrenado.

    ``safe_margin_m`` es el margen mínimo a cualquier línea de sencillos para
    considerar el pique seguro. ``deep_min_depth_m`` marca profundidad a partir
    de la línea de saque. ``short_max_depth_m`` separa los piques cortos.
    """

    model_config = ConfigDict(extra="forbid")

    detector: str = "heuristic"
    smooth_window: int = 1
    min_separation_frames: int = 4
    min_prominence_px: float = 4.0
    safe_margin_m: float = 0.75
    deep_min_depth_m: float = 6.40
    short_max_depth_m: float = 4.0

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> Self:
        if self.smooth_window < 1:
            raise ValueError("smooth_window must be at least 1")
        if self.min_separation_frames < 1:
            raise ValueError("min_separation_frames must be at least 1")
        if self.min_prominence_px < 0:
            raise ValueError("min_prominence_px must be >= 0")
        if self.safe_margin_m < 0:
            raise ValueError("safe_margin_m must be >= 0")
        if self.short_max_depth_m >= self.deep_min_depth_m:
            raise ValueError("short_max_depth_m must be < deep_min_depth_m")
        return self


class ReportConfig(BaseModel):
    """Límites del reporte. Las velocidades solo salen si la compuerta pasó."""

    model_config = ConfigDict(extra="forbid")

    max_speed_kmh: float = 250.0
    max_gap_s: float = 0.5


class RunConfig(BaseModel):
    """Configuración resuelta de una corrida. Se guarda en el directorio del run."""

    model_config = ConfigDict(extra="forbid")

    runs_dir: Path = Path("runs")
    artifact_format: Literal["jsonl", "parquet"] = "jsonl"
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    shots: ShotsConfig = Field(default_factory=ShotsConfig)
    court: CourtConfig = Field(default_factory=CourtConfig)
    players: PlayersConfig = Field(default_factory=PlayersConfig)
    ball: BallConfig = Field(default_factory=BallConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    bounces: BouncesConfig = Field(default_factory=BouncesConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)


class Settings(BaseSettings):
    """Secretos y rutas que vienen del entorno, nunca del YAML versionado."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    roboflow_api_key: str | None = None
    roboflow_model_id: str | None = None
    roboflow_api_url: str = "https://detect.roboflow.com"
    tvma_runs_dir: Path | None = None
    rtmpose_onnx: Path | None = None
    mediapipe_pose_model: Path | None = None


def load_settings() -> Settings:
    """Lee el entorno y, si existe, el archivo ``.env``."""

    return Settings()


def load_run_config(path: Path, settings: Settings | None = None) -> RunConfig:
    """Carga el YAML de la corrida y deja que el entorno pise el directorio de runs."""

    if not path.is_file():
        raise ConfigError(f"No existe la configuración: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw: object = {} if loaded is None else loaded
    if not isinstance(raw, dict):
        raise ConfigError("La raíz del YAML tiene que ser un mapa")
    try:
        config = RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
    active = settings if settings is not None else load_settings()
    if active.tvma_runs_dir is not None:
        config = config.model_copy(update={"runs_dir": active.tvma_runs_dir})
    return config


def resolved_payload(config: RunConfig, settings: Settings) -> dict[str, object]:
    """Configuración que se archiva. La clave de Roboflow no se escribe."""

    payload: dict[str, object] = config.model_dump(mode="json")
    payload["env"] = {
        "roboflow_api_key": "set" if settings.roboflow_api_key else "missing",
        "roboflow_model_id": settings.roboflow_model_id,
        "roboflow_api_url": settings.roboflow_api_url,
        "rtmpose_onnx": str(settings.rtmpose_onnx) if settings.rtmpose_onnx else None,
        "mediapipe_pose_model": (
            str(settings.mediapipe_pose_model) if settings.mediapipe_pose_model else None
        ),
    }
    return payload
