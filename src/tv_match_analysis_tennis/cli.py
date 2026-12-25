"""CLI ``tvma``: correr el pipeline, una etapa, el reporte o el diagnóstico."""

import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from tv_match_analysis_tennis import __version__
from tv_match_analysis_tennis.accel import cuda_available, torch_installed
from tv_match_analysis_tennis.config import load_run_config, load_settings
from tv_match_analysis_tennis.errors import ConfigError, PipelineError
from tv_match_analysis_tennis.logging_config import configure_logging
from tv_match_analysis_tennis.pipeline import STAGE_ORDER, run_pipeline, run_stage
from tv_match_analysis_tennis.smoke import run_smoke

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Análisis de partidos de tenis en video de televisión.",
)


def _guard(action: Callable[[], None]) -> None:
    try:
        action()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    except PipelineError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.callback()
def main_callback() -> None:
    """Prepara logs a stdout antes de cada comando."""

    configure_logging()


@app.command("run")
def run_cmd(
    config: Annotated[Path, typer.Option("--config", help="YAML de la corrida.")],
    input_path: Annotated[str, typer.Option("--input", help="Archivo local o enlace.")],
    from_stage: Annotated[
        str | None,
        typer.Option("--from", help="Reanuda desde esta etapa. Exige --run-id."),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Corrida existente, obligatoria con --from."),
    ] = None,
) -> None:
    """Corre el pipeline completo o lo reanuda desde una etapa."""

    def action() -> None:
        settings = load_settings()
        loaded = load_run_config(config, settings)
        root = run_pipeline(
            loaded,
            settings,
            input_path,
            from_stage=from_stage,
            run_id=run_id,
        )
        typer.echo(f"run_dir={root}")

    _guard(action)


@app.command("stage")
def stage_cmd(
    config: Annotated[Path, typer.Option("--config", help="YAML de la corrida.")],
    stage: Annotated[str, typer.Option("--stage", help="Etapa a ejecutar.")],
    run_id: Annotated[str, typer.Option("--run-id", help="Corrida sobre la que se escribe.")],
    input_path: Annotated[
        str,
        typer.Option("--input", help="Archivo o enlace. Hace falta para ingest."),
    ] = "",
) -> None:
    """Ejecuta una sola etapa si las anteriores ya están completas."""

    def action() -> None:
        settings = load_settings()
        loaded = load_run_config(config, settings)
        root = run_stage(loaded, settings, input_path, stage, run_id)
        typer.echo(f"run_dir={root}")

    _guard(action)


@app.command("report")
def report_cmd(
    run_id: Annotated[str, typer.Argument(help="Identificador de la corrida.")],
    runs_dir: Annotated[Path, typer.Option("--runs-dir", help="Directorio de corridas.")] = Path(
        "runs"
    ),
) -> None:
    """Imprime el reporte JSON de una corrida ya terminada."""

    path = runs_dir / run_id / "report" / "report.json"
    if not path.is_file():
        typer.echo(f"No hay reporte en {path}", err=True)
        raise typer.Exit(2)
    typer.echo(path.read_text(encoding="utf-8"), nl=False)


@app.command("doctor")
def doctor_cmd() -> None:
    """Comprueba el entorno. Sale con 1 si falta una dependencia obligatoria."""

    settings = load_settings()
    required = {
        "cv2": "opencv-python-headless",
        "numpy": "numpy",
        "pydantic": "pydantic",
        "scenedetect": "scenedetect",
        "supervision": "supervision",
    }
    failed = False
    for module_name, distribution in required.items():
        try:
            __import__(module_name)
        except ImportError:
            typer.echo(f"{distribution}: ausente")
            failed = True
        else:
            typer.echo(f"{distribution}: ok")
    ffmpeg = shutil.which("ffmpeg")
    typer.echo(f"ffmpeg: {ffmpeg or 'ausente (aviso)'}")
    _report_optional("yt_dlp", "yt-dlp")
    _report_optional("mediapipe", "mediapipe")
    _report_optional("gradio", "gradio")
    _report_optional("rfdetr", "rfdetr")
    _report_optional("torchvision", "torchvision")
    if torch_installed():
        typer.echo("torch: instalado")
        typer.echo(f"cuda: {'si' if cuda_available() else 'no'}")
    else:
        typer.echo("torch: no instalado")
        typer.echo("cuda: no")
    key_state = "presente" if settings.roboflow_api_key else "ausente"
    typer.echo(f"roboflow_api_key: {key_state}")
    typer.echo(f"roboflow_model_id: {settings.roboflow_model_id or 'ausente'}")
    runs_dir = settings.tvma_runs_dir or Path("runs")
    try:
        runs_dir.mkdir(parents=True, exist_ok=True)
        probe = runs_dir / ".doctor-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        typer.echo(f"runs_dir: no se puede escribir en {runs_dir} ({exc})")
        failed = True
    else:
        typer.echo(f"runs_dir: {runs_dir}")
    typer.echo(f"version: {__version__}")
    typer.echo("etapas: " + ",".join(STAGE_ORDER))
    if failed:
        typer.echo("resultado: incompleto")
        raise typer.Exit(1)
    typer.echo("resultado: listo")


@app.command("smoke")
def smoke_cmd() -> None:
    """Corre el clip sintético y comprueba la compuerta. Sale con 1 si falla."""

    try:
        summary = run_smoke()
    except (PipelineError, ConfigError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(summary, ensure_ascii=False))
    bounce_count = summary.get("bounce_count", 0)
    counted = bounce_count if isinstance(bounce_count, int) else 0
    if (
        not summary.get("court_accepted")
        or not summary.get("blank_rejected")
        or not summary.get("bounce_map_present")
        or counted < 1
    ):
        raise typer.Exit(1)


def _report_optional(module_name: str, label: str) -> None:
    try:
        __import__(module_name)
    except ImportError:
        typer.echo(f"{label}: ausente (opcional)")
    else:
        typer.echo(f"{label}: instalado")


def main() -> None:
    """Punto de entrada del script ``tvma`` y de ``python -m``."""

    try:
        app()
    except typer.Exit as exc:
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()
