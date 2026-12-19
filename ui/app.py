"""Tablero mínimo. Requiere el extra ``ui`` (Gradio, Apache-2.0)."""

import json
from pathlib import Path

from tv_match_analysis_tennis.config import load_run_config, load_settings
from tv_match_analysis_tennis.pipeline import run_pipeline

try:
    import gradio as gr
except ImportError:
    gr = None


def analyze(
    video_path: str | None,
    config_path: str,
) -> tuple[str, str | None, str | None, str | None]:
    """Corre el pipeline sobre un archivo local y devuelve el reporte y los PNG."""

    if not video_path:
        return "Falta el video.", None, None, None
    settings = load_settings()
    config = load_run_config(Path(config_path), settings)
    root = run_pipeline(config, settings, video_path)
    report_path = root / "report" / "report.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts", {})
    mini = artifacts.get("mini_court") if isinstance(artifacts, dict) else None
    heatmap = artifacts.get("heatmap") if isinstance(artifacts, dict) else None
    bounce_map = artifacts.get("bounce_map") if isinstance(artifacts, dict) else None
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return (
        text,
        mini if isinstance(mini, str) else None,
        heatmap if isinstance(heatmap, str) else None,
        bounce_map if isinstance(bounce_map, str) else None,
    )


def main() -> None:
    """Abre el tablero en localhost. No publica el servicio."""

    if gr is None:
        raise SystemExit("Falta Gradio. Instálalo con: uv sync --extra ui")
    demo = gr.Interface(
        fn=analyze,
        inputs=[
            gr.Video(label="Video local", sources=["upload"]),
            gr.Textbox(value="configs/default.yaml", label="Configuración YAML"),
        ],
        outputs=[
            gr.Code(language="json", label="Reporte"),
            gr.Image(label="Mini-cancha"),
            gr.Image(label="Mapa de calor"),
            gr.Image(label="Mapa de piques"),
        ],
        title="Análisis de partidos de tenis (TV)",
        description=(
            "Solo se miden los planos de cámara alta. "
            "Si la cancha no pasa la compuerta, no hay velocidades, mapa ni piques."
        ),
    )
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
