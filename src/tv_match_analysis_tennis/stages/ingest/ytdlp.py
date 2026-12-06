"""Descarga opcional con yt-dlp. Un archivo local siempre tiene prioridad.

YouTube suele bloquear los servidores. Por eso un path existente no se trata
como URL, aunque alguien pase un nombre que parezca un enlace.
"""

from pathlib import Path

from tv_match_analysis_tennis.errors import IngestError

try:
    import yt_dlp
except ImportError:
    yt_dlp = None


def _looks_like_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def resolve_input(source: str, download_dir: Path, *, allow_youtube: bool) -> tuple[Path, str]:
    """Devuelve el archivo a analizar y el origen (``file`` o ``youtube``)."""

    candidate = Path(source)
    if candidate.is_file():
        return candidate, "file"
    if not _looks_like_url(source):
        raise IngestError(
            f"No existe el archivo de entrada: {source}. "
            "Pasa un video local; la descarga desde YouTube suele estar bloqueada."
        )
    if not allow_youtube:
        raise IngestError("La configuración no permite descargar enlaces. Pasa un archivo local.")
    return _download(source, download_dir), "youtube"


def _download(url: str, download_dir: Path) -> Path:
    if yt_dlp is None:
        raise IngestError(
            "yt-dlp no está instalado. Instala el extra youtube "
            "(uv sync --extra youtube) o pasa un archivo local."
        )
    download_dir.mkdir(parents=True, exist_ok=True)
    output = download_dir / "source.%(ext)s"
    options: dict[str, object] = {
        "outtmpl": str(output),
        "format": "bv*[height<=720]+ba/b[height<=720]/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
            downloaded = Path(downloader.prepare_filename(info))
    except Exception as exc:
        raise IngestError(
            "No se pudo descargar el enlace. YouTube suele bloquear servidores; "
            "pasa un archivo local."
        ) from exc
    mp4 = downloaded.with_suffix(".mp4")
    if mp4.is_file():
        return mp4
    if downloaded.is_file():
        return downloaded
    matches = sorted(download_dir.glob("source.*"))
    if not matches:
        raise IngestError("yt-dlp terminó sin dejar un archivo de video.")
    return matches[0]
