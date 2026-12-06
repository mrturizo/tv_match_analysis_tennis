"""Artefactos de una corrida en ``runs/<run_id>/<etapa>/``.

Cada etapa escribe ``meta.json`` y registros en JSONL. El formato parquet es
opcional y vive fuera de este módulo para no exigir pyarrow en el núcleo.
"""

import importlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import cast


def to_jsonable(value: object) -> object:
    """Convierte dataclasses, rutas y contenedores a tipos que JSON entiende."""

    if is_dataclass(value) and not isinstance(value, type):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        mapped: dict[str, object] = {}
        for key, item in value.items():
            mapped[str(key)] = to_jsonable(item)
        return mapped
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not serializable")


def _as_object(payload: object, path: Path) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    result: dict[str, object] = {}
    for key, value in payload.items():
        if not isinstance(key, str):
            raise ValueError(f"expected string keys in {path}")
        result[key] = value
    return result


class ArtifactStore:
    """Directorio de una corrida. Las etapas completas tienen ``status=complete``."""

    def __init__(self, runs_dir: Path, run_id: str) -> None:
        if not run_id or "/" in run_id or run_id in {".", ".."}:
            raise ValueError(f"invalid run id: {run_id!r}")
        self.runs_dir = runs_dir
        self.run_id = run_id
        self.root = runs_dir / run_id

    def stage_dir(self, stage: str) -> Path:
        path = self.root / stage
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_json(self, relative: str, payload: object) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def read_json(self, relative: str) -> dict[str, object]:
        path = self.root / relative
        raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
        return _as_object(raw, path)

    def write_records(
        self,
        stage: str,
        stem: str,
        records: Iterable[object],
        *,
        fmt: str,
    ) -> Path:
        materialized = list(records)
        if fmt == "jsonl":
            return self._write_jsonl(stage, f"{stem}.jsonl", materialized)
        if fmt == "parquet":
            return self._write_parquet(stage, f"{stem}.parquet", materialized)
        raise ValueError(f"unsupported artifact format: {fmt}")

    def read_jsonl(self, stage: str, filename: str) -> list[dict[str, object]]:
        path = self.root / stage / filename
        rows: list[dict[str, object]] = []
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            raw = cast(object, json.loads(line))
            try:
                rows.append(_as_object(raw, path))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number} is not an object") from exc
        return rows

    def write_meta(self, stage: str, payload: Mapping[str, object]) -> Path:
        body = dict(payload)
        body["stage"] = stage
        return self.write_json(f"{stage}/meta.json", body)

    def stage_complete(self, stage: str) -> bool:
        path = self.root / stage / "meta.json"
        if not path.is_file():
            return False
        meta = self.read_json(f"{stage}/meta.json")
        return meta.get("status") == "complete"

    def clear_stage(self, stage: str) -> None:
        path = self.root / stage
        if not path.exists():
            return
        for child in path.iterdir():
            if child.is_file():
                child.unlink()

    def _write_jsonl(self, stage: str, filename: str, records: list[object]) -> Path:
        path = self.stage_dir(stage) / filename
        lines = [
            json.dumps(to_jsonable(record), ensure_ascii=False, separators=(",", ":"))
            for record in records
        ]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return path

    def _write_parquet(self, stage: str, filename: str, records: list[object]) -> Path:
        try:
            module = importlib.import_module("tv_match_analysis_tennis.parquet_store")
        except ImportError as exc:
            raise RuntimeError(
                "Parquet requires the optional parquet extra: uv sync --extra parquet"
            ) from exc
        writer = getattr(module, "write_parquet", None)
        if not callable(writer):
            raise RuntimeError("parquet store does not expose write_parquet")
        path = self.stage_dir(stage) / filename
        writer(path, records)
        return path
