"""Escritura parquet opcional. pyarrow es Apache-2.0 y no entra en la instalación base."""

from pathlib import Path

from tv_match_analysis_tennis.core.artifacts import to_jsonable

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None


def write_parquet(path: Path, records: list[object]) -> None:
    """Escribe registros serializables. Falla con un mensaje claro si falta pyarrow."""

    if pa is None or pq is None:
        raise RuntimeError("Parquet requires the optional parquet extra: uv sync --extra parquet")
    rows = to_jsonable(records)
    if not isinstance(rows, list):
        raise TypeError("records did not serialize to a list")
    if not rows:
        table = pa.table({"rows": pa.array([], type=pa.int32())})
    else:
        table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
