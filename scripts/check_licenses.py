"""Falla si alguna distribución instalada es GPL, AGPL, PML o está prohibida.

Usa ``pip-licenses`` como fuente. LGPL no falla: el criterio del proyecto es
GPL, AGPL y PML, en particular Ultralytics y ``rfdetr[plus]``.
"""

import json
import subprocess
import sys
from pathlib import Path

from tv_match_analysis_tennis.license_policy import (
    BANNED_DISTRIBUTIONS,
    is_banned_distribution,
    is_forbidden_license,
    license_headline,
)


def _installed_packages() -> list[dict[str, str]]:
    completed = subprocess.run(
        [sys.executable, "-m", "piplicenses", "--format=json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode or 1)
    payload = json.loads(completed.stdout)
    if not isinstance(payload, list):
        raise SystemExit("pip-licenses no devolvió una lista")
    rows: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "name": str(item.get("Name", "")),
                "version": str(item.get("Version", "")),
                "license": str(item.get("License", "")),
            }
        )
    return rows


def _pyproject_text() -> str:
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    return path.read_text(encoding="utf-8").lower()


def main() -> int:
    """Devuelve 0 si el entorno cumple la regla y 1 si no."""

    failures: list[str] = []
    project = _pyproject_text()
    packages = _installed_packages()
    for banned in sorted(BANNED_DISTRIBUTIONS):
        if banned in project:
            failures.append(f"pyproject.toml menciona el paquete prohibido {banned}")
    for row in packages:
        if is_banned_distribution(row["name"]):
            failures.append(f"{row['name']} {row['version']} está prohibido")
        if is_forbidden_license(row["license"]):
            headline = license_headline(row["license"])
            failures.append(
                f"{row['name']} {row['version']} tiene licencia no permitida: {headline}"
            )
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1
    print(f"licencias: ok ({len(packages)} distribuciones)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
