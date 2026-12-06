"""Logs a stdout. El proceso no abre archivos de log propios."""

import logging
import sys


def configure_logging() -> None:
    """Configura el logger raíz una vez por proceso."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
        force=True,
    )
