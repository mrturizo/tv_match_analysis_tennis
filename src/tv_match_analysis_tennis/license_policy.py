"""Regla de licencias del proyecto: se rechaza GPL y AGPL, incluida la de Ultralytics.

LGPL no entra en ese rechazo. Las licencias duales que ofrecen GPL sí, porque
no podemos quedarnos con la opción copyleft por accidente.
"""

import re

BANNED_DISTRIBUTIONS = frozenset(
    {
        "ultralytics",
        "yolov5",
        "yolov8",
        "yolo11",
        "yolo-v8",
        "rfdetr-plus",
        "rfdetr_plus",
    }
)

_LGPL_TOKEN = re.compile(r"\blgpl[^\s,;/]*", re.IGNORECASE)
_LESSER_PHRASE = re.compile(
    r"gnu\s+lesser\s+general\s+public\s+license",
    re.IGNORECASE,
)
_AGPL = re.compile(r"\bagpl[^\s,;/]*|affero", re.IGNORECASE)
_GPL = re.compile(r"\bgpl[^\s,;/]*|general public license", re.IGNORECASE)
_PML = re.compile(r"\bpml\b|platform model license", re.IGNORECASE)


def license_headline(name: str) -> str:
    """Recorta el texto que pip-licenses pega cuando incluye el archivo LICENSE.

    matplotlib y scipy anexan avisos de terceros (FreeType dual FTL/GPL, runtime
    de GCC). Esos avisos no son la licencia de la distribución. Una expresión
    corta, como ``MIT OR GPL-3.0-only``, se conserva entera.
    """

    text = name.strip()
    if "\n" not in text and len(text) <= 240:
        return text
    return text[:600]


def is_forbidden_license(name: str) -> bool:
    """True si el texto de licencia es GPL, AGPL o PML y no es solo LGPL."""

    text = license_headline(name)
    if not text or text.upper() in {"UNKNOWN", "NONE", "NOASSERTION"}:
        return False
    stripped = _LGPL_TOKEN.sub(" ", text)
    stripped = _LESSER_PHRASE.sub(" ", stripped)
    if _AGPL.search(stripped):
        return True
    if _PML.search(stripped):
        return True
    return _GPL.search(stripped) is not None


def is_banned_distribution(name: str) -> bool:
    """True para paquetes que el proyecto no puede instalar."""

    return name.strip().lower() in BANNED_DISTRIBUTIONS
