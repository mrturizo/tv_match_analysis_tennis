"""Backend opcional de RF-DETR (Apache-2.0). No descarga pesos por su cuenta.

Solo acepta Nano/Small/Medium/Large. Un checkpoint local entra por
``ball.weights_path`` o por ``RFDETR_CHECKPOINT``. No se usa ``rfdetr[plus]``
ni una clave de Roboflow embebida.

Un fine-tune de una sola clase (``tennis-ball``) guarda la cabeza con
``num_classes=1``. ``RFDETR.from_checkpoint`` reconstruye esa cabeza, la
resolución entrenada y los nombres de clase. El constructor
``RFDETRNano(pretrain_weights=...)`` queda como respaldo: el cargador de
pesos alinea ``num_classes`` si no se fijó a mano.
"""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import BallConfig
from tv_match_analysis_tennis.core.types import BallPoint
from tv_match_analysis_tennis.errors import PipelineError

_SIZE_TO_CLASS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
_CLASS_TO_SIZE = {name: size for size, name in _SIZE_TO_CLASS.items()}
_PML_SIZES = frozenset({"atto", "femto", "pico", "xl", "xlarge", "2xl", "2xlarge"})
_PML_CLASS_MARKERS = ("atto", "femto", "pico", "xlarge", "2xl", "plus")
_BALL_CLASS_NAMES = frozenset(
    {
        "tennis-ball",
        "tennis ball",
        "tennis_ball",
        "tennisball",
        "ball",
        "pelota",
    }
)


def _model_class(model_size: str) -> Any:
    size = model_size.strip().lower()
    if size in _PML_SIZES:
        raise PipelineError(
            "Las tallas RF-DETR Atto/Femto/Pico/XL/2XL usan PML. Usa nano, small, medium o large."
        )
    class_name = _SIZE_TO_CLASS.get(size)
    if class_name is None:
        raise PipelineError(f"Talla RF-DETR no soportada: {model_size}")
    try:
        import rfdetr
    except ImportError as exc:
        raise PipelineError(
            "RF-DETR no está instalado. Instálalo después de torch, "
            "desde el paquete Apache-2.0 rfdetr. No uses Ultralytics."
        ) from exc
    model_cls = getattr(rfdetr, class_name, None)
    if model_cls is None:
        raise PipelineError(f"El paquete rfdetr no expone {class_name}.")
    return model_cls


def _normalize_class_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", "-").replace("-", " ").split())


def is_tennis_ball_class(name: str) -> bool:
    """True si el nombre de clase corresponde a la pelota de tenis."""

    normalized = _normalize_class_name(name)
    compact = normalized.replace(" ", "")
    aliases = {_normalize_class_name(alias) for alias in _BALL_CLASS_NAMES}
    compact_aliases = {alias.replace(" ", "") for alias in aliases}
    return normalized in aliases or compact in compact_aliases


def ball_class_indexes(class_names: list[str] | tuple[str, ...] | None) -> tuple[int, ...] | None:
    """Índices de la pelota en un modelo de 1 clase o con nombre de pelota.

    ``None`` significa que no hay nombres útiles y hay que aceptar cualquier
    detección, como en un checkpoint antiguo sin metadatos de clase.
    """

    if not class_names:
        return None
    matched = tuple(
        index for index, name in enumerate(class_names) if is_tennis_ball_class(str(name))
    )
    if matched:
        return matched
    if len(class_names) == 1:
        return (0,)
    return None


def _reject_pml_model(model: Any) -> None:
    class_name = type(model).__name__.lower()
    if any(marker in class_name for marker in _PML_CLASS_MARKERS):
        raise PipelineError(
            "El checkpoint corresponde a una talla RF-DETR con licencia PML. "
            "Usa Nano, Small, Medium o Large."
        )


def _load_finetuned_ball_model(checkpoint: Path, model_size: str) -> Any:
    """Carga un checkpoint de ``model.train`` o un ``.pth`` de la misma talla."""

    expected = _SIZE_TO_CLASS.get(model_size.strip().lower())
    if expected is None:
        raise PipelineError(f"Talla RF-DETR no soportada: {model_size}")
    try:
        import rfdetr
    except ImportError as exc:
        raise PipelineError(
            "RF-DETR no está instalado. Instálalo después de torch, "
            "desde el paquete Apache-2.0 rfdetr. No uses Ultralytics."
        ) from exc

    from_checkpoint = getattr(getattr(rfdetr, "RFDETR", None), "from_checkpoint", None)
    if callable(from_checkpoint):
        try:
            model = from_checkpoint(str(checkpoint))
        except Exception:
            model = None
        else:
            _reject_pml_model(model)
            loaded_size = _CLASS_TO_SIZE.get(type(model).__name__)
            if loaded_size is None:
                raise PipelineError(
                    f"El checkpoint cargó {type(model).__name__}, que no es una talla Apache-2.0."
                )
            if loaded_size != model_size.strip().lower():
                raise PipelineError(
                    f"ball.model_size={model_size} no coincide con el checkpoint ({loaded_size})."
                )
            return model

    model_cls = _model_class(model_size)
    # No pasar num_classes: si se fija, el cargador no realinea la cabeza de 1 clase.
    return model_cls(pretrain_weights=str(checkpoint))


def _detection_class_name(model: Any, detections: Any, index: int) -> str:
    data = getattr(detections, "data", None)
    if isinstance(data, dict):
        names = data.get("class_name")
        if names is not None and index < len(names):
            return str(names[index])
    class_id = None
    raw_ids = getattr(detections, "class_id", None)
    if raw_ids is not None and index < len(raw_ids):
        class_id = int(raw_ids[index])
    names = getattr(model, "class_names", None)
    if class_id is not None and isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    if class_id is None:
        return ""
    return str(class_id)


def _best_ball_index(model: Any, detections: Any) -> int | None:
    if detections is None or len(detections) == 0 or detections.confidence is None:
        return None
    names = getattr(model, "class_names", None)
    named = list(names) if isinstance(names, (list, tuple)) else None
    allowed = ball_class_indexes(named)
    best_index: int | None = None
    best_score = -1.0
    for index in range(len(detections)):
        score = float(detections.confidence[index])
        class_name = _detection_class_name(model, detections, index)
        raw_ids = getattr(detections, "class_id", None)
        class_id = int(raw_ids[index]) if raw_ids is not None and index < len(raw_ids) else None
        if allowed is not None:
            if class_id is not None and class_id not in allowed:
                continue
            if class_id is None and class_name and not is_tennis_ball_class(class_name):
                continue
        elif (named is not None and len(named) > 1) or (
            class_name and not class_name.isdigit() and not is_tennis_ball_class(class_name)
        ):
            continue
        if score > best_score:
            best_score = score
            best_index = index
    return best_index


class RFDetrBallDetector:
    """Inferencia local. Exige un checkpoint de pelota con licencia compatible."""

    def __init__(self, checkpoint: Path, config: BallConfig) -> None:
        if not checkpoint.is_file():
            raise PipelineError(f"No existe el checkpoint de RF-DETR: {checkpoint}")
        self._threshold = config.confidence
        self._model = _load_finetuned_ball_model(checkpoint, config.model_size)

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        rgb = frame_bgr[:, :, ::-1]
        detections = self._model.predict(rgb, threshold=self._threshold)
        index = _best_ball_index(self._model, detections)
        if index is None:
            return (BallPoint(frame_index, None, None, 0.0, False),)
        box = detections.xyxy[index]
        center_x = float((box[0] + box[2]) / 2.0)
        center_y = float((box[1] + box[3]) / 2.0)
        return (
            BallPoint(
                frame_index=frame_index,
                x=center_x,
                y=center_y,
                confidence=float(detections.confidence[index]),
                visible=True,
            ),
        )
