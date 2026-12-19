"""Detector de personas con RF-DETR Nano/Small/Medium/Large (Apache-2.0).

No usa ``rfdetr[plus]`` ni las tallas Atto/Femto/Pico/XL/2XL (PML). Los pesos
COCO de esas cuatro tallas Apache-2.0 los baja el paquete la primera vez que
se construye el modelo; CI y ``tvma smoke`` usan el placeholder y no llegan aquí.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import PlayersConfig
from tv_match_analysis_tennis.core.types import Detection
from tv_match_analysis_tennis.errors import PipelineError

_SIZE_TO_CLASS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
_PML_SIZES = frozenset({"atto", "femto", "pico", "xl", "xlarge", "2xl", "2xlarge"})


def _load_rfdetr_class(model_size: str) -> Any:
    size = model_size.strip().lower()
    if size in _PML_SIZES:
        raise PipelineError(
            "Las tallas RF-DETR Atto/Femto/Pico/XL/2XL usan PML. "
            "Usa nano, small, medium o large (Apache-2.0)."
        )
    class_name = _SIZE_TO_CLASS.get(size)
    if class_name is None:
        raise PipelineError(f"Talla RF-DETR no soportada: {model_size}")
    try:
        import rfdetr
    except ImportError as exc:
        raise PipelineError(
            "RF-DETR no está instalado. Instala torch y después el paquete "
            "Apache-2.0 rfdetr. No uses rfdetr[plus] ni Ultralytics."
        ) from exc
    model_cls = getattr(rfdetr, class_name, None)
    if model_cls is None:
        raise PipelineError(f"El paquete rfdetr no expone {class_name}.")
    return model_cls


def _class_name(detections: Any, index: int) -> str:
    data = getattr(detections, "data", None)
    if isinstance(data, dict):
        names = data.get("class_name")
        if names is not None and index < len(names):
            return str(names[index]).lower()
    class_id = None
    raw_ids = getattr(detections, "class_id", None)
    if raw_ids is not None and index < len(raw_ids):
        class_id = int(raw_ids[index])
    # COCO: torchvision y varios DETR usan 1 para person; otros, 0.
    if class_id in {0, 1}:
        return "person"
    return ""


class RFDetrPersonDetector:
    """Filtra la clase ``person`` de un RF-DETR Apache-2.0 preentrenado en COCO."""

    def __init__(self, config: PlayersConfig) -> None:
        model_cls = _load_rfdetr_class(config.model_size)
        self._threshold = config.confidence
        self._model = model_cls()

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[Detection, ...]:
        rgb = frame_bgr[:, :, ::-1]
        detections = self._model.predict(rgb, threshold=self._threshold)
        if detections is None or len(detections) == 0:
            return ()
        found: list[Detection] = []
        for index in range(len(detections)):
            if _class_name(detections, index) != "person":
                continue
            box = detections.xyxy[index]
            score = 0.0
            if detections.confidence is not None:
                score = float(detections.confidence[index])
            found.append(
                Detection(
                    frame_index=frame_index,
                    class_name="person",
                    confidence=score,
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )
        return tuple(found)


def rfdetr_person_factory(config: PlayersConfig) -> RFDetrPersonDetector:
    """Fábrica del backend ``rfdetr``."""

    return RFDetrPersonDetector(config)
