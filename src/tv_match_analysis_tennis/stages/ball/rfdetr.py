"""Backend opcional de RF-DETR (Apache-2.0). No descarga pesos por su cuenta.

Solo acepta Nano/Small/Medium/Large. Un checkpoint local entra por
``ball.weights_path`` o por ``RFDETR_CHECKPOINT``. No se usa ``rfdetr[plus]``
ni una clave de Roboflow embebida.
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
_PML_SIZES = frozenset({"atto", "femto", "pico", "xl", "xlarge", "2xl", "2xlarge"})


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


class RFDetrBallDetector:
    """Inferencia local. Exige un checkpoint de pelota con licencia compatible."""

    def __init__(self, checkpoint: Path, config: BallConfig) -> None:
        if not checkpoint.is_file():
            raise PipelineError(f"No existe el checkpoint de RF-DETR: {checkpoint}")
        model_cls = _model_class(config.model_size)
        self._threshold = config.confidence
        self._model = model_cls(pretrain_weights=str(checkpoint))

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        rgb = frame_bgr[:, :, ::-1]
        detections = self._model.predict(rgb, threshold=self._threshold)
        if detections is None or len(detections) == 0 or detections.confidence is None:
            return (BallPoint(frame_index, None, None, 0.0, False),)
        index = int(np.argmax(detections.confidence))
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
