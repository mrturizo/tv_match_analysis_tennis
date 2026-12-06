"""Backend opcional de RF-DETR (Apache-2.0). No descarga pesos por su cuenta.

Torch se instala aparte. El checkpoint lo aporta quien corre el pipeline y
tiene que tener una licencia compatible; este módulo no trae pesos de
investigación ni modelos AGPL.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.accel import preferred_device
from tv_match_analysis_tennis.config import BallConfig
from tv_match_analysis_tennis.core.types import BallPoint
from tv_match_analysis_tennis.errors import PipelineError

try:
    from rfdetr import RFDETRBase
except ImportError:
    RFDETRBase = None


class RFDetrBallDetector:
    """Inferencia local. Exige un checkpoint explícito en ``RFDETR_CHECKPOINT``."""

    def __init__(self, checkpoint: Path, config: BallConfig) -> None:
        if RFDETRBase is None:
            raise PipelineError(
                "RF-DETR no está instalado. Instálalo después de torch, "
                "desde el paquete Apache-2.0 rfdetr. No uses Ultralytics."
            )
        if not checkpoint.is_file():
            raise PipelineError(f"No existe el checkpoint de RF-DETR: {checkpoint}")
        self._device = preferred_device()
        self._threshold = config.confidence
        self._model = RFDETRBase(pretrain_weights=str(checkpoint))

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        detections = self._model.predict(frame_bgr, threshold=self._threshold)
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
