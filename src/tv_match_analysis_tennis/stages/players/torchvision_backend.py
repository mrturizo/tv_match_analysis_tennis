"""Detector de personas con torchvision (BSD). Pesos COCO, sin Ultralytics.

Alternativa a RF-DETR cuando ya hay torch/torchvision y se prefiere SSDLite
en CPU. No descarga nada hasta construir el backend.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.accel import preferred_device
from tv_match_analysis_tennis.config import PlayersConfig
from tv_match_analysis_tennis.core.types import Detection
from tv_match_analysis_tennis.errors import PipelineError

# COCO de torchvision: 0 es fondo y 1 es person.
_PERSON_CLASS = 1


class TorchvisionPersonDetector:
    """SSDLite MobileNet V3, pesos COCO con licencia BSD de torchvision."""

    def __init__(self, config: PlayersConfig) -> None:
        try:
            import torch
            from torchvision.models.detection import (
                SSDLite320_MobileNet_V3_Large_Weights,
                ssdlite320_mobilenet_v3_large,
            )
        except ImportError as exc:
            raise PipelineError(
                "El backend torchvision necesita torch y torchvision. "
                "Instálalos aparte; no uses Ultralytics."
            ) from exc
        self._torch = torch
        self._threshold = config.confidence
        self._device = preferred_device()
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        model = ssdlite320_mobilenet_v3_large(weights=weights)
        model.eval()
        model.to(self._device)
        self._model = model

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[Detection, ...]:
        torch = self._torch
        rgb = frame_bgr[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        tensor = tensor.to(self._device)
        with torch.inference_mode():
            raw: Any = self._model([tensor])[0]
        boxes = raw["boxes"].detach().cpu().numpy()
        labels = raw["labels"].detach().cpu().numpy()
        scores = raw["scores"].detach().cpu().numpy()
        found: list[Detection] = []
        for box, label, score in zip(boxes, labels, scores, strict=True):
            if int(label) != _PERSON_CLASS or float(score) < self._threshold:
                continue
            found.append(
                Detection(
                    frame_index=frame_index,
                    class_name="person",
                    confidence=float(score),
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )
        return tuple(found)


def torchvision_person_factory(config: PlayersConfig) -> TorchvisionPersonDetector:
    """Fábrica del backend ``torchvision``."""

    return TorchvisionPersonDetector(config)
