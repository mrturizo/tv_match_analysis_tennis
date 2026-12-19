"""Cliente HTTP de Roboflow Inference. La clave y el modelo salen del entorno.

No usa el paquete ``inference-sdk``: ese paquete arrastra ``opencv-python``
(con GUI) y fija una versión vieja de supervision. El contrato es el mismo
endpoint alojado ``detect.roboflow.com``.
"""

import base64
from typing import cast

import cv2
import numpy as np
import requests
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import BallConfig, Settings
from tv_match_analysis_tennis.core.types import BallPoint
from tv_match_analysis_tennis.errors import PipelineError


class RoboflowBallDetector:
    """Llama al modelo indicado por ``ROBOFLOW_MODEL_ID``."""

    def __init__(self, settings: Settings, config: BallConfig) -> None:
        if not settings.roboflow_api_key or not settings.roboflow_model_id:
            raise PipelineError(
                "El backend roboflow necesita ROBOFLOW_API_KEY y ROBOFLOW_MODEL_ID en el entorno."
            )
        if not settings.roboflow_api_url.startswith("https://"):
            raise PipelineError("ROBOFLOW_API_URL tiene que ser https.")
        self._api_key = settings.roboflow_api_key
        self._model_id = settings.roboflow_model_id
        self._api_url = settings.roboflow_api_url.rstrip("/")
        self._confidence = config.confidence
        self._timeout_s = config.timeout_s

    def detect(self, frame_bgr: NDArray[np.uint8], frame_index: int) -> tuple[BallPoint, ...]:
        ok, encoded = cv2.imencode(".jpg", frame_bgr)
        if not ok:
            raise PipelineError("No se pudo codificar el cuadro para Roboflow.")
        try:
            response = requests.post(
                f"{self._api_url}/{self._model_id}",
                params={"api_key": self._api_key, "confidence": self._confidence},
                data=base64.b64encode(encoded.tobytes()),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self._timeout_s,
            )
            response.raise_for_status()
            raw = cast(object, response.json())
        except requests.RequestException as exc:
            raise PipelineError(
                "Falló la llamada a Roboflow Inference. Revisa la clave y el id del modelo."
            ) from exc
        return (_best_prediction(raw, frame_index),)


def _best_prediction(payload: object, frame_index: int) -> BallPoint:
    predictions: list[dict[str, object]] = []
    if isinstance(payload, dict):
        raw = payload.get("predictions")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    predictions.append(item)
    if not predictions:
        return BallPoint(frame_index, None, None, 0.0, False)
    best = max(predictions, key=lambda item: float(item.get("confidence", 0.0)))
    center_x = float(best["x"])
    center_y = float(best["y"])
    return BallPoint(
        frame_index=frame_index,
        x=center_x,
        y=center_y,
        confidence=float(best.get("confidence", 0.0)),
        visible=True,
    )


def roboflow_factory(config: BallConfig, settings: Settings) -> RoboflowBallDetector:
    """Construye el cliente. La clave no se registra en logs ni en el run."""

    return RoboflowBallDetector(settings, config)
