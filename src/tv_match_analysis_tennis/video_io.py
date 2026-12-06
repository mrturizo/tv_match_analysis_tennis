"""Lectura de cuadros con OpenCV. El video no se copia al run."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.errors import IngestError

Frame = NDArray[np.uint8]


def read_frames(path: Path, indices: set[int]) -> dict[int, Frame]:
    """Lee de una pasada solo los índices pedidos."""

    if not indices:
        return {}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise IngestError(f"No se pudo abrir el video: {path}")
    wanted = set(indices)
    found: dict[int, Frame] = {}
    index = 0
    try:
        while wanted:
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                found[index] = frame
                wanted.remove(index)
            index += 1
    finally:
        capture.release()
    return found


def probe_video(path: Path) -> tuple[int, int, float, int]:
    """Devuelve ancho, alto, fps y cantidad de cuadros."""

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise IngestError(f"No se pudo abrir el video: {path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            frame_count = 0
            while True:
                ok, _frame = capture.read()
                if not ok:
                    break
                frame_count += 1
    finally:
        capture.release()
    if width <= 0 or height <= 0 or frame_count <= 0:
        raise IngestError(f"El video no tiene cuadros legibles: {path}")
    if fps <= 0:
        fps = 25.0
    return width, height, fps, frame_count
