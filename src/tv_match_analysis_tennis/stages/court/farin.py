"""Ajuste del modelo de cancha de Farin (2004) para tomas de televisión.

Algoritmo clásico de visión, sin pesos: extrae píxeles blancos de línea fina,
saca rectas con Hough, las cruza con la plantilla ITF de 14 puntos y se queda
con la homografía cuyo modelo proyectado cae sobre la pintura. Los logos
gruesos, marcadores y bandas no pasan el filtro de línea fina.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from numpy.typing import NDArray

from tv_match_analysis_tennis.config import CourtConfig
from tv_match_analysis_tennis.core.geometry import (
    COURT_SEGMENTS,
    HALF_DOUBLES_M,
    HALF_LENGTH_M,
    HALF_SINGLES_M,
    SERVICE_LINE_FROM_NET_M,
    world_points_array,
)
from tv_match_analysis_tennis.core.homography import estimate_homography, project_points
from tv_match_analysis_tennis.core.types import Point2D
from tv_match_analysis_tennis.stages.court.gate import court_geometry_ok

Mask = NDArray[np.uint8]
FloatArray = NDArray[np.float64]
Gray = NDArray[np.float32]

# Líneas horizontales del modelo (y constante) y verticales (x constante).
_MODEL_H: tuple[float, ...] = (
    -HALF_LENGTH_M,
    -SERVICE_LINE_FROM_NET_M,
    SERVICE_LINE_FROM_NET_M,
    HALF_LENGTH_M,
)
_MODEL_V: tuple[float, ...] = (
    -HALF_DOUBLES_M,
    -HALF_SINGLES_M,
    0.0,
    HALF_SINGLES_M,
    HALF_DOUBLES_M,
)


@dataclass(frozen=True)
class ImageLine:
    """Recta en forma normal: ``nx * x + ny * y = d``, con ``nx, ny`` unitario."""

    nx: float
    ny: float
    d: float
    length: float


def _shift_gray(gray: Gray, dx: int, dy: int) -> Gray:
    """Desplaza la luminancia. Fuera de cuadro se rellena con el borde."""

    height, width = gray.shape
    out = np.empty_like(gray)
    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx)
    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    out[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = gray[
        src_y0:src_y1, src_x0:src_x1
    ]
    if dy > 0:
        out[:dy, :] = gray[0:1, :]
    elif dy < 0:
        out[dy:, :] = gray[-1:, :]
    if dx > 0:
        out[:, :dx] = out[:, dx : dx + 1]
    elif dx < 0:
        out[:, dx:] = out[:, dx - 1 : dx]
    return out


def farin_line_mask(
    frame_bgr: NDArray[np.uint8],
    *,
    tau_w: int = 8,
    tau_l: float = 128.0,
    tau_d: float = 20.0,
    max_line_width: int = 12,
    use_structure: bool = True,
) -> Mask:
    """Píxeles de línea según Farin: brillo, contraste direccional y línea fina.

    Un píxel entra si ``g >= tau_l`` y a distancia ``tau_w`` a izquierda/derecha
    o arriba/abajo el entorno es más oscuro en más de ``tau_d``. El tensor de
    estructura exige una dirección dominante (``lambda1 > 4 lambda2``) y el
    filtro de grosor tira componentes más anchos que ``max_line_width``.
    """

    gray_u8 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32)
    tau = max(int(tau_w), 1)
    left = _shift_gray(gray, -tau, 0)
    right = _shift_gray(gray, tau, 0)
    up = _shift_gray(gray, 0, -tau)
    down = _shift_gray(gray, 0, tau)
    bright = gray >= float(tau_l)
    vertical = bright & ((gray - left) > tau_d) & ((gray - right) > tau_d)
    horizontal = bright & ((gray - up) > tau_d) & ((gray - down) > tau_d)
    mask = vertical | horizontal
    if use_structure:
        mask &= _line_structure_mask(gray)
    cleaned = _reject_thick_components(mask.astype(np.uint8) * 255, max_line_width)
    return _reject_dense_clutter(cleaned, gray_u8)


def _line_structure_mask(gray: Gray) -> NDArray[np.bool_]:
    """True donde el entorno tiene una dirección de gradiente dominante."""

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.boxFilter(gx * gx, ddepth=-1, ksize=(5, 5), normalize=True)
    gyy = cv2.boxFilter(gy * gy, ddepth=-1, ksize=(5, 5), normalize=True)
    gxy = cv2.boxFilter(gx * gy, ddepth=-1, ksize=(5, 5), normalize=True)
    trace = gxx + gyy
    delta = np.sqrt(np.maximum((gxx - gyy) ** 2 + 4.0 * gxy * gxy, 0.0))
    lambda1 = 0.5 * (trace + delta)
    lambda2 = 0.5 * (trace - delta)
    # En una línea recta un autovalor es grande y el otro chico. En un logo
    # relleno o en textura 2D los dos son parecidos.
    return lambda1 > 4.0 * np.maximum(lambda2, 1e-3)


def _reject_dense_clutter(mask: Mask, gray_u8: NDArray[np.uint8]) -> Mask:
    """Tira zonas de texto o logo denso. Una línea de cancha es localmente rala."""

    if not np.any(mask):
        return mask
    binary = (mask > 0).astype(np.float32)
    density = cv2.boxFilter(binary, ddepth=-1, ksize=(21, 21), normalize=True)
    edges = cv2.Canny(gray_u8, 80, 160)
    clutter = cv2.boxFilter(
        (edges > 0).astype(np.float32),
        ddepth=-1,
        ksize=(21, 21),
        normalize=True,
    )
    cleaned = mask.copy()
    # Un cruce de líneas de cancha es denso pero poco texturizado. El texto de
    # una valla combina muchos píxeles blancos con muchos bordes cortos.
    cleaned[(density > 0.40) | ((clutter > 0.16) & (density > 0.12))] = 0
    return cleaned


def _reject_thick_components(mask: Mask, max_line_width: int) -> Mask:
    """Elimina manchas cuyo grosor local supera el de una línea de cancha."""

    if max_line_width <= 0 or not np.any(mask):
        return mask
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    thick = distance > (float(max_line_width) / 2.0)
    if not np.any(thick):
        return mask
    # Un logo grueso tiene un núcleo lejos del borde. Se dilata ese núcleo y
    # se borra toda la componente, no solo el centro.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max_line_width + 2, max_line_width + 2),
    )
    banned = cv2.dilate(thick.astype(np.uint8) * 255, kernel)
    cleaned = mask.copy()
    cleaned[banned > 0] = 0
    return cleaned


def _segment_to_line(x1: float, y1: float, x2: float, y2: float) -> ImageLine | None:
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return None
    nx = -dy / length
    ny = dx / length
    d = nx * x1 + ny * y1
    if d < 0.0:
        nx, ny, d = -nx, -ny, -d
    return ImageLine(nx, ny, d, length)


def _line_angle_deg(line: ImageLine) -> float:
    return float(np.degrees(np.arctan2(line.ny, line.nx)))


def _is_horizontal(line: ImageLine) -> bool:
    angle = abs(_line_angle_deg(line))
    return 55.0 < angle < 125.0


def _refine_line(line: ImageLine, ys: NDArray[np.int32], xs: NDArray[np.int32]) -> ImageLine:
    """Ajusta la recta a los píxeles de línea cercanos, por mínimos cuadrados."""

    if xs.size < 8:
        return line
    dist = np.abs(line.nx * xs.astype(np.float64) + line.ny * ys.astype(np.float64) - line.d)
    close = dist < 6.0
    if int(np.count_nonzero(close)) < 8:
        return line
    pts = np.column_stack((xs[close].astype(np.float64), ys[close].astype(np.float64)))
    fitted = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = (float(np.asarray(value).reshape(-1)[0]) for value in fitted)
    direction = np.array([vx, vy], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return line
    direction /= norm
    nx = -float(direction[1])
    ny = float(direction[0])
    d = nx * x0 + ny * y0
    if d < 0.0:
        nx, ny, d = -nx, -ny, -d
    return ImageLine(nx, ny, d, line.length)


def extract_court_lines(
    mask: Mask, *, max_lines: int = 8
) -> tuple[list[ImageLine], list[ImageLine]]:
    """Hough probabilístico, fusión de colineales y separación horizontal/vertical."""

    height, width = mask.shape[:2]
    min_length = max(28, int(0.08 * min(width, height)))
    segments = cv2.HoughLinesP(
        mask,
        rho=1,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=min_length,
        maxLineGap=12,
    )
    raw: list[ImageLine] = []
    if segments is not None:
        flat = np.asarray(segments).reshape(-1, 4)
        for x1, y1, x2, y2 in flat:
            line = _segment_to_line(float(x1), float(y1), float(x2), float(y2))
            if line is not None:
                raw.append(line)
    raw.sort(key=lambda item: item.length, reverse=True)
    merged: list[ImageLine] = []
    cosine = float(np.cos(np.deg2rad(6.0)))
    for line in raw:
        duplicate = False
        for kept in merged:
            aligned = abs(kept.nx * line.nx + kept.ny * line.ny) >= cosine
            if aligned and abs(kept.d - line.d) < 10.0:
                duplicate = True
                break
        if not duplicate:
            merged.append(line)
    ys, xs = np.nonzero(mask)
    refined = [_refine_line(line, ys, xs) for line in merged]
    min_horizontal = 0.12 * float(width)
    min_vertical = 0.10 * float(height)
    horizontal = [
        line for line in refined if _is_horizontal(line) and line.length >= min_horizontal
    ]
    vertical = [
        line for line in refined if (not _is_horizontal(line)) and line.length >= min_vertical
    ]
    horizontal.sort(key=_horizontal_key)
    vertical.sort(key=_vertical_key)
    return horizontal[:max_lines], vertical[:max_lines]


def _horizontal_key(line: ImageLine) -> float:
    if abs(line.ny) < 1e-6:
        return 0.0
    return line.d / line.ny


def _vertical_key(line: ImageLine) -> float:
    if abs(line.nx) < 1e-6:
        return 0.0
    return line.d / line.nx


def _intersect(first: ImageLine, second: ImageLine) -> tuple[float, float] | None:
    det = first.nx * second.ny - first.ny * second.nx
    if abs(det) < 1e-8:
        return None
    x = (first.d * second.ny - first.ny * second.d) / det
    y = (first.nx * second.d - first.d * second.nx) / det
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return float(x), float(y)


def _sample_support(points: FloatArray, dilated: Mask) -> float:
    """Fracción de muestras del modelo proyectado que caen sobre la pintura."""

    height, width = dilated.shape[:2]
    support = 0
    total = 0
    for start, end in COURT_SEGMENTS:
        p0 = points[start]
        p1 = points[end]
        length = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        count = max(int(length // 4), 1)
        ts = np.linspace(0.0, 1.0, count + 1)
        xs = np.rint(p0[0] + (p1[0] - p0[0]) * ts).astype(np.int32)
        ys = np.rint(p0[1] + (p1[1] - p0[1]) * ts).astype(np.int32)
        inside = (xs >= 0) & (ys >= 0) & (xs < width) & (ys < height)
        if not np.any(inside):
            continue
        total += int(np.count_nonzero(inside))
        support += int(np.count_nonzero(dilated[ys[inside], xs[inside]]))
    if total == 0:
        return 0.0
    return float(support) / float(total)


def _quad_is_plausible(points: FloatArray, width: int, height: int) -> bool:
    outer = points[[0, 1, 3, 2]]
    if not np.isfinite(outer).all():
        return False
    span_x = float(outer[:, 0].max() - outer[:, 0].min())
    span_y = float(outer[:, 1].max() - outer[:, 1].min())
    if span_x > 3.0 * width or span_y > 3.0 * height:
        return False
    contour = outer.astype(np.float32).reshape(-1, 1, 2)
    if not bool(cv2.isContourConvex(contour)):
        return False
    labeled = tuple(Point2D(float(x), float(y)) for x, y in points)
    return court_geometry_ok(labeled, width, height)


def _fit_from_lines(
    horizontal: list[ImageLine],
    vertical: list[ImageLine],
    dilated: Mask,
) -> tuple[FloatArray, float] | None:
    """Búsqueda combinatoria Farin: 2 horizontales + 2 verticales, ida y vuelta."""

    if len(horizontal) < 2 or len(vertical) < 2:
        return None
    height, width = dilated.shape[:2]
    world = world_points_array()
    best_score = 0.0
    best_h: FloatArray | None = None
    image_pairs_h = list(combinations(range(len(horizontal)), 2))
    image_pairs_v = list(combinations(range(len(vertical)), 2))
    model_pairs_h = list(combinations(range(len(_MODEL_H)), 2))
    model_pairs_v = list(combinations(range(len(_MODEL_V)), 2))
    for hi, hk in image_pairs_h:
        for vm, vn in image_pairs_v:
            image_pts: list[tuple[float, float]] = []
            failed = False
            for ih in (horizontal[hi], horizontal[hk]):
                for iv in (vertical[vm], vertical[vn]):
                    hit = _intersect(ih, iv)
                    if hit is None:
                        failed = True
                        break
                    image_pts.append(hit)
                if failed:
                    break
            if failed:
                continue
            image_arr = np.asarray(image_pts, dtype=np.float64)
            for mh_i, mh_k in model_pairs_h:
                for mv_m, mv_n in model_pairs_v:
                    ys = (_MODEL_H[mh_i], _MODEL_H[mh_k])
                    xs = (_MODEL_V[mv_m], _MODEL_V[mv_n])
                    world_pts = np.array(
                        [
                            [xs[0], ys[0]],
                            [xs[1], ys[0]],
                            [xs[0], ys[1]],
                            [xs[1], ys[1]],
                        ],
                        dtype=np.float64,
                    )
                    try:
                        homography = estimate_homography(world_pts, image_arr)
                        projected = project_points(homography, world)
                    except ValueError:
                        continue
                    if not _quad_is_plausible(projected, width, height):
                        continue
                    score = _sample_support(projected, dilated)
                    if score > best_score:
                        best_score = score
                        best_h = homography
                        if best_score >= 0.98:
                            return best_h, best_score
    if best_h is None:
        return None
    return best_h, best_score


def _better_homography(
    original: FloatArray,
    candidate: FloatArray,
    dilated: Mask,
) -> FloatArray:
    """Se queda con el refinamiento solo si no empeora el soporte del modelo."""

    try:
        base = project_points(original, world_points_array())
        trial = project_points(candidate, world_points_array())
    except ValueError:
        return original
    if _sample_support(trial, dilated) + 1e-6 < _sample_support(base, dilated):
        return original
    shift = float(np.mean(np.hypot(trial[:, 0] - base[:, 0], trial[:, 1] - base[:, 1])))
    if shift > 8.0:
        return original
    return candidate


def _refine_homography(
    homography: FloatArray,
    mask: Mask,
    *,
    radius: float = 8.0,
) -> FloatArray:
    """Reestima H con píxeles de línea emparejados al modelo proyectado."""

    world = world_points_array()
    try:
        projected = project_points(homography, world)
    except ValueError:
        return homography
    ys, xs = np.nonzero(mask)
    if xs.size < 16:
        return homography
    pixels = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    src: list[list[float]] = []
    dst: list[list[float]] = []
    for start, end in COURT_SEGMENTS:
        p0 = projected[start]
        p1 = projected[end]
        w0 = world[start]
        w1 = world[end]
        segment = p1 - p0
        length = float(np.hypot(segment[0], segment[1]))
        if length < 1.0:
            continue
        direction = segment / length
        rel = pixels - p0
        along = rel @ direction
        closest = p0 + np.outer(np.clip(along, 0.0, length), direction)
        delta = pixels - closest
        dist = np.hypot(delta[:, 0], delta[:, 1])
        chosen = np.nonzero((along >= -2.0) & (along <= length + 2.0) & (dist <= radius))[0]
        if chosen.size == 0:
            continue
        step = max(int(chosen.size // 40), 1)
        for index in chosen[::step]:
            t = float(np.clip(along[index] / length, 0.0, 1.0))
            world_pt = w0 + (w1 - w0) * t
            src.append([float(pixels[index, 0]), float(pixels[index, 1])])
            dst.append([float(world_pt[0]), float(world_pt[1])])
    if len(src) < 8:
        return homography
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    refined, _inliers = cv2.findHomography(
        src_arr, dst_arr, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if refined is None:
        try:
            return estimate_homography(src_arr, dst_arr)
        except ValueError:
            return homography
    image_from_world = np.linalg.inv(np.asarray(refined, dtype=np.float64))
    scale = float(image_from_world[2, 2])
    if abs(scale) < 1e-12:
        return homography
    return image_from_world / scale


class FarinCourtDetector:
    """Detector de 14 puntos por ajuste del modelo ITF (Farin 2004)."""

    def __init__(self, config: CourtConfig) -> None:
        self._config = config
        self._prev_homography: FloatArray | None = None
        self._prev_points: tuple[Point2D, ...] | None = None
        self._last_mask: Mask | None = None

    def line_mask(self, frame_bgr: NDArray[np.uint8]) -> Mask:
        """Máscara de líneas finas del último cuadro, o la recalcula."""

        mask = farin_line_mask(
            frame_bgr,
            tau_w=self._config.tau_w,
            tau_l=self._config.tau_l,
            tau_d=self._config.tau_d,
            max_line_width=self._config.max_line_width,
        )
        self._last_mask = mask
        return mask

    def detect(self, frame_bgr: NDArray[np.uint8]) -> tuple[Point2D, ...] | None:
        mask = self.line_mask(frame_bgr)
        if int(np.count_nonzero(mask)) < 80:
            self._prev_homography = None
            self._prev_points = None
            return None
        dilated = cv2.dilate(mask, np.ones((5, 5), dtype=np.uint8))
        tracked = self._track(mask, dilated)
        if tracked is not None:
            return tracked
        horizontal, vertical = extract_court_lines(mask)
        fitted = _fit_from_lines(horizontal, vertical, dilated)
        if fitted is None:
            self._prev_homography = None
            self._prev_points = None
            return None
        homography, score = fitted
        if score < self._config.min_line_support:
            self._prev_homography = None
            self._prev_points = None
            return None
        refined = _refine_homography(homography, mask)
        chosen = _better_homography(homography, refined, dilated)
        return self._publish(chosen, dilated)

    def _track(self, mask: Mask, dilated: Mask) -> tuple[Point2D, ...] | None:
        if self._prev_homography is None:
            return None
        refined = _refine_homography(self._prev_homography, mask, radius=10.0)
        chosen = _better_homography(self._prev_homography, refined, dilated)
        published = self._publish(chosen, dilated, update_state=False)
        if published is None:
            return None
        try:
            projected = project_points(chosen, world_points_array())
        except ValueError:
            return None
        if _sample_support(projected, dilated) < self._config.min_line_support:
            return None
        self._prev_homography = chosen
        self._prev_points = published
        return published

    def _publish(
        self,
        homography: FloatArray,
        dilated: Mask,
        *,
        update_state: bool = True,
    ) -> tuple[Point2D, ...] | None:
        try:
            projected = project_points(homography, world_points_array())
        except ValueError:
            return None
        height, width = dilated.shape[:2]
        if not _quad_is_plausible(projected, width, height):
            return None
        points = tuple(Point2D(float(x), float(y)) for x, y in projected)
        alpha = min(max(self._config.temporal_smooth, 0.0), 1.0)
        if self._prev_points is not None and alpha < 1.0:
            blended: list[Point2D] = []
            for current, previous in zip(points, self._prev_points, strict=True):
                blended.append(
                    Point2D(
                        alpha * current.x + (1.0 - alpha) * previous.x,
                        alpha * current.y + (1.0 - alpha) * previous.y,
                    )
                )
            points = tuple(blended)
            try:
                image_pts = np.array([[p.x, p.y] for p in points], dtype=np.float64)
                inverse = estimate_homography(image_pts, world_points_array())
                homography = np.linalg.inv(inverse)
            except (ValueError, np.linalg.LinAlgError):
                pass
        if update_state:
            self._prev_homography = np.asarray(homography, dtype=np.float64)
            self._prev_points = points
        return points


def farin_factory(config: CourtConfig) -> FarinCourtDetector:
    """Fábrica registrada con el nombre ``farin``."""

    return FarinCourtDetector(config)
