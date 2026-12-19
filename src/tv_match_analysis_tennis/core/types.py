"""Dataclasses congeladas que cruzan las etapas del pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Point2D:
    """Punto en píxeles o en metros, según el contexto del campo que lo contiene."""

    x: float
    y: float


@dataclass(frozen=True)
class VideoMeta:
    """Metadatos del video ya resuelto a un archivo local."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    source: str


@dataclass(frozen=True)
class Segment:
    """Tramo temporal con una clase de plano.

    ``accepted`` es verdadero solo para la cámara alta de la transmisión.
    """

    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    kind: str
    score: float
    accepted: bool


Homography = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


@dataclass(frozen=True)
class CourtModel:
    """Cancha de 14 puntos. Sin compuerta válida no hay homografía."""

    points: tuple[Point2D, ...]
    point_names: tuple[str, ...]
    homography: Homography | None
    valid: bool
    line_support: float
    frame_index: int

    def __post_init__(self) -> None:
        if len(self.points) not in (0, 14):
            raise ValueError("CourtModel points must be empty or contain 14 points")
        if len(self.point_names) != 14:
            raise ValueError("CourtModel requires the 14 canonical point names")
        if self.valid:
            if len(self.points) != 14 or self.homography is None:
                raise ValueError("A valid court requires 14 points and a homography")
            if any(len(row) != 3 for row in self.homography):
                raise ValueError("Homography must be 3x3")
        elif self.homography is not None:
            raise ValueError("An invalid court cannot store a homography")


@dataclass(frozen=True)
class Detection:
    """Caja en píxeles, origen arriba a la izquierda, formato xyxy."""

    frame_index: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Track:
    """Seguimiento de un objeto. ``side`` se asigna por la red, no por un id fijo."""

    track_id: int
    class_name: str
    side: str | None
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class Pose2D:
    """Pose 2D asociada a un track en un cuadro."""

    frame_index: int
    track_id: int
    keypoints: tuple[Point2D, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True)
class BallPoint:
    """Posición de la pelota. Si no es visible, las coordenadas quedan vacías."""

    frame_index: int
    x: float | None
    y: float | None
    confidence: float
    visible: bool


@dataclass(frozen=True)
class Bounce:
    """Pique publicado. Solo existe si la compuerta de cancha pasó en ese cuadro."""

    frame_index: int
    x_px: float
    y_px: float
    x_m: float
    y_m: float
    in_bounds: bool
    side: str
    lateral_margin_m: float
    baseline_margin_m: float
    min_line_margin_m: float
    depth_from_net_m: float
    distance_from_baseline_m: float
    zone: str
