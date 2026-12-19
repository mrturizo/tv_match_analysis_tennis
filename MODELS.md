# Modelos y pesos

Este archivo es la ficha de licencia de cada modelo y de cada peso que el pipeline puede tocar. El código del repositorio es Apache-2.0. Un componente entra solo si su código y sus pesos son compatibles con esa licencia (Apache-2.0, MIT, BSD, Unlicense u otra permisiva equivalente).

Nada de esto se descarga solo al instalar el paquete. Los pesos, si hacen falta, los pone quien corre la corrida en `/cache` o en la ruta de entorno, y tienen que cumplir la misma regla.

## Lo que sí se usa

| Pieza | Código | Pesos | Notas |
| --- | --- | --- | --- |
| Detector de cancha por líneas (`opencv_lines`) | Este repo, Apache-2.0. OpenCV, Apache-2.0. | No usa pesos. | Placeholder. Busca líneas blancas y propone 14 puntos. La homografía solo se publica si pasa `gate.py`. |
| Compuerta de validez | Este repo, Apache-2.0. | No usa pesos. | Lógica pura: fracción de muestras que caen sobre píxeles de línea. |
| PySceneDetect (`scenedetect`) | BSD-3-Clause. | No usa pesos. | Solo corta escenas. La clase del plano (cámara alta, corte, repetición, primer plano) es una heurística propia. |
| ByteTrack vía `supervision` 0.29 | supervision es MIT. La 0.30 eliminó los trackers. | No usa pesos. | El lado del jugador sale de la homografía, no del id del track. No se usa el paquete `trackers` porque arrastra `opencv-python`. |
| Pelota placeholder | Este repo, Apache-2.0. | No usa pesos. | Busca un blob amarillo. Sirve para el clip sintético. |
| Piques heurísticos (`bounces`) | Este repo, Apache-2.0. | No usa pesos. | Inflexión vertical de la trayectoria 2D. Solo publica si la compuerta de cancha pasó. Márgenes y zonas son umbrales de `configs/default.yaml`. |
| Roboflow Inference (HTTP) | Cliente de este repo, Apache-2.0, contra `detect.roboflow.com`. | Los del modelo indicado por `ROBOFLOW_MODEL_ID`. Tienen que ser compatibles; este repo no los redistribuye. | La clave va en `ROBOFLOW_API_KEY`. No se escribe en el run. |
| RF-DETR | Paquete `rfdetr`, Apache-2.0. No es dependencia del lock: se instala después de torch. | Solo un checkpoint local en `RFDETR_CHECKPOINT`, con licencia compatible. El módulo no descarga pesos de COCO ni de otro sitio. | Si el paquete no está, el backend lo dice y se detiene. |
| MediaPipe Pose | Apache-2.0. Extra `pose`. | El modelo embebido de `solutions.pose` es Apache-2.0. Si la rueda solo trae la API de tasks, hace falta `MEDIAPIPE_POSE_MODEL` apuntando a un `.task` Apache-2.0. No se descarga aquí. | Opcional. La pose viene apagada en `configs/default.yaml`. |
| RTMPose / rtmlib | rtmlib y MMPose, Apache-2.0. ONNX Runtime, MIT. Extra `pose`. | `RTMPOSE_ONNX` tiene que ser un ONNX de RTMPose publicado con Apache-2.0 (OpenMMLab). No se descarga al construir el backend. | Opcional. El dispositivo es `cpu` o `cuda` según `torch.cuda.is_available()`. |
| Torch | BSD-3 / licencia de PyTorch. | No se versionan checkpoints de torch. | Fuera del lock. Índice CPU o cu12x, argumento `TORCH_INDEX`. |

`av` (PyAV, BSD-3-Clause) puede entrar como dependencia de supervision. No es un modelo.

## Lo que no entra

| Pieza | Por qué no |
| --- | --- |
| Ultralytics, YOLOv8, YOLO11 | AGPL-3.0. Prohibidos también como dependencia transitiva. CI falla si aparecen. |
| CourtSide (`.pt` de YOLOv11n) | El archivo de pesos arrastra AGPL aunque la ficha de Hugging Face diga otra cosa. |
| Pesos de TennisCourtDetector / cancha de Harsh | Solo para investigación. Hay que reentrenar con una licencia clara. La compuerta se reimplementó aquí; no se copió ese código. |
| TrackNet y sus pesos | Licencia de los pesos poco clara. No se venden con el repo. |
| Repos de pipeline sin licencia, o con Apache en el código pero Ultralytics en el camino | No se copia su código ni su fórmula de km/h. La velocidad de este repo es distancia en metros partida por el tiempo, y se omite si pasa de 250 km/h o si la compuerta no pasó. |
| Dataset de pelota de Viren Dhanwani (Roboflow Universe) | La ficha pública no deja la licencia cerrada. No se entrena nada con ese dataset hasta confirmarla. |

## Comprobación

`scripts/check_licenses.py` lee la salida JSON de `pip-licenses` y termina con código 1 si alguna distribución instalada declara GPL o AGPL (no LGPL) o si el nombre es `ultralytics` u otra variante prohibida. El workflow `ci` lo corre en cada pull request.
