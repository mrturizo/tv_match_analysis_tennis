# Modelos y pesos

Este archivo es la ficha de licencia de cada modelo y de cada peso que el pipeline puede tocar. El código del repositorio es Apache-2.0. Un componente entra solo si su código y sus pesos son compatibles con esa licencia (Apache-2.0, MIT, BSD, Unlicense u otra permisiva equivalente).

Nada de esto se descarga solo al instalar el paquete. Los pesos, si hacen falta, los pone quien corre la corrida en `/cache` o en la ruta de entorno, y tienen que cumplir la misma regla. CI y `tvma smoke` usan backends `placeholder` / `synthetic` y no bajan checkpoints.

## Auditoría (2026-12-19)

El espacio personal de Roboflow de Martín está vacío (0 modelos). En Roboflow Universe y Hugging Face, los detectores públicos de pelota y de cancha de 14 puntos revisados no pasan la regla: YOLO/Ultralytics (AGPL), RF-DETR-2XL (PML), o espejos sin licencia de TrackNet / abdullahtarek / yastrebksv.

| Recurso | Licencia verificada | Decisión |
| --- | --- | --- |
| Dataset `viren-dhanwani/tennis-ball-detection` | **CC BY 4.0**, 578 imágenes | Fuente principal del notebook de entrenamiento. Hay que atribuir. El pipeline no lo descarga solo. |
| `tennis-rally-detection/tennis-ball-detection-e5vmz` | **CC BY 4.0**. El modelo v24 es RF-DETR Small (Apache-2.0), mAP 0.40. | v24 es usable si se exporta el checkpoint Apache. **v22 y v23 son PML: rechazados.** |
| `rfdetr` + `RFDETRNano` / `Small` / `Medium` / `Large` | Código y pesos COCO Apache-2.0 | Permitidos. **No** instalar `rfdetr[plus]`. |
| RF-DETR Atto / Femto / Pico / XL / 2XL | PML 1.0 | Prohibidos. |
| `PekingU/rtdetr_r18vd`, `ustc-community/dfine-nano-coco`, torchvision | Apache-2.0 / BSD | Permitidos como alternativa. El backend de personas por defecto de producción es RF-DETR Nano. |
| Farin (2004), ajuste del modelo de cancha | Visión clásica, sin pesos | Backend `farin`. |
| Ultralytics, YOLOv8, YOLO11, CourtSide `.pt` | AGPL-3.0 | Prohibidos, también como dependencia transitiva. |
| TrackNet, abdullahtarek/tennis_analysis, yastrebksv/TennisCourtDetector | Sin licencia clara o pesos de solo investigación | Rechazados. No se copian código ni pesos. |

## Lo que sí se usa

| Pieza | Código | Pesos | Notas |
| --- | --- | --- | --- |
| Cancha Farin (`farin`) | Este repo, Apache-2.0. OpenCV, Apache-2.0. | No usa pesos. | Extrae líneas finas (Farin 2004), Hough, ajuste combinatorio a la plantilla ITF de 14 puntos, refinamiento y suavizado temporal. Ignora logos gruesos, marcadores y vallas. |
| Cancha placeholder (`placeholder` / `synthetic` / `opencv_lines`) | Este repo, Apache-2.0. | No usa pesos. | Modo rápido de `tvma smoke` y de CI. |
| Compuerta de validez | Este repo, Apache-2.0. | No usa pesos. | Soporte de línea (`min_line_support`), error de reproyección, vano mínimo y cuadrilátero convexo. Si falla, no hay homografía. |
| PySceneDetect (`scenedetect`) | BSD-3-Clause. | No usa pesos. | Solo corta escenas. |
| Personas RF-DETR (`players.detector: rfdetr`) | Paquete `rfdetr`, Apache-2.0. Extra opcional, después de torch. | Pesos COCO de `RFDETRNano` (u otra talla Apache). | Filtra `person` y la zona de cancha. ByteTrack sigue en supervision 0.29 (MIT). |
| Personas torchvision (`torchvision`) | torchvision, BSD. | SSDLite COCO, BSD. | Alternativa en CPU si ya hay torch. |
| Personas placeholder | Este repo, Apache-2.0. | No usa pesos. | Blobs oscuros para smoke y CI. |
| ByteTrack vía `supervision` 0.29 | supervision es MIT. | No usa pesos. | El lado sale de la homografía, no del id. |
| Pelota `motion` | Este repo, Apache-2.0. | No usa pesos. | Backend de TV por defecto: diferencia de 3 cuadros, fondo estático, blob amarillo/verde dentro de la cancha y Kalman. |
| Pelota placeholder | Este repo, Apache-2.0. | No usa pesos. | Blob amarillo del clip sintético. |
| RF-DETR pelota (`ball.backend: rfdetr`) | `rfdetr`, Apache-2.0. | Checkpoint local en `ball.weights_path` o `RFDETR_CHECKPOINT`. | Un fine-tune CC BY 4.0 de 1 clase (`tennis-ball`) sobre Nano/Small se carga con `RFDETR.from_checkpoint`. No hay `ROBOFLOW_API_KEY` en el YAML. |
| Piques heurísticos (`bounces`) | Este repo, Apache-2.0. | No usa pesos. | Solo publica si la compuerta de cancha pasó. |
| Roboflow Inference (HTTP) | Cliente de este repo, Apache-2.0. | Los del modelo de `ROBOFLOW_MODEL_ID`, con licencia compatible. | La clave va solo en `ROBOFLOW_API_KEY`. |
| MediaPipe Pose / RTMPose | Apache-2.0. Extra `pose`. | Modelos Apache-2.0 aportados por quien corre. | Opcional. |
| Torch | BSD-3 / licencia de PyTorch. | No se versionan checkpoints. | Fuera del lock. |

## Cómo enchufar un checkpoint de pelota

1. Entrenar un RF-DETR Nano o Small (Apache-2.0) con el notebook [`notebooks/train_rfdetr_tennis_ball.ipynb`](notebooks/train_rfdetr_tennis_ball.ipynb) sobre un dataset CC BY 4.0: Viren Dhanwani (principal) y, si se quiere, `tennis-ball-detection-e5vmz` v24.
2. Guardar `rfdetr_nano_tennis_ball.pth` (o la variante Small) fuera de git. El notebook copia `checkpoint_best_total.pth` / `checkpoint_best_ema.pth` a ese nombre.
3. En `configs/default.yaml`:

```yaml
ball:
  backend: rfdetr
  model_size: nano
  weights_path: /path/to/rfdetr_nano_tennis_ball.pth
  confidence: 0.30
```

4. Instalar torch y `rfdetr` (sin `[plus]`). El backend reconstruye un fine-tune de 1 clase; no hace falta remapear a las 90 clases COCO.

### Notebook de entrenamiento (Colab, T4 gratuita)

El cuaderno instala `rfdetr==1.13.2` con el extra `train` (Apache-2.0), baja el COCO con `ROBOFLOW_API_KEY` leída de secretos de Colab, entorno o `getpass`, o acepta un zip local. No instala `rfdetr[plus]`, no usa Ultralytics y no escribe la clave en el archivo.

- Tras el merge a `main`: [abrir en Colab](https://colab.research.google.com/github/mrturizo/tv_match_analysis_tennis/blob/main/notebooks/train_rfdetr_tennis_ball.ipynb)
- Para probar esta rama ahora: [Colab en `cursor/license-clean-model-upgrades-1af7`](https://colab.research.google.com/github/mrturizo/tv_match_analysis_tennis/blob/cursor/license-clean-model-upgrades-1af7/notebooks/train_rfdetr_tennis_ball.ipynb)

El enlace de `main` solo funciona cuando el notebook ya está en esa rama.

## Lo que no entra

| Pieza | Por qué no |
| --- | --- |
| Ultralytics, YOLOv8, YOLO11 | AGPL-3.0. CI falla si aparecen. |
| `rfdetr[plus]`, RF-DETR Atto/Femto/Pico/XL/2XL | PML 1.0. |
| CourtSide (`.pt` de YOLOv11n) | El archivo de pesos arrastra AGPL. |
| Pesos de TennisCourtDetector / yastrebksv / cancha de Harsh | Sin licencia clara o solo investigación. |
| TrackNet y sus pesos | Licencia poco clara. |
| abdullahtarek/tennis_analysis | Repo sin licencia; el camino usa YOLO. |
| RF-DETR-2XL y espejos no licenciados en Hugging Face | PML o sin licencia. |

## Comprobación

`scripts/check_licenses.py` lee `pip-licenses` y termina con código 1 si alguna distribución declara GPL, AGPL o PML (no LGPL) o si el nombre está prohibido (`ultralytics`, `rfdetr_plus`, …). El workflow `ci` lo corre en cada pull request.
