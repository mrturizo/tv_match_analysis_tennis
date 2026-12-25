# tv_match_analysis_tennis

Pipeline en Python para analizar videos de partidos de tenis profesionales grabados como una transmisión de televisión: cámara alta y cancha completa. El objetivo es quedarse con esos planos, estimar la cancha, seguir a los dos jugadores y a la pelota, detectar piques y armar un reporte. Las velocidades, la mini-cancha con posiciones, el mapa de calor y el mapa de piques solo se publican si la cancha pasa una compuerta de validez.

Sirve para estudiar el problema y para generar material. El pipeline de Python no es un producto para el celular. Hay una demo estática en `docs/` que corre en el navegador, sin backend. No forma parte de Tenis Vision: es un proyecto aparte, y solo reutiliza ideas (la compuerta, la separación de planos), nunca código ni pesos con una licencia incompatible.

## Arquitectura

```mermaid
flowchart LR
  entrada[Archivo o enlace] --> ingest
  ingest --> shots[Planos]
  shots --> court[Cancha y compuerta]
  court --> players[Jugadores]
  court --> ball[Pelota]
  players --> pose[Pose opcional]
  ball --> bounces[Piques y margen]
  court --> bounces
  pose --> report[Reporte]
  bounces --> report
  players --> report
  court --> report
```

Cada etapa escribe en `runs/<run_id>/<etapa>/` (JSONL o, con el extra `parquet`, Parquet) más un `meta.json`. La configuración ya resuelta queda en `config.resolved.json`. La clave de Roboflow no se guarda. Si una etapa ya está completa, `tvma run --from <etapa> --run-id <id>` la rehace y también las siguientes.

| Etapa | Qué hace ahora |
| --- | --- |
| `ingest` | Abre un archivo local. Con el extra `youtube`, intenta un enlace vía yt-dlp y, si el archivo existe, no lo trata como URL. |
| `shots` | PySceneDetect más una heurística de color y líneas. Solo pasan los planos de cámara alta. |
| `court` | Farin (2004): líneas finas, Hough y ajuste al modelo ITF de 14 puntos. `placeholder` / `synthetic` dejan el detector rápido de pruebas. La compuerta exige soporte, reproyección y un cuadrilátero convexo. |
| `players` | RF-DETR Nano Apache-2.0 (clase `person`) o torchvision, ByteTrack (supervision, MIT) y un jugador por lado de la red. El placeholder sigue para smoke y CI. |
| `ball` | Detector `motion` sin pesos (diferencia temporal, logos estáticos fuera, Kalman). `rfdetr` acepta un checkpoint local Apache-2.0. Placeholder para smoke. |
| `pose` | Apagada por defecto. MediaPipe o RTMPose con el extra `pose`. |
| `bounces` | Inflexión vertical de la pelota. Solo publica piques si la compuerta de cancha pasó en ese cuadro. Proyecta a metros y clasifica margen y profundidad. |
| `report` | JSON, PNG de mini-cancha y, solo con calibración válida, mapa de calor, velocidades y `bounce_map.png`. |

Los 14 puntos usan las medidas ITF: 23,77 m de largo, 10,97 m de dobles, 8,23 m de individuales y 6,40 m del saque a la red. El origen está en el centro de la red.

## Uso local con uv

Hace falta Python 3.12 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
cp .env.example .env
mkdir -p data/videos data/salidas
uv run tvma doctor
uv run tvma smoke
uv run tvma run --config configs/default.yaml --input data/videos/rally.avi
uv run tvma report <run_id> --runs-dir runs
```

Una etapa suelta, cuando las anteriores ya están en el run:

```bash
uv run tvma stage --config configs/default.yaml --run-id <run_id> --stage court --input data/videos/rally.avi
```

Reanudar desde la cancha:

```bash
uv run tvma run --config configs/default.yaml --input data/videos/rally.avi --from court --run-id <run_id>
```

Extras, todos sin torch:

```bash
uv sync --extra youtube    # yt-dlp
uv sync --extra pose       # MediaPipe, rtmlib, onnxruntime
uv sync --extra ui         # Gradio; luego: uv run python ui/app.py
uv sync --extra parquet    # pyarrow
uv sync --extra gpu        # no instala torch; reserva el grupo
```

Torch se instala aparte, desde el índice oficial, para no mezclarlo con el lock ni con una rueda de CUDA por accidente:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
# o, en una máquina con CUDA 12.x:
uv pip install torch --index-url https://download.pytorch.org/whl/cu126
```

El código de GPU solo pregunta `torch.cuda.is_available()`. No hay llamadas propias de un proveedor.

El tablero escucha en `127.0.0.1:7860`.

## Docker

Los dos targets usan `python:3.12-slim`. `base` instala ffmpeg y `libglib2.0-0` (o `libglib2.0-0t64` en Debian 13), crea el usuario `app` y deja `/cache` para los pesos. `deps-cpu` y `deps-gpu` instalan el lock (sin torch) y después torch desde `TORCH_INDEX`. El código se copia al final, en `runtime-cpu` y `runtime-gpu`.

```bash
mkdir -p data/videos data/salidas
chmod a+rwx data/salidas
docker build --target runtime-cpu -t tv-match-analysis-tennis:cpu .
docker run --rm tv-match-analysis-tennis:cpu doctor
docker run --rm tv-match-analysis-tennis:cpu smoke
```

Con Compose, el perfil elige el target. El volumen con nombre `tvma-weights` está montado en `/cache` (`TORCH_HOME`, `HF_HOME` y la caché de Roboflow). Los videos entran solo de lectura y las salidas van a `./data/salidas`.

```bash
docker compose --profile cpu build
docker compose --profile cpu run --rm cpu doctor
docker compose --profile cpu run --rm cpu run \
  --config /app/configs/default.yaml \
  --input /data/videos/rally.avi

docker compose --profile gpu build
docker compose --profile gpu run --rm gpu doctor
```

El perfil `gpu` reserva dispositivos NVIDIA. Para otro índice cu12x:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu124 docker compose --profile gpu build
```

La imagen no lleva videos, ni `data/`, ni pesos (`.pt`, `.pth`, `.onnx`). Los secretos salen de `.env` o de un secret de Compose; no van en el Dockerfile. El proceso escribe logs a stdout y usa el código 0 cuando termina bien, 1 cuando falla una etapa y 2 cuando la configuración o los argumentos están mal. No hay Kubernetes: cada corrida es independiente y se configura por entorno.

## Dónde correr con GPU

En CPU el análisis de un partido no es práctico. Para una pasada larga:

- **Modal** o **RunPod**, con la imagen `runtime-gpu` ya construida. No hace falta publicarla en un registro para probarla en local; subirla a `ghcr.io/mrturizo` queda pendiente de la aprobación de Martín.
- **Google Colab**, para experimentos cortos: el mismo paquete con `uv` o `pip`, torch de CUDA del entorno, y un clip chico en el disco de la sesión. Colab no sustituye el pipeline empaquetado. El entrenamiento del detector de pelota está en `notebooks/train_rfdetr_tennis_ball.ipynb` (T4 gratuita).

## Licencias

El código de este repositorio es Apache-2.0. Las dependencias de Python tienen que ser compatibles (Apache-2.0, MIT, BSD, Unlicense y equivalentes). No entran Ultralytics, YOLOv8 ni YOLO11 (AGPL), ni pesos de solo investigación, ni código sin licencia. El detalle de cada modelo y de cada peso está en [MODELS.md](MODELS.md).

En cada pull request, CI corre `pip-licenses` y falla si aparece GPL o AGPL. LGPL no dispara ese fallo. La imagen instala el paquete Debian `ffmpeg` como herramienta del sistema para leer video; no se vende ni se reempaqueta su código.

## Derechos sobre los videos de televisión

Los partidos de TV no se versionan, no se suben al repositorio y no se copian dentro de la imagen. `data/` está fuera de git. Quien corra el pipeline necesita derecho a usar el archivo que le pasa, o un clip propio o sintético. `tvma smoke` genera una cancha dibujada y no descarga nada.

YouTube a menudo bloquea la descarga desde un servidor. Por eso la entrada principal es un archivo local; el enlace es opcional y puede fallar sin tumbar el resto del diseño.

## Backends reales y modo de prueba

`configs/default.yaml` usa Farin para la cancha, RF-DETR Nano para personas y el detector `motion` para la pelota. Farin y `motion` no usan pesos. RF-DETR exige torch y el paquete Apache-2.0 `rfdetr` (sin `[plus]`). Un checkpoint de pelota entra por `ball.weights_path`.

Para entrenar ese checkpoint en la GPU T4 gratuita de Colab, sin gasto de pago, usa [`notebooks/train_rfdetr_tennis_ball.ipynb`](notebooks/train_rfdetr_tennis_ball.ipynb). El cuaderno atribuye los datasets CC BY 4.0 de Viren Dhanwani y, si se activa, `tennis-ball-detection-e5vmz` v24. La clave de Roboflow se lee de secretos, no del archivo.

- Cuando el notebook esté en `main`: [abrir en Colab](https://colab.research.google.com/github/mrturizo/tv_match_analysis_tennis/blob/main/notebooks/train_rfdetr_tennis_ball.ipynb)
- Para probarlo en esta rama: [Colab en `cursor/license-clean-model-upgrades-1af7`](https://colab.research.google.com/github/mrturizo/tv_match_analysis_tennis/blob/cursor/license-clean-model-upgrades-1af7/notebooks/train_rfdetr_tennis_ball.ipynb)

`tvma smoke` y CI fuerzan `placeholder` / `synthetic` para no bajar modelos y seguir siendo deterministas. La pose viene apagada hasta que se instalen el extra y un ONNX o un `.task` con licencia compatible.

```bash
# Producción, después de torch:
uv pip install rfdetr
# Nunca: uv pip install "rfdetr[plus]"
```

## Piques, margen y profundidad

La etapa `bounces` lee la trayectoria 2D de `ball` y busca un máximo local de `y` en imagen, o un cambio de `vy` de bajada a subida. Hay suavizado opcional, una separación mínima entre piques y un filtro de prominencia para el ruido. El suavizado por defecto está en 1 (apagado) para no desplazar el cuadro del pique; se puede subir en el YAML. Un candidato solo se publica si, en ese mismo cuadro, la compuerta de `court` dejó homografía. Sin esa calibración no hay metros ni mapa.

Cada pique se proyecta con `core/homography.py` a la cancha de sencillos (`core/geometry.py`). Se anotan `in_bounds`, el lado (`far` / `near`), `lateral_margin_m`, `baseline_margin_m`, `min_line_margin_m`, `depth_from_net_m` y `distance_from_baseline_m`. La zona táctica favorece jugar profundo con margen, lejos de las líneas:

| Zona | Criterio heurístico |
| --- | --- |
| `deep_safe` | Dentro, profundidad al menos `deep_min_depth_m` y margen a líneas al menos `safe_margin_m`. |
| `deep_risky` | Dentro y profunda, pero más cerca de una línea que el margen seguro. |
| `mid_safe` / `mid_risky` | Dentro, entre la zona corta y la profunda, con o sin margen. |
| `short` | Dentro y más cerca de la red que `short_max_depth_m`. |
| `out` | Fuera de individuales. |

Los umbrales viven en `configs/default.yaml` y en `BouncesConfig`. Por defecto el margen seguro es 0,75 m, la profundidad segura empieza en la línea de saque (6,40 m de la red) y un pique es corto por debajo de 4,0 m. El reporte escribe `bounce_map.png`: cancha 2D de sencillos, bandas de profundidad, recuadro punteado del margen seguro, piques coloreados (verde = profundo con margen, ámbar = medio o corto, rojo = cerca de la línea o fuera), leyenda y resumen. El JSON incluye totales, porcentaje dentro/fuera, porcentaje profundo con margen, porcentaje arriesgado, margen medio y profundidad media, global y por lado. `tvma smoke` genera ese PNG a partir del clip sintético, cuya pelota ya describe piques.

## Demo estática en el navegador

`docs/` es una aplicación 100 % cliente, lista para GitHub Pages cuando Martín lo apruebe. No hay backend. Al abrir `docs/index.html` arranca un **modo demo** con un rally sintético: homografía de TV, trayectoria, piques, margen en centímetros y profundidad. Así se ven la mini-cancha 2D, la tabla y los controles aunque todavía no haya modelo ni video.

Para analizar un clip real hace falta `rfdetr_nano_tennis_ball_fp16.onnx` (Apache-2.0, un solo archivo, ~62 MB). **No se versiona en git.** El clip entra con **Cargar clip MP4/WebM** o con **Capturar pestaña**: `getDisplayMedia` + `MediaRecorder`, sin dependencias externas, tope de 20 s, y el WebM resultante se carga en el mismo reproductor. El modelo se abre de dos maneras:

1. Una URL configurable. El valor por defecto apunta al asset de un Release: `https://github.com/mrturizo/tv_match_analysis_tennis/releases/latest/download/rfdetr_nano_tennis_ball_fp16.onnx`. El archivo se guarda en Cache API / IndexedDB.
2. Un selector de archivo `.onnx` local, para probar sin publicar el Release.

Contrato ONNX (`onnxruntime-web`, WebGPU con respaldo WASM): entrada `input` `float32` `[1, 3, 640, 640]`; RGB estirado a 640×640, `[0, 1]`, normalizado con media ImageNet `[0.485, 0.456, 0.406]` y desvío `[0.229, 0.224, 0.225]`; salidas `dets` `[1, 300, 4]` (`cx, cy, w, h` en `[0, 1]`) y `labels` `[1, 300, 2]` (confianza = sigmoide del canal 0). Umbral por defecto `0.30`. Por cuadro se guardan los mejores candidatos por encima del umbral; el filtro de pelota quieta descarta primero las detecciones estáticas y las que caen fuera del margen de cancha, y recién entonces se elige la de mayor puntaje. Al saltar a un pique o mover la barra de tiempo, el lienzo espera el evento `seeked` del `<video>` para redibujar el cuadro.

Cuando Martín apruebe publicar:

1. Crear un GitHub Release en `mrturizo/tv_match_analysis_tennis`.
2. Adjuntar el archivo `rfdetr_nano_tennis_ball_fp16.onnx` con ese nombre exacto, para que coincida con la URL `releases/latest/download/...`.
3. Recién entonces activar GitHub Pages con origen `docs/`. Esta demo no activa Pages ni fusiona nada por su cuenta.

Servir en local:

```bash
python3 -m http.server 8080 --directory docs
```

Pruebas de la demo:

```bash
node --test docs/tests/*.test.js
```

## Desarrollo

```bash
uv sync --frozen --all-extras --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run python scripts/check_licenses.py
node --test docs/tests/*.test.js
```

`pytest -m "not slow and not gpu"` es lo que corre CI. El marcador `slow` alarga el clip sintético. El marcador `gpu` solo corre si hay CUDA.
