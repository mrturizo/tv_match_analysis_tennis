import { DEFAULT_MODEL_URL, OUTER_WORLD } from "./geometry.js";
import { estimateHomography, invertHomography, projectPoint } from "./homography.js";
import { DEPTH_BAND_LABELS, ZONE_LABELS, summarizeBounces } from "./metrics.js";
import { buildDemoRally, drawDemoFrame } from "./demo.js";
import { defaultTvCorners, hintOuterCorners } from "./calibration.js";
import { loadModelBytes } from "./model-cache.js";
import { createBallSession } from "./onnx-runtime.js";
import { analyzeVideo } from "./analysis.js";
import {
  drawBounceMarks,
  drawCorners,
  drawCourtWireframe,
  drawMinimap,
  drawTrail,
} from "./draw.js";
import { analysisPayload, downloadText, toCsv } from "./export.js";

const els = {
  video: document.getElementById("video"),
  stage: document.getElementById("stage"),
  overlay: document.getElementById("overlay"),
  minimap: document.getElementById("minimap"),
  demoBtn: document.getElementById("demo-btn"),
  videoInput: document.getElementById("video-input"),
  playBtn: document.getElementById("play-btn"),
  seek: document.getElementById("seek"),
  timeLabel: document.getElementById("time-label"),
  hintBtn: document.getElementById("hint-btn"),
  resetBtn: document.getElementById("reset-btn"),
  applyCourtBtn: document.getElementById("apply-court-btn"),
  modelUrl: document.getElementById("model-url"),
  loadModelBtn: document.getElementById("load-model-btn"),
  modelFile: document.getElementById("model-file"),
  modelStatus: document.getElementById("model-status"),
  backendBadge: document.getElementById("backend-badge"),
  sampleFps: document.getElementById("sample-fps"),
  threshold: document.getElementById("threshold"),
  spareFilter: document.getElementById("spare-filter"),
  analyzeBtn: document.getElementById("analyze-btn"),
  cancelBtn: document.getElementById("cancel-btn"),
  progress: document.getElementById("progress"),
  progressLabel: document.getElementById("progress-label"),
  cards: document.getElementById("cards"),
  bounceBody: document.getElementById("bounce-body"),
  exportJson: document.getElementById("export-json"),
  exportCsv: document.getElementById("export-csv"),
  status: document.getElementById("status"),
};

const state = {
  mode: "demo",
  rally: null,
  playing: false,
  timeS: 0,
  lastTs: 0,
  corners: [],
  dragging: -1,
  worldToImage: null,
  imageToWorld: null,
  calibrated: false,
  runtime: null,
  backend: "demo",
  cancel: false,
  objectUrl: null,
};

function setStatus(text) {
  els.status.textContent = text;
}

function formatTime(seconds) {
  const safe = Number.isFinite(seconds) ? seconds : 0;
  const m = Math.floor(safe / 60);
  const s = safe - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
}

function duration() {
  if (state.mode === "video") {
    return els.video.duration || 0;
  }
  return state.rally?.durationS ?? 0;
}

function currentTrajectory() {
  return state.rally?.trajectory ?? [];
}

function playheadIndex() {
  const fps = state.rally?.fps || 30;
  return Math.min(currentTrajectory().length - 1, Math.max(0, Math.round(state.timeS * fps)));
}

function applyHomography(corners) {
  state.corners = corners.map(([x, y]) => [x, y]);
  state.worldToImage = estimateHomography(OUTER_WORLD, state.corners);
  state.imageToWorld = invertHomography(state.worldToImage);
  state.calibrated = true;
}

function resizeStage() {
  const width = state.mode === "video" ? els.video.videoWidth : state.rally.width;
  const height = state.mode === "video" ? els.video.videoHeight : state.rally.height;
  els.stage.width = width;
  els.stage.height = height;
  els.overlay.width = width;
  els.overlay.height = height;
}

function drawStage() {
  const ctx = els.stage.getContext("2d");
  if (state.mode === "demo" && state.rally) {
    drawDemoFrame(ctx, state.rally, state.timeS);
  } else if (state.mode === "video" && els.video.readyState >= 2) {
    ctx.drawImage(els.video, 0, 0, els.stage.width, els.stage.height);
  } else {
    ctx.fillStyle = "#122016";
    ctx.fillRect(0, 0, els.stage.width, els.stage.height);
  }

  const overlay = els.overlay.getContext("2d");
  overlay.clearRect(0, 0, els.overlay.width, els.overlay.height);
  if (state.worldToImage) {
    drawCourtWireframe(overlay, state.worldToImage);
  }
  const trajectory = currentTrajectory();
  if (trajectory.length) {
    drawTrail(overlay, trajectory, playheadIndex());
    const ball = trajectory[playheadIndex()];
    if (ball?.x != null) {
      overlay.fillStyle = "#f2e14a";
      overlay.beginPath();
      overlay.arc(ball.x, ball.y, 5, 0, Math.PI * 2);
      overlay.fill();
    }
  }
  if (state.rally?.bounces) {
    drawBounceMarks(overlay, state.rally.bounces);
  }
  if (state.corners.length === 4) {
    drawCorners(overlay, state.corners, state.dragging);
  }
}

function playheadWorld() {
  const trajectory = currentTrajectory();
  const ball = trajectory[playheadIndex()];
  if (!ball || ball.x == null || !state.imageToWorld) {
    return null;
  }
  try {
    const [xM, yM] = projectPoint(state.imageToWorld, ball.x, ball.y);
    return { xM, yM };
  } catch {
    return null;
  }
}

function renderMinimap() {
  drawMinimap(els.minimap, {
    bounces: state.rally?.bounces ?? [],
    trajectory: currentTrajectory(),
    imageToWorld: state.imageToWorld,
    playhead: playheadWorld(),
  });
}

function renderCards() {
  const summary = state.rally?.summary ?? summarizeBounces([]);
  const overall = summary.overall;
  const margin =
    overall.meanMinLineMarginM == null ? "—" : `${(overall.meanMinLineMarginM * 100).toFixed(0)} cm`;
  const depth = overall.meanDepthFromNetM == null ? "—" : `${overall.meanDepthFromNetM.toFixed(2)} m`;
  const items = [
    ["Piques", String(summary.total)],
    ["Dentro", `${overall.inBoundsPct.toFixed(0)} %`],
    ["Margen medio", margin],
    ["Profundidad media", depth],
  ];
  els.cards.innerHTML = items
    .map(
      ([label, value]) =>
        `<article class="card"><span>${label}</span><strong>${value}</strong></article>`,
    )
    .join("");
}

function renderTable() {
  const bounces = state.rally?.bounces ?? [];
  if (!bounces.length) {
    els.bounceBody.innerHTML =
      '<tr><td colspan="8">Todavía no hay piques. Lanza el demo o analiza un clip calibrado.</td></tr>';
    return;
  }
  els.bounceBody.innerHTML = bounces
    .map((bounce, index) => {
      const call = bounce.inBounds ? "IN" : "OUT";
      const callClass = bounce.inBounds ? "in" : "out";
      return `<tr data-index="${index}">
        <td>${index + 1}</td>
        <td>${formatTime(bounce.timeS ?? 0)}</td>
        <td class="${callClass}">${call}</td>
        <td>${bounce.side === "far" ? "Lejos" : "Cerca"}</td>
        <td>${bounce.marginCm.toFixed(0)} cm</td>
        <td>${bounce.depthFromNetM.toFixed(2)} m</td>
        <td>${DEPTH_BAND_LABELS[bounce.depthBand]}</td>
        <td>${ZONE_LABELS[bounce.zone]}</td>
      </tr>`;
    })
    .join("");
}

function renderAll() {
  drawStage();
  renderMinimap();
  renderCards();
  renderTable();
  els.seek.max = String(duration() || 0);
  els.seek.value = String(state.timeS);
  els.timeLabel.textContent = `${formatTime(state.timeS)} / ${formatTime(duration())}`;
}

function startDemo() {
  stopPlayback();
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }
  els.video.removeAttribute("src");
  els.video.load();
  state.mode = "demo";
  state.rally = buildDemoRally();
  state.timeS = 0;
  state.backend = "demo";
  els.backendBadge.textContent = "Demo";
  els.backendBadge.dataset.backend = "demo";
  applyHomography(state.rally.corners);
  resizeStage();
  renderAll();
  setStatus("Modo demo listo: rally sintético con homografía de TV, piques, margen y profundidad.");
}

function stopPlayback() {
  state.playing = false;
  els.playBtn.textContent = "Reproducir";
  if (state.mode === "video") {
    els.video.pause();
  }
}

function tick(ts) {
  if (!state.playing) {
    return;
  }
  if (state.mode === "demo") {
    if (!state.lastTs) {
      state.lastTs = ts;
    }
    const dt = (ts - state.lastTs) / 1000;
    state.lastTs = ts;
    state.timeS += dt;
    if (state.timeS >= duration()) {
      state.timeS = duration();
      stopPlayback();
    }
  } else {
    state.timeS = els.video.currentTime;
    if (els.video.ended) {
      stopPlayback();
    }
  }
  renderAll();
  if (state.playing) {
    requestAnimationFrame(tick);
  }
}

function togglePlay() {
  if (state.playing) {
    stopPlayback();
    return;
  }
  state.playing = true;
  state.lastTs = 0;
  els.playBtn.textContent = "Pausa";
  if (state.mode === "video") {
    els.video.play().catch(() => {
      setStatus("El navegador bloqueó la reproducción. Pulsa de nuevo.");
      stopPlayback();
    });
  }
  requestAnimationFrame(tick);
}

function seekTo(timeS) {
  state.timeS = Math.min(Math.max(timeS, 0), duration() || 0);
  if (state.mode === "video") {
    els.video.currentTime = state.timeS;
  }
  renderAll();
}

function overlayPoint(event) {
  const rect = els.overlay.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * els.overlay.width;
  const y = ((event.clientY - rect.top) / rect.height) * els.overlay.height;
  return [x, y];
}

function nearestCorner(x, y) {
  let best = -1;
  let bestDist = 18;
  state.corners.forEach(([cx, cy], index) => {
    const dist = Math.hypot(cx - x, cy - y);
    if (dist < bestDist) {
      bestDist = dist;
      best = index;
    }
  });
  return best;
}

function grabFrameImageData() {
  const canvas = document.createElement("canvas");
  canvas.width = els.stage.width;
  canvas.height = els.stage.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (state.mode === "demo") {
    drawDemoFrame(ctx, state.rally, state.timeS);
  } else {
    ctx.drawImage(els.video, 0, 0, canvas.width, canvas.height);
  }
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

async function onVideoChosen(file) {
  stopPlayback();
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
  }
  state.objectUrl = URL.createObjectURL(file);
  state.mode = "video";
  state.rally = {
    mode: "video",
    fps: 30,
    durationS: 0,
    trajectory: [],
    bounces: [],
    summary: summarizeBounces([]),
    width: 960,
    height: 540,
  };
  els.video.src = state.objectUrl;
  await els.video.play().then(() => els.video.pause()).catch(() => {});
  await new Promise((resolve) => {
    if (els.video.readyState >= 1) {
      resolve();
      return;
    }
    els.video.addEventListener("loadedmetadata", resolve, { once: true });
  });
  state.rally.durationS = els.video.duration;
  state.rally.width = els.video.videoWidth;
  state.rally.height = els.video.videoHeight;
  state.rally.fps = 30;
  state.timeS = 0;
  resizeStage();
  applyHomography(defaultTvCorners(els.stage.width, els.stage.height));
  renderAll();
  setStatus("Clip cargado. Ajusta las 4 esquinas de dobles y aplica la cancha.");
}

async function loadModel(file) {
  els.modelStatus.textContent = "Cargando modelo…";
  try {
    const loaded = await loadModelBytes({
      url: file ? null : els.modelUrl.value.trim(),
      file,
      onProgress: (ratio) => {
        els.modelStatus.textContent = `Descargando modelo… ${(ratio * 100).toFixed(0)} %`;
      },
    });
    const runtime = await createBallSession(loaded.bytes);
    state.runtime = runtime;
    state.backend = runtime.backend;
    els.backendBadge.textContent = runtime.backend;
    els.backendBadge.dataset.backend = runtime.backend.toLowerCase();
    els.modelStatus.textContent = loaded.cached
      ? `Modelo en caché · ${runtime.backend}`
      : `Modelo listo · ${runtime.backend}`;
  } catch (error) {
    els.modelStatus.textContent = error instanceof Error ? error.message : String(error);
  }
}

async function runAnalysis() {
  if (state.mode !== "video") {
    setStatus("El análisis ONNX usa un clip local. El demo ya trae piques precalculados.");
    return;
  }
  if (!state.runtime) {
    setStatus("Carga primero el modelo ONNX (URL o archivo local).");
    return;
  }
  if (!state.calibrated) {
    setStatus("Calibra la cancha antes de medir margen y profundidad.");
    return;
  }
  state.cancel = false;
  els.analyzeBtn.disabled = true;
  els.cancelBtn.disabled = false;
  els.progress.value = 0;
  try {
    const result = await analyzeVideo({
      video: els.video,
      runtime: state.runtime,
      sampleFps: Number(els.sampleFps.value),
      threshold: Number(els.threshold.value),
      spareFilter: els.spareFilter.checked,
      imageToWorld: state.imageToWorld,
      shouldCancel: () => state.cancel,
      onProgress: (ratio, done, total) => {
        els.progress.value = ratio;
        els.progressLabel.textContent = `${done} / ${total} cuadros`;
      },
    });
    state.rally = { ...state.rally, ...result, mode: "video" };
    renderAll();
    setStatus(`Análisis listo: ${result.bounces.length} piques.`);
  } catch (error) {
    if (error instanceof Error && error.message === "cancelled") {
      setStatus("Análisis cancelado.");
    } else {
      setStatus(error instanceof Error ? error.message : String(error));
    }
  } finally {
    els.analyzeBtn.disabled = false;
    els.cancelBtn.disabled = true;
  }
}

function bind() {
  els.demoBtn.addEventListener("click", startDemo);
  els.videoInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onVideoChosen(file).catch((error) => setStatus(String(error)));
    }
  });
  els.playBtn.addEventListener("click", togglePlay);
  els.seek.addEventListener("input", () => seekTo(Number(els.seek.value)));
  els.hintBtn.addEventListener("click", () => {
    const hint = hintOuterCorners(grabFrameImageData());
    if (!hint) {
      setStatus("No encontré un cuadrilátero de líneas blancas. Arrastra las esquinas a mano.");
      return;
    }
    applyHomography(hint);
    renderAll();
    setStatus("Pista automática aplicada. Revisa las 4 esquinas.");
  });
  els.resetBtn.addEventListener("click", () => {
    const corners =
      state.mode === "demo" ? state.rally.corners : defaultTvCorners(els.stage.width, els.stage.height);
    applyHomography(corners);
    renderAll();
  });
  els.applyCourtBtn.addEventListener("click", () => {
    applyHomography(state.corners);
    renderAll();
    setStatus("Homografía actualizada (píxeles ↔ metros ITF).");
  });
  els.loadModelBtn.addEventListener("click", () => loadModel(null));
  els.modelFile.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) {
      loadModel(file);
    }
  });
  els.analyzeBtn.addEventListener("click", () => {
    runAnalysis().catch((error) => setStatus(String(error)));
  });
  els.cancelBtn.addEventListener("click", () => {
    state.cancel = true;
  });
  els.exportJson.addEventListener("click", () => {
    downloadText(
      "piques.json",
      JSON.stringify(analysisPayload({ ...state.rally, backend: state.backend }), null, 2),
      "application/json",
    );
  });
  els.exportCsv.addEventListener("click", () => {
    downloadText("piques.csv", toCsv(state.rally?.bounces ?? []), "text/csv");
  });
  els.bounceBody.addEventListener("click", (event) => {
    const row = event.target.closest("tr[data-index]");
    if (!row) {
      return;
    }
    const bounce = state.rally.bounces[Number(row.dataset.index)];
    if (bounce) {
      seekTo(bounce.timeS ?? 0);
    }
  });
  els.overlay.addEventListener("pointerdown", (event) => {
    const [x, y] = overlayPoint(event);
    state.dragging = nearestCorner(x, y);
    if (state.dragging >= 0) {
      els.overlay.setPointerCapture(event.pointerId);
    }
  });
  els.overlay.addEventListener("pointermove", (event) => {
    if (state.dragging < 0) {
      return;
    }
    const [x, y] = overlayPoint(event);
    state.corners[state.dragging] = [x, y];
    applyHomography(state.corners);
    drawStage();
    renderMinimap();
  });
  els.overlay.addEventListener("pointerup", () => {
    state.dragging = -1;
    renderAll();
  });
  els.video.addEventListener("timeupdate", () => {
    if (state.mode === "video" && !state.playing) {
      state.timeS = els.video.currentTime;
    }
  });
}

function boot() {
  els.modelUrl.value = DEFAULT_MODEL_URL;
  bind();
  startDemo();
}

boot();
