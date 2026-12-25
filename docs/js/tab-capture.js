/** Captura de pestaña con APIs nativas: getDisplayMedia + MediaRecorder. */

export const CAPTURE_MAX_DURATION_MS = 20000;
export const CAPTURE_TIMESLICE_MS = 250;
export const MIN_CAPTURE_BLOB_BYTES = 32;

export const RECORDER_MIME_CANDIDATES = [
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
];

export const DISPLAY_MEDIA_CONSTRAINTS = {
  video: { displaySurface: "browser" },
  audio: false,
};

export function pickRecorderMimeType(isTypeSupported) {
  if (typeof isTypeSupported !== "function") {
    return "";
  }
  for (const mimeType of RECORDER_MIME_CANDIDATES) {
    try {
      if (isTypeSupported(mimeType)) {
        return mimeType;
      }
    } catch {
      // Algunos navegadores lanzan si el MIME no es válido.
    }
  }
  return "";
}

export function recorderOptions(mimeType) {
  return mimeType ? { mimeType } : undefined;
}

export function missingCaptureSupportMessage({
  isSecureContext = true,
  getDisplayMedia,
  MediaRecorder: MediaRecorderCtor,
} = {}) {
  if (!isSecureContext) {
    return "La captura de pestaña necesita HTTPS o localhost. Carga un clip MP4/WebM.";
  }
  if (typeof getDisplayMedia !== "function") {
    return "Este navegador no permite capturar una pestaña (getDisplayMedia). Usa Chrome, Edge o Firefox reciente, o carga un clip MP4/WebM.";
  }
  if (typeof MediaRecorderCtor !== "function") {
    return "Este navegador no puede grabar video (MediaRecorder). Carga un clip MP4/WebM.";
  }
  return null;
}

export function captureErrorMessage(error) {
  const name = error && typeof error === "object" ? error.name : "";
  if (name === "NotAllowedError" || name === "AbortError") {
    return "Cancelaste el permiso para compartir la pestaña. No se grabó nada.";
  }
  if (name === "NotFoundError") {
    return "No encontré una pestaña o ventana para capturar. Inténtalo de nuevo o carga un clip MP4/WebM.";
  }
  if (name === "NotReadableError") {
    return "El sistema no dejó leer la pestaña compartida. Cierra otras capturas e inténtalo de nuevo.";
  }
  if (name === "NotSupportedError" || name === "TypeError") {
    return "Este navegador no permite capturar una pestaña. Carga un clip MP4/WebM.";
  }
  if (name === "InvalidStateError") {
    return "La captura de pestaña necesita un clic tuyo en esta página. Pulsa de nuevo Capturar pestaña.";
  }
  if (error && typeof error === "object" && error.code === "empty") {
    return "La grabación quedó vacía. Comparte la pestaña unos segundos y vuelve a capturar.";
  }
  if (error instanceof Error && error.message && error.message !== "empty") {
    return error.message;
  }
  return "No pude capturar la pestaña. Carga un clip MP4/WebM o inténtalo de nuevo.";
}

export function finiteMediaDuration(duration, fallback = 0) {
  if (Number.isFinite(duration) && duration > 0) {
    return duration;
  }
  return Number.isFinite(fallback) && fallback > 0 ? fallback : 0;
}

export function formatCaptureClock(elapsedMs, maxMs = CAPTURE_MAX_DURATION_MS) {
  const elapsedS = Math.max(0, Math.floor(Number(elapsedMs) / 1000) || 0);
  const maxS = Math.max(0, Math.round(Number(maxMs) / 1000) || 0);
  return `${elapsedS} s / ${maxS} s`;
}

export function recordingBlobLooksEmpty(blob, minBytes = MIN_CAPTURE_BLOB_BYTES) {
  return !blob || typeof blob.size !== "number" || blob.size < minBytes;
}

export function captureFileName(mimeType) {
  if (typeof mimeType === "string" && mimeType.includes("mp4")) {
    return "captura-pestana.mp4";
  }
  return "captura-pestana.webm";
}

export function blobToCaptureFile(blob, mimeType) {
  const type = (blob && blob.type) || mimeType || "video/webm";
  return new File([blob], captureFileName(type), { type });
}

export function stopMediaStream(stream) {
  if (!stream || typeof stream.getTracks !== "function") {
    return;
  }
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // El track ya pudo haberse detenido al pulsar «Dejar de compartir».
    }
  }
}

function emptyCaptureError() {
  const error = new Error("empty");
  error.code = "empty";
  error.name = "EmptyCaptureError";
  return error;
}

export function createTabCaptureSession(options = {}) {
  const maxDurationMs = options.maxDurationMs ?? CAPTURE_MAX_DURATION_MS;
  const timesliceMs = options.timesliceMs ?? CAPTURE_TIMESLICE_MS;
  const mediaDevices = options.mediaDevices ?? globalThis.navigator?.mediaDevices;
  const MediaRecorderCtor = options.MediaRecorder ?? globalThis.MediaRecorder;
  const isSecureContext = options.isSecureContext ?? globalThis.isSecureContext ?? true;
  const now = options.now ?? (() => Date.now());
  const setTimeoutFn = options.setTimeoutFn ?? globalThis.setTimeout.bind(globalThis);
  const clearTimeoutFn = options.clearTimeoutFn ?? globalThis.clearTimeout.bind(globalThis);
  const setIntervalFn = options.setIntervalFn ?? globalThis.setInterval.bind(globalThis);
  const clearIntervalFn = options.clearIntervalFn ?? globalThis.clearInterval.bind(globalThis);

  let stream = null;
  let recorder = null;
  let chunks = [];
  let startedAt = 0;
  let mimeType = "";
  let recording = false;
  let stopping = false;
  let stopReason = "manual";
  let capTimer = null;
  let tickTimer = null;
  let stopPromise = null;
  let resolveStop = null;
  let rejectStop = null;

  function elapsedMs() {
    if (!startedAt) {
      return 0;
    }
    return Math.max(0, now() - startedAt);
  }

  function emitTick() {
    options.onTick?.(elapsedMs(), maxDurationMs);
  }

  function clearTimers() {
    if (capTimer != null) {
      clearTimeoutFn(capTimer);
      capTimer = null;
    }
    if (tickTimer != null) {
      clearIntervalFn(tickTimer);
      tickTimer = null;
    }
  }

  function finishWithBlob() {
    const blob = new Blob(chunks, { type: mimeType || chunks[0]?.type || "video/webm" });
    stopMediaStream(stream);
    stream = null;
    recorder = null;
    recording = false;
    stopping = false;
    clearTimers();
    if (recordingBlobLooksEmpty(blob)) {
      rejectStop?.(emptyCaptureError());
    } else {
      resolveStop?.({
        blob,
        mimeType: blob.type || mimeType,
        durationMs: elapsedMs(),
        reason: stopReason,
      });
    }
    resolveStop = null;
    rejectStop = null;
  }

  function requestStop(reason) {
    if (!recording && !stopping) {
      return stopPromise ?? Promise.resolve(null);
    }
    if (stopping) {
      return stopPromise;
    }
    stopping = true;
    stopReason = reason;
    clearTimers();
    if (recorder && recorder.state !== "inactive") {
      try {
        if (typeof recorder.requestData === "function" && recorder.state === "recording") {
          recorder.requestData();
        }
        recorder.stop();
      } catch (error) {
        stopMediaStream(stream);
        stream = null;
        recording = false;
        stopping = false;
        rejectStop?.(error);
        resolveStop = null;
        rejectStop = null;
      }
    } else {
      finishWithBlob();
    }
    return stopPromise;
  }

  async function start() {
    const supportError = missingCaptureSupportMessage({
      isSecureContext,
      getDisplayMedia: mediaDevices?.getDisplayMedia?.bind(mediaDevices),
      MediaRecorder: MediaRecorderCtor,
    });
    if (supportError) {
      const error = new Error(supportError);
      error.name = "CaptureSupportError";
      throw error;
    }
    if (recording || stopping) {
      throw new Error("Ya hay una captura en curso.");
    }

    chunks = [];
    mimeType = "";
    stopReason = "manual";
    startedAt = 0;
    stream = await mediaDevices.getDisplayMedia(DISPLAY_MEDIA_CONSTRAINTS);
    const videoTrack = stream.getVideoTracks?.()[0] ?? stream.getTracks()[0];
    if (!videoTrack) {
      stopMediaStream(stream);
      stream = null;
      throw emptyCaptureError();
    }

    mimeType = pickRecorderMimeType(
      typeof MediaRecorderCtor.isTypeSupported === "function"
        ? (type) => MediaRecorderCtor.isTypeSupported(type)
        : () => false,
    );
    const recorderInit = recorderOptions(mimeType);
    try {
      recorder = recorderInit
        ? new MediaRecorderCtor(stream, recorderInit)
        : new MediaRecorderCtor(stream);
    } catch (error) {
      stopMediaStream(stream);
      stream = null;
      throw error;
    }

    stopPromise = new Promise((resolve, reject) => {
      resolveStop = resolve;
      rejectStop = reject;
    });

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    });
    recorder.addEventListener("error", (event) => {
      stopMediaStream(stream);
      stream = null;
      recording = false;
      stopping = false;
      clearTimers();
      rejectStop?.(event.error ?? new Error("No pude grabar la captura de la pestaña."));
      resolveStop = null;
      rejectStop = null;
    });
    recorder.addEventListener("stop", () => {
      finishWithBlob();
    });
    videoTrack.addEventListener("ended", () => {
      requestStop("ended");
    });

    recorder.start(timesliceMs);
    recording = true;
    startedAt = now();
    emitTick();
    tickTimer = setIntervalFn(emitTick, 200);
    capTimer = setTimeoutFn(() => {
      requestStop("limit");
    }, maxDurationMs);
    options.onStart?.({ mimeType, maxDurationMs });
    return stopPromise;
  }

  return {
    start,
    stop: () => requestStop("manual"),
    isRecording: () => recording && !stopping,
    elapsedMs,
    maxDurationMs,
  };
}
