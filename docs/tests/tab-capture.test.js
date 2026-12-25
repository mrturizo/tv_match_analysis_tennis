import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  CAPTURE_MAX_DURATION_MS,
  DISPLAY_MEDIA_CONSTRAINTS,
  RECORDER_MIME_CANDIDATES,
  blobToCaptureFile,
  captureErrorMessage,
  captureFileName,
  finiteMediaDuration,
  formatCaptureClock,
  missingCaptureSupportMessage,
  pickRecorderMimeType,
  recorderOptions,
  recordingBlobLooksEmpty,
  stopMediaStream,
} from "../js/tab-capture.js";

describe("utilidades de captura de pestaña", () => {
  it("elige VP9, luego VP8, luego WebM y deja el MIME vacío de respaldo", () => {
    assert.deepEqual(RECORDER_MIME_CANDIDATES, [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
    ]);
    assert.equal(
      pickRecorderMimeType((type) => type === "video/webm;codecs=vp9" || type === "video/webm"),
      "video/webm;codecs=vp9",
    );
    assert.equal(
      pickRecorderMimeType((type) => type === "video/webm;codecs=vp8"),
      "video/webm;codecs=vp8",
    );
    assert.equal(
      pickRecorderMimeType((type) => type === "video/webm"),
      "video/webm",
    );
    assert.equal(pickRecorderMimeType(() => false), "");
    assert.equal(pickRecorderMimeType(null), "");
    assert.equal(
      pickRecorderMimeType(() => {
        throw new Error("mime inválido");
      }),
      "",
    );
  });

  it("omite mimeType en MediaRecorder cuando no hay candidato soportado", () => {
    assert.deepEqual(recorderOptions("video/webm;codecs=vp9"), {
      mimeType: "video/webm;codecs=vp9",
    });
    assert.equal(recorderOptions(""), undefined);
  });

  it("pide solo video de pestaña, sin audio", () => {
    assert.deepEqual(DISPLAY_MEDIA_CONSTRAINTS, {
      video: { displaySurface: "browser" },
      audio: false,
    });
    assert.equal(CAPTURE_MAX_DURATION_MS, 20000);
  });

  it("explica en español si falta soporte, el permiso o la grabación vacía", () => {
    assert.match(
      missingCaptureSupportMessage({
        isSecureContext: true,
        getDisplayMedia: undefined,
        MediaRecorder: function MediaRecorder() {},
      }),
      /getDisplayMedia/,
    );
    assert.match(
      missingCaptureSupportMessage({
        isSecureContext: true,
        getDisplayMedia: async () => {},
        MediaRecorder: undefined,
      }),
      /MediaRecorder/,
    );
    assert.match(
      missingCaptureSupportMessage({
        isSecureContext: false,
        getDisplayMedia: async () => {},
        MediaRecorder: function MediaRecorder() {},
      }),
      /HTTPS/,
    );
    assert.equal(
      missingCaptureSupportMessage({
        isSecureContext: true,
        getDisplayMedia: async () => {},
        MediaRecorder: function MediaRecorder() {},
      }),
      null,
    );

    const denied = new Error("denied");
    denied.name = "NotAllowedError";
    assert.match(captureErrorMessage(denied), /Cancelaste el permiso/);

    const aborted = new Error("aborted");
    aborted.name = "AbortError";
    assert.match(captureErrorMessage(aborted), /Cancelaste el permiso/);

    const empty = new Error("empty");
    empty.code = "empty";
    assert.match(captureErrorMessage(empty), /vacía/);
  });

  it("formatea el contador, detecta blobs vacíos y arma el archivo de captura", () => {
    assert.equal(formatCaptureClock(0, 20000), "0 s / 20 s");
    assert.equal(formatCaptureClock(4500, 20000), "4 s / 20 s");
    assert.equal(finiteMediaDuration(8.2, 0), 8.2);
    assert.equal(finiteMediaDuration(Infinity, 3.5), 3.5);
    assert.equal(finiteMediaDuration(Number.NaN, 0), 0);
    assert.equal(recordingBlobLooksEmpty(null), true);
    assert.equal(recordingBlobLooksEmpty({ size: 0 }), true);
    assert.equal(recordingBlobLooksEmpty({ size: 31 }), true);
    assert.equal(recordingBlobLooksEmpty({ size: 32 }), false);
    assert.equal(captureFileName("video/webm;codecs=vp9"), "captura-pestana.webm");
    assert.equal(captureFileName("video/mp4"), "captura-pestana.mp4");

    const blob = new Blob(["0123456789abcdef0123456789abcdef"], { type: "video/webm" });
    const file = blobToCaptureFile(blob, "video/webm");
    assert.equal(file.name, "captura-pestana.webm");
    assert.equal(file.type, "video/webm");
    assert.equal(file.size, blob.size);
  });

  it("detiene todos los tracks del stream", () => {
    const stopped = [];
    stopMediaStream({
      getTracks: () => [
        { stop: () => stopped.push("video") },
        { stop: () => stopped.push("audio") },
      ],
    });
    assert.deepEqual(stopped, ["video", "audio"]);
    stopMediaStream(null);
  });
});
