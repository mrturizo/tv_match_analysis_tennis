/** Exportación JSON y CSV de piques y resumen. */

export function analysisPayload(state) {
  return {
    source: state.mode,
    fps: state.fps,
    durationS: state.durationS,
    calibrated: state.calibrated,
    backend: state.backend,
    summary: state.summary,
    bounces: state.bounces,
    trajectory: state.trajectory,
  };
}

export function toCsv(bounces) {
  const header = [
    "frame",
    "tiempo_s",
    "x_m",
    "y_m",
    "dentro",
    "lado",
    "margen_cm",
    "profundidad_m",
    "distancia_fondo_m",
    "zona",
    "banda",
  ];
  const rows = bounces.map((bounce) =>
    [
      bounce.frameIndex,
      bounce.timeS?.toFixed?.(3) ?? "",
      bounce.xM.toFixed(3),
      bounce.yM.toFixed(3),
      bounce.inBounds ? "IN" : "OUT",
      bounce.side,
      bounce.marginCm.toFixed(1),
      bounce.depthFromNetM.toFixed(3),
      bounce.distanceFromBaselineM.toFixed(3),
      bounce.zone,
      bounce.depthBand,
    ].join(","),
  );
  return [header.join(","), ...rows].join("\n");
}

export function downloadText(filename, text, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
