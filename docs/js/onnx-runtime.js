/** Sesión onnxruntime-web: WebGPU y, si falla, WASM. */

const ORT_VERSION = "1.27.0";
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

let ortModule = null;

export async function loadOrt() {
  if (ortModule) {
    return ortModule;
  }
  ortModule = await import(`${ORT_CDN}ort.webgpu.bundle.min.mjs`);
  ortModule.env.wasm.wasmPaths = ORT_CDN;
  ortModule.env.wasm.numThreads = 1;
  ortModule.env.logLevel = "error";
  return ortModule;
}

async function hasWebGpu() {
  if (!navigator.gpu) {
    return false;
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

export async function createBallSession(modelBytes) {
  const ort = await loadOrt();
  const gpu = await hasWebGpu();
  if (gpu) {
    try {
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
      });
      return { ort, session, backend: "WebGPU" };
    } catch {
      // El modelo fp16 o un kernel puede no estar en WebGPU.
    }
  }
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
  });
  return { ort, session, backend: "WASM" };
}

export async function runBallModel(runtime, inputTensor) {
  const tensor = new runtime.ort.Tensor("float32", inputTensor, [1, 3, 640, 640]);
  const feeds = { input: tensor };
  const results = await runtime.session.run(feeds);
  const dets = results.dets ?? results[runtime.session.outputNames[0]];
  const labels = results.labels ?? results[runtime.session.outputNames[1]];
  if (!dets || !labels) {
    throw new Error("El ONNX no devolvió los tensores dets y labels.");
  }
  return {
    dets: dets.data,
    labels: labels.data,
  };
}
