/** Caché del ONNX en Cache API y, si no está, en IndexedDB. */

const CACHE_NAME = "tvma-onnx-v1";
const DB_NAME = "tvma-onnx";
const STORE = "models";

function openDb() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore(STORE);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function idbGet(key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const request = tx.objectStore(STORE).get(key);
    request.onsuccess = () => resolve(request.result ?? null);
    request.onerror = () => reject(request.error);
  });
}

async function idbSet(key, value) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function loadModelBytes({ url, file, onProgress } = {}) {
  if (file) {
    const buffer = await file.arrayBuffer();
    return { bytes: new Uint8Array(buffer), source: "archivo local", cached: false };
  }
  if (!url) {
    throw new Error("Indica una URL o un archivo .onnx");
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buffer = await hit.arrayBuffer();
        return { bytes: new Uint8Array(buffer), source: url, cached: true };
      }
    } catch {
      // Cache API puede fallar en file://; se intenta IndexedDB.
    }
  }

  try {
    const stored = await idbGet(url);
    if (stored) {
      return { bytes: new Uint8Array(stored), source: url, cached: true };
    }
  } catch {
    // IndexedDB no disponible.
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`No se pudo descargar el modelo (${response.status}). Usa el selector de archivo .onnx.`);
  }
  const total = Number(response.headers.get("content-length") || 0);
  if (!response.body || !total) {
    const buffer = await response.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    await persist(url, bytes);
    return { bytes, source: url, cached: false };
  }
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    chunks.push(value);
    received += value.byteLength;
    if (onProgress) {
      onProgress(received / total);
    }
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  await persist(url, bytes);
  return { bytes, source: url, cached: false };
}

async function persist(url, bytes) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch {
      // sigue con IndexedDB
    }
  }
  try {
    await idbSet(url, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  } catch {
    // sin persistencia
  }
}
