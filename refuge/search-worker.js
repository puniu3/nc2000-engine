// Lightweight WASM search helper worker for multi-core Preview and Battle search.
// Loads only the 38 KB V9_G / CfV8 weights (zero DEX / learnsets / team pool parsing)
// and communicates directly with worker.js over a transferred MessageChannel MessagePort.
import init, { WasmSearchWorker, warmup_search_worker } from "./pkg/refuge_wasm.js";

let readyPromise = null;
let searchWorker = null;
let port = null;

async function ensureReady() {
  if (!readyPromise) {
    readyPromise = (async () => {
      await init();
      const info = JSON.parse(warmup_search_worker());
      searchWorker = new WasmSearchWorker();
      return info;
    })().catch((err) => {
      readyPromise = null;
      throw err;
    });
  }
  return readyPromise;
}

function handlePortMessage(event) {
  const data = event && event.data ? event.data : {};
  const { id, type, payload } = data;
  if (!port || !searchWorker) {
    if (port && id !== undefined) {
      port.postMessage({ id, ok: false, error: "search worker not initialized" });
    }
    return;
  }
  try {
    if (type === "initPreview") {
      searchWorker.init_preview(new Uint8Array(payload.bytes));
      port.postMessage({ id, ok: true });
      return;
    }
    if (type === "runPreviewBatch") {
      const resultJson = searchWorker.run_preview_batch(payload.tasksJson);
      port.postMessage({ id, ok: true, resultJson });
      return;
    }
    if (type === "initBattle") {
      searchWorker.init_battle(new Uint8Array(payload.bytes), payload.planJson);
      port.postMessage({ id, ok: true });
      return;
    }
    if (type === "runBattleWave") {
      const resultJson = searchWorker.run_battle_wave(payload.cmdJson);
      port.postMessage({ id, ok: true, resultJson });
      return;
    }
    if (type === "clear") {
      searchWorker.clear();
      port.postMessage({ id, ok: true });
      return;
    }
    port.postMessage({ id, ok: false, error: `unknown helper command: ${type}` });
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    port.postMessage({ id, ok: false, error: msg });
  }
}

self.onmessage = async (event) => {
  const data = event && event.data ? event.data : {};
  if (data.type !== "initPort") return;
  const attached = data.port || (event.ports && event.ports[0]);
  if (!attached) return;
  port = attached;
  port.onmessage = handlePortMessage;
  if (typeof port.start === "function") {
    port.start();
  }
  try {
    const info = await ensureReady();
    port.postMessage({ type: "ready", ok: true, schemaVersion: info.schemaVersion });
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    port.postMessage({ type: "ready", ok: false, error: msg });
  }
};
