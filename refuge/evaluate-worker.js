// Web Worker running symmetric nc2000-engine (castle-free) + nc2000-bot (BlindAgent)
// party strength evaluation matches in WASM.
import init, {
  EvalMatch,
  eval_default_opponents,
  eval_validate_team,
  warmup_assets,
} from "./pkg/refuge_wasm.js";

const WORKER_SCHEMA_VERSION = 3;
const TARGET_SLICE_MS = 35;
const INITIAL_SLICE = 256;
const MIN_SLICE = 64;
const MAX_SLICE = 8192;
const PROGRESS_INTERVAL_MS = 400;

let readyPromise = null;
let fatalError = null;
let activeRunToken = 0;

async function ensureReady() {
  if (!readyPromise) {
    readyPromise = (async () => {
      await init();
      return JSON.parse(warmup_assets());
    })().catch((err) => {
      readyPromise = null;
      throw err;
    });
  }
  return readyPromise;
}

function isFatalWasmError(err, msg) {
  if (typeof WebAssembly !== "undefined") {
    if (
      err instanceof WebAssembly.RuntimeError ||
      err instanceof WebAssembly.CompileError ||
      err instanceof WebAssembly.LinkError
    ) {
      return true;
    }
  }
  if (err instanceof RangeError) {
    return true;
  }
  return /unreachable|out of memory|memory access out of bounds|table index is out of bounds|recursive use of an object|null pointer/i.test(
    msg
  );
}

function yieldTick() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

async function runGameJob(id, payload, token) {
  const {
    gameIndex,
    playerSide,
    opponentId,
    p1Sets,
    p1Ppups,
    p1Relaxed,
    p2Sets,
    p2Ppups,
    p2Relaxed,
    battleSeed,
    agent0Seed,
    agent1Seed,
    turnLimit,
    battleIters,
    previewIters,
  } = payload;

  const match = new EvalMatch(
    JSON.stringify(p1Sets),
    JSON.stringify(p1Ppups || []),
    Boolean(p1Relaxed),
    JSON.stringify(p2Sets),
    JSON.stringify(p2Ppups || []),
    Boolean(p2Relaxed),
    playerSide >>> 0,
    battleSeed >>> 0,
    agent0Seed >>> 0,
    agent1Seed >>> 0,
    (turnLimit || 500) >>> 0,
    (battleIters || 0) >>> 0,
    (previewIters || 0) >>> 0
  );

  let slice = INITIAL_SLICE;
  let lastProgress = 0;
  try {
    while (true) {
      if (token !== activeRunToken) {
        self.postMessage({ id, ok: false, cancelled: true, error: "計測を中止しました。" });
        return;
      }
      const t0 = performance.now();
      const st = JSON.parse(match.step(slice >>> 0));
      const dt = performance.now() - t0;

      if (st.done) {
        self.postMessage({
          id,
          ok: true,
          result: {
            gameIndex,
            playerSide,
            opponentId,
            outcome: st.outcome,
            turns: st.turns,
          },
        });
        return;
      }

      if (dt > 0.5) {
        const scaled = Math.round((slice * TARGET_SLICE_MS) / dt);
        slice = Math.max(MIN_SLICE, Math.min(MAX_SLICE, scaled));
      } else {
        slice = Math.min(MAX_SLICE, slice * 2);
      }

      const now = performance.now();
      if (now - lastProgress >= PROGRESS_INTERVAL_MS) {
        lastProgress = now;
        self.postMessage({
          type: "progress",
          id,
          gameIndex,
          playerSide,
          opponentId,
          turn: st.turn,
          side: st.side,
          isPreview: Boolean(st.isPreview),
          iterations: st.iterations,
          target: st.target,
        });
      }
      await yieldTick();
    }
  } finally {
    try {
      match.free();
    } catch (_) {}
  }
}

self.onmessage = async (event) => {
  const { id, type, payload } = event.data || {};
  try {
    if (type === "cancel") {
      activeRunToken++;
      self.postMessage({ id, ok: true, result: { cancelled: true } });
      return;
    }

    if (fatalError) {
      self.postMessage({ id, ok: false, fatal: true, error: fatalError });
      return;
    }

    if (type === "warmup") {
      const info = await ensureReady();
      self.postMessage({
        id,
        ok: true,
        result: { ...info, workerSchemaVersion: WORKER_SCHEMA_VERSION },
      });
      return;
    }

    await ensureReady();

    if (type === "defaultOpponents") {
      const data = JSON.parse(eval_default_opponents());
      self.postMessage({ id, ok: true, result: data });
      return;
    }

    if (type === "validateTeam") {
      const format = payload && payload.format === "sets" ? "sets" : "js_mons";
      const inputJson =
        typeof (payload && payload.inputJson) === "string"
          ? payload.inputJson
          : JSON.stringify(payload && payload.data);
      const res = JSON.parse(eval_validate_team(inputJson, format));
      self.postMessage({ id, ok: true, result: res });
      return;
    }

    if (type === "runGame") {
      const token = ++activeRunToken;
      await runGameJob(id, payload, token);
      return;
    }

    throw new Error(`未対応のワーカー要求です: ${type}`);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    const fatal = isFatalWasmError(err, msg);
    if (fatal) {
      activeRunToken++;
      readyPromise = null;
      fatalError = msg;
    }
    self.postMessage({ id, ok: false, fatal, error: msg });
  }
};
