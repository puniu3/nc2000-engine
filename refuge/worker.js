// Web Worker running nc2000-engine (castle-free) + nc2000-bot (BlindAgent) in WASM.
import init, { RefugeSession, warmup_assets } from "./pkg/refuge_wasm.js";

const WORKER_SCHEMA_VERSION = 5;
const PONDER_TARGET_SLICE_MS = 35;
const PONDER_INITIAL_SLICE = 256;
const PONDER_MIN_SLICE = 64;
const PONDER_MAX_SLICE = 8192;

let readyPromise = null;
let session = null;
let activeMatchId = null;

let ponderTimer = null;
let ponderToken = 0;
let ponderWanted = false;
let ponderSliceIters = PONDER_INITIAL_SLICE;
let ponderState = { active: false, done: false, iterations: 0, target: 0, isPreview: false };
let fatalPonderError = null;

function stopPonder() {
  ponderToken++;
  if (ponderTimer !== null) {
    clearTimeout(ponderTimer);
    ponderTimer = null;
  }
}

function resetPonderState() {
  stopPonder();
  ponderWanted = false;
  ponderSliceIters = PONDER_INITIAL_SLICE;
  ponderState = { active: false, done: false, iterations: 0, target: 0, isPreview: false };
}

function shouldPonderPhase(phase) {
  return phase === "PREVIEW" || phase === "INPUT" || phase === "CHANGE";
}

function schedulePonder(token) {
  if (
    token !== ponderToken ||
    !ponderWanted ||
    !session ||
    typeof session.ponder_step !== "function"
  ) {
    return;
  }
  ponderTimer = setTimeout(() => runPonderSlice(token), 0);
}

function beginPonderForPhase(phase) {
  resetPonderState();
  if (!session || !shouldPonderPhase(phase) || typeof session.ponder_step !== "function") {
    return;
  }
  ponderWanted = true;
  schedulePonder(ponderToken);
}

function resumePonderIfWanted() {
  if (!ponderWanted || !session || ponderState.done || typeof session.ponder_step !== "function") {
    return;
  }
  schedulePonder(ponderToken);
}

function runPonderSlice(token) {
  ponderTimer = null;
  if (
    token !== ponderToken ||
    !ponderWanted ||
    !session ||
    typeof session.ponder_step !== "function"
  ) {
    return;
  }
  const t0 = performance.now();
  try {
    const raw = session.ponder_step(ponderSliceIters >>> 0);
    const dt = performance.now() - t0;
    if (token !== ponderToken || !session) {
      return;
    }
    const st = JSON.parse(raw);
    ponderState = st;
    if (st.done || !st.active) {
      ponderWanted = false;
      return;
    }
    if (dt > 0.5) {
      const scaled = Math.round((ponderSliceIters * PONDER_TARGET_SLICE_MS) / dt);
      ponderSliceIters = Math.max(PONDER_MIN_SLICE, Math.min(PONDER_MAX_SLICE, scaled));
    } else {
      ponderSliceIters = Math.min(PONDER_MAX_SLICE, ponderSliceIters * 2);
    }
    schedulePonder(token);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    const fatal = isFatalWasmError(err, msg);
    resetPonderState();
    if (fatal) {
      session = null;
      activeMatchId = null;
      readyPromise = null;
      fatalPonderError = msg;
      self.postMessage({
        type: "fatal",
        ok: false,
        fatal: true,
        error: msg,
      });
    }
  }
}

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

function disposeSession() {
  resetPonderState();
  if (session) {
    try {
      session.free();
    } catch (_) {}
    session = null;
  }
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

function ensureMatchingSession(payload) {
  if (!session) throw new Error("対戦セッションが開始されていません。");
  if (
    payload &&
    payload.matchId !== undefined &&
    activeMatchId !== null &&
    payload.matchId !== activeMatchId
  ) {
    throw new Error("この対戦は既に終了しています。");
  }
}

self.onmessage = async (event) => {
  const { id, type, payload } = event.data || {};
  try {
    if (type === "closeMatch") {
      if (
        payload &&
        payload.matchId !== undefined &&
        activeMatchId !== null &&
        payload.matchId !== activeMatchId
      ) {
        self.postMessage({ id, ok: true, result: { closed: false, stale: true } });
        return;
      }
      disposeSession();
      activeMatchId = null;
      self.postMessage({ id, ok: true, result: { closed: true } });
      return;
    }

    if (fatalPonderError) {
      self.postMessage({
        id,
        ok: false,
        fatal: true,
        error: fatalPonderError,
      });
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

    stopPonder();
    await ensureReady();

    if (type === "newMatch") {
      disposeSession();
      activeMatchId =
        payload && payload.matchId !== undefined ? payload.matchId : null;
      const {
        botName,
        playerName,
        playerMons,
        botMons,
        botTeamId,
        seedLo,
        seedHi,
        battleIters,
        previewIters,
        rematchHistory,
      } = payload;
      const botMonsJson =
        Array.isArray(botMons) && botMons.length > 0 ? JSON.stringify(botMons) : undefined;
      const botTeamIdArg =
        typeof botTeamId === "string" && botTeamId.trim().length > 0
          ? botTeamId.trim()
          : undefined;
      session = new RefugeSession(
        botName,
        playerName,
        JSON.stringify(playerMons),
        seedLo >>> 0,
        seedHi >>> 0,
        battleIters >>> 0,
        previewIters >>> 0,
        botMonsJson,
        botTeamIdArg
      );
      let rematchInstalled = false;
      if (Array.isArray(rematchHistory) && rematchHistory.length > 0) {
        rematchInstalled = session.set_rematch_history(JSON.stringify(rematchHistory));
      }
      const snap = JSON.parse(session.snapshot());
      self.postMessage({ id, ok: true, result: { snapshot: snap, rematchInstalled } });
      beginPonderForPhase(snap.phase);
      return;
    }

    if (type === "selectTeams") {
      ensureMatchingSession(payload);
      const order = payload && payload.order1Based;
      if (
        !Array.isArray(order) ||
        order.length !== 3 ||
        !order.every((n) => typeof n === "number" && Number.isInteger(n) && n >= 1 && n <= 6)
      ) {
        throw new Error("選出する3匹を正しく指定してください。");
      }
      const ponderedIters = ponderState.iterations;
      const t0 = performance.now();
      const [p1, p2, p3] = order;
      const snap = JSON.parse(session.select_teams(p1, p2, p3));
      const thinkMs = Math.round(performance.now() - t0);
      resetPonderState();
      self.postMessage({ id, ok: true, result: { snapshot: snap, thinkMs, ponderedIters } });
      beginPonderForPhase(snap.phase);
      return;
    }

    if (type === "submitOption") {
      ensureMatchingSession(payload);
      const ponderedIters = ponderState.iterations;
      const t0 = performance.now();
      const snap = JSON.parse(session.submit_option(String(payload.optionValue)));
      const thinkMs = Math.round(performance.now() - t0);
      resetPonderState();
      let protocolLog = null;
      if (snap.phase === "FINISHED" || snap.turn === 3) {
        protocolLog = JSON.parse(session.export_protocol_log());
      }
      self.postMessage({
        id,
        ok: true,
        result: { snapshot: snap, thinkMs, ponderedIters, protocolLog },
      });
      beginPonderForPhase(snap.phase);
      return;
    }

    if (type === "getTurnLogs") {
      ensureMatchingSession(payload);
      const turnLogs = JSON.parse(session.get_turn_logs());
      self.postMessage({ id, ok: true, result: { turnLogs } });
      resumePonderIfWanted();
      return;
    }

    if (type === "getPonderStatus") {
      ensureMatchingSession(payload);
      self.postMessage({ id, ok: true, result: { ...ponderState } });
      resumePonderIfWanted();
      return;
    }

    throw new Error(`unknown worker message type: ${type}`);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    const fatal = isFatalWasmError(err, msg);
    if (fatal) {
      resetPonderState();
      session = null;
      activeMatchId = null;
      readyPromise = null;
      fatalPonderError = msg;
    } else {
      resumePonderIfWanted();
    }
    self.postMessage({
      id,
      ok: false,
      fatal,
      error: msg,
    });
  }
};
