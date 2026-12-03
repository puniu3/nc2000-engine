// Web Worker running nc2000-engine (castle-free) + nc2000-bot (BlindAgent) in WASM.
import init, { RefugeSession, warmup_assets } from "./pkg/refuge_wasm.js";

let readyPromise = null;
let session = null;
let activeMatchId = null;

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
    if (type === "warmup") {
      const info = await ensureReady();
      self.postMessage({ id, ok: true, result: info });
      return;
    }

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

    await ensureReady();

    if (type === "newMatch") {
      disposeSession();
      activeMatchId =
        payload && payload.matchId !== undefined ? payload.matchId : null;
      const {
        botName,
        playerName,
        playerMons,
        seedLo,
        seedHi,
        battleIters,
        previewIters,
        prevProtocolLog,
      } = payload;
      session = new RefugeSession(
        botName,
        playerName,
        JSON.stringify(playerMons),
        seedLo >>> 0,
        seedHi >>> 0,
        battleIters >>> 0,
        previewIters >>> 0
      );
      let rematchInstalled = false;
      if (Array.isArray(prevProtocolLog) && prevProtocolLog.length > 0) {
        rematchInstalled = session.set_rematch_log(JSON.stringify(prevProtocolLog));
      }
      const snap = JSON.parse(session.snapshot());
      self.postMessage({ id, ok: true, result: { snapshot: snap, rematchInstalled } });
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
      const t0 = performance.now();
      const [p1, p2, p3] = order;
      const snap = JSON.parse(session.select_teams(p1, p2, p3));
      const thinkMs = Math.round(performance.now() - t0);
      self.postMessage({ id, ok: true, result: { snapshot: snap, thinkMs } });
      return;
    }

    if (type === "submitOption") {
      ensureMatchingSession(payload);
      const t0 = performance.now();
      const snap = JSON.parse(session.submit_option(String(payload.optionValue)));
      const thinkMs = Math.round(performance.now() - t0);
      let protocolLog = null;
      if (snap.phase === "FINISHED" || snap.turn === 3) {
        protocolLog = JSON.parse(session.export_protocol_log());
      }
      self.postMessage({ id, ok: true, result: { snapshot: snap, thinkMs, protocolLog } });
      return;
    }

    if (type === "getTurnLogs") {
      ensureMatchingSession(payload);
      const turnLogs = JSON.parse(session.get_turn_logs());
      self.postMessage({ id, ok: true, result: { turnLogs } });
      return;
    }

    throw new Error(`unknown worker message type: ${type}`);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    const fatal = isFatalWasmError(err, msg);
    if (fatal) {
      session = null;
      activeMatchId = null;
      readyPromise = null;
    }
    self.postMessage({
      id,
      ok: false,
      fatal,
      error: msg,
    });
  }
};
