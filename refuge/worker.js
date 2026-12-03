// Web Worker running nc2000-engine (castle-free) + nc2000-bot (BlindAgent) in WASM.
import init, { RefugeSession, warmup_assets } from "./pkg/refuge_wasm.js";

let readyPromise = null;
let session = null;

async function ensureReady() {
  if (!readyPromise) {
    readyPromise = (async () => {
      await init();
      return JSON.parse(warmup_assets());
    })();
  }
  return readyPromise;
}

self.onmessage = async (event) => {
  const { id, type, payload } = event.data || {};
  try {
    if (type === "warmup") {
      const info = await ensureReady();
      self.postMessage({ id, ok: true, result: info });
      return;
    }

    await ensureReady();

    if (type === "newMatch") {
      if (session) {
        try {
          session.free();
        } catch (_) {}
        session = null;
      }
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
      if (!session) throw new Error("no active WASM match session");
      const t0 = performance.now();
      const [p1, p2, p3] = payload.order1Based;
      const snap = JSON.parse(session.select_teams(p1, p2, p3));
      const thinkMs = Math.round(performance.now() - t0);
      self.postMessage({ id, ok: true, result: { snapshot: snap, thinkMs } });
      return;
    }

    if (type === "submitOption") {
      if (!session) throw new Error("no active WASM match session");
      const t0 = performance.now();
      const snap = JSON.parse(session.submit_option(payload.optionValue));
      const thinkMs = Math.round(performance.now() - t0);
      let protocolLog = null;
      if (snap.phase === "FINISHED" || snap.turn >= 1) {
        protocolLog = JSON.parse(session.export_protocol_log());
      }
      self.postMessage({ id, ok: true, result: { snapshot: snap, thinkMs, protocolLog } });
      return;
    }

    throw new Error(`unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err && err.message ? err.message : String(err),
    });
  }
};
