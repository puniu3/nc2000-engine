// Web Worker running symmetric nc2000-engine (castle-free) + nc2000-bot (BlindAgent)
// party strength evaluation matches in WASM.
import init, {
  EvalAnalyzer,
  EvalMatch,
  eval_default_opponents,
  eval_render_log_html,
  eval_replay_scenes,
  eval_validate_team,
  warmup_assets,
} from "./pkg/refuge_wasm.js";

const WORKER_SCHEMA_VERSION = 4;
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
  // Application errors returned from Rust via `Result::Err(JsValue::from_str(...))`
  // arrive as plain JS strings and are always recoverable.
  if (typeof err === "string") {
    return false;
  }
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
            battleSeed: battleSeed >>> 0,
            agent0Seed: agent0Seed >>> 0,
            agent1Seed: agent1Seed >>> 0,
            seedStr: st.seedStr || null,
            outcome: st.outcome,
            turns: st.turns,
            selections: st.selections || null,
            winRateTrace: Array.isArray(st.winRateTrace) ? st.winRateTrace : [],
            rounds: Array.isArray(st.rounds) ? st.rounds : [],
            kifu: st.kifu || null,
            log: Array.isArray(st.log) ? st.log : [],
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

async function runAnalyzeJob(id, payload, token) {
  const {
    spec,
    targetRound,
    side,
    openInfo,
    iterations,
    seedWord,
    linePlies,
    lineSeed,
  } = payload || {};
  const specJson = typeof spec === "string" ? spec : JSON.stringify(spec || {});
  const effectiveSeed =
    seedWord === undefined || seedWord === null ? 1 : seedWord >>> 0;
  const effectiveLineSeed =
    lineSeed === undefined || lineSeed === null ? 1 : lineSeed >>> 0;
  const analyzer = new EvalAnalyzer(
    specJson,
    (targetRound || 0) >>> 0,
    (side || 0) >>> 0,
    Boolean(openInfo),
    (iterations || 30000) >>> 0,
    effectiveSeed
  );

  let slice = INITIAL_SLICE;
  let lastProgress = 0;
  try {
    while (true) {
      if (token !== activeRunToken) {
        self.postMessage({ id, ok: false, cancelled: true, error: "解析を中止しました。" });
        return;
      }
      const t0 = performance.now();
      const st = JSON.parse(analyzer.step(slice >>> 0));
      const dt = performance.now() - t0;

      if (st.done) {
        const report = JSON.parse(
          analyzer.report(
            (linePlies === undefined ? 6 : linePlies) >>> 0,
            effectiveLineSeed
          )
        );
        self.postMessage({ id, ok: true, result: report });
        return;
      }

      if (dt > 0.5) {
        const scaled = Math.round((slice * TARGET_SLICE_MS) / dt);
        slice = Math.max(MIN_SLICE, Math.min(MAX_SLICE, scaled));
      } else {
        slice = Math.min(MAX_SLICE, slice * 2);
      }

      const now = performance.now();
      if (now - lastProgress >= 200) {
        lastProgress = now;
        self.postMessage({
          type: "progress",
          kind: "analyze",
          id,
          iterations: st.iterations,
          target: st.target,
          turn: st.turn,
          round: st.round,
          side: st.side,
        });
      }
      await yieldTick();
    }
  } finally {
    try {
      analyzer.free();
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

    if (type === "renderLogHtml") {
      const logJson =
        typeof (payload && payload.logJson) === "string"
          ? payload.logJson
          : JSON.stringify((payload && payload.log) || []);
      const html = eval_render_log_html(
        logJson,
        (payload && payload.p1Name) || "1P",
        (payload && payload.p2Name) || "2P"
      );
      self.postMessage({ id, ok: true, result: { html } });
      return;
    }

    if (type === "renderLogsHtmlBatch") {
      const items = Array.isArray(payload && payload.items) ? payload.items : [];
      const out = [];
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const html = eval_render_log_html(
          JSON.stringify(it.log || []),
          it.p1Name || "1P",
          it.p2Name || "2P"
        );
        out.push({ gameIndex: it.gameIndex, html });
      }
      self.postMessage({ id, ok: true, result: { items: out } });
      return;
    }

    if (type === "replayScenes") {
      const specJson =
        typeof (payload && payload.specJson) === "string"
          ? payload.specJson
          : JSON.stringify(payload || {});
      const data = JSON.parse(eval_replay_scenes(specJson));
      self.postMessage({ id, ok: true, result: data });
      return;
    }

    if (type === "analyzeScene") {
      const token = ++activeRunToken;
      await runAnalyzeJob(id, payload, token);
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
