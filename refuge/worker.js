// Web Worker running nc2000-engine (castle-free) + nc2000-bot (BlindAgent) in WASM.
import init, { RefugeSession, WasmSearchWorker, warmup_assets } from "./pkg/refuge_wasm.js";

const WORKER_SCHEMA_VERSION = 5;
const PONDER_TARGET_SLICE_MS = 35;
const PONDER_INITIAL_SLICE = 256;
const PONDER_MIN_SLICE = 64;
const PONDER_MAX_SLICE = 8192;
const PARALLEL_PONDER_INITIAL_SIMS = 8192;
const PARALLEL_PONDER_MIN_SIMS = 2048;
const PARALLEL_PONDER_MAX_SIMS = 65536;
const HELPER_READY_TIMEOUT_MS = 4000;

let readyPromise = null;
let session = null;
let activeMatchId = null;

let ponderTimer = null;
let ponderToken = 0;
let ponderWanted = false;
let ponderSliceIters = PONDER_INITIAL_SLICE;
let ponderParallelSims = PARALLEL_PONDER_INITIAL_SIMS;
let ponderState = { active: false, done: false, iterations: 0, target: 0, isPreview: false };
let fatalPonderError = null;

// Multi-worker parallel search pool (connected via MessageChannel from wasm-backend.js).
let readyHelpers = [];
let pendingHelpersPromise = null;
let localSearchWorker = null;
let activeParallelHelpers = [];
let inFlightParallel = null;
let nextHelperRpcId = 1;

function removeHelper(helper) {
  const idx = readyHelpers.indexOf(helper);
  if (idx !== -1) readyHelpers.splice(idx, 1);
  const aidx = activeParallelHelpers.indexOf(helper);
  if (aidx !== -1) activeParallelHelpers.splice(aidx, 1);
  for (const entry of helper.pending.values()) {
    entry.reject(new Error("search helper disconnected"));
  }
  helper.pending.clear();
  try {
    helper.port.close();
  } catch (_) {}
}

function attachHelperPorts(ports) {
  if (!Array.isArray(ports) || ports.length === 0) return;
  const readyWaiters = [];
  for (let i = 0; i < ports.length; i++) {
    const port = ports[i];
    const helper = { port, ready: false, pending: new Map() };
    const waiter = new Promise((resolve) => {
      let settled = false;
      const finish = (ok) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (ok) {
          helper.ready = true;
          readyHelpers.push(helper);
        } else {
          removeHelper(helper);
        }
        resolve(ok);
      };
      const timer = setTimeout(() => finish(false), HELPER_READY_TIMEOUT_MS);
      port.onmessage = (ev) => {
        const msg = ev && ev.data ? ev.data : {};
        if (msg.type === "ready") {
          finish(Boolean(msg.ok) && msg.schemaVersion === WORKER_SCHEMA_VERSION);
          return;
        }
        const entry = helper.pending.get(msg.id);
        if (!entry) return;
        helper.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg);
        } else {
          entry.reject(new Error(msg.error || "search helper error"));
        }
      };
      port.onmessageerror = () => {
        finish(false);
        removeHelper(helper);
      };
      if (typeof port.start === "function") {
        port.start();
      }
    });
    readyWaiters.push(waiter);
  }
  pendingHelpersPromise = Promise.all(readyWaiters).then(() => {
    pendingHelpersPromise = null;
  });
}

function callHelper(helper, type, payload, transfer) {
  return new Promise((resolve, reject) => {
    if (!helper.ready) {
      reject(new Error("search helper not ready"));
      return;
    }
    const id = nextHelperRpcId++;
    helper.pending.set(id, { resolve, reject });
    try {
      if (transfer && transfer.length > 0) {
        helper.port.postMessage({ id, type, payload }, transfer);
      } else {
        helper.port.postMessage({ id, type, payload });
      }
    } catch (err) {
      helper.pending.delete(id);
      removeHelper(helper);
      reject(err);
    }
  });
}

function ensureLocalSearchWorker() {
  if (!localSearchWorker && typeof WasmSearchWorker === "function") {
    localSearchWorker = new WasmSearchWorker();
  }
  return localSearchWorker;
}

function canUseParallel() {
  return Boolean(
    session &&
      typeof session.parallel_prepare === "function" &&
      typeof WasmSearchWorker === "function" &&
      (readyHelpers.length > 0 || pendingHelpersPromise !== null)
  );
}

async function drainInFlightParallel() {
  const inflight = inFlightParallel;
  if (inflight) {
    try {
      await inflight;
    } catch (_) {}
  }
}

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
  ponderParallelSims = PARALLEL_PONDER_INITIAL_SIMS;
  ponderState = { active: false, done: false, iterations: 0, target: 0, isPreview: false };
  activeParallelHelpers = [];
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

async function dispatchPreviewTasksWorkSteal(tasks, helpers, localW) {
  const totalW = 1 + helpers.length;
  if (tasks.length <= totalW) {
    const helperPromises = [];
    const localTasks = [];
    for (let i = 0; i < tasks.length; i++) {
      if (i === 0) {
        localTasks.push(tasks[i]);
      } else {
        const h = helpers[i - 1];
        helperPromises.push(
          callHelper(h, "runPreviewBatch", { tasksJson: JSON.stringify([tasks[i]]) }).then(
            (r) => r.resultJson
          )
        );
      }
    }
    const localJson = localTasks.length > 0 ? localW.run_preview_batch(JSON.stringify(localTasks)) : "[]";
    const helperJsons = await Promise.all(helperPromises);
    return mergeJsonArrays(localJson, helperJsons);
  }

  let cursor = 0;
  const helperChunk = Math.max(2, Math.min(16, Math.ceil(tasks.length / (totalW * 4))));
  const localChunk = Math.max(1, Math.min(6, Math.ceil(helperChunk / 3)));
  const outParts = [];

  const nextSlice = (sz) => {
    if (cursor >= tasks.length) return null;
    const start = cursor;
    cursor = Math.min(tasks.length, start + sz);
    return tasks.slice(start, cursor);
  };

  const helperLoops = helpers.map(async (h) => {
    while (true) {
      const slice = nextSlice(helperChunk);
      if (!slice) break;
      const r = await callHelper(h, "runPreviewBatch", { tasksJson: JSON.stringify(slice) });
      outParts.push(r.resultJson);
    }
  });

  const localLoop = (async () => {
    // Yield via timer queue so all helper postMessages flush and cross-thread IPC replies are never starved.
    await new Promise((resolve) => setTimeout(resolve, 0));
    while (true) {
      const slice = nextSlice(localChunk);
      if (!slice) break;
      outParts.push(localW.run_preview_batch(JSON.stringify(slice)));
      if (cursor < tasks.length) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }
  })();

  await Promise.all([...helperLoops, localLoop]);
  return mergeJsonArrays("[]", outParts);
}

function mergeJsonArrays(firstJson, moreJsons) {
  const parts = [];
  const pushInner = (s) => {
    if (!s || s.length <= 2) return;
    const trimmed = s.trim();
    if (trimmed.length > 2 && trimmed[0] === "[" && trimmed[trimmed.length - 1] === "]") {
      parts.push(trimmed.slice(1, -1));
    }
  };
  pushInner(firstJson);
  for (let i = 0; i < moreJsons.length; i++) {
    pushInner(moreJsons[i]);
  }
  return `[${parts.join(",")}]`;
}

async function runParallelWaveStep(maxSims, tokenOrNull) {
  if (pendingHelpersPromise) {
    await pendingHelpersPromise;
  }
  if (!session || readyHelpers.length === 0) {
    return { fallbackSerial: true };
  }
  if (tokenOrNull !== null && tokenOrNull !== ponderToken) {
    return { cancelled: true };
  }
  const localW = ensureLocalSearchWorker();
  if (!localW) {
    return { fallbackSerial: true };
  }

  const prep = JSON.parse(session.parallel_prepare(1 + readyHelpers.length));
  if (prep.kind === "none") {
    ponderState = {
      active: false,
      done: true,
      iterations: 0,
      target: 0,
      isPreview: false,
    };
    return { done: true, active: false, state: ponderState };
  }
  if (prep.kind === "done") {
    ponderState = {
      active: Boolean(prep.active),
      done: true,
      iterations: prep.iterations || 0,
      target: prep.target || 0,
      isPreview: Boolean(prep.isPreview),
    };
    return { done: true, active: ponderState.active, state: ponderState };
  }
  if (prep.kind !== "preview" && prep.kind !== "battle") {
    return { fallbackSerial: true };
  }

  if (!prep.alreadyInitialized) {
    const initBytes = session.parallel_init_bytes();
    if (prep.kind === "preview") {
      activeParallelHelpers = readyHelpers.slice();
      const helperInits = activeParallelHelpers.map((h) => {
        const copy = initBytes.slice();
        return callHelper(h, "initPreview", { bytes: copy.buffer }, [copy.buffer]);
      });
      localW.init_preview(initBytes);
      await Promise.all(helperInits);
    } else {
      const plans = Array.isArray(prep.plans) ? prep.plans : [];
      if (plans.length <= 1) {
        return { fallbackSerial: true };
      }
      const needHelpers = Math.min(readyHelpers.length, plans.length - 1);
      activeParallelHelpers = readyHelpers.slice(0, needHelpers);
      const helperInits = activeParallelHelpers.map((h, idx) => {
        const copy = initBytes.slice();
        return callHelper(
          h,
          "initBattle",
          { bytes: copy.buffer, planJson: JSON.stringify(plans[idx + 1]) },
          [copy.buffer]
        );
      });
      localW.init_battle(initBytes, JSON.stringify(plans[0]));
      await Promise.all(helperInits);
    }
  }

  if (tokenOrNull !== null && tokenOrNull !== ponderToken) {
    return { cancelled: true };
  }

  const step = JSON.parse(session.parallel_next_step(maxSims >>> 0));
  if (step.done) {
    ponderState = {
      active: Boolean(step.active),
      done: true,
      iterations: step.iterations || 0,
      target: step.target || 0,
      isPreview: Boolean(step.isPreview),
    };
    return { done: true, active: ponderState.active, state: ponderState };
  }

  let mergedResultsJson;
  if (step.kind === "preview") {
    const tasks = Array.isArray(step.tasks) ? step.tasks : [];
    mergedResultsJson = await dispatchPreviewTasksWorkSteal(tasks, activeParallelHelpers, localW);
  } else {
    const cmds = Array.isArray(step.cmds) ? step.cmds : [];
    const helperRuns = [];
    for (let i = 1; i < cmds.length && i - 1 < activeParallelHelpers.length; i++) {
      helperRuns.push(
        callHelper(activeParallelHelpers[i - 1], "runBattleWave", {
          cmdJson: JSON.stringify(cmds[i]),
        }).then((r) => r.resultJson)
      );
    }
    const localOut = localW.run_battle_wave(JSON.stringify(cmds[0]));
    const helperOuts = await Promise.all(helperRuns);
    mergedResultsJson = `[${[localOut, ...helperOuts].join(",")}]`;
  }

  if (!session) {
    return { cancelled: true };
  }
  const st = JSON.parse(session.parallel_ingest_step(mergedResultsJson));
  ponderState = st;
  return { done: Boolean(st.done || !st.active), active: Boolean(st.active), state: st };
}

async function runPonderParallelSlice(token) {
  const t0 = performance.now();
  try {
    const res = await runParallelWaveStep(ponderParallelSims, token);
    const dt = performance.now() - t0;
    if (res.fallbackSerial) {
      if (token === ponderToken && ponderWanted && session) {
        runPonderSerialSlice(token);
      }
      return;
    }
    if (res.cancelled || token !== ponderToken || !session) {
      return;
    }
    if (res.done || !res.active) {
      ponderWanted = false;
      return;
    }
    if (dt > 1.0) {
      const scaled = Math.round((ponderParallelSims * PONDER_TARGET_SLICE_MS) / dt);
      ponderParallelSims = Math.max(
        PARALLEL_PONDER_MIN_SIMS,
        Math.min(PARALLEL_PONDER_MAX_SIMS, scaled)
      );
    } else {
      ponderParallelSims = Math.min(PARALLEL_PONDER_MAX_SIMS, ponderParallelSims * 2);
    }
    schedulePonder(token);
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    const fatal = isFatalWasmError(err, msg);
    if (fatal) {
      resetPonderState();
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
    } else if (token === ponderToken && ponderWanted && session) {
      // Non-fatal helper hiccup: gracefully continue on single worker.
      schedulePonder(token);
    }
  }
}

function runPonderSerialSlice(token) {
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
  if (canUseParallel()) {
    const p = runPonderParallelSlice(token).finally(() => {
      if (inFlightParallel === p) inFlightParallel = null;
    });
    inFlightParallel = p;
    return;
  }
  runPonderSerialSlice(token);
}

async function finishPendingParallel() {
  await drainInFlightParallel();
  if (!canUseParallel() || ponderState.done) return;
  try {
    while (session) {
      const p = runParallelWaveStep(0, null).finally(() => {
        if (inFlightParallel === p) inFlightParallel = null;
      });
      inFlightParallel = p;
      const res = await p;
      if (res.done || res.fallbackSerial || res.cancelled) break;
    }
  } catch (err) {
    const msg = err && err.message ? err.message : String(err);
    if (isFatalWasmError(err, msg)) {
      throw err;
    }
    // Helper error during finish: fall through so session.select_teams/submit_option completes serially.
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
    if (type === "attachHelpers") {
      const ports =
        (event.data && Array.isArray(event.data.ports) && event.data.ports) ||
        event.ports ||
        [];
      attachHelperPorts(ports);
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
      stopPonder();
      await drainInFlightParallel();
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
    await drainInFlightParallel();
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
      await finishPendingParallel();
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
      await finishPendingParallel();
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
