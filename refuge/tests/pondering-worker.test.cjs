const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const read = name => readFileSync(path.join(__dirname, "..", name), "utf8");
const workerSource = read("worker.js").replace(/^import .*from "\.\/pkg\/refuge_wasm\.js";$/m, "");
const backendSource = read("wasm-backend.js");
const schemaVersion = vm.runInNewContext(backendSource + "\nRefugeBackend.EXPECTED_SCHEMA_VERSION");

function workerHarness({ ponder, previewTarget = 3000, finish = false } = {}) {
  const timers = new Map();
  const messages = [];
  const slices = [];
  const sessions = [];
  let now = 0;
  let nextTimer = 0;
  let nextRequest = 0;
  let listener = () => {};
  let onError = error => { throw error; };

  class RefugeSession {
    constructor(_botName, playerName) {
      this.playerName = playerName;
      this.phase = "PREVIEW";
      this.iterations = 0;
      sessions.push(this);
    }
    snapshot() { return JSON.stringify({ phase: this.phase, turn: 1, playerName: this.playerName }); }
    get_turn_logs() { return "[]"; }
    export_protocol_log() { return "[]"; }
    free() { this.freed = true; }
    select_teams() {
      this.iterations = 0;
      this.phase = "INPUT";
      return this.snapshot();
    }
    submit_option(option) {
      if (option === "invalid") throw new Error("illegal option");
      this.phase = finish ? "FINISHED" : "CHANGE";
      this.iterations = 0;
      return this.snapshot();
    }
    ponder_step(budget) {
      assert.ok(!this.freed, "timer called a freed WASM session");
      slices.push({ session: this, phase: this.phase, budget });
      if (ponder) return ponder.call(this, budget, duration => { now += duration; });
      const target = this.phase === "PREVIEW" ? previewTarget : 900;
      this.iterations = Math.min(target, this.iterations + budget);
      now += 35;
      return JSON.stringify({
        active: true, done: this.iterations === target, iterations: this.iterations,
        target, isPreview: this.phase === "PREVIEW",
      });
    }
  }
  const scope = {
    WebAssembly,
    RefugeSession,
    init: async () => {},
    warmup_assets: () => JSON.stringify({
      ok: true,
      schemaVersion,
      policyEpoch: "policy-v13",
      castlePolicyEpoch: "castle-policy-v13",
      battleAdaptiveCap: 243000,
      previewIters: 720000,
    }),
    performance: { now: () => now },
    self: { postMessage(message) { messages.push(message); listener(message); } },
    setTimeout(fn) { const id = ++nextTimer; timers.set(id, fn); return id; },
    clearTimeout(id) { timers.delete(id); },
  };
  vm.runInNewContext(workerSource, scope, { filename: "worker.js" });

  async function call(type, payload = {}) {
    const id = --nextRequest;
    await scope.self.onmessage({ data: { id, type, payload } });
    const reply = messages.find(message => message.id === id);
    assert.ok(reply, `no reply to ${type}`);
    return reply;
  }

  function tick() {
    assert.equal(timers.size, 1, "expected exactly one queued ponder slice");
    const [id, run] = timers.entries().next().value;
    timers.delete(id);
    try {
      run();
    } catch (error) {
      onError(error);
    }
  }

  return {
    call, tick, timers, slices, sessions,
    setListeners(message, error) { listener = message; onError = error; },
    postMessage(data) { return scope.self.onmessage({ data }); },
  };
}

test("ponder slices survive queries and validation errors and report only the consumed phase", async () => {
  const worker = workerHarness({ finish: true });
  await worker.call("newMatch", { matchId: 1 });
  worker.tick();
  const preview = await worker.call("getPonderStatus", { matchId: 1 });
  assert.equal(preview.result.iterations, 256);
  assert.equal(preview.result.isPreview, true);
  assert.equal((await worker.call("getTurnLogs", { matchId: 1 })).ok, true);
  const invalidPick = await worker.call("selectTeams", { matchId: 1, order1Based: [0, 1, 2] });
  assert.equal(invalidPick.ok, false);
  assert.equal(invalidPick.fatal, false);
  assert.equal((await worker.call("getPonderStatus", { matchId: 1 })).result.iterations, 256);
  worker.tick();
  const pick = await worker.call("selectTeams", { matchId: 1, order1Based: [1, 2, 3] });
  assert.equal(pick.result.ponderedIters, 512);

  assert.equal((await worker.call("getPonderStatus", { matchId: 1 })).result.iterations, 0);
  worker.tick();
  const invalidMove = await worker.call("submitOption", { matchId: 1, optionValue: "invalid" });
  assert.equal(invalidMove.ok, false);
  assert.equal(invalidMove.fatal, false);
  worker.tick();
  const move = await worker.call("submitOption", { matchId: 1, optionValue: "W1" });
  assert.equal(move.result.ponderedIters, 512);
  assert.equal(move.result.snapshot.phase, "FINISHED");
  assert.equal(worker.timers.size, 0);
  assert.equal((await worker.call("getPonderStatus", { matchId: 1 })).result.iterations, 0);
  assert.equal(worker.timers.size, 0, "a query restarted pondering after FINISHED");
});

test("superseding or closing a match cancels queued work from its session", async () => {
  const worker = workerHarness();
  await worker.call("newMatch", { matchId: 1, playerName: "old" });
  worker.tick();
  await worker.call("newMatch", { matchId: 2, playerName: "current" });
  const [old, current] = worker.sessions;
  assert.equal(old.freed, true);
  assert.equal((await worker.call("closeMatch", { matchId: 1 })).result.stale, true);
  assert.equal((await worker.call("getPonderStatus", { matchId: 1 })).ok, false);
  worker.tick();
  assert.equal(worker.slices.at(-1).session, current);
  assert.equal(worker.slices.at(-1).budget, 256);
  assert.equal((await worker.call("closeMatch", { matchId: 2 })).result.closed, true);
  assert.equal(current.freed, true);
  assert.equal(worker.timers.size, 0);
  assert.equal((await worker.call("getPonderStatus", { matchId: 2 })).ok, false);
});

test("slice timing obeys both clamps and stops after a completed decision", async () => {
  const worker = workerHarness({
    ponder(budget, advance) {
      this.iterations += budget;
      advance(this.iterations === 256 ? 1000 : 0.6);
      return JSON.stringify({
        active: true, done: this.iterations > 5000, iterations: this.iterations,
        target: 20000, isPreview: true,
      });
    },
  });
  await worker.call("newMatch");
  for (let i = 0; i < 4; i++) worker.tick();
  assert.deepEqual(worker.slices.map(slice => slice.budget), [256, 64, 3733, 8192]);
  assert.equal((await worker.call("getPonderStatus")).result.done, true);
  assert.equal(worker.timers.size, 0, "a query restarted completed pondering");
});

test("a player-only forced switch stops background work", async () => {
  const worker = workerHarness({
    ponder(budget) {
      const waiting = this.phase === "CHANGE";
      return JSON.stringify({
        active: !waiting, done: true, iterations: waiting ? 0 : budget,
        target: waiting ? 0 : budget, isPreview: this.phase === "PREVIEW",
      });
    },
  });
  await worker.call("newMatch");
  await worker.call("selectTeams", { order1Based: [1, 2, 3] });
  await worker.call("submitOption", { optionValue: "W1" });
  worker.tick();
  const status = await worker.call("getPonderStatus");
  assert.equal(status.result.active, false);
  assert.equal(status.result.iterations, 0);
  assert.equal(worker.timers.size, 0);
});

function connectBackend(worker) {
  class Worker {
    constructor() {
      worker.setListeners(data => this.onmessage({ data }), error => this.onerror(error));
    }
    postMessage(message) { void worker.postMessage(message); }
    terminate() { this.terminated = true; }
  }
  const browser = vm.createContext({ Worker, setTimeout, clearTimeout });
  vm.runInContext(backendSource, browser);
  return browser.RefugeBackend;
}

test("a fatal background WASM trap invalidates backend readiness before the next RPC", async () => {
  const worker = workerHarness({
    ponder() { throw new WebAssembly.RuntimeError("unreachable"); },
  });
  const backend = connectBackend(worker);
  assert.equal((await backend.warmup()).mode, "wasm");
  const team = require("../data.js").rentals[0].mons;
  await backend.createMatch("AlphaRed", "Trainer", team);
  worker.tick();
  await Promise.resolve();
  assert.equal(worker.timers.size, 0);
  assert.equal(backend.getStatus().mode, "error", "backend still advertised a dead worker as ready");
});
