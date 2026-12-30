// Adversarial tests for the browser-side Refuge rematch history store in
// wasm-backend.js (roster-keyed localStorage + newMatch rematchHistory payload).
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const KEY = "nc2000_refuge_rematch_logs_v1";
const read = name => readFileSync(path.resolve(__dirname, "..", name), "utf8");

function harness(initial) {
  const store = new Map(initial === undefined ? [] : [[KEY, JSON.stringify(initial)]]);
  const clock = { now: 1_000_000 };
  const requests = [];
  const pendingReplies = [];
  class Worker {
    postMessage(message) {
      requests.push(message);
      const respond = result => queueMicrotask(() => this.onmessage({ data: { id: message.id, ok: true, result } }));
      if (message.type === "warmup") {
        respond({
          ok: true,
          schemaVersion: api.EXPECTED_SCHEMA_VERSION,
          workerSchemaVersion: api.EXPECTED_SCHEMA_VERSION,
          policyEpoch: "policy-v13",
          castlePolicyEpoch: "castle-policy-v13",
          battleAdaptiveCap: 243000,
          previewIters: 720000,
        });
      } else if (message.type === "newMatch") {
        respond({ snapshot: { phase: "PREVIEW" }, rematchInstalled: false });
      } else if (message.type === "submitOption") {
        respond(pendingReplies.shift());
      } else {
        respond({});
      }
    }
    terminate() {}
  }
  const localStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: k => store.delete(k),
  };
  const browser = vm.createContext({ Worker, setTimeout, clearTimeout, localStorage, console: { info() {}, warn() {} } });
  vm.runInContext("Date.now = () => __clock.now;", Object.assign(browser, { __clock: clock }));
  vm.runInContext(read("wasm-backend.js"), browser);
  const api = browser.RefugeBackend;

  async function newMatchHistory() {
    const before = requests.length;
    const match = await api.createMatch("AlphaRed", "Trainer", []);
    const req = requests.slice(before).find(r => r.type === "newMatch");
    return { match, history: JSON.parse(JSON.stringify(req.payload.rematchHistory)) };
  }

  async function finishWith(lines, { turn = 3, phase = "INPUT" } = {}) {
    const { match } = await newMatchHistory();
    pendingReplies.push({ snapshot: { phase, turn, customBotTeam: true }, protocolLog: lines });
    await match.submitPlayerOption("W1");
  }

  async function submit(match, reply) {
    pendingReplies.push(reply);
    await match.submitPlayerOption("W1");
  }

  const stored = () => (store.has(KEY) ? JSON.parse(store.get(KEY)) : null);
  return { api, store, clock, newMatchHistory, finishWith, submit, stored, localStorage };
}

let uniq = 0;
function log(p2, { bot = ["Chansey, L50, F|item"], extra = 4 } = {}) {
  const lines = ["|gen|2", "|clearpoke"];
  for (const m of bot) lines.push(`|poke|p1|${m}`);
  for (const m of p2) lines.push(`|poke|p2|${m}`);
  lines.push("|start");
  for (let i = 0; i < extra; i++) lines.push(`|move|p2a: X|Tackle|p1a: Y|#${uniq++}`);
  return lines;
}

const A = ["Zapdos, L50|item", "Snorlax, L55, M|item", "Cloyster, L50, M|item"];
const B = ["Raikou, L50|item", "Snorlax, L55, M|item", "Cloyster, L50, M|item"];
const rosterN = n => [`Raikou, L${40 + n}|item`, "Snorlax, L55, M|item", "Starmie, L50|"];

test("first match sends an empty history", async () => {
  const h = harness();
  assert.deepEqual((await h.newMatchHistory()).history, []);
});

test("legacy name-keyed entries are reindexed by roster, newest per roster first", async () => {
  const a1 = log(A), a2 = log([A[2], A[0], A[1]]), b = log(B);
  const h = harness({
    "p:Alice": { ts: 5, lines: a1 },
    "p:Bob": { ts: 9, lines: b },
    "p:Carol": { ts: 7, lines: a2 },
    "p:Broken": { ts: 99, lines: "not-an-array" },
    "p:Short": { ts: 98, lines: log(A.slice(0, 2)) },
  });
  assert.deepEqual((await h.newMatchHistory()).history, [b, a2]);
});

test("saving keeps one entry per roster and orders newest first", async () => {
  const h = harness();
  const a = log(A), b = log(B), aReordered = log([A[1], A[2], A[0]]);
  h.clock.now = 10; await h.finishWith(a);
  h.clock.now = 20; await h.finishWith(b);
  h.clock.now = 30; await h.finishWith(aReordered);
  assert.deepEqual((await h.newMatchHistory()).history, [aReordered, b]);
  assert.equal(Object.keys(h.stored()).length, 2);
});

test("the bot's own roster is not part of the key", async () => {
  const h = harness();
  const first = log(A, { bot: ["Chansey, L50, F|item"] });
  const second = log(A, { bot: ["Blissey, L50, F|item"] });
  h.clock.now = 10; await h.finishWith(first);
  h.clock.now = 20; await h.finishWith(second);
  assert.deepEqual((await h.newMatchHistory()).history, [second]);
});

test("only the eight most recent rosters are kept and sent", async () => {
  const h = harness();
  const logs = [];
  for (let i = 0; i < 9; i++) {
    h.clock.now = 100 + i;
    logs.push(log(rosterN(i)));
    await h.finishWith(logs[i]);
  }
  const { history } = await h.newMatchHistory();
  assert.equal(history.length, 8);
  assert.deepEqual(history, logs.slice(1).reverse());
  assert.equal(Object.keys(h.stored()).length, 8);
});

test("a device clock that moves backwards still makes the latest save newest", async () => {
  const h = harness();
  const a = log(A), b = log(B);
  h.clock.now = 5_000; await h.finishWith(a);
  h.clock.now = 1_000; await h.finishWith(b);
  assert.deepEqual((await h.newMatchHistory()).history, [b, a]);
  // And again with a tie.
  const c = log(rosterN(1));
  h.clock.now = 1_000; await h.finishWith(c);
  assert.deepEqual((await h.newMatchHistory()).history, [c, b, a]);
});

test("a far-future legacy timestamp cannot pin an old log ahead of new saves", async () => {
  const old = log(A);
  const h = harness({ "p:Trainer": { ts: 9e15, lines: old } });
  const b = log(B), c = log(rosterN(2));
  h.clock.now = 10; await h.finishWith(b);
  h.clock.now = 20; await h.finishWith(c);
  assert.deepEqual((await h.newMatchHistory()).history, [c, b, old]);
});

test("turn-3 checkpoint is replaced by the finished log of the same match", async () => {
  const h = harness();
  const partial = log(A, { extra: 1 });
  const full = partial.concat(["|win|AlphaRed"]);
  h.clock.now = 10;
  const { match } = await h.newMatchHistory();
  // The worker attaches protocolLog at turn 3 and again at FINISHED.
  await h.submit(match, { snapshot: { phase: "INPUT", turn: 3, customBotTeam: true }, protocolLog: partial });
  h.clock.now = 11;
  await h.submit(match, { snapshot: { phase: "FINISHED", turn: 5, customBotTeam: true }, protocolLog: full });
  assert.deepEqual((await h.newMatchHistory()).history, [full]);
});

test("history entries that cannot be keyed are neither saved nor sent", async () => {
  const h = harness();
  const bad = [
    [],
    ["|poke|p2|A, L50|"], // too few
    log(["A, L50|", "B, L50|", "C, L50|", "D, L50|", "E, L50|", "F, L50|", "G, L50|"]), // too many
    [1, 2, 3],
  ];
  for (const lines of bad) await h.finishWith(lines);
  assert.equal(h.stored(), null);
  assert.deepEqual((await h.newMatchHistory()).history, []);
});

test("an oversized log is skipped without evicting the existing entries", async () => {
  const h = harness();
  const a = log(A);
  h.clock.now = 10; await h.finishWith(a);
  const huge = log(B, { extra: 0 }).concat(Array.from({ length: 700 }, (_, i) => `|-message|${"x".repeat(120)}${i}`));
  h.clock.now = 20; await h.finishWith(huge);
  assert.deepEqual((await h.newMatchHistory()).history, [a]);
});

test("unavailable or corrupt storage never prevents a match from starting", async () => {
  const h = harness();
  h.store.set(KEY, "{not json");
  assert.deepEqual((await h.newMatchHistory()).history, []);
  h.localStorage.getItem = () => { throw new Error("SecurityError"); };
  assert.deepEqual((await h.newMatchHistory()).history, []);
  h.localStorage.setItem = () => { throw new Error("QuotaExceededError"); };
  await h.finishWith(log(A));
});

test("a quota failure while saving keeps the previously stored history intact", async () => {
  const h = harness();
  const a = log(A);
  h.clock.now = 10; await h.finishWith(a);
  const before = h.store.get(KEY);
  const setItem = h.localStorage.setItem;
  h.localStorage.setItem = () => { throw new Error("QuotaExceededError"); };
  h.clock.now = 20; await h.finishWith(log(B));
  h.localStorage.setItem = setItem;
  assert.equal(h.store.get(KEY), before);
});
