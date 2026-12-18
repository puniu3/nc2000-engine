// End-to-end Refuge rematch history: the shipped wasm-backend.js store, the
// real module worker and the built WASM package play consecutive matches in
// one browser profile. Requires refuge/pkg (wasm-pack build); skips otherwise.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import vm from "node:vm";
import { Worker } from "node:worker_threads";
import { before, after, test } from "node:test";
import data from "../data.js";

const refuge = fileURLToPath(new URL("../", import.meta.url));
const hasPkg = fs.existsSync(path.join(refuge, "pkg", "refuge_wasm_bg.wasm"));
let scratch;

before(() => {
  if (!hasPkg) return;
  // Snapshot the app so a concurrent wasm-pack rebuild cannot change it mid-test.
  scratch = fs.mkdtempSync(path.join(os.tmpdir(), "refuge-rematch-"));
  fs.cpSync(refuge, path.join(scratch, "refuge"), {
    recursive: true, filter: src => path.basename(src) !== "tests",
  });
  fs.writeFileSync(path.join(scratch, "package.json"), '{"type":"module"}');
});
after(() => { if (scratch) fs.rmSync(scratch, { recursive: true, force: true }); });

function browserProfile(t) {
  const store = new Map();
  const workers = [];
  class BrowserWorker {
    constructor(script) {
      const url = pathToFileURL(path.join(scratch, "refuge", script)).href;
      this.worker = new Worker(new URL("./pages-worker.mjs", import.meta.url), { workerData: url });
      workers.push(this.worker);
      this.worker.on("message", data => this.onmessage({ data }));
      this.worker.on("error", error => this.onerror(error));
    }
    postMessage(request) {
      // Keep production code paths but use a small search budget.
      if (request.type === "newMatch") {
        request = { ...request, payload: { ...request.payload, battleIters: 200, previewIters: 200, seedLo: request.payload.matchId, seedHi: 0 } };
      }
      this.worker.postMessage(request);
    }
    terminate() { this.worker.terminate(); }
  }
  const localStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: k => store.delete(k),
  };
  const browser = vm.createContext({
    Worker: BrowserWorker, setTimeout, clearTimeout, localStorage, crypto: globalThis.crypto,
    console: { info() {}, warn() {}, error() {} },
  });
  vm.runInContext(fs.readFileSync(path.join(scratch, "refuge", "wasm-backend.js"), "utf8"), browser);
  t.after(() => workers.forEach(w => w.terminate()));
  return { api: browser.RefugeBackend, store };
}

async function play(api, playerName, mons, turns = 3) {
  const match = await api.createMatch("AlphaRed", playerName, mons);
  // Pick the three lowest levels so every rental satisfies the 155 level cap.
  const picks = mons.map((m, i) => [m.level, i]).sort((a, b) => a[0] - b[0]).slice(0, 3).map(([, i]) => i);
  let snap = await match.selectTeams(picks);
  const previewRematch = Boolean(snap.rematchActive);
  for (let i = 0; i < 40 && snap.phase !== "FINISHED" && snap.turn < turns; i++) {
    const opt = snap.options.find(o => !o.disabled);
    assert.ok(opt, `no action at ${snap.phase}`);
    snap = await match.submitPlayerOption(opt.value);
  }
  await match.close();
  return previewRematch;
}

const teamA = data.rentals[0].mons;
const teamB = data.rentals[1].mons;
const teamC = data.rentals[2].mons;

test("a match against a different roster in between does not lose the rematch", { skip: !hasPkg, timeout: 240000 }, async t => {
  const { api, store } = browserProfile(t);
  assert.equal((await api.warmup()).mode, "wasm");
  assert.equal(await play(api, "Trainer", teamA), false, "first ever match cannot be a rematch");
  assert.ok(store.get("nc2000_refuge_rematch_logs_v1"), "turn-3 checkpoint was not saved");
  assert.equal(await play(api, "Trainer", teamB), false);
  assert.equal(await play(api, "Trainer", teamA), true, "roster A rematch was not recognised after B");
  assert.equal(await play(api, "Trainer", teamC), false, "an unseen roster must not activate");
});

test("rematch survives a player name change (history is keyed by roster)", { skip: !hasPkg, timeout: 240000 }, async t => {
  const { api } = browserProfile(t);
  await api.warmup();
  await play(api, "Alice", teamA);
  assert.equal(await play(api, "Bob", teamA), true);
});

test("legacy name-keyed storage still seeds the first match after upgrade", { skip: !hasPkg, timeout: 240000 }, async t => {
  const { api, store } = browserProfile(t);
  await api.warmup();
  await play(api, "Trainer", teamA);
  // Rewrite current storage into the pre-upgrade layout { "p:<name>": {ts, lines} }.
  const current = JSON.parse(store.get("nc2000_refuge_rematch_logs_v1"));
  const [entry] = Object.values(current);
  store.set("nc2000_refuge_rematch_logs_v1", JSON.stringify({ "p:Trainer": entry }));
  assert.equal(await play(api, "Trainer", teamA), true);
});
