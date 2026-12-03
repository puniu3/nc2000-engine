import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import vm from "node:vm";
import { Worker } from "node:worker_threads";
import { before, after, test } from "node:test";
import data from "../data.js";

const repo = fileURLToPath(new URL("../../", import.meta.url));
const workflowPath = path.join(repo, ".github/workflows/pages-refuge.yml");
const workflow = JSON.parse(execFileSync("ruby", ["-ryaml", "-rjson", "-e",
  "puts YAML.load_file(ARGV.fetch(0)).to_json", workflowPath], { encoding: "utf8" }));
const steps = workflow.jobs.build.steps;
let stageDir;
let scratch;

before(() => {
  scratch = fs.mkdtempSync(path.join(os.tmpdir(), "refuge-pages-"));
  fs.cpSync(path.join(repo, "refuge"), path.join(scratch, "refuge"), {
    recursive: true, filter: src => path.basename(src) !== "tests",
  });
  // Exercise the actual staging commands with the same input layout as CI.
  const stage = steps.find(step => step.name === "Stage static Pages artifact");
  execFileSync("bash", ["-eu", "-c", stage.run], { cwd: scratch });
  const upload = steps.find(step => step.uses?.startsWith("actions/upload-pages-artifact@"));
  stageDir = path.join(scratch, upload.with.path);
  // Classify the browser's module worker as ESM on older Node versions.
  fs.writeFileSync(path.join(scratch, "package.json"), '{"type":"module"}');
});
after(() => { if (scratch) fs.rmSync(scratch, { recursive: true, force: true }); });

const team = ["pikachu", "pichu", "ditto"].map(speciesId => ({
  speciesId, level: 1, moves: ["splash"], ppups: [0], itemId: "surfmail",
}));
const match = { botName: "AlphaRed", playerName: "Trainer", playerMons: team,
  seedLo: 1, seedHi: 0, battleIters: 200, previewIters: 200 };

function runWorker(t, script = "./worker.js") {
  const url = pathToFileURL(path.resolve(stageDir, script)).href;
  const worker = new Worker(new URL("./pages-worker.mjs", import.meta.url), { workerData: url });
  t.after(() => worker.terminate());
  return worker;
}

function runBackend(t, workerScript) {
  class BrowserWorker {
    constructor(script) {
      this.worker = runWorker(t, workerScript ?? script);
      this.worker.on("message", data => this.onmessage({ data }));
      this.worker.on("error", error => this.onerror(error));
    }
    postMessage(request) { this.worker.postMessage(request); }
    terminate() { this.worker.terminate(); }
  }
  const browser = vm.createContext({ Worker: BrowserWorker, setTimeout, clearTimeout });
  vm.runInContext(fs.readFileSync(path.join(stageDir, "wasm-backend.js"), "utf8"), browser);
  return browser.RefugeBackend;
}

function protocol(t) {
  const worker = runWorker(t);
  let id = 0;
  return (type, payload = {}) => new Promise((resolve, reject) => {
    const request = { id: ++id, type, payload };
    const cleanup = () => {
      worker.off("message", onMessage);
      worker.off("error", onError);
      worker.off("exit", onExit);
      clearTimeout(timer);
    };
    const onMessage = reply => {
      if (reply.id !== request.id) return;
      cleanup();
      resolve(reply);
    };
    const onError = err => { cleanup(); reject(err); };
    const onExit = code => onError(new Error(`Worker exited with ${code} during ${type}`));
    const timer = setTimeout(() => onError(new Error(`No reply to ${type}`)), 15000);
    worker.on("message", onMessage).once("error", onError).once("exit", onExit);
    worker.postMessage(request);
  });
}

test("Pages rebuilds on changes to Cargo's repository build configuration", () => {
  // Psych's YAML 1.1 loader spells the unquoted Actions key 'on' as true.
  const push = (workflow.on ?? workflow.true).push;
  if (!push.paths) return;
  const covered = execFileSync("ruby", ["-rjson", "-e",
    'puts JSON.parse(ARGV[0]).any? { |glob| File.fnmatch?(glob, ARGV[1], File::FNM_DOTMATCH) }',
    JSON.stringify(push.paths), ".cargo/config.toml"], { encoding: "utf8" });
  assert.equal(covered.trim(), "true", ".cargo/config.toml alone does not trigger deployment");
});

test("uploaded Pages artifact starts its worker and finishes a seeded battle", async t => {
  assert.ok(fs.existsSync(path.join(stageDir, ".nojekyll")));
  const index = fs.readFileSync(path.join(stageDir, "index.html"), "utf8");
  for (const [, src] of index.matchAll(/<script\b[^>]*\bsrc="([^"]+)"/gi)) {
    assert.ok(fs.statSync(path.resolve(stageDir, src)).isFile(), src);
  }
  const call = protocol(t);
  const ready = await call("warmup");
  assert.equal(ready.ok, true, ready.error);
  const start = await call("newMatch", match);
  assert.equal(start.ok, true, start.error);
  assert.equal(start.result.snapshot.schemaVersion, ready.result.schemaVersion);
  assert.equal(start.result.snapshot.phase, "PREVIEW");
  const pick = await call("selectTeams", { order1Based: [3, 2, 1] });
  assert.equal(pick.ok, true, pick.error);
  let snap = pick.result.snapshot;
  assert.equal(snap.playerActive.jp, "メタモン");
  assert.equal(snap.playerTeam[0].itemJp, "なみのりメール");
  assert.ok(!("turnLogs" in snap), "turn history is fetched separately");
  let finalLog;
  const seen = new Set();
  for (let i = 0; i < 30 && snap.phase !== "FINISHED"; i++) {
    seen.add(snap.phase);
    const opt = snap.options.find(o => !o.disabled);
    assert.ok(opt, `no action at ${snap.phase}`);
    const next = await call("submitOption", { optionValue: opt.value });
    assert.equal(next.ok, true, next.error);
    snap = next.result.snapshot;
    finalLog = next.result.protocolLog;
  }
  assert.ok(seen.has("CHANGE"), "the match must exercise a forced replacement");
  assert.equal(snap.phase, "FINISHED");
  assert.equal(snap.winner, "BOT");
  assert.ok(finalLog.some(line => line.startsWith("|win|")));
  const history = await call("getTurnLogs");
  assert.equal(history.result.turnLogs.length, snap.turnLogCount);
  assert.ok(history.result.turnLogs.at(-1).includes(snap.lastTurnHtml));
  assert.equal((await call("closeMatch")).ok, true);
  assert.equal((await call("getTurnLogs")).ok, false);
});

test("opponent preview reveals only public item presence and gender", async t => {
  const call = protocol(t);
  const reply = await call("newMatch", match);
  assert.equal(reply.ok, true, reply.error);
  const preview = reply.result.snapshot;
  assert.equal(preview.phase, "PREVIEW");
  const heldIds = new Set(data.items.map(item => item.id));
  const rental = data.rentals.find(team => team.id === preview.botTeamId);
  const visibleSecrets = {
    namedItem: preview.botRoster.find(mon => heldIds.has(mon.itemId))?.itemId,
    exactDvs: preview.botRoster.find(mon => /^[0-9a-f]{4}$/i.test(mon.ko))?.ko,
    // The first moveset is sufficient to demonstrate what the team id reveals.
    rentalMoves: rental?.mons[0].moves,
  };
  assert.deepEqual(visibleSecrets, { namedItem: undefined, exactDvs: undefined, rentalMoves: undefined });
});

for (const [reason, picks] of [
  ["out-of-range", [257, 2, 3]], ["fractional", [1.5, 2, 3]], ["extra", [1, 2, 3, 1]],
]) {
  test(`worker rejects ${reason} team selections before changing phase`, async t => {
    const call = protocol(t);
    assert.equal((await call("newMatch", match)).ok, true);
    const invalid = await call("selectTeams", { order1Based: picks });
    assert.equal(invalid.ok, false, `${JSON.stringify(picks)} was accepted`);
    assert.equal(invalid.fatal, false);
    assert.equal((await call("selectTeams", { order1Based: [1, 2, 3] })).ok, true);
  });
}

test("an invalid action containing the word wasm is recoverable", async t => {
  const call = protocol(t);
  assert.equal((await call("newMatch", match)).ok, true);
  assert.equal((await call("selectTeams", { order1Based: [1, 2, 3] })).ok, true);
  const invalid = await call("submitOption", { optionValue: "wasm" });
  assert.equal(invalid.ok, false);
  assert.equal(invalid.fatal, false, invalid.error);
  assert.equal((await call("submitOption", { optionValue: "W1" })).ok, true);
});

test("staged WASM completes preview and move pondering before submitting", async t => {
  const call = protocol(t);
  const ready = await call("warmup");
  assert.equal(ready.ok, true, ready.error);
  assert.equal((await call("newMatch", { ...match, previewIters: 777 })).ok, true);

  async function waitForPondering(isPreview, target) {
    const deadline = performance.now() + 5000;
    let previous = 0;
    while (performance.now() < deadline) {
      await delay(10);
      const reply = await call("getPonderStatus");
      assert.equal(reply.ok, true, reply.error);
      const { active, done, iterations } = reply.result;
      assert.ok(iterations >= previous && iterations <= target);
      previous = iterations;
      if (active) {
        assert.equal(reply.result.isPreview, isPreview);
        assert.equal(reply.result.target, target);
      }
      if (done) {
        assert.equal(active, true);
        assert.equal(iterations, target);
        return;
      }
    }
    assert.fail(`pondering never completed (preview=${isPreview}, iterations=${previous})`);
  }
  await waitForPondering(true, 777);
  const picked = await call("selectTeams", { order1Based: [3, 2, 1] });
  assert.equal(picked.ok, true, picked.error);
  assert.equal(picked.result.ponderedIters, 777);
  assert.equal(picked.result.snapshot.phase, "INPUT");
  await waitForPondering(false, 200);
  const option = picked.result.snapshot.options.find(o => !o.disabled);
  assert.ok(option);
  const moved = await call("submitOption", { optionValue: option.value });
  assert.equal(moved.ok, true, moved.error);
  assert.equal(moved.result.ponderedIters, 200);
});

test("a cached pre-pondering worker cannot pass a modern WASM warmup", async t => {
  // The schema-2 worker forwarded the WASM warmup verbatim. Reproduce that
  // handshake against the actual current WASM package from the Pages artifact.
  const legacyWorker = "legacy-worker.mjs";
  fs.writeFileSync(path.join(stageDir, legacyWorker), `
    import init, { warmup_assets } from "./pkg/refuge_wasm.js";
    self.onmessage = async ({ data: { id, type } }) => {
      if (type === "warmup") {
        await init();
        self.postMessage({ id, ok: true, result: JSON.parse(warmup_assets()) });
      }
    };
  `);
  const status = await runBackend(t, legacyWorker).warmup();
  assert.equal(status.code, "SCHEMA_MISMATCH");
});

test("closing a superseded backend handle leaves the current match usable", async t => {
  const api = runBackend(t);
  assert.equal((await api.warmup()).mode, "wasm");
  const old = await api.createMatch("AlphaRed", "First", team);
  const current = await api.createMatch("AlphaRed", "Second", team);
  await old.close();
  assert.equal(current.getSnapshot().playerName, "Second");
  assert.equal((await current.getTurnLogs()).length, 0);
  await current.close();
});
