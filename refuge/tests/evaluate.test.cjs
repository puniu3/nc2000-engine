const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");
const { exportRunJson, exportLogsJsonl, gameSchedule, summarizeGames } = require("../evaluate-core.js");

const read = name => readFileSync(path.join(__dirname, "..", name), "utf8");
const opponent = { species: "Magikarp", level: 50, moves: ["Splash"] };
const distribution = id => ({ teams: [{ id, weight: 1, sets: [opponent] }] });
const settle = () => new Promise(resolve => setImmediate(resolve));
const currentWarmup = {
  ok: true, schemaVersion: 5, workerSchemaVersion: 5,
  policyEpoch: "policy-v13", castlePolicyEpoch: "castle-policy-v13",
  battleAdaptiveCap: 243000, previewIters: 720000, analyzeBattleIters: 300000,
};

// Drive the classic scripts through the real entry point. Hold game replies so
// completion order and the point at which the user presses Stop are controlled.
async function loadEvaluator({
  bypassMissingFormatter = false, validate, hardwareConcurrency = 3, jobWarmup = currentWarmup,
} = {}) {
  const nodes = new Map();
  const selectors = new Map();
  const jobs = [];
  const inspections = [];
  const workers = [];

  function element() {
    const handlers = new Map();
    return {
      addEventListener: (event, handler) => handlers.set(event, handler),
      fire(event) {
        if (event === "click" && this.disabled) return;
        assert.ok(handlers.has(event), `missing ${event} handler`);
        return handlers.get(event)({ target: this, preventDefault() {} });
      },
    };
  }
  function container(isRoot = false) {
    const el = Object.assign(element(), {
      querySelectorAll: selector => selectors.get(selector) ?? [],
    });
    let html;
    Object.defineProperty(el, "innerHTML", {
      get: () => html,
      set(value) {
        html = value;
        if (isRoot) {
          nodes.clear();
          selectors.clear();
        }
        for (const [, tag] of value.matchAll(/<([^<>]+)>/g)) {
          const id = /\bid="([^"]+)"/.exec(tag)?.[1];
          if (id) {
            const child = id === "eval-live-area" ? container() : element();
            child.disabled = /\sdisabled(?:\s|$)/.test(tag);
            child.value = /\bvalue="([^"]*)"/.exec(tag)?.[1] ?? "";
            nodes.set(id, child);
          }
          for (const [, attr, value] of tag.matchAll(/\bdata-([\w-]+)="([^"]*)"/g)) {
            const selector = "[data-" + attr + "]";
            const key = attr.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
            const options = selectors.get(selector) ?? [];
            options.push({ ...element(), dataset: { [key]: value } });
            selectors.set(selector, options);
          }
        }
      },
    });
    return el;
  }

  const root = container(true);
  const document = Object.assign(element(), {
    readyState: "loading",
    getElementById: id => id === "castle-root" ? root : nodes.get(id),
  });
  class Worker {
    constructor(script) {
      assert.equal(script, "./evaluate-worker.js");
      workers.push(this);
    }
    postMessage({ id, type, payload }) {
      const reply = result => this.onmessage({ data: { id, ok: true, result } });
      if (["replayScenes", "analyzeScene", "renderLogHtml"].includes(type)) {
        const progress = data => this.onmessage({ data: { id, type: "progress", ...data } });
        inspections.push({ type, payload: structuredClone(payload), reply, progress });
        return;
      }
      if (type === "runGame") {
        const { gameIndex, playerSide, opponentId } = payload;
        jobs.push({
          payload: structuredClone(payload),
          resolve: (outcome = "win") => reply({ gameIndex, playerSide, opponentId, outcome, turns: 2 }),
        });
        return;
      }
      const responses = {
        warmup: this === workers[0] ? currentWarmup : jobWarmup,
        defaultOpponents: distribution("default"),
        validateTeam: validate && type === "validateTeam" ? validate(payload) : {
          ok: true, relaxed: false, warnings: [],
          sets: payload.format === "sets" ? payload.data : [
            { species: "Alakazam", level: 55, moves: ["Psychic"] },
          ],
          ppups: payload.format === "js_mons" ? [[1]] : [],
        },
      };
      assert.ok(Object.hasOwn(responses, type), type);
      queueMicrotask(() => reply(responses[type]));
    }
    terminate() { this.terminated = true; }
  }
  const host = vm.createContext({
    document, Worker, navigator: { hardwareConcurrency },
    location: { protocol: "https:", search: "?evaluate" },
    crypto: { getRandomValues: buffer => { buffer[0] = 42; } },
    localStorage: { getItem: () => null },
  });
  host.window = host;
  for (const [, attrs, body] of read("index.html").matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    const src = /\bsrc="([^"]+)"/.exec(attrs)?.[1];
    vm.runInContext(src ? read(src) : body, host, { filename: src || "index.html" });
    if (src === "./pd0.js" && bypassMissingFormatter) {
      // Isolate downstream errors while the unmodified entry point fails at boot.
      host.RefugePd0.toId ??= value => String(value).toLowerCase().replace(/[^a-z0-9]/g, "");
    }
  }
  document.readyState = "interactive";
  document.fire("DOMContentLoaded");
  await settle();
  const click = id => {
    assert.ok(nodes.has(id), `missing control ${id}`);
    return nodes.get(id).fire("click");
  };

  return {
    root, nodes, click, jobs, workers, inspections,
    select(attr, value) {
      const buttons = root.querySelectorAll("[data-" + attr + "]");
      const button = buttons.find(b => Object.values(b.dataset).includes(value));
      assert.ok(button, "missing " + attr + "=" + value);
      button.fire("click");
    },
    async importDump(name, text) {
      const input = nodes.get("inp-dump-import");
      input.files = [{ name, size: 1000, text }];
      input.fire("change");
      await settle();
    },
    async pickRental() {
      click("btn-eval-rental");
      root.querySelectorAll("[data-pick-rental]")[0].fire("click");
      await settle();
      assert.equal(nodes.get("btn-eval-start").disabled, false);
    },
    importPool(name, text) {
      const input = nodes.get("inp-opp-import");
      input.files = [{ name, size: 1000, text }];
      return input.fire("change");
    },
  };
}

test("the unmodified ?evaluate entry point renders its default opponents", async () => {
  const page = await loadEvaluator();
  assert.doesNotMatch(page.root.innerHTML, /ERROR!/);
  assert.ok(page.root.innerHTML.includes("コイキング"), "the default opponent is missing");
  assert.ok(page.nodes.has("btn-eval-rental"));
});

test("a v13 control worker cannot delegate measurement to a cached schema-5 v14 worker", async () => {
  const page = await loadEvaluator({
    hardwareConcurrency: 1,
    jobWarmup: {
      ok: true, schemaVersion: 5, workerSchemaVersion: 5,
      policyEpoch: "policy-v14", castlePolicyEpoch: "castle-policy-v14",
      battleAdaptiveCap: 1000000, previewIters: 1500000,
    },
  });
  await page.pickRental();
  page.click("btn-eval-start");
  await settle();
  assert.equal(page.jobs.length, 0, "sent a game to a worker advertising v14");
  assert.match(page.root.innerHTML, /ERROR!/);
});

test("a resumed evaluation keeps the completed game and replays the missing game with independent seeds", async () => {
  const page = await loadEvaluator({ bypassMissingFormatter: true });
  await page.pickRental();
  const games = page.nodes.get("inp-eval-games");
  games.value = "2";
  games.fire("change");
  page.click("btn-eval-start");
  await settle();
  const [first, second] = page.jobs;
  assert.equal(page.jobs.length, 2);
  assert.equal(first.payload.gameIndex, 0);
  assert.equal(second.payload.gameIndex, 1);
  assert.equal(first.payload.playerSide, 0);
  assert.equal(second.payload.playerSide, 1);
  assert.notEqual(first.payload.battleSeed, second.payload.battleSeed);
  assert.notEqual(first.payload.agent0Seed, second.payload.agent1Seed);
  assert.notEqual(first.payload.agent1Seed, second.payload.agent0Seed);
  assert.deepEqual(first.payload.p1Sets, second.payload.p2Sets);
  assert.deepEqual(first.payload.p1Ppups, second.payload.p2Ppups);
  assert.equal(first.payload.battleIters, 0);
  assert.equal(first.payload.previewIters, 0);

  second.resolve("loss");
  await settle();
  assert.match(page.nodes.get("eval-live-area").innerHTML, /完了 1 \/ 2 戦/);
  page.click("btn-eval-stop");
  assert.ok(page.workers.slice(1).every(worker => worker.terminated));
  page.click("btn-eval-resume");
  first.resolve("loss"); // Late reply from the stopped worker.
  await settle();
  assert.equal(page.jobs.length, 3);
  assert.deepEqual(page.jobs.at(-1).payload, first.payload);
  page.jobs.at(-1).resolve("win");
  await settle();
  assert.match(page.nodes.get("eval-live-area").innerHTML, /完了：2 \/ 2 戦/);
  assert.equal(page.nodes.get("btn-eval-csv").disabled, false);
});

test("a slow older opponent import cannot overwrite a newer selection", async () => {
  const page = await loadEvaluator({ bypassMissingFormatter: true });
  const slow = Promise.withResolvers();
  const first = page.importPool("older.json", () => slow.promise);
  await page.importPool("newer.json", async () => JSON.stringify(distribution("newer-choice")));
  assert.ok(page.root.innerHTML.includes("newer-choice"));
  slow.resolve(JSON.stringify(distribution("older-choice")));
  await first;
  assert.ok(page.root.innerHTML.includes("newer-choice"), "the older file replaced the newer choice");
  assert.ok(!page.root.innerHTML.includes("older-choice"));
});

test("an opponent import cannot replace the pool while an evaluation is running", async () => {
  const page = await loadEvaluator({ bypassMissingFormatter: true });
  await page.pickRental();
  const slow = Promise.withResolvers();
  const imported = page.importPool("pending.json", () => slow.promise);
  page.click("btn-eval-start");
  await settle();
  const started = page.jobs.length > 0;
  slow.resolve(JSON.stringify(distribution("pending-choice")));
  await imported;
  if (started) {
    const changedDuringRun = page.root.innerHTML.includes("pending-choice");
    page.click("btn-eval-stop");
    assert.equal(changedDuringRun, false, "the configured pool changed during an active run");
  } else {
    assert.ok(page.root.innerHTML.includes("pending-choice"), "the pending import was lost");
  }
});

test("a 95% interval for two independent games does not claim certainty after a sweep", () => {
  const games = [0, 1].map(gameIndex => ({
    gameIndex, opponentId: "fixture", playerSide: gameIndex & 1, outcome: "win",
  }));
  const result = summarizeGames(games);
  assert.equal(result.mean, 1);
  assert.equal(result.games, 2);
  // If game scores are independent Bernoulli(0.5), two wins have
  // probability 0.25. Excluding 0.5 in this case alone limits coverage to 75%.
  assert.ok(result.interval === null || result.interval[0] <= 0.5,
    `two games produced [${result.interval}] despite a 25% sweep probability at mean 0.5`);
});

function savedDump(id) {
  return exportRunJson({
    seed: 0, targetGames: 2, opponents: distribution(id).teams,
    budgets: { preset: "fast", battleIters: 3000, previewIters: 12000, turnLimit: 500, adaptive: false },
    player: { sets: [{ species: "Pikachu", moves: ["Thunderbolt"], level: 50 }] },
    games: [{
      gameIndex: 0, playerSide: 0, opponentId: id, outcome: "win", turns: 1, battleSeed: 1,
      log: ["|turn|1", "|win|P1"], rounds: [["team 1", "team 1"], ["move thunderbolt", "move splash"]],
      winRateTrace: [{ turn: 0, isPreview: true, round: 0, winRate: 0.5 }],
    }],
  });
}

test("an older dump read cannot replace a later successful import", async () => {
  const page = await loadEvaluator();
  const slow = Promise.withResolvers();
  await page.importDump("older.json", () => slow.promise);
  await page.importDump("newer.json", async () => savedDump("newer-team"));
  assert.ok(page.root.innerHTML.includes("newer-team"));
  slow.resolve(savedDump("older-team"));
  await settle();
  assert.ok(page.root.innerHTML.includes("newer-team"), "older dump took over");
});

test("a pending dump read cannot replace the run that is receiving worker results", async () => {
  const page = await loadEvaluator();
  await page.pickRental();
  const slow = Promise.withResolvers();
  await page.importDump("older.json", () => slow.promise);
  page.click("btn-eval-start");
  await settle();
  const started = page.jobs.length > 0;
  slow.resolve(savedDump("stale-team"));
  await settle();
  if (started) {
    page.jobs[0].resolve();
    await settle();
    page.click("btn-eval-stop");
    assert.ok(!page.root.innerHTML.includes("stale-team"), "running job lost its visible run");
    assert.match(page.nodes.get("eval-live-area").innerHTML, /完了：1 \/ 32 戦/);
  }
});

function checkProductionJob({ payload }, seed, index) {
  const expected = gameSchedule(seed, index, distribution(payload.opponentId).teams);
  assert.equal(payload.gameIndex, index);
  assert.equal(payload.playerSide, expected.playerSide);
  assert.equal(payload.battleSeed, expected.battleSeed);
  assert.equal(payload.agent0Seed, expected.agentSeeds[expected.playerSide]);
  assert.equal(payload.agent1Seed, expected.agentSeeds[1 - expected.playerSide]);
  assert.equal(payload.battleIters, 0);
  assert.equal(payload.previewIters, 0);
  assert.equal(payload.turnLimit, 500);
}

for (const [battleIters, previewIters, turnLimit] of [
  [3000, 12000, 500], [0, 72000, 500], [27000, 0, 500], [0, 0, 100],
]) {
  test(`a saved run with limits ${battleIters}/${previewIters}/${turnLimit} stays viewable but cannot supply new jobs`, async () => {
    const page = await loadEvaluator();
    const dump = JSON.parse(savedDump("legacy"));
    // A preset label alone cannot establish compatibility.
    dump.budgets = { preset: "prod", battleIters, previewIters, turnLimit, adaptive: !battleIters };
    await page.importDump("old.json", async () => JSON.stringify(dump));
    const html = page.nodes.get("eval-live-area").innerHTML;
    assert.match(html, /完了：1 \/ 2 戦/);
    assert.ok(html.includes(battleIters ? battleIters.toLocaleString() : "Adaptive 243k"));
    assert.ok(html.includes(previewIters ? previewIters.toLocaleString() : "720k"));
    assert.match(page.root.innerHTML, /再開できません/);
    for (const id of ["btn-eval-resume", "btn-eval-extend", "sel-eval-budget"]) {
      assert.equal(page.nodes.has(id), false, id);
    }
    assert.equal(page.jobs.length, 0);
    page.click("btn-eval-start");
    await settle();
    assert.equal(page.jobs.length, 3);
    page.jobs.forEach((job, i) => checkProductionJob(job, 42, i));
    page.click("btn-eval-stop");
  });
}

test("a production dump recording 1.5M selection iterations cannot be pooled with v13", async () => {
  // Both releases serialized production as 0/0 without a policy epoch.
  // The recorded selection work here exceeds the entire v13 budget.
  const page = await loadEvaluator();
  const dump = JSON.parse(savedDump("legacy"));
  dump.budgets = { preset: "prod", battleIters: 0, previewIters: 0, turnLimit: 500, adaptive: true };
  dump.player.sets.push({ species: "Ditto", level: 50, moves: ["Transform"] });
  dump.games[0].rounds[0][0] = "team 1, 2";
  dump.games[0].winRateTrace[0] = {
    turn: 0, isPreview: true, round: 0, winRate: 0.5, choice: "team 1, 2", iterations: 1500000,
  };
  await page.importDump("legacy.json", async () => JSON.stringify(dump));
  assert.match(page.nodes.get("eval-live-area").innerHTML, /完了：1 \/ 2 戦/);
  const offered = ["btn-eval-resume", "btn-eval-extend"].filter(id => page.nodes.has(id));
  assert.deepEqual(offered, [], "a 1.5M selection was treated as a compatible 720k run");
});

test("a legacy two-member fallback cannot be pooled with a searched v13 preview", async () => {
  // v14 needed six roster slots for preview and three picked slots for battle.
  // Its fallback recorded zero work even with a choice between two leads.
  // Only the player's trace is exported, so no opponent cap can disambiguate it.
  const page = await loadEvaluator();
  const dump = JSON.parse(savedDump("legacy"));
  dump.budgets = { preset: "prod", battleIters: 0, previewIters: 0, turnLimit: 500, adaptive: true };
  dump.player.sets.push({ species: "Raichu", level: 50, moves: ["Thunderbolt"] });
  dump.opponents[0].sets[0].level = 1;
  dump.games[0].rounds[0][0] = "team 1, 2";
  dump.games[0].winRateTrace = [
    { round: 0, turn: 0, isPreview: true, choice: "team 1, 2", iterations: 0, winRate: 0.5 },
    { round: 1, turn: 1, isPreview: false, choice: "move thunderbolt", iterations: 0, winRate: 0.5 },
  ];
  await page.importDump("legacy.jsonl", async () => exportLogsJsonl(dump));
  assert.match(page.nodes.get("eval-live-area").innerHTML, /完了：1 \/ 2 戦/);
  const offered = ["btn-eval-resume", "btn-eval-extend"].filter(id => page.nodes.has(id));
  assert.deepEqual(offered, [], "accepted zero work for a non-forced preview");
});

test("a forced solo preview cannot excuse a legacy zero-work choice between two moves", async () => {
  // The v14 fallback had no three-member pick to search. A solo v13 player
  // also skips preview, but must search this first turn with two legal moves.
  const page = await loadEvaluator();
  const dump = JSON.parse(savedDump("solo"));
  dump.budgets = { preset: "prod", battleIters: 0, previewIters: 0, turnLimit: 500, adaptive: true };
  dump.player.sets[0].moves.push("Growl");
  dump.opponents[0].sets[0].level = 1;
  dump.games[0].winRateTrace = [
    { round: 0, turn: 0, isPreview: true, choice: "team 1", iterations: 0, winRate: 0.5 },
    { round: 1, turn: 1, isPreview: false, choice: "move thunderbolt", iterations: 0, winRate: 0.5 },
  ];
  await page.importDump("solo.json", async () => JSON.stringify(dump));
  assert.match(page.nodes.get("eval-live-area").innerHTML, /完了：1 \/ 2 戦/);
  const offered = ["btn-eval-resume", "btn-eval-extend"].filter(id => page.nodes.has(id));
  assert.deepEqual(offered, [], "pooled an unsearched first move with v13 results");
});

test("the saved result label does not claim 720k for a recorded 1.5M preview", async () => {
  const page = await loadEvaluator();
  const dump = JSON.parse(savedDump("legacy"));
  dump.budgets = { preset: "prod", battleIters: 0, previewIters: 0, turnLimit: 500, adaptive: true };
  for (const species of ["Raichu", "Jolteon", "Electabuzz", "Zapdos", "Magneton"]) {
    dump.player.sets.push({ species, level: 50, moves: ["Thunderbolt"] });
  }
  dump.games[0].rounds[0][0] = "team 1, 2, 3";
  dump.games[0].winRateTrace[0] = {
    turn: 0, isPreview: true, round: 0, winRate: 0.5, choice: "team 1, 2, 3", iterations: 1500000,
  };
  await page.importDump("legacy.json", async () => JSON.stringify(dump));
  const result = page.nodes.get("eval-live-area").innerHTML;
  assert.match(result, /完了：1 \/ 2 戦/);
  assert.doesNotMatch(result.split("</p>")[0], /選出 720k/);
});

test("a forced replacement after a searched turn-1 switch preserves v13 resume", async () => {
  // EvalMatch with battle seed 1 and agent seeds 1, 2. Both choices say
  // "switch 2" on turn 1, but only the first had an alternative.
  const dump = JSON.parse(savedDump("pikachu"));
  dump.budgets = { preset: "prod", policyEpoch: "policy-v13", battleIters: 0, previewIters: 0,
    turnLimit: 500, adaptive: true };
  dump.opponents[0].sets = dump.player.sets;
  dump.player.sets = ["Magikarp", "Goldeen"].map(species => ({ species, level: 1, moves: ["Splash"] }));
  const game = dump.games[0];
  game.outcome = "loss";
  game.turns = 2;
  game.log = ["|turn|1", "|turn|2", "|win|P2"];
  game.rounds = [["team 1, 2", "team 1"], ["switch 2", "move thunderbolt"],
    ["switch 2", null], ["move splash", "move thunderbolt"]];
  game.winRateTrace = [
    { round: 0, turn: 0, isPreview: true, choice: "team 1, 2", iterations: 720000, winRate: 4.28e-6 },
    { round: 1, turn: 1, isPreview: false, choice: "switch 2", iterations: 81000, winRate: 9.04e-7 },
    { round: 2, turn: 1, isPreview: false, choice: "switch 2", iterations: 0, winRate: null },
    { round: 3, turn: 2, isPreview: false, choice: "move splash", iterations: 0, winRate: null },
  ];
  const page = await loadEvaluator();
  await page.importDump("replacement.json", async () => JSON.stringify(dump));
  assert.doesNotMatch(page.nodes.get("eval-live-area").innerHTML, /v13非互換/);
  page.click("btn-eval-resume");
  await settle();
  assert.equal(page.jobs.length, 1);
  checkProductionJob(page.jobs[0], 0, 1);
  page.click("btn-eval-stop");

  // An unsearched opening decision still disqualifies an unversioned dump.
  delete dump.budgets.policyEpoch;
  Object.assign(game.winRateTrace[1], { iterations: 0, winRate: null });
  await page.importDump("unsearched.jsonl", async () => exportLogsJsonl(dump));
  assert.match(page.nodes.get("eval-live-area").innerHTML, /v13非互換/);
  assert.ok(!page.nodes.has("btn-eval-resume") && !page.nodes.has("btn-eval-extend"));
});

test("a production JSONL dump resumes and extends with its original zero seed", async () => {
  const page = await loadEvaluator();
  const dump = JSON.parse(savedDump("team"));
  dump.budgets = { battleIters: 0, previewIters: 0, turnLimit: 500, adaptive: true };
  await page.importDump("prod.jsonl", async () => exportLogsJsonl(dump));
  page.click("btn-eval-resume");
  await settle();
  assert.equal(page.jobs.length, 1);
  checkProductionJob(page.jobs[0], 0, 1);
  page.jobs[0].resolve();
  await settle();
  assert.equal(page.nodes.has("btn-eval-resume"), false);
  const count = page.nodes.get("inp-eval-games");
  count.value = "1";
  count.fire("change");
  page.click("btn-eval-extend");
  await settle();
  assert.equal(page.jobs.length, 2);
  checkProductionJob(page.jobs[1], 0, 2);
  page.jobs[1].resolve();
  await settle();
  assert.match(page.nodes.get("eval-live-area").innerHTML, /完了：3 \/ 3 戦/);
});

test("importing a dump and opening the Logs tab renders its initially selected game", async () => {
  const page = await loadEvaluator();
  await page.importDump("first.json", async () => savedDump("team"));
  page.select("tab", "logs");
  await settle();
  assert.ok(page.root.innerHTML.includes("第1戦"));
  assert.ok(page.inspections.some(job => job.type === "renderLogHtml"),
    "the inspector shows no Japanese log until the same game is explicitly reopened");
});

test("switching back from raw to a cached Castle log repaints the inspector", async () => {
  const page = await loadEvaluator();
  await page.importDump("first.json", async () => savedDump("team"));
  page.select("tab", "logs");
  page.select("open-game", "0");
  await settle();
  for (const job of page.inspections) job.reply({ html: "<b>castle-rendered</b>" });
  await settle();
  assert.ok(page.root.innerHTML.includes("castle-rendered"));
  page.select("gview", "raw");
  assert.ok(page.root.innerHTML.includes("|win|P1"));
  page.select("gview", "castle");
  await settle();
  assert.ok(page.root.innerHTML.includes("castle-rendered"), "raw log still displayed after Castle click");
});

// Control only the worker reply order. Drive the real navigation and renderers.
function replayResponse(name) {
  return {
    meta: { playerSide: 0, p1Name: name, p2Name: "other" },
    scenes: [0, 1].map(round => ({
      round, turn: round, isPreview: !round, needsChoice: [true, true],
      played: round ? ["move thunderbolt", "move splash"] : ["team 1", "team 1"],
      state: { sides: [{ party: [] }, { party: [] }] },
    })),
  };
}

async function openSavedReplay(page) {
  await page.importDump("fast.json", async () => savedDump("team"));
  page.select("tab", "logs");
  page.select("gview", "replay");
  await settle();
  page.inspections.find(j => j.type === "replayScenes").reply(replayResponse("board"));
  await settle();
}

test("a cached worker's 30k fallback cannot silently satisfy a full-depth preview request", async () => {
  // The previous worker also forwarded the new WASM's complete warmup data,
  // but replaced zero with 30000 before constructing EvalAnalyzer.
  const page = await loadEvaluator({
    jobWarmup: {
      ok: true, schemaVersion: 5, workerSchemaVersion: 5,
      policyEpoch: "policy-v13", castlePolicyEpoch: "castle-policy-v13",
      battleAdaptiveCap: 243000, previewIters: 720000, analyzeBattleIters: 300000,
    },
  });
  await openSavedReplay(page);
  page.click("btn-round-prev");
  page.click("btn-run-analyze");
  await settle();
  const job = page.inspections.find(j => j.type === "analyzeScene");
  if (job) {
    const iterations = job.payload.iterations || 30000;
    job.reply({ schema: "nc2000-analysis-v1", round: 0, preview: true, turn: 0, side: 0, iterations });
    await settle();
    if (iterations === 720000) return;
  }
  assert.ok(page.root.innerHTML.includes("eval-banner-err"),
    "accepted stale worker output: " + page.root.innerHTML.match(/反復数：[^<]+/)?.[0]);
});

test("analysis of a legacy run requests automatic depth and displays the worker's phase target", async () => {
  const page = await loadEvaluator();
  await openSavedReplay(page);
  for (const [round, target] of [[1, 300000], [0, 720000]]) {
    if (round === 0) {
      page.click("btn-round-prev");
      for (const [id, value] of [["sel-an-mode", "open"], ["sel-an-persp", "1"]]) {
        const field = page.nodes.get(id);
        field.value = value;
        field.fire("change");
      }
    }
    assert.equal(page.nodes.has("sel-an-budget"), false);
    assert.match(page.root.innerHTML, /対戦 300,000 \/ 選出 720,000/);
    page.click("btn-run-analyze");
    await settle();
    const { type, payload, progress } = page.inspections.at(-1);
    assert.equal(type, "analyzeScene");
    assert.equal(payload.targetRound, round);
    assert.ok(payload.iterations === 0 || payload.iterations === target);
    assert.equal(payload.side, 1 - round);
    assert.equal(payload.openInfo, round === 0);
    const status = page.nodes.get("eval-analyze-status");
    progress({ iterations: 25 });
    assert.equal(status.textContent, "解析中: 25 反復");
    progress({ iterations: 50, target });
    assert.equal(status.textContent, "解析中: 50 / " + target.toLocaleString() + " 反復");
    page.click("btn-stop-analyze");
    await settle();
    assert.ok(page.workers.at(-1).terminated);
    assert.equal(page.nodes.get("btn-run-analyze").disabled, false);
  }
});

test("editing the kifu input cannot silently analyze a different board", async () => {
  const page = await loadEvaluator();
  page.select("tab", "logs");
  page.nodes.get("inp-standalone-kifu").value = "NC2-first";
  page.click("btn-load-kifu");
  await settle();
  page.inspections[0].reply(replayResponse("first-board"));
  await settle();
  const field = page.nodes.get("inp-standalone-kifu");
  field.value = "NC2-second";
  field.fire("input");
  if (!page.nodes.has("btn-run-analyze")) return;
  page.click("btn-run-analyze");
  await settle();
  const job = page.inspections.find(j => j.type === "analyzeScene");
  if (job && page.root.innerHTML.includes("first-board")) {
    assert.equal(job.payload.spec.kifu, "NC2-first");
  }
});

test("a chart jump while searching cannot attach the old turn's report to preview", async () => {
  const page = await loadEvaluator();
  await openSavedReplay(page);
  page.click("btn-run-analyze");
  await settle();
  const job = page.inspections.find(j => j.type === "analyzeScene");
  assert.equal(job.payload.targetRound, 1);
  page.select("jump-round", "0");
  job.reply({ side: 0, round: 1, iterations: 98765, turn: 1, equilibrium: { value: 0.123 } });
  await settle();
  if (page.root.innerHTML.includes('value="0" selected>Round 0')) {
    assert.ok(!page.root.innerHTML.includes("12.3%"), "turn 1 score appears under round 0");
  }
});

test("editing another member preserves a pasted Return user's effective EVs and happiness", async () => {
  const wasm = await import("../pkg/refuge_wasm.js");
  wasm.initSync({ module: readFileSync(path.join(__dirname, "../pkg/refuge_wasm_bg.wasm")) });
  const validate = ({ data, format }) => JSON.parse(wasm.eval_validate_team(JSON.stringify(data), format));
  const page = await loadEvaluator({ validate });
  page.click("btn-eval-paste");
  page.nodes.get("txt-eval-paste").value = [
    "Pikachu", "Level: 50", "Happiness: 75", "EVs: 7 HP / 7 Atk / 7 Def / 7 SpA / 7 SpD / 7 Spe",
    "- Return", "", "Magikarp", "Level: 50", "- Splash",
  ].join("\n");
  await page.click("btn-paste-apply");
  page.select("edit-slot", "1");
  const form = page.nodes.get("form-eval-edit-mon");
  form.elements = {};
  for (const [, name, value] of page.root.innerHTML.matchAll(/<INPUT [^>]*NAME="(\w+)"[^>]*VALUE="([^"]*)"/g)) {
    form.elements[name] = { value };
  }
  for (let i = 1; i <= 4; i++) form.elements["PPUP" + i] = { value: "3" };
  form.elements.LV.value = "51";
  form.fire("submit");
  await settle();
  page.click("btn-eval-start");
  await settle();
  const [first, second] = page.jobs[0].payload.p1Sets;
  assert.equal(second.level, 51);
  // The engine truncates EV / 4. A different raw EV with the same term is harmless.
  assert.deepEqual([first.happiness, Math.floor(first.evs.hp / 4)], [75, 1]);
});

test("the only measurement input is game count and every scheduled job uses production budgets", async () => {
  const page = await loadEvaluator();
  await page.pickRental();
  for (const id of ["sel-eval-budget", "sel-eval-workers", "inp-eval-seed",
    "inp-eval-battle-iters", "inp-eval-preview-iters"]) {
    assert.equal(page.nodes.has(id), false, id);
  }
  assert.match(page.root.innerHTML, /policy-v13.*Adaptive 243k.*選出 720k/);
  for (const value of ["0", "10001", "1.5", "４"]) {
    const count = page.nodes.get("inp-eval-games");
    count.value = value;
    count.fire("change");
    assert.equal(page.nodes.get("btn-eval-start").disabled, value !== "４");
  }
  page.click("btn-eval-start");
  await settle();
  assert.equal(page.jobs.length, 3);
  page.jobs[1].resolve();
  await settle();
  assert.equal(page.jobs.length, 4);
  page.jobs.forEach((job, i) => checkProductionJob(job, 42, i));
  page.click("btn-eval-stop");
});

test("automatic parallelism uses available cores up to 16 and never exceeds the queue", async () => {
  for (const [hardwareConcurrency, games, slots] of [
    [1, 5, 1], [2, 5, 2], [8, 10, 8], [12.9, 16, 12], [64, 32, 16], [16, 2, 2], [NaN, 4, 2],
  ]) {
    const page = await loadEvaluator({ hardwareConcurrency });
    await page.pickRental();
    const count = page.nodes.get("inp-eval-games");
    count.value = String(games);
    count.fire("change");
    page.click("btn-eval-start");
    await settle();
    assert.equal(page.jobs.length, slots, String(hardwareConcurrency));
    assert.equal(page.workers.length, slots + 1, "one control worker plus one per slot");
    page.click("btn-eval-stop");
    assert.ok(page.workers.slice(1).every(worker => worker.terminated));
  }
});

test("the workbench escapes imported file names, opponent labels, chart text and raw logs", async () => {
  const page = await loadEvaluator();
  const marker = '<span data-untrusted="1">"日本語" & name</span>';
  const dump = JSON.parse(savedDump(marker));
  dump.games[0].log.push("|message|" + marker);
  dump.games[0].winRateTrace.push({ round: 1, turn: marker, choice: marker, winRate: 0.1 });
  await page.importDump(marker, async () => JSON.stringify(dump));
  const escaped = html => {
    assert.ok(html.includes("&lt;span data-untrusted"));
    assert.ok(!html.includes("<span data-untrusted"));
  };
  escaped(page.root.innerHTML);
  escaped(page.nodes.get("eval-live-area").innerHTML);
  page.select("tab", "analytics");
  escaped(page.root.innerHTML);
  page.select("tab", "logs");
  page.select("gview", "raw");
  escaped(page.root.innerHTML);
});
