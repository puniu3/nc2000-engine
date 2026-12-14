const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");
const { exportRunJson, summarizeGames } = require("../evaluate-core.js");

const read = name => readFileSync(path.join(__dirname, "..", name), "utf8");
const opponent = { species: "Magikarp", level: 50, moves: ["Splash"] };
const distribution = id => ({ teams: [{ id, weight: 1, sets: [opponent] }] });
const settle = () => new Promise(resolve => setImmediate(resolve));

// Drive the classic scripts through the real entry point. Hold game replies so
// completion order and the point at which the user presses Stop are controlled.
async function loadEvaluator({ bypassMissingFormatter = false, validate } = {}) {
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
        inspections.push({ type, payload: structuredClone(payload), reply });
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
        warmup: { ok: true, schemaVersion: 4, workerSchemaVersion: 4 },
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
    document, Worker, navigator: { hardwareConcurrency: 3 },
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

test("selecting the budget actually stored in a partial dump enables resume", async () => {
  const page = await loadEvaluator();
  await page.importDump("fast.json", async () => savedDump("team"));
  const budget = page.nodes.get("sel-eval-budget");
  budget.value = "fast";
  budget.fire("change");
  assert.ok(page.nodes.has("btn-eval-resume"), "fast was marked incompatible with fast");
  page.click("btn-eval-resume");
  await settle();
  assert.equal(page.jobs[0].payload.battleIters, 3000);
  assert.equal(page.jobs[0].payload.previewIters, 12000);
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
  await page.importDump("first.json", async () => savedDump("team"));
  page.select("tab", "logs");
  page.select("gview", "replay");
  await settle();
  page.inspections.find(j => j.type === "replayScenes").reply(replayResponse("board"));
  await settle();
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

test("invalid custom iteration counts cannot silently launch a large fallback job", async () => {
  const page = await loadEvaluator();
  await page.pickRental();
  const budget = page.nodes.get("sel-eval-budget");
  budget.value = "custom";
  budget.fire("change");
  const iters = page.nodes.get("inp-eval-battle-iters");
  iters.value = "199";
  iters.fire("change");
  page.click("btn-eval-start");
  await settle();
  if (page.jobs.length) {
    assert.equal(page.nodes.get("inp-eval-battle-iters").value,
      String(page.jobs[0].payload.battleIters), "displayed budget differs from the worker payload");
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
