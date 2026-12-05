const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");
const { summarizeGames } = require("../evaluate-core.js");

const read = name => readFileSync(path.join(__dirname, "..", name), "utf8");
const opponent = { species: "Magikarp", level: 50, moves: ["Splash"] };
const distribution = id => ({ teams: [{ id, weight: 1, sets: [opponent] }] });
const settle = () => new Promise(resolve => setImmediate(resolve));

// Drive the classic scripts through the real entry point. Hold game replies so
// completion order and the point at which the user presses Stop are controlled.
async function loadEvaluator({ bypassMissingFormatter = false } = {}) {
  const nodes = new Map();
  const selectors = new Map();
  const jobs = [];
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
          const pick = /\bdata-pick-rental="(\d+)"/.exec(tag);
          if (pick) {
            const options = selectors.get("[data-pick-rental]") ?? [];
            options.push({ ...element(), dataset: { pickRental: pick[1] } });
            selectors.set("[data-pick-rental]", options);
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
      if (type === "runGame") {
        const { gameIndex, playerSide, opponentId } = payload;
        jobs.push({
          payload: structuredClone(payload),
          resolve: (outcome = "win") => reply({ gameIndex, playerSide, opponentId, outcome, turns: 2 }),
        });
        return;
      }
      const responses = {
        warmup: { ok: true, schemaVersion: 3, workerSchemaVersion: 3 },
        defaultOpponents: distribution("default"),
        validateTeam: {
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
    root, nodes, click, jobs, workers,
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
