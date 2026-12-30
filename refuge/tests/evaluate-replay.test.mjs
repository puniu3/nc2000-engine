import assert from "node:assert/strict";
import { once } from "node:events";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import {
  initSync, EvalMatch, EvalAnalyzer, eval_validate_team, eval_default_opponents,
  eval_render_log_html, eval_replay_scenes,
} from "../pkg/refuge_wasm.js";
import core from "../evaluate-core.js";
import analytics from "../evaluate-analysis.js";

initSync({ module: readFileSync(new URL("../pkg/refuge_wasm_bg.wasm", import.meta.url)) });

function team(...members) {
  const sets = members.map(([species, moves, level = 50]) => ({ species, moves, level }));
  const result = JSON.parse(eval_validate_team(JSON.stringify(sets), "sets"));
  assert.ok(result.ok, result.fatalError);
  return result.sets;
}

const replay = spec => JSON.parse(eval_replay_scenes(JSON.stringify(spec)));

function analyze(spec, { round = 1, side = 0, open = false, plies = 0, seed = 41 } = {}) {
  const agent = new EvalAnalyzer(JSON.stringify(spec), round, side, open, 200, seed);
  try {
    const state = JSON.parse(agent.step(200));
    assert.ok(state.done);
    const report = JSON.parse(agent.report(plies, 31));
    assert.equal(report.schema, "nc2000-analysis-v1");
    assert.equal(report.round, round);
    assert.equal(report.side, side);
    return report;
  } finally {
    agent.free();
  }
}

function play(spec, limit) {
  const match = new EvalMatch(
    JSON.stringify(spec.p1Sets), JSON.stringify(spec.p1Ppups ?? []), false,
    JSON.stringify(spec.p2Sets), JSON.stringify(spec.p2Ppups ?? []), false,
    spec.playerSide, spec.battleSeed, 1, 2, limit, 200, 200
  );
  try {
    for (let i = 0; i < 64; i++) {
      const result = JSON.parse(match.step(200));
      if (result.done) {
        assert.deepEqual(JSON.parse(match.step(1)), result, "terminal step lost its payload");
        return result;
      }
    }
    assert.fail("short fixture never terminated");
  } finally {
    match.free();
  }
}

function stats(spec, result) {
  return analytics.analyzeRunGames({
    player: { sets: spec.p1Sets },
    opponents: [{ id: "foe", sets: spec.p2Sets }],
    games: [{
      opponentId: "foe", playerSide: 0, outcome: "win", log: result.fullLog,
      selections: { player: result.meta.p1Selection, opponent: result.meta.p2Selection },
    }],
  });
}

const attacker = team(["Pikachu", ["Thunderbolt"]]);
const defender = team(["Magikarp", ["Splash"]]);
const duel = {
  p1Sets: attacker, p2Sets: defender, battleSeed: 1, playerSide: 0,
  rounds: [["team 1", "team 1"], ["move thunderbolt", "move splash"]],
};
const replacement = {
  ...duel,
  p2Sets: team(["Magikarp", ["Splash"]], ["Ditto", ["Splash"]]),
  rounds: [
    ["team 1", "team 1, 2"], ["move thunderbolt", "move splash"],
    [null, "switch 2"], ["move thunderbolt", "move splash"],
  ],
};

test("a real 2P result survives JSONL and NC2 including a one-sided replacement", () => {
  const spec = {
    p1Sets: team(["Magikarp", ["Splash"], 1], ["Sunkern", ["Splash"], 1]),
    p2Sets: attacker, battleSeed: 1, playerSide: 1,
  };
  const game = play(spec, 4);
  assert.equal(game.outcome, "win");
  assert.match(game.kifu, /^NC2-/);
  const run = {
    player: { sets: spec.p2Sets }, opponents: [{ id: "foe", sets: spec.p1Sets, weight: 1 }],
    games: [{ ...game, gameIndex: 1, playerSide: 1, opponentId: "foe", battleSeed: 1 }],
    targetGames: 2,
  };
  const [saved] = core.parseRunDump(core.exportLogsJsonl(run)).games;
  const raw = replay({ ...spec, rounds: saved.rounds });
  const decoded = replay({ kifu: saved.kifu });
  assert.deepEqual(decoded.fullLog, game.log);
  assert.deepEqual(raw.scenes, decoded.scenes);
  assert.deepEqual(raw.finalState, decoded.finalState);
  assert.equal(decoded.meta.playerSide, 1);
  assert.equal(decoded.meta.outcome, "p2");
  assert.deepEqual(decoded.meta.p2Selection, saved.selections.player);
  assert.deepEqual(decoded.scenes.flatMap(s => s.rawLogSlice), game.log);
  assert.deepEqual(decoded.scenes.map(s => s.played), game.rounds);
  assert.ok(decoded.scenes.some(s => s.needsChoice[0] && !s.needsChoice[1]));
  for (const p of saved.winRateTrace) {
    const scene = decoded.scenes[p.round];
    assert.equal(scene.played[1], p.choice);
    assert.equal(scene.turn, p.turn);
    assert.equal(scene.isPreview, p.isPreview);
  }
});

test("custom PP Ups survive raw replay without advertising a lossy NC2 code", () => {
  const spec = { ...duel, p1Ppups: [[0]] };
  const game = play(spec, 1);
  assert.equal(game.kifu, null);
  const rd = replay({ ...spec, rounds: game.rounds });
  assert.deepEqual(rd.fullLog, game.log);
  const move = state => state.sides[0].party[0].moves[0];
  assert.equal(move(rd.scenes[1].state).maxPp, 15);
  assert.equal(move(rd.finalState).pp, 14);
});

test("Sketch's mandatory zero PP Ups do not suppress a lossless NC2 export", () => {
  const validated = JSON.parse(eval_validate_team(JSON.stringify([
    { speciesId: "smeargle", level: 50, moves: ["sketch"], ppups: [3] },
  ]), "js_mons"));
  assert.ok(validated.ok, validated.fatalError);
  assert.deepEqual(validated.ppups, [[0]]);
  const spec = { ...duel, p1Sets: validated.sets };
  const game = play({ ...spec, p1Ppups: validated.ppups }, 1);
  const control = play(spec, 1);
  assert.deepEqual(game.log, replay({ kifu: control.kifu }).fullLog);
  assert.ok(game.kifu, "default PP on a move with no PP boosts prevented export");
  assert.deepEqual(replay({ kifu: game.kifu }).fullLog, game.log);
});

test("replay metadata counts completed turns at the cap, excluding the next request", () => {
  const spec = { ...duel, p1Sets: defender };
  const game = play(spec, 1);
  assert.equal(game.outcome, "cap");
  assert.equal(game.turns, 1);
  assert.equal(replay({ kifu: game.kifu }).meta.turns, game.turns);
});

test("a raw round cannot omit one of the required choices", () => {
  assert.deepEqual(replay(replacement).scenes[2].needsChoice, [false, true]);
  const rounds = [duel.rounds[0], ["move thunderbolt", null]];
  assert.throws(() => replay({ ...duel, rounds }));
});

test("a replay cannot silently truncate submitted actions after the winning turn", () => {
  assert.equal(replay(duel).meta.outcome, "p1");
  assert.throws(() => replay({ ...duel, rounds: [...duel.rounds, duel.rounds[1]] }));
});

test("Castle HTML and the standalone file treat imported names, protocol and SVG text as data", () => {
  const marker = '<span data-untrusted="1">選出 & "名"</span>';
  const log = [
    '|switch|p1a: A|' + marker + '|12/12',
    '|move|p1a: A|' + marker + '|p2a: B',
    '|-hitcount|p2a: B|' + marker,
    '|-start|p1a: A|typechange|' + marker,
    '|-sidestart|p2: B|' + marker,
  ];
  const castle = eval_render_log_html(JSON.stringify(log), marker, marker);
  assert.match(castle, /&lt;span/);
  const game = {
    gameIndex: 0, opponentId: marker, outcome: "tie", kifu: marker, log,
    winRateTrace: [{ turn: marker, choice: marker, winRate: 0.5 }],
  };
  const html = core.buildLogsHtml({ games: [game] }, null, {
    castleHtmlByGameIndex: new Map([[0, castle]]),
  });
  assert.doesNotMatch(html, /<span data-untrusted|<script\b/i);
  assert.match(html, /&lt;span data-untrusted/);
});

const duplicate = {
  ...duel,
  p1Sets: team(["Pikachu", ["Tackle"]], ["Pikachu", ["Thunderbolt"]]),
  rounds: [["team 2, 1", "team 1"], duel.rounds[1]],
};

test("the second copy leading gets both its own move and its KO", () => {
  const result = replay(duplicate);
  assert.equal(result.meta.outcome, "p1");
  assert.deepEqual(result.meta.p1Selection, [2, 1]);
  const a = stats(duplicate, result);
  assert.deepEqual({
    kos: a.ownMons.map(m => m.kos), uses: a.moveUsage.map(m => m.uses),
  }, { kos: [0, 1], uses: [0, 1] });
});

test("restored blind analysis uses the selected copy's moves even when species and level match", () => {
  const scene = replay(duplicate).scenes[1];
  const report = analyze(duplicate);
  const own = scene.state.sides[0];
  const actual = own.party[own.active].moves.map(m => m.id);
  assert.deepEqual(report.actions.filter(a => a.kind === "move").map(a => a.move), actual);
  assert.deepEqual(report.damage.mine.map(m => m.move), actual);
});

test("Explosion excludes only the user from KO credit, not its replacement dying to Spikes", () => {
  const spec = {
    ...duel,
    p1Sets: team(["Cloyster", ["Spikes", "Ice Beam", "Protect"]]),
    p2Sets: team(["Sunkern", ["Endure", "Splash"], 1], ["Golem", ["Explosion"], 20]),
    rounds: [
      ["team 1", "team 1, 2"], ["move spikes", "move splash"],
      ["move icebeam", "move endure"], ["move protect", "switch 2"],
      ["move spikes", "move explosion"], [null, "switch 2"],
    ],
  };
  const rd = replay(spec);
  assert.ok(rd.fullLog.some(l => l.includes("0 fnt|[from] Spikes")));
  assert.equal(rd.fullLog.filter(l => l.startsWith("|faint|p2")).length, 2);
  const a = stats(spec, rd);
  assert.equal(a.events.oppExplosions, 1);
  assert.equal(a.ownMons[0].kos, 1);
});

test("open-sheet analysis can inspect an evaluator-approved one-member opponent", () => {
  const game = play(duel, 1);
  const rep = analyze({ kifu: game.kifu }, { open: true });
  assert.deepEqual(rep.damage.theirs.map(m => m.move), ["splash"]);
});

test("a forced action with no search does not get a fabricated 50% equilibrium", () => {
  const rep = analyze(duel, { plies: 1 });
  assert.equal(rep.best, "move thunderbolt");
  assert.equal(rep.damage.mine[0].ko, "always");
  if (!rep.iterations) assert.equal(rep.equilibrium?.value ?? null, null);
});

test("forced replacement does not recommend damage against an already fainted target", () => {
  const sc = replay(replacement).scenes[2];
  assert.equal(sc.state.sides[1].party[0].hp, 0);
  const rep = analyze(replacement, { side: 1, round: 2 });
  assert.equal(rep.best, "switch 2");
  assert.ok(!rep.damage.theirs.some(row => row.hitsGuaranteed === 0),
    "the wait side was awarded a guaranteed zero-hit KO");
});

const pool = JSON.parse(eval_default_opponents()).teams;
const fullTeam = pool[0].sets;
const mirror = {
  p1Sets: fullTeam, p2Sets: fullTeam, battleSeed: 1, playerSide: 0,
  rounds: [["team 1, 2, 3", "team 2, 1, 3"], ["move curse", "move spikes"]],
};

const live = JSON.parse(readFileSync(new URL("../../data/live-search.json", import.meta.url), "utf8"));
const previewBudget = live.unknownPreview;
const battleCap = live.battle.adaptive;
const analysisBudget = 300000;

test("zero-budget evaluation uses live selection and adaptive battle targets on both seats", () => {
  const sets = JSON.stringify(fullTeam);
  const match = new EvalMatch(sets, "[]", false, sets, "[]", false, 1, 1, 1, 2, 1, 0, 0);
  try {
    const step = n => JSON.parse(match.step(n));
    for (const side of [0, 1]) {
      const selection = step(previewBudget + 1);
      assert.equal(selection.side, side);
      assert.ok(selection.isPreview);
      assert.equal(selection.target, previewBudget);
      assert.equal(selection.iterations, previewBudget);
    }
    const first = step(battleCap);
    assert.equal(first.side, 0);
    assert.equal(first.isPreview, false);
    assert.equal(first.target, battleCap);
    assert.ok(first.iterations > 0 && first.iterations <= battleCap);
    const second = step(1);
    assert.equal(second.side, 1);
    assert.equal(second.isPreview, false);
    assert.equal(second.target, battleCap);
    const result = step(battleCap);
    assert.ok(result.done);
    assert.equal(result.winRateTrace[0].iterations, previewBudget);
    const used = result.winRateTrace[1].iterations;
    assert.ok(used > 0 && used <= battleCap);
  } finally {
    match.free();
  }
});

test("automatic analysis selects the phase budget across seats and visibility modes", () => {
  for (const round of [0, 1]) {
    for (const side of [0, 1]) {
      for (const open of [false, true]) {
        const agent = new EvalAnalyzer(JSON.stringify(mirror), round, side, open, 0, 41);
        try {
          const state = JSON.parse(agent.step(1));
          assert.equal(state.done, false);
          assert.equal(state.iterations, 1);
          assert.equal(state.target, round ? analysisBudget : previewBudget);
          assert.equal(JSON.parse(agent.report(0, 31)).preview, round === 0);
        } finally {
          agent.free();
        }
      }
    }
  }
});

test("explicit analysis iteration limits remain bounded separately for preview and battle", () => {
  for (const round of [0, 1]) {
    const cap = round ? analysisBudget : previewBudget;
    for (const requested of [1, 200, 300001, 720000, 0xffffffff]) {
      const agent = new EvalAnalyzer(JSON.stringify(mirror), round, 0, true, requested, 41);
      try {
        const first = JSON.parse(agent.step(1));
        assert.equal(first.target, Math.min(cap, Math.max(200, requested)));
        if (requested <= 200) {
          const last = JSON.parse(agent.step(1000));
          assert.equal(last.done, true);
          assert.equal(last.iterations, 200);
          assert.deepEqual(JSON.parse(agent.step(1)), last);
        }
      } finally {
        agent.free();
      }
    }
  }
});

test("open preview reports legality, not sample frequencies, for fixed legal triples", () => {
  const rep = analyze(mirror, { round: 0, open: true });
  assert.ok(rep.preview && rep.matrix.cols.length > 1);
  for (const col of rep.matrix.cols) {
    // The replay engine must accept this choice in the very same fixed preview.
    replay({ ...mirror, rounds: [[mirror.rounds[0][0], col.input]] });
    assert.equal(col.available, 1, col.input);
  }
});

test("an equilibrium over displayed replies is normalized or explicitly unavailable", () => {
  const rep = analyze(mirror, { open: true });
  assert.ok(rep.matrix.cols.length > 0);
  const mix = rep.equilibrium?.theirs;
  if (!mix?.length) return;
  assert.equal(mix.length, rep.matrix.cols.length);
  assert.ok(Math.abs(mix.reduce((s, p) => s + p, 0) - 1) < 1e-9, JSON.stringify(mix));
});

// The same module-worker adapter as the Pages tests. Keep the real WASM and
// message boundary in the loop, including for errors returned as JS strings.
function workerClient(t) {
  const worker = new Worker(new URL("./pages-worker.mjs", import.meta.url), {
    workerData: new URL("../evaluate-worker.js", import.meta.url).href,
  });
  t.after(() => worker.terminate());
  let id = 0;
  return async (type, payload) => {
    worker.postMessage({ id: ++id, type, payload });
    for (;;) {
      const [message] = await once(worker, "message", { signal: AbortSignal.timeout(10000) });
      assert.equal(message.id, id);
      if (message.type !== "progress") return message;
    }
  };
}

test("a bad replay choice containing a runtime error word does not disable the worker", async t => {
  const call = workerClient(t);
  const bad = await call("replayScenes", {
    ...duel, rounds: [duel.rounds[0], ["move unreachable", "move splash"]],
  });
  assert.equal(bad.ok, false);
  assert.match(bad.error, /move unreachable/);
  const good = await call("replayScenes", duel);
  assert.ok(good.ok, JSON.stringify(good));
  assert.equal(good.result.meta.outcome, "p1");
});

test("analyzeScene forwards seed zero unchanged to WASM", async t => {
  const call = workerClient(t);
  const response = await call("analyzeScene", {
    spec: mirror, targetRound: 1, side: 0, openInfo: true,
    iterations: 200, seedWord: 0, linePlies: 0, lineSeed: 31,
  });
  assert.ok(response.ok, response.error);
  const expected = analyze(mirror, { open: true, seed: 0 });
  const visits = rep => Object.fromEntries(rep.actions.map(a => [a.input, a.visits]));
  assert.deepEqual(visits(response.result), visits(expected));
});

test("the evaluator worker advertises v13 and the live production limits", async t => {
  const call = workerClient(t);
  const { ok, result } = await call("warmup");
  assert.ok(ok);
  assert.equal(result.policyEpoch, "policy-v13");
  assert.equal(result.castlePolicyEpoch, "castle-policy-v13");
  assert.equal(result.battleAdaptiveCap, battleCap);
  assert.equal(result.previewIters, previewBudget);
  assert.equal(result.analyzeBattleIters, analysisBudget);
});

test("worker analysis spends the full selection and battle budgets for zero and omitted iterations", async t => {
  const call = workerClient(t);
  const battle = { ...duel, p1Sets: team(["Pikachu", ["Thunderbolt", "Growl"]]) };
  for (const payload of [
    { spec: mirror, targetRound: 0, iterations: 0 },
    { spec: battle, targetRound: 1 },
  ]) {
    const reply = await call("analyzeScene", { ...payload, side: 0, seedWord: 41, linePlies: 0 });
    assert.ok(reply.ok, reply.error);
    assert.equal(reply.result.preview, payload.targetRound === 0);
    assert.equal(reply.result.iterations, payload.targetRound ? analysisBudget : previewBudget);
  }
});
