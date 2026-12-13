const assert = require("node:assert/strict");
const { test } = require("node:test");
const core = require("../evaluate-core.js");
const { analyzeRunGames, parsePsExport } = require("../evaluate-analysis.js");

function fixture() {
  const sets = [{ species: "Pikachu", level: 50, moves: ["Thunderbolt"] }];
  const opponents = [{
    id: '相手, "A"', weight: 1, sets: [{ species: "Magikarp", level: 50, moves: ["Splash"] }],
  }];
  const seed = 41;
  // A stopped run with a hole is valid. Its recorded game must keep its original index.
  const { gameIndex, playerSide, opponentId, battleSeed, agentSeeds } =
    core.gameSchedule(seed, 1, opponents);
  return {
    seed, targetGames: 2, player: { sets, ppups: [[0]], relaxed: false }, opponents,
    games: [{
      gameIndex, playerSide, opponentId, battleSeed, agent0Seed: agentSeeds[1], agent1Seed: agentSeeds[0],
      outcome: "win", turns: 1, selections: { player: [1], opponent: [1], p1: [1], p2: [1] },
      rounds: [["team 1", "team 1"], ["move splash", "move thunderbolt"]],
      winRateTrace: [{ round: 1, turn: 1, choice: "move thunderbolt", winRate: 0 }],
      seedStr: null, kifu: null,
      log: [
        "|switch|p1a: Magikarp|Magikarp, L50|126/126",
        "|switch|p2a: Pikachu|Pikachu, L50|141/141", "|turn|1",
        "|move|p2a: Pikachu|Thunderbolt|p1a: Magikarp",
        "|split|p1", "|-damage|p1a: Magikarp|0 fnt", "|-damage|p1a: Magikarp|0 fnt",
        "|faint|p1a: Magikarp", "|win|P2",
      ],
    }],
  };
}

test("JSON and JSONL preserve seat, sparse indices, PP Ups, raw strings and zero estimates", () => {
  const run = fixture();
  run.games[0].log.unshift('|message|選出 "A" & B\r\n次行');
  for (const dump of [core.exportLogsJsonl, core.exportRunJson]) {
    const restored = core.parseRunDump("\ufeff" + dump(run).replaceAll("\n", "\r\n"));
    assert.deepEqual(restored.games, run.games);
    assert.equal(restored.gameMap.get(1), restored.games[0]);
    assert.deepEqual(restored.player, run.player);
    assert.equal(core.collapseWinRateTrace(restored.games[0].winRateTrace)[0].winRate, 0);
    const stats = analyzeRunGames(restored, { playerSide: 1 });
    assert.equal(stats.ownMons[0].kos, 1);
    assert.equal(stats.moveUsage[0].uses, 1);
    assert.equal(analyzeRunGames(restored, { playerSide: 0 }).totalGames, 0);
  }
});

test("concatenating two independent JSONL runs cannot rebind old games to the last header", () => {
  const first = fixture();
  const second = fixture();
  second.player.sets[0].species = "Raichu";
  second.seed = 17;
  second.games = [];
  assert.throws(() => core.parseRunDump(core.exportLogsJsonl(first) + core.exportLogsJsonl(second)));
});

for (const [description, change] of [
  ["conflicting results for the same game index", d => d.games.push({ ...d.games[0], outcome: "loss" })],
  ["an unknown outcome that would erase the only game", d => { d.games[0].outcome = "won"; }],
  ["a negative game index that cannot be resumed", d => { d.games[0].gameIndex = -1; }],
  ["an invalid seat that would silently swap both parties", d => { d.games[0].playerSide = 2; }],
  ["a game referencing a missing opponent", d => { d.games[0].opponentId = "absent"; }],
  ["two different teams sharing one opponent ID", d => d.opponents.push({
    ...d.opponents[0], sets: d.player.sets,
  })],
  ["a foreign ruleset that would be re-exported as castle-free", d => { d.ruleset = "gen2ou"; }],
  ["a structured object in a raw string log", d => { d.games[0].log[0] = { event: "switch" }; }],
]) {
  test("dump import rejects " + description, () => {
    const d = JSON.parse(core.exportRunJson(fixture()));
    change(d);
    assert.throws(() => core.parseRunDump(JSON.stringify(d)));
  });
}

test("the resume queue cannot receive a non-finite game count from a small JSON file", () => {
  // 1e400 is valid JSON syntax. Check the parser only, never launch the queue.
  const source = core.exportRunJson(fixture()).replace(/"targetGames":\s*2/, '"targetGames":1e400');
  assert.equal(JSON.parse(source).targetGames, Infinity);
  assert.throws(() => core.parseRunDump(source));
});

test("spreadsheet export writes untrusted opponent and replay fields as text", () => {
  const run = fixture();
  run.opponents[0].id = run.games[0].opponentId = "=1+2";
  run.games[0].kifu = "=3+4";
  const imported = core.parseRunDump(core.exportRunJson(run));
  const csv = core.resultsCsv(imported.opponents, imported.games);
  assert.doesNotMatch(csv, /(?:^|,|\n)"?=(?:1\+2|3\+4)/m);
});

test("a missing protocol does not count as a death or evidence of an unused move", () => {
  const run = fixture();
  run.games[0].log = [];
  const a = analyzeRunGames(run);
  assert.equal(a.events.gamesWithLog, 0);
  assert.equal(a.ownMons[0].picked, 1);
  assert.deepEqual({
    survival: a.ownMons[0].survivalRate, usage: a.moveUsage[0].useRate,
    unused: a.moveUsage[0].unused,
  }, { survival: null, usage: null, unused: false });
});

test("a missing public split line cannot hide a KO and declare the fainted player alive", () => {
  const run = fixture();
  run.games[0].playerSide = 0;
  run.games[0].outcome = "loss";
  run.player.sets = run.opponents[0].sets;
  run.games[0].log.splice(6, 1);
  const a = analyzeRunGames(run);
  assert.equal(a.ownMons[0].survived, 0);
  assert.equal(a.ownMons[0].faints, 1);
});

test("PS import does not silently coerce a malformed numeric property into a different set", () => {
  const result = parsePsExport("Pikachu\nLevel: 5e1\nHappiness: high\n- Return");
  assert.ok(result.findings.length, JSON.stringify(result.sets));
});
