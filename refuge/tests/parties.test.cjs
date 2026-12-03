const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { execFileSync, spawnSync } = require("node:child_process");
const pd0 = require("../pd0.js");
const data = require("../data.js");
const vocab = pd0.buildVocab(data);
const repo = path.resolve(__dirname, "../..");

// One level-50 Pikachu, DV 1234, HP DV 10, HP effort 0, Thunderbolt +1
// (code 86, 18 PP), Sketch +0 (code 167, 1 PP), Surf Mail (182).
const token = "1_x_25_50_1_2_3_4_0_1_2_3_4_86_167_0_0_18_1_0_0_1_0_0_0_105_0_182";
const mon = {
  speciesId: "pikachu", level: 50, itemId: "surfmail",
  moves: ["thunderbolt", "sketch"], ppups: [1, 0], ko: "1234", dos: [0, 1, 2, 3, 4],
};

test("Castle cookie fields, export/import, and repeated wait2 slots", () => {
  assert.equal(pd0.encodePd0([mon], vocab), token);
  assert.deepEqual(pd0.decodePd0(token, vocab), [mon]);
  assert.deepEqual(pd0.extractSavedHtmlParties(pd0.buildSavedHtml([mon], vocab), vocab), [[mon]]);
  // EUC-JP for 「城」. ASCII-only fixtures would exercise the UTF-8 path too.
  const input = Buffer.concat([
    Buffer.from('<meta charset="EUC-JP"><title>'), Buffer.from([0xbe, 0xeb]),
    Buffer.from(`</title><!-- <input name=C value="bad_x_data"> --><input value="0,${token},1,${token}," name="PD">`),
  ]);
  assert.match(pd0.decodeHtmlBytes(input), /城/);
  assert.deepEqual(pd0.extractSavedHtmlParties(input, vocab), [[mon], [mon]]);
});

test("invalid bare PD0 cannot be silently truncated to a different valid record", () => {
  const invalid = token + "oops";
  assert.throws(() => pd0.decodePd0(invalid, vocab));
  // The file-import UI accepts bare PD0 as well as HTML. Either an empty
  // result or a parse error is fine. Presenting a successful import is not.
  let parties;
  try {
    parties = pd0.extractSavedHtmlParties(invalid, vocab);
  } catch {
    return;
  }
  assert.deepEqual(parties, []);
});

for (const [field, bad, description] of [
  [15, 999, "more PP than the move can have"],
  [17, 5, "PP in an empty move slot"],
  [23, 0, "zero maximum HP"],
  [24, 1, "nonzero reserved field"],
]) {
  test(`saved-party import detects ${description}`, () => {
    const fields = token.slice(4).split("_");
    fields[field] = String(bad);
    assert.throws(() => pd0.decodePd0("1_x_" + fields.join("_"), vocab));
  });
}

test("every shipped rental survives saved-HTML export and import", () => {
  execFileSync("python3", ["tools/build-refuge-data.py", "--check"], { cwd: repo });
  assert.ok(data.rentals.length > 0);
  for (const rental of data.rentals) {
    const normalized = rental.mons.map(m => pd0.normalizeMon(m, vocab));
    assert.deepEqual(pd0.extractSavedHtmlParties(pd0.buildSavedHtml(normalized, vocab), vocab),
      [normalized], rental.id);
  }
});

function generatorFixture(t, sets) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "refuge-generator-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const generator = "tools/build-refuge-data.py";
  for (const file of [generator, "data/gen2stadium2.json", "data/i18n-ja.json",
    "crates/castle-wire/src/vocab.rs"]) {
    const dest = path.join(root, file);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(path.join(repo, file), dest);
  }
  const pool = path.join(root, "data/team-pool-v5/team-pool.json");
  fs.mkdirSync(path.dirname(pool), { recursive: true });
  fs.writeFileSync(pool, JSON.stringify({ teams: [{ id: "sample", sets }] }));
  const summary = execFileSync("python3", [generator], { cwd: root, encoding: "utf8" });
  const output = path.join(root, "refuge/data.js");
  return { root, generator, output, summary, rental: require(output).rentals[0] };
}

test("generator preserves Castle's typed Hidden Power defaults for a rental without IVs", t => {
  const { rental } = generatorFixture(t, [
    { species: "Zapdos", moves: ["Hidden Power Ice"], level: 50 },
  ]);
  const generated = rental.mons[0];
  assert.equal(pd0.calcHiddenPower(...pd0.parseKo(generated.ko)).type, "Ice");
});

for (const [item, canonical] of [["Flower Mail", "mail"], ["Park Ball", "sportball"]]) {
  test(`Castle's ${item} alias produces a usable rental item`, t => {
    const { rental } = generatorFixture(t, [{ species: "Pikachu", level: 50, moves: ["Tackle"], item }]);
    assert.equal(pd0.normalizeMon(rental.mons[0], vocab).itemId, canonical);
  });
}

test("generator reports the size of its UTF-8 artifact in bytes", t => {
  const { output, summary } = generatorFixture(t, [{ species: "Pikachu", moves: ["Tackle"] }]);
  assert.equal(Number(summary.match(/\((\d+) bytes\)/)[1]), fs.statSync(output).size);
});

test("--check detects data drift without rewriting the file", t => {
  const { generator, root, output } = generatorFixture(t, [{ species: "Pikachu", moves: ["Tackle"] }]);
  execFileSync("python3", [generator, "--check"], { cwd: root });
  fs.appendFileSync(output, "// stale\n");
  const before = fs.readFileSync(output);
  const run = spawnSync("python3", [generator, "--check"], { cwd: root, encoding: "utf8" });
  assert.equal(run.status, 1, run.stderr);
  assert.match(run.stderr, /out of date/i);
  assert.deepEqual(fs.readFileSync(output), before);
});
