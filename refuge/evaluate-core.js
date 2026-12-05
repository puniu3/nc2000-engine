// Pure deterministic scheduling, statistics, CSV export, and opponent-pool helpers
// for the ?evaluate party strength measurement tool.
(function (root) {
  function normalizeWeights(entries) {
    if (!Array.isArray(entries) || entries.length === 0) {
      throw new Error("対戦相手パーティが1件も登録されていません。");
    }
    for (let i = 0; i < entries.length; i++) {
      const w = entries[i].weight;
      if (typeof w !== "number" || !Number.isFinite(w) || w < 0) {
        throw new Error("対戦相手の出現比率（重み）は0以上の数値で指定してください。");
      }
    }
    let max = 0;
    for (let i = 0; i < entries.length; i++) {
      if (entries[i].weight > max) max = entries[i].weight;
    }
    if (max === 0) {
      throw new Error("対戦相手の出現比率（重み）がすべて0になっています。");
    }
    let total = 0;
    for (let i = 0; i < entries.length; i++) {
      total += entries[i].weight / max;
    }
    return entries.map((e) => ({
      ...e,
      weight: e.weight / max / total,
    }));
  }

  function seedWord(seed, index) {
    let x = ((seed >>> 0) + Math.imul((index + 1) >>> 0, 0x9e3779b9)) >>> 0;
    x = Math.imul(x ^ (x >>> 16), 0x21f0aaad) >>> 0;
    x = Math.imul(x ^ (x >>> 15), 0x735a2d97) >>> 0;
    return (x ^ (x >>> 15)) >>> 0;
  }

  const GOLDEN_RATIO_CONJUGATE = 0.6180339887498949;

  // Deterministic per-game schedule:
  // - Low-discrepancy Cranley-Patterson shifted golden-ratio draw matches opponent
  //   weights tightly across any prefix length (including Stop/Resume/Extend) while
  //   remaining marginally uniform and unbiased.
  // - Alternates 1P/2P seat (`gameIndex & 1`) to balance Castle's fixed 1P->2P EOT order.
  // - Assigns independent battleSeed and agentSeeds to every game so no two games replay
  //   the same PRNG trajectory.
  function gameSchedule(seed, gameIndex, opponents) {
    const mix = normalizeWeights(opponents).filter((e) => e.weight > 0);
    const u0 = seedWord(seed, 0) / 4294967296;
    const draw = (u0 + gameIndex * GOLDEN_RATIO_CONJUGATE) % 1;
    let acc = 0;
    let chosen = mix[mix.length - 1];
    for (let i = 0; i < mix.length; i++) {
      acc += mix[i].weight;
      if (draw < acc) {
        chosen = mix[i];
        break;
      }
    }
    const base = gameIndex * 3 + 1;
    return {
      gameIndex,
      playerSide: gameIndex & 1,
      opponentId: chosen.id,
      battleSeed: seedWord(seed, base),
      agentSeeds: [
        seedWord(seed, base + 1),
        seedWord(seed, base + 2),
      ],
    };
  }

  function scoreGame(game) {
    if (!game) return 0.5;
    if (game.outcome === "win") return 1;
    if (game.outcome === "loss") return 0;
    return 0.5;
  }

  function summarizeGames(gamesList) {
    const list = Array.isArray(gamesList) ? gamesList : [];
    const counts = { win: 0, loss: 0, tie: 0, cap: 0 };
    const scores = [];
    for (let i = 0; i < list.length; i++) {
      const g = list[i];
      if (!g || counts[g.outcome] === undefined) continue;
      counts[g.outcome]++;
      scores.push(scoreGame(g));
    }
    const games = scores.length;
    const mean =
      games > 0
        ? scores.reduce((a, b) => a + b, 0) / games
        : null;
    let interval = null;
    if (games >= 2 && mean !== null) {
      // Wilson score 95% CI on n independent bounded [0, 1] game scores.
      // Because Var(X) <= mu(1-mu) for any X in [0, 1] and low-discrepancy
      // opponent stratification only reduces variance relative to i.i.d. draws,
      // Wilson stays conservatively valid and never collapses to [100%, 100%].
      const n = games;
      const z = 1.959963984540054;
      const z2 = z * z;
      const denom = 1 + z2 / n;
      const center = (mean + z2 / (2 * n)) / denom;
      const half =
        (z * Math.sqrt((mean * (1 - mean)) / n + z2 / (4 * n * n))) / denom;
      interval = [Math.max(0, center - half), Math.min(1, center + half)];
    }
    return {
      ...counts,
      games,
      mean,
      interval,
      winRate: games > 0 ? counts.win / games : null,
    };
  }

  function csvCell(v) {
    const s = String(v === undefined || v === null ? "" : v);
    if (/[",\r\n]/.test(s)) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  }

  function formatCsvRatio(v) {
    return v === null || v === undefined ? "" : (v * 100).toFixed(2) + "%";
  }

  function resultsCsv(opponents, gamesList, labelFn) {
    const header = [
      "対戦相手",
      "対戦数",
      "勝",
      "負",
      "分",
      "打切",
      "勝率",
      "平均点",
      "95%信頼区間(下限)",
      "95%信頼区間(上限)",
    ];
    const rows = [header];
    const rowsSpec = [null].concat(
      (opponents || []).map((o) => o.id)
    );
    for (let i = 0; i < rowsSpec.length; i++) {
      const id = rowsSpec[i];
      const filtered =
        id === null ? gamesList : gamesList.filter((g) => g.opponentId === id);
      const s = summarizeGames(filtered);
      const label =
        id === null
          ? "全体"
          : typeof labelFn === "function"
          ? labelFn(id)
          : id;
      rows.push([
        label,
        s.games,
        s.win,
        s.loss,
        s.tie,
        s.cap,
        formatCsvRatio(s.winRate),
        formatCsvRatio(s.mean),
        s.interval ? formatCsvRatio(s.interval[0]) : "",
        s.interval ? formatCsvRatio(s.interval[1]) : "",
      ]);
    }
    // Prefix UTF-8 BOM so Japanese Excel opens the CSV cleanly without garbled text.
    return "\ufeff" + rows.map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";
  }

  function parseOpponentDistributionJson(text) {
    let raw;
    try {
      raw = JSON.parse(text);
    } catch (_) {
      throw new Error("対戦相手ファイルの形式が正しくありません（JSONとして読み込めませんでした）。");
    }
    if (!raw || !Array.isArray(raw.teams) || raw.teams.length === 0) {
      throw new Error("対戦相手ファイルに teams 配列が見つかりません。");
    }
    const seen = new Set();
    const out = [];
    for (let i = 0; i < raw.teams.length; i++) {
      const entry = raw.teams[i];
      if (!entry || typeof entry !== "object") {
        throw new Error(`${i + 1}番目の対戦相手データが不正です。`);
      }
      const id = typeof entry.id === "string" ? entry.id.trim() : "";
      if (!id) {
        throw new Error(`${i + 1}番目の対戦相手に名前（id）がありません。`);
      }
      if (seen.has(id)) {
        throw new Error(`対戦相手の名前「${id}」が重複しています。`);
      }
      seen.add(id);
      const weight =
        typeof entry.weight === "number"
          ? entry.weight
          : typeof entry.drawWeight === "number"
          ? entry.drawWeight
          : NaN;
      if (!Number.isFinite(weight) || weight < 0) {
        throw new Error(`対戦相手「${id}」の出現比率（weight）が正しくありません。`);
      }
      if (!Array.isArray(entry.sets) || entry.sets.length < 1 || entry.sets.length > 6) {
        throw new Error(`対戦相手「${id}」のポケモン一覧（sets）は1〜6匹で指定してください。`);
      }
      out.push({
        id,
        weight,
        sets: entry.sets,
      });
    }
    return normalizeWeights(out);
  }

  function exportOpponentDistributionJson(opponents) {
    const teams = (opponents || []).map((o) => ({
      id: o.id,
      weight: o.weight,
      sets: o.sets,
    }));
    return JSON.stringify({ teams }, null, 2);
  }

  function defaultWorkerCount(hardwareConcurrency) {
    const hc = Number.isFinite(hardwareConcurrency) && hardwareConcurrency >= 1
      ? Math.floor(hardwareConcurrency)
      : 2;
    if (hc <= 2) return 1;
    return Math.min(4, hc - 1);
  }

  function maxWorkerCount(hardwareConcurrency) {
    const hc = Number.isFinite(hardwareConcurrency) && hardwareConcurrency >= 1
      ? Math.floor(hardwareConcurrency)
      : 4;
    return Math.min(8, Math.max(1, hc));
  }

  function randomSeed32() {
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      const buf = new Uint32Array(1);
      crypto.getRandomValues(buf);
      return buf[0] >>> 0;
    }
    return ((Math.random() * 4294967296) >>> 0) ^ (Date.now() >>> 0);
  }

  const API = {
    normalizeWeights,
    seedWord,
    gameSchedule,
    scoreGame,
    summarizeGames,
    resultsCsv,
    parseOpponentDistributionJson,
    exportOpponentDistributionJson,
    defaultWorkerCount,
    maxWorkerCount,
    randomSeed32,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = API;
  } else {
    root.EvaluateCore = API;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
