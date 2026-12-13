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
    let s = String(v === undefined || v === null ? "" : v);
    // Defuse spreadsheet formula injection (CSV/Excel DDE) on string cells.
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) {
      s = "'" + s;
    }
    if (/[",\r\n]/.test(s)) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  }

  function formatCsvRatio(v) {
    return v === null || v === undefined ? "" : (v * 100).toFixed(2) + "%";
  }

  function escHtml(v) {
    return String(v === undefined || v === null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatSelectionText(slots, sets, speciesLabelFn) {
    if (!Array.isArray(slots) || slots.length === 0) return "";
    return slots
      .map((s1, idx) => {
        const set = Array.isArray(sets) ? sets[s1 - 1] : null;
        const name = set
          ? typeof speciesLabelFn === "function"
            ? speciesLabelFn(set.species)
            : set.species
          : `#${s1}`;
        return idx === 0 ? `[先発]${name}` : name;
      })
      .join(" / ");
  }

  function resultsCsv(opponents, gamesList, labelFn, opts) {
    const o = opts || {};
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
      (opponents || []).map((x) => x.id)
    );
    const oppById = new Map((opponents || []).map((x) => [x.id, x]));
    const list = Array.isArray(gamesList) ? gamesList : [];
    for (let i = 0; i < rowsSpec.length; i++) {
      const id = rowsSpec[i];
      const filtered =
        id === null ? list : list.filter((g) => g.opponentId === id);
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
    if (list.length > 0) {
      rows.push([]);
      rows.push([
        "対戦番号",
        "対戦相手",
        "自分の席",
        "結果",
        "点数",
        "ターン数",
        "自分選出",
        "相手選出",
        "battleSeed",
        "agent0Seed",
        "agent1Seed",
        "棋譜コード",
      ]);
      for (let i = 0; i < list.length; i++) {
        const g = list[i];
        const opp = oppById.get(g.opponentId);
        const oppLabel =
          typeof labelFn === "function" ? labelFn(g.opponentId) : g.opponentId;
        const pSel =
          g.selections && Array.isArray(g.selections.player)
            ? formatSelectionText(g.selections.player, o.playerSets, o.speciesLabelFn)
            : "";
        const oSel =
          g.selections && Array.isArray(g.selections.opponent)
            ? formatSelectionText(
                g.selections.opponent,
                opp ? opp.sets : null,
                o.speciesLabelFn
              )
            : "";
        const outcomeJa =
          g.outcome === "win"
            ? "勝"
            : g.outcome === "loss"
            ? "負"
            : g.outcome === "cap"
            ? "打切"
            : "分";
        rows.push([
          (g.gameIndex ?? i) + 1,
          oppLabel,
          g.playerSide === 1 ? "2P" : "1P",
          outcomeJa,
          scoreGame(g),
          g.turns ?? "",
          pSel,
          oSel,
          g.battleSeed ?? "",
          g.agent0Seed ?? (Array.isArray(g.agentSeeds) ? g.agentSeeds[0] : ""),
          g.agent1Seed ?? (Array.isArray(g.agentSeeds) ? g.agentSeeds[1] : ""),
          g.kifu || "",
        ]);
      }
    }
    // Prefix UTF-8 BOM so Japanese Excel opens the CSV cleanly without garbled text.
    return "\ufeff" + rows.map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";
  }

  function buildRunMetaPayload(run, meta) {
    const m = meta || {};
    return {
      format: "alphared-gen2-eval-v1",
      exportedAt: m.exportedAt || new Date().toISOString(),
      createdAt: (run && run.createdAt) || m.createdAt || new Date().toISOString(),
      ruleset: "castle-free",
      seed: run ? run.seed : 0,
      targetGames: run ? run.targetGames : 0,
      budgets: (run && run.budgets) || {
        battleIters: 0,
        previewIters: 0,
        adaptive: true,
        turnLimit: 500,
      },
      playerSourceLabel: (run && run.playerSourceLabel) || m.playerSourceLabel || "",
      player: run && run.player ? run.player : null,
      opponents: Array.isArray(run && run.opponents)
        ? run.opponents.map((o) => ({
            id: o.id,
            weight: o.weight,
            sets: o.sets,
            relaxed: Boolean(o.relaxed),
          }))
        : [],
    };
  }

  function serializeGameRecord(g) {
    return {
      gameIndex: g.gameIndex,
      playerSide: g.playerSide,
      opponentId: g.opponentId,
      battleSeed: g.battleSeed ?? null,
      agent0Seed: g.agent0Seed ?? null,
      agent1Seed: g.agent1Seed ?? null,
      seedStr: g.seedStr || null,
      outcome: g.outcome,
      turns: g.turns,
      selections: g.selections || null,
      winRateTrace: Array.isArray(g.winRateTrace) ? g.winRateTrace : [],
      rounds: Array.isArray(g.rounds) ? g.rounds : [],
      kifu: g.kifu || null,
      log: Array.isArray(g.log) ? g.log : [],
    };
  }

  // Raw NDJSON/JSONL battle log dump:
  // Line 1: {"type":"meta", ...}
  // Lines 2..N+1: {"type":"game", ..., "log":[...raw PS protocol lines...]}
  function exportLogsJsonl(run, meta) {
    const lines = [
      JSON.stringify({ type: "meta", ...buildRunMetaPayload(run, meta) }),
    ];
    const games = Array.isArray(run && run.games) ? run.games : [];
    for (let i = 0; i < games.length; i++) {
      lines.push(JSON.stringify({ type: "game", ...serializeGameRecord(games[i]) }));
    }
    return lines.join("\n") + "\n";
  }

  // Full single-file JSON dump (reloadable back into ?evaluate).
  function exportRunJson(run, meta) {
    const payload = buildRunMetaPayload(run, meta);
    const games = Array.isArray(run && run.games) ? run.games : [];
    return (
      JSON.stringify(
        {
          ...payload,
          summary: summarizeGames(games),
          games: games.map(serializeGameRecord),
        },
        null,
        2
      ) + "\n"
    );
  }

  function parseRunDump(text) {
    const trimmed = String(text || "").replace(/^\ufeff/, "").trim();
    if (!trimmed) {
      throw new Error("ファイルが空です。");
    }
    let meta = null;
    let rawGames = [];

    // Try JSON first; fall back to JSONL (NDJSON)
    let parsedJson = null;
    try {
      parsedJson = JSON.parse(trimmed);
    } catch (_) {
      parsedJson = null;
    }

    if (parsedJson && typeof parsedJson === "object" && !Array.isArray(parsedJson)) {
      if (parsedJson.type === "meta") {
        meta = parsedJson;
      } else if (Array.isArray(parsedJson.games) && parsedJson.player) {
        meta = parsedJson;
        rawGames = parsedJson.games;
      } else {
        throw new Error("計測ダンプJSONの形式が一致しません（player / games が見つかりません）。");
      }
    } else {
      const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
      for (let i = 0; i < lines.length; i++) {
        let row;
        try {
          row = JSON.parse(lines[i]);
        } catch (_) {
          throw new Error(`JSONL の ${i + 1} 行目が不正なJSONです。`);
        }
        if (!row || typeof row !== "object" || Array.isArray(row)) {
          throw new Error(`JSONL の ${i + 1} 行目がオブジェクトではありません。`);
        }
        if (row.type === "meta") {
          if (meta !== null) {
            throw new Error(`JSONL に複数のメタデータ行が含まれています（${i + 1}行目）。複数ランの連結ファイルは読み込めません。`);
          }
          if (rawGames.length > 0) {
            throw new Error(`JSONL のメタデータ行は先頭（対戦データより前）にある必要があります（${i + 1}行目）。`);
          }
          meta = row;
        } else if (row.type === "game" || typeof row.outcome === "string") {
          rawGames.push(row);
        } else {
          throw new Error(`JSONL の ${i + 1} 行目が未知のレコード形式です。`);
        }
      }
      if (!meta) {
        throw new Error("JSONL にメタデータ行（type: \"meta\"）が見つかりません。");
      }
    }

    if (meta.ruleset !== undefined && meta.ruleset !== "castle-free") {
      throw new Error(`非対応のルールセットです：「${meta.ruleset}」（castle-free のみ対応）。`);
    }
    if (!meta.player || !Array.isArray(meta.player.sets) || meta.player.sets.length === 0) {
      throw new Error("ダンプデータに計測対象パーティ（player.sets）が見つかりません。");
    }
    if (!Array.isArray(meta.opponents) || meta.opponents.length === 0) {
      throw new Error("ダンプデータに対戦相手リスト（opponents）が見つかりません。");
    }
    if (
      meta.targetGames !== undefined &&
      (typeof meta.targetGames !== "number" ||
        !Number.isSafeInteger(meta.targetGames) ||
        meta.targetGames < 0 ||
        meta.targetGames > 10000)
    ) {
      throw new Error("ダンプデータの targetGames が不正です（0〜10000 の整数である必要があります）。");
    }

    const seenOppIds = new Set();
    const rawOpps = [];
    for (let i = 0; i < meta.opponents.length; i++) {
      const o = meta.opponents[i];
      if (!o || typeof o !== "object") {
        throw new Error(`${i + 1}番目の対戦相手データが不正です。`);
      }
      const id = typeof o.id === "string" ? o.id.trim() : "";
      if (!id) {
        throw new Error(`${i + 1}番目の対戦相手に名前（id）がありません。`);
      }
      if (seenOppIds.has(id)) {
        throw new Error(`対戦相手ID「${id}」が重複しています。`);
      }
      seenOppIds.add(id);
      if (!Array.isArray(o.sets) || o.sets.length < 1 || o.sets.length > 6) {
        throw new Error(`対戦相手「${id}」の sets が不正です。`);
      }
      rawOpps.push({
        id,
        weight: typeof o.weight === "number" ? o.weight : 1,
        sets: o.sets,
        relaxed: Boolean(o.relaxed),
        warnings: [],
      });
    }
    const opponents = normalizeWeights(rawOpps);

    const gameMap = new Map();
    const games = [];
    for (let i = 0; i < rawGames.length; i++) {
      const g = rawGames[i];
      if (!g || typeof g !== "object" || Array.isArray(g)) {
        throw new Error(`${i + 1}件目の対戦レコードが不正です。`);
      }
      if (!["win", "loss", "tie", "cap"].includes(g.outcome)) {
        throw new Error(`${i + 1}件目の対戦結果（outcome: ${String(g.outcome)}）が不正です。`);
      }
      if (
        typeof g.gameIndex !== "number" ||
        !Number.isSafeInteger(g.gameIndex) ||
        g.gameIndex < 0 ||
        g.gameIndex >= 100000
      ) {
        throw new Error(`${i + 1}件目の gameIndex（${String(g.gameIndex)}）が不正です。`);
      }
      if (gameMap.has(g.gameIndex)) {
        throw new Error(`gameIndex ${g.gameIndex} が重複しています。`);
      }
      if (g.playerSide !== 0 && g.playerSide !== 1) {
        throw new Error(`gameIndex ${g.gameIndex} の playerSide（${String(g.playerSide)}）は 0 または 1 である必要があります。`);
      }
      const oppId = typeof g.opponentId === "string" ? g.opponentId.trim() : "";
      if (!seenOppIds.has(oppId)) {
        throw new Error(`gameIndex ${g.gameIndex} が未定義の対戦相手「${oppId}」を参照しています。`);
      }
      if (g.log !== undefined) {
        if (!Array.isArray(g.log) || g.log.some((line) => typeof line !== "string")) {
          throw new Error(`gameIndex ${g.gameIndex} の log は文字列配列である必要があります。`);
        }
      }
      const rec = {
        gameIndex: g.gameIndex,
        playerSide: g.playerSide,
        opponentId: oppId,
        battleSeed: g.battleSeed ?? null,
        agent0Seed: g.agent0Seed ?? null,
        agent1Seed: g.agent1Seed ?? null,
        seedStr: g.seedStr || null,
        outcome: g.outcome,
        turns: typeof g.turns === "number" && Number.isFinite(g.turns) ? g.turns : 0,
        selections: g.selections || null,
        winRateTrace: Array.isArray(g.winRateTrace) ? g.winRateTrace : [],
        rounds: Array.isArray(g.rounds) ? g.rounds : [],
        kifu: typeof g.kifu === "string" ? g.kifu : null,
        log: Array.isArray(g.log) ? g.log : [],
      };
      gameMap.set(rec.gameIndex, rec);
      games.push(rec);
    }
    games.sort((a, b) => a.gameIndex - b.gameIndex);

    const maxIdxPlusOne = games.length > 0 ? games[games.length - 1].gameIndex + 1 : 0;
    return {
      seed: typeof meta.seed === "number" && Number.isFinite(meta.seed) ? meta.seed >>> 0 : 0,
      createdAt: meta.createdAt || new Date().toISOString(),
      targetGames: Math.max(
        typeof meta.targetGames === "number" ? meta.targetGames : games.length,
        games.length,
        maxIdxPlusOne
      ),
      budgets: meta.budgets || {
        battleIters: 0,
        previewIters: 0,
        adaptive: true,
        turnLimit: 500,
      },
      playerSourceLabel: meta.playerSourceLabel || "ダンプ読み込み",
      player: {
        sets: meta.player.sets,
        ppups: Array.isArray(meta.player.ppups) ? meta.player.ppups : [],
        relaxed: Boolean(meta.player.relaxed),
      },
      opponents,
      gameMap,
      games,
    };
  }

  // Collapse per-decision winRateTrace into one point per (turn, preview) with valid numeric winRate.
  function collapseWinRateTrace(trace) {
    if (!Array.isArray(trace)) return [];
    const out = [];
    const seen = new Set();
    for (let i = 0; i < trace.length; i++) {
      const p = trace[i];
      if (!p || typeof p.winRate !== "number" || !Number.isFinite(p.winRate)) continue;
      const key = p.isPreview ? "P" : `T${p.turn}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({
        label: p.isPreview ? "選出" : `T${p.turn}`,
        turn: p.turn,
        round: typeof p.round === "number" ? p.round : i,
        isPreview: Boolean(p.isPreview),
        winRate: Math.max(0, Math.min(1, p.winRate)),
        choice: p.choice || "",
      });
    }
    return out;
  }

  function buildWinRateChartSvg(trace, opts) {
    const pts = collapseWinRateTrace(trace);
    if (pts.length === 0) return "";
    const o = opts || {};
    const clickable = Boolean(o.clickable);
    const activeRound = typeof o.activeRound === "number" ? o.activeRound : -1;
    const W = 620;
    const H = 164;
    const padL = 40;
    const padR = 18;
    const padT = 14;
    const padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const xOf = (i) =>
      pts.length <= 1 ? padL + plotW / 2 : padL + (i / (pts.length - 1)) * plotW;
    const yOf = (r) => padT + (1 - Math.max(0, Math.min(1, r))) * plotH;
    const poly = pts
      .map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.winRate).toFixed(1)}`)
      .join(" ");
    const stepLabel = Math.max(1, Math.ceil(pts.length / 12));

    const dots = pts
      .map((p, i) => {
        const cx = xOf(i).toFixed(1);
        const cy = yOf(p.winRate).toFixed(1);
        const pct = (p.winRate * 100).toFixed(1);
        const isActive = p.round === activeRound;
        const r = isActive ? 6.5 : 4.5;
        const fill = isActive ? "#c0392b" : "#1f6feb";
        const showLabel = i === 0 || i === pts.length - 1 || i % stepLabel === 0;
        const labelSvg = showLabel
          ? `<text x="${cx}" y="${H - 7}" font-size="10" fill="#555" text-anchor="middle">${escHtml(p.label)}</text>`
          : "";
        const attrs = clickable
          ? ` class="eval-chart-dot" data-jump-round="${p.round}" style="cursor:pointer"`
          : "";
        return (
          `<g${attrs}>` +
          `<title>${escHtml(p.label)}: ${pct}%${p.choice ? ` (${escHtml(p.choice)})` : ""}</title>` +
          `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="#fff" stroke-width="1.5"/>` +
          labelSvg +
          `</g>`
        );
      })
      .join("");

    return (
      `<svg class="eval-winrate-svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;height:auto;display:block" role="img" aria-label="勝率推移グラフ">` +
      `<line x1="${padL}" y1="${yOf(1)}" x2="${W - padR}" y2="${yOf(1)}" stroke="#dce3dc" stroke-width="1"/>` +
      `<line x1="${padL}" y1="${yOf(0.5)}" x2="${W - padR}" y2="${yOf(0.5)}" stroke="#b8c4b8" stroke-width="1" stroke-dasharray="4,3"/>` +
      `<line x1="${padL}" y1="${yOf(0)}" x2="${W - padR}" y2="${yOf(0)}" stroke="#dce3dc" stroke-width="1"/>` +
      `<text x="${padL - 6}" y="${yOf(1) + 4}" font-size="10" fill="#666" text-anchor="end">100%</text>` +
      `<text x="${padL - 6}" y="${yOf(0.5) + 4}" font-size="10" fill="#666" text-anchor="end">50%</text>` +
      `<text x="${padL - 6}" y="${yOf(0) + 4}" font-size="10" fill="#666" text-anchor="end">0%</text>` +
      (pts.length > 1
        ? `<polyline fill="none" stroke="#1f6feb" stroke-width="2" points="${poly}"/>`
        : "") +
      dots +
      `</svg>`
    );
  }

  // Self-contained, script-free HTML export of battle logs (restored from legacy evaluate-export.ts).
  function buildLogsHtml(run, gamesSubset, opts) {
    const o = opts || {};
    const list = Array.isArray(gamesSubset) ? gamesSubset : (run && run.games) || [];
    const labelFn = typeof o.opponentLabelFn === "function" ? o.opponentLabelFn : (id) => id;
    const spFn = typeof o.speciesLabelFn === "function" ? o.speciesLabelFn : (s) => s;
    const htmlMap = o.castleHtmlByGameIndex || new Map();
    const oppById = new Map(((run && run.opponents) || []).map((x) => [x.id, x]));
    const outcomeJa = (oc) =>
      oc === "win" ? "勝" : oc === "loss" ? "負" : oc === "cap" ? "打切" : "分";

    const nav = list
      .map((g) => {
        const n = g.gameIndex + 1;
        return `<a href="#game-${n}">第${n}戦(${outcomeJa(g.outcome)})</a>`;
      })
      .join(" · ");

    const sections = list
      .map((g) => {
        const n = g.gameIndex + 1;
        const opp = oppById.get(g.opponentId);
        const pSel =
          g.selections && Array.isArray(g.selections.player)
            ? formatSelectionText(
                g.selections.player,
                run && run.player ? run.player.sets : null,
                spFn
              )
            : "−";
        const oSel =
          g.selections && Array.isArray(g.selections.opponent)
            ? formatSelectionText(g.selections.opponent, opp ? opp.sets : null, spFn)
            : "−";
        const chartSvg = buildWinRateChartSvg(g.winRateTrace, { clickable: false });
        const castleHtml = htmlMap.get(g.gameIndex) || "";
        const rawLogText = Array.isArray(g.log) ? g.log.join("\n") : "";
        return (
          `<section id="game-${n}">` +
          `<h2>第${n}戦 — ${escHtml(labelFn(g.opponentId))} — ${outcomeJa(g.outcome)}</h2>` +
          `<p class="meta">席: ${g.playerSide === 1 ? "2P" : "1P"} / ターン数: ${escHtml(g.turns)} / battleSeed: ${escHtml(g.battleSeed ?? "−")}<br>` +
          `自分選出: ${escHtml(pSel)}<br>相手選出: ${escHtml(oSel)}</p>` +
          (chartSvg ? `<div class="chart"><h3>自分側 推定勝率推移</h3>${chartSvg}</div>` : "") +
          (castleHtml
            ? `<div class="castle-log">${castleHtml}</div>`
            : `<p class="meta">※日本語ログ未生成（下の生プロトコルログを参照してください）。</p>`) +
          (g.kifu
            ? `<details><summary>棋譜コード (NC2)</summary><pre>${escHtml(g.kifu)}</pre></details>`
            : "") +
          `<details><summary>生プロトコルログ (PS形式・${Array.isArray(g.log) ? g.log.length : 0}行)</summary><pre>${escHtml(rawLogText)}</pre></details>` +
          `<details><summary>対戦条件 (JSON)</summary><pre>${escHtml(
            JSON.stringify(
              {
                gameIndex: g.gameIndex,
                playerSide: g.playerSide,
                opponentId: g.opponentId,
                battleSeed: g.battleSeed,
                agent0Seed: g.agent0Seed,
                agent1Seed: g.agent1Seed,
                seedStr: g.seedStr,
                selections: g.selections,
              },
              null,
              2
            )
          )}</pre></details>` +
          `</section>`
        );
      })
      .join("\n");

    const overall = summarizeGames(list);
    const metaPayload = buildRunMetaPayload(run);
    return (
      `<!doctype html>\n<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">` +
      `<title>AlphaRed Gen2 パーティ計測 対戦ログ</title><style>` +
      `body{font:15px/1.65 system-ui,-apple-system,sans-serif;color:#1f2937;background:#f6f8fa;max-width:980px;margin:auto;padding:24px}` +
      `section{background:#fff;border:1px solid #d0d7de;border-radius:10px;padding:18px 20px;margin:20px 0}` +
      `h1{font-size:1.5rem;margin:0 0 8px}h2{font-size:1.15rem;margin:0 0 8px}h3{font-size:.95rem;margin:10px 0 6px;color:#374151}` +
      `.meta{color:#4b5563;font-size:.9rem}nav{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;line-height:1.9}` +
      `nav a{color:#0969da;text-decoration:none;white-space:nowrap}nav a:hover{text-decoration:underline}` +
      `.castle-log{background:#fffafa;border:1px solid #e5e7eb;border-radius:6px;padding:12px 16px;margin:12px 0;font-size:.92rem}` +
      `.castle-log p{margin:3px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;border:1px solid #e5e7eb;padding:10px;border-radius:6px;font-size:.82rem}` +
      `details{margin:8px 0}summary{cursor:pointer;font-weight:600;color:#24292f}` +
      `</style></head><body>` +
      `<h1>AlphaRed Gen2 パーティ計測 対戦ログ</h1>` +
      `<p class="meta">出力試合数: ${list.length}戦（勝 ${overall.win} / 負 ${overall.loss} / 分 ${overall.tie} / 打切 ${overall.cap}・平均点 ${
        overall.mean !== null ? (overall.mean * 100).toFixed(1) + "%" : "−"
      }） / Seed: ${escHtml(metaPayload.seed)} / 作成日時: ${escHtml(metaPayload.createdAt)}</p>` +
      `<nav>${nav}</nav>\n` +
      sections +
      `\n<details><summary>計測設定・パーティ定義 (JSON)</summary><pre>${escHtml(
        JSON.stringify(metaPayload, null, 2)
      )}</pre></details>` +
      `</body></html>\n`
    );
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
    exportLogsJsonl,
    exportRunJson,
    parseRunDump,
    collapseWinRateTrace,
    buildWinRateChartSvg,
    buildLogsHtml,
    formatSelectionText,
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
