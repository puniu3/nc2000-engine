// Castle-style static UI for ?evaluate party strength measurement (AlphaRed).
// Shares data.js, pd0.js, evaluate-core.js, and refuge-wasm with Refuge without
// modifying Refuge's / experience or mutating Refuge's saved parties.
(function () {
  if (typeof window !== "undefined" && !window.__REFUGE_EVALUATE_MODE__) {
    return;
  }
  window.__REFUGE_APP_LOADED__ = true;

  const DATA = window.REFUGE_DATA;
  const PD0 = window.RefugePd0;
  const CORE = window.EvaluateCore;
  if (!DATA || !PD0 || !CORE) {
    if (typeof window.__REFUGE_FAIL_BOOT__ === "function") {
      window.__REFUGE_FAIL_BOOT__("LOAD");
    }
    return;
  }

  const VOCAB = PD0.buildVocab(DATA);
  const STORAGE_PARTIES_KEY = "nc2000_refuge_parties_v1";
  const EXPECTED_SCHEMA_VERSION = 3;
  const TURN_LIMIT = 500;
  const MAX_IMPORT_FILE_BYTES = 2 * 1024 * 1024;
  const PUBLIC_URL = "https://puniu3.github.io/nc2000-engine/?evaluate";

  function esc(s) {
    return String(s === undefined || s === null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setTitle(t) {
    if (typeof document !== "undefined") {
      document.title = t;
    }
  }

  function formatPercent(v) {
    return v === null || v === undefined ? "−" : `${(v * 100).toFixed(1)}%`;
  }

  function loadRefugeSavedParties() {
    try {
      const raw = localStorage.getItem(STORAGE_PARTIES_KEY);
      if (!raw) return [];
      const arr = JSON.parse(raw);
      if (!Array.isArray(arr)) return [];
      const out = [];
      for (let i = 0; i < arr.length; i++) {
        try {
          out.push(PD0.decodePd0(arr[i], VOCAB));
        } catch (_) {}
      }
      return out;
    } catch (_) {
      return [];
    }
  }

  function defaultMonForm() {
    return {
      lv: "50",
      syu: "",
      waza: ["", "", "", ""],
      ppup: ["3", "3", "3", "3"],
      item: "",
      dos: ["63", "63", "63", "63", "63"],
      ko: "FFFF",
    };
  }

  function monFromForm(f) {
    return PD0.normalizeMon(
      {
        species: f.syu,
        level: f.lv,
        item: f.item,
        moves: f.waza,
        ppups: f.ppup,
        ko: f.ko,
        dos: f.dos,
      },
      VOCAB
    );
  }

  function formFromMon(m) {
    const sp = VOCAB.speciesById.get(m.speciesId);
    const it = m.itemId && VOCAB.itemById.get(m.itemId) ? VOCAB.itemById.get(m.itemId).jp : "";
    const waza = [0, 1, 2, 3].map((i) =>
      m.moves[i] && VOCAB.moveById.get(m.moves[i]) ? VOCAB.moveById.get(m.moves[i]).jp : ""
    );
    const ppup = [0, 1, 2, 3].map((i) =>
      String(m.ppups && m.ppups[i] !== undefined && m.ppups[i] !== null ? m.ppups[i] : 3)
    );
    return {
      lv: String(m.level),
      syu: sp ? sp.jp : m.speciesId,
      waza,
      ppup,
      item: it,
      dos: (m.dos || [63, 63, 63, 63, 63]).map(String),
      ko: m.ko || "FFFF",
    };
  }

  function ppupOptionsHtml(selectedVal) {
    const sel = String(selectedVal !== undefined && selectedVal !== null ? selectedVal : "3");
    return ["0", "1", "2", "3"]
      .map((v) => `<OPTION VALUE="${v}"${v === sel ? " SELECTED" : ""}>${v}`)
      .join("");
  }

  function renderMonInputFields(f) {
    return (
      `<TT>` +
      `ＬＶ <INPUT TYPE="text" NAME="LV" SIZE="3" MAXLENGTH="3" VALUE="${esc(f.lv)}">` +
      `　種族 <INPUT TYPE="text" NAME="SYU" SIZE="10" MAXLENGTH="14" VALUE="${esc(f.syu)}">` +
      `　　　　　　ポイントアップ<BR>` +
      [0, 1, 2, 3]
        .map(
          (i) =>
            `　　 技${i + 1} <INPUT TYPE="text" NAME="WAZA${i + 1}" SIZE="14" MAXLENGTH="16" VALUE="${esc(f.waza[i])}">` +
            `　　　　　　　　<SELECT NAME="PPUP${i + 1}">${ppupOptionsHtml(f.ppup[i])}</SELECT><BR>`
        )
        .join("") +
      `アイテム <INPUT TYPE="text" NAME="ITEM" SIZE="14" MAXLENGTH="16" VALUE="${esc(f.item)}">` +
      `　努力値 ` +
      [0, 1, 2, 3, 4]
        .map((i) => `<INPUT TYPE="text" NAME="DO${i + 1}" SIZE="2" MAXLENGTH="2" VALUE="${esc(f.dos[i])}">`)
        .join("") +
      `　個体値 <INPUT TYPE="text" NAME="KO" SIZE="4" MAXLENGTH="4" VALUE="${esc(f.ko)}">` +
      `</TT><BR>`
    );
  }

  function readMonInputFields(formEl) {
    return {
      lv: formEl.elements.LV.value.trim(),
      syu: formEl.elements.SYU.value.trim(),
      waza: [
        formEl.elements.WAZA1.value.trim(),
        formEl.elements.WAZA2.value.trim(),
        formEl.elements.WAZA3.value.trim(),
        formEl.elements.WAZA4.value.trim(),
      ],
      ppup: [
        formEl.elements.PPUP1.value,
        formEl.elements.PPUP2.value,
        formEl.elements.PPUP3.value,
        formEl.elements.PPUP4.value,
      ],
      item: formEl.elements.ITEM.value.trim(),
      dos: [
        formEl.elements.DO1.value.trim(),
        formEl.elements.DO2.value.trim(),
        formEl.elements.DO3.value.trim(),
        formEl.elements.DO4.value.trim(),
        formEl.elements.DO5.value.trim(),
      ],
      ko: formEl.elements.KO.value.trim(),
    };
  }

  function formatPartySummaryLines(mons) {
    const names = mons.map((m) => {
      const sp = VOCAB.speciesById.get(m.speciesId);
      return PD0.padCastle(sp ? sp.jp : m.speciesId, 10);
    });
    const lvs = mons.map((m) => `LV${String(m.level).padStart(2, " ")}      `);
    return { line1: names.join(""), line2: lvs.join("") };
  }

  function toId(raw) {
    return String(raw === undefined || raw === null ? "" : raw)
      .toLowerCase()
      .replace(/[^a-z0-9]/g, "");
  }

  function speciesJpFromName(raw) {
    const id = toId(raw);
    const sp = VOCAB.speciesById.get(id);
    return sp ? sp.jp : raw;
  }

  function moveJpFromName(raw) {
    const id = toId(raw);
    const mv = VOCAB.moveById.get(id);
    return mv ? mv.jp : raw;
  }

  function itemJpFromName(raw) {
    if (!raw) return "なし";
    const id = toId(raw);
    const it = VOCAB.itemById.get(id);
    return it ? it.jp : raw;
  }

  function downloadFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---- Environment & Worker RPC helpers ----
  function checkBrowserEnvironment() {
    if (typeof location !== "undefined" && location.protocol === "file:") {
      return {
        ok: false,
        remedyUrl: PUBLIC_URL,
        error:
          "保存したHTMLファイルを直接開いているため動作しません。公開ページ（" +
          PUBLIC_URL +
          "）からアクセスしてください。",
      };
    }
    if (typeof Worker === "undefined" || typeof WebAssembly === "undefined") {
      return {
        ok: false,
        error:
          "お使いのブラウザは必要な機能（Web Worker / WebAssembly）に対応していません。Chrome・Safari・Edge・Firefox の最新版で開き直してください。",
      };
    }
    return { ok: true };
  }

  function formatWorkerError(err) {
    const msg = err && err.message ? err.message : String(err || "不明なエラー");
    if (/out of memory|memory|allocation|oom/i.test(msg)) {
      return "ブラウザのメモリが不足しました。同時計算数を 1 に下げて、ページを再読み込みしてください。";
    }
    if (/failed to fetch|networkerror|import|script|load/i.test(msg)) {
      return "計測プログラムの読み込みに失敗しました。通信環境を確認のうえ、ページを再読み込みしてください。";
    }
    return msg;
  }

  class EvalWorkerClient {
    constructor(onProgress) {
      this.worker = new Worker("./evaluate-worker.js", { type: "module" });
      this.nextId = 1;
      this.pending = new Map();
      this.terminated = false;
      this.onProgress = onProgress || null;
      this.worker.onmessage = (event) => {
        const msg = event.data || {};
        if (msg.type === "progress") {
          if (this.onProgress) this.onProgress(msg);
          return;
        }
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.result);
        } else {
          const e = new Error(msg.error || "計測ワーカーでエラーが発生しました。");
          e.fatal = Boolean(msg.fatal);
          e.cancelled = Boolean(msg.cancelled);
          entry.reject(e);
        }
      };
      this.worker.onerror = (ev) => {
        const msg = (ev && ev.message) || "計測プログラムの実行中にエラーが発生しました。";
        const err = new Error(formatWorkerError(new Error(msg)));
        err.fatal = true;
        this.rejectAll(err);
      };
    }

    rejectAll(err) {
      for (const [, entry] of this.pending.entries()) {
        entry.reject(err);
      }
      this.pending.clear();
    }

    request(type, payload) {
      if (this.terminated) {
        return Promise.reject(new Error("計測ワーカーは既に終了しています。"));
      }
      const id = this.nextId++;
      return new Promise((resolve, reject) => {
        this.pending.set(id, { resolve, reject });
        try {
          this.worker.postMessage({ id, type, payload });
        } catch (err) {
          this.pending.delete(id);
          reject(err);
        }
      });
    }

    async warmup() {
      const res = await this.request("warmup", {});
      if (
        !res ||
        res.schemaVersion !== EXPECTED_SCHEMA_VERSION ||
        res.workerSchemaVersion !== EXPECTED_SCHEMA_VERSION
      ) {
        const e = new Error(
          "ブラウザに古いプログラムが残っているため起動できませんでした。ページを強制再読み込みしてください。"
        );
        e.fatal = true;
        throw e;
      }
      return res;
    }

    terminate() {
      if (this.terminated) return;
      this.terminated = true;
      const err = new Error("計測を中止しました。");
      err.cancelled = true;
      this.rejectAll(err);
      try {
        this.worker.terminate();
      } catch (_) {}
    }
  }

  // ---- Application State ----
  const hc = typeof navigator !== "undefined" ? navigator.hardwareConcurrency : 2;
  const maxWorkers = CORE.maxWorkerCount(hc);
  const initialWorkers = CORE.defaultWorkerCount(hc);

  const state = {
    screen: "EVAL_MAIN",
    ready: false,
    bootError: "",
    bootRemedyUrl: "",
    errorMsg: "",
    infoMsg: "",

    // Controller worker for validation & default opponents
    controlWorker: null,
    warmupInfo: null,

    // User party (Castle JsMonSpec[] + WASM validation)
    partyMons: [],
    partySourceLabel: "",
    partyValidation: null, // { ok, fatalError, sets, ppups, relaxed, warnings }
    validatingParty: false,
    validationSeq: 0,

    // Opponent distribution
    defaultOpponents: [], // [{ id, weight, sets, relaxed, warnings }]
    opponents: [],
    usingCustomOpponents: false,
    defaultLabelIndex: new Map(),
    oppImportToken: 0,

    // Evaluation settings
    gamesInput: "32",
    workerCount: initialWorkers,

    // Active / latest run
    running: false,
    runToken: 0,
    activeWorkers: [],
    workerSlots: [], // live progress per worker slot
    run: null,
    // run = {
    //   seed, configKey, targetPairs, opponents, player,
    //   gameMap: Map<pairIndex, { 0?: game, 1?: game, opponentId }>,
    //   pairs: Array<{ index, opponentId, games: [g0, g1] }>
    // }

    // Sub-screen editing state (identical to Refuge PDINPUT screens)
    editSlot: 0,
    monForm: defaultMonForm(),
    newDraftMons: [],
    newAppendMode: false,
    bulkRows: [],
    importBusy: false,
    importToken: 0,
  };

  function opponentDisplayLabel(id) {
    if (!state.usingCustomOpponents && state.defaultLabelIndex.has(id)) {
      return `相手${state.defaultLabelIndex.get(id)}`;
    }
    return id;
  }

  function buildConfigKey() {
    if (!state.partyValidation || !state.partyValidation.ok || state.opponents.length === 0) {
      return null;
    }
    return JSON.stringify({
      player: {
        sets: state.partyValidation.sets,
        ppups: state.partyValidation.ppups,
        relaxed: state.partyValidation.relaxed,
      },
      opponents: state.opponents.map((o) => ({
        id: o.id,
        weight: o.weight,
        sets: o.sets,
        relaxed: o.relaxed,
      })),
    });
  }

  function parseGameCount() {
    const clean = PD0.foldFullwidth(state.gamesInput).trim();
    if (!/^\d+$/.test(clean)) return null;
    const n = parseInt(clean, 10);
    if (!Number.isSafeInteger(n) || n < 2 || n % 2 !== 0 || n > 10000) return null;
    return n;
  }

  function completedGameCount(run) {
    if (!run) return 0;
    let total = 0;
    for (const entry of run.gameMap.values()) {
      if (entry[0]) total++;
      if (entry[1]) total++;
    }
    return total;
  }

  async function ensureControlWorker() {
    if (state.controlWorker && !state.controlWorker.terminated) {
      return state.controlWorker;
    }
    const w = new EvalWorkerClient();
    state.controlWorker = w;
    try {
      const info = await w.warmup();
      state.warmupInfo = info;
      return w;
    } catch (err) {
      w.terminate();
      if (state.controlWorker === w) state.controlWorker = null;
      throw err;
    }
  }

  async function validateCurrentParty() {
    const seq = ++state.validationSeq;
    if (!Array.isArray(state.partyMons) || state.partyMons.length === 0) {
      state.partyValidation = null;
      state.validatingParty = false;
      render();
      return;
    }
    state.validatingParty = true;
    render();
    try {
      const w = await ensureControlWorker();
      const res = await w.request("validateTeam", {
        format: "js_mons",
        data: state.partyMons,
      });
      if (seq !== state.validationSeq) return;
      state.partyValidation = res;
      state.validatingParty = false;
      render();
    } catch (err) {
      if (seq !== state.validationSeq) return;
      state.validatingParty = false;
      if (err && err.fatal) {
        enterFatal(err);
      } else {
        state.partyValidation = {
          ok: false,
          fatalError: formatWorkerError(err),
        };
        render();
      }
    }
  }

  async function validateOpponentsList(rawOpponents) {
    const w = await ensureControlWorker();
    const out = [];
    for (let i = 0; i < rawOpponents.length; i++) {
      const entry = rawOpponents[i];
      const v = await w.request("validateTeam", {
        format: "sets",
        data: entry.sets,
      });
      if (!v || !v.ok) {
        throw new Error(
          `対戦相手「${entry.id}」のデータにエラーがあります：${(v && v.fatalError) || "不正なデータ"}`
        );
      }
      out.push({
        id: entry.id,
        weight: entry.weight,
        sets: v.sets,
        relaxed: Boolean(v.relaxed),
        warnings: Array.isArray(v.warnings) ? v.warnings : [],
      });
    }
    return CORE.normalizeWeights(out);
  }

  function enterFatal(err) {
    stopWorkersOnly();
    state.running = false;
    state.ready = false;
    state.bootError = formatWorkerError(err);
    state.bootRemedyUrl = (err && err.remedyUrl) || "";
    render();
  }

  function stopWorkersOnly() {
    state.runToken++;
    for (let i = 0; i < state.activeWorkers.length; i++) {
      state.activeWorkers[i].terminate();
    }
    state.activeWorkers = [];
    state.workerSlots = [];
  }

  function stopEvaluation(message) {
    stopWorkersOnly();
    state.running = false;
    if (message) {
      state.infoMsg = message;
    }
    render();
  }

  function launchEvaluation(run) {
    if (state.running) return;
    state.oppImportToken++;
    state.errorMsg = "";
    state.infoMsg = "";
    state.run = run;
    state.running = true;
    const token = ++state.runToken;

    // Build deterministic queue of uncompleted (pairIndex, playerSide) jobs.
    const queue = [];
    const oppById = new Map(run.opponents.map((o) => [o.id, o]));
    for (let pairIdx = 0; pairIdx < run.targetPairs; pairIdx++) {
      const sched = CORE.pairSchedule(run.seed, pairIdx, run.opponents);
      const existing = run.gameMap.get(pairIdx);
      for (let playerSide = 0; playerSide < 2; playerSide++) {
        if (existing && existing[playerSide]) continue;
        const opp = oppById.get(sched.opponentId);
        if (!opp) {
          state.running = false;
          state.errorMsg = `対戦相手「${sched.opponentId}」が見つかりません。`;
          render();
          return;
        }
        queue.push({
          pairIndex: pairIdx,
          playerSide,
          opponentId: opp.id,
          opponent: opp,
          battleSeed: sched.battleSeed,
          agentSeeds: sched.agentSeeds,
        });
      }
    }

    if (queue.length === 0) {
      state.running = false;
      state.infoMsg = "指定された対戦数の計測はすべて完了しています。";
      render();
      return;
    }

    const numWorkers = Math.min(
      Math.max(1, Math.min(maxWorkers, state.workerCount)),
      queue.length
    );
    state.workerSlots = new Array(numWorkers).fill("準備中...");
    state.activeWorkers = [];
    render();

    let completedWorkers = 0;
    let aborted = false;

    const finishIfAllDone = () => {
      if (token !== state.runToken || aborted) return;
      completedWorkers++;
      if (completedWorkers >= numWorkers) {
        stopWorkersOnly();
        state.running = false;
        state.infoMsg = `計測が完了しました（全 ${completedGameCount(run)} 戦）。`;
        render();
      }
    };

    const runSlotLoop = async (slotIdx) => {
      const client = new EvalWorkerClient((prog) => {
        if (token !== state.runToken) return;
        const gameNo = prog.pairIndex * 2 + prog.playerSide + 1;
        const sideText = prog.playerSide === 0 ? "先攻" : "後攻";
        const phaseText =
          prog.isPreview || prog.turn === 0
            ? "選出中"
            : `ターン${prog.turn} 思考中`;
        state.workerSlots[slotIdx] = `第${gameNo}戦（${sideText}・${opponentDisplayLabel(
          prog.opponentId
        )}）${phaseText}`;
        renderLiveArea();
      });
      state.activeWorkers.push(client);

      try {
        await client.warmup();
        while (token === state.runToken && !aborted) {
          const job = queue.shift();
          if (!job) break;
          const gameNo = job.pairIndex * 2 + job.playerSide + 1;
          const sideText = job.playerSide === 0 ? "先攻" : "後攻";
          state.workerSlots[slotIdx] = `第${gameNo}戦（${sideText}・${opponentDisplayLabel(
            job.opponentId
          )}）開始中...`;
          renderLiveArea();

          const p1IsPlayer = job.playerSide === 0;
          const p1Sets = p1IsPlayer ? run.player.sets : job.opponent.sets;
          const p1Ppups = p1IsPlayer ? run.player.ppups : [];
          const p1Relaxed = p1IsPlayer ? run.player.relaxed : job.opponent.relaxed;
          const p2Sets = p1IsPlayer ? job.opponent.sets : run.player.sets;
          const p2Ppups = p1IsPlayer ? [] : run.player.ppups;
          const p2Relaxed = p1IsPlayer ? job.opponent.relaxed : run.player.relaxed;
          const agent0Seed = p1IsPlayer ? job.agentSeeds[0] : job.agentSeeds[1];
          const agent1Seed = p1IsPlayer ? job.agentSeeds[1] : job.agentSeeds[0];

          const result = await client.request("runGame", {
            pairIndex: job.pairIndex,
            playerSide: job.playerSide,
            opponentId: job.opponentId,
            p1Sets,
            p1Ppups,
            p1Relaxed,
            p2Sets,
            p2Ppups,
            p2Relaxed,
            battleSeed: job.battleSeed,
            agent0Seed,
            agent1Seed,
            turnLimit: TURN_LIMIT,
            battleIters: 0,
            previewIters: 0,
          });
          if (token !== state.runToken || aborted) return;

          let pairEntry = run.gameMap.get(result.pairIndex);
          if (!pairEntry) {
            pairEntry = { opponentId: result.opponentId };
            run.gameMap.set(result.pairIndex, pairEntry);
          }
          pairEntry[result.playerSide] = {
            playerSide: result.playerSide,
            outcome: result.outcome,
            turns: result.turns,
          };
          if (pairEntry[0] && pairEntry[1]) {
            const already = run.pairs.some((p) => p.index === result.pairIndex);
            if (!already) {
              run.pairs.push({
                index: result.pairIndex,
                opponentId: pairEntry.opponentId,
                games: [pairEntry[0], pairEntry[1]],
              });
              run.pairs.sort((a, b) => a.index - b.index);
            }
          }
          renderLiveArea();
        }
        state.workerSlots[slotIdx] = "待機中";
        renderLiveArea();
        finishIfAllDone();
      } catch (err) {
        if (token !== state.runToken || (err && err.cancelled)) return;
        aborted = true;
        stopWorkersOnly();
        state.running = false;
        state.errorMsg = formatWorkerError(err);
        render();
      }
    };

    for (let i = 0; i < numWorkers; i++) {
      runSlotLoop(i);
    }
  }

  function startNewEvaluation() {
    if (state.running) return;
    const count = parseGameCount();
    if (count === null) {
      state.errorMsg = "対戦数は 2 以上の偶数（最大 10000）で入力してください。";
      render();
      return;
    }
    const configKey = buildConfigKey();
    if (!configKey) {
      state.errorMsg = "計測できるパーティと対戦相手を設定してください。";
      render();
      return;
    }
    const run = {
      seed: CORE.randomSeed32(),
      configKey,
      targetPairs: count / 2,
      opponents: state.opponents.map((o) => ({ ...o })),
      player: {
        sets: state.partyValidation.sets,
        ppups: state.partyValidation.ppups,
        relaxed: state.partyValidation.relaxed,
      },
      gameMap: new Map(),
      pairs: [],
    };
    launchEvaluation(run);
  }

  function resumeEvaluation(addMore) {
    if (state.running || !state.run) return;
    const configKey = buildConfigKey();
    if (!configKey || configKey !== state.run.configKey) {
      state.errorMsg = "パーティまたは対戦相手が変更されたため、続きからは再開できません。";
      render();
      return;
    }
    if (addMore) {
      const count = parseGameCount();
      if (count === null) {
        state.errorMsg = "追加する対戦数は 2 以上の偶数で入力してください。";
        render();
        return;
      }
      state.run.targetPairs = Math.max(
        state.run.targetPairs,
        state.run.pairs.length
      ) + count / 2;
    }
    launchEvaluation(state.run);
  }

  // ---- Render Helpers (Authentic Castle HTML) ----
  function renderNoticeBanner() {
    let html = "";
    if (state.errorMsg) {
      html += `<p><font color="red"><b>ERROR! ${esc(state.errorMsg).replace(/\n/g, "<br>")}</b></font></p>`;
    }
    if (state.infoMsg) {
      html += `<p><font color="Navy"><b>${esc(state.infoMsg)}</b></font></p>`;
    }
    return html;
  }

  function renderPartyBlock() {
    const savedParties = loadRefugeSavedParties();
    const disabled = state.running ? " disabled" : "";

    let partyDisplay = "";
    if (state.partyMons.length === 0) {
      partyDisplay =
        `<p>まだ計測するパーティが設定されていません。<br>` +
        `下のボタンからパーティを読み込むか、新しく作成してください。</p>`;
    } else {
      const blocks = state.partyMons
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          const itemJp =
            m.itemId && VOCAB.itemById.get(m.itemId)
              ? VOCAB.itemById.get(m.itemId).jp
              : "なし";
          const mvLines = [0, 1, 2, 3]
            .map((i) => {
              const mid = m.moves[i];
              const jp = mid
                ? PD0.padCastle(VOCAB.moveById.get(mid).jp, 14)
                : "　　　−　　　";
              const pp = mid ? `＋${m.ppups[i]}` : "　";
              return `　　技${i + 1}　${esc(jp)}　　　　　　　　${pp}`;
            })
            .join("\n");
          const spLabel = sp ? sp.jp : m.speciesId;
          const spLink = state.running
            ? `<b>${esc(PD0.padCastle(spLabel, 10))}</b>`
            : `<a href="#" data-edit-slot="${idx}">${esc(PD0.padCastle(spLabel, 10))}</a>`;
          return (
            `<tt><pre>No.${idx + 1}　ＬＶ ${m.level}　種族 ${spLink}　　　　　ポイントアップ\n` +
            `${mvLines}\n` +
            `アイテム ${esc(PD0.padCastle(itemJp, 16))}　努力値 ${m.dos.join(",")}　個体値 ${esc(m.ko)}</pre></tt>`
          );
        })
        .join("");

      const sourceNote = state.partySourceLabel
        ? `<p><font color="Gray">読み込み元：${esc(state.partySourceLabel)}</font></p>`
        : "";

      partyDisplay =
        sourceNote +
        `<p>※ポケモン名をクリックすると、その1匹だけ個別に修正できます。</p>` +
        blocks;
    }

    let validationHtml = "";
    if (state.partyMons.length > 0) {
      if (state.validatingParty) {
        validationHtml = `<p>ルールを確認しています...</p>`;
      } else if (state.partyValidation) {
        if (!state.partyValidation.ok) {
          validationHtml = `<p><font color="red"><b>パーティにエラーがあるため計測できません：</b><br>${esc(
            state.partyValidation.fatalError
          ).replace(/\n/g, "<br>")}</font></p>`;
        } else {
          const warns = state.partyValidation.warnings || [];
          if (warns.length === 0) {
            validationHtml = `<p><font color="DarkGreen"><b>ルール確認：城ルール（ニンテンドウカップ2000・一撃必殺なし）に適合しています。</b></font></p>`;
          } else {
            const relaxedNote = state.partyValidation.relaxed
              ? `<br><font color="DarkRed">※最小3匹のレベル合計が155を超えているため、このパーティでは選出レベル合計上限(155)を緩和して計測します。</font>`
              : "";
            validationHtml =
              `<p><font color="DarkRed"><b>ルール確認（以下の警告がありますが、このまま計測できます）：</b></font>${relaxedNote}</p>` +
              `<ul>` +
              warns.map((w) => `<li>${esc(w.text)}</li>`).join("") +
              `</ul>`;
          }
        }
      }
    }

    const savedBtnLabel =
      savedParties.length > 0
        ? `避難所の保存パーティから選ぶ（${savedParties.length}件）`
        : `避難所の保存パーティから選ぶ`;

    const editBtns =
      state.partyMons.length > 0
        ? ` <input type="button" id="btn-eval-bulk" value="一括変更"${disabled}>` +
          (state.partyMons.length < 6
            ? ` <input type="button" id="btn-eval-add-mon" value="１匹追加"${disabled}>`
            : "")
        : "";

    return (
      `<h2 style="color:Goldenrod">１．計測するパーティ</h2>` +
      partyDisplay +
      `<p>` +
      `<input type="button" id="btn-eval-saved" value="${esc(savedBtnLabel)}"${disabled}> ` +
      `<input type="button" id="btn-eval-import-html" value="保存用ＨＴＭＬから再現"${disabled}> ` +
      `<input type="button" id="btn-eval-rental" value="レンタルパーティから選ぶ"${disabled}> ` +
      `<input type="button" id="btn-eval-new" value="新規パーティ作成"${disabled}>` +
      editBtns +
      `</p>` +
      validationHtml
    );
  }

  function renderSettingsBlock() {
    const disabled = state.running ? " disabled" : "";
    const validGames = parseGameCount();
    const configKey = buildConfigKey();
    const canStart = Boolean(state.ready && !state.running && !state.validatingParty && configKey && validGames !== null);
    const compatible = Boolean(state.run && configKey && state.run.configKey === configKey);
    const hasRemaining = Boolean(
      state.run && completedGameCount(state.run) < state.run.targetPairs * 2
    );

    const workerOptions = [];
    for (let i = 1; i <= maxWorkers; i++) {
      workerOptions.push(
        `<option value="${i}"${i === state.workerCount ? " selected" : ""}>${i}</option>`
      );
    }

    const startLabel = state.run ? "新しく計測開始" : "計測開始";
    let buttons =
      `<input type="button" id="btn-eval-start" value="${startLabel}"${canStart ? "" : " disabled"}> `;
    if (state.run && !state.running) {
      if (compatible && hasRemaining) {
        buttons += `<input type="button" id="btn-eval-resume" value="続きから再開"> `;
      }
      if (compatible && validGames !== null) {
        buttons += `<input type="button" id="btn-eval-extend" value="対戦を追加（＋${validGames}戦）"> `;
      }
    }
    if (state.running) {
      buttons += `<input type="button" id="btn-eval-stop" value="中止"> `;
    }

    const gamesWarning =
      validGames === null
        ? `<br><font color="red">※対戦数は 2 以上の偶数を入力してください（例：32）。</font>`
        : "";
    const changedWarning =
      state.run && !compatible && !state.running
        ? `<p><font color="DarkRed">※パーティまたは対戦相手が変更されたため、前回の続きからは再開できません。「新しく計測開始」を押してください。</font></p>`
        : "";

    return (
      `<h2 style="color:Goldenrod">２．計測の設定・開始</h2>` +
      `<p>` +
      `対戦数：<input type="text" id="inp-eval-games" size="5" maxlength="5" value="${esc(state.gamesInput)}"${disabled}> 戦` +
      `　（先攻・後攻を入れ替えた2戦1組で計測するため、偶数を指定してください）` +
      gamesWarning +
      `<br>` +
      `同時計算数：<select id="sel-eval-workers"${disabled}>${workerOptions.join("")}</select> 並列` +
      `　（数字を増やすと速くなりますが、パソコンが重くなる場合は 1〜2 に下げてください）` +
      `<br>` +
      `ルール・強さ：城フリー（本番と同じ強さの AlphaRed 同士で対戦します）` +
      `</p>` +
      `<p>${buttons}</p>` +
      changedWarning
    );
  }

  function renderLiveAreaHtml() {
    if (!state.run) {
      return `<p>まだ計測結果はありません。「計測開始」を押すと、ここに結果が表示されます。</p>`;
    }
    const run = state.run;
    const doneGames = completedGameCount(run);
    const totalGames = run.targetPairs * 2;
    const donePairs = run.pairs.length;

    let statusLine = "";
    if (state.running) {
      const slotLines = state.workerSlots
        .map((txt, idx) => `<li>計算枠${idx + 1}：${esc(txt)}</li>`)
        .join("");
      statusLine =
        `<p><b>計測中：完了 ${doneGames} / ${totalGames} 戦（集計済み ${donePairs} ペア / ${run.targetPairs} ペア）</b></p>` +
        `<ul>${slotLines}</ul>`;
    } else {
      statusLine = `<p><b>完了：${doneGames} / ${totalGames} 戦（集計済み ${donePairs} ペア / ${run.targetPairs} ペア）</b></p>`;
    }

    const overall = CORE.summarizePairs(run.pairs);
    const rows = [
      { label: "全体", summary: overall, bold: true },
    ].concat(
      run.opponents.map((o) => {
        const filtered = run.pairs.filter((p) => p.opponentId === o.id);
        return {
          label: `${opponentDisplayLabel(o.id)}（${(o.weight * 100).toFixed(1)}%）`,
          summary: CORE.summarizePairs(filtered),
          bold: false,
        };
      })
    );

    const tableRows = rows
      .map((r) => {
        const s = r.summary;
        const ci = s.interval
          ? `${formatPercent(s.interval[0])}〜${formatPercent(s.interval[1])}`
          : "−";
        const labelCell = r.bold ? `<b>${esc(r.label)}</b>` : esc(r.label);
        const bg = r.bold ? ` bgcolor="#EFEFD8"` : "";
        return (
          `<tr${bg}>` +
          `<td align="left">${labelCell}</td>` +
          `<td align="right">${s.games}</td>` +
          `<td align="right">${s.win}</td>` +
          `<td align="right">${s.loss}</td>` +
          `<td align="right">${s.tie}</td>` +
          `<td align="right">${s.cap}</td>` +
          `<td align="right">${formatPercent(s.winRate)}</td>` +
          `<td align="right">${formatPercent(s.mean)}</td>` +
          `<td align="center">${ci}</td>` +
          `</tr>`
        );
      })
      .join("\n");

    const csvDisabled = run.pairs.length === 0 ? " disabled" : "";

    return (
      statusLine +
      `<table border="1" cellpadding="4" cellspacing="0">` +
      `<tr bgcolor="Lightgray">` +
      `<th>対戦相手</th><th>対戦数</th><th>勝</th><th>負</th><th>分</th><th>打切</th><th>勝率</th><th>平均点</th><th>95%信頼区間</th>` +
      `</tr>` +
      tableRows +
      `</table>` +
      `<p><input type="button" id="btn-eval-csv" value="結果をCSVファイルで保存"${csvDisabled}></p>` +
      `<p><font color="Gray">` +
      `※先攻・後攻を入れ替えた2戦1組（ペア）が両方終わるごとに集計表へ反映されます。<br>` +
      `※平均点は 勝＝1点・負＝0点・分／打切（500ターン）＝0.5点 です。95%信頼区間は4戦（2ペア）以上で表示されます。` +
      `</font></p>`
    );
  }

  function renderLiveArea() {
    const el = document.getElementById("eval-live-area");
    if (!el) return;
    el.innerHTML = renderLiveAreaHtml();
    const csvBtn = document.getElementById("btn-eval-csv");
    if (csvBtn) {
      csvBtn.addEventListener("click", () => {
        if (!state.run || state.run.pairs.length === 0) return;
        const csv = CORE.resultsCsv(
          state.run.opponents,
          state.run.pairs,
          (id) => opponentDisplayLabel(id)
        );
        const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
        downloadFile(
          `party-evaluate-${stamp}.csv`,
          csv,
          "text/csv;charset=utf-8"
        );
      });
    }
  }

  function renderOpponentsBlock() {
    const disabled = state.running ? " disabled" : "";
    const modeNote = state.usingCustomOpponents
      ? `<p><font color="Navy"><b>カスタムの対戦相手リストを使用中です（${state.opponents.length}構築）。</b></font></p>`
      : `<p>標準の対戦相手リスト（${state.opponents.length}構築・出現比率つき）を使用中です。</p>`;

    const oppItems = state.opponents
      .map((o) => {
        const roster = o.sets
          .map((m) => `${speciesJpFromName(m.species)} Lv.${m.level}`)
          .join(" ／ ");
        const detailsRows = o.sets
          .map((m) => {
            const mvs = (m.moves || []).map(moveJpFromName).join("・") || "なし";
            return `<li>${esc(speciesJpFromName(m.species))} Lv.${m.level}（${esc(itemJpFromName(m.item))}）：${esc(mvs)}</li>`;
          })
          .join("");
        const warnLine =
          o.warnings && o.warnings.length > 0
            ? `<br><font color="DarkRed">※警告：${esc(o.warnings.map((w) => w.text).join(" / "))}</font>`
            : "";
        return (
          `<tr>` +
          `<td align="left"><b>${esc(opponentDisplayLabel(o.id))}</b></td>` +
          `<td align="right">${(o.weight * 100).toFixed(1)}%</td>` +
          `<td align="left">${esc(roster)}${warnLine}` +
          `<details><summary>技・持ち物を見る</summary><ul>${detailsRows}</ul></details>` +
          `</td>` +
          `</tr>`
        );
      })
      .join("\n");

    const resetBtn = state.usingCustomOpponents
      ? ` <input type="button" id="btn-opp-reset" value="標準の相手リストに戻す"${disabled}>`
      : "";

    return (
      `<h2 style="color:Goldenrod">４．対戦相手パーティ一覧</h2>` +
      modeNote +
      `<details>` +
      `<summary>対戦相手パーティの中身を見る（${state.opponents.length}構築）</summary>` +
      `<br>` +
      `<table border="1" cellpadding="4" cellspacing="0">` +
      `<tr bgcolor="Lightgray"><th>相手</th><th>出現率</th><th>パーティ構成</th></tr>` +
      oppItems +
      `</table>` +
      `</details>` +
      `<br>` +
      `<details>` +
      `<summary>対戦相手リストの変更（上級者向け）</summary>` +
      `<p>現在の対戦相手リストをファイルに保存し、中身を書き換えて読み込むことで、好きな相手パーティと出現率で計測できます。</p>` +
      `<p>` +
      `<input type="button" id="btn-opp-export" value="現在の相手リストを保存"${disabled}>` +
      resetBtn +
      `</p>` +
      `<p>相手リストファイル（.json）を読み込む：<input type="file" id="inp-opp-import" accept=".json"${disabled}></p>` +
      `</details>`
    );
  }

  function renderMainScreen(root) {
    setTitle("パーティ強さ計測（AlphaRed）");
    root.innerHTML =
      `<h1 style="color:Goldenrod">パーティ強さ計測（AlphaRed）</h1>` +
      `<p>【<a href="./">避難所（AlphaRedと対戦）へ戻る</a>】</p>` +
      `<p>自分のパーティを AlphaRed 同士の自動対戦で計測し、勝率と平均点（95%信頼区間）を調べます。</p>` +
      renderNoticeBanner() +
      (!state.ready
        ? `<p>計測プログラムを読み込んでいます...</p>`
        : `<hr>` +
          renderPartyBlock() +
          `<hr>` +
          renderSettingsBlock() +
          `<hr>` +
          `<h2 style="color:Goldenrod">３．計測結果</h2>` +
          `<div id="eval-live-area"></div>` +
          `<hr>` +
          renderOpponentsBlock());

    if (!state.ready) return;

    renderLiveArea();

    // Party edit click handlers
    root.querySelectorAll("[data-edit-slot]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        if (state.running) return;
        const idx = parseInt(el.dataset.editSlot, 10);
        if (!state.partyMons[idx]) return;
        state.editSlot = idx;
        state.monForm = formFromMon(state.partyMons[idx]);
        state.errorMsg = "";
        state.infoMsg = "";
        state.screen = "EVAL_PD_EDIT_MON";
        render();
      });
    });

    const savedBtn = document.getElementById("btn-eval-saved");
    if (savedBtn) {
      savedBtn.addEventListener("click", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.screen = "EVAL_PD_SAVED";
        render();
      });
    }
    const importBtn = document.getElementById("btn-eval-import-html");
    if (importBtn) {
      importBtn.addEventListener("click", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.importBusy = false;
        state.screen = "EVAL_PD_IMPORT_HTML";
        render();
      });
    }
    const rentalBtn = document.getElementById("btn-eval-rental");
    if (rentalBtn) {
      rentalBtn.addEventListener("click", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.screen = "EVAL_PD_RENTAL";
        render();
      });
    }
    const newBtn = document.getElementById("btn-eval-new");
    if (newBtn) {
      newBtn.addEventListener("click", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.newAppendMode = false;
        state.newDraftMons = [];
        state.monForm = defaultMonForm();
        state.screen = "EVAL_PD_NEW";
        render();
      });
    }
    const addMonBtn = document.getElementById("btn-eval-add-mon");
    if (addMonBtn) {
      addMonBtn.addEventListener("click", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.newAppendMode = true;
        state.newDraftMons = state.partyMons.slice();
        state.monForm = defaultMonForm();
        state.screen = "EVAL_PD_NEW";
        render();
      });
    }
    const bulkBtn = document.getElementById("btn-eval-bulk");
    if (bulkBtn) {
      bulkBtn.addEventListener("click", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.bulkRows = state.partyMons.map((m) => formFromMon(m));
        state.screen = "EVAL_PD_BULK";
        render();
      });
    }

    // Settings handlers
    const gamesInp = document.getElementById("inp-eval-games");
    if (gamesInp) {
      gamesInp.addEventListener("change", () => {
        state.gamesInput = gamesInp.value;
        render();
      });
      gamesInp.addEventListener("input", () => {
        state.gamesInput = gamesInp.value;
      });
    }
    const workersSel = document.getElementById("sel-eval-workers");
    if (workersSel) {
      workersSel.addEventListener("change", () => {
        const n = parseInt(workersSel.value, 10);
        if (Number.isInteger(n) && n >= 1 && n <= maxWorkers) {
          state.workerCount = n;
        }
      });
    }
    const startBtn = document.getElementById("btn-eval-start");
    if (startBtn) {
      startBtn.addEventListener("click", () => startNewEvaluation());
    }
    const resumeBtn = document.getElementById("btn-eval-resume");
    if (resumeBtn) {
      resumeBtn.addEventListener("click", () => resumeEvaluation(false));
    }
    const extendBtn = document.getElementById("btn-eval-extend");
    if (extendBtn) {
      extendBtn.addEventListener("click", () => resumeEvaluation(true));
    }
    const stopBtn = document.getElementById("btn-eval-stop");
    if (stopBtn) {
      stopBtn.addEventListener("click", () =>
        stopEvaluation("計測を中止しました。完了したペアの結果はそのまま残っています。")
      );
    }

    // Opponent distribution import/export
    const oppExportBtn = document.getElementById("btn-opp-export");
    if (oppExportBtn) {
      oppExportBtn.addEventListener("click", () => {
        const json = CORE.exportOpponentDistributionJson(state.opponents);
        downloadFile(
          "evaluate-opponents.json",
          json,
          "application/json;charset=utf-8"
        );
      });
    }
    const oppResetBtn = document.getElementById("btn-opp-reset");
    if (oppResetBtn) {
      oppResetBtn.addEventListener("click", () => {
        if (state.running) return;
        state.oppImportToken++;
        state.opponents = state.defaultOpponents.slice();
        state.usingCustomOpponents = false;
        state.errorMsg = "";
        state.infoMsg = "標準の対戦相手リストに戻しました。";
        render();
      });
    }
    const oppImportInp = document.getElementById("inp-opp-import");
    if (oppImportInp) {
      oppImportInp.addEventListener("change", async () => {
        const file = oppImportInp.files && oppImportInp.files[0];
        oppImportInp.value = "";
        if (!file || state.running) return;
        const myToken = ++state.oppImportToken;
        try {
          if (file.size > MAX_IMPORT_FILE_BYTES) {
            throw new Error("ファイルが大きすぎます（2MB以下にしてください）。");
          }
          const text = await file.text();
          if (myToken !== state.oppImportToken || state.running) return;
          const parsed = CORE.parseOpponentDistributionJson(text);
          const validated = await validateOpponentsList(parsed);
          if (myToken !== state.oppImportToken || state.running) return;
          state.opponents = validated;
          state.usingCustomOpponents = true;
          state.errorMsg = "";
          state.infoMsg = `対戦相手リスト「${file.name}」（${validated.length}構築）を読み込みました。`;
          render();
        } catch (err) {
          if (myToken !== state.oppImportToken || state.running) return;
          state.infoMsg = "";
          state.errorMsg = err && err.message ? err.message : String(err);
          render();
        }
      });
    }
  }

  // ---- Castle Sub-screens (identical look & feel to Refuge PDINPUT screens) ----
  function renderSavedPartyPicker(root) {
    setTitle("避難所の保存パーティから選ぶ");
    const saved = loadRefugeSavedParties();
    const listHtml =
      saved.length === 0
        ? `<p>避難所に保存されているパーティはまだありません。<br>「保存用ＨＴＭＬから再現」や「新規パーティ作成」をお使いください。</p>`
        : saved
            .map((mons, idx) => {
              const { line1, line2 } = formatPartySummaryLines(mons);
              return (
                `<tt><pre>　　<a href="#" data-pick-saved="${idx}">No.${idx + 1}</a> ${esc(line1)}\n` +
                `　　   　${esc(line2)}</pre></tt>`
              );
            })
            .join("\n");

    root.innerHTML =
      `<h1 style="color:Goldenrod">避難所の保存パーティから選ぶ</h1>` +
      `<p>計測したいパーティの番号をクリックしてください（避難所側の保存データは変更されません）。</p>` +
      listHtml +
      `<p><input type="button" id="btn-sub-back" value="戻る"></p>`;

    root.querySelectorAll("[data-pick-saved]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        const idx = parseInt(el.dataset.pickSaved, 10);
        const mons = saved[idx];
        if (!mons) return;
        state.partyMons = mons.map((m) => PD0.normalizeMon(m, VOCAB));
        state.partySourceLabel = `避難所 登録パーティ No.${idx + 1}`;
        state.errorMsg = "";
        state.infoMsg = `避難所の登録パーティ No.${idx + 1} を読み込みました。`;
        state.screen = "EVAL_MAIN";
        validateCurrentParty();
      });
    });
    document.getElementById("btn-sub-back").addEventListener("click", () => {
      state.screen = "EVAL_MAIN";
      render();
    });
  }

  function renderRentalPicker(root) {
    setTitle("レンタルパーティから選ぶ");
    const listHtml = DATA.rentals
      .map((r, idx) => {
        const { line1, line2 } = formatPartySummaryLines(r.mons);
        return (
          `${esc(r.title)}<br>` +
          `<tt><pre>　　<a href="#" data-pick-rental="${idx}">No.${idx + 1}</a> ${esc(line1)}\n` +
          `　　   　${esc(line2)}</pre></tt><br>`
        );
      })
      .join("");

    root.innerHTML =
      `<h1 style="color:Goldenrod">レンタルパーティから選ぶ</h1>` +
      `<p>計測したいレンタルパーティの番号をクリックしてください。</p>` +
      listHtml +
      `<p><input type="button" id="btn-sub-back" value="戻る"></p>`;

    root.querySelectorAll("[data-pick-rental]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        const idx = parseInt(el.dataset.pickRental, 10);
        const r = DATA.rentals[idx];
        if (!r) return;
        state.partyMons = r.mons.map((m) => PD0.normalizeMon(m, VOCAB));
        state.partySourceLabel = `レンタル No.${idx + 1}（${r.title}）`;
        state.errorMsg = "";
        state.infoMsg = `レンタルパーティ No.${idx + 1} を読み込みました。`;
        state.screen = "EVAL_MAIN";
        validateCurrentParty();
      });
    });
    document.getElementById("btn-sub-back").addEventListener("click", () => {
      state.screen = "EVAL_MAIN";
      render();
    });
  }

  function renderImportHtmlScreen(root) {
    setTitle("保存用ＨＴＭＬから再現");
    root.innerHTML =
      `<h1 style="color:Goldenrod">保存用ＨＴＭＬから再現</h1>` +
      renderNoticeBanner() +
      `<p>本館の「保存用ＨＴＭＬ表示」または wait2.cgi の画面を保存した HTML ファイルを選択してください。<br>` +
      `※EUC-JP / Shift_JIS / UTF-8 のいずれにも対応しています。</p>` +
      `<p><input type="file" id="inp-eval-html-file" accept=".html,.htm,.txt"${state.importBusy ? " disabled" : ""}></p>` +
      `<p><input type="button" id="btn-sub-back" value="戻る"></p>`;

    const fileInp = document.getElementById("inp-eval-html-file");
    fileInp.addEventListener("change", async () => {
      const file = fileInp.files && fileInp.files[0];
      if (!file) return;
      const token = ++state.importToken;
      state.importBusy = true;
      state.errorMsg = "";
      render();
      try {
        if (file.size > MAX_IMPORT_FILE_BYTES) {
          throw new Error(
            `${file.name}: ファイルが大きすぎます（2MB以下にしてください）。保存用ＨＴＭＬファイルを選択してください。`
          );
        }
        const buf = new Uint8Array(await file.arrayBuffer());
        if (token !== state.importToken || state.screen !== "EVAL_PD_IMPORT_HTML") return;
        const parties = PD0.extractSavedHtmlParties(buf, VOCAB);
        if (!parties || parties.length === 0) {
          throw new Error(
            `${file.name}: パーティデータが見つかりませんでした（保存用ＨＴＭＬまたは wait2.cgi のファイルを選択してください）。`
          );
        }
        state.importBusy = false;
        state.partyMons = parties[0].map((m) => PD0.normalizeMon(m, VOCAB));
        state.partySourceLabel = `保存用ＨＴＭＬ（${file.name}）`;
        state.errorMsg = "";
        state.infoMsg =
          parties.length > 1
            ? `${file.name} から先頭のパーティを読み込みました（全${parties.length}件中1件目）。`
            : `${file.name} からパーティを読み込みました。`;
        state.screen = "EVAL_MAIN";
        validateCurrentParty();
      } catch (err) {
        if (token !== state.importToken || state.screen !== "EVAL_PD_IMPORT_HTML") return;
        state.importBusy = false;
        state.errorMsg = err && err.message ? err.message : String(err);
        render();
      }
    });

    document.getElementById("btn-sub-back").addEventListener("click", () => {
      state.importToken++;
      state.importBusy = false;
      state.errorMsg = "";
      state.screen = "EVAL_MAIN";
      render();
    });
  }

  function renderEditMonScreen(root) {
    setTitle("ポケモンデータ変更");
    const m = state.partyMons[state.editSlot];
    if (!m) {
      state.screen = "EVAL_MAIN";
      render();
      return;
    }
    const sp = VOCAB.speciesById.get(m.speciesId);
    root.innerHTML =
      `<h1 style="color:Goldenrod">${state.editSlot + 1}匹目　${esc(sp ? sp.jp : m.speciesId)}の変更</h1>` +
      renderNoticeBanner() +
      `<form id="form-eval-edit-mon">` +
      renderMonInputFields(state.monForm) +
      `<center><input type="submit" value="ＯＫ">　　　　　　　　　　　　　　　　　　</center>` +
      `<input type="button" id="btn-sub-back" value="戻る">` +
      `</form>`;

    document.getElementById("form-eval-edit-mon").addEventListener("submit", (e) => {
      e.preventDefault();
      state.monForm = readMonInputFields(e.target);
      try {
        const updated = monFromForm(state.monForm);
        state.partyMons[state.editSlot] = updated;
        state.errorMsg = "";
        state.infoMsg = `${state.editSlot + 1}匹目を変更しました。`;
        state.screen = "EVAL_MAIN";
        validateCurrentParty();
      } catch (err) {
        state.errorMsg = err && err.message ? err.message : String(err);
        render();
      }
    });
    document.getElementById("btn-sub-back").addEventListener("click", () => {
      state.errorMsg = "";
      state.screen = "EVAL_MAIN";
      render();
    });
  }

  function renderNewMonScreen(root) {
    setTitle("ポケモンパーティ構築");
    const slotNo = state.newDraftMons.length + 1;
    root.innerHTML =
      `<h1 style="color:Goldenrod">ポケモンデータ入力（${slotNo}匹目）</h1>` +
      renderNoticeBanner() +
      `<form id="form-eval-new">` +
      renderMonInputFields(state.monForm) +
      `<center><input type="submit" value="ＯＫ">　　　　　　　　　　　　　　　　　　</center>` +
      `<input type="button" id="btn-sub-back" value="戻る">` +
      `</form>`;

    document.getElementById("form-eval-new").addEventListener("submit", (e) => {
      e.preventDefault();
      state.monForm = readMonInputFields(e.target);
      try {
        monFromForm(state.monForm);
        state.errorMsg = "";
        state.screen = "EVAL_PD_NEW_CHECK";
        render();
      } catch (err) {
        state.errorMsg = err && err.message ? err.message : String(err);
        render();
      }
    });
    document.getElementById("btn-sub-back").addEventListener("click", () => {
      state.errorMsg = "";
      state.newDraftMons = [];
      state.screen = "EVAL_MAIN";
      render();
    });
  }

  function renderNewMonCheckScreen(root) {
    setTitle("入力データの確認");
    let parsed;
    try {
      parsed = monFromForm(state.monForm);
    } catch (err) {
      state.errorMsg = err && err.message ? err.message : String(err);
      state.screen = "EVAL_PD_NEW";
      render();
      return;
    }
    const sp = VOCAB.speciesById.get(parsed.speciesId);
    const itemJp = parsed.itemId ? VOCAB.itemById.get(parsed.itemId).jp : "なし";
    const mvLines = [0, 1, 2, 3]
      .map((i) => {
        const mid = parsed.moves[i];
        const jp = mid
          ? PD0.padCastle(VOCAB.moveById.get(mid).jp, 14)
          : "　　　−　　　";
        const pp = mid ? `＋${parsed.ppups[i]}` : "　";
        return `　　技${i + 1}　${esc(jp)}　　　　　　　　${pp}`;
      })
      .join("\n");

    const canAddMore = state.newDraftMons.length + 1 < 6;
    root.innerHTML =
      `<h1 style="color:Goldenrod">入力データの確認</h1>` +
      renderNoticeBanner() +
      `<tt><pre>ＬＶ ${parsed.level}　種族 ${esc(PD0.padCastle(sp.jp, 10))}　　　　　　ポイントアップ\n` +
      `${mvLines}\n` +
      `アイテム ${esc(PD0.padCastle(itemJp, 16))}　努力値 ${parsed.dos.join(",")}　個体値 ${esc(parsed.ko)}</pre></tt>` +
      `<center>` +
      (canAddMore ? `<input type="button" id="btn-eval-next-mon" value="決定">　` : "") +
      `<input type="button" id="btn-eval-finish-party" value="完了">　　　　　　　　　　　　　　　　　</center>` +
      `<br><hr>` +
      `<form id="form-eval-recheck">` +
      renderMonInputFields(state.monForm) +
      `<center><input type="submit" value="ＯＫ">　　　　　　　　　　　　　　　　　　</center>` +
      `</form>`;

    const commitCurrent = (finish) => {
      const form = document.getElementById("form-eval-recheck");
      let latest = parsed;
      if (form) {
        state.monForm = readMonInputFields(form);
        try {
          latest = monFromForm(state.monForm);
        } catch (err) {
          state.errorMsg = err && err.message ? err.message : String(err);
          state.screen = "EVAL_PD_NEW";
          render();
          return;
        }
      }
      const nextList = state.newDraftMons.concat([latest]);
      if (!finish && nextList.length < 6) {
        state.newDraftMons = nextList;
        state.monForm = defaultMonForm();
        state.errorMsg = "";
        state.screen = "EVAL_PD_NEW";
        render();
        return;
      }
      state.partyMons = nextList;
      state.partySourceLabel = state.newAppendMode ? state.partySourceLabel || "手入力" : "新規作成";
      state.newDraftMons = [];
      state.errorMsg = "";
      state.infoMsg = `パーティ（${nextList.length}匹）を設定しました。`;
      state.screen = "EVAL_MAIN";
      validateCurrentParty();
    };

    const nextBtn = document.getElementById("btn-eval-next-mon");
    if (nextBtn) nextBtn.addEventListener("click", () => commitCurrent(false));
    document.getElementById("btn-eval-finish-party").addEventListener("click", () => commitCurrent(true));
    document.getElementById("form-eval-recheck").addEventListener("submit", (e) => {
      e.preventDefault();
      state.monForm = readMonInputFields(e.target);
      try {
        monFromForm(state.monForm);
        state.errorMsg = "";
        render();
      } catch (err) {
        state.errorMsg = err && err.message ? err.message : String(err);
        state.screen = "EVAL_PD_NEW";
        render();
      }
    });
  }

  function renderBulkScreen(root) {
    setTitle("ポケモンパーティ一括変更");
    const rowsHtml = state.bulkRows
      .map(
        (r, i) =>
          `<tr align="left" bgcolor="Lightslategray">` +
          `<td align="right"><input type="text" name="LV${i}" size="3" maxlength="3" value="${esc(r.lv)}"></td>` +
          `<td bgcolor="Gray"><input type="text" name="SYU${i}" size="10" maxlength="14" value="${esc(r.syu)}"></td>` +
          [0, 1, 2, 3]
            .map(
              (m) =>
                `<td align="center"><input type="text" name="WAZA${i}_${m}" size="14" maxlength="16" value="${esc(r.waza[m])}"></td>`
            )
            .join("") +
          `<td align="center"><input type="text" name="ITEM${i}" size="14" maxlength="16" value="${esc(r.item)}"></td>` +
          `<td><input type="text" name="KO${i}" size="4" maxlength="4" value="${esc(r.ko)}"></td>` +
          `</tr>`
      )
      .join("\n");

    root.innerHTML =
      `<h1 style="color:Goldenrod">パーティの一括変更</h1>` +
      renderNoticeBanner() +
      `<form id="form-eval-bulk">` +
      `<table>` +
      `<tr align="center" bgcolor="Gray"><td>LV </td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　アイテム　　</td><td> − </td></tr>` +
      rowsHtml +
      `</table><p>` +
      (state.bulkRows.length < 6 ? `<input type="button" id="btn-bulk-add" value="追加"> ` : "") +
      `<input type="button" id="btn-bulk-apply" value="変更を反映"> ` +
      `<input type="button" id="btn-sub-back" value="戻る">` +
      `</p>` +
      `</form>`;

    const syncRows = () => {
      const form = document.getElementById("form-eval-bulk");
      state.bulkRows = state.bulkRows.map((old, i) => ({
        ...old,
        lv: form.elements[`LV${i}`].value.trim(),
        syu: form.elements[`SYU${i}`].value.trim(),
        waza: [0, 1, 2, 3].map((m) => form.elements[`WAZA${i}_${m}`].value.trim()),
        item: form.elements[`ITEM${i}`].value.trim(),
        ko: form.elements[`KO${i}`].value.trim(),
      }));
    };

    const addBtn = document.getElementById("btn-bulk-add");
    if (addBtn) {
      addBtn.addEventListener("click", () => {
        syncRows();
        state.bulkRows.push(defaultMonForm());
        render();
      });
    }
    document.getElementById("btn-bulk-apply").addEventListener("click", () => {
      syncRows();
      try {
        const parsed = [];
        for (let i = 0; i < state.bulkRows.length; i++) {
          const r = state.bulkRows[i];
          if (!r.syu && r.waza.every((w) => !w)) continue;
          parsed.push(monFromForm(r));
        }
        if (parsed.length === 0) {
          throw new Error("ポケモンを1匹以上入力してください。");
        }
        state.partyMons = parsed;
        state.errorMsg = "";
        state.infoMsg = "パーティを変更しました。";
        state.screen = "EVAL_MAIN";
        validateCurrentParty();
      } catch (err) {
        state.errorMsg = err && err.message ? err.message : String(err);
        render();
      }
    });
    document.getElementById("btn-sub-back").addEventListener("click", () => {
      state.errorMsg = "";
      state.screen = "EVAL_MAIN";
      render();
    });
  }

  function render() {
    const root = document.getElementById("castle-root");
    if (!root) return;

    if (state.bootError) {
      setTitle("パーティ強さ計測（エラー）");
      const urlBlock = state.bootRemedyUrl
        ? `<p><a href="${esc(state.bootRemedyUrl)}">${esc(state.bootRemedyUrl)}</a></p>`
        : "";
      root.innerHTML =
        `<font color="Goldenrod" size="+3">パーティ強さ計測（AlphaRed）</font><br><br>` +
        `<p><font color="red"><b>ERROR! ${esc(state.bootError)}</b></font></p>` +
        urlBlock +
        `<p><input type="button" id="btn-eval-reload" value="再読み込み"> ` +
        `<a href="./">避難所へ戻る</a></p>`;
      const reloadBtn = document.getElementById("btn-eval-reload");
      if (reloadBtn) reloadBtn.addEventListener("click", () => location.reload());
      return;
    }

    if (state.screen === "EVAL_PD_SAVED") return renderSavedPartyPicker(root);
    if (state.screen === "EVAL_PD_RENTAL") return renderRentalPicker(root);
    if (state.screen === "EVAL_PD_IMPORT_HTML") return renderImportHtmlScreen(root);
    if (state.screen === "EVAL_PD_EDIT_MON") return renderEditMonScreen(root);
    if (state.screen === "EVAL_PD_NEW") return renderNewMonScreen(root);
    if (state.screen === "EVAL_PD_NEW_CHECK") return renderNewMonCheckScreen(root);
    if (state.screen === "EVAL_PD_BULK") return renderBulkScreen(root);
    renderMainScreen(root);
  }

  async function boot() {
    window.__REFUGE_BOOTED__ = true;
    const env = checkBrowserEnvironment();
    if (!env.ok) {
      state.bootError = env.error;
      state.bootRemedyUrl = env.remedyUrl || "";
      render();
      return;
    }
    render();
    try {
      const w = await ensureControlWorker();
      const rawDef = await w.request("defaultOpponents", {});
      const parsed = CORE.parseOpponentDistributionJson(JSON.stringify(rawDef));
      const validated = await validateOpponentsList(parsed);
      state.defaultLabelIndex = new Map();
      validated.forEach((o, i) => state.defaultLabelIndex.set(o.id, i + 1));
      state.defaultOpponents = validated;
      state.opponents = validated.slice();
      state.usingCustomOpponents = false;
      state.ready = true;
      render();
    } catch (err) {
      enterFatal(err);
    }
  }

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("beforeunload", () => {
      stopWorkersOnly();
      if (state.controlWorker) state.controlWorker.terminate();
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      void boot();
    });
  } else {
    void boot();
  }
})();
