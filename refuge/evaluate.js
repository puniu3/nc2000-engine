// Party strength evaluation, raw battle log dump, and position analysis workbench
// for ?evaluate (AlphaRed / Gen 2 Castle Free).
// Shares data.js, pd0.js, evaluate-core.js, evaluate-analysis.js, and refuge-wasm
// with Refuge without modifying Refuge's / experience or mutating saved parties.
(function () {
  if (typeof window !== "undefined" && !window.__REFUGE_EVALUATE_MODE__) {
    return;
  }
  window.__REFUGE_APP_LOADED__ = true;

  const DATA = window.REFUGE_DATA;
  const PD0 = window.RefugePd0;
  const CORE = window.EvaluateCore;
  const ANALYSIS = window.EvaluateAnalysis;
  if (!DATA || !PD0 || !CORE || !ANALYSIS) {
    if (typeof window.__REFUGE_FAIL_BOOT__ === "function") {
      window.__REFUGE_FAIL_BOOT__("LOAD");
    }
    return;
  }

  // Dynamically load scoped CSS only in ?evaluate mode so Refuge (/) stays untouched.
  if (
    typeof document !== "undefined" &&
    document.head &&
    typeof document.createElement === "function" &&
    !document.getElementById("eval-workbench-css")
  ) {
    const link = document.createElement("link");
    link.id = "eval-workbench-css";
    link.rel = "stylesheet";
    link.href = "./evaluate.css";
    document.head.appendChild(link);
  }

  const VOCAB = PD0.buildVocab(DATA);
  const STORAGE_PARTIES_KEY = "nc2000_refuge_parties_v1";
  const EXPECTED_SCHEMA_VERSION = 5;
  const TURN_LIMIT = 500;
  const MAX_IMPORT_FILE_BYTES = 2 * 1024 * 1024;
  const MAX_DUMP_IMPORT_BYTES = 50 * 1024 * 1024;
  const PUBLIC_URL = "https://puniu3.github.io/nc2000-engine/?evaluate";

  const BUDGET_PRESETS = {
    prod: { label: "本番フル（Adaptive 243k / 選出 720k）", battleIters: 0, previewIters: 0 },
    mid: { label: "高速検証（27k / 選出 72k）", battleIters: 27000, previewIters: 72000 },
    fast: { label: "超高速テスト（3k / 選出 12k）", battleIters: 3000, previewIters: 12000 },
    custom: { label: "カスタム指定", battleIters: 27000, previewIters: 72000 },
  };

  const STATUS_JA = {
    "": "",
    slp: "眠",
    par: "麻",
    brn: "火",
    psn: "毒",
    tox: "猛毒",
    frz: "氷",
    fnt: "瀕死",
  };

  const COND_JA = {
    spikes: "まきびし",
    reflect: "リフレクター",
    lightscreen: "ひかりのかべ",
    safeguard: "しんぴのまもり",
    mist: "しろいきり",
    raindance: "あめ",
    sunnyday: "はれ",
    sandstorm: "すなあらし",
    substitute: "みがわり",
    confusion: "こんらん",
    leechseed: "やどりぎ",
    curse: "のろい",
    attract: "メロメロ",
    nightmare: "あくむ",
    destinybond: "みちづれ",
    perishsong: "ほろびのうた",
    encore: "アンコール",
    disable: "かなしばり",
    focusenergy: "きあいだめ",
    meanlook: "くろいまなざし",
    spiderweb: "クモのす",
    trapped: "交代不可",
    protect: "まもる",
    foresight: "みやぶる",
  };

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

  function formatPercent(v, digits) {
    const d = digits === undefined ? 1 : digits;
    return v === null || v === undefined || !Number.isFinite(v)
      ? "−"
      : `${(v * 100).toFixed(d)}%`;
  }

  function formatSignedPct(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "−";
    const pct = (v * 100).toFixed(1);
    return v >= 0 ? `+${pct}pt` : `${pct}pt`;
  }

  function formatNum(v, digits) {
    const d = digits === undefined ? 1 : digits;
    return v === null || v === undefined || !Number.isFinite(v) ? "−" : v.toFixed(d);
  }

  function outcomeJa(oc) {
    return oc === "win" ? "勝" : oc === "loss" ? "負" : oc === "cap" ? "打切" : "分";
  }

  function outcomeTagHtml(oc) {
    const cls =
      oc === "win"
        ? "eval-tag-win"
        : oc === "loss"
        ? "eval-tag-loss"
        : oc === "cap"
        ? "eval-tag-cap"
        : "eval-tag-tie";
    return `<span class="eval-tag ${cls}">${outcomeJa(oc)}</span>`;
  }

  function toId(raw) {
    return String(raw === undefined || raw === null ? "" : raw)
      .toLowerCase()
      .replace(/[^a-z0-9]/g, "");
  }

  function speciesJpFromName(raw) {
    if (!raw) return "−";
    const id = toId(raw);
    const sp = VOCAB.speciesById.get(id);
    return sp ? sp.jp : raw;
  }

  function moveJpFromName(raw) {
    if (!raw) return "−";
    const id = toId(raw);
    if (id.startsWith("hiddenpower") && id !== "hiddenpower") {
      const base = VOCAB.moveById.get("hiddenpower");
      const suffix = id.slice("hiddenpower".length);
      return `${base ? base.jp : "めざめるパワー"}(${suffix})`;
    }
    const mv = VOCAB.moveById.get(id);
    return mv ? mv.jp : raw;
  }

  function itemJpFromName(raw) {
    if (!raw) return "なし";
    const id = toId(raw);
    const it = VOCAB.itemById.get(id);
    return it ? it.jp : raw;
  }

  function condJp(raw) {
    const id = toId(raw);
    return COND_JA[id] || raw;
  }

  function formatActionJp(actionOrInput, sideParty) {
    if (!actionOrInput) return "−";
    if (typeof actionOrInput === "object") {
      if (actionOrInput.kind === "move") {
        return moveJpFromName(actionOrInput.move || actionOrInput.input);
      }
      if (actionOrInput.kind === "switch") {
        const sp = actionOrInput.species
          ? speciesJpFromName(actionOrInput.species)
          : `控え#${actionOrInput.pos}`;
        return `交代→${sp}`;
      }
      if (actionOrInput.kind === "team") {
        const slots = Array.isArray(actionOrInput.slots)
          ? actionOrInput.slots.filter((x) => x > 0)
          : [];
        return `選出 [${slots.join(",")}]`;
      }
      if (actionOrInput.kind === "pass") return "パス";
      return String(actionOrInput.input || "−");
    }
    const s = String(actionOrInput).trim();
    if (s.startsWith("move ")) {
      return moveJpFromName(s.slice(5));
    }
    if (s.startsWith("switch ")) {
      const pos = parseInt(s.slice(7), 10);
      if (Array.isArray(sideParty) && sideParty[pos - 1]) {
        return `交代→${sideParty[pos - 1].speciesJp || speciesJpFromName(sideParty[pos - 1].species)}`;
      }
      return `交代→#${pos}`;
    }
    if (s.startsWith("team ")) {
      return `選出 ${s.slice(5)}`;
    }
    if (s === "pass") return "パス";
    return s;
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

  async function copyText(text) {
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) {}
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (_) {
      return false;
    }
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

  function jsMonFromPokemonSet(set, ppupsRow) {
    const spId = toId(set.species);
    const itemId = set.item ? toId(set.item) : "";
    const ivs = set.ivs || {};
    const dvHex = (v) => {
      const n = typeof v === "number" ? Math.max(0, Math.min(15, Math.floor(v / 2))) : 15;
      return n.toString(16).toUpperCase();
    };
    const ko = `${dvHex(ivs.atk)}${dvHex(ivs.def)}${dvHex(ivs.spe)}${dvHex(ivs.spa)}`;
    const evs = set.evs || {};
    const evToDo = (v) => {
      if (typeof v !== "number") return 63;
      return Math.max(0, Math.min(63, Math.floor(v / 4)));
    };
    const dos = [evToDo(evs.hp), evToDo(evs.atk), evToDo(evs.def), evToDo(evs.spe), evToDo(evs.spa)];
    const moves = [0, 1, 2, 3].map((i) => {
      const raw = Array.isArray(set.moves) ? set.moves[i] : "";
      if (!raw) return "";
      const id = toId(raw);
      return id.startsWith("hiddenpower") ? "hiddenpower" : id;
    });
    const ppups = [0, 1, 2, 3].map((i) =>
      Array.isArray(ppupsRow) && typeof ppupsRow[i] === "number" ? ppupsRow[i] : 3
    );
    return PD0.normalizeMon(
      {
        speciesId: spId,
        level: set.level || 55,
        itemId,
        moves,
        ppups,
        ko,
        dos,
      },
      VOCAB
    );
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
      return "ブラウザのメモリが不足しました。他のタブを閉じて、ページを再読み込みしてください。";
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
  const autoWorkerCount = CORE.defaultWorkerCount(hc);
  const maxWorkers = CORE.maxWorkerCount(hc);

  const state = {
    screen: "EVAL_MAIN",
    activeTab: "main", // "main" | "analytics" | "logs" | "opponents"
    ready: false,
    bootError: "",
    bootRemedyUrl: "",
    errorMsg: "",
    infoMsg: "",

    controlWorker: null,
    warmupInfo: null,

    // User party
    partyMons: [],
    partyPreservedSets: [], // parallel to partyMons: exact PokemonSet for unedited PS/JSON-imported slots
    partySourceLabel: "",
    partyValidation: null, // { ok, fatalError, sets, ppups, relaxed, warnings }
    validatingParty: false,
    validationSeq: 0,

    // Opponent distribution
    defaultOpponents: [],
    opponents: [],
    usingCustomOpponents: false,
    defaultLabelIndex: new Map(),
    oppImportToken: 0,
    dumpImportToken: 0,

    // Power-user evaluation settings
    gamesInput: "32",
    workerCount: autoWorkerCount,
    seedInput: "",
    budgetPreset: "prod",
    customBattleIters: "27000",
    customPreviewIters: "72000",

    // Active / latest run + in-tab session history
    running: false,
    runToken: 0,
    activeWorkers: [],
    workerSlots: [],
    run: null,
    runHistory: [],
    exportBusy: false,

    // Analytics tab filters
    analyticsOpponentId: "",
    analyticsSide: "all", // "all" | "0" | "1"

    // Logs & Position Analysis tab state
    logFilterOpponentId: "",
    logFilterSide: "all",
    logFilterOutcome: "all",
    selectedGameIndex: null, // number (in state.run) or "kifu" for standalone pasted kifu
    standaloneKifuInput: "",
    gameViewMode: "castle", // "castle" | "raw" | "replay"
    castleHtmlCache: new Map(), // `${runSeed}:${gameIndex}` -> html
    castleHtmlLoading: false,
    replayData: null, // output of eval_replay_scenes
    replayLoading: false,
    replayKey: "",
    loadedReplaySpec: null, // exact spec bound to the currently displayed replayData
    selectedRound: 0,

    // Position analyzer state (EvalAnalyzer)
    analyzeWorker: null,
    analyzeToken: 0,
    analyzing: false,
    analyzeProgress: "",
    analyzeSide: 0,
    analyzeOpenInfo: false,
    analyzeBudget: "30000",
    analyzeReport: null,
    analyzeError: "",

    // Sub-screen editing state
    editSlot: 0,
    monForm: defaultMonForm(),
    newDraftMons: [],
    newAppendMode: false,
    bulkRows: [],
    pasteTextValue: "",
    importBusy: false,
    importToken: 0,
  };

  function opponentDisplayLabel(id) {
    if (!state.usingCustomOpponents && state.defaultLabelIndex.has(id)) {
      return `相手${state.defaultLabelIndex.get(id)}`;
    }
    return id;
  }

  function parseBudgets() {
    const preset = BUDGET_PRESETS[state.budgetPreset] || BUDGET_PRESETS.prod;
    if (state.budgetPreset !== "custom") {
      return {
        preset: state.budgetPreset,
        battleIters: preset.battleIters,
        previewIters: preset.previewIters,
        adaptive: preset.battleIters === 0,
        turnLimit: TURN_LIMIT,
      };
    }
    const bStr = PD0.foldFullwidth(state.customBattleIters).trim();
    const pStr = PD0.foldFullwidth(state.customPreviewIters).trim();
    if (!/^\d+$/.test(bStr) || !/^\d+$/.test(pStr)) return null;
    const b = parseInt(bStr, 10);
    const p = parseInt(pStr, 10);
    if (!Number.isSafeInteger(b) || b < 200 || b > 300000) return null;
    if (!Number.isSafeInteger(p) || p < 200 || p > 720000) return null;
    return {
      preset: "custom",
      battleIters: b,
      previewIters: p,
      adaptive: false,
      turnLimit: TURN_LIMIT,
    };
  }

  function buildConfigKeyWithBudgets(budgets) {
    if (!budgets || !state.partyValidation || !state.partyValidation.ok || state.opponents.length === 0) {
      return null;
    }
    return JSON.stringify({
      budgets: {
        battleIters: budgets.battleIters || 0,
        previewIters: budgets.previewIters || 0,
        turnLimit: budgets.turnLimit || TURN_LIMIT,
      },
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

  function buildConfigKey() {
    return buildConfigKeyWithBudgets(parseBudgets());
  }

  function parseGameCount() {
    const clean = PD0.foldFullwidth(state.gamesInput).trim();
    if (!/^\d+$/.test(clean)) return null;
    const n = parseInt(clean, 10);
    if (!Number.isSafeInteger(n) || n < 1 || n > 10000) return null;
    return n;
  }

  function parseOptionalSeed() {
    const clean = PD0.foldFullwidth(state.seedInput).trim();
    if (!clean) return { ok: true, seed: null };
    if (!/^\d+$/.test(clean)) return { ok: false, seed: null };
    const n = Number(clean);
    if (!Number.isSafeInteger(n) || n < 0 || n > 4294967295) {
      return { ok: false, seed: null };
    }
    return { ok: true, seed: n >>> 0 };
  }

  function completedGameCount(run) {
    return run ? run.games.length : 0;
  }

  function budgetSummaryText(b) {
    if (!b || b.battleIters === 0) {
      return "本番フル（Adaptive 243k / 選出 720k）";
    }
    return `固定予算（対戦 ${b.battleIters.toLocaleString()} / 選出 ${b.previewIters.toLocaleString()}）`;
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
      const hasPreserved =
        Array.isArray(state.partyPreservedSets) &&
        state.partyPreservedSets.length === state.partyMons.length &&
        state.partyPreservedSets.some(Boolean);
      let res;
      if (hasPreserved) {
        const mergedSets = [];
        const mergedPpups = [];
        for (let i = 0; i < state.partyMons.length; i++) {
          const preserved = state.partyPreservedSets[i];
          if (preserved) {
            mergedSets.push(preserved);
            mergedPpups.push((state.partyMons[i].ppups || [3, 3, 3, 3]).slice());
          } else {
            const single = await w.request("validateTeam", {
              format: "js_mons",
              data: [state.partyMons[i]],
            });
            if (seq !== state.validationSeq) return;
            if (!single || !single.ok || !Array.isArray(single.sets) || !single.sets[0]) {
              state.partyValidation = {
                ok: false,
                fatalError: (single && single.fatalError) || `${i + 1}匹目の検証に失敗しました。`,
              };
              state.validatingParty = false;
              render();
              return;
            }
            mergedSets.push(single.sets[0]);
            mergedPpups.push(
              (single.ppups && single.ppups[0]) || (state.partyMons[i].ppups || [3, 3, 3, 3]).slice()
            );
          }
        }
        res = await w.request("validateTeam", {
          format: "sets",
          data: mergedSets,
        });
        if (seq !== state.validationSeq) return;
        if (res && res.ok) {
          res = { ...res, ppups: mergedPpups };
        }
      } else {
        res = await w.request("validateTeam", {
          format: "js_mons",
          data: state.partyMons,
        });
      }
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

  function stopAnalyzeWorker() {
    state.analyzeToken++;
    if (state.analyzeWorker) {
      state.analyzeWorker.terminate();
      state.analyzeWorker = null;
    }
    state.analyzing = false;
    state.analyzeProgress = "";
  }

  function enterFatal(err) {
    stopWorkersOnly();
    stopAnalyzeWorker();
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

  function recordRunInHistory(run) {
    state.runHistory = [run].concat(
      state.runHistory.filter((r) => r.id !== run.id)
    );
  }

  function launchEvaluation(run) {
    if (state.running) return;
    state.oppImportToken++;
    state.dumpImportToken++;
    state.errorMsg = "";
    state.infoMsg = "";
    state.run = run;
    recordRunInHistory(run);
    state.running = true;
    const token = ++state.runToken;

    const queue = [];
    const oppById = new Map(run.opponents.map((o) => [o.id, o]));
    for (let gameIdx = 0; gameIdx < run.targetGames; gameIdx++) {
      if (run.gameMap.has(gameIdx)) continue;
      const sched = CORE.gameSchedule(run.seed, gameIdx, run.opponents);
      const opp = oppById.get(sched.opponentId);
      if (!opp) {
        state.running = false;
        state.errorMsg = `対戦相手「${sched.opponentId}」が見つかりません。`;
        render();
        return;
      }
      queue.push({
        gameIndex: gameIdx,
        playerSide: sched.playerSide,
        opponentId: opp.id,
        opponent: opp,
        battleSeed: sched.battleSeed,
        agentSeeds: sched.agentSeeds,
      });
    }

    if (queue.length === 0) {
      state.running = false;
      state.infoMsg = "指定された対戦数の計測はすべて完了しています。";
      render();
      return;
    }

    const desiredWorkers = Math.max(1, Math.min(maxWorkers, state.workerCount || autoWorkerCount));
    const numWorkers = Math.min(desiredWorkers, queue.length);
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
        state.infoMsg = `計測が完了しました（全 ${completedGameCount(run)} 戦）。ログダンプ・選出/技解析・局面解析が利用できます。`;
        render();
      }
    };

    const runSlotLoop = async (slotIdx) => {
      const client = new EvalWorkerClient((prog) => {
        if (token !== state.runToken) return;
        const gameNo = prog.gameIndex + 1;
        const phaseText =
          prog.isPreview || prog.turn === 0
            ? "選出中"
            : `T${prog.turn} (${(prog.iterations || 0).toLocaleString()}/${(prog.target || 0).toLocaleString()})`;
        state.workerSlots[slotIdx] = `第${gameNo}戦（${opponentDisplayLabel(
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
          const gameNo = job.gameIndex + 1;
          state.workerSlots[slotIdx] = `第${gameNo}戦（${opponentDisplayLabel(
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
            gameIndex: job.gameIndex,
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
            turnLimit: run.budgets.turnLimit || TURN_LIMIT,
            battleIters: run.budgets.battleIters || 0,
            previewIters: run.budgets.previewIters || 0,
          });
          if (token !== state.runToken || aborted) return;

          if (!run.gameMap.has(result.gameIndex)) {
            const gameRecord = {
              gameIndex: result.gameIndex,
              playerSide: result.playerSide,
              opponentId: result.opponentId,
              battleSeed: result.battleSeed !== undefined ? result.battleSeed : job.battleSeed,
              agent0Seed: result.agent0Seed !== undefined ? result.agent0Seed : agent0Seed,
              agent1Seed: result.agent1Seed !== undefined ? result.agent1Seed : agent1Seed,
              seedStr: result.seedStr || null,
              outcome: result.outcome,
              turns: result.turns,
              selections: result.selections || null,
              winRateTrace: Array.isArray(result.winRateTrace) ? result.winRateTrace : [],
              rounds: Array.isArray(result.rounds) ? result.rounds : [],
              kifu: result.kifu || null,
              log: Array.isArray(result.log) ? result.log : [],
            };
            run.gameMap.set(result.gameIndex, gameRecord);
            run.games.push(gameRecord);
            run.games.sort((a, b) => a.gameIndex - b.gameIndex);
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
      state.errorMsg = "対戦数は 1〜10000 の整数で入力してください。";
      render();
      return;
    }
    const seedParsed = parseOptionalSeed();
    if (!seedParsed.ok) {
      state.errorMsg = "シードは 0〜4294967295 の整数で入力してください（空欄で自動生成）。";
      render();
      return;
    }
    const budgets = parseBudgets();
    if (!budgets) {
      state.errorMsg =
        "カスタム思考予算は 対戦 200〜300000・選出 200〜720000 の整数で入力してください。";
      render();
      return;
    }
    const configKey = buildConfigKeyWithBudgets(budgets);
    if (!configKey) {
      state.errorMsg = "計測できるパーティと対戦相手を設定してください。";
      render();
      return;
    }
    const seed = seedParsed.seed !== null ? seedParsed.seed : CORE.randomSeed32();
    const run = {
      id: `${Date.now().toString(36)}-${seed.toString(16)}`,
      createdAt: new Date().toISOString(),
      seed,
      configKey,
      budgets,
      targetGames: count,
      playerSourceLabel: state.partySourceLabel || "手入力",
      opponents: state.opponents.map((o) => ({ ...o })),
      player: {
        sets: state.partyValidation.sets,
        ppups: state.partyValidation.ppups,
        relaxed: state.partyValidation.relaxed,
      },
      gameMap: new Map(),
      games: [],
    };
    state.selectedGameIndex = null;
    state.replayData = null;
    state.analyzeReport = null;
    launchEvaluation(run);
  }

  function resumeEvaluation(addMore) {
    if (state.running || !state.run) return;
    const configKey = buildConfigKey();
    if (!configKey || configKey !== state.run.configKey) {
      state.errorMsg = "パーティ・対戦相手・思考予算が変更されたため、続きからは再開できません。";
      render();
      return;
    }
    if (addMore) {
      const count = parseGameCount();
      if (count === null) {
        state.errorMsg = "追加する対戦数は 1〜10000 の整数で入力してください。";
        render();
        return;
      }
      state.run.targetGames =
        Math.max(state.run.targetGames, state.run.games.length) + count;
    }
    launchEvaluation(state.run);
  }

  // ---- Replay & Position Analysis Helpers ----
  function buildReplaySpecForGame(run, game) {
    if (!run || !game) return null;
    const opp = run.opponents.find((o) => o.id === game.opponentId);
    const p1IsPlayer = game.playerSide === 0;
    const oppLabel = opponentDisplayLabel(game.opponentId);
    const p1Name = p1IsPlayer ? "自分(1P)" : `${oppLabel}(1P)`;
    const p2Name = p1IsPlayer ? `${oppLabel}(2P)` : "自分(2P)";
    if (game.rounds && game.rounds.length > 0 && opp && run.player) {
      return {
        p1Sets: p1IsPlayer ? run.player.sets : opp.sets,
        p1Ppups: p1IsPlayer ? run.player.ppups || [] : [],
        p1Relaxed: p1IsPlayer ? Boolean(run.player.relaxed) : Boolean(opp.relaxed),
        p2Sets: p1IsPlayer ? opp.sets : run.player.sets,
        p2Ppups: p1IsPlayer ? [] : run.player.ppups || [],
        p2Relaxed: p1IsPlayer ? Boolean(opp.relaxed) : Boolean(run.player.relaxed),
        battleSeed: game.battleSeed,
        seedStr: game.seedStr || undefined,
        rounds: game.rounds,
        playerSide: game.playerSide,
        p1Name,
        p2Name,
      };
    }
    if (game.kifu) {
      return {
        kifu: game.kifu,
        playerSide: game.playerSide,
        p1Name,
        p2Name,
      };
    }
    return null;
  }

  function currentSelectedGame() {
    if (!state.run || typeof state.selectedGameIndex !== "number") return null;
    return state.run.gameMap.get(state.selectedGameIndex) || null;
  }

  async function ensureCastleHtmlForGame(run, game) {
    if (!run || !game || !Array.isArray(game.log) || game.log.length === 0) {
      render();
      return;
    }
    const key = `${run.id}:${game.gameIndex}`;
    if (state.castleHtmlCache.has(key)) {
      render();
      return;
    }
    state.castleHtmlLoading = true;
    render();
    try {
      const w = await ensureControlWorker();
      const oppLabel = opponentDisplayLabel(game.opponentId);
      const p1Name = game.playerSide === 0 ? "自分(1P)" : `${oppLabel}(1P)`;
      const p2Name = game.playerSide === 1 ? "自分(2P)" : `${oppLabel}(2P)`;
      const res = await w.request("renderLogHtml", {
        log: game.log,
        p1Name,
        p2Name,
      });
      state.castleHtmlCache.set(key, res.html || "");
    } catch (err) {
      state.errorMsg = formatWorkerError(err);
    } finally {
      state.castleHtmlLoading = false;
      render();
    }
  }

  async function loadReplayScenesForCurrent(targetRound) {
    stopAnalyzeWorker();
    let spec = null;
    let key = "";
    if (state.selectedGameIndex === "kifu") {
      const code = ANALYSIS.extractKifuCode(state.standaloneKifuInput);
      if (!code) {
        state.errorMsg = "有効な棋譜コード（NC2-...）を入力してください。";
        render();
        return;
      }
      spec = { kifu: code };
      key = `kifu:${code}`;
    } else {
      const g = currentSelectedGame();
      if (!g || !state.run) return;
      spec = buildReplaySpecForGame(state.run, g);
      if (!spec) {
        state.errorMsg = "この試合データにはリプレイ情報（rounds または棋譜コード）が含まれていません。";
        render();
        return;
      }
      key = `${state.run.id}:${g.gameIndex}`;
    }

    if (state.replayKey === key && state.replayData) {
      if (typeof targetRound === "number") {
        const maxR = Math.max(0, state.replayData.scenes.length - 1);
        state.selectedRound = Math.max(0, Math.min(maxR, targetRound));
        state.analyzeReport = null;
        state.analyzeError = "";
      }
      render();
      return;
    }

    state.replayLoading = true;
    state.replayData = null;
    state.loadedReplaySpec = null;
    state.analyzeReport = null;
    state.analyzeError = "";
    render();
    try {
      const w = await ensureControlWorker();
      const res = await w.request("replayScenes", spec);
      state.replayData = res;
      state.replayKey = key;
      state.loadedReplaySpec = spec;
      const defaultRound =
        typeof targetRound === "number"
          ? targetRound
          : res.scenes.length > 1
          ? 1
          : 0;
      state.selectedRound = Math.max(0, Math.min(res.scenes.length - 1, defaultRound));
      state.analyzeSide = res.meta && res.meta.playerSide === 1 ? 1 : 0;
    } catch (err) {
      state.errorMsg = formatWorkerError(err);
    } finally {
      state.replayLoading = false;
      render();
    }
  }

  async function runPositionAnalysis() {
    if (state.analyzing || !state.replayData) return;
    const spec = state.loadedReplaySpec;
    if (!spec) return;

    stopAnalyzeWorker();
    const myToken = state.analyzeToken;
    const myRound = state.selectedRound;
    state.analyzing = true;
    state.analyzeError = "";
    state.analyzeReport = null;
    state.analyzeProgress = "解析ワーカーを起動しています...";
    render();

    const iterations = parseInt(state.analyzeBudget, 10) || 30000;
    const client = new EvalWorkerClient((prog) => {
      if (state.analyzeWorker !== client || myToken !== state.analyzeToken) return;
      state.analyzeProgress = `解析中: ${(prog.iterations || 0).toLocaleString()} / ${(
        prog.target || iterations
      ).toLocaleString()} 反復`;
      const el = document.getElementById("eval-analyze-status");
      if (el) el.textContent = state.analyzeProgress;
    });
    state.analyzeWorker = client;
    try {
      await client.warmup();
      if (state.analyzeWorker !== client || myToken !== state.analyzeToken) return;
      const report = await client.request("analyzeScene", {
        spec,
        targetRound: myRound,
        side: state.analyzeSide,
        openInfo: state.analyzeOpenInfo,
        iterations,
        seedWord: CORE.randomSeed32(),
        linePlies: 6,
        lineSeed: CORE.randomSeed32(),
      });
      if (state.analyzeWorker !== client || myToken !== state.analyzeToken) return;
      state.analyzeReport = report;
      state.analyzeProgress = "";
    } catch (err) {
      if (state.analyzeWorker !== client || myToken !== state.analyzeToken || (err && err.cancelled)) return;
      state.analyzeError = formatWorkerError(err);
    } finally {
      if (state.analyzeWorker === client) {
        client.terminate();
        state.analyzeWorker = null;
        state.analyzing = false;
      }
      if (myToken === state.analyzeToken) {
        render();
      }
    }
  }

  async function exportLogsHtmlForGames(run, gamesList, filename) {
    if (!run || !gamesList || gamesList.length === 0 || state.exportBusy) return;
    state.exportBusy = true;
    state.errorMsg = "";
    render();
    try {
      const w = await ensureControlWorker();
      const htmlMap = new Map();
      const missing = [];
      for (let i = 0; i < gamesList.length; i++) {
        const g = gamesList[i];
        const key = `${run.id}:${g.gameIndex}`;
        if (state.castleHtmlCache.has(key)) {
          htmlMap.set(g.gameIndex, state.castleHtmlCache.get(key));
        } else if (Array.isArray(g.log) && g.log.length > 0) {
          const oppLabel = opponentDisplayLabel(g.opponentId);
          missing.push({
            gameIndex: g.gameIndex,
            log: g.log,
            p1Name: g.playerSide === 0 ? "自分(1P)" : `${oppLabel}(1P)`,
            p2Name: g.playerSide === 1 ? "自分(2P)" : `${oppLabel}(2P)`,
          });
        }
      }
      if (missing.length > 0) {
        const res = await w.request("renderLogsHtmlBatch", { items: missing });
        (res.items || []).forEach((it) => {
          htmlMap.set(it.gameIndex, it.html || "");
          state.castleHtmlCache.set(`${run.id}:${it.gameIndex}`, it.html || "");
        });
      }
      const html = CORE.buildLogsHtml(run, gamesList, {
        opponentLabelFn: (id) => opponentDisplayLabel(id),
        speciesLabelFn: speciesJpFromName,
        castleHtmlByGameIndex: htmlMap,
      });
      downloadFile(filename, html, "text/html;charset=utf-8");
    } catch (err) {
      state.errorMsg = formatWorkerError(err);
    } finally {
      state.exportBusy = false;
      render();
    }
  }

  async function importSavedDumpFile(file) {
    if (!file || state.running) return;
    const myToken = ++state.dumpImportToken;
    try {
      if (file.size > MAX_DUMP_IMPORT_BYTES) {
        throw new Error("ダンプファイルが大きすぎます（50MB以下にしてください）。");
      }
      const text = await file.text();
      if (myToken !== state.dumpImportToken || state.running) return;
      const loaded = CORE.parseRunDump(text);
      const validatedOpps = await validateOpponentsList(loaded.opponents);
      if (myToken !== state.dumpImportToken || state.running) return;
      const w = await ensureControlWorker();
      const playerVal = await w.request("validateTeam", {
        format: "sets",
        data: loaded.player.sets,
      });
      if (myToken !== state.dumpImportToken || state.running) return;
      if (!playerVal || !playerVal.ok) {
        throw new Error(
          `ダンプ内の自パーティ検証に失敗しました：${(playerVal && playerVal.fatalError) || "不正"}`
        );
      }
      const mons = loaded.player.sets.map((s, idx) =>
        jsMonFromPokemonSet(s, loaded.player.ppups && loaded.player.ppups[idx])
      );
      state.partyMons = mons;
      state.partyPreservedSets = playerVal.sets.slice();
      state.partySourceLabel = `ダンプ読込（${file.name}）`;
      state.partyValidation = {
        ...playerVal,
        ppups: loaded.player.ppups && loaded.player.ppups.length ? loaded.player.ppups : playerVal.ppups,
        relaxed: loaded.player.relaxed,
      };
      state.opponents = validatedOpps;
      const defaultIds = new Set(state.defaultOpponents.map((o) => o.id));
      state.usingCustomOpponents =
        validatedOpps.length !== state.defaultOpponents.length ||
        validatedOpps.some((o) => !defaultIds.has(o.id));
      // Sync budget selector to the imported run's saved budgets
      const b = loaded.budgets || { battleIters: 0, previewIters: 0, adaptive: true, turnLimit: TURN_LIMIT };
      const matchedPreset = Object.keys(BUDGET_PRESETS).find(
        (k) =>
          k !== "custom" &&
          BUDGET_PRESETS[k].battleIters === (b.battleIters || 0) &&
          BUDGET_PRESETS[k].previewIters === (b.previewIters || 0)
      );
      if (matchedPreset) {
        state.budgetPreset = matchedPreset;
      } else {
        state.budgetPreset = "custom";
        state.customBattleIters = String(b.battleIters || 27000);
        state.customPreviewIters = String(b.previewIters || 72000);
      }
      const run = {
        id: `dump-${Date.now().toString(36)}`,
        createdAt: loaded.createdAt,
        seed: loaded.seed,
        budgets: b,
        targetGames: loaded.targetGames,
        playerSourceLabel: loaded.playerSourceLabel || file.name,
        opponents: validatedOpps.map((o) => ({ ...o })),
        player: {
          sets: playerVal.sets,
          ppups: state.partyValidation.ppups,
          relaxed: Boolean(loaded.player.relaxed),
        },
        gameMap: loaded.gameMap,
        games: loaded.games,
        configKey: buildConfigKeyWithBudgets(b),
      };
      state.run = run;
      recordRunInHistory(run);
      state.selectedGameIndex = run.games.length > 0 ? run.games[0].gameIndex : null;
      state.replayData = null;
      state.loadedReplaySpec = null;
      state.analyzeReport = null;
      state.errorMsg = "";
      state.infoMsg = `ダンプ「${file.name}」（全 ${run.games.length} 戦）を読み込みました。解析・ログ閲覧が可能です。`;
      render();
    } catch (err) {
      if (myToken !== state.dumpImportToken || state.running) return;
      state.infoMsg = "";
      state.errorMsg = err && err.message ? err.message : String(err);
      render();
    }
  }

  // ---- Rendering Helpers ----
  function renderNoticeBanner() {
    let html = "";
    if (state.errorMsg) {
      html += `<div class="eval-banner-err">ERROR! ${esc(state.errorMsg).replace(/\n/g, "<br>")}</div>`;
    }
    if (state.infoMsg) {
      html += `<div class="eval-banner-info">${esc(state.infoMsg)}</div>`;
    }
    return html;
  }

  function renderHeaderAndTabs() {
    const gamesCount = state.run ? state.run.games.length : 0;
    const historyHtml =
      state.runHistory.length > 1
        ? `<label class="eval-muted">履歴切替: <select id="sel-run-history"${
            state.running ? " disabled" : ""
          }>${state.runHistory
            .map(
              (r) =>
                `<option value="${esc(r.id)}"${state.run && state.run.id === r.id ? " selected" : ""}>${esc(
                  r.createdAt.slice(0, 16).replace("T", " ")
                )} / ${r.games.length}戦 / seed:${r.seed}</option>`
            )
            .join("")}</select></label>`
        : "";

    const tabBtn = (id, label, badge) =>
      `<button type="button" class="eval-tab${state.activeTab === id ? " is-active" : ""}" data-tab="${id}">${esc(
        label
      )}${badge !== undefined ? `<span class="eval-badge">${esc(badge)}</span>` : ""}</button>`;

    return (
      `<div class="eval-header">` +
      `<div>` +
      `<h1>パーティ強さ計測・対戦ログ解析（AlphaRed / Gen2）</h1>` +
      `<p class="eval-sub">城フリー・対称 BlindAgent による自動対戦計測／生プロトコルログダンプ／選出・技解析／局面AI解析（nc2000-analysis-v1）</p>` +
      `</div>` +
      `<div class="eval-toolbar">` +
      historyHtml +
      `<label class="eval-btn" style="display:inline-block">ダンプ読込 (.json/.jsonl)<input type="file" id="inp-dump-import" accept=".json,.jsonl,.ndjson" style="display:none"${
        state.running ? " disabled" : ""
      }></label>` +
      `</div>` +
      `</div>` +
      `<div class="eval-tabs">` +
      tabBtn("main", "計測・結果", gamesCount > 0 ? `${gamesCount}戦` : undefined) +
      tabBtn("analytics", "選出・技・ログ解析", gamesCount > 0 ? `${gamesCount}戦` : undefined) +
      tabBtn("logs", "対戦ログ・局面解析", gamesCount > 0 ? `${gamesCount}戦` : undefined) +
      tabBtn("opponents", "対戦相手設定", `${state.opponents.length}構築`) +
      `</div>`
    );
  }

  function renderPartyBlock() {
    const savedParties = loadRefugeSavedParties();
    const disabled = state.running ? " disabled" : "";

    let partyDisplay = "";
    if (state.partyMons.length === 0) {
      partyDisplay = `<p class="eval-muted">まだ計測するパーティが設定されていません。下のボタンから読み込むか、PSテキスト/JSON貼り付け・手入力で設定してください。</p>`;
    } else {
      const cards = state.partyMons
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          const spLabel = sp ? sp.jp : m.speciesId;
          const itemJp =
            m.itemId && VOCAB.itemById.get(m.itemId)
              ? VOCAB.itemById.get(m.itemId).jp
              : "なし";
          const spLink = state.running
            ? `<b>${esc(spLabel)}</b>`
            : `<a href="#" data-edit-slot="${idx}">#${idx + 1} ${esc(spLabel)}</a>`;
          const movesHtml = [0, 1, 2, 3]
            .map((i) => {
              const mid = m.moves[i];
              if (!mid) return "";
              const jp = VOCAB.moveById.get(mid) ? VOCAB.moveById.get(mid).jp : mid;
              const pp = m.ppups && m.ppups[i] < 3 ? ` (+${m.ppups[i]})` : "";
              return `<li>${esc(jp)}${esc(pp)}</li>`;
            })
            .filter(Boolean)
            .join("");
          return (
            `<div class="eval-mon-card">` +
            `<div class="eval-mon-card-head">${spLink}<span class="eval-muted">Lv.${m.level} / ${esc(itemJp)}</span></div>` +
            `<ul style="margin:3px 0 4px 16px;padding:0">${movesHtml}</ul>` +
            `<div class="eval-muted eval-mono">個体:${esc(m.ko)} 努力:${m.dos.join(",")}</div>` +
            `</div>`
          );
        })
        .join("");

      const sourceNote = state.partySourceLabel
        ? `<p class="eval-muted">読み込み元：${esc(state.partySourceLabel)}（ポケモン名クリックで個別修正）</p>`
        : "";
      partyDisplay = sourceNote + `<div class="eval-party-cards">${cards}</div>`;
    }

    let validationHtml = "";
    if (state.partyMons.length > 0) {
      if (state.validatingParty) {
        validationHtml = `<p class="eval-muted">ルールを確認しています...</p>`;
      } else if (state.partyValidation) {
        if (!state.partyValidation.ok) {
          validationHtml = `<div class="eval-banner-err">パーティにエラーがあるため計測できません：<br>${esc(
            state.partyValidation.fatalError
          ).replace(/\n/g, "<br>")}</div>`;
        } else {
          const warns = state.partyValidation.warnings || [];
          if (warns.length === 0) {
            validationHtml = `<p style="color:#166534;font-weight:600;margin:6px 0 0">ルール確認：城ルール（ニンテンドウカップ2000・一撃必殺なし）に適合しています。</p>`;
          } else {
            const relaxedNote = state.partyValidation.relaxed
              ? `<br>※最小3匹のレベル合計が155を超えているため、選出レベル合計上限(155)を緩和して計測します。`
              : "";
            validationHtml =
              `<p style="color:#9a3412;font-weight:600;margin:6px 0 4px">ルール確認（以下の警告がありますが、このまま計測できます）：${relaxedNote}</p>` +
              `<ul style="margin:0 0 4px 18px;color:#9a3412">` +
              warns.map((w) => `<li>${esc(w.text)}</li>`).join("") +
              `</ul>`;
          }
        }
      }
    }

    const savedBtnLabel =
      savedParties.length > 0
        ? `避難所の保存パーティ（${savedParties.length}件）`
        : `避難所の保存パーティ`;

    const exportPartyBtn =
      state.partyValidation && state.partyValidation.ok
        ? `<input type="button" id="btn-eval-export-party" value="パーティJSON保存"${disabled}>`
        : "";

    return (
      `<div class="eval-card">` +
      `<h2>１．計測するパーティ</h2>` +
      partyDisplay +
      `<div class="eval-toolbar">` +
      `<input type="button" id="btn-eval-saved" value="${esc(savedBtnLabel)}"${disabled}>` +
      `<input type="button" id="btn-eval-import-html" value="保存用ＨＴＭＬから再現"${disabled}>` +
      `<input type="button" id="btn-eval-rental" value="レンタルパーティから選ぶ"${disabled}>` +
      `<input type="button" id="btn-eval-paste" value="PSテキスト / JSON貼付"${disabled}>` +
      `<input type="button" id="btn-eval-new" value="新規作成"${disabled}>` +
      (state.partyMons.length > 0
        ? `<input type="button" id="btn-eval-bulk" value="一括変更"${disabled}>` +
          (state.partyMons.length < 6
            ? `<input type="button" id="btn-eval-add-mon" value="１匹追加"${disabled}>`
            : "")
        : "") +
      exportPartyBtn +
      `</div>` +
      validationHtml +
      `</div>`
    );
  }

  function renderSettingsBlock() {
    const disabled = state.running ? " disabled" : "";
    const validGames = parseGameCount();
    const seedCheck = parseOptionalSeed();
    const configKey = buildConfigKey();
    const canStart = Boolean(
      state.ready &&
        !state.running &&
        !state.validatingParty &&
        configKey &&
        validGames !== null &&
        seedCheck.ok
    );
    const compatible = Boolean(state.run && configKey && state.run.configKey === configKey);
    const hasRemaining = Boolean(
      state.run && completedGameCount(state.run) < state.run.targetGames
    );

    const startLabel = state.run ? "新しく計測開始" : "計測開始";
    let buttons = `<input type="button" class="eval-btn-primary" id="btn-eval-start" value="${startLabel}"${
      canStart ? "" : " disabled"
    }>`;
    if (state.run && !state.running) {
      if (compatible && hasRemaining) {
        buttons += ` <input type="button" id="btn-eval-resume" value="続きから再開">`;
      }
      if (compatible && validGames !== null) {
        buttons += ` <input type="button" id="btn-eval-extend" value="対戦を追加（＋${validGames}戦）">`;
      }
    }
    if (state.running) {
      buttons += ` <input type="button" class="eval-btn-danger" id="btn-eval-stop" value="中止">`;
    }

    const workerOpts = [];
    for (let i = 1; i <= maxWorkers; i++) {
      workerOpts.push(
        `<option value="${i}"${state.workerCount === i ? " selected" : ""}>${i} 並列${
          i === autoWorkerCount ? "（自動推奨）" : ""
        }</option>`
      );
    }

    const budgetOpts = Object.keys(BUDGET_PRESETS)
      .map(
        (k) =>
          `<option value="${k}"${state.budgetPreset === k ? " selected" : ""}>${esc(
            BUDGET_PRESETS[k].label
          )}</option>`
      )
      .join("");

    const customBudgetFields =
      state.budgetPreset === "custom"
        ? `<div class="eval-field"><label>対戦探索反復数 (200〜300000)</label><input type="text" id="inp-eval-battle-iters" value="${esc(
            state.customBattleIters
          )}"${disabled}></div>` +
          `<div class="eval-field"><label>選出探索反復数 (200〜720000)</label><input type="text" id="inp-eval-preview-iters" value="${esc(
            state.customPreviewIters
          )}"${disabled}></div>`
        : "";

    const warnings = [];
    if (validGames === null) {
      warnings.push("※対戦数は 1〜10000 の整数を入力してください（例：32）。");
    }
    if (!parseBudgets()) {
      warnings.push("※カスタム思考予算は 対戦 200〜300000・選出 200〜720000 の整数を入力してください。");
    }
    if (!seedCheck.ok) {
      warnings.push("※シードは 0〜4294967295 の整数で入力してください（空欄で自動生成）。");
    }
    if (state.budgetPreset !== "prod") {
      warnings.push("※本番以外の思考予算が選択されています（スクリーニング用）。");
    }
    if (state.run && !compatible && !state.running) {
      warnings.push(
        "※パーティ・対戦相手・思考予算が変更されたため、前回の続きからは再開できません。「新しく計測開始」を押してください。"
      );
    }

    return (
      `<div class="eval-card">` +
      `<h2>２．計測の設定・実行</h2>` +
      `<div class="eval-settings-grid">` +
      `<div class="eval-field"><label for="inp-eval-games">対戦数（1〜10000）</label><input type="text" id="inp-eval-games" size="6" maxlength="5" value="${esc(
        state.gamesInput
      )}"${disabled}></div>` +
      `<div class="eval-field"><label for="sel-eval-workers">並列ワーカー数</label><select id="sel-eval-workers"${disabled}>${workerOpts.join(
        ""
      )}</select></div>` +
      `<div class="eval-field"><label for="sel-eval-budget">思考予算（双方対称）</label><select id="sel-eval-budget"${disabled}>${budgetOpts}</select></div>` +
      `<div class="eval-field"><label for="inp-eval-seed">再現シード（空欄＝自動）</label><input type="text" id="inp-eval-seed" placeholder="例: 123456789" value="${esc(
        state.seedInput
      )}"${disabled}></div>` +
      customBudgetFields +
      `</div>` +
      `<div class="eval-toolbar">${buttons}</div>` +
      (warnings.length
        ? `<p style="color:#9a3412;margin:6px 0 0;font-size:0.84rem">${warnings
            .map((w) => esc(w))
            .join("<br>")}</p>`
        : `<p class="eval-muted" style="margin:4px 0 0">ルール：城フリー / 1戦ごとに独立乱数・1P/2P交互均等配分・全試合の生プロトコルログと棋譜・勝率推移を自動記録します。</p>`) +
      `</div>`
    );
  }

  function renderLiveAreaHtml() {
    if (!state.run) {
      return `<p class="eval-muted">まだ計測結果はありません。「計測開始」を押すか、右上の「ダンプ読込」から過去の <code>.json</code> / <code>.jsonl</code> を読み込んでください。</p>`;
    }
    const run = state.run;
    const doneGames = completedGameCount(run);
    const totalGames = run.targetGames;

    let statusLine = "";
    if (state.running) {
      const slotLines = state.workerSlots
        .map((txt, idx) => `<li>計算枠${idx + 1}：${esc(txt)}</li>`)
        .join("");
      statusLine =
        `<p style="margin:0 0 6px"><b>計測中：完了 ${doneGames} / ${totalGames} 戦</b>` +
        ` <span class="eval-muted">（Seed: <span class="eval-mono">${run.seed}</span> / ${esc(
          budgetSummaryText(run.budgets)
        )}）</span></p>` +
        `<progress class="eval-progress-bar" max="${totalGames}" value="${doneGames}"></progress>` +
        `<ul style="margin:6px 0 10px 18px;font-size:0.84rem">${slotLines}</ul>`;
    } else {
      statusLine =
        `<p style="margin:0 0 8px"><b>完了：${doneGames} / ${totalGames} 戦</b>` +
        ` <span class="eval-muted">（Seed: <span class="eval-mono">${run.seed}</span> / ${esc(
          budgetSummaryText(run.budgets)
        )}）</span> ` +
        `<input type="button" id="btn-copy-seed" value="Seedコピー" style="padding:2px 7px;font-size:0.78rem"></p>`;
    }

    const overall = CORE.summarizeGames(run.games);
    const p1Sum = CORE.summarizeGames(run.games.filter((g) => g.playerSide === 0));
    const p2Sum = CORE.summarizeGames(run.games.filter((g) => g.playerSide === 1));
    const avgTurns =
      run.games.length > 0
        ? run.games.reduce((a, g) => a + (g.turns || 0), 0) / run.games.length
        : null;
    const rawLogsCount = run.games.filter((g) => Array.isArray(g.log) && g.log.length > 0).length;

    const kpiHtml =
      `<div class="eval-kpi-row">` +
      `<div class="eval-kpi"><div class="eval-kpi-label">全体平均点</div><div class="eval-kpi-val">${formatPercent(
        overall.mean
      )}</div><div class="eval-kpi-sub">95%CI: ${
        overall.interval
          ? `${formatPercent(overall.interval[0])}〜${formatPercent(overall.interval[1])}`
          : "−"
      }</div></div>` +
      `<div class="eval-kpi"><div class="eval-kpi-label">勝 / 負 / 分 / 打切</div><div class="eval-kpi-val">${overall.win}-${overall.loss}-${overall.tie}-${overall.cap}</div><div class="eval-kpi-sub">勝率 ${formatPercent(
        overall.winRate
      )}</div></div>` +
      `<div class="eval-kpi"><div class="eval-kpi-label">1P / 2P 別平均点</div><div class="eval-kpi-val">${formatPercent(
        p1Sum.mean
      )} / ${formatPercent(p2Sum.mean)}</div><div class="eval-kpi-sub">${p1Sum.games}戦 / ${
        p2Sum.games
      }戦</div></div>` +
      `<div class="eval-kpi"><div class="eval-kpi-label">平均ターン数</div><div class="eval-kpi-val">${formatNum(
        avgTurns
      )}</div><div class="eval-kpi-sub">生ログ記録: ${rawLogsCount} / ${run.games.length} 戦</div></div>` +
      `</div>`;

    const rows = [{ id: null, label: "全体", summary: overall, bold: true }].concat(
      run.opponents.map((o) => {
        const filtered = run.games.filter((g) => g.opponentId === o.id);
        return {
          id: o.id,
          label: `${opponentDisplayLabel(o.id)}（${(o.weight * 100).toFixed(1)}%）`,
          summary: CORE.summarizeGames(filtered),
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
        const actionsCell =
          s.games > 0
            ? `<button type="button" data-jump-analytics="${esc(r.id || "")}">解析</button> ` +
              `<button type="button" data-jump-logs="${esc(r.id || "")}">ログ</button>`
            : "−";
        return (
          `<tr class="${r.bold ? "is-overall" : ""}">` +
          `<td>${esc(r.label)}</td>` +
          `<td class="eval-num">${s.games}</td>` +
          `<td class="eval-num">${s.win}</td>` +
          `<td class="eval-num">${s.loss}</td>` +
          `<td class="eval-num">${s.tie}</td>` +
          `<td class="eval-num">${s.cap}</td>` +
          `<td class="eval-num">${formatPercent(s.winRate)}</td>` +
          `<td class="eval-num">${formatPercent(s.mean)}</td>` +
          `<td class="eval-center">${ci}</td>` +
          `<td class="eval-center">${actionsCell}</td>` +
          `</tr>`
        );
      })
      .join("\n");

    const expDisabled = run.games.length === 0 ? " disabled" : "";
    const htmlExpDisabled = run.games.length === 0 || state.exportBusy ? " disabled" : "";

    return (
      statusLine +
      kpiHtml +
      `<div class="eval-toolbar">` +
      `<input type="button" class="eval-btn-primary" id="btn-eval-jsonl" value="対戦生ログダンプ (.jsonl)"${expDisabled}>` +
      `<input type="button" id="btn-eval-json" value="完全ダンプ保存 (.json・再読込可)"${expDisabled}>` +
      `<input type="button" id="btn-eval-html" value="${
        state.exportBusy ? "HTML生成中..." : "対戦ログHTML保存 (.html)"
      }"${htmlExpDisabled}>` +
      `<input type="button" id="btn-eval-csv" value="結果をCSVファイルで保存"${expDisabled}>` +
      `</div>` +
      `<div class="eval-table-wrap">` +
      `<table class="eval-table">` +
      `<thead><tr><th>対戦相手</th><th>対戦数</th><th>勝</th><th>負</th><th>分</th><th>打切</th><th>勝率</th><th>平均点</th><th>95%信頼区間</th><th>詳細</th></tr></thead>` +
      `<tbody>${tableRows}</tbody>` +
      `</table>` +
      `</div>` +
      `<p class="eval-muted" style="margin:6px 0 0">` +
      `※ <b>.jsonl</b> は1行目がメタデータ、2行目以降が1試合1行のNDJSON（<code>log</code> 配列に PS プロトコル生ログをそのまま格納）です。Python / jq 等で直接解析できます。<br>` +
      `※ 平均点は 勝＝1・負＝0・分/打切＝0.5 です。95%信頼区間は Wilson スコア区間（2戦以上で表示）。` +
      `</p>`
    );
  }

  function renderLiveArea() {
    const el = document.getElementById("eval-live-area");
    if (!el) return;
    el.innerHTML = renderLiveAreaHtml();

    const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");

    const copySeedBtn = document.getElementById("btn-copy-seed");
    if (copySeedBtn) {
      copySeedBtn.addEventListener("click", async () => {
        if (!state.run) return;
        const ok = await copyText(String(state.run.seed));
        state.infoMsg = ok
          ? `Seed（${state.run.seed}）をクリップボードにコピーしました。`
          : `Seed: ${state.run.seed}`;
        render();
      });
    }

    const jsonlBtn = document.getElementById("btn-eval-jsonl");
    if (jsonlBtn) {
      jsonlBtn.addEventListener("click", () => {
        if (!state.run || state.run.games.length === 0) return;
        const jsonl = CORE.exportLogsJsonl(state.run);
        downloadFile(
          `alphared-gen2-logs-${stamp()}.jsonl`,
          jsonl,
          "application/x-ndjson;charset=utf-8"
        );
      });
    }

    const jsonBtn = document.getElementById("btn-eval-json");
    if (jsonBtn) {
      jsonBtn.addEventListener("click", () => {
        if (!state.run || state.run.games.length === 0) return;
        const json = CORE.exportRunJson(state.run);
        downloadFile(
          `alphared-gen2-eval-${stamp()}.json`,
          json,
          "application/json;charset=utf-8"
        );
      });
    }

    const htmlBtn = document.getElementById("btn-eval-html");
    if (htmlBtn) {
      htmlBtn.addEventListener("click", () => {
        if (!state.run || state.run.games.length === 0) return;
        void exportLogsHtmlForGames(
          state.run,
          state.run.games,
          `alphared-gen2-logs-${stamp()}.html`
        );
      });
    }

    const csvBtn = document.getElementById("btn-eval-csv");
    if (csvBtn) {
      csvBtn.addEventListener("click", () => {
        if (!state.run || state.run.games.length === 0) return;
        const csv = CORE.resultsCsv(
          state.run.opponents,
          state.run.games,
          (id) => opponentDisplayLabel(id),
          {
            playerSets: state.run.player ? state.run.player.sets : null,
            speciesLabelFn: speciesJpFromName,
          }
        );
        downloadFile(
          `party-evaluate-${stamp()}.csv`,
          csv,
          "text/csv;charset=utf-8"
        );
      });
    }

    el.querySelectorAll("[data-jump-analytics]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.analyticsOpponentId = btn.dataset.jumpAnalytics || "";
        state.activeTab = "analytics";
        render();
      });
    });

    el.querySelectorAll("[data-jump-logs]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.logFilterOpponentId = btn.dataset.jumpLogs || "";
        state.activeTab = "logs";
        render();
      });
    });
  }

  function renderOpponentsBlock(editable) {
    const disabled = state.running ? " disabled" : "";
    const modeNote = state.usingCustomOpponents
      ? `<p style="color:#1e3a8a;font-weight:600;margin:0 0 8px">カスタムの対戦相手リストを使用中です（${state.opponents.length}構築）。</p>`
      : `<p class="eval-muted" style="margin:0 0 8px">標準の対戦相手リスト（${state.opponents.length}構築・出現比率つき）を使用中です。</p>`;

    const oppItems = state.opponents
      .map((o, idx) => {
        const roster = o.sets
          .map((m) => `${speciesJpFromName(m.species)} Lv.${m.level}`)
          .join(" ／ ");
        const detailsRows = o.sets
          .map((m) => {
            const mvs = (m.moves || []).map(moveJpFromName).join("・") || "なし";
            return `<li>${esc(speciesJpFromName(m.species))} Lv.${m.level}（${esc(
              itemJpFromName(m.item)
            )}）：${esc(mvs)}</li>`;
          })
          .join("");
        const warnLine =
          o.warnings && o.warnings.length > 0
            ? `<br><span style="color:#9a3412">※警告：${esc(
                o.warnings.map((w) => w.text).join(" / ")
              )}</span>`
            : "";
        const weightCell = editable
          ? `<td class="eval-num"><input type="text" data-opp-weight="${idx}" size="5" value="${(
              o.weight * 100
            ).toFixed(1)}"${disabled}>% ` +
            `<button type="button" data-opp-only="${idx}"${disabled} title="この相手のみ100%で計測">単体100%</button></td>`
          : `<td class="eval-num">${(o.weight * 100).toFixed(1)}%</td>`;
        return (
          `<tr>` +
          `<td><b>${esc(opponentDisplayLabel(o.id))}</b>${
            opponentDisplayLabel(o.id) !== o.id
              ? `<br><span class="eval-muted eval-mono">${esc(o.id)}</span>`
              : ""
          }</td>` +
          weightCell +
          `<td>${esc(roster)}${warnLine}` +
          `<details><summary class="eval-muted">技・持ち物を見る</summary><ul style="margin:4px 0 0 18px">${detailsRows}</ul></details>` +
          `</td>` +
          `</tr>`
        );
      })
      .join("\n");

    const resetBtn = state.usingCustomOpponents
      ? `<input type="button" id="btn-opp-reset" value="標準の相手リストに戻す"${disabled}>`
      : "";
    const weightApplyBtn = editable
      ? `<input type="button" class="eval-btn-primary" id="btn-opp-apply-weights" value="出現比率を反映"${disabled}>` +
        `<input type="button" id="btn-opp-uniform" value="全相手を均等にする"${disabled}>`
      : "";

    const body =
      modeNote +
      `<div class="eval-toolbar">` +
      weightApplyBtn +
      `<input type="button" id="btn-opp-export" value="現在の相手リストを保存 (.json)"${disabled}>` +
      resetBtn +
      `<label class="eval-btn" style="display:inline-block">相手リスト読込 (.json)<input type="file" id="inp-opp-import" accept=".json" style="display:none"${disabled}></label>` +
      `</div>` +
      `<div class="eval-table-wrap">` +
      `<table class="eval-table">` +
      `<thead><tr><th>相手</th><th>出現率</th><th>パーティ構成</th></tr></thead>` +
      `<tbody>${oppItems}</tbody>` +
      `</table>` +
      `</div>`;

    if (editable) {
      return `<div class="eval-card"><h2>対戦相手パーティ一覧・出現比率設定</h2>${body}</div>`;
    }
    return (
      `<div class="eval-card">` +
      `<h2>４．対戦相手パーティ一覧</h2>` +
      `<details>` +
      `<summary style="cursor:pointer;font-weight:600">対戦相手パーティの中身・JSON入出力を開く（${state.opponents.length}構築）</summary>` +
      `<div style="margin-top:10px">${body}</div>` +
      `</details>` +
      `</div>`
    );
  }

  // ---- Tab 2: Analytics ----
  function renderAnalyticsTab() {
    if (!state.run || state.run.games.length === 0) {
      return (
        `<div class="eval-card">` +
        `<h2>選出・技・ログ解析</h2>` +
        `<p class="eval-muted">まだ完了した対戦がありません。「計測・結果」タブで計測を実行するか、右上の「ダンプ読込」から過去の <code>.json</code> / <code>.jsonl</code> を読み込んでください。</p>` +
        `</div>`
      );
    }
    const run = state.run;
    const filters = {
      opponentId: state.analyticsOpponentId || null,
      playerSide: state.analyticsSide === "0" ? 0 : state.analyticsSide === "1" ? 1 : null,
    };
    const a = ANALYSIS.analyzeRunGames(run, filters);

    const oppOpts = [`<option value="">すべての対戦相手（全体）</option>`]
      .concat(
        run.opponents.map(
          (o) =>
            `<option value="${esc(o.id)}"${
              state.analyticsOpponentId === o.id ? " selected" : ""
            }>${esc(opponentDisplayLabel(o.id))}</option>`
        )
      )
      .join("");

    const filterBar =
      `<div class="eval-card">` +
      `<div class="eval-toolbar">` +
      `<label><b>対象相手：</b><select id="sel-an-opp">${oppOpts}</select></label>` +
      `<label><b>席フィルタ：</b><select id="sel-an-side">` +
      `<option value="all"${state.analyticsSide === "all" ? " selected" : ""}>1P + 2P（両方）</option>` +
      `<option value="0"${state.analyticsSide === "0" ? " selected" : ""}>1P側のみ</option>` +
      `<option value="1"${state.analyticsSide === "1" ? " selected" : ""}>2P側のみ</option>` +
      `</select></label>` +
      `<span class="eval-muted">対象試合数：<b>${a.totalGames}</b> 戦（生ログあり：${a.events.gamesWithLog} 戦）</span>` +
      `</div>` +
      `<div class="eval-kpi-row">` +
      `<div class="eval-kpi"><div class="eval-kpi-label">平均点 / 勝率</div><div class="eval-kpi-val">${formatPercent(
        a.summary.mean
      )}</div><div class="eval-kpi-sub">勝率 ${formatPercent(a.summary.winRate)} (${a.summary.win}-${
        a.summary.loss
      }-${a.summary.tie}-${a.summary.cap})</div></div>` +
      `<div class="eval-kpi"><div class="eval-kpi-label">1P / 2P 平均点</div><div class="eval-kpi-val">${formatPercent(
        a.sideSplit.p1.mean
      )} / ${formatPercent(a.sideSplit.p2.mean)}</div><div class="eval-kpi-sub">1P ${
        a.sideSplit.p1.games
      }戦 / 2P ${a.sideSplit.p2.games}戦</div></div>` +
      `<div class="eval-kpi"><div class="eval-kpi-label">ターン数（平均 / 中央値）</div><div class="eval-kpi-val">${formatNum(
        a.turns.mean
      )} / ${formatNum(a.turns.median)}</div><div class="eval-kpi-sub">範囲: ${
        a.turns.min ?? "−"
      }〜${a.turns.max ?? "−"} T</div></div>` +
      `<div class="eval-kpi"><div class="eval-kpi-label">勝利時 / 敗北時 平均ターン</div><div class="eval-kpi-val">${formatNum(
        a.turns.winMean
      )} / ${formatNum(a.turns.lossMean)}</div><div class="eval-kpi-sub">ターン差の傾向</div></div>` +
      `</div>` +
      `</div>`;

    // 1. Own Mons table
    const ownMonRows = a.ownMons
      .map(
        (m) =>
          `<tr>` +
          `<td>#${m.slot} <b>${esc(speciesJpFromName(m.species))}</b> <span class="eval-muted">Lv.${m.level}</span></td>` +
          `<td class="eval-num">${m.picked} (${formatPercent(m.pickRate)})</td>` +
          `<td class="eval-num">${m.led} (${formatPercent(m.leadRate)})</td>` +
          `<td class="eval-num">${formatPercent(m.pickSummary.mean)}</td>` +
          `<td class="eval-num">${formatPercent(m.leadSummary.mean)}</td>` +
          `<td class="eval-num">${formatPercent(m.benchOutSummary.mean)}</td>` +
          `<td class="eval-num">${formatSignedPct(m.pickDelta)}</td>` +
          `<td class="eval-num">${m.kos}</td>` +
          `<td class="eval-num">${m.faints}</td>` +
          `<td class="eval-num">${formatPercent(m.survivalRate)}</td>` +
          `</tr>`
      )
      .join("");

    const ownMonCard =
      `<div class="eval-card">` +
      `<h2>自パーティ ポケモン別 選出・勝率・KO／生存率</h2>` +
      `<div class="eval-table-wrap"><table class="eval-table">` +
      `<thead><tr><th>ポケモン</th><th>選出数(率)</th><th>先発数(率)</th><th>選出時平均点</th><th>先発時平均点</th><th>非選出時平均点</th><th>選出Δ</th><th>撃破(KO)</th><th>瀕死</th><th>生存率</th></tr></thead>` +
      `<tbody>${ownMonRows}</tbody>` +
      `</table></div>` +
      `<p class="eval-muted" style="margin:4px 0 0">※ 選出Δ ＝ 選出時平均点 − 非選出時平均点。撃破(KO)は相手が自爆以外で倒れた際に場にいた自ポケモンへ計上します。</p>` +
      `</div>`;

    // 2. Selection trios
    const trioRows = a.trios
      .slice(0, 20)
      .map((t) => {
        const label = t.slots
          .map((s1, idx) => {
            const set = run.player.sets[s1 - 1];
            const sp = set ? speciesJpFromName(set.species) : `#${s1}`;
            return idx === 0 ? `<b>[先発]${esc(sp)}</b>` : esc(sp);
          })
          .join(" / ");
        return (
          `<tr>` +
          `<td>${label}</td>` +
          `<td class="eval-num">${t.games} (${formatPercent(t.rate)})</td>` +
          `<td class="eval-center">${t.summary.win}-${t.summary.loss}-${t.summary.tie}-${t.summary.cap}</td>` +
          `<td class="eval-num">${formatPercent(t.summary.winRate)}</td>` +
          `<td class="eval-num">${formatPercent(t.summary.mean)}</td>` +
          `</tr>`
        );
      })
      .join("");

    const trioCard =
      `<div class="eval-card">` +
      `<h2>3匹選出パターン別（先発＋控え2匹・上位20件）</h2>` +
      (trioRows
        ? `<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>選出パターン</th><th>回数(率)</th><th>勝-負-分-打切</th><th>勝率</th><th>平均点</th></tr></thead><tbody>${trioRows}</tbody></table></div>`
        : `<p class="eval-muted">選出データがありません。</p>`) +
      `</div>`;

    // 3. Move Usage & Unused Moves
    const unusedCount = a.moveUsage.filter((m) => m.unused).length;
    const moveRows = a.moveUsage
      .map(
        (m) =>
          `<tr class="${m.unused ? "is-unused" : ""}">` +
          `<td>#${m.slot} ${esc(speciesJpFromName(m.species))}</td>` +
          `<td><b>${esc(moveJpFromName(m.moveRaw || m.moveId))}</b></td>` +
          `<td class="eval-num">${m.uses}</td>` +
          `<td class="eval-num">${m.gamesUsed} / ${m.pickedGames}</td>` +
          `<td class="eval-num">${formatPercent(m.useRate)}</td>` +
          `<td class="eval-num">${formatNum(m.usesPerPickedGame, 2)}</td>` +
          `<td class="eval-center">${
            m.unused
              ? `<span class="eval-tag eval-tag-warn">未使用</span>`
              : m.pickedGames === 0
              ? `<span class="eval-muted">未選出</span>`
              : "−"
          }</td>` +
          `</tr>`
      )
      .join("");

    const moveCard =
      `<div class="eval-card">` +
      `<h2>技の使用回数・未使用技監査${
        unusedCount > 0 ? ` <span class="eval-tag eval-tag-warn">未使用技 ${unusedCount}件</span>` : ""
      }</h2>` +
      `<div class="eval-table-wrap"><table class="eval-table">` +
      `<thead><tr><th>ポケモン</th><th>技</th><th>総使用回数</th><th>使用試合 / 選出試合</th><th>使用試合率</th><th>回/選出試合</th><th>状態</th></tr></thead>` +
      `<tbody>${moveRows}</tbody>` +
      `</table></div>` +
      `</div>`;

    // 4. Opponent Species Threat Table
    const oppSpRows = a.oppSpecies
      .map(
        (o) =>
          `<tr>` +
          `<td><b>${esc(speciesJpFromName(o.species))}</b></td>` +
          `<td class="eval-num">${o.picked} (${formatPercent(o.pickRate)})</td>` +
          `<td class="eval-num">${o.led}</td>` +
          `<td class="eval-center">${o.summary.win}-${o.summary.loss}-${o.summary.tie}-${o.summary.cap}</td>` +
          `<td class="eval-num">${formatPercent(o.summary.winRate)}</td>` +
          `<td class="eval-num">${formatPercent(o.summary.mean)}</td>` +
          `</tr>`
      )
      .join("");

    const oppThreatCard =
      `<div class="eval-card">` +
      `<h2>相手ポケモン別 脅威度（相手選出時の自分平均点・低い順）</h2>` +
      (oppSpRows
        ? `<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>相手ポケモン</th><th>相手選出数(率)</th><th>先発数</th><th>自分 勝-負-分-打切</th><th>自分勝率</th><th>自分平均点</th></tr></thead><tbody>${oppSpRows}</tbody></table></div>`
        : `<p class="eval-muted">相手選出データがありません。</p>`) +
      `</div>`;

    // 5. Matchup x Own Pick Matrix (when viewing overall)
    let matchupMatrixCard = "";
    if (!state.analyticsOpponentId && a.matchupPicks.length > 0 && run.player.sets.length > 0) {
      const headCols = run.player.sets
        .map((s, i) => `<th>#${i + 1} ${esc(speciesJpFromName(s.species))}</th>`)
        .join("");
      const bodyRows = a.matchupPicks
        .filter((r) => r.games > 0)
        .map((r) => {
          const cells = r.bySlot
            .map(
              (c) =>
                `<td class="eval-matrix-cell">${formatPercent(c.pickRate, 0)}<span class="eval-matrix-sub">${
                  c.picked > 0 ? `点:${formatPercent(c.summary.mean, 0)} (n=${c.picked})` : "−"
                }</span></td>`
            )
            .join("");
          return `<tr><td><b>${esc(opponentDisplayLabel(r.opponentId))}</b> (${r.games}戦)</td>${cells}</tr>`;
        })
        .join("");
      if (bodyRows) {
        matchupMatrixCard =
          `<div class="eval-card">` +
          `<h2>対戦相手別 自パーティ選出率・選出時平均点マトリクス</h2>` +
          `<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>対戦相手</th>${headCols}</tr></thead><tbody>${bodyRows}</tbody></table></div>` +
          `</div>`;
      }
    }

    // 6. Battle Events / RNG Breakdown
    const ev = a.events;
    const gl = Math.max(1, ev.gamesWithLog);
    const eventsCard =
      `<div class="eval-card">` +
      `<h2>戦闘イベント・状態異常・運要素集計（生ログ自動パース・${ev.gamesWithLog}戦）</h2>` +
      `<div class="eval-grid-2">` +
      `<div class="eval-table-wrap"><table class="eval-table">` +
      `<thead><tr><th>項目</th><th>自分側</th><th>相手側</th></tr></thead><tbody>` +
      `<tr><td>急所ヒット回数</td><td class="eval-num">${ev.ownCrits} (${(ev.ownCrits / gl).toFixed(2)}/戦)</td><td class="eval-num">${ev.oppCrits} (${(ev.oppCrits / gl).toFixed(2)}/戦)</td></tr>` +
      `<tr><td>技外し回数</td><td class="eval-num">${ev.ownMisses}</td><td class="eval-num">${ev.oppMisses}</td></tr>` +
      `<tr><td>麻痺しびれ回数</td><td class="eval-num">${ev.ownFullPara}</td><td class="eval-num">${ev.oppFullPara}</td></tr>` +
      `<tr><td>氷・行動不能回数</td><td class="eval-num">${ev.ownFreeze}</td><td class="eval-num">${ev.oppFreeze}</td></tr>` +
      `<tr><td>眠り行動不能ターン</td><td class="eval-num">${ev.ownSleepTurns}</td><td class="eval-num">${ev.oppSleepTurns}</td></tr>` +
      `<tr><td>混乱自傷回数</td><td class="eval-num">${ev.ownConfusionSelfHit}</td><td class="eval-num">${ev.oppConfusionSelfHit}</td></tr>` +
      `<tr><td>まきびし設置試合数(率)</td><td class="eval-num">${ev.ownSpikesGames} (${formatPercent(ev.gamesWithLog ? ev.ownSpikesGames / ev.gamesWithLog : null)})</td><td class="eval-num">${ev.oppSpikesGames} (${formatPercent(ev.gamesWithLog ? ev.oppSpikesGames / ev.gamesWithLog : null)})</td></tr>` +
      `<tr><td>だいばくはつ／じばく回数</td><td class="eval-num">${ev.ownExplosions}</td><td class="eval-num">${ev.oppExplosions}</td></tr>` +
      `</tbody></table></div>` +
      `<div class="eval-table-wrap"><table class="eval-table">` +
      `<thead><tr><th>相手に付与した状態異常（ねむる除く）</th><th>自分が付与</th><th>相手が付与</th></tr></thead><tbody>` +
      `<tr><td>ねむり (slp)</td><td class="eval-num">${ev.ownStatusInflicted.slp}</td><td class="eval-num">${ev.oppStatusInflicted.slp}</td></tr>` +
      `<tr><td>まひ (par)</td><td class="eval-num">${ev.ownStatusInflicted.par}</td><td class="eval-num">${ev.oppStatusInflicted.par}</td></tr>` +
      `<tr><td>やけど (brn)</td><td class="eval-num">${ev.ownStatusInflicted.brn}</td><td class="eval-num">${ev.oppStatusInflicted.brn}</td></tr>` +
      `<tr><td>どく (psn)</td><td class="eval-num">${ev.ownStatusInflicted.psn}</td><td class="eval-num">${ev.oppStatusInflicted.psn}</td></tr>` +
      `<tr><td>もうどく (tox)</td><td class="eval-num">${ev.ownStatusInflicted.tox}</td><td class="eval-num">${ev.oppStatusInflicted.tox}</td></tr>` +
      `<tr><td>こおり (frz)</td><td class="eval-num">${ev.ownStatusInflicted.frz}</td><td class="eval-num">${ev.oppStatusInflicted.frz}</td></tr>` +
      `</tbody></table></div>` +
      `</div>` +
      `</div>`;

    return (
      filterBar +
      ownMonCard +
      `<div class="eval-grid-2">${trioCard}${oppThreatCard}</div>` +
      moveCard +
      matchupMatrixCard +
      eventsCard
    );
  }

  // ---- Tab 3: Logs & Position Analysis ----
  function renderHpBarHtml(hp, maxHp) {
    const pct = maxHp > 0 ? Math.max(0, Math.min(100, (hp / maxHp) * 100)) : 0;
    const cls = pct <= 20 ? "is-low" : pct <= 50 ? "is-mid" : "";
    return `<span class="eval-hp-bar"><span class="eval-hp-fill ${cls}" style="width:${pct.toFixed(
      0
    )}%"></span></span>${hp}/${maxHp} (${pct.toFixed(0)}%)`;
  }

  function renderAnalysisReportHtml(rep, sideParty, oppParty) {
    if (!rep) return "";
    if (rep.error) {
      return `<div class="eval-banner-err">${esc(rep.error)}</div>`;
    }
    const eqVal = rep.equilibrium && typeof rep.equilibrium.value === "number" ? rep.equilibrium.value : null;
    const acts = Array.isArray(rep.actions) ? rep.actions : [];

    // 1. Actions table
    const actRows = acts
      .map((a) => {
        const label = formatActionJp(a, sideParty);
        const isBest = rep.best && a.input === rep.best;
        return (
          `<tr class="${isBest ? "is-overall" : ""}">` +
          `<td>${isBest ? "★ " : ""}<b>${esc(label)}</b></td>` +
          `<td class="eval-num">${(a.visits || 0).toLocaleString()}</td>` +
          `<td class="eval-num">${formatPercent(a.frac)}</td>` +
          `<td class="eval-num">${formatPercent(a.mean)}</td>` +
          `<td class="eval-num">${formatPercent(a.equity)}</td>` +
          `<td class="eval-num">${formatPercent(a.worst)}</td>` +
          `<td class="eval-num">${formatPercent(a.mix)}</td>` +
          `<td class="eval-center">${
            a.dominated ? `<span class="eval-tag eval-tag-warn">${esc(a.reason || "支配")}</span>` : "−"
          }</td>` +
          `</tr>`
        );
      })
      .join("");

    // 2. Root Payoff Matrix
    let matrixHtml = "";
    const mx = rep.matrix;
    if (mx && Array.isArray(mx.cols) && mx.cols.length > 0 && Array.isArray(mx.cells)) {
      const theirsMix = (rep.equilibrium && rep.equilibrium.theirs) || [];
      const colHeaders = mx.cols
        .map((c, ci) => {
          const mix = theirsMix[ci] || 0;
          const avail = typeof c.available === "number" ? c.available : null;
          return `<th>${esc(formatActionJp(c, oppParty))}<span class="eval-matrix-sub">均衡:${formatPercent(
            mix,
            0
          )}${avail !== null ? ` / 合法:${formatPercent(avail, 0)}` : ""}</span></th>`;
        })
        .join("");
      const bodyRows = acts
        .map((a, ri) => {
          const rowCells = (mx.cells[ri] || [])
            .map((cell) => {
              if (!cell) return `<td class="eval-matrix-cell eval-muted">−</td>`;
              const pct = cell.mean * 100;
              const bg =
                pct >= 65
                  ? "#dcfce7"
                  : pct >= 55
                  ? "#f0fdf4"
                  : pct <= 35
                  ? "#fee2e2"
                  : pct <= 45
                  ? "#fef2f2"
                  : "#ffffff";
              return `<td class="eval-matrix-cell" style="background:${bg}"><b>${pct.toFixed(
                1
              )}%</b><span class="eval-matrix-sub">n=${cell.n}</span></td>`;
            })
            .join("");
          return `<tr><th>${esc(formatActionJp(a, sideParty))}</th>${rowCells}</tr>`;
        })
        .join("");
      matrixHtml =
        `<h3>ルート利得行列（自分 × 相手の応手）</h3>` +
        `<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>自分の手 ＼ 相手の手</th>${colHeaders}</tr></thead><tbody>${bodyRows}</tbody></table></div>`;
    }

    // 3. Engine-truth Damage Table
    let damageHtml = "";
    if (rep.damage && ((rep.damage.mine || []).length > 0 || (rep.damage.theirs || []).length > 0)) {
      const renderDmgTable = (title, rows) => {
        if (!rows || rows.length === 0) return "";
        const trs = rows
          .map((d) => {
            const pctMin = d.maxhp > 0 ? ((d.min / d.maxhp) * 100).toFixed(1) : "0.0";
            const pctMax = d.maxhp > 0 ? ((d.max / d.maxhp) * 100).toFixed(1) : "0.0";
            const koTxt =
              d.hitsBest === null || d.hitsBest === undefined
                ? "−"
                : d.hitsBest === d.hitsGuaranteed
                ? `確${d.hitsBest}`
                : `乱${d.hitsBest}〜確${d.hitsGuaranteed}`;
            const acc = d.accuracy === null || d.accuracy === undefined ? "必中" : `${d.accuracy}%`;
            const badge = d.revealed
              ? ""
              : ` <span class="eval-tag eval-tag-warn">推定</span>`;
            return (
              `<tr>` +
              `<td><b>${esc(moveJpFromName(d.move))}</b>${badge}</td>` +
              `<td class="eval-num">${d.min}〜${d.max} (${pctMin}〜${pctMax}%)</td>` +
              `<td class="eval-num">${d.crit}</td>` +
              `<td class="eval-center">${koTxt}</td>` +
              `<td class="eval-num">${acc}</td>` +
              `</tr>`
            );
          })
          .join("");
        return (
          `<div><h3>${esc(title)}</h3>` +
          `<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>技</th><th>ダメージ (割合)</th><th>急所</th><th>確定数</th><th>命中</th></tr></thead><tbody>${trs}</tbody></table></div></div>`
        );
      };
      damageHtml =
        `<div class="eval-grid-2">` +
        renderDmgTable("エンジン厳密ダメージ（自分 → 相手）", rep.damage.mine) +
        renderDmgTable("エンジン厳密ダメージ（相手 → 自分）", rep.damage.theirs) +
        `</div>`;
    }

    // 4. Searched Principal Line
    let lineHtml = "";
    if (rep.line && Array.isArray(rep.line.steps) && rep.line.steps.length > 0) {
      const assumedList = (rep.line.assumed || [])
        .map((m) => {
          const sp = speciesJpFromName(m.species);
          const mvs = (m.moves || []).map(moveJpFromName).join("・");
          return `<li>${esc(sp)}${m.appeared ? "" : "（未登場・推定）"}：${esc(mvs)}</li>`;
        })
        .join("");
      const stepRows = rep.line.steps
        .map((s, idx) => {
          const mAct = s.mine
            ? s.mineTarget
              ? `交代→${speciesJpFromName(s.mineTarget)}`
              : formatActionJp(s.mine)
            : "−";
          const tAct = s.theirs
            ? s.theirsTarget
              ? `交代→${speciesJpFromName(s.theirsTarget)}`
              : formatActionJp(s.theirs)
            : "−";
          const eff = (s.effects || [])
            .map((e) => {
              const who = `${e.mine ? "自" : "相"}${speciesJpFromName(e.species)}`;
              const hpPart =
                e.hpBefore !== e.hpAfter
                  ? `HP ${e.hpBefore}→${e.hpAfter}/${e.maxhp}`
                  : "";
              const stPart =
                e.statusBefore !== e.statusAfter
                  ? `状態 ${STATUS_JA[e.statusBefore] || e.statusBefore}→${
                      STATUS_JA[e.statusAfter] || e.statusAfter
                    }`
                  : "";
              const swPart = e.switchedIn ? "登場" : "";
              return `${who}(${[swPart, hpPart, stPart].filter(Boolean).join(" ")})`;
            })
            .join(" / ");
          return (
            `<tr>` +
            `<td class="eval-center">+${idx + 1}手</td>` +
            `<td>${esc(mAct)}</td>` +
            `<td>${esc(tAct)}</td>` +
            `<td class="eval-num">${formatPercent(s.prob)}</td>` +
            `<td style="white-space:normal">${esc(eff || "変化なし")}${
              s.outcome ? ` <b>[決着:${esc(s.outcome)}]</b>` : ""
            }</td>` +
            `</tr>`
          );
        })
        .join("");
      lineHtml =
        `<h3>探索主変化（Principal Line）</h3>` +
        `<details><summary class="eval-muted">主変化で仮定された相手パーティ構成</summary><ul style="margin:4px 0 6px 18px;font-size:0.84rem">${assumedList}</ul></details>` +
        `<div class="eval-table-wrap"><table class="eval-table"><thead><tr><th>手数</th><th>自分の手</th><th>相手の手</th><th>分岐確率</th><th>盤面変化</th></tr></thead><tbody>${stepRows}</tbody></table></div>`;
    }

    // 5. Belief summary (when blind)
    let beliefHtml = "";
    if (!rep.openInfo && rep.belief && typeof rep.belief === "object") {
      beliefHtml =
        `<details style="margin-top:8px"><summary class="eval-muted">ビリーフ情報（生JSON）</summary>` +
        `<pre class="eval-pre">${esc(JSON.stringify(rep.belief, null, 2))}</pre></details>`;
    }

    return (
      `<div style="margin-top:12px;border-top:2px solid #d4ddd8;padding-top:10px">` +
      `<div class="eval-toolbar">` +
      `<span class="eval-tag eval-tag-info">${rep.openInfo ? "オープン情報解析" : "ブラインド（実戦視点）解析"}</span>` +
      `<span><b>ゲーム値（均衡勝率）：${formatPercent(eqVal)}</b></span>` +
      `<span class="eval-muted">反復数：${(rep.iterations || 0).toLocaleString()} / 視点：${
        rep.side === 0 ? "1P" : "2P"
      } / Turn ${rep.turn}</span>` +
      `</div>` +
      `<h3>行動ランキング（均衡期待値・最悪手下限・均衡混合）</h3>` +
      `<div class="eval-table-wrap"><table class="eval-table">` +
      `<thead><tr><th>候補手</th><th>訪問数</th><th>占有率</th><th>平均勝率</th><th>均衡期待値</th><th>最悪値下限</th><th>均衡混合</th><th>備考</th></tr></thead>` +
      `<tbody>${actRows}</tbody>` +
      `</table></div>` +
      matrixHtml +
      damageHtml +
      lineHtml +
      beliefHtml +
      `</div>`
    );
  }

  function renderReplayAndAnalyzerPanel() {
    if (state.replayLoading) {
      return `<p class="eval-muted">リプレイ局面を展開しています...</p>`;
    }
    if (!state.replayData) {
      return `<p class="eval-muted">リプレイデータを読み込めませんでした。</p>`;
    }
    const rd = state.replayData;
    const scenes = rd.scenes || [];
    if (scenes.length === 0) {
      return `<p class="eval-muted">この対戦に再生可能なラウンドがありません。</p>`;
    }
    const sc = scenes[state.selectedRound] || scenes[0];
    const st = sc.state;
    const p1Name = (rd.meta && rd.meta.p1Name) || "1P";
    const p2Name = (rd.meta && rd.meta.p2Name) || "2P";

    const roundOpts = scenes
      .map((s, idx) => {
        const lbl = s.isPreview
          ? `Round ${idx}（選出画面）`
          : `Round ${idx}（Turn ${s.turn}）`;
        const p1Act = s.played[0] ? formatActionJp(s.played[0], s.state.sides[0].party) : "待機";
        const p2Act = s.played[1] ? formatActionJp(s.played[1], s.state.sides[1].party) : "待機";
        return `<option value="${idx}"${idx === state.selectedRound ? " selected" : ""}>${esc(
          `${lbl}: 1P=${p1Act} / 2P=${p2Act}`
        )}</option>`;
      })
      .join("");

    const renderSideBoard = (sideIdx, title) => {
      const sd = st.sides[sideIdx];
      const conds = (sd.sideConditions || [])
        .map((c) => `${condJp(c.id)}${c.duration ? `(${c.duration}T)` : ""}`)
        .join(" / ");
      const rows = (sd.party || [])
        .map((p, idx) => {
          const isAct = sd.active === idx;
          const status = STATUS_JA[p.status] || p.status;
          const boosts = p.boosts
            ? Object.entries(p.boosts)
                .filter(([, v]) => v !== 0)
                .map(([k, v]) => `${k}${v > 0 ? "+" : ""}${v}`)
                .join(" ")
            : "";
          const vols = (p.volatiles || []).map(condJp).join("・");
          const movesTxt = (p.moves || [])
            .map((m) => `${m.jp}(${m.pp}/${m.maxPp})`)
            .join(" / ");
          return (
            `<div style="padding:5px 0;border-top:1px solid #e5e7eb${
              isAct ? ";background:#eff6ff;padding:6px;border-radius:4px" : ""
            }">` +
            `<div>${isAct ? "<b>▶ [場] " : ""}<b>${esc(p.speciesJp)}</b> Lv.${p.level} ` +
            `<span class="eval-muted">(${esc(p.itemJp || "なし")})</span>` +
            (status ? ` <span class="eval-tag eval-tag-warn">${esc(status)}</span>` : "") +
            `</div>` +
            `<div>${renderHpBarHtml(p.hp, p.maxHp)}</div>` +
            (boosts || vols
              ? `<div class="eval-muted">変化: ${esc([boosts, vols].filter(Boolean).join(" / "))}</div>`
              : "") +
            `<div class="eval-muted" style="font-size:0.78rem">${esc(movesTxt)}</div>` +
            `</div>`
          );
        })
        .join("");

      const playedTxt = sc.played[sideIdx]
        ? formatActionJp(sc.played[sideIdx], sd.party)
        : "（待機）";
      return (
        `<div class="eval-board-side">` +
        `<h4>${esc(title)} — 実選出手: <span class="eval-tag eval-tag-info">${esc(playedTxt)}</span></h4>` +
        (conds ? `<div class="eval-muted" style="margin-bottom:4px">場の状態: ${esc(conds)}</div>` : "") +
        rows +
        `</div>`
      );
    };

    const weatherTxt = st.weather
      ? `天候: ${condJp(st.weather)}${st.weatherDuration ? ` (残${st.weatherDuration}T)` : ""}`
      : "天候: なし";

    const canAnalyzeSide = sc.needsChoice && sc.needsChoice[state.analyzeSide];

    return (
      `<div style="margin-top:8px">` +
      `<div class="eval-toolbar">` +
      `<button type="button" id="btn-round-prev"${state.selectedRound <= 0 ? " disabled" : ""}>◀ 前の局面</button>` +
      `<select id="sel-replay-round">${roundOpts}</select>` +
      `<button type="button" id="btn-round-next"${
        state.selectedRound >= scenes.length - 1 ? " disabled" : ""
      }>次の局面 ▶</button>` +
      `<span class="eval-muted">${esc(weatherTxt)}</span>` +
      `</div>` +
      `<div class="eval-board-grid">` +
      renderSideBoard(0, p1Name) +
      renderSideBoard(1, p2Name) +
      `</div>` +
      (sc.turnLogHtml
        ? `<details><summary class="eval-muted">このラウンドの日本語ログを見る</summary><div class="eval-castle-log" style="margin-top:6px">${sc.turnLogHtml}</div></details>`
        : "") +
      `<div class="eval-card" style="margin-top:12px;background:#f8faf9">` +
      `<h3>局面AI解析（nc2000-analysis-v1：均衡行列・エンジン厳密ダメージ・主変化）</h3>` +
      `<div class="eval-toolbar">` +
      `<label>視点：<select id="sel-an-persp"${state.analyzing ? " disabled" : ""}>` +
      `<option value="0"${state.analyzeSide === 0 ? " selected" : ""}>${esc(p1Name)} (1P)</option>` +
      `<option value="1"${state.analyzeSide === 1 ? " selected" : ""}>${esc(p2Name)} (2P)</option>` +
      `</select></label>` +
      `<label>情報モード：<select id="sel-an-mode"${state.analyzing ? " disabled" : ""}>` +
      `<option value="blind"${!state.analyzeOpenInfo ? " selected" : ""}>ブラインド（実戦視点）</option>` +
      `<option value="open"${state.analyzeOpenInfo ? " selected" : ""}>オープン情報（相手型公開）</option>` +
      `</select></label>` +
      `<label>探索予算：<select id="sel-an-budget"${state.analyzing ? " disabled" : ""}>` +
      `<option value="10000"${state.analyzeBudget === "10000" ? " selected" : ""}>10,000（速い）</option>` +
      `<option value="30000"${state.analyzeBudget === "30000" ? " selected" : ""}>30,000（標準）</option>` +
      `<option value="100000"${state.analyzeBudget === "100000" ? " selected" : ""}>100,000（精密）</option>` +
      `</select></label>` +
      `<button type="button" class="eval-btn-primary" id="btn-run-analyze"${
        state.analyzing || !canAnalyzeSide ? " disabled" : ""
      }>この局面をAI解析</button>` +
      (state.analyzing
        ? `<button type="button" class="eval-btn-danger" id="btn-stop-analyze">解析中止</button>`
        : "") +
      `</div>` +
      (!canAnalyzeSide
        ? `<p class="eval-muted">※選択中のサイドはこのラウンドで行動選択がありません（別サイドまたは別ラウンドを選んでください）。</p>`
        : "") +
      `<div id="eval-analyze-status" class="eval-muted">${esc(state.analyzeProgress)}</div>` +
      (state.analyzeError ? `<div class="eval-banner-err">${esc(state.analyzeError)}</div>` : "") +
      renderAnalysisReportHtml(
        state.analyzeReport,
        st.sides[state.analyzeSide].party,
        st.sides[1 - state.analyzeSide].party
      ) +
      `</div>` +
      `</div>`
    );
  }

  function renderLogsTab() {
    const run = state.run;
    const allGames = run ? run.games : [];

    // Standalone kifu paste box (always available!)
    const kifuBox =
      `<div class="eval-card">` +
      `<h2>棋譜コード (NC2-...) の直接読み込み・局面解析</h2>` +
      `<div class="eval-toolbar">` +
      `<input type="text" id="inp-standalone-kifu" placeholder="NC2-... を貼り付け" value="${esc(
        state.standaloneKifuInput
      )}" style="flex:1;min-width:260px;padding:5px 8px;border:1px solid #b6c4bc;border-radius:5px">` +
      `<button type="button" id="btn-load-kifu">棋譜を展開して解析</button>` +
      `</div>` +
      `</div>`;

    let gameListCard = "";
    if (!run || allGames.length === 0) {
      gameListCard =
        `<div class="eval-card">` +
        `<h2>計測済み対戦ログ一覧</h2>` +
        `<p class="eval-muted">計測結果がまだありません。「計測・結果」で計測を実行するか、右上の「ダンプ読込」から過去の <code>.json</code> / <code>.jsonl</code> を読み込んでください。</p>` +
        `</div>`;
    } else {
      const oppById = new Map(run.opponents.map((o) => [o.id, o]));
      const filtered = allGames.filter((g) => {
        if (state.logFilterOpponentId && g.opponentId !== state.logFilterOpponentId) return false;
        if (state.logFilterSide === "0" && g.playerSide !== 0) return false;
        if (state.logFilterSide === "1" && g.playerSide !== 1) return false;
        if (state.logFilterOutcome !== "all" && g.outcome !== state.logFilterOutcome) return false;
        return true;
      });

      const oppOpts = [`<option value="">すべての相手</option>`]
        .concat(
          run.opponents.map(
            (o) =>
              `<option value="${esc(o.id)}"${
                state.logFilterOpponentId === o.id ? " selected" : ""
              }>${esc(opponentDisplayLabel(o.id))}</option>`
          )
        )
        .join("");

      const rowsHtml = filtered
        .map((g) => {
          const opp = oppById.get(g.opponentId);
          const pSel =
            g.selections && Array.isArray(g.selections.player)
              ? CORE.formatSelectionText(g.selections.player, run.player.sets, speciesJpFromName)
              : "−";
          const oSel =
            g.selections && Array.isArray(g.selections.opponent)
              ? CORE.formatSelectionText(
                  g.selections.opponent,
                  opp ? opp.sets : null,
                  speciesJpFromName
                )
              : "−";
          const isSel = state.selectedGameIndex === g.gameIndex;
          return (
            `<tr class="${isSel ? "is-selected" : ""}">` +
            `<td class="eval-num"><b>#${g.gameIndex + 1}</b></td>` +
            `<td>${esc(opponentDisplayLabel(g.opponentId))}</td>` +
            `<td class="eval-center">${g.playerSide === 1 ? "2P" : "1P"}</td>` +
            `<td class="eval-center">${outcomeTagHtml(g.outcome)}</td>` +
            `<td class="eval-num">${g.turns}T</td>` +
            `<td>${esc(pSel)}</td>` +
            `<td>${esc(oSel)}</td>` +
            `<td class="eval-center">` +
            `<button type="button" data-open-game="${g.gameIndex}">閲覧・解析</button> ` +
            `<button type="button" data-dl-raw="${g.gameIndex}"${
              Array.isArray(g.log) && g.log.length ? "" : " disabled"
            }>.log</button> ` +
            `<button type="button" data-dl-html="${g.gameIndex}">HTML</button>` +
            `</td>` +
            `</tr>`
          );
        })
        .join("");

      gameListCard =
        `<div class="eval-card">` +
        `<h2>計測済み対戦ログ一覧（表示 ${filtered.length} / 全 ${allGames.length} 戦）</h2>` +
        `<div class="eval-toolbar">` +
        `<label>相手：<select id="sel-log-opp">${oppOpts}</select></label>` +
        `<label>席：<select id="sel-log-side">` +
        `<option value="all"${state.logFilterSide === "all" ? " selected" : ""}>両方</option>` +
        `<option value="0"${state.logFilterSide === "0" ? " selected" : ""}>1P</option>` +
        `<option value="1"${state.logFilterSide === "1" ? " selected" : ""}>2P</option>` +
        `</select></label>` +
        `<label>結果：<select id="sel-log-outcome">` +
        `<option value="all"${state.logFilterOutcome === "all" ? " selected" : ""}>すべて</option>` +
        `<option value="win"${state.logFilterOutcome === "win" ? " selected" : ""}>勝</option>` +
        `<option value="loss"${state.logFilterOutcome === "loss" ? " selected" : ""}>負</option>` +
        `<option value="tie"${state.logFilterOutcome === "tie" ? " selected" : ""}>分</option>` +
        `<option value="cap"${state.logFilterOutcome === "cap" ? " selected" : ""}>打切</option>` +
        `</select></label>` +
        `<button type="button" id="btn-dl-filtered-jsonl"${filtered.length === 0 ? " disabled" : ""}>絞り込み分を .jsonl 保存</button>` +
        `</div>` +
        `<div class="eval-table-wrap" style="max-height:300px;overflow-y:auto">` +
        `<table class="eval-table">` +
        `<thead><tr><th>#</th><th>対戦相手</th><th>席</th><th>結果</th><th>ターン</th><th>自分選出</th><th>相手選出</th><th>操作</th></tr></thead>` +
        `<tbody>${rowsHtml}</tbody>` +
        `</table>` +
        `</div>` +
        `</div>`;
    }

    // Selected Game / Standalone Kifu Inspector
    let inspectorCard = "";
    if (state.selectedGameIndex === "kifu") {
      const rawLog =
        state.replayData && Array.isArray(state.replayData.fullLog)
          ? state.replayData.fullLog.join("\n")
          : "";
      inspectorCard =
        `<div class="eval-card">` +
        `<h2>棋譜インスペクタ・局面解析</h2>` +
        `<div class="eval-toolbar">` +
        `<button type="button" class="eval-tab${state.gameViewMode === "replay" ? " is-active" : ""}" data-gview="replay">局面リプレイ＆AI解析</button>` +
        `<button type="button" class="eval-tab${state.gameViewMode === "castle" ? " is-active" : ""}" data-gview="castle">日本語ログ（城形式）</button>` +
        `<button type="button" class="eval-tab${state.gameViewMode === "raw" ? " is-active" : ""}" data-gview="raw">生プロトコルログ</button>` +
        `</div>` +
        (state.gameViewMode === "castle"
          ? `<div class="eval-castle-log">${
              (state.replayData && state.replayData.fullCastleLogHtml) || "ログがありません。"
            }</div>`
          : state.gameViewMode === "raw"
          ? `<pre class="eval-pre">${esc(rawLog)}</pre>`
          : renderReplayAndAnalyzerPanel()) +
        `</div>`;
    } else {
      const g = currentSelectedGame();
      if (g && run) {
        const opp = run.opponents.find((o) => o.id === g.opponentId);
        const pSel =
          g.selections && Array.isArray(g.selections.player)
            ? CORE.formatSelectionText(g.selections.player, run.player.sets, speciesJpFromName)
            : "−";
        const oSel =
          g.selections && Array.isArray(g.selections.opponent)
            ? CORE.formatSelectionText(
                g.selections.opponent,
                opp ? opp.sets : null,
                speciesJpFromName
              )
            : "−";
        const chartSvg = CORE.buildWinRateChartSvg(g.winRateTrace, {
          clickable: true,
          activeRound: state.gameViewMode === "replay" ? state.selectedRound : -1,
        });
        const cacheKey = `${run.id}:${g.gameIndex}`;
        const castleHtml = state.castleHtmlCache.get(cacheKey);
        const rawText = Array.isArray(g.log) ? g.log.join("\n") : "";

        let viewBody = "";
        if (state.gameViewMode === "castle") {
          viewBody = state.castleHtmlLoading
            ? `<p class="eval-muted">日本語ログを生成しています...</p>`
            : castleHtml
            ? `<div class="eval-castle-log">${castleHtml}</div>`
            : `<p class="eval-muted">日本語ログがありません。</p>`;
        } else if (state.gameViewMode === "raw") {
          viewBody =
            `<div class="eval-toolbar">` +
            `<button type="button" id="btn-copy-raw-log">生ログをコピー</button>` +
            `<button type="button" id="btn-dl-cur-raw">生ログ (.log) を保存</button>` +
            `<span class="eval-muted">${Array.isArray(g.log) ? g.log.length : 0} 行（エンジン出力を無加工で保持）</span>` +
            `</div>` +
            `<pre class="eval-pre">${esc(rawText)}</pre>`;
        } else {
          viewBody = renderReplayAndAnalyzerPanel();
        }

        inspectorCard =
          `<div class="eval-card">` +
          `<h2>第${g.gameIndex + 1}戦 — ${esc(opponentDisplayLabel(g.opponentId))} — ${outcomeTagHtml(
            g.outcome
          )}</h2>` +
          `<p class="eval-muted" style="margin:0 0 8px">` +
          `席: <b>${g.playerSide === 1 ? "2P" : "1P"}</b> / ターン: <b>${g.turns}</b> / battleSeed: <span class="eval-mono">${esc(
            g.battleSeed ?? "−"
          )}</span><br>` +
          `自分選出: ${esc(pSel)}<br>相手選出: ${esc(oSel)}` +
          `</p>` +
          `<div class="eval-toolbar">` +
          `<button type="button" id="btn-dl-cur-raw2"${rawText ? "" : " disabled"}>生ログ保存 (.log)</button>` +
          `<button type="button" id="btn-dl-cur-html">この1戦をHTML保存</button>` +
          (g.kifu ? `<button type="button" id="btn-copy-cur-kifu">棋譜コード (NC2) をコピー</button>` : "") +
          `</div>` +
          (chartSvg
            ? `<div style="margin:8px 0 10px"><div class="eval-muted" style="margin-bottom:4px">自分側 推定勝率推移（点をクリックするとそのターンの局面解析へ移動）</div>${chartSvg}</div>`
            : "") +
          `<div class="eval-toolbar">` +
          `<button type="button" class="eval-tab${state.gameViewMode === "castle" ? " is-active" : ""}" data-gview="castle">日本語ログ（城形式）</button>` +
          `<button type="button" class="eval-tab${state.gameViewMode === "raw" ? " is-active" : ""}" data-gview="raw">生プロトコルログ（PS形式）</button>` +
          `<button type="button" class="eval-tab${state.gameViewMode === "replay" ? " is-active" : ""}" data-gview="replay">局面リプレイ＆AI解析</button>` +
          `</div>` +
          viewBody +
          `</div>`;
      }
    }

    return kifuBox + gameListCard + inspectorCard;
  }

  // ---- Main Screen & Wiring ----
  function renderMainScreen(root) {
    setTitle("パーティ強さ計測・ログ解析（AlphaRed）");
    let bodyHtml = "";
    if (!state.ready) {
      bodyHtml = `<div class="eval-card"><p>計測プログラム（WASM）を読み込んでいます...</p></div>`;
    } else if (state.activeTab === "analytics") {
      bodyHtml = renderAnalyticsTab();
    } else if (state.activeTab === "logs") {
      bodyHtml = renderLogsTab();
    } else if (state.activeTab === "opponents") {
      bodyHtml = renderOpponentsBlock(true);
    } else {
      bodyHtml =
        renderPartyBlock() +
        renderSettingsBlock() +
        `<div class="eval-card"><h2>３．計測結果・生ログダンプ</h2><div id="eval-live-area"></div></div>` +
        renderOpponentsBlock(false);
    }

    root.innerHTML =
      `<div class="eval-app">` +
      renderHeaderAndTabs() +
      renderNoticeBanner() +
      bodyHtml +
      `</div>`;

    if (!state.ready) return;

    // Header & tab handlers
    root.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextTab = btn.dataset.tab;
        if (nextTab === state.activeTab) return;
        stopAnalyzeWorker();
        state.activeTab = nextTab;
        if (nextTab === "logs" && state.run && state.run.games.length > 0) {
          if (state.selectedGameIndex === null) {
            state.selectedGameIndex = state.run.games[0].gameIndex;
          }
          const g = currentSelectedGame();
          if (g && state.gameViewMode === "castle") {
            void ensureCastleHtmlForGame(state.run, g);
            return;
          }
        }
        render();
      });
    });

    const histSel = document.getElementById("sel-run-history");
    if (histSel) {
      histSel.addEventListener("change", () => {
        const found = state.runHistory.find((r) => r.id === histSel.value);
        if (found) {
          state.run = found;
          state.selectedGameIndex = found.games.length > 0 ? found.games[0].gameIndex : null;
          state.replayData = null;
          state.analyzeReport = null;
          render();
        }
      });
    }

    const dumpInp = document.getElementById("inp-dump-import");
    if (dumpInp) {
      dumpInp.addEventListener("change", () => {
        const file = dumpInp.files && dumpInp.files[0];
        dumpInp.value = "";
        if (file) void importSavedDumpFile(file);
      });
    }

    // Tab 1 handlers
    if (state.activeTab === "main") {
      renderLiveArea();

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

      const bindClick = (id, fn) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener("click", fn);
      };

      bindClick("btn-eval-saved", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.screen = "EVAL_PD_SAVED";
        render();
      });
      bindClick("btn-eval-import-html", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.importBusy = false;
        state.screen = "EVAL_PD_IMPORT_HTML";
        render();
      });
      bindClick("btn-eval-rental", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.screen = "EVAL_PD_RENTAL";
        render();
      });
      bindClick("btn-eval-paste", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.pasteTextValue =
          state.partyValidation && state.partyValidation.ok
            ? JSON.stringify(state.partyValidation.sets, null, 2)
            : "";
        state.screen = "EVAL_PD_PASTE_TEXT";
        render();
      });
      bindClick("btn-eval-new", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.newAppendMode = false;
        state.newDraftMons = [];
        state.monForm = defaultMonForm();
        state.screen = "EVAL_PD_NEW";
        render();
      });
      bindClick("btn-eval-add-mon", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.newAppendMode = true;
        state.newDraftMons = state.partyMons.slice();
        state.monForm = defaultMonForm();
        state.screen = "EVAL_PD_NEW";
        render();
      });
      bindClick("btn-eval-bulk", () => {
        state.errorMsg = "";
        state.infoMsg = "";
        state.bulkRows = state.partyMons.map((m) => formFromMon(m));
        state.screen = "EVAL_PD_BULK";
        render();
      });
      bindClick("btn-eval-export-party", () => {
        if (!state.partyValidation || !state.partyValidation.ok) return;
        downloadFile(
          "party-sets.json",
          JSON.stringify(state.partyValidation.sets, null, 2) + "\n",
          "application/json;charset=utf-8"
        );
      });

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
          state.workerCount = parseInt(workersSel.value, 10) || autoWorkerCount;
          render();
        });
      }
      const budgetSel = document.getElementById("sel-eval-budget");
      if (budgetSel) {
        budgetSel.addEventListener("change", () => {
          state.budgetPreset = budgetSel.value;
          render();
        });
      }
      const bItersInp = document.getElementById("inp-eval-battle-iters");
      if (bItersInp) {
        bItersInp.addEventListener("change", () => {
          state.customBattleIters = bItersInp.value;
          render();
        });
      }
      const pItersInp = document.getElementById("inp-eval-preview-iters");
      if (pItersInp) {
        pItersInp.addEventListener("change", () => {
          state.customPreviewIters = pItersInp.value;
          render();
        });
      }
      const seedInp = document.getElementById("inp-eval-seed");
      if (seedInp) {
        seedInp.addEventListener("change", () => {
          state.seedInput = seedInp.value;
          render();
        });
        seedInp.addEventListener("input", () => {
          state.seedInput = seedInp.value;
        });
      }

      bindClick("btn-eval-start", () => startNewEvaluation());
      bindClick("btn-eval-resume", () => resumeEvaluation(false));
      bindClick("btn-eval-extend", () => resumeEvaluation(true));
      bindClick("btn-eval-stop", () =>
        stopEvaluation("計測を中止しました。完了した対戦の結果と生ログはそのまま残っています。")
      );
    }

    // Opponent import/export/edit handlers (present on both main and opponents tabs)
    wireOpponentHandlers(root);

    // Tab 2 handlers
    if (state.activeTab === "analytics") {
      const oppSel = document.getElementById("sel-an-opp");
      if (oppSel) {
        oppSel.addEventListener("change", () => {
          state.analyticsOpponentId = oppSel.value;
          render();
        });
      }
      const sideSel = document.getElementById("sel-an-side");
      if (sideSel) {
        sideSel.addEventListener("change", () => {
          state.analyticsSide = sideSel.value;
          render();
        });
      }
    }

    // Tab 3 handlers
    if (state.activeTab === "logs") {
      wireLogsTabHandlers(root);
    }
  }

  function wireOpponentHandlers(root) {
    const oppExportBtn = document.getElementById("btn-opp-export");
    if (oppExportBtn) {
      oppExportBtn.addEventListener("click", () => {
        const json = CORE.exportOpponentDistributionJson(state.opponents);
        downloadFile("evaluate-opponents.json", json, "application/json;charset=utf-8");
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

    const applyWeightsBtn = document.getElementById("btn-opp-apply-weights");
    if (applyWeightsBtn) {
      applyWeightsBtn.addEventListener("click", () => {
        if (state.running) return;
        try {
          const next = state.opponents.map((o, idx) => {
            const inp = root.querySelector(`[data-opp-weight="${idx}"]`);
            const v = inp ? parseFloat(PD0.foldFullwidth(inp.value).trim()) : o.weight * 100;
            if (!Number.isFinite(v) || v < 0) {
              throw new Error(`「${opponentDisplayLabel(o.id)}」の出現比率が不正です。`);
            }
            return { ...o, weight: v };
          });
          state.opponents = CORE.normalizeWeights(next);
          state.usingCustomOpponents = true;
          state.errorMsg = "";
          state.infoMsg = "対戦相手の出現比率を更新しました（合計100%に正規化）。";
          render();
        } catch (err) {
          state.errorMsg = err && err.message ? err.message : String(err);
          render();
        }
      });
    }

    const uniformBtn = document.getElementById("btn-opp-uniform");
    if (uniformBtn) {
      uniformBtn.addEventListener("click", () => {
        if (state.running) return;
        state.opponents = CORE.normalizeWeights(
          state.opponents.map((o) => ({ ...o, weight: 1 }))
        );
        state.usingCustomOpponents = true;
        state.errorMsg = "";
        state.infoMsg = "全対戦相手の出現比率を均等に設定しました。";
        render();
      });
    }

    root.querySelectorAll("[data-opp-only]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.running) return;
        const targetIdx = parseInt(btn.dataset.oppOnly, 10);
        state.opponents = CORE.normalizeWeights(
          state.opponents.map((o, idx) => ({ ...o, weight: idx === targetIdx ? 1 : 0 }))
        );
        state.usingCustomOpponents = true;
        state.errorMsg = "";
        state.infoMsg = `「${opponentDisplayLabel(
          state.opponents[targetIdx].id
        )}」のみを100%に設定しました（ピンポイント計測）。`;
        render();
      });
    });
  }

  function wireLogsTabHandlers(root) {
    const kifuInp = document.getElementById("inp-standalone-kifu");
    if (kifuInp) {
      kifuInp.addEventListener("input", () => {
        state.standaloneKifuInput = kifuInp.value;
      });
    }
    const loadKifuBtn = document.getElementById("btn-load-kifu");
    if (loadKifuBtn) {
      loadKifuBtn.addEventListener("click", () => {
        if (kifuInp) state.standaloneKifuInput = kifuInp.value;
        state.selectedGameIndex = "kifu";
        state.gameViewMode = "replay";
        state.replayData = null;
        state.replayKey = "";
        state.errorMsg = "";
        void loadReplayScenesForCurrent();
      });
    }

    const oppSel = document.getElementById("sel-log-opp");
    if (oppSel) {
      oppSel.addEventListener("change", () => {
        state.logFilterOpponentId = oppSel.value;
        render();
      });
    }
    const sideSel = document.getElementById("sel-log-side");
    if (sideSel) {
      sideSel.addEventListener("change", () => {
        state.logFilterSide = sideSel.value;
        render();
      });
    }
    const ocSel = document.getElementById("sel-log-outcome");
    if (ocSel) {
      ocSel.addEventListener("change", () => {
        state.logFilterOutcome = ocSel.value;
        render();
      });
    }

    const dlFiltJsonl = document.getElementById("btn-dl-filtered-jsonl");
    if (dlFiltJsonl) {
      dlFiltJsonl.addEventListener("click", () => {
        if (!state.run) return;
        const filtered = state.run.games.filter((g) => {
          if (state.logFilterOpponentId && g.opponentId !== state.logFilterOpponentId) return false;
          if (state.logFilterSide === "0" && g.playerSide !== 0) return false;
          if (state.logFilterSide === "1" && g.playerSide !== 1) return false;
          if (state.logFilterOutcome !== "all" && g.outcome !== state.logFilterOutcome) return false;
          return true;
        });
        const subRun = { ...state.run, games: filtered };
        const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
        downloadFile(
          `alphared-gen2-filtered-${stamp}.jsonl`,
          CORE.exportLogsJsonl(subRun),
          "application/x-ndjson;charset=utf-8"
        );
      });
    }

    root.querySelectorAll("[data-open-game]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.openGame, 10);
        if (!state.run || !state.run.gameMap.has(idx)) return;
        stopAnalyzeWorker();
        state.selectedGameIndex = idx;
        state.replayData = null;
        state.replayKey = "";
        state.analyzeReport = null;
        state.analyzeError = "";
        const g = state.run.gameMap.get(idx);
        if (state.gameViewMode === "castle") {
          void ensureCastleHtmlForGame(state.run, g);
        } else if (state.gameViewMode === "replay") {
          void loadReplayScenesForCurrent();
        } else {
          render();
        }
      });
    });

    root.querySelectorAll("[data-dl-raw]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.dlRaw, 10);
        const g = state.run && state.run.gameMap.get(idx);
        if (!g || !Array.isArray(g.log) || !g.log.length) return;
        downloadFile(
          `game-${g.gameIndex + 1}-${g.opponentId}.log`,
          g.log.join("\n") + "\n",
          "text/plain;charset=utf-8"
        );
      });
    });

    root.querySelectorAll("[data-dl-html]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.dlHtml, 10);
        const g = state.run && state.run.gameMap.get(idx);
        if (!g || !state.run) return;
        void exportLogsHtmlForGames(
          state.run,
          [g],
          `game-${g.gameIndex + 1}-${g.opponentId}.html`
        );
      });
    });

    root.querySelectorAll("[data-gview]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.gview;
        state.gameViewMode = mode;
        const g = currentSelectedGame();
        if (mode === "castle" && g && state.run) {
          void ensureCastleHtmlForGame(state.run, g);
        } else if (mode === "replay") {
          void loadReplayScenesForCurrent();
        } else {
          render();
        }
      });
    });

    root.querySelectorAll("[data-jump-round]").forEach((dot) => {
      dot.addEventListener("click", () => {
        const r = parseInt(dot.dataset.jumpRound, 10);
        state.gameViewMode = "replay";
        void loadReplayScenesForCurrent(Number.isFinite(r) ? r : 0);
      });
    });

    const curGame = currentSelectedGame();
    const copyRawBtn = document.getElementById("btn-copy-raw-log");
    if (copyRawBtn && curGame) {
      copyRawBtn.addEventListener("click", async () => {
        const ok = await copyText((curGame.log || []).join("\n"));
        state.infoMsg = ok ? "生プロトコルログをコピーしました。" : "コピーに失敗しました。";
        render();
      });
    }
    const dlRawCur = (id) => {
      const el = document.getElementById(id);
      if (el && curGame) {
        el.addEventListener("click", () => {
          downloadFile(
            `game-${curGame.gameIndex + 1}-${curGame.opponentId}.log`,
            (curGame.log || []).join("\n") + "\n",
            "text/plain;charset=utf-8"
          );
        });
      }
    };
    dlRawCur("btn-dl-cur-raw");
    dlRawCur("btn-dl-cur-raw2");

    const dlCurHtml = document.getElementById("btn-dl-cur-html");
    if (dlCurHtml && curGame && state.run) {
      dlCurHtml.addEventListener("click", () => {
        void exportLogsHtmlForGames(
          state.run,
          [curGame],
          `game-${curGame.gameIndex + 1}-${curGame.opponentId}.html`
        );
      });
    }

    const copyKifuBtn = document.getElementById("btn-copy-cur-kifu");
    if (copyKifuBtn && curGame && curGame.kifu) {
      copyKifuBtn.addEventListener("click", async () => {
        const ok = await copyText(curGame.kifu);
        state.infoMsg = ok ? "棋譜コード（NC2）をコピーしました。" : "コピーに失敗しました。";
        render();
      });
    }

    // Replay & Analyzer controls
    const prevBtn = document.getElementById("btn-round-prev");
    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        stopAnalyzeWorker();
        state.selectedRound = Math.max(0, state.selectedRound - 1);
        state.analyzeReport = null;
        state.analyzeError = "";
        render();
      });
    }
    const nextBtn = document.getElementById("btn-round-next");
    if (nextBtn && state.replayData) {
      nextBtn.addEventListener("click", () => {
        stopAnalyzeWorker();
        state.selectedRound = Math.min(
          state.replayData.scenes.length - 1,
          state.selectedRound + 1
        );
        state.analyzeReport = null;
        state.analyzeError = "";
        render();
      });
    }
    const roundSel = document.getElementById("sel-replay-round");
    if (roundSel) {
      roundSel.addEventListener("change", () => {
        stopAnalyzeWorker();
        state.selectedRound = parseInt(roundSel.value, 10) || 0;
        state.analyzeReport = null;
        state.analyzeError = "";
        render();
      });
    }
    const perspSel = document.getElementById("sel-an-persp");
    if (perspSel) {
      perspSel.addEventListener("change", () => {
        state.analyzeSide = parseInt(perspSel.value, 10) === 1 ? 1 : 0;
        state.analyzeReport = null;
        render();
      });
    }
    const modeSel = document.getElementById("sel-an-mode");
    if (modeSel) {
      modeSel.addEventListener("change", () => {
        state.analyzeOpenInfo = modeSel.value === "open";
        state.analyzeReport = null;
        render();
      });
    }
    const budSel = document.getElementById("sel-an-budget");
    if (budSel) {
      budSel.addEventListener("change", () => {
        state.analyzeBudget = budSel.value;
      });
    }
    const runAnBtn = document.getElementById("btn-run-analyze");
    if (runAnBtn) {
      runAnBtn.addEventListener("click", () => {
        void runPositionAnalysis();
      });
    }
    const stopAnBtn = document.getElementById("btn-stop-analyze");
    if (stopAnBtn) {
      stopAnBtn.addEventListener("click", () => {
        stopAnalyzeWorker();
        state.analyzeError = "解析を中止しました。";
        render();
      });
    }
  }

  // ---- Sub-screens ----
  function renderPasteTextScreen(root) {
    setTitle("PSテキスト / JSON からパーティ読込");
    root.innerHTML =
      `<div class="eval-app">` +
      `<div class="eval-card">` +
      `<h2>PSテキスト / JSON からパーティ読込</h2>` +
      renderNoticeBanner() +
      `<p class="eval-muted">Pokémon Showdown エクスポート形式（例：<code>Snorlax @ Leftovers</code> / <code>Level: 55</code> / <code>- Double-Edge</code>）または <code>PokemonSet[]</code> JSON を貼り付けてください。</p>` +
      `<textarea id="txt-eval-paste" class="eval-textarea" placeholder="Snorlax @ Leftovers\nLevel: 55\n- Double-Edge\n- Curse\n- Rest\n- Sleep Talk">${esc(
        state.pasteTextValue
      )}</textarea>` +
      `<div class="eval-toolbar">` +
      `<button type="button" class="eval-btn-primary" id="btn-paste-apply">読み込む</button>` +
      `<button type="button" id="btn-sub-back">戻る</button>` +
      `</div>` +
      `</div>` +
      `</div>`;

    const ta = document.getElementById("txt-eval-paste");
    document.getElementById("btn-paste-apply").addEventListener("click", async () => {
      const text = ta ? ta.value.trim() : "";
      state.pasteTextValue = text;
      if (!text) {
        state.errorMsg = "テキストまたはJSONを入力してください。";
        render();
        return;
      }
      try {
        let sets = null;
        if (text.startsWith("[") || text.startsWith("{")) {
          const parsed = JSON.parse(text);
          sets = Array.isArray(parsed)
            ? parsed
            : Array.isArray(parsed.sets)
            ? parsed.sets
            : null;
          if (!sets || sets.length === 0) {
            throw new Error("JSON からポケモン配列（sets）を読み込めませんでした。");
          }
        } else {
          const ps = ANALYSIS.parsePsExport(text);
          if (ps.findings.length > 0) {
            throw new Error(ps.findings.map((f) => f.message).join("\n"));
          }
          if (!ps.sets.length) {
            throw new Error("ポケモンが見つかりませんでした。");
          }
          sets = ps.sets;
        }
        const w = await ensureControlWorker();
        const v = await w.request("validateTeam", { format: "sets", data: sets });
        if (!v || !v.ok) {
          throw new Error((v && v.fatalError) || "パーティ検証に失敗しました。");
        }
        state.partyMons = v.sets.map((s, idx) => jsMonFromPokemonSet(s, v.ppups && v.ppups[idx]));
        state.partyPreservedSets = v.sets.slice();
        state.partySourceLabel = "PSテキスト / JSON貼付";
        state.partyValidation = v;
        state.errorMsg = "";
        state.infoMsg = `テキスト／JSON からパーティ（${v.sets.length}匹）を読み込みました。`;
        state.screen = "EVAL_MAIN";
        render();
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

  function renderSavedPartyPicker(root) {
    setTitle("避難所の保存パーティから選ぶ");
    const saved = loadRefugeSavedParties();
    const listHtml =
      saved.length === 0
        ? `<p>避難所に保存されているパーティはまだありません。<br>「保存用ＨＴＭＬから再現」や「PSテキスト / JSON貼付」をお使いください。</p>`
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
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>避難所の保存パーティから選ぶ</h2>` +
      `<p class="eval-muted">計測したいパーティの番号をクリックしてください（避難所側の保存データは変更されません）。</p>` +
      listHtml +
      `<p><input type="button" id="btn-sub-back" value="戻る"></p>` +
      `</div></div>`;

    root.querySelectorAll("[data-pick-saved]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        const idx = parseInt(el.dataset.pickSaved, 10);
        const mons = saved[idx];
        if (!mons) return;
        state.partyMons = mons.map((m) => PD0.normalizeMon(m, VOCAB));
        state.partyPreservedSets = [];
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
          `<b>${esc(r.title)}</b><br>` +
          `<tt><pre>　　<a href="#" data-pick-rental="${idx}">No.${idx + 1}</a> ${esc(line1)}\n` +
          `　　   　${esc(line2)}</pre></tt>`
        );
      })
      .join("");

    root.innerHTML =
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>レンタルパーティから選ぶ</h2>` +
      `<p class="eval-muted">計測したいレンタルパーティの番号をクリックしてください。</p>` +
      listHtml +
      `<p><input type="button" id="btn-sub-back" value="戻る"></p>` +
      `</div></div>`;

    root.querySelectorAll("[data-pick-rental]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        const idx = parseInt(el.dataset.pickRental, 10);
        const r = DATA.rentals[idx];
        if (!r) return;
        state.partyMons = r.mons.map((m) => PD0.normalizeMon(m, VOCAB));
        state.partyPreservedSets = [];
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
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>保存用ＨＴＭＬから再現</h2>` +
      renderNoticeBanner() +
      `<p class="eval-muted">本館の「保存用ＨＴＭＬ表示」または wait2.cgi の画面を保存した HTML ファイルを選択してください（EUC-JP / Shift_JIS / UTF-8 対応）。</p>` +
      `<p><input type="file" id="inp-eval-html-file" accept=".html,.htm,.txt"${
        state.importBusy ? " disabled" : ""
      }></p>` +
      `<p><input type="button" id="btn-sub-back" value="戻る"></p>` +
      `</div></div>`;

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
        state.partyPreservedSets = [];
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
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>${state.editSlot + 1}匹目　${esc(sp ? sp.jp : m.speciesId)}の変更</h2>` +
      renderNoticeBanner() +
      `<form id="form-eval-edit-mon">` +
      renderMonInputFields(state.monForm) +
      `<div class="eval-toolbar"><input type="submit" class="eval-btn-primary" value="ＯＫ"><input type="button" id="btn-sub-back" value="戻る"></div>` +
      `</form>` +
      `</div></div>`;

    document.getElementById("form-eval-edit-mon").addEventListener("submit", (e) => {
      e.preventDefault();
      state.monForm = readMonInputFields(e.target);
      try {
        const updated = monFromForm(state.monForm);
        state.partyMons[state.editSlot] = updated;
        if (Array.isArray(state.partyPreservedSets) && state.editSlot < state.partyPreservedSets.length) {
          state.partyPreservedSets[state.editSlot] = null;
        }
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
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>ポケモンデータ入力（${slotNo}匹目）</h2>` +
      renderNoticeBanner() +
      `<form id="form-eval-new">` +
      renderMonInputFields(state.monForm) +
      `<div class="eval-toolbar"><input type="submit" class="eval-btn-primary" value="ＯＫ"><input type="button" id="btn-sub-back" value="戻る"></div>` +
      `</form>` +
      `</div></div>`;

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
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>入力データの確認</h2>` +
      renderNoticeBanner() +
      `<tt><pre>ＬＶ ${parsed.level}　種族 ${esc(PD0.padCastle(sp.jp, 10))}　　　　　　ポイントアップ\n` +
      `${mvLines}\n` +
      `アイテム ${esc(PD0.padCastle(itemJp, 16))}　努力値 ${parsed.dos.join(",")}　個体値 ${esc(
        parsed.ko
      )}</pre></tt>` +
      `<div class="eval-toolbar">` +
      (canAddMore ? `<input type="button" class="eval-btn-primary" id="btn-eval-next-mon" value="決定（次を入力）">` : "") +
      `<input type="button" id="btn-eval-finish-party" value="完了">` +
      `</div><hr>` +
      `<form id="form-eval-recheck">` +
      renderMonInputFields(state.monForm) +
      `<div class="eval-toolbar"><input type="submit" value="修正を再確認"></div>` +
      `</form>` +
      `</div></div>`;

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
      if (state.newAppendMode && Array.isArray(state.partyPreservedSets)) {
        while (state.partyPreservedSets.length < nextList.length) {
          state.partyPreservedSets.push(null);
        }
      } else {
        state.partyPreservedSets = [];
      }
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
          `<tr>` +
          `<td><input type="text" name="LV${i}" size="3" maxlength="3" value="${esc(r.lv)}"></td>` +
          `<td><input type="text" name="SYU${i}" size="10" maxlength="14" value="${esc(r.syu)}"></td>` +
          [0, 1, 2, 3]
            .map(
              (m) =>
                `<td><input type="text" name="WAZA${i}_${m}" size="13" maxlength="16" value="${esc(
                  r.waza[m]
                )}"></td>`
            )
            .join("") +
          `<td><input type="text" name="ITEM${i}" size="13" maxlength="16" value="${esc(r.item)}"></td>` +
          `<td><input type="text" name="KO${i}" size="4" maxlength="4" value="${esc(r.ko)}"></td>` +
          `</tr>`
      )
      .join("\n");

    root.innerHTML =
      `<div class="eval-app"><div class="eval-card">` +
      `<h2>パーティの一括変更</h2>` +
      renderNoticeBanner() +
      `<form id="form-eval-bulk">` +
      `<div class="eval-table-wrap"><table class="eval-table">` +
      `<thead><tr><th>LV</th><th>種族</th><th>技1</th><th>技2</th><th>技3</th><th>技4</th><th>アイテム</th><th>個体値</th></tr></thead>` +
      `<tbody>${rowsHtml}</tbody>` +
      `</table></div>` +
      `<div class="eval-toolbar">` +
      (state.bulkRows.length < 6 ? `<input type="button" id="btn-bulk-add" value="追加">` : "") +
      `<input type="button" class="eval-btn-primary" id="btn-bulk-apply" value="変更を反映">` +
      `<input type="button" id="btn-sub-back" value="戻る">` +
      `</div>` +
      `</form>` +
      `</div></div>`;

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
        state.partyPreservedSets = [];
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
        `<div class="eval-app"><div class="eval-card">` +
        `<h2>パーティ強さ計測（AlphaRed）</h2>` +
        `<div class="eval-banner-err">ERROR! ${esc(state.bootError)}</div>` +
        urlBlock +
        `<p><input type="button" id="btn-eval-reload" value="再読み込み"></p>` +
        `</div></div>`;
      const reloadBtn = document.getElementById("btn-eval-reload");
      if (reloadBtn) reloadBtn.addEventListener("click", () => location.reload());
      return;
    }

    if (state.screen === "EVAL_PD_SAVED") return renderSavedPartyPicker(root);
    if (state.screen === "EVAL_PD_RENTAL") return renderRentalPicker(root);
    if (state.screen === "EVAL_PD_IMPORT_HTML") return renderImportHtmlScreen(root);
    if (state.screen === "EVAL_PD_PASTE_TEXT") return renderPasteTextScreen(root);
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
      stopAnalyzeWorker();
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
