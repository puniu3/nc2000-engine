// Fail-loud WASM battle backend: runs real nc2000-engine + nc2000-bot in a Web Worker.
// Never falls back silently to a mock engine; surfaces explicit Japanese environment diagnostics.
(function (root) {
  const PUBLIC_URL = "https://puniu3.github.io/nc2000-engine/";
  const EXPECTED_SCHEMA_VERSION = 5;

  // 0 = embedded production live-search.json / search-profiles.json full-power config
  // (adaptive battle cap 1,000,000 + unknownPreview 1,500,000 + blind c = 0.4).
  const DEFAULT_BATTLE_ITERS = 0;
  const DEFAULT_PREVIEW_ITERS = 0;

  const TIMEOUT_MS = {
    warmup: 45000,
    newMatch: 30000,
    selectTeams: 120000,
    submitOption: 120000,
    getTurnLogs: 15000,
    closeMatch: 5000,
  };

  const REMATCH_LOG_STORAGE_KEY = "nc2000_refuge_rematch_logs_v1";
  const MAX_REMATCH_ENTRIES = 8;
  const MAX_REMATCH_LOG_LINES = 800;
  const MAX_REMATCH_ENTRY_CHARS = 65536;

  // Anonymous match-result + PS protocol log collection via Google Forms.
  // Contains zero personal data (no trainer name or nicknames; protocol log uses P1/P2 + species IDs).
  const MATCH_LOG_FORM = {
    url: "https://docs.google.com/forms/d/e/1FAIpQLSenFHoIT8wglLQyoFjRYdu0Oc3h1d3rmnGujaNJ0MZwmlUTkg/formResponse",
    fields: {
      winner: "entry.1217650500",
      turn: "entry.1188634987",
      log: "entry.2005065330",
    },
    allowedHost: "puniu3.github.io",
    maxLogChars: 28000,
    maxKeepaliveBytes: 60000,
  };

  function normalizeMatchWinner(raw) {
    if (raw === "BOT" || raw === "PLAYER" || raw === "DRAW") return raw;
    return "DRAW";
  }

  function buildMatchLogText(snap, protocolLog) {
    const epoch = snap && snap.policyEpoch !== undefined ? String(snap.policyEpoch) : "";
    const rematch = snap && snap.rematchActive ? 1 : 0;
    const header = `# policyEpoch=${epoch} rematch=${rematch}`;
    const body = Array.isArray(protocolLog) && protocolLog.length > 0 ? protocolLog.join("\n") : "";
    const full = body ? `${header}\n${body}` : header;
    if (full.length <= MATCH_LOG_FORM.maxLogChars) return full;
    const suffix = "\n...[truncated]";
    return full.slice(0, MATCH_LOG_FORM.maxLogChars - suffix.length) + suffix;
  }

  function reportFinishedMatch(snap, protocolLog) {
    try {
      if (!snap || snap.phase !== "FINISHED") return false;
      if (snap.customBotTeam) return false;
      if (typeof location === "undefined" || location.hostname !== MATCH_LOG_FORM.allowedHost) {
        return false;
      }
      if (typeof fetch !== "function" || typeof URLSearchParams !== "function") {
        return false;
      }
      const params = new URLSearchParams();
      params.set(MATCH_LOG_FORM.fields.winner, normalizeMatchWinner(snap.winner));
      params.set(MATCH_LOG_FORM.fields.turn, String(Math.max(0, Math.floor(Number(snap.turn) || 0))));
      params.set(MATCH_LOG_FORM.fields.log, buildMatchLogText(snap, protocolLog));
      const opts = {
        method: "POST",
        mode: "no-cors",
        body: params,
      };
      if (params.toString().length <= MATCH_LOG_FORM.maxKeepaliveBytes) {
        opts.keepalive = true;
      }
      Promise.resolve(fetch(MATCH_LOG_FORM.url, opts)).catch(() => {});
      return true;
    } catch (_) {
      return false;
    }
  }

  // Index only the engine's public player preview. Preserve duplicates and
  // ignore slot order. Rust validates each candidate against the live roster.
  function rematchKey(lines) {
    if (!Array.isArray(lines) || !lines.every(line => typeof line === "string")) return null;
    const roster = lines.filter(line => line.startsWith("|poke|p2|")).sort();
    return roster.length >= 3 && roster.length <= 6 ? JSON.stringify(roster) : null;
  }

  function readRematchMap() {
    const map = new Map();
    try {
      const parsed = JSON.parse(localStorage.getItem(REMATCH_LOG_STORAGE_KEY));
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return map;
      // Reindex legacy name-keyed entries from the logs themselves. On the
      // next successful save the old names disappear from storage.
      for (const entry of Object.values(parsed)) {
        if (!entry || !Array.isArray(entry.lines)) continue;
        const lines = entry.lines.slice(0, MAX_REMATCH_LOG_LINES);
        const key = rematchKey(lines);
        if (!key || JSON.stringify(lines).length > MAX_REMATCH_ENTRY_CHARS) continue;
        const ts = Number.isFinite(entry.ts) ? entry.ts : 0;
        if (!map.has(key) || ts >= map.get(key).ts) map.set(key, { ts, lines });
      }
    } catch (_) {
      // Storage may be unavailable in this browser context.
    }
    return map;
  }

  function recentRematches(map) {
    return [...map].sort((a, b) => b[1].ts - a[1].ts).slice(0, MAX_REMATCH_ENTRIES);
  }

  function saveRematchLog(lines) {
    const key = rematchKey(lines);
    if (!key) return;
    try {
      const capped = lines.slice(0, MAX_REMATCH_LOG_LINES);
      if (JSON.stringify(capped).length > MAX_REMATCH_ENTRY_CHARS) return;
      const map = readRematchMap();
      // Keep this write first even if timestamps tie or the device clock moved back.
      map.delete(key);
      const recent = recentRematches(map).slice(0, MAX_REMATCH_ENTRIES - 1);
      const ts = Math.max(Date.now(), recent[0]?.[1].ts || 0);
      recent.unshift([key, { ts, lines: capped }]);
      localStorage.setItem(REMATCH_LOG_STORAGE_KEY, JSON.stringify(Object.fromEntries(recent)));
    } catch (_) {
      // Rematch log persistence is best-effort; never interrupt battle on quota limits.
    }
  }

  function makeBackendError(code, message, fatal, remedyUrl) {
    const err = new Error(message);
    err.code = code;
    err.fatal = Boolean(fatal);
    if (remedyUrl) err.remedyUrl = remedyUrl;
    return err;
  }

  function checkEnvironment() {
    if (typeof location !== "undefined" && location.protocol === "file:") {
      return {
        ok: false,
        code: "FILE_PROTOCOL",
        message: "保存したHTMLファイルを直接開いているため動作しません。公開ページからアクセスしてください。",
        remedyUrl: PUBLIC_URL,
      };
    }
    if (typeof WebAssembly === "undefined" || typeof WebAssembly.instantiate !== "function") {
      return {
        ok: false,
        code: "NO_WASM",
        message:
          "お使いのブラウザは必要な機能（WebAssembly）に対応していません。Chrome・Safari・Edge・Firefox の最新版で開き直してください。",
      };
    }
    if (typeof Worker === "undefined") {
      return {
        ok: false,
        code: "NO_WORKER",
        message:
          "お使いのブラウザはバックグラウンド処理に対応していません。LINE・X（Twitter）等のアプリ内ブラウザではなく、Chrome・Safari 等の最新版で開き直してください。",
      };
    }
    return { ok: true };
  }

  function formatRuntimeError(rawMsg, code, fatal) {
    const msg = String(rawMsg || "");
    if (code === "TIMEOUT") {
      return "処理がタイムアウトしました。お使いの端末が混雑しているか、ブラウザ処理が停止した可能性があります。他のタブを閉じてページを再読み込みしてください。";
    }
    if (fatal) {
      if (/out of memory|memory|allocation|oom/i.test(msg)) {
        return "端末のメモリ不足により対戦を継続できませんでした。他のタブやアプリを閉じてから、ページを再読み込みしてやり直してください。";
      }
      return "お使いのブラウザ環境で処理異常が発生したため対戦を継続できませんでした。Chrome・Safari 等の最新版でページを再読み込みしてやり直してください。";
    }
    return msg || "処理に失敗しました。ページを再読み込みしてやり直してください。";
  }

  let worker = null;
  let helperWorkers = [];
  let generation = 0;
  let nextId = 1;
  let nextMatchId = 1;
  let activeMatchId = 0;
  const pending = new Map();
  let warmupPromise = null;
  let backendStatus = { mode: "init", code: "INIT", message: "", detail: "" };

  function targetSearchWorkerCount() {
    if (typeof MessageChannel !== "function") return 1;
    const hc =
      typeof navigator !== "undefined" && Number.isFinite(navigator.hardwareConcurrency)
        ? Math.floor(navigator.hardwareConcurrency)
        : 1;
    return Math.min(16, Math.max(1, hc));
  }

  function terminateHelpers() {
    for (let i = 0; i < helperWorkers.length; i++) {
      try {
        helperWorkers[i].terminate();
      } catch (_) {}
    }
    helperWorkers = [];
  }

  function attachSearchHelpers(mainWorker, myGen) {
    const total = targetSearchWorkerCount();
    if (total <= 1 || !mainWorker || myGen !== generation) return 1;
    const ports = [];
    const spawned = [];
    try {
      for (let i = 1; i < total; i++) {
        const helper = new Worker("./search-worker.js", { type: "module" });
        const ch = new MessageChannel();
        helper.onerror = () => {
          try {
            helper.terminate();
          } catch (_) {}
        };
        helper.postMessage({ type: "initPort", index: i, port: ch.port2 }, [ch.port2]);
        spawned.push(helper);
        ports.push(ch.port1);
      }
      mainWorker.postMessage({ type: "attachHelpers", count: ports.length, ports }, ports);
      helperWorkers = spawned;
      return 1 + ports.length;
    } catch (_) {
      for (let i = 0; i < spawned.length; i++) {
        try {
          spawned[i].terminate();
        } catch (_) {}
      }
      for (let i = 0; i < ports.length; i++) {
        try {
          ports[i].close();
        } catch (_) {}
      }
      return 1;
    }
  }

  function resetWorker(code, userMessage, updateStatus) {
    generation++;
    terminateHelpers();
    if (worker) {
      try {
        worker.terminate();
      } catch (_) {}
      worker = null;
    }
    warmupPromise = null;
    const err = makeBackendError(code || "WORKER_RESET", userMessage, true);
    for (const entry of pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(err);
    }
    pending.clear();
    if (updateStatus !== false) {
      backendStatus = {
        mode: "error",
        code: code || "WORKER_RESET",
        message: userMessage,
        detail: code || "WORKER_RESET",
      };
    }
  }

  function callWorker(type, payload, expectedGen) {
    const callGen = expectedGen !== undefined ? expectedGen : generation;
    return new Promise((resolve, reject) => {
      if (!worker || callGen !== generation) {
        reject(
          makeBackendError(
            "WORKER_NOT_READY",
            "対戦プログラムが起動していません。ページを再読み込みしてください。",
            true
          )
        );
        return;
      }
      const id = nextId++;
      const timeoutMs = TIMEOUT_MS[type] || 60000;
      const timer = setTimeout(() => {
        if (!pending.has(id)) return;
        pending.delete(id);
        const msg =
          type === "warmup"
            ? "対戦プログラムの読み込みがタイムアウトしました。通信環境をご確認のうえ、ページを再読み込みしてください。"
            : formatRuntimeError("timeout", "TIMEOUT", true);
        if (callGen === generation) {
          resetWorker("TIMEOUT", msg, true);
        }
        reject(makeBackendError("TIMEOUT", msg, true));
      }, timeoutMs);

      pending.set(id, { resolve, reject, timer, type, gen: callGen });
      try {
        worker.postMessage({ id, type, payload });
      } catch (err) {
        clearTimeout(timer);
        pending.delete(id);
        const msg = formatRuntimeError(err && err.message ? err.message : String(err), "POST_ERROR", true);
        if (callGen === generation) {
          resetWorker("POST_ERROR", msg, true);
        }
        reject(makeBackendError("POST_ERROR", msg, true));
      }
    });
  }

  function initWorker() {
    const env = checkEnvironment();
    if (!env.ok) {
      backendStatus = {
        mode: "error",
        code: env.code,
        message: env.message,
        remedyUrl: env.remedyUrl || "",
        detail: env.code,
      };
      return Promise.resolve(backendStatus);
    }
    if (warmupPromise) return warmupPromise;

    const myGen = ++generation;
    backendStatus = { mode: "init", code: "INIT", message: "", detail: "" };
    warmupPromise = new Promise((resolve) => {
      let currentWorker;
      try {
        currentWorker = new Worker("./worker.js", { type: "module" });
        worker = currentWorker;
      } catch (err) {
        worker = null;
        warmupPromise = null;
        backendStatus = {
          mode: "error",
          code: "WORKER_CONSTRUCT_FAILED",
          message:
            "お使いのブラウザ環境では対戦プログラムを起動できませんでした。Chrome・Safari・Edge・Firefox の最新版で開き直してください。",
          detail: String(err),
        };
        resolve(backendStatus);
        return;
      }

      currentWorker.onmessage = (ev) => {
        if (myGen !== generation) return;
        const data = ev && ev.data ? ev.data : {};
        if (data.id === undefined && data.fatal) {
          const formatted = formatRuntimeError(data.error, "WASM_FATAL", true);
          resetWorker("WASM_FATAL", formatted, true);
          return;
        }
        const entry = pending.get(data.id);
        if (!entry) return;
        clearTimeout(entry.timer);
        pending.delete(data.id);
        if (data.ok) {
          entry.resolve(data.result);
        } else {
          const fatal = Boolean(data.fatal);
          const formatted = formatRuntimeError(data.error, fatal ? "WASM_FATAL" : "WASM_ERROR", fatal);
          if (fatal) {
            resetWorker("WASM_FATAL", formatted, true);
          }
          entry.reject(makeBackendError(fatal ? "WASM_FATAL" : "WASM_ERROR", formatted, fatal));
        }
      };

      const onFatalWorkerEvent = (code, rawMsg) => {
        if (myGen !== generation) return;
        const msg =
          backendStatus.mode === "init"
            ? "対戦プログラムの読み込みに失敗しました。通信環境やコンテンツブロッカーの設定をご確認のうえ、Chrome・Safari 等の最新版でページを再読み込みしてください。"
            : formatRuntimeError(rawMsg || "worker crashed", code, true);
        resetWorker(code, msg, true);
        resolve(backendStatus);
      };

      currentWorker.onerror = (ev) => {
        const msg = ev && ev.message ? ev.message : "worker load/runtime error";
        onFatalWorkerEvent("WORKER_ERROR", msg);
      };

      currentWorker.onmessageerror = () => {
        onFatalWorkerEvent("WORKER_MESSAGE_ERROR", "worker message deserialization error");
      };

      callWorker("warmup", {}, myGen)
        .then((info) => {
          if (myGen !== generation) {
            resolve(backendStatus);
            return;
          }
          if (
            !info ||
            !info.ok ||
            info.schemaVersion !== EXPECTED_SCHEMA_VERSION ||
            info.workerSchemaVersion !== EXPECTED_SCHEMA_VERSION
          ) {
            const msg =
              "ブラウザに古いデータが残っているため起動できません。ページの再読み込み（キャッシュ消去・スーパーリロード）を行ってください。";
            resetWorker("SCHEMA_MISMATCH", msg, true);
            resolve(backendStatus);
            return;
          }
          const searchWorkers = attachSearchHelpers(currentWorker, myGen);
          backendStatus = {
            mode: "wasm",
            code: "READY",
            message: "",
            policyEpoch: info.policyEpoch || "",
            castlePolicyEpoch: info.castlePolicyEpoch || "",
            schemaVersion: info.schemaVersion,
            searchWorkers,
            detail: `${info.policyEpoch || "wasm"} (${searchWorkers}T)`,
          };
          console.info("[refuge] WASM ready:", { ...info, searchWorkers });
          resolve(backendStatus);
        })
        .catch((err) => {
          if (myGen !== generation) {
            resolve(backendStatus);
            return;
          }
          const msg =
            err && err.code === "TIMEOUT"
              ? err.message
              : "対戦プログラムの読み込みに失敗しました。通信環境やコンテンツブロッカーの設定をご確認のうえ、Chrome・Safari 等の最新版でページを再読み込みしてください。";
          resetWorker(err && err.code ? err.code : "WARMUP_FAILED", msg, true);
          resolve(backendStatus);
        });
    });
    return warmupPromise;
  }

  function retryWarmup() {
    resetWorker("RETRY", "再初期化中", false);
    return initWorker();
  }

  function randomSeedPair() {
    const arr = new Uint32Array(2);
    if (typeof crypto !== "undefined" && crypto.getRandomValues) {
      crypto.getRandomValues(arr);
    } else {
      arr[0] = (Math.random() * 0xffffffff) >>> 0;
      arr[1] = (Date.now() & 0xffffffff) >>> 0;
    }
    return [arr[0], arr[1]];
  }

  async function createMatch(botName, playerName, playerMons, botSelection) {
    const st = await initWorker();
    if (st.mode !== "wasm" || !worker) {
      throw makeBackendError(
        st.code || "ENV_UNSUPPORTED",
        st.message ||
          "お使いのブラウザ環境では対戦を開始できません。Chrome・Safari 等の最新版でページを再読み込みしてください。",
        true,
        st.remedyUrl
      );
    }

    const matchId = nextMatchId++;
    activeMatchId = matchId;
    const myGen = generation;
    const [seedLo, seedHi] = randomSeedPair();
    let botMons = null;
    let botTeamId = null;
    if (Array.isArray(botSelection) && botSelection.length > 0) {
      botMons = botSelection;
    } else if (botSelection && typeof botSelection === "object") {
      if (Array.isArray(botSelection.botMons) && botSelection.botMons.length > 0) {
        botMons = botSelection.botMons;
      } else if (typeof botSelection.botTeamId === "string" && botSelection.botTeamId.trim()) {
        botTeamId = botSelection.botTeamId.trim();
      }
    }
    const hasCustomBotTeam = Boolean(botMons || botTeamId);
    const rematchHistory = recentRematches(readRematchMap()).map(([, entry]) => entry.lines);
    const res = await callWorker(
      "newMatch",
      {
        matchId,
        botName,
        playerName,
        playerMons,
        botMons,
        botTeamId,
        seedLo,
        seedHi,
        battleIters: DEFAULT_BATTLE_ITERS,
        previewIters: DEFAULT_PREVIEW_ITERS,
        rematchHistory,
      },
      myGen
    );
    if (res.rematchInstalled) {
      console.info("[refuge] prior-match observer installed for rematch belief");
    }

    let currentSnap = res.snapshot;
    let cachedFinalTurnLogs = null;
    let matchReported = false;
    let closed = false;

    return {
      mode: "wasm",
      getSnapshot: () => currentSnap,
      async selectTeams(order0Based) {
        if (closed || matchId !== activeMatchId) {
          throw makeBackendError("SESSION_CLOSED", "この対戦は終了しています。", false);
        }
        const order1Based = order0Based.map((i) => i + 1);
        const out = await callWorker("selectTeams", { matchId, order1Based }, myGen);
        currentSnap = out.snapshot;
        cachedFinalTurnLogs = null;
        console.info(
          `[refuge] preview thinkMs=${out.thinkMs} ponderedIters=${out.ponderedIters || 0} rematchActive=${Boolean(currentSnap.rematchActive)}`
        );
        return currentSnap;
      },
      async submitPlayerOption(optionValue) {
        if (closed || matchId !== activeMatchId) {
          throw makeBackendError("SESSION_CLOSED", "この対戦は終了しています。", false);
        }
        const out = await callWorker("submitOption", { matchId, optionValue }, myGen);
        currentSnap = out.snapshot;
        cachedFinalTurnLogs = null;
        if (out.protocolLog) {
          saveRematchLog(out.protocolLog);
        }
        if (currentSnap && currentSnap.phase === "FINISHED" && !matchReported) {
          matchReported = true;
          if (!hasCustomBotTeam && !currentSnap.customBotTeam) {
            reportFinishedMatch(currentSnap, out.protocolLog);
          }
        }
        console.info(
          `[refuge] turn=${currentSnap.turn} thinkMs=${out.thinkMs} ponderedIters=${out.ponderedIters || 0} rematchActive=${Boolean(currentSnap.rematchActive)}`
        );
        return currentSnap;
      },
      async getTurnLogs() {
        if (cachedFinalTurnLogs) return cachedFinalTurnLogs;
        if (closed || matchId !== activeMatchId) return [];
        const out = await callWorker("getTurnLogs", { matchId }, myGen);
        const logs = Array.isArray(out.turnLogs) ? out.turnLogs : [];
        if (currentSnap && currentSnap.phase === "FINISHED") {
          cachedFinalTurnLogs = logs;
        }
        return logs;
      },
      async close() {
        if (closed) return;
        closed = true;
        if (matchId !== activeMatchId) return;
        if (worker && myGen === generation) {
          try {
            await callWorker("closeMatch", { matchId }, myGen);
          } catch (_) {}
        }
      },
    };
  }

  root.RefugeBackend = {
    PUBLIC_URL,
    EXPECTED_SCHEMA_VERSION,
    checkEnvironment,
    warmup: initWorker,
    retryWarmup,
    getStatus: () => backendStatus,
    createMatch,
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
