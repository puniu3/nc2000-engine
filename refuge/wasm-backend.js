// Unified async battle backend: runs real nc2000-engine + nc2000-bot WASM in a Web Worker,
// falling back to mock-engine.js only when opened directly over file:// without HTTP.
(function (root) {
  // 0 = use embedded production live-search.json / search-profiles.json full-power config
  // (adaptive battle cap 243,000 + unknownPreview 720,000 + blind c = 0.4).
  const DEFAULT_BATTLE_ITERS = 0;
  const DEFAULT_PREVIEW_ITERS = 0;
  const REMATCH_LOG_STORAGE_KEY = "nc2000_refuge_rematch_logs_v1";
  const MAX_REMATCH_ENTRIES = 8;

  function normPlayerKey(name) {
    return String(name || "").trim().toLowerCase() || "__default__";
  }

  function loadRematchLog(playerName) {
    try {
      const raw = localStorage.getItem(REMATCH_LOG_STORAGE_KEY);
      if (!raw) return null;
      const map = JSON.parse(raw);
      if (!map || typeof map !== "object") return null;
      const entry = map[normPlayerKey(playerName)];
      return entry && Array.isArray(entry.lines) && entry.lines.length > 0 ? entry.lines : null;
    } catch (_) {
      return null;
    }
  }

  function saveRematchLog(playerName, lines) {
    if (!Array.isArray(lines) || lines.length === 0) return;
    try {
      let map = {};
      const raw = localStorage.getItem(REMATCH_LOG_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") map = parsed;
      }
      const key = normPlayerKey(playerName);
      map[key] = { ts: Date.now(), lines };
      const keys = Object.keys(map);
      if (keys.length > MAX_REMATCH_ENTRIES) {
        keys
          .sort((a, b) => (map[a].ts || 0) - (map[b].ts || 0))
          .slice(0, keys.length - MAX_REMATCH_ENTRIES)
          .forEach((k) => delete map[k]);
      }
      localStorage.setItem(REMATCH_LOG_STORAGE_KEY, JSON.stringify(map));
    } catch (_) {}
  }

  let worker = null;
  let nextId = 1;
  const pending = new Map();
  let warmupPromise = null;
  let backendStatus = { mode: "init", detail: "" };

  function callWorker(type, payload) {
    return new Promise((resolve, reject) => {
      if (!worker) {
        reject(new Error("WASM worker not initialized"));
        return;
      }
      const id = nextId++;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, type, payload });
    });
  }

  function initWorker() {
    if (typeof Worker === "undefined" || (typeof location !== "undefined" && location.protocol === "file:")) {
      backendStatus = { mode: "mock", detail: "file:// fallback" };
      return Promise.resolve(backendStatus);
    }
    if (warmupPromise) return warmupPromise;
    warmupPromise = new Promise((resolve) => {
      try {
        worker = new Worker("./worker.js", { type: "module" });
      } catch (err) {
        worker = null;
        backendStatus = { mode: "mock", detail: String(err) };
        resolve(backendStatus);
        return;
      }

      worker.onmessage = (ev) => {
        const { id, ok, result, error } = ev.data || {};
        const entry = pending.get(id);
        if (!entry) return;
        pending.delete(id);
        if (ok) entry.resolve(result);
        else entry.reject(new Error(error || "worker error"));
      };

      worker.onerror = (ev) => {
        const msg = ev && ev.message ? ev.message : "worker load error";
        for (const entry of pending.values()) entry.reject(new Error(msg));
        pending.clear();
        worker = null;
        backendStatus = { mode: "mock", detail: msg };
        resolve(backendStatus);
      };

      callWorker("warmup", {})
        .then((info) => {
          backendStatus = {
            mode: "wasm",
            policyEpoch: info.policyEpoch || "",
            castlePolicyEpoch: info.castlePolicyEpoch || "",
            detail: `${info.policyEpoch || "wasm"}`,
          };
          console.info("[refuge] WASM ready:", info);
          resolve(backendStatus);
        })
        .catch((err) => {
          console.warn("[refuge] WASM unavailable, falling back to mock:", err);
          if (worker) {
            try {
              worker.terminate();
            } catch (_) {}
            worker = null;
          }
          backendStatus = { mode: "mock", detail: String(err) };
          resolve(backendStatus);
        });
    });
    return warmupPromise;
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

  async function createMatch(botName, playerName, playerMons, vocab, pd0, data) {
    const st = await initWorker();
    if (st.mode === "wasm" && worker) {
      const [seedLo, seedHi] = randomSeedPair();
      const prevProtocolLog = loadRematchLog(playerName);
      const res = await callWorker("newMatch", {
        botName,
        playerName,
        playerMons,
        seedLo,
        seedHi,
        battleIters: DEFAULT_BATTLE_ITERS,
        previewIters: DEFAULT_PREVIEW_ITERS,
        prevProtocolLog,
      });
      if (res.rematchInstalled) {
        console.info("[refuge] prior-match observer installed for rematch belief");
      }
      let currentSnap = res.snapshot;
      return {
        mode: "wasm",
        getSnapshot: () => currentSnap,
        async selectTeams(order0Based) {
          const order1Based = order0Based.map((i) => i + 1);
          const out = await callWorker("selectTeams", { order1Based });
          currentSnap = out.snapshot;
          console.info(
            `[refuge] preview thinkMs=${out.thinkMs} rematchActive=${Boolean(currentSnap.rematchActive)}`
          );
          return currentSnap;
        },
        async submitPlayerOption(optionValue) {
          const out = await callWorker("submitOption", { optionValue });
          currentSnap = out.snapshot;
          if (out.protocolLog) {
            saveRematchLog(playerName, out.protocolLog);
          }
          console.info(
            `[refuge] turn=${currentSnap.turn} thinkMs=${out.thinkMs} rematchActive=${Boolean(currentSnap.rematchActive)}`
          );
          return currentSnap;
        },
      };
    }

    // Fallback to mock-engine.js
    const rentalPick = data.rentals[Math.floor(Math.random() * data.rentals.length)];
    const botParty = rentalPick.mons.map((m) => pd0.normalizeMon(m, vocab));
    const mock = root.RefugeMockEngine.createMockMatch(
      botName,
      playerName,
      botParty,
      playerMons,
      vocab,
      pd0
    );
    return {
      mode: "mock",
      getSnapshot: () => mock.getSnapshot(),
      async selectTeams(order0Based) {
        mock.selectTeams(order0Based);
        return mock.getSnapshot();
      },
      async submitPlayerOption(optionValue) {
        await new Promise((r) => setTimeout(r, 150));
        mock.submitPlayerOption(optionValue);
        return mock.getSnapshot();
      },
    };
  }

  root.RefugeBackend = {
    warmup: initWorker,
    getStatus: () => backendStatus,
    createMatch,
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
