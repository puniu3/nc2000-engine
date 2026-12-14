// Faithful Gym Leader's Castle (PS.cgi / PDINPUT.cgi / PDINPUT2.cgi) static UI ("避難所").
// Preserves exact 1990s Castle layout, labels, colors (snow / Goldenrod), and screen flow.
// Fail-loud architecture: never falls back silently to a mock engine or swallows save failures.
(function () {
  if (typeof window !== "undefined" && window.__REFUGE_EVALUATE_MODE__) {
    return;
  }
  if (!window.REFUGE_DATA || !window.RefugePd0 || !window.RefugeBackend) {
    if (typeof window.__REFUGE_FAIL_BOOT__ === "function") {
      window.__REFUGE_FAIL_BOOT__("LOAD");
    }
    return;
  }
  window.__REFUGE_APP_LOADED__ = true;

  const DATA = window.REFUGE_DATA;
  const PD0 = window.RefugePd0;
  const BACKEND = window.RefugeBackend;
  const VOCAB = PD0.buildVocab(DATA);
  const esc = PD0.escapeHtml;

  const STORAGE_PARTIES_KEY = "nc2000_refuge_parties_v1";
  const STORAGE_NAME_KEY = "nc2000_refuge_trainer_name_v1";
  const BOT_NAME = "AlphaRed";
  const MAX_IMPORT_FILE_BYTES = 2 * 1024 * 1024; // 2 MB

  function probeStorage() {
    try {
      const key = "__nc2000_refuge_probe__";
      localStorage.setItem(key, "1");
      localStorage.removeItem(key);
      return true;
    } catch (_) {
      return false;
    }
  }

  function loadSavedName() {
    try {
      return localStorage.getItem(STORAGE_NAME_KEY) || "";
    } catch (_) {
      return "";
    }
  }

  function saveName(name) {
    try {
      localStorage.setItem(STORAGE_NAME_KEY, name);
      return true;
    } catch (_) {
      return false;
    }
  }

  function loadSavedParties() {
    const result = { parties: [], unreadableRaw: [], malformedStorage: false };
    try {
      const raw = localStorage.getItem(STORAGE_PARTIES_KEY);
      if (!raw) return result;
      const arr = JSON.parse(raw);
      if (!Array.isArray(arr)) {
        result.malformedStorage = true;
        return result;
      }
      for (let i = 0; i < arr.length; i++) {
        const s = arr[i];
        try {
          result.parties.push(PD0.decodePd0(s, VOCAB));
        } catch (_) {
          result.unreadableRaw.push(s);
        }
      }
      return result;
    } catch (_) {
      result.malformedStorage = true;
      return result;
    }
  }

  const initialStorageOk = probeStorage();
  const initialLoaded = loadSavedParties();

  const app = {
    screen: "TITLE",
    playerName: loadSavedName(),
    parties: initialLoaded.parties,
    unreadableRaw: initialLoaded.unreadableRaw,
    malformedStorage: initialLoaded.malformedStorage,
    storageOk: initialStorageOk,
    errorMsg: "",
    infoMsg: "",
    fatalErrorMsg: "",
    fatalRemedyUrl: "",
    // PDINPUT state
    currentCban: 0,
    editSlot: 0,
    newDraftMons: [],
    newForm: defaultMonForm(),
    newAppendToCban: null,
    bulkRows: [],
    rentalIndex: 0,
    importBusy: false,
    importToken: 0,
    // PS battle state
    playerParty: null,
    botParty: null,
    // Session-only custom bot party override (never persisted; reload always resets to normal)
    // null | { kind: "saved", idx: number } | { kind: "pool", teamId: string }
    botPartyOverride: null,
    pendingPickOrder: null,
    checkDraft: null,
    match: null,
    matchSeq: 0,
    waitingBot: false,
    showWaitScreen: false,
    waitScreenTimer: null,
    prevBattleScreen: "PS_BATTLE",
    returnToPartyScreen: "PD_LIST",
    llogEntries: null,
    llogError: "",
  };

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

  function persistParties() {
    if (app.malformedStorage) {
      return {
        ok: false,
        error:
          "破損した保存データが残っているため上書き保存できません。先にパーティ一覧の『ゴミデータのクリア』を実行するか、『保存用ＨＴＭＬ表示』からファイルに保存してください。",
      };
    }
    try {
      const encoded = app.parties.map((mons) => PD0.encodePd0(mons, VOCAB));
      // Preserve unreadable entries until the user explicitly clicks "ゴミデータのクリア".
      const combined = encoded.concat(app.unreadableRaw);
      localStorage.setItem(STORAGE_PARTIES_KEY, JSON.stringify(combined));
      app.storageOk = true;
      return { ok: true };
    } catch (err) {
      return {
        ok: false,
        error:
          "ブラウザの制限または容量不足のため保存できませんでした（タブを閉じると消えます）。『保存用ＨＴＭＬ表示』からファイルに保存してください。",
        detail: err && err.message ? err.message : String(err),
      };
    }
  }

  function formatPartySummaryLines(mons) {
    const cells = mons.map((m) => {
      const sp = VOCAB.speciesById.get(m.speciesId);
      const name = PD0.padCastle(sp ? sp.jp : m.speciesId, 10);
      const lv = String(m.level).padStart(2, " ");
      return `${name} LV ${lv}　`;
    });
    const line1 = cells.slice(0, 3).join("");
    const line2 = cells.slice(3, 6).join("");
    return { line1, line2 };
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

  function padNbsp(str) {
    return esc(str).replace(/ /g, "&nbsp;");
  }

  function renderPreviewRosterRows(mons, rightSide) {
    return mons
      .map((m) => {
        const sp = VOCAB.speciesById.get(m.speciesId);
        const jpName = sp ? sp.jp : m.speciesId;
        const gender =
          m.gender !== undefined
            ? (m.gender || "　")
            : (PD0.calcGender(sp, (PD0.parseKo(m.ko || "FFFF") || [15, 15, 15, 15])[0]) || "　");
        const namePad = rightSide
          ? (jpName.length <= 4 ? "　" + PD0.padCastle(jpName, 8) : PD0.padCastle(jpName, 10))
          : PD0.padCastle(jpName, 10);
        const lvStr = String(m.level).padStart(2, " ");
        const hasItem = m.hasItem !== undefined ? Boolean(m.hasItem) : Boolean(m.itemId);
        const itemMark = hasItem ? "◯" : "　";
        return `<tt>${padNbsp(namePad)}${esc(gender)}<b> LV ${padNbsp(lvStr)}</b>${itemMark}</tt><br>`;
      })
      .join("\n");
  }

  function renderSelectedMonRow(m) {
    const sp = VOCAB.speciesById.get(m.speciesId);
    const [atkDv, defDv, speDv, spcDv] = PD0.parseKo(m.ko || "FFFF") || [15, 15, 15, 15];
    const hpDv = PD0.calcHpDv(atkDv, defDv, speDv, spcDv);
    const dos = m.dos || [63, 63, 63, 63, 63];
    const maxHp = PD0.calcMaxHp(sp.bs[0], hpDv, dos[0], m.level);
    const mvCells = [0, 1, 2, 3]
      .map((i) => {
        const mid = m.moves[i];
        if (!mid) return `<TD ALIGN="center">　</TD>`;
        const mv = VOCAB.moveById.get(mid);
        const ppup = mv.noPp
          ? 0
          : (m.ppups && m.ppups[i] !== undefined && m.ppups[i] !== null ? m.ppups[i] : 3);
        const pp = mv.pp + Math.floor(mv.pp / 5) * ppup;
        return `<TD ALIGN="center">${esc(mv.jp)}(${pp})</TD>`;
      })
      .join("");
    const itemJp = m.itemId && VOCAB.itemById.get(m.itemId) ? VOCAB.itemById.get(m.itemId).jp : "なし";
    return (
      `<TR><TD ALIGN="right">${m.level}</TD>` +
      `<TD ALIGN="center">${esc(sp.jp)}</TD>` +
      `<TD ALIGN="center">${maxHp}／${maxHp}</TD>` +
      `<TD ALIGN="center"></TD>` +
      mvCells +
      `<TD ALIGN="center">${esc(itemJp)}</TD></TR>`
    );
  }

  function renderOutcomeBannerHtml(snap) {
    if (snap.winner === "PLAYER") {
      return `<font size="+2" color="GoldenRod">${esc(snap.playerName)}　ＷＩＮ！</font>`;
    }
    if (snap.winner === "BOT") {
      return `<font size="+2" color="GoldenRod">${esc(snap.botName)}　ＷＩＮ！</font>`;
    }
    return `<font size="+2" color="Black">ＤＲＡＷ！</font>`;
  }

  const WAIT_SCREEN_DELAY_MS = 200;

  function clearWaitScreenTimer() {
    if (app.waitScreenTimer !== null) {
      clearTimeout(app.waitScreenTimer);
      app.waitScreenTimer = null;
    }
    app.showWaitScreen = false;
  }

  function scheduleWaitScreen(seq, targetScreen) {
    clearWaitScreenTimer();
    app.waitScreenTimer = setTimeout(() => {
      app.waitScreenTimer = null;
      if (seq !== app.matchSeq || !app.waitingBot) return;
      app.showWaitScreen = true;
      if (targetScreen) app.screen = targetScreen;
      render();
    }, WAIT_SCREEN_DELAY_MS);
  }

  function closeActiveMatch() {
    clearWaitScreenTimer();
    if (app.match && typeof app.match.close === "function") {
      app.match.close().catch(() => {});
    }
    app.match = null;
    app.llogEntries = null;
    app.llogError = "";
  }

  function enterFatalScreen(err) {
    closeActiveMatch();
    app.waitingBot = false;
    app.fatalErrorMsg =
      err && err.message
        ? err.message
        : "お使いのブラウザ環境でエラーが発生したため対戦を継続できませんでした。ページを再読み込みしてください。";
    app.fatalRemedyUrl = err && err.remedyUrl ? err.remedyUrl : "";
    app.screen = "PS_FATAL";
    render();
  }

  function checkPartyPlayable(mons) {
    if (!Array.isArray(mons) || mons.length < 3) {
      return "対戦には3匹以上のポケモンが必要です。";
    }
    if (mons.length > 6) {
      return "パーティは最大6匹までです。";
    }
    const sortedLv = mons.map((m) => m.level).sort((a, b) => a - b);
    const minTriple = sortedLv[0] + sortedLv[1] + sortedLv[2];
    if (minTriple > 155) {
      return `このパーティはどの3匹を選んでもレベル合計が155を超えてしまうため対戦できません（低い3匹の合計：${minTriple}）。レベルを調整してください。`;
    }
    return "";
  }

  function getBotPartyOverrideInfo() {
    const ov = app.botPartyOverride;
    if (!ov) return null;
    if (ov.kind === "saved") {
      const mons = app.parties[ov.idx];
      if (!Array.isArray(mons) || mons.length === 0) {
        app.botPartyOverride = null;
        return null;
      }
      return {
        kind: "saved",
        idx: ov.idx,
        label: `登録パーティ No.${ov.idx + 1}`,
        mons,
      };
    }
    if (ov.kind === "pool") {
      const pool = Array.isArray(DATA.botPool) ? DATA.botPool : [];
      const idx = pool.findIndex((t) => t.id === ov.teamId);
      if (idx < 0) {
        app.botPartyOverride = null;
        return null;
      }
      const entry = pool[idx];
      return {
        kind: "pool",
        idx,
        teamId: entry.id,
        label: `${BOT_NAME}プール No.${idx + 1}（${entry.id}）`,
      };
    }
    app.botPartyOverride = null;
    return null;
  }

  function formatWeightPct(w) {
    const pct = Math.round((Number(w) || 0) * 1000) / 10;
    return Number.isInteger(pct) ? String(pct) : pct.toFixed(1);
  }

  function renderBotOverrideBanner() {
    const info = getBotPartyOverrideInfo();
    if (!info) return "";
    return (
      `<p><font color="navy"><b>※相手（${esc(BOT_NAME)}）の使用パーティを指定中：${esc(info.label)}</b></font>` +
      `　<a href="#" id="lnk-clear-bot-override">通常に戻す</a></p>`
    );
  }

  function bindBotOverrideBanner() {
    const el = document.getElementById("lnk-clear-bot-override");
    if (!el) return;
    el.addEventListener("click", (e) => {
      e.preventDefault();
      app.botPartyOverride = null;
      app.errorMsg = "";
      app.infoMsg = `相手（${BOT_NAME}）の使用パーティを通常（おまかせ）に戻しました。`;
      render();
    });
  }

  async function startMatchWithParty(mons, returnScreen) {
    if (app.waitingBot) return;
    app.returnToPartyScreen = returnScreen || "PD_LIST";
    let normalized;
    let botSelection = null;
    try {
      if (!Array.isArray(mons) || mons.length < 3) {
        throw new Error("対戦には3匹以上のポケモンが必要です。");
      }
      normalized = mons.map((m) => PD0.normalizeMon(m, VOCAB));
      const ruleErr = checkPartyPlayable(normalized);
      if (ruleErr) throw new Error(ruleErr);

      const botOv = getBotPartyOverrideInfo();
      if (botOv) {
        if (botOv.kind === "pool") {
          botSelection = { botTeamId: botOv.teamId };
        } else {
          try {
            const normalizedBot = botOv.mons.map((m) => PD0.normalizeMon(m, VOCAB));
            const botRuleErr = checkPartyPlayable(normalizedBot);
            if (botRuleErr) throw new Error(botRuleErr);
            botSelection = { botMons: normalizedBot };
          } catch (botErr) {
            const detail = botErr && botErr.message ? botErr.message : String(botErr);
            throw new Error(
              `相手パーティに指定中の「${botOv.label}」では対戦できません（${detail}）。「通常に戻す」か、パーティを修正してください。`
            );
          }
        }
      }
    } catch (err) {
      app.errorMsg = err && err.message ? err.message : String(err);
      render();
      return;
    }

    closeActiveMatch();
    app.errorMsg = "";
    app.infoMsg = "";
    app.playerParty = normalized;
    app.checkDraft = null;
    app.pendingPickOrder = null;
    app.waitingBot = true;
    const seq = ++app.matchSeq;
    scheduleWaitScreen(seq, "PS_PREPARING");

    try {
      const match = await BACKEND.createMatch(
        BOT_NAME,
        app.playerName || "プレイヤー",
        app.playerParty,
        botSelection
      );
      if (seq !== app.matchSeq) {
        match.close().catch(() => {});
        return;
      }
      clearWaitScreenTimer();
      app.match = match;
      app.botParty = match.getSnapshot().botRoster;
      app.waitingBot = false;
      app.screen = "PS_CHECK";
      render();
    } catch (err) {
      if (seq !== app.matchSeq) return;
      clearWaitScreenTimer();
      app.waitingBot = false;
      app.errorMsg = err && err.message ? err.message : String(err);
      app.screen = app.returnToPartyScreen;
      render();
    }
  }

  function renderNoticeBanner() {
    let html = "";
    if (app.errorMsg) {
      html += `<p><font color="red"><b>ERROR! ${esc(app.errorMsg)}</b></font></p>`;
    }
    if (app.infoMsg) {
      html += `<p><font color="navy"><b>${esc(app.infoMsg)}</b></font></p>`;
    }
    return html;
  }

  function renderOptionsHtml(options) {
    let firstEnabledIdx = -1;
    for (let i = 0; i < options.length; i++) {
      if (!options[i].disabled) {
        firstEnabledIdx = i;
        break;
      }
    }
    return options
      .map((o, idx) => {
        const dis = o.disabled ? " disabled" : "";
        const sel = idx === firstEnabledIdx ? " selected" : "";
        return `<option value="${esc(o.value)}"${dis}${sel}>${esc(o.label)}</option>`;
      })
      .join("");
  }

  function setTitle(t) {
    document.title = t;
  }

  function updateTitleEnvUi() {
    if (app.screen !== "TITLE") return;
    const errEl = document.getElementById("refuge-env-error");
    const stEl = document.getElementById("refuge-env-status");
    const submitBtn = document.getElementById("btn-entry-submit");
    const st = BACKEND.getStatus();

    if (errEl) {
      if (st.mode === "error") {
        let remedy = "";
        if (st.remedyUrl) {
          remedy = `<br><a href="${esc(st.remedyUrl)}">${esc(st.remedyUrl)}</a>`;
        } else {
          remedy = `<br><input type="button" id="btn-env-retry" value="再試行">　<input type="button" id="btn-env-reload" value="再読み込み">`;
        }
        errEl.innerHTML =
          `<p><font color="red"><b>ERROR! ${esc(st.message)}</b></font>${remedy}</p>`;
        const retryBtn = document.getElementById("btn-env-retry");
        if (retryBtn) {
          retryBtn.addEventListener("click", () => {
            retryBtn.disabled = true;
            BACKEND.retryWarmup().then(() => updateTitleEnvUi());
          });
        }
        const reloadBtn = document.getElementById("btn-env-reload");
        if (reloadBtn) {
          reloadBtn.addEventListener("click", () => location.reload());
        }
      } else {
        errEl.innerHTML = "";
      }
    }

    if (submitBtn) {
      submitBtn.disabled = st.mode === "error";
    }

    if (stEl) {
      if (st.mode === "wasm") {
        stEl.innerHTML = `<br><br><p align="right"><font size="-1" color="gray">WASM (${esc(st.detail)})</font></p>`;
      } else {
        stEl.innerHTML = "";
      }
    }
  }

  function render() {
    const root = document.getElementById("castle-root");
    if (!root) return;

    if (app.screen === "TITLE") {
      setTitle("PokemonBattleシミュレーター（避難所）");
      root.innerHTML =
        `<font color="Goldenrod" size="+3">PokemonBattleシミュレーター（避難所）</font>` +
        `<br><br>` +
        `<div id="refuge-env-error"></div>` +
        renderNoticeBanner() +
        renderBotOverrideBanner() +
        `<center>` +
        `<font size="+1">${esc(BOT_NAME)}さんがエントリーしています。</font><br>` +
        `<table border><tr><td>メッセージ</td><td>…… ……（本館混雑時の避難所です）</td></tr></table>` +
        `</center>` +
        `<form id="form-entry">` +
        `名前 <input name="NAME" type="text" size="14" maxlength="24" value="${esc(app.playerName)}"><br>` +
        `パス <input name="PASS" type="text" size="8" maxlength="8" value="">　　　　　　　　` +
        `<input type="submit" id="btn-entry-submit" value="参加">` +
        `</form>` +
        `<div id="refuge-env-status"></div>`;

      updateTitleEnvUi();
      bindBotOverrideBanner();

      document.getElementById("form-entry").addEventListener("submit", (e) => {
        e.preventDefault();
        const st = BACKEND.getStatus();
        if (st.mode === "error") {
          updateTitleEnvUi();
          return;
        }
        const name = e.target.elements.NAME.value.trim();
        if (!name) {
          app.errorMsg = "名前を入力してください。";
          render();
          return;
        }
        app.errorMsg = "";
        app.infoMsg = "";
        app.playerName = name;
        saveName(name);
        app.screen = "PD_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_LIST") {
      setTitle("ポケモンパーティ入力");
      const listHtml = app.parties
        .map((mons, idx) => {
          const { line1, line2 } = formatPartySummaryLines(mons);
          const secondLine = line2 ? `\n　　   　${esc(line2)}` : "";
          return (
            `<tt><pre>　　<a href="#" data-action="view-party" data-idx="${idx}">No.${idx + 1}</a> ` +
            `${esc(line1)}${secondLine}　　` +
            `<a href="#" data-action="del-party" data-idx="${idx}">削除</a></pre></tt><br>`
          );
        })
        .join("");

      let storageWarnHtml = "";
      if (app.malformedStorage) {
        storageWarnHtml += `<p><font color="red"><b>ERROR! 保存されていたパーティデータが破損していたため読み込めませんでした（「ゴミデータのクリア」で整理できます）。</b></font></p>`;
      } else if (app.unreadableRaw.length > 0) {
        storageWarnHtml += `<p><font color="red"><b>ERROR! 読み込めない破損データが ${app.unreadableRaw.length} 件あります（「ゴミデータのクリア」で削除できます）。</b></font></p>`;
      }

      const storageNote = app.storageOk
        ? `一度登録したパーティはこのブラウザに保存され、次回からそのまま使用できます。`
        : `<font color="red"><b>※現在このブラウザでは自動保存が無効です（プライベート閲覧等）。パーティを残すには『保存用ＨＴＭＬ表示』からファイルに保存してください。</b></font>`;

      root.innerHTML =
        `<h1 style="color:Goldenrod">ポケモンパーティ入力</h1>` +
        storageWarnHtml +
        renderNoticeBanner() +
        renderBotOverrideBanner() +
        listHtml +
        `<b>※注意</b><br>` +
        `避難所は本館（psense.lib.net）とは別サーバーなため、本館のパーティは自動では引き継がれません。<br>` +
        `初回のみ「新規パーティ作成」「保存用ＨＴＭＬから再現」「レンタルパーティの使用」のいずれかをご利用ください。<br>` +
        `${storageNote}<br><br>` +
        `<a href="#" id="lnk-new">新規パーティ作成</a>／` +
        `<a href="#" id="lnk-rental">レンタルパーティの使用</a>／` +
        `<a href="#" id="lnk-import">保存用ＨＴＭＬから再現</a>／` +
        `<a href="#" id="lnk-clear">ゴミデータのクリア</a>／` +
        `<a href="#" id="lnk-bot-party">相手パーティ指定</a>` +
        `<br><br><a href="#" id="lnk-back-title">エントリー画面に戻る</a>`;

      bindBotOverrideBanner();

      root.querySelectorAll('[data-action="view-party"]').forEach((el) => {
        el.addEventListener("click", (e) => {
          e.preventDefault();
          app.errorMsg = "";
          app.infoMsg = "";
          app.currentCban = parseInt(el.dataset.idx, 10);
          app.screen = "PD_VIEW";
          render();
        });
      });
      root.querySelectorAll('[data-action="del-party"]').forEach((el) => {
        el.addEventListener("click", (e) => {
          e.preventDefault();
          const idx = parseInt(el.dataset.idx, 10);
          if (!confirm(`No.${idx + 1} のパーティを削除しますか？`)) return;
          let clearedOverride = false;
          if (app.botPartyOverride && app.botPartyOverride.kind === "saved") {
            if (app.botPartyOverride.idx === idx) {
              app.botPartyOverride = null;
              clearedOverride = true;
            } else if (app.botPartyOverride.idx > idx) {
              app.botPartyOverride.idx -= 1;
            }
          }
          app.parties.splice(idx, 1);
          const saved = persistParties();
          if (saved.ok) {
            app.errorMsg = "";
            app.infoMsg = clearedOverride
              ? `No.${idx + 1} を削除しました（相手パーティ指定は通常に戻りました）。`
              : `No.${idx + 1} を削除しました。`;
          } else {
            app.infoMsg = "";
            app.errorMsg = saved.error;
          }
          render();
        });
      });
      document.getElementById("lnk-new").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.newDraftMons = [];
        app.newAppendToCban = null;
        app.newForm = defaultMonForm();
        app.screen = "PD_NEW";
        render();
      });
      document.getElementById("lnk-rental").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_RENTAL_LIST";
        render();
      });
      document.getElementById("lnk-import").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_IMPORT_HTML";
        render();
      });
      document.getElementById("lnk-clear").addEventListener("click", (e) => {
        e.preventDefault();
        const prevBotRef =
          app.botPartyOverride && app.botPartyOverride.kind === "saved"
            ? app.parties[app.botPartyOverride.idx]
            : null;
        app.parties = app.parties.filter((m) => Array.isArray(m) && m.length > 0);
        if (app.botPartyOverride && app.botPartyOverride.kind === "saved") {
          const newIdx = prevBotRef ? app.parties.indexOf(prevBotRef) : -1;
          if (newIdx >= 0) {
            app.botPartyOverride.idx = newIdx;
          } else {
            app.botPartyOverride = null;
          }
        }
        app.unreadableRaw = [];
        app.malformedStorage = false;
        const saved = persistParties();
        if (saved.ok) {
          app.errorMsg = "";
          app.infoMsg = "不要なデータを整理しました。";
        } else {
          app.infoMsg = "";
          app.errorMsg = saved.error;
        }
        render();
      });
      document.getElementById("lnk-bot-party").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_BOT_LIST";
        render();
      });
      document.getElementById("lnk-back-title").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "TITLE";
        render();
      });
      return;
    }

    if (app.screen === "PD_VIEW") {
      setTitle("ポケモンパーティ入力");
      const mons = app.parties[app.currentCban];
      if (!Array.isArray(mons)) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      const rowsHtml = mons
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          const mvCells = [0, 1, 2, 3]
            .map((i) => `<TD>${esc(m.moves[i] ? VOCAB.moveById.get(m.moves[i]).jp : "　　　−　　　")}</TD>`)
            .join("");
          const itemJp = m.itemId ? VOCAB.itemById.get(m.itemId).jp : "　　　−　　　";
          return (
            `<TR><TD><input type="button" data-edit-slot="${idx}" value="${idx + 1}"></TD>` +
            `<TD ALIGN="right">${m.level}</TD><TD>${esc(sp.jp)}</TD>` +
            mvCells +
            `<TD>${esc(itemJp)}</TD></TR>`
          );
        })
        .join("\n");

      root.innerHTML =
        `<h1 style="color:Goldenrod">登録パーティナンバー.${app.currentCban + 1}</h1>` +
        renderNoticeBanner() +
        renderBotOverrideBanner() +
        `<table border>` +
        `<tr align="center"><td> </td><td>ＬＶ</td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　　アイテム　　</td></tr>` +
        rowsHtml +
        `</table><p>` +
        `<input type="button" id="btn-decide" value="決定">　` +
        (mons.length < 6 ? `<input type="button" id="btn-add" value="追加"> ` : "") +
        `<input type="button" id="btn-bulk" value="一括変更">　` +
        `<input type="button" id="btn-saved-html" value="保存用ＨＴＭＬ表示"><br>` +
        `<input type="button" id="btn-back" value="戻る">` +
        `</p>`;

      bindBotOverrideBanner();

      root.querySelectorAll("[data-edit-slot]").forEach((btn) => {
        btn.addEventListener("click", () => {
          app.errorMsg = "";
          app.infoMsg = "";
          app.editSlot = parseInt(btn.dataset.editSlot, 10);
          app.newForm = formFromMon(mons[app.editSlot]);
          app.screen = "PD_EDIT_MON";
          render();
        });
      });
      document.getElementById("btn-decide").addEventListener("click", () => {
        startMatchWithParty(mons, "PD_VIEW");
      });
      const addBtn = document.getElementById("btn-add");
      if (addBtn) {
        addBtn.addEventListener("click", () => {
          app.errorMsg = "";
          app.infoMsg = "";
          app.newAppendToCban = app.currentCban;
          app.newDraftMons = mons.slice();
          app.newForm = defaultMonForm();
          app.screen = "PD_NEW";
          render();
        });
      }
      document.getElementById("btn-bulk").addEventListener("click", () => {
        app.errorMsg = "";
        app.infoMsg = "";
        app.bulkRows = mons.map((m) => formFromMon(m));
        app.screen = "PD_BULK";
        render();
      });
      document.getElementById("btn-saved-html").addEventListener("click", () => {
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_SAVED_HTML";
        render();
      });
      document.getElementById("btn-back").addEventListener("click", () => {
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_NEW") {
      setTitle("ポケモンパーティ構築");
      const slotNo = app.newDraftMons.length + 1;
      root.innerHTML =
        `<h1 style="color:Goldenrod">ポケモンデータ入力（${slotNo}匹目）</h1>` +
        renderNoticeBanner() +
        `<form id="form-new">` +
        renderMonInputFields(app.newForm) +
        `<center><input type="submit" value="ＯＫ">　　　　　　　　　　　　　　　　　　</center>` +
        `<input type="button" id="btn-cancel-new" value="戻る">` +
        `</form>`;

      document.getElementById("form-new").addEventListener("submit", (e) => {
        e.preventDefault();
        app.newForm = readMonInputFields(e.target);
        try {
          monFromForm(app.newForm);
          app.errorMsg = "";
          app.screen = "PD_NEW_CHECK";
          render();
        } catch (err) {
          app.errorMsg = err.message;
          render();
        }
      });
      document.getElementById("btn-cancel-new").addEventListener("click", () => {
        const hasNewDraft =
          app.newAppendToCban === null
            ? app.newDraftMons.length > 0
            : app.newDraftMons.length > (app.parties[app.newAppendToCban] || []).length;
        if (hasNewDraft && !confirm("入力途中のポケモンを破棄して戻りますか？")) {
          return;
        }
        app.errorMsg = "";
        app.newDraftMons = [];
        const backScreen = app.newAppendToCban !== null ? "PD_VIEW" : "PD_LIST";
        app.newAppendToCban = null;
        app.screen = backScreen;
        render();
      });
      return;
    }

    if (app.screen === "PD_NEW_CHECK") {
      setTitle("ポケモンパーティ入力");
      let parsed;
      try {
        parsed = monFromForm(app.newForm);
      } catch (err) {
        app.errorMsg = err && err.message ? err.message : String(err);
        app.screen = "PD_NEW";
        render();
        return;
      }
      const sp = VOCAB.speciesById.get(parsed.speciesId);
      const itemJp = parsed.itemId ? VOCAB.itemById.get(parsed.itemId).jp : "なし";
      const mvLines = [0, 1, 2, 3]
        .map((i) => {
          const mid = parsed.moves[i];
          const jp = mid ? PD0.padCastle(VOCAB.moveById.get(mid).jp, 14) : "　　　−　　　";
          const pp = mid ? `＋${parsed.ppups[i]}` : "　";
          return `　　技${i + 1}　${esc(jp)}　　　　　　　　${pp}`;
        })
        .join("\n");

      const canAddMore = app.newDraftMons.length + 1 < 6;
      root.innerHTML =
        `<h1 style="color:Goldenrod">入力データの確認</h1>` +
        renderNoticeBanner() +
        `<tt><pre>ＬＶ ${parsed.level}　種族 ${esc(PD0.padCastle(sp.jp, 10))}　　　　　　ポイントアップ\n` +
        `${mvLines}\n` +
        `アイテム ${esc(PD0.padCastle(itemJp, 16))}　努力値 ${parsed.dos.join(",")}　個体値 ${parsed.ko}</pre></tt>` +
        `<center>` +
        (canAddMore ? `<input type="button" id="btn-next-mon" value="決定">　` : "") +
        `<input type="button" id="btn-finish-party" value="完了">　　　　　　　　　　　　　　　　　</center>` +
        `<br><hr>` +
        `<form id="form-recheck">` +
        renderMonInputFields(app.newForm) +
        `<center><input type="submit" value="ＯＫ">　　　　　　　　　　　　　　　　　　</center>` +
        `</form>`;

      const commitCurrent = (finish) => {
        const recheckForm = document.getElementById("form-recheck");
        let latestMon = parsed;
        if (recheckForm) {
          const edited = readMonInputFields(recheckForm);
          app.newForm = edited;
          try {
            latestMon = monFromForm(edited);
          } catch (err) {
            app.errorMsg = err && err.message ? err.message : String(err);
            app.screen = "PD_NEW";
            render();
            return;
          }
        }
        const nextList = app.newDraftMons.concat([latestMon]);
        if (!finish && nextList.length < 6) {
          app.newDraftMons = nextList;
          app.newForm = defaultMonForm();
          app.errorMsg = "";
          app.screen = "PD_NEW";
          render();
          return;
        }
        if (app.newAppendToCban !== null) {
          app.parties[app.newAppendToCban] = nextList;
          app.currentCban = app.newAppendToCban;
        } else {
          app.parties.push(nextList);
          app.currentCban = app.parties.length - 1;
        }
        const saved = persistParties();
        app.newDraftMons = [];
        app.newAppendToCban = null;
        if (saved.ok) {
          app.errorMsg = "";
          app.infoMsg = `登録パーティナンバー.${app.currentCban + 1} を保存しました。`;
        } else {
          app.infoMsg = "";
          app.errorMsg = saved.error;
        }
        app.screen = "PD_VIEW";
        render();
      };

      const nextBtn = document.getElementById("btn-next-mon");
      if (nextBtn) nextBtn.addEventListener("click", () => commitCurrent(false));
      document.getElementById("btn-finish-party").addEventListener("click", () => commitCurrent(true));
      document.getElementById("form-recheck").addEventListener("submit", (e) => {
        e.preventDefault();
        app.newForm = readMonInputFields(e.target);
        try {
          monFromForm(app.newForm);
          app.errorMsg = "";
          render();
        } catch (err) {
          app.errorMsg = err && err.message ? err.message : String(err);
          app.screen = "PD_NEW";
          render();
        }
      });
      return;
    }

    if (app.screen === "PD_EDIT_MON") {
      setTitle("ポケモンパーティ入力");
      const mons = app.parties[app.currentCban];
      if (!Array.isArray(mons) || !mons[app.editSlot]) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      const sp = VOCAB.speciesById.get(mons[app.editSlot].speciesId);
      root.innerHTML =
        `<h1 style="color:Goldenrod">登録パーティナンバー,${app.currentCban + 1}　${esc(sp.jp)}の変更</h1>` +
        renderNoticeBanner() +
        `<form id="form-edit-mon">` +
        renderMonInputFields(app.newForm) +
        `<center><input type="submit" value="ＯＫ">　　　　　　　　　　　　　　　　　　</center>` +
        `<input type="button" id="btn-edit-back" value="戻る">` +
        `</form>`;

      document.getElementById("form-edit-mon").addEventListener("submit", (e) => {
        e.preventDefault();
        app.newForm = readMonInputFields(e.target);
        try {
          const updated = monFromForm(app.newForm);
          mons[app.editSlot] = updated;
          const saved = persistParties();
          if (saved.ok) {
            app.errorMsg = "";
            app.infoMsg = "";
          } else {
            app.infoMsg = "";
            app.errorMsg = saved.error;
          }
          app.screen = "PD_VIEW";
          render();
        } catch (err) {
          app.errorMsg = err.message;
          render();
        }
      });
      document.getElementById("btn-edit-back").addEventListener("click", () => {
        app.errorMsg = "";
        app.screen = "PD_VIEW";
        render();
      });
      return;
    }

    if (app.screen === "PD_BULK") {
      setTitle("ポケモンパーティ構築");
      const rowsHtml = app.bulkRows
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
        renderNoticeBanner() +
        `<form id="form-bulk">` +
        `<table>` +
        `<tr align="center" bgcolor="Gray"><td>LV </td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　アイテム　　</td><td> − </td></tr>` +
        rowsHtml +
        `</table><p>` +
        (app.bulkRows.length < 6 ? `<input type="button" id="btn-bulk-add" value="追加">` : "") +
        `<input type="button" id="btn-bulk-apply" value="変更"> ` +
        `<input type="button" id="btn-bulk-overwrite" value="上書保存">` +
        `<input type="button" id="btn-bulk-saveas" value="新規保存"></p>` +
        `<input type="button" id="btn-bulk-back" value="戻る">` +
        `</form>`;

      const syncRows = () => {
        const form = document.getElementById("form-bulk");
        app.bulkRows = app.bulkRows.map((old, i) => ({
          ...old,
          lv: form.elements[`LV${i}`].value.trim(),
          syu: form.elements[`SYU${i}`].value.trim(),
          waza: [0, 1, 2, 3].map((m) => form.elements[`WAZA${i}_${m}`].value.trim()),
          item: form.elements[`ITEM${i}`].value.trim(),
          ko: form.elements[`KO${i}`].value.trim(),
        }));
      };

      const parseAllRows = () => {
        const parsed = [];
        for (let i = 0; i < app.bulkRows.length; i++) {
          const r = app.bulkRows[i];
          if (!r.syu && r.waza.every((w) => !w)) continue;
          parsed.push(monFromForm(r));
        }
        if (parsed.length === 0) throw new Error("ポケモンを1匹以上入力してください");
        return parsed;
      };

      const saveBulk = (asNew) => {
        syncRows();
        try {
          const parsed = parseAllRows();
          if (asNew) {
            app.parties.push(parsed);
            app.currentCban = app.parties.length - 1;
          } else {
            app.parties[app.currentCban] = parsed;
          }
          const saved = persistParties();
          if (saved.ok) {
            app.errorMsg = "";
            app.infoMsg = `登録パーティナンバー.${app.currentCban + 1} を保存しました。`;
          } else {
            app.infoMsg = "";
            app.errorMsg = saved.error;
          }
          app.screen = "PD_VIEW";
          render();
        } catch (err) {
          app.infoMsg = "";
          app.errorMsg = err.message;
          render();
        }
      };

      const addBtn = document.getElementById("btn-bulk-add");
      if (addBtn) {
        addBtn.addEventListener("click", () => {
          syncRows();
          app.bulkRows.push(defaultMonForm());
          render();
        });
      }
      document.getElementById("btn-bulk-apply").addEventListener("click", () => {
        syncRows();
        try {
          const parsed = parseAllRows();
          app.bulkRows = parsed.map((m) => formFromMon(m));
          app.errorMsg = "";
          app.infoMsg = "入力内容を確認しました（まだ保存されていません。「上書保存」または「新規保存」を押してください）。";
          render();
        } catch (err) {
          app.infoMsg = "";
          app.errorMsg = err.message;
          render();
        }
      });
      document.getElementById("btn-bulk-overwrite").addEventListener("click", () => saveBulk(false));
      document.getElementById("btn-bulk-saveas").addEventListener("click", () => saveBulk(true));
      document.getElementById("btn-bulk-back").addEventListener("click", () => {
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_VIEW";
        render();
      });
      return;
    }

    if (app.screen === "PD_SAVED_HTML") {
      setTitle("ポケモンパーティ構築");
      const mons = app.parties[app.currentCban];
      if (!Array.isArray(mons) || mons.length === 0) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      let savedHtml;
      let pd0Code;
      try {
        pd0Code = PD0.encodePd0(mons, VOCAB);
        savedHtml = PD0.buildSavedHtml(mons, VOCAB);
      } catch (err) {
        app.errorMsg = err && err.message ? err.message : String(err);
        app.screen = "PD_VIEW";
        render();
        return;
      }

      const rowsHtml = mons
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          const mvCells = [0, 1, 2, 3]
            .map((i) => `<TD>${esc(m.moves[i] ? VOCAB.moveById.get(m.moves[i]).jp : "　　　−　　　")}</TD>`)
            .join("");
          const itemJp = m.itemId ? VOCAB.itemById.get(m.itemId).jp : "　　　−　　　";
          return `<TR><TD>${idx + 1}</TD><TD ALIGN="right">${m.level}</TD><TD>${esc(sp.jp)}</TD>${mvCells}<TD>${esc(itemJp)}</TD></TR>`;
        })
        .join("\n");

      root.innerHTML =
        `<h1 style="color:Goldenrod">Pokemon Battle simulator Saved Party</h1>` +
        `<table border>` +
        `<tr align="center"><td> </td><td>ＬＶ</td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　　アイテム　　</td></tr>` +
        rowsHtml +
        `</table><p>` +
        `<input type="button" id="btn-download-html" value="このＨＴＭＬを保存">　` +
        `<input type="button" id="btn-saved-back" value="戻る">` +
        `</p>` +
        `<form action="http://psense.lib.net/_/PDINPUT.cgi" method="post" style="display:none">` +
        `<input type="hidden" name="ACTION" value="RECEPT">` +
        `<input type="hidden" name="C" value="${esc(pd0Code)}">` +
        `</form>` +
        `<p><font size="-1">※保存したＨＴＭＬファイルは、本館の「再現」ボタンでも避難所の「保存用ＨＴＭＬから再現」でも使用できます。</font></p>`;

      document.getElementById("btn-download-html").addEventListener("click", () => {
        const blob = new Blob([savedHtml], { type: "text/html;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `castle_party_${app.currentCban + 1}.html`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      document.getElementById("btn-saved-back").addEventListener("click", () => {
        app.screen = "PD_VIEW";
        render();
      });
      return;
    }

    if (app.screen === "PD_IMPORT_HTML") {
      setTitle("ポケモンパーティ入力");
      root.innerHTML =
        `<h1 style="color:Goldenrod">保存用ＨＴＭＬから再現</h1>` +
        renderNoticeBanner() +
        `本館の「保存用ＨＴＭＬ表示」または「パーティ転送（wait2.cgi）」で保存したＨＴＭＬファイルを選んで「再現」を押してください。<br><br>` +
        `<form id="form-import-html">` +
        `<input type="file" id="file-saved-html" accept=".html,.htm" multiple><br><br>` +
        `<input type="submit" id="btn-import-submit" value="再現"${app.importBusy ? " disabled" : ""}>　` +
        `<input type="button" id="btn-import-back" value="戻る">` +
        `</form>`;

      document.getElementById("form-import-html").addEventListener("submit", async (e) => {
        e.preventDefault();
        if (app.importBusy) return;
        const files = document.getElementById("file-saved-html").files;
        if (!files || files.length === 0) {
          app.errorMsg = "ＨＴＭＬファイルを選択してください。";
          render();
          return;
        }
        const token = ++app.importToken;
        app.importBusy = true;
        const btn = document.getElementById("btn-import-submit");
        if (btn) btn.disabled = true;

        try {
          const imported = [];
          for (let i = 0; i < files.length; i++) {
            const file = files[i];
            if (file.size > MAX_IMPORT_FILE_BYTES) {
              throw new Error(
                `${file.name}: ファイルが大きすぎます（2MB以下にしてください）。保存用ＨＴＭＬファイルを選択してください。`
              );
            }
            const buf = new Uint8Array(await file.arrayBuffer());
            if (token !== app.importToken || app.screen !== "PD_IMPORT_HTML") return;
            let parties;
            try {
              parties = PD0.extractSavedHtmlParties(buf, VOCAB);
            } catch (parseErr) {
              throw new Error(`${file.name}: ${parseErr.message}`);
            }
            if (parties.length === 0) {
              throw new Error(
                `${file.name}: パーティデータが見つかりませんでした（保存用ＨＴＭＬまたは wait2.cgi のファイルを選択してください）。`
              );
            }
            for (let k = 0; k < parties.length; k++) {
              imported.push(parties[k]);
            }
          }
          if (token !== app.importToken || app.screen !== "PD_IMPORT_HTML") return;

          // Atomic commit: only mutate app.parties after every selected file parsed cleanly.
          for (let i = 0; i < imported.length; i++) {
            app.parties.push(imported[i]);
          }
          const saved = persistParties();
          app.importBusy = false;
          if (saved.ok) {
            app.errorMsg = "";
            app.infoMsg = `${imported.length} 件のパーティを再現しました。`;
          } else {
            app.infoMsg = `${imported.length} 件のパーティを読み込みました。`;
            app.errorMsg = saved.error;
          }
          if (imported.length === 1) {
            app.currentCban = app.parties.length - 1;
            app.screen = "PD_VIEW";
          } else {
            app.screen = "PD_LIST";
          }
          render();
        } catch (err) {
          if (token !== app.importToken || app.screen !== "PD_IMPORT_HTML") return;
          app.importBusy = false;
          app.errorMsg = err && err.message ? err.message : String(err);
          render();
        }
      });
      document.getElementById("btn-import-back").addEventListener("click", () => {
        app.importToken++;
        app.importBusy = false;
        app.errorMsg = "";
        app.screen = "PD_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_RENTAL_LIST") {
      setTitle("ポケモンパーティ入力");
      const listHtml = DATA.rentals
        .map((r, idx) => {
          const { line1, line2 } = formatPartySummaryLines(r.mons);
          return (
            `${esc(r.title)}<br>` +
            `<tt><pre>　　<a href="#" data-rental="${idx}">No.${idx + 1}</a> ${esc(line1)}\n` +
            `　　   　${esc(line2)}</pre></tt><br>`
          );
        })
        .join("");

      root.innerHTML =
        `<h1 style="color:Goldenrod">ポケモンパーティ入力</h1>` +
        renderBotOverrideBanner() +
        listHtml +
        `<a href="#" id="lnk-rental-back">戻る</a>`;

      bindBotOverrideBanner();

      root.querySelectorAll("[data-rental]").forEach((el) => {
        el.addEventListener("click", (e) => {
          e.preventDefault();
          app.rentalIndex = parseInt(el.dataset.rental, 10);
          app.screen = "PD_RENTAL_VIEW";
          render();
        });
      });
      document.getElementById("lnk-rental-back").addEventListener("click", (e) => {
        e.preventDefault();
        app.screen = "PD_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_RENTAL_VIEW") {
      setTitle("ポケモンパーティ入力");
      const r = DATA.rentals[app.rentalIndex];
      if (!r) {
        app.screen = "PD_RENTAL_LIST";
        render();
        return;
      }
      const rowsHtml = r.mons
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          const mvCells = [0, 1, 2, 3]
            .map((i) => `<TD>${esc(m.moves[i] ? VOCAB.moveById.get(m.moves[i]).jp : "　　　−　　　")}</TD>`)
            .join("");
          const itemJp = m.itemId ? VOCAB.itemById.get(m.itemId).jp : "　　　−　　　";
          return `<TR><TD>${idx + 1}</TD><TD ALIGN="right">${m.level}</TD><TD>${esc(sp.jp)}</TD>${mvCells}<TD>${esc(itemJp)}</TD></TR>`;
        })
        .join("\n");

      root.innerHTML =
        `<h1 style="color:Goldenrod">レンタルパーティ名：${esc(r.title)}</h1>` +
        renderNoticeBanner() +
        renderBotOverrideBanner() +
        `<table border>` +
        `<tr align="center"><td> </td><td>ＬＶ</td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　　アイテム　　</td></tr>` +
        rowsHtml +
        `</table>` +
        `<table border><tr><td nowrap>コメント</td><td>${esc(r.comment)}</td></tr></table><p>` +
        `<input type="button" id="btn-rental-decide" value="決定"><br>` +
        `<input type="button" id="btn-rental-save" value="自分のパーティに保存"><br>` +
        `<input type="button" id="btn-rental-view-back" value="戻る">` +
        `</p>`;

      bindBotOverrideBanner();

      document.getElementById("btn-rental-decide").addEventListener("click", () => {
        startMatchWithParty(r.mons, "PD_RENTAL_VIEW");
      });
      document.getElementById("btn-rental-save").addEventListener("click", () => {
        const copy = r.mons.map((m) => PD0.normalizeMon(m, VOCAB));
        app.parties.push(copy);
        const saved = persistParties();
        app.currentCban = app.parties.length - 1;
        if (saved.ok) {
          app.errorMsg = "";
          app.infoMsg = `登録パーティナンバー.${app.currentCban + 1} として保存しました。`;
        } else {
          app.infoMsg = "";
          app.errorMsg = saved.error;
        }
        app.screen = "PD_VIEW";
        render();
      });
      document.getElementById("btn-rental-view-back").addEventListener("click", () => {
        app.errorMsg = "";
        app.screen = "PD_RENTAL_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_BOT_LIST") {
      setTitle("相手パーティ指定");
      const currentOv = getBotPartyOverrideInfo();
      const poolCount = Array.isArray(DATA.botPool) ? DATA.botPool.length : 0;
      const statusHtml = currentOv
        ? `<p><b>現在の設定：${esc(currentOv.label)}</b>　<a href="#" id="lnk-bot-reset">通常（おまかせ）に戻す</a></p>`
        : `<p><b>現在の設定：通常（おまかせ）</b></p>`;

      const savedListHtml =
        app.parties.length > 0
          ? app.parties
              .map((mons, idx) => {
                const { line1, line2 } = formatPartySummaryLines(mons);
                const secondLine = line2 ? `\n　　   　${esc(line2)}` : "";
                const mark =
                  currentOv && currentOv.kind === "saved" && currentOv.idx === idx
                    ? "　【指定中】"
                    : "";
                return (
                  `<tt><pre>　　<a href="#" data-bot-saved="${idx}">No.${idx + 1}</a> ` +
                  `${esc(line1)}${secondLine}${mark}</pre></tt><br>`
                );
              })
              .join("")
          : `<p>（まだ登録パーティがありません。先に「新規パーティ作成」や「保存用ＨＴＭＬから再現」で登録すると、ここから選べます。）</p>`;

      root.innerHTML =
        `<h1 style="color:Goldenrod">相手パーティ指定</h1>` +
        renderNoticeBanner() +
        `${esc(BOT_NAME)}が使うパーティを選べます（登録パーティまたは${esc(BOT_NAME)}自身のパーティプールから選べます）。<br>` +
        `ページを開き直すと「通常（おまかせ）」に戻ります。<br>` +
        statusHtml +
        savedListHtml +
        `<a href="#" id="lnk-bot-pool">${esc(BOT_NAME)}のパーティプールから選ぶ（${poolCount}構築）</a>／` +
        `<a href="#" id="lnk-bot-back">戻る</a>`;

      const resetEl = document.getElementById("lnk-bot-reset");
      if (resetEl) {
        resetEl.addEventListener("click", (e) => {
          e.preventDefault();
          app.botPartyOverride = null;
          app.errorMsg = "";
          app.infoMsg = `相手（${BOT_NAME}）の使用パーティを通常（おまかせ）に戻しました。`;
          app.screen = "PD_LIST";
          render();
        });
      }
      root.querySelectorAll("[data-bot-saved]").forEach((el) => {
        el.addEventListener("click", (e) => {
          e.preventDefault();
          const idx = parseInt(el.dataset.botSaved, 10);
          const mons = app.parties[idx];
          try {
            if (!Array.isArray(mons) || mons.length < 3) {
              throw new Error("対戦には3匹以上のポケモンが必要です。");
            }
            const normalized = mons.map((m) => PD0.normalizeMon(m, VOCAB));
            const ruleErr = checkPartyPlayable(normalized);
            if (ruleErr) throw new Error(ruleErr);
          } catch (err) {
            app.infoMsg = "";
            app.errorMsg = `No.${idx + 1} は相手パーティに指定できません（${err && err.message ? err.message : String(err)}）。`;
            render();
            return;
          }
          app.botPartyOverride = { kind: "saved", idx };
          app.errorMsg = "";
          app.infoMsg = `相手（${BOT_NAME}）の使用パーティを「登録パーティ No.${idx + 1}」に指定しました。自分のパーティを選んで対戦してください。`;
          app.screen = "PD_LIST";
          render();
        });
      });
      document.getElementById("lnk-bot-pool").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_BOT_POOL_LIST";
        render();
      });
      document.getElementById("lnk-bot-back").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_BOT_POOL_LIST") {
      setTitle(`相手パーティ指定（${BOT_NAME}プール）`);
      const currentOv = getBotPartyOverrideInfo();
      const pool = Array.isArray(DATA.botPool) ? DATA.botPool : [];
      const listHtml = pool
        .map((entry, idx) => {
          const { line1, line2 } = formatPartySummaryLines(entry.mons);
          const secondLine = line2 ? `\n　　   　${esc(line2)}` : "";
          const mark =
            currentOv && currentOv.kind === "pool" && currentOv.teamId === entry.id
              ? "　【指定中】"
              : "";
          const weightText =
            entry.drawWeight > 0 ? `（出現率 ${formatWeightPct(entry.drawWeight)}%）` : "";
          return (
            `${esc(entry.id)}${esc(weightText)}${mark}<br>` +
            `<tt><pre>　　<a href="#" data-bot-pool="${idx}">No.${idx + 1}</a> ${esc(line1)}${secondLine}</pre></tt><br>`
          );
        })
        .join("");

      root.innerHTML =
        `<h1 style="color:Goldenrod">相手パーティ指定（${esc(BOT_NAME)}プール）</h1>` +
        renderNoticeBanner() +
        `${esc(BOT_NAME)}が普段使用しているパーティプールから選べます。<br><br>` +
        listHtml +
        `<a href="#" id="lnk-bot-pool-back">戻る</a>`;

      root.querySelectorAll("[data-bot-pool]").forEach((el) => {
        el.addEventListener("click", (e) => {
          e.preventDefault();
          const idx = parseInt(el.dataset.botPool, 10);
          const entry = pool[idx];
          if (!entry) return;
          app.botPartyOverride = { kind: "pool", teamId: entry.id };
          app.errorMsg = "";
          app.infoMsg = `相手（${BOT_NAME}）の使用パーティを「${BOT_NAME}プール No.${idx + 1}（${entry.id}）」に指定しました。自分のパーティを選んで対戦してください。`;
          app.screen = "PD_LIST";
          render();
        });
      });
      document.getElementById("lnk-bot-pool-back").addEventListener("click", (e) => {
        e.preventDefault();
        app.errorMsg = "";
        app.infoMsg = "";
        app.screen = "PD_BOT_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PS_PREPARING") {
      setTitle("PokemonBattleシミュレーター　準備中");
      root.innerHTML = `<br><br><center>対戦を準備しています...</center>`;
      return;
    }

    if (app.screen === "PS_CHECK") {
      setTitle("PokemonBattleシミュレータ");
      if (!app.match || !app.playerParty || !app.botParty) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      const draft = app.checkDraft || { sente: "", checks: {} };
      const formRows = app.playerParty
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          const slotStr = String(idx + 1);
          const radioChecked = draft.sente === slotStr ? " checked" : "";
          const boxChecked = draft.checks[idx] ? " checked" : "";
          return (
            `<input type="radio" name="SENTE" value="${slotStr}"${radioChecked}>` +
            `<input type="checkbox" name="P${slotStr}" value="1"${boxChecked}>${esc(sp.jp)}<br>`
          );
        })
        .join("\n");

      root.innerHTML =
        `<h1 style="color:Goldenrod">ポケモン選択</h1>` +
        renderNoticeBanner() +
        `<center><table border>` +
        `<tr><td>${esc(BOT_NAME)}</td><td rowspan="2" width="80">　</td><td>${esc(app.playerName)}</td></tr>` +
        `<tr><td valign="middle">${renderPreviewRosterRows(app.botParty, false)}</td>` +
        `<td valign="middle">${renderPreviewRosterRows(app.playerParty, true)}</td></tr>` +
        `</table></center>` +
        `<form id="form-check">` +
        formRows +
        `<br>　　　　<input type="submit" value="送信">　<input type="button" id="btn-check-back" value="戻る">` +
        `</form>`;

      document.getElementById("form-check").addEventListener("submit", (e) => {
        e.preventDefault();
        const form = e.target;
        const senteVal = form.elements.SENTE.value;
        const checks = {};
        for (let i = 0; i < app.playerParty.length; i++) {
          const cb = form.elements[`P${i + 1}`];
          if (cb && cb.checked) checks[i] = true;
        }
        app.checkDraft = { sente: senteVal, checks };

        if (!senteVal) {
          app.errorMsg = "先発ポケモン（左の丸ボタン）を選んでください。";
          render();
          return;
        }
        const leadIdx = parseInt(senteVal, 10) - 1;
        const bench = [];
        for (let i = 0; i < app.playerParty.length; i++) {
          if (i === leadIdx) continue;
          if (checks[i]) bench.push(i);
        }
        const picked = [leadIdx, ...bench];
        if (picked.length !== 3) {
          app.errorMsg = "先発1匹と控え2匹（合計3匹）を選んでください。";
          render();
          return;
        }
        const totalLv = picked.reduce((acc, idx) => acc + app.playerParty[idx].level, 0);
        if (totalLv > 155) {
          app.errorMsg = `選出した3匹のレベル合計が ${totalLv} です（155以下にしてください）。`;
          render();
          return;
        }
        app.errorMsg = "";
        app.pendingPickOrder = picked;
        app.screen = "PS_SELECT";
        render();
      });

      document.getElementById("btn-check-back").addEventListener("click", () => {
        closeActiveMatch();
        app.errorMsg = "";
        app.checkDraft = null;
        app.screen = app.returnToPartyScreen;
        render();
      });
      return;
    }

    if (app.screen === "PS_SELECT") {
      setTitle("PokemonBattleシミュレータ");
      if (!app.match || !app.pendingPickOrder) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      const rowsHtml = app.pendingPickOrder
        .map((idx) => renderSelectedMonRow(app.playerParty[idx]))
        .join("\n");

      root.innerHTML =
        `<br><br><br><br><font size="+2" color="GoldenRod">選択確認</font>` +
        `<table border>` +
        `<tr align="center"><td>ＬＶ</td><td>　種族　　</td><td>ＨＰ</td><td>状態</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>持ち物</td></tr>` +
        rowsHtml +
        `</table><br><br><p align="left">` +
        `<input type="button" id="btn-select-ok" value="OK"><br><br>` +
        `<input type="button" id="btn-select-cancel" value="CANCEL">` +
        `</p>`;

      const okBtn = document.getElementById("btn-select-ok");
      const cancelBtn = document.getElementById("btn-select-cancel");
      okBtn.addEventListener("click", async () => {
        if (app.waitingBot || !app.match) return;
        const seq = app.matchSeq;
        app.waitingBot = true;
        okBtn.disabled = true;
        cancelBtn.disabled = true;
        scheduleWaitScreen(seq, "PS_BATTLE");
        try {
          await app.match.selectTeams(app.pendingPickOrder);
          if (seq !== app.matchSeq) return;
          clearWaitScreenTimer();
          app.errorMsg = "";
          app.waitingBot = false;
          app.screen = "PS_BATTLE";
          render();
        } catch (err) {
          if (seq !== app.matchSeq) return;
          clearWaitScreenTimer();
          if (err && err.fatal) {
            enterFatalScreen(err);
            return;
          }
          app.waitingBot = false;
          app.errorMsg = err && err.message ? err.message : String(err);
          app.screen = "PS_CHECK";
          render();
        }
      });
      cancelBtn.addEventListener("click", () => {
        if (app.waitingBot) return;
        app.screen = "PS_CHECK";
        render();
      });
      return;
    }

    if (app.screen === "PS_BATTLE") {
      if (app.waitingBot && app.showWaitScreen) {
        setTitle("PokemonBattleシミュレーター　入力待ち");
        root.innerHTML = `<br><br><center>相手の入力を待っています...</center>`;
        return;
      }

      if (!app.match) {
        enterFatalScreen(new Error("対戦セッションが見つかりませんでした。"));
        return;
      }

      const snap = app.match.getSnapshot();
      setTitle(`PokemonBattleシミュレーター TURN-${snap.turn}`);

      if (snap.phase === "FINISHED") {
        app.screen = "PS_END";
        render();
        return;
      }

      if (snap.phase === "ERROR") {
        enterFatalScreen(
          new Error("対戦状態が不整合となったため継続できませんでした。ページを再読み込みしてください。")
        );
        return;
      }

      if (snap.phase === "CHANGE") {
        const optsHtml = renderOptionsHtml(snap.options || []);
        root.innerHTML =
          `<br>` +
          renderNoticeBanner() +
          snap.lastTurnHtml +
          `<br>次に出すポケモンを選んでください。<br><center>` +
          `<form id="form-change"><select name="MOVE">${optsHtml}</select>　　` +
          `<input type="submit" value="交換"></form></center>`;

        document.getElementById("form-change").addEventListener("submit", async (e) => {
          e.preventDefault();
          if (app.waitingBot || !app.match) return;
          const formEl = e.target;
          const val = formEl.elements.MOVE.value;
          const seq = app.matchSeq;
          app.waitingBot = true;
          const submitEl = formEl.querySelector('input[type="submit"]');
          if (submitEl) submitEl.disabled = true;
          if (formEl.elements.MOVE) formEl.elements.MOVE.disabled = true;
          scheduleWaitScreen(seq, null);
          try {
            await app.match.submitPlayerOption(val);
            if (seq !== app.matchSeq) return;
            clearWaitScreenTimer();
            app.errorMsg = "";
            app.waitingBot = false;
            render();
          } catch (err) {
            if (seq !== app.matchSeq) return;
            clearWaitScreenTimer();
            if (err && err.fatal) {
              enterFatalScreen(err);
              return;
            }
            app.waitingBot = false;
            app.errorMsg = err && err.message ? err.message : String(err);
            render();
          }
        });
        return;
      }

      const b = snap.botActive;
      const p = snap.playerActive;
      if (!b || !p) {
        enterFatalScreen(
          new Error("場のポケモン情報を取得できなかったため継続できませんでした。ページを再読み込みしてください。")
        );
        return;
      }
      const optsHtml = renderOptionsHtml(snap.options || []);

      root.innerHTML =
        renderNoticeBanner() +
        `<table border width="100%">` +
        `<tr>` +
        `<td nowrap width="150" align="center">${esc(snap.botName)}</td>` +
        `<td rowspan="4" width="100%" align="center">` +
        `<form id="form-move"><select name="MOVE">${optsHtml}</select>&nbsp;&nbsp;&nbsp;&nbsp;` +
        `<input type="submit" value="決定"></form></td>` +
        `<td nowrap width="150" align="center">${esc(snap.playerName)}</td>` +
        `</tr>` +
        `<tr>` +
        `<td nowrap width="150" align="center">${esc(b.jp)}${esc(b.gender)} L${b.level}</td>` +
        `<td nowrap width="150" align="center">${esc(p.jp)}${esc(p.gender)} L${p.level}</td>` +
        `</tr>` +
        `<tr>` +
        `<td nowrap width="150" align="center">ＨＰ ${b.hp}/${b.maxHp}</td>` +
        `<td nowrap width="150" align="center">ＨＰ ${p.hp}/${p.maxHp}</td>` +
        `</tr>` +
        `<tr>` +
        `<td nowrap width="150" align="center">${esc(snap.statusJp[b.status] || "　")}</td>` +
        `<td nowrap width="150" align="center">${esc(snap.statusJp[p.status] || "　")}</td>` +
        `</tr>` +
        `</table>` +
        `<hr width="100%">` +
        snap.lastTurnHtml +
        `<p align="right"><a href="#" id="lnk-pdat">データ</a>／<a href="#" id="lnk-llog">ログを見る</a></p>`;

      document.getElementById("form-move").addEventListener("submit", async (e) => {
        e.preventDefault();
        if (app.waitingBot || !app.match) return;
        const formEl = e.target;
        const val = formEl.elements.MOVE.value;
        const seq = app.matchSeq;
        app.waitingBot = true;
        const submitEl = formEl.querySelector('input[type="submit"]');
        if (submitEl) submitEl.disabled = true;
        if (formEl.elements.MOVE) formEl.elements.MOVE.disabled = true;
        scheduleWaitScreen(seq, null);
        try {
          await app.match.submitPlayerOption(val);
          if (seq !== app.matchSeq) return;
          clearWaitScreenTimer();
          app.errorMsg = "";
          app.waitingBot = false;
          render();
        } catch (err) {
          if (seq !== app.matchSeq) return;
          clearWaitScreenTimer();
          if (err && err.fatal) {
            enterFatalScreen(err);
            return;
          }
          app.waitingBot = false;
          app.errorMsg = err && err.message ? err.message : String(err);
          render();
        }
      });
      document.getElementById("lnk-pdat").addEventListener("click", (e) => {
        e.preventDefault();
        if (app.waitingBot) return;
        app.prevBattleScreen = "PS_BATTLE";
        app.screen = "PS_PDAT";
        render();
      });
      document.getElementById("lnk-llog").addEventListener("click", (e) => {
        e.preventDefault();
        if (app.waitingBot) return;
        app.prevBattleScreen = "PS_BATTLE";
        openLlogScreen();
      });
      return;
    }

    if (app.screen === "PS_PDAT") {
      if (!app.match) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      const snap = app.match.getSnapshot();
      setTitle(`PokemonBattleシミュレーター TURN-${snap.turn}`);
      const rowsHtml = snap.playerTeam
        .map((m) => {
          const mvCells = [0, 1, 2, 3]
            .map((i) => {
              const mv = m.moves[i];
              return mv
                ? `<td align="center">${esc(mv.jp)}(${mv.pp})</td>`
                : `<td align="center">　</td>`;
            })
            .join("");
          return (
            `<tr><td align="right">${m.level}</td>` +
            `<td align="center">${esc(m.jp)}${esc(m.gender)}</td>` +
            `<td align="center">${m.hp}／${m.maxHp}</td>` +
            `<td align="center">${esc(snap.statusJp[m.status] || "　")}</td>` +
            mvCells +
            `<td align="center">${esc(m.itemJp || "なし")}</td></tr>`
          );
        })
        .join("\n");

      root.innerHTML =
        `<br><br><br><br><table width="100%"><tr>` +
        `<td><font size="+2" color="GOLDENROD">手持ちステータス一覧</font></td>` +
        `<td align="right">相手の残り：${snap.botRemaining}</td>` +
        `</tr></table><center><table border>` +
        `<tr align="center"><td>ＬＶ</td><td>　種族　　</td><td>ＨＰ</td><td>状態</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>持ち物</td></tr>` +
        rowsHtml +
        `</table><br><br><br>` +
        `<p align="right"><a href="#" id="lnk-pdat-back">戻る</a></p></center>`;

      document.getElementById("lnk-pdat-back").addEventListener("click", (e) => {
        e.preventDefault();
        app.screen = app.prevBattleScreen;
        render();
      });
      return;
    }

    if (app.screen === "PS_LLOG") {
      if (!app.match) {
        app.screen = "PD_LIST";
        render();
        return;
      }
      const snap = app.match.getSnapshot();
      setTitle(`PokemonBattleシミュレーター TURN-${snap.turn}`);

      let bodyLogs;
      if (app.llogError) {
        bodyLogs = `<br><p><font color="red"><b>ERROR! ${esc(app.llogError)}</b></font></p>`;
      } else if (app.llogEntries === null) {
        bodyLogs = `<br><center>ログを読み込んでいます...</center>`;
      } else {
        bodyLogs = app.llogEntries
          .map((t) => `<br><center><hr width="83%"></center><br><br>\n${t}`)
          .join("\n");
        if (snap.phase === "FINISHED") {
          bodyLogs += `<br><center>${renderOutcomeBannerHtml(snap)}</center><br>`;
        }
      }

      root.innerHTML =
        `<br><br><center><table border>` +
        `<tr><td>${esc(snap.botName)}</td><td rowspan="2" width="80" align="center"><b><font size="+2" color="Red">ＶＳ</font></b></td><td>${esc(snap.playerName)}</td></tr>` +
        `<tr><td valign="middle">${renderPreviewRosterRows(snap.botRoster, false)}</td>` +
        `<td valign="middle">${renderPreviewRosterRows(snap.playerRoster, true)}</td></tr>` +
        `</table></center>` +
        bodyLogs +
        `<p align="right">` +
        (snap.phase !== "FINISHED" ? `<a href="#" id="lnk-llog-pdat">データ</a>／` : "") +
        `<a href="#" id="lnk-llog-back">戻る</a></p>`;

      const pdatEl = document.getElementById("lnk-llog-pdat");
      if (pdatEl) {
        pdatEl.addEventListener("click", (e) => {
          e.preventDefault();
          app.screen = "PS_PDAT";
          render();
        });
      }
      document.getElementById("lnk-llog-back").addEventListener("click", (e) => {
        e.preventDefault();
        app.screen = app.prevBattleScreen;
        render();
      });
      return;
    }

    if (app.screen === "PS_END") {
      if (!app.match) {
        app.screen = "TITLE";
        render();
        return;
      }
      const snap = app.match.getSnapshot();
      setTitle("PokemonBattleシミュレーター");
      const bannerHtml = renderOutcomeBannerHtml(snap);

      root.innerHTML =
        `<br><br>` +
        snap.lastTurnHtml +
        `<br><center>${bannerHtml}</center><br><br><br>` +
        `<p align="right"><a href="#" id="lnk-end-llog">ログを見る</a>／<a href="#" id="lnk-end-title">終了</a></p>`;

      document.getElementById("lnk-end-llog").addEventListener("click", (e) => {
        e.preventDefault();
        app.prevBattleScreen = "PS_END";
        openLlogScreen();
      });
      document.getElementById("lnk-end-title").addEventListener("click", (e) => {
        e.preventDefault();
        closeActiveMatch();
        app.screen = "TITLE";
        render();
      });
      return;
    }

    if (app.screen === "PS_FATAL") {
      setTitle("PokemonBattleシミュレーター（避難所）");
      const linkHtml = app.fatalRemedyUrl
        ? `<p><a href="${esc(app.fatalRemedyUrl)}">${esc(app.fatalRemedyUrl)}</a></p>`
        : "";
      root.innerHTML =
        `<font color="Goldenrod" size="+2">PokemonBattleシミュレーター（避難所）</font><br><br>` +
        `<p><font color="red"><b>ERROR! ${esc(app.fatalErrorMsg)}</b></font></p>` +
        linkHtml +
        `<p>` +
        `<input type="button" id="btn-fatal-reload" value="ページを再読み込み">　` +
        `<input type="button" id="btn-fatal-list" value="パーティ一覧に戻る">` +
        `</p>`;

      document.getElementById("btn-fatal-reload").addEventListener("click", () => {
        location.reload();
      });
      document.getElementById("btn-fatal-list").addEventListener("click", () => {
        app.fatalErrorMsg = "";
        app.fatalRemedyUrl = "";
        app.errorMsg = "";
        app.screen = "PD_LIST";
        render();
      });
    }
  }

  function openLlogScreen() {
    app.llogEntries = null;
    app.llogError = "";
    app.screen = "PS_LLOG";
    const seq = app.matchSeq;
    render();
    if (!app.match) return;
    app.match
      .getTurnLogs()
      .then((logs) => {
        if (seq !== app.matchSeq || app.screen !== "PS_LLOG") return;
        app.llogEntries = logs;
        render();
      })
      .catch((err) => {
        if (seq !== app.matchSeq || app.screen !== "PS_LLOG") return;
        app.llogError = err && err.message ? err.message : String(err);
        render();
      });
  }

  function boot() {
    window.__REFUGE_BOOTED__ = true;
    render();
    BACKEND.warmup().then(() => {
      updateTitleEnvUi();
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
