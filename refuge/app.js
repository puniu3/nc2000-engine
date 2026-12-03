// Faithful Gym Leader's Castle (PS.cgi / PDINPUT.cgi / PDINPUT2.cgi) static mock UI ("避難所").
// Preserves exact 1990s Castle layout, labels, colors (snow / Goldenrod), and screen flow.
(function () {
  const DATA = window.REFUGE_DATA;
  const PD0 = window.RefugePd0;
  const BACKEND = window.RefugeBackend;
  const VOCAB = PD0.buildVocab(DATA);
  const esc = PD0.escapeHtml;

  const STORAGE_PARTIES_KEY = "nc2000_refuge_parties_v1";
  const STORAGE_NAME_KEY = "nc2000_refuge_trainer_name_v1";
  const BOT_NAME = "NC2000Bot";

  const app = {
    screen: "TITLE",
    playerName: loadSavedName(),
    parties: loadSavedParties(),
    errorMsg: "",
    infoMsg: "",
    // PDINPUT state
    currentCban: 0, // 0-based index into app.parties
    editSlot: 0, // 0-based mon index
    newDraftMons: [],
    newForm: defaultMonForm(),
    newAppendToCban: null, // null = creating new party, number = appending to existing party
    bulkRows: [],
    rentalIndex: 0,
    // PS battle state
    playerParty: null,
    botParty: null,
    pendingPickOrder: null, // [leadIdx, bench1Idx, bench2Idx]
    match: null,
    waitingBot: false,
    prevBattleScreen: "PS_BATTLE",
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
    } catch (_) {}
  }

  function loadSavedParties() {
    try {
      const raw = localStorage.getItem(STORAGE_PARTIES_KEY);
      if (!raw) return [];
      const arr = JSON.parse(raw);
      if (!Array.isArray(arr)) return [];
      const out = [];
      for (const s of arr) {
        try {
          out.push(PD0.decodePd0(s, VOCAB));
        } catch (_) {}
      }
      return out;
    } catch (_) {
      return [];
    }
  }

  function persistParties() {
    try {
      const encoded = app.parties.map((mons) => PD0.encodePd0(mons, VOCAB));
      localStorage.setItem(STORAGE_PARTIES_KEY, JSON.stringify(encoded));
    } catch (_) {}
  }

  function formatPartySummaryLines(mons) {
    const cells = mons.map((m) => {
      const sp = VOCAB.speciesById.get(m.speciesId);
      const name = PD0.padCastle(sp.jp, 10);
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
        level: parseInt(PD0.foldFullwidth(f.lv), 10),
        item: f.item,
        moves: f.waza,
        ppups: f.ppup.map((x) => parseInt(x, 10)),
        ko: f.ko,
        dos: f.dos.map((x) => parseInt(PD0.foldFullwidth(x), 10)),
      },
      VOCAB
    );
  }

  function formFromMon(m) {
    const sp = VOCAB.speciesById.get(m.speciesId);
    const it = m.itemId ? VOCAB.itemById.get(m.itemId).jp : "";
    const waza = [0, 1, 2, 3].map((i) => (m.moves[i] ? VOCAB.moveById.get(m.moves[i]).jp : ""));
    const ppup = [0, 1, 2, 3].map((i) => String(m.ppups && m.ppups[i] !== undefined ? m.ppups[i] : 3));
    return {
      lv: String(m.level),
      syu: sp.jp,
      waza,
      ppup,
      item: it,
      dos: (m.dos || [63, 63, 63, 63, 63]).map(String),
      ko: m.ko || "FFFF",
    };
  }

  function ppupOptionsHtml(selectedVal) {
    const sel = String(selectedVal ?? "3");
    return ["0", "1", "2", "3"]
      .map((v) => `<OPTION VALUE="${v}"${v === sel ? " SELECTED" : ""}>${v}`)
      .join("");
  }

  function renderMonInputFields(f) {
    return (
      `<TT>` +
      `ＬＶ <INPUT TYPE="text" NAME="LV" SIZE="3" MAXLENGTH="3" VALUE="${esc(f.lv)}">` +
      `　種族 <INPUT TYPE="text" NAME="SYU" SIZE="10" MAXLENGTH="10" VALUE="${esc(f.syu)}">` +
      `　　　　　　ポイントアップ<BR>` +
      [0, 1, 2, 3]
        .map(
          (i) =>
            `　　 技${i + 1} <INPUT TYPE="text" NAME="WAZA${i + 1}" SIZE="14" MAXLENGTH="14" VALUE="${esc(f.waza[i])}">` +
            `　　　　　　　　<SELECT NAME="PPUP${i + 1}">${ppupOptionsHtml(f.ppup[i])}</SELECT><BR>`
        )
        .join("") +
      `アイテム <INPUT TYPE="text" NAME="ITEM" SIZE="14" MAXLENGTH="14" VALUE="${esc(f.item)}">` +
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

  function renderPreviewRosterRows(mons, rightSide) {
    return mons
      .map((m) => {
        const sp = VOCAB.speciesById.get(m.speciesId);
        const [atkDv] = PD0.parseKo(m.ko || "FFFF");
        const gender = PD0.calcGender(sp, atkDv) || "　";
        const namePad = rightSide
          ? (sp.jp.length <= 4 ? "　" + PD0.padCastle(sp.jp, 8) : PD0.padCastle(sp.jp, 10))
          : PD0.padCastle(sp.jp, 10);
        const lvStr = String(m.level).padStart(2, " ");
        const itemMark = m.itemId ? "◯" : "　";
        return `<tt>${esc(namePad)}${esc(gender)}<b> LV ${lvStr}</b>${itemMark}</tt><br>`;
      })
      .join("\n");
  }

  function renderSelectedMonRow(m) {
    const sp = VOCAB.speciesById.get(m.speciesId);
    const [atkDv, defDv, speDv, spcDv] = PD0.parseKo(m.ko || "FFFF");
    const hpDv = PD0.calcHpDv(atkDv, defDv, speDv, spcDv);
    const dos = m.dos || [63, 63, 63, 63, 63];
    const maxHp = PD0.calcMaxHp(sp.bs[0], hpDv, dos[0], m.level);
    const mvCells = [0, 1, 2, 3]
      .map((i) => {
        const mid = m.moves[i];
        if (!mid) return `<TD ALIGN="center">　</TD>`;
        const mv = VOCAB.moveById.get(mid);
        const ppup = mv.noPp ? 0 : (m.ppups && m.ppups[i] !== undefined ? m.ppups[i] : 3);
        const pp = mv.pp + Math.floor(mv.pp / 5) * ppup;
        return `<TD ALIGN="center">${esc(mv.jp)}(${pp})</TD>`;
      })
      .join("");
    const itemJp = m.itemId ? VOCAB.itemById.get(m.itemId).jp : "なし";
    return (
      `<TR><TD ALIGN="right">${m.level}</TD>` +
      `<TD ALIGN="center">${esc(sp.jp)}</TD>` +
      `<TD ALIGN="center">${maxHp}／${maxHp}</TD>` +
      `<TD ALIGN="center"></TD>` +
      mvCells +
      `<TD ALIGN="center">${esc(itemJp)}</TD></TR>`
    );
  }

  async function startMatchWithParty(mons) {
    if (!mons || mons.length < 3) {
      app.errorMsg = "対戦には3匹以上のポケモンが必要です。";
      render();
      return;
    }
    app.errorMsg = "";
    app.infoMsg = "";
    app.playerParty = mons.map((m) => PD0.normalizeMon(m, VOCAB));
    app.waitingBot = true;
    app.screen = "PS_PREPARING";
    render();
    try {
      const match = await BACKEND.createMatch(
        BOT_NAME,
        app.playerName || "プレイヤー",
        app.playerParty,
        VOCAB,
        PD0,
        DATA
      );
      app.match = match;
      app.botParty = match.getSnapshot().botRoster;
      app.pendingPickOrder = null;
      app.waitingBot = false;
      app.screen = "PS_CHECK";
      render();
    } catch (err) {
      app.waitingBot = false;
      app.errorMsg = err && err.message ? err.message : String(err);
      app.screen = "PD_LIST";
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

  function setTitle(t) {
    document.title = t;
  }

  function render() {
    const root = document.getElementById("castle-root");
    if (!root) return;

    if (app.screen === "TITLE") {
      setTitle("PokemonBattleシミュレーター（避難所）");
      const st = BACKEND ? BACKEND.getStatus() : { mode: "mock", detail: "" };
      const engineNote =
        st.mode === "wasm"
          ? `<br><br><p align="right"><font size="-1" color="gray">WASM (${esc(st.detail)})</font></p>`
          : "";
      root.innerHTML =
        `<font color="Goldenrod" size="+3">PokemonBattleシミュレーター（避難所）</font>` +
        `<br><br>` +
        renderNoticeBanner() +
        `<center>` +
        `<font size="+1">${esc(BOT_NAME)}さんがエントリーしています。</font><br>` +
        `<table border><tr><td>メッセージ</td><td>よろしくお願いします（本館混雑時の避難所です）</td></tr></table>` +
        `</center>` +
        `<form id="form-entry">` +
        `名前 <input name="NAME" type="text" size="14" maxlength="24" value="${esc(app.playerName)}"><br>` +
        `パス <input name="PASS" type="text" size="8" maxlength="8" value="">　　　　　　　　` +
        `<input type="submit" value="参加">` +
        `</form>` +
        engineNote;

      document.getElementById("form-entry").addEventListener("submit", (e) => {
        e.preventDefault();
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

      root.innerHTML =
        `<h1 style="color:Goldenrod">ポケモンパーティ入力</h1>` +
        renderNoticeBanner() +
        listHtml +
        `<b>※注意</b><br>` +
        `避難所は本館（psense.lib.net）とは別サーバーなため、本館のパーティは自動では引き継がれません。<br>` +
        `初回のみ「新規パーティ作成」「保存用ＨＴＭＬから再現」「レンタルパーティの使用」のいずれかをご利用ください。<br>` +
        `一度登録したパーティはこのブラウザに保存され、次回からそのまま使用できます。<br><br>` +
        `<a href="#" id="lnk-new">新規パーティ作成</a>／` +
        `<a href="#" id="lnk-rental">レンタルパーティの使用</a>／` +
        `<a href="#" id="lnk-import">保存用ＨＴＭＬから再現</a>／` +
        `<a href="#" id="lnk-clear">ゴミデータのクリア</a>` +
        `<br><br><a href="#" id="lnk-back-title">エントリー画面に戻る</a>`;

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
          app.parties.splice(idx, 1);
          persistParties();
          app.errorMsg = "";
          app.infoMsg = `No.${idx + 1} を削除しました。`;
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
        app.parties = app.parties.filter((m) => Array.isArray(m) && m.length > 0);
        persistParties();
        app.errorMsg = "";
        app.infoMsg = "不要なデータを整理しました。";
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
      const mons = app.parties[app.currentCban] || [];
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
        startMatchWithParty(mons);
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
        app.errorMsg = "";
        app.screen = app.newAppendToCban !== null ? "PD_VIEW" : "PD_LIST";
        render();
      });
      return;
    }

    if (app.screen === "PD_NEW_CHECK") {
      setTitle("ポケモンパーティ入力");
      const parsed = monFromForm(app.newForm);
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
        const nextList = app.newDraftMons.concat([parsed]);
        if (!finish && nextList.length < 6) {
          app.newDraftMons = nextList;
          app.newForm = defaultMonForm();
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
        persistParties();
        app.newDraftMons = [];
        app.newAppendToCban = null;
        app.errorMsg = "";
        app.infoMsg = `登録パーティナンバー.${app.currentCban + 1} を保存しました。`;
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
          app.errorMsg = err.message;
          render();
        }
      });
      return;
    }

    if (app.screen === "PD_EDIT_MON") {
      setTitle("ポケモンパーティ入力");
      const mons = app.parties[app.currentCban];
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
          persistParties();
          app.errorMsg = "";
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
            `<td bgcolor="Gray"><input type="text" name="SYU${i}" size="10" maxlength="10" value="${esc(r.syu)}"></td>` +
            [0, 1, 2, 3]
              .map(
                (m) =>
                  `<td align="center"><input type="text" name="WAZA${i}_${m}" size="14" maxlength="14" value="${esc(r.waza[m])}"></td>`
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

      const saveBulk = (asNew) => {
        syncRows();
        try {
          const parsed = [];
          for (let i = 0; i < app.bulkRows.length; i++) {
            const r = app.bulkRows[i];
            if (!r.syu && r.waza.every((w) => !w)) continue;
            parsed.push(monFromForm(r));
          }
          if (parsed.length === 0) throw new Error("ポケモンを1匹以上入力してください");
          if (asNew) {
            app.parties.push(parsed);
            app.currentCban = app.parties.length - 1;
          } else {
            app.parties[app.currentCban] = parsed;
          }
          persistParties();
          app.errorMsg = "";
          app.infoMsg = `登録パーティナンバー.${app.currentCban + 1} を保存しました。`;
          app.screen = "PD_VIEW";
          render();
        } catch (err) {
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
      document.getElementById("btn-bulk-apply").addEventListener("click", () => saveBulk(false));
      document.getElementById("btn-bulk-overwrite").addEventListener("click", () => saveBulk(false));
      document.getElementById("btn-bulk-saveas").addEventListener("click", () => saveBulk(true));
      document.getElementById("btn-bulk-back").addEventListener("click", () => {
        app.errorMsg = "";
        app.screen = "PD_VIEW";
        render();
      });
      return;
    }

    if (app.screen === "PD_SAVED_HTML") {
      setTitle("ポケモンパーティ構築");
      const mons = app.parties[app.currentCban];
      const savedHtml = PD0.buildSavedHtml(mons, VOCAB);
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
        `<input type="submit" value="再現">　` +
        `<input type="button" id="btn-import-back" value="戻る">` +
        `</form>`;

      document.getElementById("form-import-html").addEventListener("submit", async (e) => {
        e.preventDefault();
        const files = document.getElementById("file-saved-html").files;
        if (!files || files.length === 0) {
          app.errorMsg = "ＨＴＭＬファイルを選択してください。";
          render();
          return;
        }
        try {
          let added = 0;
          for (const file of files) {
            const buf = new Uint8Array(await file.arrayBuffer());
            const parties = PD0.extractSavedHtmlParties(buf, VOCAB);
            for (const p of parties) {
              app.parties.push(p);
              added += 1;
            }
          }
          if (added === 0) {
            throw new Error("パーティデータが見つかりませんでした（保存用ＨＴＭＬまたは wait2.cgi のファイルを選択してください）。");
          }
          persistParties();
          app.errorMsg = "";
          app.infoMsg = `${added} 件のパーティを再現しました。`;
          if (added === 1) {
            app.currentCban = app.parties.length - 1;
            app.screen = "PD_VIEW";
          } else {
            app.screen = "PD_LIST";
          }
          render();
        } catch (err) {
          app.errorMsg = err.message;
          render();
        }
      });
      document.getElementById("btn-import-back").addEventListener("click", () => {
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
        listHtml +
        `<a href="#" id="lnk-rental-back">戻る</a>`;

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
        `<table border>` +
        `<tr align="center"><td> </td><td>ＬＶ</td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　　アイテム　　</td></tr>` +
        rowsHtml +
        `</table>` +
        `<table border><tr><td nowrap>コメント</td><td>${esc(r.comment)}</td></tr></table><p>` +
        `<input type="button" id="btn-rental-decide" value="決定"><br>` +
        `<input type="button" id="btn-rental-save" value="自分のパーティに保存"><br>` +
        `<input type="button" id="btn-rental-view-back" value="戻る">` +
        `</p>`;

      document.getElementById("btn-rental-decide").addEventListener("click", () => {
        startMatchWithParty(r.mons);
      });
      document.getElementById("btn-rental-save").addEventListener("click", () => {
        const copy = r.mons.map((m) => PD0.normalizeMon(m, VOCAB));
        app.parties.push(copy);
        persistParties();
        app.currentCban = app.parties.length - 1;
        app.infoMsg = `登録パーティナンバー.${app.currentCban + 1} として保存しました。`;
        app.screen = "PD_VIEW";
        render();
      });
      document.getElementById("btn-rental-view-back").addEventListener("click", () => {
        app.screen = "PD_RENTAL_LIST";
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
      const formRows = app.playerParty
        .map((m, idx) => {
          const sp = VOCAB.speciesById.get(m.speciesId);
          return (
            `<input type="radio" name="SENTE" value="${idx + 1}">` +
            `<input type="checkbox" name="P${idx + 1}" value="1">${esc(sp.jp)}<br>`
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
        `<br>　　　　<input type="submit" value="送信">` +
        `</form>`;

      document.getElementById("form-check").addEventListener("submit", (e) => {
        e.preventDefault();
        const form = e.target;
        const senteVal = form.elements.SENTE.value;
        if (!senteVal) {
          app.errorMsg = "先発ポケモン（左の丸ボタン）を選んでください。";
          render();
          return;
        }
        const leadIdx = parseInt(senteVal, 10) - 1;
        const bench = [];
        for (let i = 0; i < app.playerParty.length; i++) {
          if (i === leadIdx) continue;
          const cb = form.elements[`P${i + 1}`];
          if (cb && cb.checked) bench.push(i);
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
      return;
    }

    if (app.screen === "PS_SELECT") {
      setTitle("PokemonBattleシミュレータ");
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

      document.getElementById("btn-select-ok").addEventListener("click", async () => {
        app.waitingBot = true;
        app.screen = "PS_BATTLE";
        render();
        try {
          await app.match.selectTeams(app.pendingPickOrder);
          app.errorMsg = "";
        } catch (err) {
          app.errorMsg = err && err.message ? err.message : String(err);
          app.screen = "PS_CHECK";
        } finally {
          app.waitingBot = false;
          render();
        }
      });
      document.getElementById("btn-select-cancel").addEventListener("click", () => {
        app.screen = "PS_CHECK";
        render();
      });
      return;
    }

    if (app.screen === "PS_BATTLE") {
      if (app.waitingBot) {
        setTitle("PokemonBattleシミュレーター　入力待ち");
        root.innerHTML =
          `<br><br><center>相手の入力を待っています...</center>`;
        return;
      }

      const snap = app.match.getSnapshot();
      setTitle(`PokemonBattleシミュレーター TURN-${snap.turn}`);

      if (snap.phase === "FINISHED") {
        app.screen = "PS_END";
        render();
        return;
      }

      if (snap.phase === "CHANGE") {
        const optsHtml = snap.options
          .map((o) => `<option value="${esc(o.value)}">${esc(o.label)}</option>`)
          .join("");
        root.innerHTML =
          `<br>` +
          renderNoticeBanner() +
          snap.lastTurnHtml +
          `<br>次に出すポケモンを選んでください。<br><center>` +
          `<form id="form-change"><select name="MOVE">${optsHtml}</select>　　` +
          `<input type="submit" value="交換"></form></center>`;

        document.getElementById("form-change").addEventListener("submit", async (e) => {
          e.preventDefault();
          const val = e.target.elements.MOVE.value;
          app.waitingBot = true;
          render();
          try {
            await app.match.submitPlayerOption(val);
            app.errorMsg = "";
          } catch (err) {
            app.errorMsg = err && err.message ? err.message : String(err);
          } finally {
            app.waitingBot = false;
            render();
          }
        });
        return;
      }

      const b = snap.botActive;
      const p = snap.playerActive;
      const optsHtml = snap.options
        .map(
          (o) =>
            `<option value="${esc(o.value)}"${o.disabled ? " disabled" : ""}>${esc(o.label)}</option>`
        )
        .join("");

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
        const val = e.target.elements.MOVE.value;
        app.waitingBot = true;
        render();
        try {
          await app.match.submitPlayerOption(val);
          app.errorMsg = "";
        } catch (err) {
          app.errorMsg = err && err.message ? err.message : String(err);
        } finally {
          app.waitingBot = false;
          render();
        }
      });
      document.getElementById("lnk-pdat").addEventListener("click", (e) => {
        e.preventDefault();
        app.prevBattleScreen = "PS_BATTLE";
        app.screen = "PS_PDAT";
        render();
      });
      document.getElementById("lnk-llog").addEventListener("click", (e) => {
        e.preventDefault();
        app.prevBattleScreen = "PS_BATTLE";
        app.screen = "PS_LLOG";
        render();
      });
      return;
    }

    if (app.screen === "PS_PDAT") {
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
      const snap = app.match.getSnapshot();
      setTitle(`PokemonBattleシミュレーター TURN-${snap.turn}`);
      const bodyLogs = snap.turnLogs
        .map((t) => `<br><center><hr width="83%"></center><br><br>\n${t}`)
        .join("\n");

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
      const snap = app.match.getSnapshot();
      setTitle("PokemonBattleシミュレーター");
      let bannerHtml;
      if (snap.winner === "PLAYER") {
        bannerHtml = `<font size="+2" color="GoldenRod">${esc(snap.playerName)}　ＷＩＮ！</font>`;
      } else if (snap.winner === "BOT") {
        bannerHtml = `<font size="+2" color="GoldenRod">${esc(snap.botName)}　ＷＩＮ！</font>`;
      } else {
        bannerHtml = `<font size="+2" color="Black">ＤＲＡＷ！</font>`;
      }

      root.innerHTML =
        `<br><br>` +
        snap.lastTurnHtml +
        `<br><center>${bannerHtml}</center><br><br><br>` +
        `<p align="right"><a href="#" id="lnk-end-llog">ログを見る</a>／<a href="#" id="lnk-end-title">終了</a></p>`;

      document.getElementById("lnk-end-llog").addEventListener("click", (e) => {
        e.preventDefault();
        app.prevBattleScreen = "PS_END";
        app.screen = "PS_LLOG";
        render();
      });
      document.getElementById("lnk-end-title").addEventListener("click", (e) => {
        e.preventDefault();
        app.match = null;
        app.screen = "TITLE";
        render();
      });
    }
  }

  function boot() {
    render();
    if (BACKEND && BACKEND.warmup) {
      BACKEND.warmup().then(() => {
        if (app.screen === "TITLE") render();
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
