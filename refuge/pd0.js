// Pure Castle PD0 26-field codec, vocabulary lookup, and Saved-HTML parser.
// Bit-for-bit aligned with crates/castle-wire/src/wire.rs and vocab.rs.
(function (root) {
  function foldFullwidth(s) {
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c >= 0xff01 && c <= 0xff5e) out += String.fromCharCode(c - 0xfee0);
      else if (c === 0x3000) out += " ";
      else out += s[i];
    }
    return out;
  }

  function toKatakana(s) {
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c >= 0x3041 && c <= 0x3096) out += String.fromCharCode(c + 0x60);
      else out += s[i];
    }
    return out;
  }

  function normKey(raw, keepGender) {
    let s = foldFullwidth(String(raw || ""));
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (/\s/.test(ch) || ch === "◯" || ch === "○" || ch === "●") continue;
      if (!keepGender && (ch === "♂" || ch === "♀")) continue;
      if ("−－―‐–—-".includes(ch)) {
        out += "ー";
        continue;
      }
      out += ch.toLowerCase();
    }
    return out;
  }

  function buildVocab(data) {
    const speciesById = new Map();
    const speciesByNum = new Map();
    const speciesByKey = new Map();
    const speciesByKana = new Map();

    for (const sp of data.species) {
      speciesById.set(sp.id, sp);
      speciesByNum.set(sp.num, sp);
      const k = normKey(sp.jp, true);
      speciesByKey.set(k, sp);
      speciesByKana.set(toKatakana(k), sp);
      speciesByKey.set(sp.id, sp);
    }

    const moveById = new Map();
    const moveByNum = new Map();
    const moveByKey = new Map();
    const moveByKana = new Map();

    for (const mv of data.moves) {
      moveById.set(mv.id, mv);
      moveByNum.set(mv.num, mv);
      const k = normKey(mv.jp, false);
      moveByKey.set(k, mv);
      moveByKana.set(toKatakana(k), mv);
      moveByKey.set(mv.id, mv);
    }
    for (const [jp, id] of Object.entries(data.moveAliases || {})) {
      const mv = moveById.get(id);
      if (!mv) continue;
      const k = normKey(jp, false);
      moveByKey.set(k, mv);
      moveByKana.set(toKatakana(k), mv);
    }

    const itemById = new Map();
    const itemByCode = new Map();
    const itemByKey = new Map();
    const itemByKana = new Map();

    for (const it of data.items) {
      itemById.set(it.id, it);
      itemByCode.set(it.code, it);
      const k = normKey(it.jp, false);
      itemByKey.set(k, it);
      itemByKana.set(toKatakana(k), it);
      itemByKey.set(it.id, it);
    }
    for (const [jp, id] of Object.entries(data.itemAliases || {})) {
      const it = itemById.get(id);
      if (!it) continue;
      const k = normKey(jp, false);
      itemByKey.set(k, it);
      itemByKana.set(toKatakana(k), it);
    }

    function lookupSpecies(raw) {
      const k = normKey(raw, true);
      if (!k) return null;
      if (speciesByKey.has(k)) return speciesByKey.get(k);
      const stripped = k.endsWith("♂") || k.endsWith("♀") ? k.slice(0, -1) : k;
      if (speciesByKey.has(stripped)) return speciesByKey.get(stripped);
      const kk = toKatakana(k);
      if (speciesByKana.has(kk)) return speciesByKana.get(kk);
      const kks = toKatakana(stripped);
      if (speciesByKana.has(kks)) return speciesByKana.get(kks);
      return null;
    }

    function lookupMove(raw) {
      const k = normKey(raw, false);
      if (!k || k === "ー" || k === "なし") return null;
      if (moveByKey.has(k)) return moveByKey.get(k);
      const kk = toKatakana(k);
      if (moveByKana.has(kk)) return moveByKana.get(kk);
      return null;
    }

    function lookupItem(raw) {
      const k = normKey(raw, false);
      if (!k || k === "ー" || k === "なし") return { id: "", code: 0, jp: "" };
      if (itemByKey.has(k)) return itemByKey.get(k);
      const kk = toKatakana(k);
      if (itemByKana.has(kk)) return itemByKana.get(kk);
      return null;
    }

    return {
      speciesById,
      speciesByNum,
      moveById,
      moveByNum,
      itemById,
      itemByCode,
      lookupSpecies,
      lookupMove,
      lookupItem,
    };
  }

  function parseKo(koRaw) {
    const clean = foldFullwidth(String(koRaw || "FFFF")).trim().toUpperCase();
    if (!/^[0-9A-F]{4}$/.test(clean)) return null;
    return [
      parseInt(clean[0], 16),
      parseInt(clean[1], 16),
      parseInt(clean[2], 16),
      parseInt(clean[3], 16),
    ];
  }

  function calcHpDv(atkDv, defDv, speDv, spcDv) {
    return ((atkDv & 1) << 3) | ((defDv & 1) << 2) | ((speDv & 1) << 1) | (spcDv & 1);
  }

  function calcMaxHp(baseHp, hpDv, doHp, level) {
    return Math.floor((((baseHp + hpDv) * 2 + doHp) * level) / 100) + level + 10;
  }

  function calcStat(baseStat, dv, doVal, level) {
    return Math.floor((((baseStat + dv) * 2 + doVal) * level) / 100) + 5;
  }

  function calcGender(sp, atkDv) {
    if (!sp) return "";
    if (sp.gm === "N") return "";
    if (sp.gm === "M") return "♂";
    if (sp.gm === "F") return "♀";
    const cutoff = parseInt(sp.gm, 10);
    return atkDv <= cutoff ? "♀" : "♂";
  }

  function calcHiddenPower(atkDv, defDv, speDv, spcDv) {
    const types = [
      "Fighting", "Flying", "Poison", "Ground",
      "Rock", "Bug", "Ghost", "Steel",
      "Fire", "Water", "Grass", "Electric",
      "Psychic", "Ice", "Dragon", "Dark",
    ];
    const typeIdx = ((atkDv & 3) << 2) | (defDv & 3);
    const v =
      ((atkDv >> 3) << 3) |
      ((defDv >> 3) << 2) |
      ((speDv >> 3) << 1) |
      (spcDv >> 3);
    const power = Math.floor((5 * v + (spcDv & 3)) / 2) + 31;
    return { type: types[typeIdx], power };
  }

  function normalizeMon(mon, vocab) {
    const sp = vocab.speciesById.get(mon.speciesId) || vocab.lookupSpecies(mon.species || "");
    if (!sp) throw new Error(`不明な種族です: ${mon.species || mon.speciesId}`);
    const level = Number(mon.level);
    if (!Number.isInteger(level) || level < 1 || level > 100) {
      throw new Error(`レベルは1〜100で指定してください: ${mon.level}`);
    }
    const dvs = parseKo(mon.ko || "FFFF");
    if (!dvs) throw new Error(`個体値は4桁の16進数(0〜F)で指定してください: ${mon.ko}`);
    const rawDos = Array.isArray(mon.dos) && mon.dos.length === 5 ? mon.dos : [63, 63, 63, 63, 63];
    const dos = rawDos.map((v) => {
      const n = Number(v);
      if (!Number.isInteger(n) || n < 0 || n > 63) {
        throw new Error(`努力値は0〜63で指定してください: ${v}`);
      }
      return n;
    });

    const rawMoves = Array.isArray(mon.moves) ? mon.moves : [];
    const rawPpups = Array.isArray(mon.ppups) ? mon.ppups : [];
    const moves = [];
    const ppups = [];
    const seen = new Set();
    for (let i = 0; i < 4; i++) {
      const raw = rawMoves[i];
      if (!raw) continue;
      const nk = normKey(raw, false);
      if (!nk || nk === "ー" || nk === "なし") continue;
      const mv = vocab.moveById.get(raw) || vocab.lookupMove(raw);
      if (!mv) throw new Error(`不明な技です: ${raw}`);
      if (seen.has(mv.num)) throw new Error(`同じ技が重複しています: ${mv.jp}`);
      seen.add(mv.num);
      let ppup = rawPpups[i] !== undefined ? Number(rawPpups[i]) : 3;
      if (!Number.isInteger(ppup) || ppup < 0 || ppup > 3) ppup = 3;
      if (mv.noPp) ppup = 0;
      moves.push(mv.id);
      ppups.push(ppup);
    }
    if (moves.length === 0) throw new Error(`${sp.jp}の技を1つ以上入力してください`);

    let itemId = "";
    if (mon.itemId !== undefined && mon.itemId !== null && mon.itemId !== "") {
      const it = vocab.itemById.get(mon.itemId);
      if (!it) throw new Error(`未対応のアイテムです: ${mon.itemId}`);
      itemId = it.id;
    } else if (mon.item) {
      const it = vocab.lookupItem(mon.item);
      if (!it) throw new Error(`未対応のアイテムです: ${mon.item}`);
      itemId = it.id;
    }

    return {
      speciesId: sp.id,
      level,
      itemId,
      moves,
      ppups,
      ko: dvs.map((d) => d.toString(16).toUpperCase()).join(""),
      dos,
    };
  }

  function encodePd0(mons, vocab) {
    if (!Array.isArray(mons) || mons.length < 1 || mons.length > 6) {
      throw new Error("パーティは1〜6匹で指定してください");
    }
    const recs = [];
    for (const rawMon of mons) {
      const m = normalizeMon(rawMon, vocab);
      const sp = vocab.speciesById.get(m.speciesId);
      const [atkDv, defDv, speDv, spcDv] = parseKo(m.ko);
      const hpDv = calcHpDv(atkDv, defDv, speDv, spcDv);
      const maxHp = calcMaxHp(sp.bs[0], hpDv, m.dos[0], m.level);

      const moveCodes = [0, 0, 0, 0];
      const movePps = [0, 0, 0, 0];
      const ppUps = [0, 0, 0, 0];
      for (let i = 0; i < m.moves.length; i++) {
        const mv = vocab.moveById.get(m.moves[i]);
        const ppup = mv.noPp ? 0 : m.ppups[i];
        moveCodes[i] = mv.num + 1;
        movePps[i] = mv.pp + Math.floor(mv.pp / 5) * ppup;
        ppUps[i] = ppup;
      }
      const itemCode = m.itemId ? vocab.itemById.get(m.itemId).code : 0;

      recs.push(
        [
          sp.num,
          m.level,
          atkDv.toString(16).toUpperCase(),
          defDv.toString(16).toUpperCase(),
          speDv.toString(16).toUpperCase(),
          spcDv.toString(16).toUpperCase(),
          m.dos[0],
          m.dos[1],
          m.dos[2],
          m.dos[3],
          m.dos[4],
          moveCodes[0],
          moveCodes[1],
          moveCodes[2],
          moveCodes[3],
          movePps[0],
          movePps[1],
          movePps[2],
          movePps[3],
          ppUps[0],
          ppUps[1],
          ppUps[2],
          ppUps[3],
          maxHp,
          0,
          itemCode,
        ].join("_")
      );
    }
    return "1_x_" + recs.join("_x_");
  }

  function decodePd0(rawStr, vocab) {
    let s = String(rawStr || "").trim();
    if (s.startsWith("1_x_")) s = s.slice(4);
    else if (s.startsWith("0_x_")) s = s.slice(4);
    const parts = s.split("_x_").filter(Boolean);
    if (parts.length < 1 || parts.length > 6) {
      throw new Error(`PD0レコード数が不正です (${parts.length})`);
    }
    const mons = [];
    for (let idx = 0; idx < parts.length; idx++) {
      const f = parts[idx].split("_");
      if (f.length < 26) {
        throw new Error(`${idx + 1}匹目のフィールド数が不足しています (${f.length})`);
      }
      const spNum = parseInt(f[0], 10);
      const sp = vocab.speciesByNum.get(spNum);
      if (!sp) throw new Error(`${idx + 1}匹目の種族番号が不明です (${f[0]})`);
      const level = parseInt(f[1], 10);
      if (!Number.isInteger(level) || level < 1 || level > 100) {
        throw new Error(`${idx + 1}匹目のレベルが不正です (${f[1]})`);
      }
      const ko = (f[2] + f[3] + f[4] + f[5]).toUpperCase();
      if (!parseKo(ko)) throw new Error(`${idx + 1}匹目の個体値が不正です (${ko})`);
      const dos = [6, 7, 8, 9, 10].map((i) => {
        const v = parseInt(f[i], 10);
        return Number.isInteger(v) ? Math.max(0, Math.min(63, v)) : 63;
      });
      const moves = [];
      const ppups = [];
      for (let m = 0; m < 4; m++) {
        const code = parseInt(f[11 + m], 10);
        if (!code || code <= 0) continue;
        const mv = vocab.moveByNum.get(code - 1);
        if (!mv) throw new Error(`${idx + 1}匹目の技コードが不明です (${code})`);
        const ppup = Math.max(0, Math.min(3, parseInt(f[19 + m], 10) || 0));
        moves.push(mv.id);
        ppups.push(mv.noPp ? 0 : ppup);
      }
      const itemCode = parseInt(f[25], 10) || 0;
      let itemId = "";
      if (itemCode !== 0) {
        const it = vocab.itemByCode.get(itemCode);
        if (!it) throw new Error(`${idx + 1}匹目のアイテムコードが不明です (${itemCode})`);
        itemId = it.id;
      }
      mons.push({ speciesId: sp.id, level, itemId, moves, ppups, ko, dos });
    }
    return mons;
  }

  function decodeHtmlBytes(uint8) {
    if (typeof uint8 === "string") return uint8;
    // Detect EUC-JP meta or invalid UTF-8 and decode via TextDecoder('euc-jp').
    try {
      const asciiHead = String.fromCharCode(...uint8.slice(0, Math.min(512, uint8.length)));
      if (/charset\s*=\s*euc-jp/i.test(asciiHead)) {
        return new TextDecoder("euc-jp").decode(uint8);
      }
    } catch (_) {}
    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(uint8);
    } catch (_) {
      try {
        return new TextDecoder("euc-jp").decode(uint8);
      } catch (_) {
        return new TextDecoder("utf-8").decode(uint8);
      }
    }
  }

  function extractSavedHtmlParties(rawInput, vocab) {
    const text = decodeHtmlBytes(rawInput);
    const pd0Strings = [];

    // 1. Single-party Saved HTML: <INPUT TYPE=HIDDEN NAME=C VALUE="1_x_...">
    const cRe = /<input\b[^>]*\bname\s*=\s*["']?c["']?[^>]*\bvalue\s*=\s*["']?([^"'\s>]+)["']?/gi;
    let m;
    while ((m = cRe.exec(text)) !== null) {
      if (m[1] && m[1].includes("_x_")) pd0Strings.push(m[1]);
    }

    // 2. wait2.cgi multi-party transfer HTML: <input type="hidden" name="PD" value="0,1_x_...,1,1_x_...,">
    const pdRe = /<input\b[^>]*\bname\s*=\s*["']?pd["']?[^>]*\bvalue\s*=\s*["']([^"']+)["']/gi;
    while ((m = pdRe.exec(text)) !== null) {
      const chunks = m[1].split(",");
      for (const ch of chunks) {
        const t = ch.trim();
        if (t.includes("_x_") && /^\d+_/.test(t)) pd0Strings.push(t);
      }
    }

    // 3. Fallback: bare 1_x_... tokens in raw text or cookie snippet
    if (pd0Strings.length === 0) {
      const bareRe = /1_x_[0-9A-Fa-f_x]+/g;
      while ((m = bareRe.exec(text)) !== null) {
        pd0Strings.push(m[0]);
      }
    }

    const dedup = [];
    const seen = new Set();
    const parties = [];
    for (const s of pd0Strings) {
      if (seen.has(s)) continue;
      seen.add(s);
      dedup.push(s);
      parties.push(decodePd0(s, vocab));
    }
    return parties;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function buildSavedHtml(mons, vocab) {
    const pd0 = encodePd0(mons, vocab);
    const rows = mons
      .map((m, idx) => {
        const sp = vocab.speciesById.get(m.speciesId);
        const mvNames = [0, 1, 2, 3].map((i) => {
          const mid = m.moves[i];
          return mid ? vocab.moveById.get(mid).jp : "　　　−　　　";
        });
        const itemJp = m.itemId ? vocab.itemById.get(m.itemId).jp : "　　　−　　　";
        return (
          `<TR><TD>${idx + 1}</TD><TD ALIGN="right">${m.level}</TD>` +
          `<TD>${escapeHtml(sp.jp)}</TD>` +
          mvNames.map((n) => `<TD>${escapeHtml(n)}</TD>`).join("") +
          `<TD>${escapeHtml(itemJp)}</TD></TR>`
        );
      })
      .join("\n");

    return (
      `<HTML><HEAD>\n` +
      `<META HTTP-EQUIV="Content-Type" CONTENT="text/html;charset=UTF-8">\n` +
      `<TITLE>ポケモンパーティ構築</TITLE>\n` +
      `</HEAD><BODY BGCOLOR="snow">\n` +
      `<h1 STYLE="COLOR:Goldenrod">Pokemon Battle simulator Saved Party</h1><table border>\n` +
      `<tr ALIGN="center"><td> </td><td>ＬＶ</td><td>　種族　　</td><td>　　技１　　　</td><td>　　技２　　　</td><td>　　技３　　　</td><td>　　技４　　　</td><td>　　アイテム　　</td></tr>\n` +
      `${rows}\n` +
      `</table><p><FORM action="http://psense.lib.net/_/PDINPUT.cgi" method="post">` +
      `<INPUT TYPE=HIDDEN NAME=ACTION VALUE=RECEPT>` +
      `<INPUT TYPE=HIDDEN NAME=C VALUE="${escapeHtml(pd0)}">` +
      `<INPUT TYPE=submit value="再現"></FORM></p></body></html>\n`
    );
  }

  function displayWidth(s) {
    let w = 0;
    for (const ch of String(s || "")) {
      w += ch.charCodeAt(0) <= 0x7f ? 1 : 2;
    }
    return w;
  }

  function padCastle(s, width) {
    const diff = width - displayWidth(s);
    return diff > 0 ? s + " ".repeat(diff) : s;
  }

  const api = {
    foldFullwidth,
    toKatakana,
    normKey,
    buildVocab,
    parseKo,
    calcHpDv,
    calcMaxHp,
    calcStat,
    calcGender,
    calcHiddenPower,
    normalizeMon,
    encodePd0,
    decodePd0,
    extractSavedHtmlParties,
    buildSavedHtml,
    escapeHtml,
    padCastle,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RefugePd0 = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
