// Pure Castle PD0 26-field codec, vocabulary lookup, and Saved-HTML parser.
// Bit-for-bit aligned with crates/castle-wire/src/wire.rs and vocab.rs.
(function (root) {
  function foldFullwidth(s) {
    let out = "";
    const str = String(s === undefined || s === null ? "" : s);
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      if (c >= 0xff01 && c <= 0xff5e) out += String.fromCharCode(c - 0xfee0);
      else if (c === 0x3000) out += " ";
      else out += str[i];
    }
    return out;
  }

  function parseStrictInt(raw) {
    if (typeof raw === "number") {
      return Number.isInteger(raw) ? raw : NaN;
    }
    const clean = foldFullwidth(raw).trim();
    if (!/^\d+$/.test(clean)) return NaN;
    return parseInt(clean, 10);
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
    const s = foldFullwidth(raw);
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
    const raw = koRaw === undefined || koRaw === null ? "FFFF" : koRaw;
    const clean = foldFullwidth(raw).trim().toUpperCase();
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
    if (!mon || typeof mon !== "object") {
      throw new Error("ポケモンデータの形式が不正です");
    }
    const sp = vocab.speciesById.get(mon.speciesId) || vocab.lookupSpecies(mon.species || "");
    if (!sp) throw new Error(`不明な種族です: ${mon.species || mon.speciesId || ""}`);

    const level = parseStrictInt(mon.level);
    if (!Number.isInteger(level) || level < 1 || level > 100) {
      throw new Error(`レベルは1〜100の整数で指定してください: ${mon.level}`);
    }

    const koInput = mon.ko === undefined || mon.ko === null || String(mon.ko).trim() === "" ? "FFFF" : mon.ko;
    const dvs = parseKo(koInput);
    if (!dvs) throw new Error(`個体値は4桁の16進数(0〜F)で指定してください: ${mon.ko}`);

    let rawDos;
    if (mon.dos === undefined || mon.dos === null) {
      rawDos = [63, 63, 63, 63, 63];
    } else if (Array.isArray(mon.dos) && mon.dos.length === 5) {
      rawDos = mon.dos;
    } else {
      throw new Error("努力値は5項目で指定してください");
    }
    const dos = rawDos.map((v) => {
      const n = parseStrictInt(v);
      if (!Number.isInteger(n) || n < 0 || n > 63) {
        throw new Error(`努力値は0〜63の整数で指定してください: ${v}`);
      }
      return n;
    });

    const rawMoves = Array.isArray(mon.moves) ? mon.moves : [];
    if (rawMoves.length > 4) {
      throw new Error(`技は最大4つまでです (${rawMoves.length})`);
    }
    const rawPpups = Array.isArray(mon.ppups) ? mon.ppups : [];
    const moves = [];
    const ppups = [];
    const seen = new Set();
    for (let i = 0; i < rawMoves.length; i++) {
      const raw = rawMoves[i];
      if (!raw) continue;
      const nk = normKey(raw, false);
      if (!nk || nk === "ー" || nk === "なし") continue;
      const mv = vocab.moveById.get(raw) || vocab.lookupMove(raw);
      if (!mv) throw new Error(`不明な技です: ${raw}`);
      if (seen.has(mv.num)) throw new Error(`同じ技が重複しています: ${mv.jp}`);
      seen.add(mv.num);
      let ppup;
      if (rawPpups[i] === undefined || rawPpups[i] === null || rawPpups[i] === "") {
        ppup = 3;
      } else {
        ppup = parseStrictInt(rawPpups[i]);
        if (!Number.isInteger(ppup) || ppup < 0 || ppup > 3) {
          throw new Error(`ポイントアップは0〜3で指定してください: ${rawPpups[i]}`);
        }
      }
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
    } else if (mon.item !== undefined && mon.item !== null && String(mon.item).trim() !== "") {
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
    let s = String(rawStr === undefined || rawStr === null ? "" : rawStr).trim();
    if (s.startsWith("1_x_") || s.startsWith("0_x_")) {
      s = s.slice(4);
    } else {
      throw new Error("PD0データの先頭形式が不正です");
    }
    if (!s) {
      throw new Error("PD0レコードが空です");
    }
    const parts = s.split("_x_");
    if (parts.length < 1 || parts.length > 6) {
      throw new Error(`PD0レコード数が不正です (${parts.length})`);
    }
    const mons = [];
    for (let idx = 0; idx < parts.length; idx++) {
      if (!parts[idx]) {
        throw new Error(`${idx + 1}匹目のPD0レコードが空です`);
      }
      const f = parts[idx].split("_");
      if (f.length !== 26) {
        throw new Error(`${idx + 1}匹目のフィールド数が不正です (${f.length}/26)`);
      }
      const spNum = parseStrictInt(f[0]);
      const sp = Number.isInteger(spNum) ? vocab.speciesByNum.get(spNum) : null;
      if (!sp) throw new Error(`${idx + 1}匹目の種族番号が不明です (${f[0]})`);

      const level = parseStrictInt(f[1]);
      if (!Number.isInteger(level) || level < 1 || level > 100) {
        throw new Error(`${idx + 1}匹目のレベルが不正です (${f[1]})`);
      }

      for (let d = 2; d <= 5; d++) {
        if (!/^[0-9A-Fa-f]$/.test(f[d])) {
          throw new Error(`${idx + 1}匹目の個体値が不正です (${f[2]}${f[3]}${f[4]}${f[5]})`);
        }
      }
      const ko = (f[2] + f[3] + f[4] + f[5]).toUpperCase();

      const dos = [];
      for (let i = 6; i <= 10; i++) {
        const v = parseStrictInt(f[i]);
        if (!Number.isInteger(v) || v < 0 || v > 63) {
          throw new Error(`${idx + 1}匹目の努力値が不正です (${f[i]})`);
        }
        dos.push(v);
      }

      const moves = [];
      const ppups = [];
      const seenMoveCodes = new Set();
      for (let m = 0; m < 4; m++) {
        const code = parseStrictInt(f[11 + m]);
        if (!Number.isInteger(code)) {
          throw new Error(`${idx + 1}匹目の技コードが不正です (${f[11 + m]})`);
        }
        const ppStored = parseStrictInt(f[15 + m]);
        if (!Number.isInteger(ppStored)) {
          throw new Error(`${idx + 1}匹目のPP値が不正です (${f[15 + m]})`);
        }
        const ppup = parseStrictInt(f[19 + m]);
        if (!Number.isInteger(ppup) || ppup < 0 || ppup > 3) {
          throw new Error(`${idx + 1}匹目のポイントアップ値が不正です (${f[19 + m]})`);
        }
        if (code === 0) {
          if (ppStored !== 0 || ppup !== 0) {
            throw new Error(`${idx + 1}匹目の空き技スロットに不正なPP値が設定されています`);
          }
          continue;
        }
        const mv = vocab.moveByNum.get(code - 1);
        if (!mv) throw new Error(`${idx + 1}匹目の技コードが不明です (${code})`);
        if (seenMoveCodes.has(code)) {
          throw new Error(`${idx + 1}匹目に同じ技が重複しています (${mv.jp})`);
        }
        if (mv.noPp && ppup !== 0) {
          throw new Error(`${idx + 1}匹目の技(${mv.jp})にポイントアップは設定できません`);
        }
        const expectedPp = mv.pp + Math.floor(mv.pp / 5) * (mv.noPp ? 0 : ppup);
        if (ppStored !== expectedPp) {
          throw new Error(`${idx + 1}匹目の技(${mv.jp})のPP値が不整合です (${ppStored}/${expectedPp})`);
        }
        seenMoveCodes.add(code);
        moves.push(mv.id);
        ppups.push(mv.noPp ? 0 : ppup);
      }
      if (moves.length === 0) {
        throw new Error(`${idx + 1}匹目(${sp.jp})の技が1つも設定されていません`);
      }

      const maxHpField = parseStrictInt(f[23]);
      const fixedField = parseStrictInt(f[24]);
      const itemCode = parseStrictInt(f[25]);
      if (!Number.isInteger(maxHpField) || !Number.isInteger(fixedField) || !Number.isInteger(itemCode)) {
        throw new Error(`${idx + 1}匹目の末尾フィールドが不正です`);
      }
      const dvs = parseKo(ko);
      const expectedMaxHp = calcMaxHp(sp.bs[0], calcHpDv(dvs[0], dvs[1], dvs[2], dvs[3]), dos[0], level);
      if (maxHpField !== expectedMaxHp) {
        throw new Error(`${idx + 1}匹目の最大HP値が不整合です (${maxHpField}/${expectedMaxHp})`);
      }
      if (fixedField !== 0) {
        throw new Error(`${idx + 1}匹目の予約フィールドが不正です (${fixedField})`);
      }

      let itemId = "";
      if (itemCode !== 0) {
        const it = vocab.itemByCode.get(itemCode);
        if (!it) throw new Error(`${idx + 1}匹目のアイテムコードが不明です (${itemCode})`);
        itemId = it.id;
      }

      mons.push(
        normalizeMon(
          { speciesId: sp.id, level, itemId, moves, ppups, ko, dos },
          vocab
        )
      );
    }
    return mons;
  }

  function decodeHtmlBytes(raw) {
    if (typeof raw === "string") return raw;
    const uint8 = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
    if (uint8.length >= 2) {
      if (uint8[0] === 0xff && uint8[1] === 0xfe) {
        return new TextDecoder("utf-16le").decode(uint8);
      }
      if (uint8[0] === 0xfe && uint8[1] === 0xff) {
        return new TextDecoder("utf-16be").decode(uint8);
      }
    }
    if (uint8.length >= 3 && uint8[0] === 0xef && uint8[1] === 0xbb && uint8[2] === 0xbf) {
      return new TextDecoder("utf-8").decode(uint8);
    }

    // Inspect ASCII head for declared charset (up to 2048 bytes).
    let asciiHead = "";
    const headLen = Math.min(2048, uint8.length);
    for (let i = 0; i < headLen; i++) {
      asciiHead += String.fromCharCode(uint8[i]);
    }
    const charsetMatch = asciiHead.match(/charset\s*=\s*["']?([a-zA-Z0-9_-]+)/i);
    if (charsetMatch) {
      const cs = charsetMatch[1].toLowerCase();
      if (cs === "euc-jp" || cs === "euc_jp" || cs === "x-euc-jp") {
        try {
          return new TextDecoder("euc-jp").decode(uint8);
        } catch (_) {}
      } else if (
        cs === "shift_jis" ||
        cs === "shift-jis" ||
        cs === "sjis" ||
        cs === "x-sjis" ||
        cs === "windows-31j" ||
        cs === "ms932"
      ) {
        try {
          return new TextDecoder("shift_jis").decode(uint8);
        } catch (_) {}
      } else if (cs === "utf-16" || cs === "utf-16le") {
        try {
          return new TextDecoder("utf-16le").decode(uint8);
        } catch (_) {}
      } else if (cs === "utf-16be") {
        try {
          return new TextDecoder("utf-16be").decode(uint8);
        } catch (_) {}
      }
    }

    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(uint8);
    } catch (_) {}
    try {
      return new TextDecoder("euc-jp").decode(uint8);
    } catch (_) {}
    try {
      return new TextDecoder("shift_jis").decode(uint8);
    } catch (_) {}
    return new TextDecoder("utf-8").decode(uint8);
  }

  function decodeHtmlEntities(s) {
    return String(s || "").replace(/&(#x[0-9a-fA-F]+|#\d+|quot|apos|amp|lt|gt);/g, (m, code) => {
      const low = code.toLowerCase();
      if (low === "quot") return '"';
      if (low === "apos") return "'";
      if (low === "amp") return "&";
      if (low === "lt") return "<";
      if (low === "gt") return ">";
      if (low.startsWith("#x")) {
        const n = parseInt(low.slice(2), 16);
        return Number.isFinite(n) ? String.fromCodePoint(n) : m;
      }
      if (low.startsWith("#")) {
        const n = parseInt(low.slice(1), 10);
        return Number.isFinite(n) ? String.fromCodePoint(n) : m;
      }
      return m;
    });
  }

  function extractInputElements(htmlText) {
    // Prefer real browser DOMParser (immune to comments, scripts, attribute ordering, and entities).
    if (typeof DOMParser !== "undefined") {
      try {
        const doc = new DOMParser().parseFromString(htmlText, "text/html");
        const inputs = doc.querySelectorAll("input");
        const out = [];
        for (let i = 0; i < inputs.length; i++) {
          const el = inputs[i];
          const name = (el.getAttribute("name") || "").trim().toLowerCase();
          const value = el.getAttribute("value");
          if (name && value !== null) {
            out.push({ name, value });
          }
        }
        return out;
      } catch (_) {}
    }

    // Attribute-order-independent fallback for non-DOM runtimes (e.g., Node.js).
    const stripped = htmlText
      .replace(/<!--[\s\S]*?-->/g, " ")
      .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, " ")
      .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, " ");
    const out = [];
    const tagRe = /<input\b([^>]*)>/gi;
    const attrRe = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))/g;
    let tm;
    while ((tm = tagRe.exec(stripped)) !== null) {
      const attrsStr = tm[1];
      let name = "";
      let value = null;
      let am;
      attrRe.lastIndex = 0;
      while ((am = attrRe.exec(attrsStr)) !== null) {
        const k = am[1].toLowerCase();
        const v = decodeHtmlEntities(am[2] !== undefined ? am[2] : am[3] !== undefined ? am[3] : am[4]);
        if (k === "name") name = v.trim().toLowerCase();
        else if (k === "value") value = v;
      }
      if (name && value !== null) {
        out.push({ name, value });
      }
    }
    return out;
  }

  function extractSavedHtmlParties(rawInput, vocab) {
    const text = decodeHtmlBytes(rawInput);
    const entries = []; // { token, dedupKey: string | null }
    const inputs = extractInputElements(text);

    for (let i = 0; i < inputs.length; i++) {
      const inp = inputs[i];
      if (inp.name === "c") {
        const val = inp.value.trim();
        if (val.includes("_x_")) {
          entries.push({ token: val, dedupKey: "c:" + val });
        }
      } else if (inp.name === "pd") {
        // wait2.cgi multi-party transfer: "0,1_x_...,1,1_x_...,"
        // Slot indices are pure integers; any other non-empty chunk must validate cleanly
        // so damaged numbered slots fail loud instead of being silently dropped.
        const chunks = inp.value.split(",");
        for (let k = 0; k < chunks.length; k++) {
          const t = chunks[k].trim();
          if (!t || /^\d+$/.test(t)) continue;
          entries.push({ token: t, dedupKey: null });
        }
      }
    }

    // Fallback: bare 1_x_... / 0_x_... tokens only when no structured <input> was found.
    if (entries.length === 0) {
      const stripped = text
        .replace(/<!--[\s\S]*?-->/g, " ")
        .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, " ");
      const bareRe = /(?:^|[^0-9A-Za-z_])([01]_x_[0-9A-Za-z_]+)(?=$|[^0-9A-Za-z_])/g;
      let m;
      while ((m = bareRe.exec(stripped)) !== null) {
        entries.push({ token: m[1], dedupKey: "bare:" + m[1] });
      }
    }

    const seen = new Set();
    const parties = [];
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      if (e.dedupKey !== null) {
        if (seen.has(e.dedupKey)) continue;
        seen.add(e.dedupKey);
      }
      parties.push(decodePd0(e.token, vocab));
    }
    return parties;
  }

  function escapeHtml(s) {
    return String(s === undefined || s === null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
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
    for (const ch of String(s === undefined || s === null ? "" : s)) {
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
    parseStrictInt,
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
    decodeHtmlBytes,
    extractSavedHtmlParties,
    buildSavedHtml,
    escapeHtml,
    padCastle,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RefugePd0 = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
