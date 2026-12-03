// Playable Castle-format mock battle backend (placeholder seam for future WASM engine+bot).
// Emits authentic PS.cgi Japanese turn logs, PDAT rows, LLOG history, and MOVE options.
(function (root) {
  const PHYSICAL_TYPES = new Set([
    "Normal", "Fighting", "Poison", "Ground", "Flying", "Bug", "Rock", "Ghost", "Steel",
  ]);

  const TYPE_CHART = {
    Normal: { Rock: 0.5, Ghost: 0, Steel: 0.5 },
    Fire: { Fire: 0.5, Water: 0.5, Grass: 2, Ice: 2, Bug: 2, Rock: 0.5, Dragon: 0.5, Steel: 2 },
    Water: { Fire: 2, Water: 0.5, Grass: 0.5, Ground: 2, Rock: 2, Dragon: 0.5 },
    Electric: { Water: 2, Electric: 0.5, Grass: 0.5, Ground: 0, Flying: 2, Dragon: 0.5 },
    Grass: { Fire: 0.5, Water: 2, Grass: 0.5, Poison: 0.5, Ground: 2, Flying: 0.5, Bug: 0.5, Rock: 2, Dragon: 0.5, Steel: 0.5 },
    Ice: { Fire: 0.5, Water: 0.5, Grass: 2, Ice: 0.5, Ground: 2, Flying: 2, Dragon: 2, Steel: 0.5 },
    Fighting: { Normal: 2, Ice: 2, Poison: 0.5, Flying: 0.5, Psychic: 0.5, Bug: 0.5, Rock: 2, Ghost: 0, Dark: 2, Steel: 2 },
    Poison: { Grass: 2, Poison: 0.5, Ground: 0.5, Rock: 0.5, Ghost: 0.5, Steel: 0 },
    Ground: { Fire: 2, Electric: 2, Grass: 0.5, Poison: 2, Flying: 0, Bug: 0.5, Rock: 2, Steel: 2 },
    Flying: { Electric: 0.5, Grass: 2, Fighting: 2, Bug: 2, Rock: 0.5, Steel: 0.5 },
    Psychic: { Fighting: 2, Poison: 2, Psychic: 0.5, Dark: 0, Steel: 0.5 },
    Bug: { Fire: 0.5, Grass: 2, Fighting: 0.5, Poison: 0.5, Flying: 0.5, Psychic: 2, Ghost: 0.5, Dark: 2, Steel: 0.5 },
    Rock: { Fire: 2, Ice: 2, Fighting: 0.5, Ground: 0.5, Flying: 2, Bug: 2, Steel: 0.5 },
    Ghost: { Normal: 0, Psychic: 2, Ghost: 2, Dark: 0.5, Steel: 0.5 },
    Dragon: { Dragon: 2, Steel: 0.5 },
    Dark: { Fighting: 0.5, Psychic: 2, Ghost: 2, Dark: 0.5, Steel: 0.5 },
    Steel: { Fire: 0.5, Water: 0.5, Electric: 0.5, Ice: 2, Rock: 2, Steel: 0.5 },
  };

  const STATUS_JP = {
    "": "　",
    slp: "ねむり",
    par: "まひ",
    psn: "どく",
    tox: "猛毒",
    brn: "やけど",
    frz: "こおり",
    fnt: "ひんし",
  };

  function typeMult(moveType, defTypes) {
    const row = TYPE_CHART[moveType] || {};
    let m = 1;
    for (const dt of defTypes) {
      if (row[dt] !== undefined) m *= row[dt];
    }
    return m;
  }

  function instantiateMon(spec, vocab, pd0) {
    const sp = vocab.speciesById.get(spec.speciesId);
    const [atkDv, defDv, speDv, spcDv] = pd0.parseKo(spec.ko || "FFFF");
    const hpDv = pd0.calcHpDv(atkDv, defDv, speDv, spcDv);
    const dos = spec.dos || [63, 63, 63, 63, 63];
    const maxHp = pd0.calcMaxHp(sp.bs[0], hpDv, dos[0], spec.level);
    const atk = pd0.calcStat(sp.bs[1], atkDv, dos[1], spec.level);
    const def = pd0.calcStat(sp.bs[2], defDv, dos[2], spec.level);
    const spa = pd0.calcStat(sp.bs[3], spcDv, dos[4], spec.level);
    const spd = pd0.calcStat(sp.bs[4], spcDv, dos[4], spec.level);
    const spe = pd0.calcStat(sp.bs[5], speDv, dos[3], spec.level);
    const gender = pd0.calcGender(sp, atkDv);
    const hpInfo = pd0.calcHiddenPower(atkDv, defDv, speDv, spcDv);
    const moves = spec.moves.map((mid, i) => {
      const mv = vocab.moveById.get(mid);
      const ppup = mv.noPp ? 0 : (spec.ppups && spec.ppups[i] !== undefined ? spec.ppups[i] : 3);
      const maxPp = mv.pp + Math.floor(mv.pp / 5) * ppup;
      return {
        id: mv.id,
        jp: mv.jp,
        type: mv.id === "hiddenpower" ? hpInfo.type : mv.type,
        bp: mv.id === "hiddenpower" ? hpInfo.power : mv.bp,
        acc: mv.acc,
        pri: mv.pri,
        pp: maxPp,
        maxPp,
      };
    });
    const itemJp = spec.itemId ? vocab.itemById.get(spec.itemId).jp : "";
    return {
      speciesId: sp.id,
      jp: sp.jp,
      gender,
      level: spec.level,
      types: sp.types,
      hp: maxHp,
      maxHp,
      stats: { atk, def, spa, spd, spe },
      boosts: { atk: 0, def: 0, spe: 0 },
      status: "",
      sleepTurns: 0,
      itemId: spec.itemId || "",
      itemJp,
      moves,
    };
  }

  function boostFactor(stage) {
    const s = Math.max(-6, Math.min(6, stage));
    return s >= 0 ? (2 + s) / 2 : 2 / (2 - s);
  }

  function pickBotIndices(party) {
    // Pick up to 3 mons with level sum <= 155 (preferring highest-level ace + 2 lower).
    const idxs = party.map((_, i) => i);
    const combos = [];
    for (let a = 0; a < idxs.length; a++) {
      for (let b = a + 1; b < idxs.length; b++) {
        for (let c = b + 1; c < idxs.length; c++) {
          const sum = party[a].level + party[b].level + party[c].level;
          if (sum <= 155) combos.push([a, b, c]);
        }
      }
    }
    if (combos.length === 0) return idxs.slice(0, Math.min(3, idxs.length));
    const chosen = combos[Math.floor(Math.random() * combos.length)];
    // Randomize lead order
    const leadPos = Math.floor(Math.random() * chosen.length);
    const lead = chosen[leadPos];
    return [lead, ...chosen.filter((x) => x !== lead)];
  }

  function createMockMatch(botName, playerName, botPartySpecs, playerPartySpecs, vocab, pd0) {
    const esc = pd0.escapeHtml;
    const state = {
      botName,
      playerName,
      botRoster: botPartySpecs,
      playerRoster: playerPartySpecs,
      turn: 0,
      phase: "PREVIEW", // PREVIEW | INPUT | CHANGE | FINISHED
      winner: null, // "BOT" | "PLAYER" | "DRAW"
      botTeam: [],
      playerTeam: [],
      botActive: 0,
      playerActive: 0,
      lastTurnHtml: "",
      turnLogs: [],
    };

    function pLine(side, innerHtml) {
      const align = side === "BOT" ? "left" : "right";
      return `<P ALIGN="${align}">${innerHtml}</P>`;
    }

    function selectTeams(playerOrderIndices) {
      const botIndices = pickBotIndices(botPartySpecs);
      state.botTeam = botIndices.map((i) => instantiateMon(botPartySpecs[i], vocab, pd0));
      state.playerTeam = playerOrderIndices.map((i) => instantiateMon(playerPartySpecs[i], vocab, pd0));
      state.botActive = 0;
      state.playerActive = 0;
      state.turn = 0;
      state.phase = "INPUT";
      state.winner = null;

      const leadHtml =
        pLine("BOT", `<B>${esc(botName)}</B>は<B>${esc(state.botTeam[0].jp)}</B>を繰り出した！`) +
        "<BR><BR>\n" +
        pLine("PLAYER", `<B>${esc(playerName)}</B>は<B>${esc(state.playerTeam[0].jp)}</B>を繰り出した！`) +
        "<BR><BR>";
      state.lastTurnHtml = leadHtml;
      state.turnLogs = [leadHtml];
    }

    function aliveIndices(team) {
      const out = [];
      for (let i = 0; i < team.length; i++) {
        if (team[i].hp > 0) out.push(i);
      }
      return out;
    }

    function chooseBotAction() {
      const me = state.botTeam[state.botActive];
      const foe = state.playerTeam[state.playerActive];
      let bestMove = null;
      let bestScore = -1;
      for (let i = 0; i < me.moves.length; i++) {
        const mv = me.moves[i];
        if (mv.pp <= 0) continue;
        let score = 10;
        if (mv.bp > 0) {
          const mult = typeMult(mv.type, foe.types);
          const stab = me.types.includes(mv.type) ? 1.5 : 1.0;
          score = mv.bp * mult * stab;
          if (mv.id === "explosion" || mv.id === "selfdestruct") {
            score = me.hp < me.maxHp * 0.45 ? score * 0.8 : score * 0.15;
          }
        } else if (mv.id === "rest" && me.hp < me.maxHp * 0.45) {
          score = 130;
        } else if (["recover", "softboiled", "milkdrink", "synthesis", "moonlight", "morningsun"].includes(mv.id) && me.hp < me.maxHp * 0.55) {
          score = 125;
        } else if (mv.id === "curse" && me.boosts.atk < 2) {
          score = 75;
        } else {
          score = 25;
        }
        score += Math.random() * 18;
        if (score > bestScore) {
          bestScore = score;
          bestMove = i;
        }
      }
      if (bestMove !== null) return { kind: "MOVE", index: bestMove };
      return { kind: "STRUGGLE" };
    }

    function checkItemHeal(side, mon, log) {
      if (mon.hp <= 0) return;
      if (mon.itemId === "berryjuice" && mon.hp <= mon.maxHp / 2) {
        const prev = mon.hp;
        mon.hp = Math.min(mon.maxHp, mon.hp + 20);
        mon.itemId = "";
        mon.itemJp = "";
        log.push(pLine(side, `<B>${esc(mon.jp)}</B>は<B>きのみジュース</B>でＨＰを回復した！<BR><B>${esc(mon.jp)}</B>の HP ${prev}→ ${mon.hp}`));
      } else if (mon.itemId === "goldberry" && mon.hp <= mon.maxHp / 2) {
        const prev = mon.hp;
        mon.hp = Math.min(mon.maxHp, mon.hp + 30);
        mon.itemId = "";
        mon.itemJp = "";
        log.push(pLine(side, `<B>${esc(mon.jp)}</B>は<B>おうごんのみ</B>でＨＰを回復した！<BR><B>${esc(mon.jp)}</B>の HP ${prev}→ ${mon.hp}`));
      } else if (mon.itemId === "berry" && mon.hp <= mon.maxHp / 2) {
        const prev = mon.hp;
        mon.hp = Math.min(mon.maxHp, mon.hp + 10);
        mon.itemId = "";
        mon.itemJp = "";
        log.push(pLine(side, `<B>${esc(mon.jp)}</B>は<B>きのみ</B>でＨＰを回復した！<BR><B>${esc(mon.jp)}</B>の HP ${prev}→ ${mon.hp}`));
      }
    }

    function executeMove(atkSide, defSide, atkMon, defMon, mv, log) {
      if (atkMon.hp <= 0 || defMon.hp <= 0) return;
      if (atkMon.status === "slp") {
        if (atkMon.sleepTurns > 0) {
          atkMon.sleepTurns -= 1;
          log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>はぐうぐう眠っている！`));
          return;
        }
        atkMon.status = "";
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>は目を覚ました！`));
      }
      if (atkMon.status === "par" && Math.random() < 0.25) {
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>はしびれて動けない！`));
        return;
      }

      if (mv.pp > 0) mv.pp -= 1;

      if (mv.id === "rest") {
        const prev = atkMon.hp;
        atkMon.hp = atkMon.maxHp;
        atkMon.status = "slp";
        atkMon.sleepTurns = 2;
        log.push(
          pLine(
            atkSide,
            `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR>` +
            `<B>${esc(atkMon.jp)}</B>は眠りはじめた！<BR>` +
            `<B>${esc(atkMon.jp)}</B>はＨＰを回復した。<BR>` +
            `<B>${esc(atkMon.jp)}</B>の HP ${prev}→ ${atkMon.hp}`
          )
        );
        if (atkMon.itemId === "mintberry" || atkMon.itemId === "miracleberry") {
          const used = atkMon.itemJp;
          atkMon.itemId = "";
          atkMon.itemJp = "";
          atkMon.status = "";
          atkMon.sleepTurns = 0;
          log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>は<B>${esc(used)}</B>でめをさました！`));
        }
        return;
      }

      if (["recover", "softboiled", "milkdrink", "synthesis", "moonlight", "morningsun"].includes(mv.id)) {
        const prev = atkMon.hp;
        atkMon.hp = Math.min(atkMon.maxHp, atkMon.hp + Math.floor(atkMon.maxHp / 2));
        log.push(
          pLine(
            atkSide,
            `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR>` +
            `<B>${esc(atkMon.jp)}</B>はＨＰを回復した。<BR>` +
            `<B>${esc(atkMon.jp)}</B>の HP ${prev}→ ${atkMon.hp}`
          )
        );
        return;
      }

      if (mv.id === "curse" && !atkMon.types.includes("Ghost")) {
        atkMon.boosts.atk = Math.min(6, atkMon.boosts.atk + 1);
        atkMon.boosts.def = Math.min(6, atkMon.boosts.def + 1);
        atkMon.boosts.spe = Math.max(-6, atkMon.boosts.spe - 1);
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR>`));
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>こうげき</B>があがった！`));
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>ぼうぎょ</B>があがった！`));
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>すばやさ</B>がさがった`));
        return;
      }

      if (mv.bp <= 0) {
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR>`));
        if (["thunderwave", "glare", "stunspore"].includes(mv.id) && !defMon.status) {
          defMon.status = "par";
          log.push(pLine(atkSide, `<B>${esc(defMon.jp)}</B>はまひして技が出にくくなった！`));
        } else if (["toxic", "poisonpowder"].includes(mv.id) && !defMon.status) {
          defMon.status = mv.id === "toxic" ? "tox" : "psn";
          log.push(pLine(atkSide, `<B>${esc(defMon.jp)}</B>はどくをうけた！`));
        } else if (["sleeppowder", "lovelykiss", "hypnosis", "spore", "sing"].includes(mv.id) && !defMon.status) {
          defMon.status = "slp";
          defMon.sleepTurns = 2;
          log.push(pLine(atkSide, `<B>${esc(defMon.jp)}</B>は眠ってしまった！`));
        }
        return;
      }

      const acc = mv.acc === 0 ? 100 : mv.acc;
      if (Math.random() * 100 >= acc) {
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR>しかし攻撃は外れた！`));
        return;
      }

      const mult = typeMult(mv.type, defMon.types);
      if (mult === 0) {
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR><B>${esc(defMon.jp)}</B>には効果がないみたいだ…`));
        if (mv.id === "explosion" || mv.id === "selfdestruct") {
          atkMon.hp = 0;
          atkMon.status = "fnt";
          log.push(pLine(atkSide, `<BR><B>${esc(atkMon.jp)}</B>は倒れた。。`));
        }
        return;
      }

      const isPhys = PHYSICAL_TYPES.has(mv.type);
      const crit = Math.random() < 1 / 16;
      const aStat = isPhys
        ? atkMon.stats.atk * (crit && atkMon.boosts.atk < 0 ? 1 : boostFactor(atkMon.boosts.atk))
        : atkMon.stats.spa;
      let dStat = isPhys
        ? defMon.stats.def * (crit && defMon.boosts.def > 0 ? 1 : boostFactor(defMon.boosts.def))
        : defMon.stats.spd;
      if (mv.id === "explosion" || mv.id === "selfdestruct") dStat = Math.max(1, Math.floor(dStat / 2));
      const stab = atkMon.types.includes(mv.type) ? 1.5 : 1.0;
      const rand = (217 + Math.floor(Math.random() * 39)) / 255;
      const baseDmg = Math.floor((Math.floor(((2 * atkMon.level) / 5 + 2) * mv.bp * (aStat / dStat)) / 50) + 2);
      const dmg = Math.max(1, Math.floor(baseDmg * (crit ? 2 : 1) * stab * mult * rand));

      let extra = "";
      if (crit) extra += `<B><FONT COLOR="RED">急所にあたった！</FONT></B><BR>`;
      if (mult > 1) extra += `<B>効果抜群だ！</B><BR>`;
      else if (mult < 1) extra += `効果はいまひとつのようだ<BR>`;

      log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>の<B>${esc(mv.jp)}</B>！<BR>${extra}`));
      const prevHp = defMon.hp;
      defMon.hp = Math.max(0, defMon.hp - dmg);
      log.push(pLine(atkSide, `<B>${esc(defMon.jp)}</B>の HP ${prevHp}→ ${defMon.hp}`));

      if (mv.id === "doubleedge" && atkMon.hp > 0) {
        const recoil = Math.max(1, Math.floor(Math.min(prevHp, dmg) / 4));
        const rPrev = atkMon.hp;
        atkMon.hp = Math.max(0, atkMon.hp - recoil);
        log.push(pLine(atkSide, `<B>${esc(atkMon.jp)}</B>は攻撃の反動をうけた！<BR><B>${esc(atkMon.jp)}</B>の HP ${rPrev}→ ${atkMon.hp}`));
      }

      if (mv.id === "explosion" || mv.id === "selfdestruct") {
        atkMon.hp = 0;
        atkMon.status = "fnt";
        log.push(pLine(atkSide, `<BR><B>${esc(atkMon.jp)}</B>は倒れた。。`));
      } else if (atkMon.hp <= 0) {
        atkMon.status = "fnt";
        log.push(pLine(atkSide, `<BR><B>${esc(atkMon.jp)}</B>は倒れた。。`));
      }

      if (defMon.hp <= 0) {
        defMon.status = "fnt";
        log.push(pLine(defSide, `<BR><B>${esc(defMon.jp)}</B>は倒れた。。`));
      } else {
        checkItemHeal(defSide, defMon, log);
      }
    }

    function applyEndOfTurn(log) {
      for (const [side, mon] of [
        ["BOT", state.botTeam[state.botActive]],
        ["PLAYER", state.playerTeam[state.playerActive]],
      ]) {
        if (mon.hp <= 0) continue;
        if (mon.itemId === "leftovers" && mon.hp < mon.maxHp) {
          const prev = mon.hp;
          mon.hp = Math.min(mon.maxHp, mon.hp + Math.max(1, Math.floor(mon.maxHp / 16)));
          log.push(pLine(side, `<B>${esc(mon.jp)}</B>はたべのこしでＨＰを回復<BR><B>${esc(mon.jp)}</B>の HP ${prev}→${mon.hp}`));
        }
        if ((mon.status === "psn" || mon.status === "tox" || mon.status === "brn") && mon.hp > 0) {
          const prev = mon.hp;
          mon.hp = Math.max(0, mon.hp - Math.max(1, Math.floor(mon.maxHp / 8)));
          const msg = mon.status === "brn" ? "やけどのダメージをうけた！" : "どくのダメージをうけた！";
          log.push(pLine(side, `<B>${esc(mon.jp)}</B>は${msg}<BR><B>${esc(mon.jp)}</B>の HP ${prev}→ ${mon.hp}`));
          if (mon.hp <= 0) {
            mon.status = "fnt";
            log.push(pLine(side, `<BR><B>${esc(mon.jp)}</B>は倒れた。。`));
          }
        }
      }
    }

    function finalizeAfterEvents(log) {
      const botAlive = aliveIndices(state.botTeam);
      const playerAlive = aliveIndices(state.playerTeam);

      if (botAlive.length === 0 && playerAlive.length === 0) {
        state.phase = "FINISHED";
        state.winner = "DRAW";
      } else if (botAlive.length === 0) {
        state.phase = "FINISHED";
        state.winner = "PLAYER";
      } else if (playerAlive.length === 0) {
        state.phase = "FINISHED";
        state.winner = "BOT";
      } else {
        if (state.botTeam[state.botActive].hp <= 0) {
          state.botActive = botAlive[0];
          log.push(pLine("BOT", `<B>${esc(botName)}</B>は<B>${esc(state.botTeam[state.botActive].jp)}</B>を繰り出した！`) + "<BR><BR>");
        }
        if (state.playerTeam[state.playerActive].hp <= 0) {
          state.phase = "CHANGE";
        } else {
          state.phase = "INPUT";
        }
      }

      const html = log.join("\n<BR>");
      state.lastTurnHtml = html;
      state.turnLogs.push(html);
    }

    function submitPlayerOption(optionValue) {
      const log = [];
      if (state.phase === "CHANGE") {
        const idx = parseInt(optionValue.slice(1), 10) - 1;
        if (!Number.isInteger(idx) || idx < 0 || idx >= state.playerTeam.length || state.playerTeam[idx].hp <= 0) {
          throw new Error("選択したポケモンは出せません");
        }
        state.playerActive = idx;
        log.push(pLine("PLAYER", `<B>${esc(playerName)}</B>は<B>${esc(state.playerTeam[idx].jp)}</B>を繰り出した！`) + "<BR><BR>");
        state.phase = "INPUT";
        const html = log.join("\n");
        state.lastTurnHtml = html;
        state.turnLogs.push(html);
        return;
      }

      state.turn += 1;
      let playerAct;
      if (optionValue.startsWith("C")) {
        const idx = parseInt(optionValue.slice(1), 10) - 1;
        playerAct = { kind: "SWITCH", index: idx };
      } else if (optionValue.startsWith("W")) {
        const idx = parseInt(optionValue.slice(1), 10) - 1;
        playerAct = { kind: "MOVE", index: idx };
      } else {
        playerAct = { kind: "STRUGGLE" };
      }

      const botAct = chooseBotAction();

      // Switches go first.
      if (playerAct.kind === "SWITCH") {
        state.playerActive = playerAct.index;
        const m = state.playerTeam[state.playerActive];
        m.boosts = { atk: 0, def: 0, spe: 0 };
        log.push(pLine("PLAYER", `<B>${esc(playerName)}</B>は<B>${esc(m.jp)}</B>を繰り出した！`) + "<BR>");
      }

      const pMon = state.playerTeam[state.playerActive];
      const bMon = state.botTeam[state.botActive];
      const pMv = playerAct.kind === "MOVE" ? pMon.moves[playerAct.index] : { id: "struggle", jp: "わるあがき", type: "Normal", bp: 50, acc: 100, pri: 0, pp: 1 };
      const bMv = botAct.kind === "MOVE" ? bMon.moves[botAct.index] : { id: "struggle", jp: "わるあがき", type: "Normal", bp: 50, acc: 100, pri: 0, pp: 1 };

      const pSpeed = pMon.stats.spe * boostFactor(pMon.boosts.spe) * (pMon.status === "par" ? 0.25 : 1);
      const bSpeed = bMon.stats.spe * boostFactor(bMon.boosts.spe) * (bMon.status === "par" ? 0.25 : 1);

      const order = [];
      if (playerAct.kind !== "SWITCH") order.push({ side: "PLAYER", pri: pMv.pri, spe: pSpeed, mv: pMv });
      order.push({ side: "BOT", pri: bMv.pri, spe: bSpeed, mv: bMv });

      order.sort((a, b) => {
        if (b.pri !== a.pri) return b.pri - a.pri;
        if (b.spe !== a.spe) return b.spe - a.spe;
        return Math.random() < 0.5 ? -1 : 1;
      });

      for (const act of order) {
        const atk = act.side === "BOT" ? state.botTeam[state.botActive] : state.playerTeam[state.playerActive];
        const def = act.side === "BOT" ? state.playerTeam[state.playerActive] : state.botTeam[state.botActive];
        const defSide = act.side === "BOT" ? "PLAYER" : "BOT";
        executeMove(act.side, defSide, atk, def, act.mv, log);
        if (order.length > 1) log.push("<BR><BR>");
      }

      applyEndOfTurn(log);
      finalizeAfterEvents(log);
    }

    function getMoveOptions() {
      const opts = [];
      if (state.phase === "CHANGE") {
        for (let i = 0; i < state.playerTeam.length; i++) {
          const m = state.playerTeam[i];
          if (i === state.playerActive || m.hp <= 0) continue;
          const st = m.status && m.status !== "fnt" ? "●" : "　";
          opts.push({
            value: `C${i + 1}`,
            label: `${pd0.padCastle(m.jp, 12)}[${m.hp}/${m.maxHp}]${st}`,
          });
        }
        return opts;
      }
      const active = state.playerTeam[state.playerActive];
      let hasPp = false;
      for (let i = 0; i < active.moves.length; i++) {
        const mv = active.moves[i];
        if (mv.pp > 0) hasPp = true;
        opts.push({
          value: `W${i + 1}`,
          label: `${pd0.padCastle(mv.jp, 16)} [${mv.pp}]`,
          disabled: mv.pp <= 0,
        });
      }
      if (!hasPp) {
        opts.unshift({ value: "A", label: "たたかう" });
      }
      for (let i = 0; i < state.playerTeam.length; i++) {
        if (i === state.playerActive) continue;
        const m = state.playerTeam[i];
        if (m.hp <= 0) continue;
        const st = m.status ? "●" : "";
        opts.push({
          value: `C${i + 1}`,
          label: `${pd0.padCastle(m.jp, 10)}[${m.hp}/${m.maxHp}]${st}`,
        });
      }
      return opts;
    }

    function getSnapshot() {
      return {
        botName: state.botName,
        playerName: state.playerName,
        turn: state.turn,
        phase: state.phase,
        winner: state.winner,
        botActive: state.botTeam[state.botActive],
        playerActive: state.playerTeam[state.playerActive],
        botRemaining: aliveIndices(state.botTeam).length,
        playerTeam: state.playerTeam,
        botRoster: state.botRoster,
        playerRoster: state.playerRoster,
        options: state.phase === "INPUT" || state.phase === "CHANGE" ? getMoveOptions() : [],
        lastTurnHtml: state.lastTurnHtml,
        turnLogs: state.turnLogs.slice(),
        statusJp: STATUS_JP,
      };
    }

    return { selectTeams, submitPlayerOption, getSnapshot };
  }

  const api = { createMockMatch, STATUS_JP };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RefugeMockEngine = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
