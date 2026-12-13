// Pure battle-log & party analytics + PS text import helpers for ?evaluate.
// Zero DOM dependencies so it runs identically in browser and Node tests.
(function (root) {
  function toId(raw) {
    return String(raw === undefined || raw === null ? "" : raw)
      .normalize("NFD")
      .toLowerCase()
      .replace(/[^a-z0-9]/g, "");
  }

  function getCore() {
    if (typeof module !== "undefined" && module.exports) {
      return require("./evaluate-core.js");
    }
    return root.EvaluateCore;
  }

  // Normalize a raw PS protocol log by resolving `|split|pN` triplets to their
  // exact-HP secret line (matching CastleLogRenderer) so each battle event is
  // counted exactly once. Guards against truncated split pairs so a following
  // real event (e.g. `|faint|`) is never swallowed.
  function dedupeProtocolLines(log) {
    if (!Array.isArray(log)) return [];
    const out = [];
    for (let i = 0; i < log.length; i++) {
      const line = log[i];
      if (typeof line !== "string") continue;
      if (line.startsWith("|split|")) {
        const secret = i + 1 < log.length && typeof log[i + 1] === "string" ? log[i + 1] : null;
        const shared = i + 2 < log.length && typeof log[i + 2] === "string" ? log[i + 2] : null;
        if (secret !== null) {
          out.push(secret);
          i += 1;
          // Only skip the next line when it is actually the matching public duplicate.
          if (shared !== null) {
            const secretTag = secret.split("|")[1];
            const sharedTag = shared.split("|")[1];
            const secretActor = secret.split("|")[2];
            const sharedActor = shared.split("|")[2];
            if (secretTag && sharedTag === secretTag && secretActor === sharedActor) {
              i += 1;
            }
          }
        }
        continue;
      }
      out.push(line);
    }
    return out;
  }

  function parseSidePrefix(ident) {
    if (typeof ident !== "string") return -1;
    if (ident.startsWith("p1")) return 0;
    if (ident.startsWith("p2")) return 1;
    return -1;
  }

  function parseNick(ident) {
    if (typeof ident !== "string") return "";
    const idx = ident.indexOf(": ");
    return idx >= 0 ? ident.slice(idx + 2).trim() : ident.trim();
  }

  function parseSpeciesFromDetails(details) {
    if (typeof details !== "string") return "";
    return details.split(",")[0].trim();
  }

  function medianOf(nums) {
    if (!nums.length) return null;
    const sorted = nums.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1
      ? sorted[mid]
      : (sorted[mid - 1] + sorted[mid]) / 2;
  }

  function resolveOwnSlotForIdent(nick, speciesId, playerSets, nickToSlot, usedSlots) {
    if (nickToSlot.has(nick)) return nickToSlot.get(nick);
    // Match by explicit name first
    for (let i = 0; i < playerSets.length; i++) {
      const s = playerSets[i];
      if (s && s.name && s.name === nick) {
        nickToSlot.set(nick, i);
        return i;
      }
    }
    // Match by disambiguated nick "Species#2" or "Species #2"
    const hashMatch = /^(.*?)\s*#(\d+)$/.exec(nick);
    if (hashMatch) {
      const baseId = toId(hashMatch[1]);
      const occ = parseInt(hashMatch[2], 10);
      let count = 0;
      for (let i = 0; i < playerSets.length; i++) {
        if (toId(playerSets[i].species) === baseId) {
          count++;
          if (count === occ) {
            nickToSlot.set(nick, i);
            usedSlots.add(i);
            return i;
          }
        }
      }
    }
    // Fallback: match by speciesId preferring picked/unmapped slots
    for (let i = 0; i < playerSets.length; i++) {
      if (toId(playerSets[i].species) === speciesId && !usedSlots.has(i)) {
        nickToSlot.set(nick, i);
        usedSlots.add(i);
        return i;
      }
    }
    for (let i = 0; i < playerSets.length; i++) {
      if (toId(playerSets[i].species) === speciesId) {
        nickToSlot.set(nick, i);
        return i;
      }
    }
    return -1;
  }

  function canonicalMoveKey(rawMove) {
    const id = toId(rawMove);
    if (id.startsWith("hiddenpower")) return "hiddenpower";
    return id;
  }

  function analyzeSingleGame(game, playerSets, oppSets) {
    const pSide = game.playerSide === 1 ? 1 : 0;
    const oSide = 1 - pSide;
    const lines = dedupeProtocolLines(game.log);

    const nickToOwnSlot = new Map();
    const mappedOwnSlots = new Set();
    const activeSlot = [-1, -1];
    const activeSpecies = ["", ""];
    const ownFaintedSlots = new Set();
    const ownKoBySlot = new Map();
    const ownMoveUses = new Map(); // `${slot}:${moveKey}` -> count
    const ownMovesUsedInGame = new Set(); // `${slot}:${moveKey}`
    const oppAppearedSpecies = new Set();
    let oppLeadSpecies = "";

    const events = {
      ownCrits: 0,
      oppCrits: 0,
      ownSpikes: false,
      oppSpikes: false,
      ownExplosions: 0,
      oppExplosions: 0,
      ownFullPara: 0,
      oppFullPara: 0,
      ownFreeze: 0,
      oppFreeze: 0,
      ownSleepTurns: 0,
      oppSleepTurns: 0,
      ownConfusionSelfHit: 0,
      oppConfusionSelfHit: 0,
      ownMisses: 0,
      oppMisses: 0,
      ownStatusInflicted: { slp: 0, par: 0, brn: 0, psn: 0, tox: 0, frz: 0 },
      oppStatusInflicted: { slp: 0, par: 0, brn: 0, psn: 0, tox: 0, frz: 0 },
    };

    let lastMoverSide = -1;
    let lastMoverMove = "";
    let lastMoverNick = "";

    for (let i = 0; i < lines.length; i++) {
      const parts = lines[i].split("|");
      if (parts.length < 2) continue;
      const tag = parts[1];

      if (tag === "turn" || tag === "upkeep") {
        lastMoverSide = -1;
        lastMoverMove = "";
        lastMoverNick = "";
      } else if (tag === "switch" || tag === "drag" || tag === "replace") {
        lastMoverSide = -1;
        lastMoverMove = "";
        lastMoverNick = "";
        const side = parseSidePrefix(parts[2]);
        const nick = parseNick(parts[2]);
        const spName = parseSpeciesFromDetails(parts[3]);
        const spId = toId(spName);
        if (side === pSide) {
          const slot = resolveOwnSlotForIdent(
            nick,
            spId,
            playerSets,
            nickToOwnSlot,
            mappedOwnSlots
          );
          activeSlot[side] = slot;
          activeSpecies[side] = spId;
        } else if (side === oSide) {
          activeSlot[side] = -1;
          activeSpecies[side] = spId;
          if (spId) {
            if (!oppLeadSpecies) oppLeadSpecies = spId;
            oppAppearedSpecies.add(spId);
          }
        }
      } else if (tag === "move") {
        const side = parseSidePrefix(parts[2]);
        const nick = parseNick(parts[2]);
        const mvKey = canonicalMoveKey(parts[3]);
        lastMoverSide = side;
        lastMoverMove = mvKey;
        lastMoverNick = nick;
        if (side === pSide) {
          const slot =
            activeSlot[pSide] >= 0
              ? activeSlot[pSide]
              : nickToOwnSlot.has(nick)
              ? nickToOwnSlot.get(nick)
              : -1;
          if (slot >= 0 && mvKey) {
            const k = `${slot}:${mvKey}`;
            ownMoveUses.set(k, (ownMoveUses.get(k) || 0) + 1);
            ownMovesUsedInGame.add(k);
          }
          if (mvKey === "explosion" || mvKey === "selfdestruct") {
            events.ownExplosions++;
          }
        } else if (side === oSide) {
          if (mvKey === "explosion" || mvKey === "selfdestruct") {
            events.oppExplosions++;
          }
        }
      } else if (tag === "faint") {
        const side = parseSidePrefix(parts[2]);
        const nick = parseNick(parts[2]);
        if (side === pSide) {
          const slot =
            activeSlot[pSide] >= 0
              ? activeSlot[pSide]
              : nickToOwnSlot.has(nick)
              ? nickToOwnSlot.get(nick)
              : -1;
          if (slot >= 0) ownFaintedSlots.add(slot);
        } else if (side === oSide) {
          // Exclude only the self-KOing user itself, not a later replacement dying (e.g. to Spikes).
          const selfKo =
            lastMoverSide === oSide &&
            lastMoverNick === nick &&
            (lastMoverMove === "explosion" || lastMoverMove === "selfdestruct");
          if (!selfKo && activeSlot[pSide] >= 0) {
            const s = activeSlot[pSide];
            ownKoBySlot.set(s, (ownKoBySlot.get(s) || 0) + 1);
          }
        }
      } else if (tag === "-crit") {
        const targetSide = parseSidePrefix(parts[2]);
        if (targetSide === oSide) events.ownCrits++;
        else if (targetSide === pSide) events.oppCrits++;
      } else if (tag === "-miss") {
        const actorSide = parseSidePrefix(parts[2]);
        if (actorSide === pSide) events.ownMisses++;
        else if (actorSide === oSide) events.oppMisses++;
      } else if (tag === "cant") {
        const side = parseSidePrefix(parts[2]);
        const reason = toId(parts[3]);
        if (side === pSide) {
          if (reason === "par") events.ownFullPara++;
          else if (reason === "frz") events.ownFreeze++;
          else if (reason === "slp") events.ownSleepTurns++;
        } else if (side === oSide) {
          if (reason === "par") events.oppFullPara++;
          else if (reason === "frz") events.oppFreeze++;
          else if (reason === "slp") events.oppSleepTurns++;
        }
      } else if (tag === "-damage") {
        const side = parseSidePrefix(parts[2]);
        const joined = parts.slice(4).join("|");
        if (joined.includes("[from] confusion")) {
          if (side === pSide) events.ownConfusionSelfHit++;
          else if (side === oSide) events.oppConfusionSelfHit++;
        }
      } else if (tag === "-sidestart") {
        const targetSide = parseSidePrefix(parts[2]);
        const cond = toId(parts[3]);
        if (cond.includes("spikes")) {
          // Spikes placed ON opponent's side were set by us.
          if (targetSide === oSide) events.ownSpikes = true;
          else if (targetSide === pSide) events.oppSpikes = true;
        }
      } else if (tag === "-status") {
        const targetSide = parseSidePrefix(parts[2]);
        const st = toId(parts[3]);
        const joined = parts.slice(4).join("|");
        // Ignore Rest self-sleep when counting inflicted status
        if (st === "slp" && joined.includes("move: Rest")) continue;
        if (targetSide === oSide && events.ownStatusInflicted[st] !== undefined) {
          events.ownStatusInflicted[st]++;
        } else if (targetSide === pSide && events.oppStatusInflicted[st] !== undefined) {
          events.oppStatusInflicted[st]++;
        }
      }
    }

    // Derive player selection (1-based slots) from game.selections, falling back to log appearances
    let playerSelection = null;
    if (game.selections && Array.isArray(game.selections.player) && game.selections.player.length > 0) {
      playerSelection = game.selections.player.slice();
    } else if (nickToOwnSlot.size > 0) {
      playerSelection = Array.from(new Set(nickToOwnSlot.values())).map((s) => s + 1);
    }

    // Derive opponent selection species (from game.selections + oppSets, or from log)
    const oppSelectedSpecies = [];
    let oppLeadSp = oppLeadSpecies;
    if (
      game.selections &&
      Array.isArray(game.selections.opponent) &&
      game.selections.opponent.length > 0 &&
      Array.isArray(oppSets) &&
      oppSets.length > 0
    ) {
      const seenSp = new Set();
      game.selections.opponent.forEach((slot1, idx) => {
        const set = oppSets[slot1 - 1];
        if (!set) return;
        const spId = toId(set.species);
        if (idx === 0) oppLeadSp = spId;
        if (!seenSp.has(spId)) {
          seenSp.add(spId);
          oppSelectedSpecies.push({ speciesId: spId, species: set.species });
        }
      });
    } else {
      oppAppearedSpecies.forEach((spId) => {
        oppSelectedSpecies.push({ speciesId: spId, species: spId });
      });
    }

    return {
      playerSelection,
      oppSelectedSpecies,
      oppLeadSpecies: oppLeadSp,
      ownFaintedSlots,
      ownKoBySlot,
      ownMoveUses,
      ownMovesUsedInGame,
      events,
    };
  }

  function analyzeRunGames(run, filters) {
    const CORE = getCore();
    const f = filters || {};
    const allGames = Array.isArray(run && run.games) ? run.games : [];
    const playerSets = (run && run.player && Array.isArray(run.player.sets)) ? run.player.sets : [];
    const oppList = Array.isArray(run && run.opponents) ? run.opponents : [];
    const oppById = new Map(oppList.map((o) => [o.id, o]));

    const games = allGames.filter((g) => {
      if (!g) return false;
      if (f.opponentId && g.opponentId !== f.opponentId) return false;
      if (f.playerSide === 0 || f.playerSide === 1) {
        if (g.playerSide !== f.playerSide) return false;
      }
      if (f.outcome && g.outcome !== f.outcome) return false;
      return true;
    });

    const summary = CORE.summarizeGames(games);
    const p1Games = games.filter((g) => g.playerSide === 0);
    const p2Games = games.filter((g) => g.playerSide === 1);
    const sideSplit = {
      p1: CORE.summarizeGames(p1Games),
      p2: CORE.summarizeGames(p2Games),
    };

    const turnNums = games
      .map((g) => (typeof g.turns === "number" && Number.isFinite(g.turns) ? g.turns : null))
      .filter((t) => t !== null);
    const winTurns = games
      .filter((g) => g.outcome === "win" && typeof g.turns === "number")
      .map((g) => g.turns);
    const lossTurns = games
      .filter((g) => g.outcome === "loss" && typeof g.turns === "number")
      .map((g) => g.turns);

    const turns = {
      mean: turnNums.length ? turnNums.reduce((a, b) => a + b, 0) / turnNums.length : null,
      median: medianOf(turnNums),
      min: turnNums.length ? Math.min(...turnNums) : null,
      max: turnNums.length ? Math.max(...turnNums) : null,
      winMean: winTurns.length ? winTurns.reduce((a, b) => a + b, 0) / winTurns.length : null,
      lossMean: lossTurns.length ? lossTurns.reduce((a, b) => a + b, 0) / lossTurns.length : null,
    };

    // Per-mon accumulators
    const monAcc = playerSets.map((set, idx) => ({
      slot: idx + 1,
      species: set.species,
      speciesId: toId(set.species),
      level: set.level,
      item: set.item || "",
      moves: Array.isArray(set.moves) ? set.moves.slice() : [],
      pickedGames: [],
      pickedWithLog: 0,
      notPickedGames: [],
      ledGames: [],
      kos: 0,
      faints: 0,
      survived: 0,
    }));

    // Per-move accumulators (slot -> moveKey -> stats)
    const moveAcc = new Map();
    playerSets.forEach((set, idx) => {
      const mvs = Array.isArray(set.moves) ? set.moves : [];
      mvs.forEach((mv) => {
        const mk = canonicalMoveKey(mv);
        const key = `${idx}:${mk}`;
        if (!moveAcc.has(key)) {
          moveAcc.set(key, {
            slot: idx + 1,
            species: set.species,
            speciesId: toId(set.species),
            moveId: mk,
            moveRaw: mv,
            uses: 0,
            gamesUsed: 0,
          });
        }
      });
    });

    // Trio accumulators (lead + sorted back pair)
    const trioMap = new Map();
    // Opponent species threat accumulators
    const oppSpMap = new Map();
    // Matchup x own-mon pick accumulators
    const matchupPickMap = new Map();
    oppList.forEach((o) => {
      matchupPickMap.set(o.id, {
        opponentId: o.id,
        games: 0,
        bySlot: playerSets.map(() => ({ games: [] })),
      });
    });

    // Aggregate battle events
    const events = {
      gamesWithLog: 0,
      ownCrits: 0,
      oppCrits: 0,
      ownSpikesGames: 0,
      oppSpikesGames: 0,
      ownExplosions: 0,
      oppExplosions: 0,
      ownFullPara: 0,
      oppFullPara: 0,
      ownFreeze: 0,
      oppFreeze: 0,
      ownSleepTurns: 0,
      oppSleepTurns: 0,
      ownConfusionSelfHit: 0,
      oppConfusionSelfHit: 0,
      ownMisses: 0,
      oppMisses: 0,
      ownStatusInflicted: { slp: 0, par: 0, brn: 0, psn: 0, tox: 0, frz: 0 },
      oppStatusInflicted: { slp: 0, par: 0, brn: 0, psn: 0, tox: 0, frz: 0 },
    };

    for (let i = 0; i < games.length; i++) {
      const g = games[i];
      const opp = oppById.get(g.opponentId);
      const parsed = analyzeSingleGame(g, playerSets, opp ? opp.sets : []);

      if (Array.isArray(g.log) && g.log.length > 0) {
        events.gamesWithLog++;
      }

      // Own mon selection & survival
      const pickedSet = new Set();
      if (Array.isArray(parsed.playerSelection) && parsed.playerSelection.length > 0) {
        const leadSlot0 = parsed.playerSelection[0] - 1;
        parsed.playerSelection.forEach((s1) => {
          const s0 = s1 - 1;
          if (s0 >= 0 && s0 < monAcc.length) {
            pickedSet.add(s0);
          }
        });
        if (leadSlot0 >= 0 && leadSlot0 < monAcc.length) {
          monAcc[leadSlot0].ledGames.push(g);
        }

        // Trio grouping: lead + sorted back slots
        const lead1 = parsed.playerSelection[0];
        const back1 = parsed.playerSelection.slice(1).sort((a, b) => a - b);
        const key = `${lead1}|${back1.join(",")}`;
        if (!trioMap.has(key)) {
          trioMap.set(key, {
            key,
            leadSlot: lead1,
            backSlots: back1,
            slots: [lead1].concat(back1),
            games: [],
          });
        }
        trioMap.get(key).games.push(g);
      }

      const mRow = matchupPickMap.get(g.opponentId);
      if (mRow) mRow.games++;

      const hasLog = Array.isArray(g.log) && g.log.length > 0;
      for (let s0 = 0; s0 < monAcc.length; s0++) {
        if (pickedSet.has(s0)) {
          monAcc[s0].pickedGames.push(g);
          if (hasLog) {
            monAcc[s0].pickedWithLog++;
            if (parsed.ownFaintedSlots.has(s0)) {
              monAcc[s0].faints++;
            } else {
              monAcc[s0].survived++;
            }
          }
          monAcc[s0].kos += parsed.ownKoBySlot.get(s0) || 0;
          if (mRow && mRow.bySlot[s0]) {
            mRow.bySlot[s0].games.push(g);
          }
        } else if (pickedSet.size > 0) {
          monAcc[s0].notPickedGames.push(g);
        }
      }

      // Move usage
      parsed.ownMoveUses.forEach((cnt, key) => {
        if (moveAcc.has(key)) {
          moveAcc.get(key).uses += cnt;
        }
      });
      parsed.ownMovesUsedInGame.forEach((key) => {
        if (moveAcc.has(key)) {
          moveAcc.get(key).gamesUsed += 1;
        }
      });

      // Opponent species threat
      parsed.oppSelectedSpecies.forEach(({ speciesId, species }) => {
        if (!oppSpMap.has(speciesId)) {
          oppSpMap.set(speciesId, {
            speciesId,
            species,
            games: [],
            ledCount: 0,
          });
        }
        const entry = oppSpMap.get(speciesId);
        entry.games.push(g);
        if (parsed.oppLeadSpecies === speciesId) entry.ledCount++;
      });

      // Battle events
      const ev = parsed.events;
      events.ownCrits += ev.ownCrits;
      events.oppCrits += ev.oppCrits;
      if (ev.ownSpikes) events.ownSpikesGames++;
      if (ev.oppSpikes) events.oppSpikesGames++;
      events.ownExplosions += ev.ownExplosions;
      events.oppExplosions += ev.oppExplosions;
      events.ownFullPara += ev.ownFullPara;
      events.oppFullPara += ev.oppFullPara;
      events.ownFreeze += ev.ownFreeze;
      events.oppFreeze += ev.oppFreeze;
      events.ownSleepTurns += ev.ownSleepTurns;
      events.oppSleepTurns += ev.oppSleepTurns;
      events.ownConfusionSelfHit += ev.ownConfusionSelfHit;
      events.oppConfusionSelfHit += ev.oppConfusionSelfHit;
      events.ownMisses += ev.ownMisses;
      events.oppMisses += ev.oppMisses;
      Object.keys(events.ownStatusInflicted).forEach((k) => {
        events.ownStatusInflicted[k] += ev.ownStatusInflicted[k];
        events.oppStatusInflicted[k] += ev.oppStatusInflicted[k];
      });
    }

    const totalG = games.length;
    const ownMons = monAcc.map((m) => {
      const pickSummary = CORE.summarizeGames(m.pickedGames);
      const leadSummary = CORE.summarizeGames(m.ledGames);
      const benchOutSummary = CORE.summarizeGames(m.notPickedGames);
      const pickDelta =
        pickSummary.mean !== null && benchOutSummary.mean !== null
          ? pickSummary.mean - benchOutSummary.mean
          : null;
      return {
        slot: m.slot,
        species: m.species,
        speciesId: m.speciesId,
        level: m.level,
        item: m.item,
        picked: m.pickedGames.length,
        pickRate: totalG > 0 ? m.pickedGames.length / totalG : null,
        led: m.ledGames.length,
        leadRate: totalG > 0 ? m.ledGames.length / totalG : null,
        pickSummary,
        leadSummary,
        benchOutSummary,
        pickDelta,
        kos: m.kos,
        faints: m.faints,
        survived: m.survived,
        survivalRate: m.pickedWithLog > 0 ? m.survived / m.pickedWithLog : null,
      };
    });

    const trios = Array.from(trioMap.values())
      .map((t) => ({
        key: t.key,
        leadSlot: t.leadSlot,
        backSlots: t.backSlots,
        slots: t.slots,
        games: t.games.length,
        rate: totalG > 0 ? t.games.length / totalG : null,
        summary: CORE.summarizeGames(t.games),
      }))
      .sort((a, b) => b.games - a.games || (b.summary.mean || 0) - (a.summary.mean || 0));

    const moveUsage = Array.from(moveAcc.values()).map((mv) => {
      const acc = monAcc[mv.slot - 1];
      const pickedGames = acc ? acc.pickedGames.length : 0;
      const pickedWithLog = acc ? acc.pickedWithLog : 0;
      return {
        slot: mv.slot,
        species: mv.species,
        speciesId: mv.speciesId,
        moveId: mv.moveId,
        moveRaw: mv.moveRaw,
        uses: mv.uses,
        gamesUsed: mv.gamesUsed,
        pickedGames,
        pickedWithLog,
        useRate: pickedWithLog > 0 ? mv.gamesUsed / pickedWithLog : null,
        usesPerPickedGame: pickedWithLog > 0 ? mv.uses / pickedWithLog : null,
        unused: pickedWithLog > 0 && mv.uses === 0,
      };
    });

    const oppSpecies = Array.from(oppSpMap.values())
      .map((o) => ({
        speciesId: o.speciesId,
        species: o.species,
        picked: o.games.length,
        pickRate: totalG > 0 ? o.games.length / totalG : null,
        led: o.ledCount,
        summary: CORE.summarizeGames(o.games),
      }))
      .sort((a, b) => {
        const am = a.summary.mean === null ? 2 : a.summary.mean;
        const bm = b.summary.mean === null ? 2 : b.summary.mean;
        return am - bm || b.picked - a.picked;
      });

    const matchupPicks = oppList.map((o) => {
      const row = matchupPickMap.get(o.id);
      return {
        opponentId: o.id,
        games: row ? row.games : 0,
        bySlot: (row ? row.bySlot : []).map((cell, idx) => ({
          slot: idx + 1,
          picked: cell.games.length,
          pickRate: row && row.games > 0 ? cell.games.length / row.games : null,
          summary: CORE.summarizeGames(cell.games),
        })),
      };
    });

    return {
      totalGames: totalG,
      summary,
      sideSplit,
      turns,
      ownMons,
      trios,
      moveUsage,
      oppSpecies,
      matchupPicks,
      events,
    };
  }

  // ---- Pokémon Showdown Export Text Parser (ported from legacy ps-import.ts) ----
  const STAT_IDS = {
    hp: "hp",
    atk: "atk",
    attack: "atk",
    def: "def",
    defense: "def",
    spa: "spa",
    spatk: "spa",
    spc: "spa",
    special: "spa",
    spd: "spd",
    spdef: "spd",
    spe: "spe",
    speed: "spe",
  };

  const PROPERTY_PREFIXES = [
    "ability:",
    "trait:",
    "level:",
    "shiny:",
    "happiness:",
    "evs:",
    "ivs:",
    "hidden power:",
    "pokeball:",
  ];

  function parseStatSpread(body, lineNo, field, findings) {
    const out = {};
    for (const chunk of body.split("/")) {
      const trimmed = chunk.trim();
      if (!trimmed) continue;
      const m = /^(-?\d+)\s+([A-Za-z.\s]+)$/.exec(trimmed);
      if (!m) {
        findings.push({
          line: lineNo,
          message: `${lineNo}行目: ${field} の表記「${trimmed}」を解釈できません。`,
        });
        continue;
      }
      const stat = STAT_IDS[toId(m[2])];
      if (!stat) {
        findings.push({
          line: lineNo,
          message: `${lineNo}行目: ${field} に不明な能力名「${m[2].trim()}」があります。`,
        });
        continue;
      }
      out[stat] = parseInt(m[1], 10);
    }
    return out;
  }

  function parsePsExport(text) {
    const rawLines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    const sets = [];
    const findings = [];
    let teamName = null;
    let cur = null;

    const finishCur = () => {
      if (!cur) return;
      if (
        cur.happiness === undefined &&
        cur.moves.some((m) => toId(m) === "frustration")
      ) {
        cur.happiness = 0;
      }
      sets.push(cur);
      cur = null;
    };

    for (let i = 0; i < rawLines.length; i++) {
      const lineNo = i + 1;
      const line = rawLines[i].trim();
      if (!line || /^-{3,}$/.test(line)) {
        finishCur();
        continue;
      }
      if (/^={3,}/.test(line) && /={3,}$/.test(line)) {
        finishCur();
        teamName = line.replace(/^=+\s*/, "").replace(/\s*=+$/, "").trim() || null;
        continue;
      }
      if (!cur) {
        const low = line.toLowerCase();
        if (
          line.startsWith("-") ||
          line.startsWith("~") ||
          PROPERTY_PREFIXES.some((p) => low.startsWith(p))
        ) {
          findings.push({
            line: lineNo,
            message: `${lineNo}行目: ポケモン名（先頭行）の前にプロパティや技行があります：「${line}」`,
          });
          continue;
        }
        let head = line;
        let item = "";
        const atIdx = head.indexOf(" @ ");
        if (atIdx >= 0) {
          item = head.slice(atIdx + 3).trim();
          head = head.slice(0, atIdx).trim();
        } else if (head.includes("@")) {
          const idx = head.indexOf("@");
          item = head.slice(idx + 1).trim();
          head = head.slice(0, idx).trim();
        }
        if (toId(item) === "noitem" || item === "なし") item = "";

        let gender;
        const gMatch = /\s*\(([MF])\)\s*$/i.exec(head);
        if (gMatch) {
          gender = gMatch[1].toUpperCase();
          head = head.slice(0, gMatch.index).trim();
        }

        let name = head;
        let species = head;
        const parenMatch = /^(.*?)\s*\(([^()]+)\)\s*$/.exec(head);
        if (parenMatch) {
          name = parenMatch[1].trim() || parenMatch[2].trim();
          species = parenMatch[2].trim();
        }
        if (!species) {
          findings.push({
            line: lineNo,
            message: `${lineNo}行目: 種族名が空です。`,
          });
          continue;
        }
        cur = {
          name,
          species,
          item,
          ability: "",
          moves: [],
        };
        if (gender) cur.gender = gender;
        continue;
      }

      if (line.startsWith("-") || line.startsWith("~")) {
        let mv = line.slice(1).trim();
        // Convert "Hidden Power [Ice]" -> "Hidden Power Ice"
        mv = mv.replace(/\[([^\]]+)\]/g, "$1").trim();
        if (mv) cur.moves.push(mv);
        continue;
      }

      const colonIdx = line.indexOf(":");
      if (colonIdx > 0) {
        const key = line.slice(0, colonIdx).trim().toLowerCase();
        const val = line.slice(colonIdx + 1).trim();
        if (key === "level") {
          if (!/^\d+$/.test(val)) {
            findings.push({ line: lineNo, message: `${lineNo}行目: Level の値が不正です：「${val}」` });
          } else {
            const lv = parseInt(val, 10);
            if (!Number.isSafeInteger(lv) || lv < 1 || lv > 100) {
              findings.push({ line: lineNo, message: `${lineNo}行目: Level の値が不正です：「${val}」` });
            } else {
              cur.level = lv;
            }
          }
        } else if (key === "ability" || key === "trait") {
          cur.ability = val;
        } else if (key === "shiny") {
          if (!/^(?:yes|no|true|false|0|1)$/i.test(val)) {
            findings.push({ line: lineNo, message: `${lineNo}行目: Shiny の値が不正です：「${val}」` });
          } else {
            cur.shiny = /^(?:yes|true|1)$/i.test(val);
          }
        } else if (key === "happiness") {
          if (!/^\d+$/.test(val)) {
            findings.push({ line: lineNo, message: `${lineNo}行目: Happiness の値が不正です：「${val}」` });
          } else {
            const hap = parseInt(val, 10);
            if (!Number.isSafeInteger(hap) || hap < 0 || hap > 255) {
              findings.push({ line: lineNo, message: `${lineNo}行目: Happiness の値が不正です：「${val}」` });
            } else {
              cur.happiness = hap;
            }
          }
        } else if (key === "evs") {
          cur.evs = parseStatSpread(val, lineNo, "EVs", findings);
        } else if (key === "ivs") {
          cur.ivs = parseStatSpread(val, lineNo, "IVs", findings);
        } else if (key === "hidden power" || key === "pokeball" || key === "tera type") {
          // Tolerated metadata lines
        } else {
          findings.push({
            line: lineNo,
            message: `${lineNo}行目: 未対応のプロパティ行です：「${line}」`,
          });
        }
        continue;
      }

      if (/nature$/i.test(line)) {
        cur.nature = line.replace(/\s*nature$/i, "").trim();
        continue;
      }

      findings.push({
        line: lineNo,
        message: `${lineNo}行目: 解釈できない行です：「${line}」`,
      });
    }
    finishCur();
    return { sets, findings, teamName };
  }

  function extractKifuCode(text) {
    const m = /NC2-[A-Za-z0-9_-]+/.exec(String(text || ""));
    return m ? m[0] : null;
  }

  const API = {
    dedupeProtocolLines,
    analyzeRunGames,
    parsePsExport,
    extractKifuCode,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = API;
  } else {
    root.EvaluateAnalysis = API;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
