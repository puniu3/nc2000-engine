use std::collections::BTreeMap;

use miniz_oxide::{deflate::compress_to_vec, inflate::decompress_to_vec_with_limit};
use sha2::{Digest, Sha256};

use crate::{
    battle::{EngineError, PokemonSet, SearchChoice},
    choice::Choice,
    dex::{toid, Dex},
    prng::Prng,
    rules::{CastleOverlayConfig, LearnsetPolicy, Ruleset},
    state::Battle,
};

/// Bump manually ONLY when `Battle` state transitions, PRNG draws, or legal-choice ordering change.
pub const ENGINE_EPOCH: u32 = 1;

/// Replay compatibility tag for `ENGINE_EPOCH`. Epoch 1 preserves the historical tag
/// checked by `NC2-…` records and `fixtures/replay/transition-compatible.json`.
pub const ENGINE_FINGERPRINT: [u8; 16] = [
    41, 101, 229, 191, 83, 13, 34, 22, 119, 166, 40, 224, 139, 210, 186, 231,
];

pub const PREFIX: &str = "NC2-";
const HEADER: usize = 48;
const MAX_BYTES: usize = 4096;
const MAX_ROUNDS: usize = 3010;
const FLAG_HAS_RULESET: u8 = 1 << 2;
const RULESET_TRAILER_LEN: usize = 4;
const RULESET_KIND_CASTLE_PBS: u8 = 1;
const STATS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];
const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub fn fingerprint(json: &str) -> [u8; 16] {
    let mut h = Sha256::new();
    h.update(ENGINE_FINGERPRINT);
    h.update(json.as_bytes());
    h.finalize()[..16].try_into().unwrap()
}

#[derive(Clone)]
pub struct Replay {
    pub teams: [Vec<PokemonSet>; 2],
    pub seed: String,
    pub caps: [Option<u32>; 2],
    pub open: bool,
    pub bot_side: usize,
    pub ruleset: Ruleset,
    pub rounds: Vec<[Option<SearchChoice>; 2]>,
}

pub struct Recorder {
    pub replay: Replay,
    pending: [Option<SearchChoice>; 2],
}

impl Recorder {
    pub fn new(dex: &Dex, battle: &Battle, teams: [Vec<PokemonSet>; 2], seed: &str) -> Self {
        let teams = std::array::from_fn(|side| {
            teams[side]
                .iter()
                .enumerate()
                .map(|(i, set)| {
                    let p = &battle.sides[side].roster[i];
                    let item: String = if battle.is_castle() {
                        let raw_id = toid(&set.item);
                        if let Some(idx) = Dex::castle_extra_mail_index(&raw_id) {
                            crate::dex::CASTLE_EXTRA_MAILS[idx].0.into()
                        } else {
                            p.item.map(|id| dex.items.key(id)).unwrap_or("").into()
                        }
                    } else {
                        p.item.map(|id| dex.items.key(id)).unwrap_or("").into()
                    };
                    let gender = if battle.is_castle() {
                        Some(p.gender.as_str().into())
                    } else {
                        set.gender
                            .clone()
                            .filter(|g| matches!(g.as_str(), "M" | "F" | "N"))
                    };
                    PokemonSet {
                        name: p.name.as_str().into(),
                        species: dex.species.key(p.base_species).into(),
                        item,
                        ability: String::new(),
                        moves: p
                            .base_move_slots
                            .iter()
                            .map(|m| dex.moves.key(m.id).into())
                            .collect(),
                        level: p.level as u8,
                        happiness: Some(p.happiness),
                        gender,
                        ivs: Some(
                            STATS
                                .iter()
                                .enumerate()
                                .map(|(i, k)| (k.to_string(), p.set_ivs[i] as u8))
                                .collect(),
                        ),
                        evs: Some(
                            STATS
                                .iter()
                                .enumerate()
                                .map(|(i, k)| (k.to_string(), p.set_evs[i] as u16))
                                .collect(),
                        ),
                    }
                })
                .collect()
        });
        Self {
            replay: Replay {
                teams,
                seed: seed.into(),
                caps: battle.preview_level_caps,
                open: true,
                bot_side: 1,
                ruleset: battle.ruleset,
                rounds: Vec::new(),
            },
            pending: [None; 2],
        }
    }

    pub fn choose(
        &mut self,
        dex: &Dex,
        battle: &mut Battle,
        side: usize,
        input: &str,
    ) -> Result<(), EngineError> {
        if side > 1 {
            return Err(EngineError::InvalidChoice("invalid side".into()));
        }
        let needs = battle.needs_choice();
        let legal = battle.legal_choices(dex, side);
        let chosen = resolve(dex, battle, side, &legal, input)
            .ok_or_else(|| EngineError::InvalidChoice(format!("cannot record {input}")))?;
        if let Err(error) = battle.choose(dex, side, input) {
            return Err(error);
        }
        self.pending[side] = Some(chosen);
        if (0..2).all(|s| !needs[s] || self.pending[s].is_some()) {
            self.replay.rounds.push(self.pending);
            self.pending = [None; 2];
        }
        Ok(())
    }
}

fn resolve(
    dex: &Dex,
    battle: &mut Battle,
    side: usize,
    legal: &[SearchChoice],
    input: &str,
) -> Option<SearchChoice> {
    let parsed = Choice::parse(input).ok()?;
    if parsed.len() != 1 {
        return None;
    }
    let mut parsed = parsed[0].clone();
    let locked = battle
        .active_id(side)
        .and_then(|a| {
            battle
                .get_locked_move(dex, a)
                .or_else(|| battle.get_semi_locked_move(dex, a))
        })
        .is_some();
    if let Choice::MoveBySlot(slot) = parsed {
        let p = battle.poke(battle.active_id(side)?);
        let max_slot = p.move_slots.len().max(1);
        if locked && slot >= 1 && (slot as usize) <= max_slot {
            if let Some(SearchChoice::Move(id)) = legal.first().copied() {
                parsed = Choice::MoveById(dex.moves.key(id).into());
            }
        } else if slot == 1
            && legal.len() == 1
            && matches!(legal[0], SearchChoice::Move(id) if dex.moves.key(id) == "struggle")
        {
            parsed = Choice::MoveById("struggle".into());
        } else {
            parsed = Choice::MoveById(
                dex.moves
                    .key(p.move_slots.iter().nth(slot.checked_sub(1)? as usize)?.id)
                    .into(),
            );
        }
    }
    if let Choice::Team(slots) = &mut parsed {
        let size = battle.sides[side].party.len().min(3);
        slots.truncate(size);
        for i in 1..=size as u8 {
            if slots.len() < size && !slots.contains(&i) {
                slots.push(i);
            }
        }
    }
    legal.iter().copied().find(|c| match (&parsed, c) {
        (Choice::Team(slots), SearchChoice::Team(s)) => slots
            .iter()
            .copied()
            .eq(s.iter().copied().filter(|x| *x != 0)),
        (Choice::Switch(a), SearchChoice::Switch(b)) => a == b,
        (Choice::Pass, SearchChoice::Pass) => true,
        (Choice::MoveById(m), SearchChoice::Move(id)) => {
            let name = toid(m);
            let key = dex.moves.key(*id);
            key == name
                || (name.starts_with("hiddenpower") && key.starts_with("hiddenpower"))
                || key == "struggle"
                || (locked && legal.len() == 1)
        }
        _ => false,
    })
}

impl Replay {
    pub fn initial(&self, dex: &Dex) -> Result<Battle, String> {
        let mut b = Battle::from_fixture_with_ruleset(
            dex,
            &self.seed,
            &self.teams[0],
            &self.teams[1],
            self.ruleset,
        )
        .map_err(|e| format!("{e:?}"))?;
        b.preview_level_caps = self.caps;
        Ok(b)
    }

    pub fn apply(&self, dex: &Dex, battle: &mut Battle, round: usize) -> Result<(), String> {
        let picks = self.rounds.get(round).ok_or("replay round out of range")?;
        battle
            .apply_choices(dex, *picks)
            .map_err(|e| format!("{e:?}"))
    }

    pub fn at(&self, dex: &Dex, round: usize) -> Result<Battle, String> {
        if round > self.rounds.len() {
            return Err("replay round out of range".into());
        }
        let mut b = self.initial(dex)?;
        for i in 0..round {
            self.apply(dex, &mut b, i)?;
        }
        Ok(b)
    }

    pub fn encode(&self, dex: &Dex) -> Result<String, String> {
        if self.bot_side > 1 || self.rounds.len() > MAX_ROUNDS {
            return Err("replay limits exceeded".into());
        }
        for team in &self.teams {
            if team.is_empty() || team.len() > 6 {
                return Err("team size out of range".into());
            }
            for p in team {
                if p.level == 0 {
                    return Err("level out of range".into());
                }
                if p.moves.is_empty() || p.moves.len() > 4 {
                    return Err("move count out of range".into());
                }
            }
        }
        let is_castle = self.ruleset.is_castle();
        let mut castle_initial = if is_castle {
            Some(self.initial(dex)?)
        } else {
            None
        };
        let mut teams = Bits::default();
        for (side_idx, team) in self.teams.iter().enumerate() {
            if team.is_empty() || team.len() > 6 {
                return Err("team size out of range".into());
            }
            for (slot_idx, p) in team.iter().enumerate() {
                let species = dex.species.id(&toid(&p.species)).ok_or("unknown species")?;
                teams.put(u16::from(species) as u32, 8)?;
                if is_castle {
                    let item = if p.item.is_empty() {
                        0
                    } else {
                        let raw_id = toid(&p.item);
                        if let Some(idx) = Dex::castle_extra_mail_index(&raw_id) {
                            (dex.items.len() + 1 + idx) as u32
                        } else {
                            u16::from(dex.castle_item_id(&raw_id).ok_or("unknown item")?) as u32 + 1
                        }
                    };
                    teams.put(item, 7)?;
                } else {
                    let item = if p.item.is_empty() {
                        0
                    } else {
                        u16::from(dex.items.id(&toid(&p.item)).ok_or("unknown item")?) as u32 + 1
                    };
                    teams.put(item, 6)?;
                }
                teams.put(p.level as u32, 8)?;
                if p.moves.is_empty() || p.moves.len() > 4 {
                    return Err("move count out of range".into());
                }
                teams.put(p.moves.len() as u32, 3)?;
                for i in 0..4 {
                    let id = match p.moves.get(i) {
                        Some(m) => u16::from(dex.moves.id(&toid(m)).ok_or("unknown move")?) as u32,
                        None => 0,
                    };
                    teams.put(id, 9)?;
                }
                if let Some(ref b0) = castle_initial {
                    let roster_p = &b0.sides[side_idx].roster[slot_idx];
                    for i in 0..6 {
                        teams.put((roster_p.set_ivs[i].clamp(0, 31) >> 1) as u32, 4)?;
                    }
                    for i in 0..6 {
                        teams.put(roster_p.set_evs[i].clamp(0, 255) as u32, 8)?;
                    }
                    teams.put(p.happiness.unwrap_or(255) as u32, 8)?;
                    teams.put(
                        match roster_p.gender.as_str() {
                            "M" => 1,
                            "F" => 2,
                            "N" => 3,
                            _ => 0,
                        },
                        2,
                    )?;
                } else {
                    for k in STATS {
                        teams.put(
                            (p.ivs
                                .as_ref()
                                .and_then(|m| m.get(k))
                                .copied()
                                .unwrap_or(31)
                                .min(31)
                                >> 1) as u32,
                            4,
                        )?;
                    }
                    for k in STATS {
                        teams.put(
                            p.evs
                                .as_ref()
                                .and_then(|m| m.get(k))
                                .copied()
                                .unwrap_or(0)
                                .min(255) as u32,
                            8,
                        )?;
                    }
                    teams.put(p.happiness.unwrap_or(255) as u32, 8)?;
                    teams.put(
                        match p.gender.as_deref() {
                            Some("M") => 1,
                            Some("F") => 2,
                            Some("N") => 3,
                            _ => 0,
                        },
                        2,
                    )?;
                }
                let name = if p.name == dex.species.get(species).name {
                    ""
                } else {
                    &p.name
                };
                if name.len() > 24 {
                    return Err("nickname too long".into());
                }
                teams.put(name.len() as u32, 6)?;
                for byte in name.bytes() {
                    teams.put(byte as u32, 8)?;
                }
            }
        }
        let mut actions = Bits::default();
        let mut battle = match castle_initial.take() {
            Some(b) => b,
            None => self.initial(dex)?,
        };
        for (round, picks) in self.rounds.iter().enumerate() {
            let needs = battle.needs_choice();
            if !needs.iter().any(|n| *n) {
                return Err("input after battle end".into());
            }
            for side in 0..2 {
                if needs[side] != picks[side].is_some() {
                    return Err("incomplete request round".into());
                }
                if let Some(pick) = picks[side] {
                    let legal = battle.legal_choices(dex, side);
                    let i = legal
                        .iter()
                        .position(|p| *p == pick)
                        .ok_or("illegal replay choice")?;
                    actions.put(i as u32, width(legal.len()))?;
                }
            }
            self.apply(dex, &mut battle, round)?;
        }
        let mut raw = vec![0; HEADER];
        raw[0] = 1;
        raw[1..17].copy_from_slice(&dex.replay_fingerprint);
        let seed = Prng::from_seed_str(&self.seed)
            .ok_or("bad seed")?
            .seed_str();
        for (i, limb) in seed.split(',').enumerate() {
            raw[17 + i * 2..19 + i * 2]
                .copy_from_slice(&limb.parse::<u16>().unwrap().to_be_bytes());
        }
        for s in 0..2 {
            raw[25 + 5 * s] = self.caps[s].is_some() as u8;
            raw[26 + 5 * s..30 + 5 * s].copy_from_slice(&self.caps[s].unwrap_or(0).to_be_bytes());
            raw[35 + s] = self.teams[s].len() as u8;
        }
        for (offset, n) in [(37, self.rounds.len()), (39, teams.len), (41, actions.len)] {
            let n = u16::try_from(n).map_err(|_| "replay too large")?;
            raw[offset..offset + 2].copy_from_slice(&n.to_be_bytes());
        }
        let has_ruleset = !self.ruleset.is_ps();
        raw[43] = self.open as u8
            | ((self.bot_side as u8) << 1)
            | if has_ruleset { FLAG_HAS_RULESET } else { 0 };
        raw.extend(teams.bytes);
        raw.extend(actions.bytes);
        if let Ruleset::CastlePbs(cfg) = self.ruleset {
            raw.extend(encode_castle_trailer(cfg));
        }
        let checksum = checksum(&raw);
        raw[44..48].copy_from_slice(&checksum);
        if raw.len() > MAX_BYTES {
            return Err("replay too large".into());
        }
        let compressed = compress_to_vec(&raw, 9);
        let mut data = vec![(compressed.len() < raw.len()) as u8];
        data.extend(if compressed.len() < raw.len() {
            compressed
        } else {
            raw
        });
        Ok(format!("{PREFIX}{}", base64_encode(&data)))
    }

    pub fn decode(dex: &Dex, code: &str) -> Result<Self, String> {
        let data = base64_decode(
            code.trim()
                .strip_prefix(PREFIX)
                .ok_or("not a replay code")?,
        )?;
        let (&mode, payload) = data.split_first().ok_or("empty replay")?;
        let raw = match mode {
            0 => payload.to_vec(),
            1 => decompress_to_vec_with_limit(payload, MAX_BYTES).map_err(|_| "damaged replay")?,
            _ => return Err("unsupported replay encoding".into()),
        };
        if raw.len() < HEADER || raw.len() > MAX_BYTES || raw[0] != 1 {
            return Err("unsupported replay encoding".into());
        }
        if raw[44..48] != checksum(&raw) {
            return Err("damaged replay".into());
        }
        if raw[1..17] != dex.replay_fingerprint {
            return Err("incompatible replay version".into());
        }
        if raw[43] > 7 {
            return Err("invalid replay settings".into());
        }
        let has_ruleset = (raw[43] & FLAG_HAS_RULESET) != 0;
        let read16 = |i| u16::from_be_bytes(raw[i..i + 2].try_into().unwrap()) as usize;
        let count = read16(37);
        if count > MAX_ROUNDS {
            return Err("too many replay rounds".into());
        }
        let team_bits = read16(39);
        let action_bits = read16(41);
        let split = HEADER + team_bits.div_ceil(8);
        let action_end = split + action_bits.div_ceil(8);
        let expected_len = action_end + if has_ruleset { RULESET_TRAILER_LEN } else { 0 };
        if expected_len != raw.len() {
            return Err("damaged replay length".into());
        }
        let ruleset = if has_ruleset {
            decode_castle_trailer(&raw[action_end..expected_len])?
        } else {
            Ruleset::PsStadium2
        };
        let mut input = Reader::new(&raw[HEADER..split], team_bits);
        let mut teams: [Vec<PokemonSet>; 2] = [Vec::new(), Vec::new()];
        for side in 0..2 {
            if !(1..=6).contains(&raw[35 + side]) {
                return Err("invalid team count".into());
            }
            for _ in 0..raw[35 + side] {
                let species = dex
                    .species
                    .keys
                    .get(input.get(8)? as usize)
                    .ok_or("unknown species")?
                    .clone();
                let item = if ruleset.is_castle() {
                    let raw_item = input.get(7)? as usize;
                    if raw_item == 0 {
                        String::new()
                    } else if raw_item <= dex.items.keys.len() {
                        dex.items.keys[raw_item - 1].clone()
                    } else if let Some((k, _)) =
                        crate::dex::CASTLE_EXTRA_MAILS.get(raw_item - 1 - dex.items.keys.len())
                    {
                        (*k).to_string()
                    } else {
                        return Err("unknown item".into());
                    }
                } else {
                    let item = input.get(6)?;
                    if item == 0 {
                        String::new()
                    } else {
                        dex.items
                            .keys
                            .get(item as usize - 1)
                            .ok_or("unknown item")?
                            .clone()
                    }
                };
                let level = input.get(8)? as u8;
                if level == 0 {
                    return Err("invalid level".into());
                }
                let n = input.get(3)? as usize;
                if !(1..=4).contains(&n) {
                    return Err("invalid move count".into());
                }
                let mut moves = Vec::new();
                for i in 0..4 {
                    let m = input.get(9)? as usize;
                    if i < n {
                        moves.push(dex.moves.keys.get(m).ok_or("unknown move")?.clone());
                    }
                }
                let mut ivs = BTreeMap::new();
                for k in STATS {
                    ivs.insert(k.into(), input.get(4)? as u8 * 2);
                }
                let mut evs = BTreeMap::new();
                for k in STATS {
                    evs.insert(k.into(), input.get(8)? as u16);
                }
                let happiness = Some(input.get(8)? as u8);
                let gender = match input.get(2)? {
                    0 => None,
                    1 => Some("M".into()),
                    2 => Some("F".into()),
                    _ => Some("N".into()),
                };
                let n = input.get(6)? as usize;
                if n > 24 {
                    return Err("nickname too long".into());
                }
                let name = String::from_utf8(
                    (0..n)
                        .map(|_| input.get(8).map(|b| b as u8))
                        .collect::<Result<_, _>>()?,
                )
                .map_err(|_| "invalid nickname")?;
                teams[side].push(PokemonSet {
                    name,
                    species,
                    item,
                    ability: String::new(),
                    moves,
                    level,
                    evs: Some(evs),
                    ivs: Some(ivs),
                    happiness,
                    gender,
                });
            }
        }
        input.finish()?;
        let seed = (0..4)
            .map(|i| read16(17 + i * 2).to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut caps = [None; 2];
        for s in 0..2 {
            if raw[25 + 5 * s] > 1 {
                return Err("invalid cap".into());
            }
            if raw[25 + 5 * s] == 1 {
                caps[s] = Some(u32::from_be_bytes(
                    raw[26 + 5 * s..30 + 5 * s].try_into().unwrap(),
                ));
            }
        }
        let mut replay = Self {
            teams,
            seed,
            caps,
            open: raw[43] & 1 != 0,
            bot_side: ((raw[43] >> 1) & 1) as usize,
            ruleset,
            rounds: Vec::new(),
        };
        let mut battle = replay.initial(dex)?;
        let mut input = Reader::new(&raw[split..action_end], action_bits);
        for _ in 0..count {
            let needs = battle.needs_choice();
            if !needs.iter().any(|n| *n) {
                return Err("input after battle end".into());
            }
            let mut picks = [None; 2];
            for side in 0..2 {
                if needs[side] {
                    let legal = battle.legal_choices(dex, side);
                    let index = input.get(width(legal.len()))? as usize;
                    picks[side] = Some(*legal.get(index).ok_or("illegal replay choice")?);
                }
            }
            battle
                .apply_choices(dex, picks)
                .map_err(|e| format!("{e:?}"))?;
            replay.rounds.push(picks);
        }
        input.finish()?;
        Ok(replay)
    }
}

fn encode_castle_trailer(cfg: CastleOverlayConfig) -> [u8; RULESET_TRAILER_LEN] {
    let mut flags = 0u8;
    if cfg.recoil_1v1_attacker_wins {
        flags |= 1 << 0;
    }
    if cfg.perish_dbond_lastmon_forfeit {
        flags |= 1 << 1;
    }
    if cfg.overflow_mode {
        flags |= 1 << 2;
    }
    if matches!(cfg.learnset_policy, LearnsetPolicy::CastleJpEvents) {
        flags |= 1 << 3;
    }
    if cfg.turn_limit.is_some() {
        flags |= 1 << 4;
    }
    let [lim_hi, lim_lo] = cfg.turn_limit.unwrap_or(0).to_be_bytes();
    [RULESET_KIND_CASTLE_PBS, flags, lim_hi, lim_lo]
}

fn decode_castle_trailer(bytes: &[u8]) -> Result<Ruleset, String> {
    if bytes.len() != RULESET_TRAILER_LEN || bytes[0] != RULESET_KIND_CASTLE_PBS {
        return Err("unsupported replay ruleset".into());
    }
    let flags = bytes[1];
    if flags & !0x1F != 0 {
        return Err("invalid replay ruleset flags".into());
    }
    let raw_limit = u16::from_be_bytes([bytes[2], bytes[3]]);
    let has_limit = (flags & (1 << 4)) != 0;
    if !has_limit && raw_limit != 0 {
        return Err("invalid replay turn limit".into());
    }
    Ok(Ruleset::CastlePbs(CastleOverlayConfig {
        recoil_1v1_attacker_wins: (flags & (1 << 0)) != 0,
        perish_dbond_lastmon_forfeit: (flags & (1 << 1)) != 0,
        overflow_mode: (flags & (1 << 2)) != 0,
        learnset_policy: if (flags & (1 << 3)) != 0 {
            LearnsetPolicy::CastleJpEvents
        } else {
            LearnsetPolicy::PsGen2Stadium2
        },
        turn_limit: has_limit.then_some(raw_limit),
    }))
}

fn checksum(raw: &[u8]) -> [u8; 4] {
    let mut hash = Sha256::new();
    hash.update(&raw[..44]);
    hash.update(&raw[48..]);
    hash.finalize()[..4].try_into().unwrap()
}

fn width(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    len: usize,
}
impl Bits {
    fn put(&mut self, value: u32, n: usize) -> Result<(), String> {
        if n < 32 && value as u64 >= 1u64 << n {
            return Err("value exceeds replay field".into());
        }
        for i in (0..n).rev() {
            if self.len % 8 == 0 {
                self.bytes.push(0);
            }
            self.bytes[self.len / 8] |= (((value >> i) & 1) as u8) << (7 - self.len % 8);
            self.len += 1;
        }
        Ok(())
    }
}
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    len: usize,
}
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], len: usize) -> Self {
        Self { bytes, pos: 0, len }
    }
    fn get(&mut self, n: usize) -> Result<u32, String> {
        if self.pos + n > self.len {
            return Err("truncated replay".into());
        }
        let mut v = 0;
        for _ in 0..n {
            v = v * 2 + ((self.bytes[self.pos / 8] >> (7 - self.pos % 8)) & 1) as u32;
            self.pos += 1;
        }
        Ok(v)
    }
    fn finish(&self) -> Result<(), String> {
        if self.pos != self.len
            || self.len % 8 != 0
                && self.bytes.last().copied().unwrap_or(0) & ((1 << (8 - self.len % 8)) - 1) != 0
        {
            return Err("trailing replay bits".into());
        }
        Ok(())
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let v = (c[0] as u32) << 16
            | (c.get(1).copied().unwrap_or(0) as u32) << 8
            | c.get(2).copied().unwrap_or(0) as u32;
        for i in 0..c.len() + 1 {
            out.push(ALPHABET[((v >> (18 - i * 6)) & 63) as usize] as char);
        }
    }
    out
}
fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    if text.is_empty() || text.len() > (MAX_BYTES + 1) * 4 / 3 + 4 || text.len() % 4 == 1 {
        return Err("invalid replay length".into());
    }
    let mut out = Vec::new();
    let mut value = 0u32;
    let mut bits = 0;
    for c in text.bytes() {
        let n = ALPHABET
            .iter()
            .position(|b| *b == c)
            .ok_or("invalid replay alphabet")? as u32;
        value = (value << 6 | n) & 0xffffff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((value >> bits) as u8);
        }
    }
    if bits != 0 && value & ((1 << bits) - 1) != 0 {
        return Err("invalid replay padding".into());
    }
    Ok(out)
}
