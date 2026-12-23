//! Deterministic, panic-free 1-ply physics fallback for out-of-scope battles
//! (`Observer::out_of_scope == true`, e.g., when an opponent reveals an excluded
//! minor move such as Dig, Fly, Disable, Transform, Metronome, Sketch, Mimic,
//! Future Sight, Wrap/Bind, or Outrage) and rare search-unavailable edge cases.
//!
//! Guarantees:
//! - Zero panics regardless of partial/missing observation or request fields.
//! - Always returns an exact string from `legal_actions` whenever non-empty.
//! - Zero dependency on search trees, worlds, or legacy crates (pure `dex_data` + `step` math).

use gen2_castle_engine::dex_data::{
    hidden_power_from_name, move_from_name, species_from_name, type_is_physical, ItemKind,
    MoveEffect, ITEM_TABLE, MF_DEFROST, MF_DRAIN_HALF, MF_MULTIHIT_2, MF_MULTIHIT_2_5,
    MF_RECOIL_QTR, MF_SLEEP_USABLE, MOVE_HIDDENPOWER, MOVE_NONE, MOVE_STRUGGLE, MOVE_TABLE,
    SPECIES_OBS_META, SPECIES_TABLE, STAT_ITEM_LIGHT_BALL, STAT_ITEM_METAL_POWDER,
    STAT_ITEM_THICK_CLUB, TYPE_FIRE, TYPE_FLYING, TYPE_GHOST, TYPE_GRASS, TYPE_GROUND, TYPE_NONE,
    TYPE_POISON, TYPE_STEEL,
};
use gen2_castle_engine::step::{apply_boost_stage, castle_damage_base, type_effectiveness};
use gen2_castle_engine::{MonStatic, Status, Weather};
use serde_json::Value;

use crate::observer::{parse_condition, parse_details, MonObs, Observer};

/// Castle accuracy lookup (`acc_idx` in `1..=10` -> probability in `(0, 1]`).
#[inline]
fn move_acc_prob(acc_idx: u8) -> f64 {
    match acc_idx {
        0 => 1.0,
        1 => 0.50,
        2 => 0.55,
        3 => 0.60,
        4 => 0.70,
        5 => 0.75,
        6 => 0.80,
        7 => 0.85,
        8 => 0.90,
        9 => 0.95,
        _ => 1.0,
    }
}

/// Choose a deterministic, physics-grounded action strictly from `legal_actions`.
#[allow(clippy::too_many_arguments)]
pub fn choose_out_of_scope_fallback(
    obs: &Observer,
    own_roster: &[Option<MonStatic>; 6],
    own_preview_req_pos: &[usize; 6],
    own_picked: Option<[usize; 3]>,
    own_live_hp: &[Option<u16>; 3],
    own_party_req_pos: &[usize; 3],
    raw_request: &Value,
    legal_actions: &[String],
) -> Option<String> {
    if legal_actions.is_empty() {
        return None;
    }
    if legal_actions.len() == 1 {
        return Some(legal_actions[0].clone());
    }

    let is_preview = raw_request
        .get("teamPreview")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || legal_actions[0].starts_with("team ");

    if is_preview {
        return choose_preview_fallback(obs, own_roster, own_preview_req_pos, legal_actions);
    }

    choose_battle_fallback(
        obs,
        own_roster,
        own_picked,
        own_live_hp,
        own_party_req_pos,
        raw_request,
        legal_actions,
    )
}

fn parse_team_digits(action: &str) -> Option<[usize; 3]> {
    let rest = action.strip_prefix("team ")?.trim();
    let nums: Vec<usize> = if rest.len() == 3 && rest.bytes().all(|b| b.is_ascii_digit()) {
        rest.bytes().map(|b| (b - b'0') as usize).collect()
    } else {
        rest.split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<usize>().ok())
            .collect()
    };
    if nums.len() == 3 {
        Some([nums[0], nums[1], nums[2]])
    } else {
        None
    }
}

fn roster_slot_for_preview_pos(own_preview_req_pos: &[usize; 6], pos_1based: usize) -> Option<usize> {
    own_preview_req_pos
        .iter()
        .position(|&p| p == pos_1based)
        .or_else(|| pos_1based.checked_sub(1).filter(|&i| i < 6))
}

fn species_bst(sp_id: u8) -> f64 {
    let sp = SPECIES_TABLE[sp_id as usize];
    let meta = SPECIES_OBS_META[sp_id as usize];
    sp.base_hp as f64
        + sp.base_atk as f64
        + sp.base_def as f64
        + meta.base_spa as f64
        + meta.base_spd as f64
        + sp.base_spe as f64
}

fn choose_preview_fallback(
    obs: &Observer,
    own_roster: &[Option<MonStatic>; 6],
    own_preview_req_pos: &[usize; 6],
    legal_actions: &[String],
) -> Option<String> {
    let opp_roster = &obs.opp().roster;
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;

    for (idx, action) in legal_actions.iter().enumerate() {
        let mut score = 0.0f64;
        if let Some(digits) = parse_team_digits(action) {
            let mut lv_sum = 0u32;
            for (pos_i, &d) in digits.iter().enumerate() {
                if let Some(slot) = roster_slot_for_preview_pos(own_preview_req_pos, d) {
                    if let Some(mon) = own_roster[slot] {
                        lv_sum += mon.level() as u32;
                        let bst = species_bst(mon.species);
                        // Slight lead preference for sturdy/strong matchup mons
                        let weight = if pos_i == 0 { 1.15 } else { 1.0 };
                        score += weight * (bst * 0.05 + mon.level() as f64 * 1.5);
                        if !opp_roster.is_empty() {
                            let mut mu_sum = 0.0;
                            for opp in opp_roster {
                                mu_sum += static_mon_vs_opp_obs_matchup(&mon, opp, obs.weather, false);
                            }
                            score += weight * (mu_sum / opp_roster.len() as f64) * 20.0;
                        }
                    }
                }
            }
            if lv_sum <= 155 {
                score += lv_sum as f64 * 0.5;
            }
        }
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    Some(legal_actions[best_idx].clone())
}

#[derive(Clone, Copy)]
struct LivePartySlot {
    mon: Option<MonStatic>,
    cur_hp: u16,
    max_hp: u16,
    status: Status,
    species: u8,
    level: u8,
    req_pos: usize,
    is_active: bool,
}

fn parse_status_from_condition(cond: &str) -> Status {
    let mut parts = cond.split_ascii_whitespace();
    let _hp = parts.next();
    match parts.next().unwrap_or("") {
        "brn" => Status::Brn,
        "par" => Status::Par,
        "slp" => Status::Slp,
        "frz" => Status::Frz,
        "psn" => Status::Psn,
        "tox" => Status::Tox,
        "fnt" => Status::Fnt,
        _ => Status::None,
    }
}

fn build_live_party(
    obs: &Observer,
    own_roster: &[Option<MonStatic>; 6],
    own_picked: Option<[usize; 3]>,
    own_live_hp: &[Option<u16>; 3],
    own_party_req_pos: &[usize; 3],
    raw_request: &Value,
) -> Vec<LivePartySlot> {
    let mut slots = Vec::with_capacity(3);
    if let Some(pokes) = raw_request.pointer("/side/pokemon").and_then(Value::as_array) {
        for (req_idx, p) in pokes.iter().enumerate() {
            let req_pos = req_idx + 1;
            let details = p.get("details").and_then(Value::as_str).unwrap_or("");
            let (sp_name, level, _) = parse_details(details);
            let sp_id = species_from_name(sp_name).unwrap_or(0);
            let cond = p.get("condition").and_then(Value::as_str).unwrap_or("");
            let (cur_opt, max_opt) = parse_condition(cond);
            let status = parse_status_from_condition(cond);
            let is_active = p.get("active").and_then(Value::as_bool).unwrap_or(false);

            let mon = own_picked
                .and_then(|picked| {
                    own_party_req_pos
                        .iter()
                        .position(|&rp| rp == req_pos)
                        .and_then(|pi| own_roster.get(picked[pi]).copied().flatten())
                })
                .or_else(|| {
                    own_roster
                        .iter()
                        .flatten()
                        .copied()
                        .find(|m| m.species == sp_id && (level == 0 || m.level() == level))
                });

            let max_hp = max_opt
                .or_else(|| mon.map(|m| m.max_hp()))
                .unwrap_or(100)
                .max(1);
            let cur_hp = if status == Status::Fnt {
                0
            } else {
                cur_opt.unwrap_or(max_hp)
            };

            slots.push(LivePartySlot {
                mon,
                cur_hp,
                max_hp,
                status,
                species: if sp_id != 0 {
                    sp_id
                } else {
                    mon.map_or(0, |m| m.species)
                },
                level: if level != 0 {
                    level
                } else {
                    mon.map_or(50, |m| m.level())
                },
                req_pos,
                is_active,
            });
        }
    }

    if slots.is_empty() {
        if let Some(picked) = own_picked {
            let active_roster_slot = obs.own().active_slot;
            for (pi, &r_slot) in picked.iter().enumerate() {
                if let Some(mon) = own_roster.get(r_slot).copied().flatten() {
                    let max_hp = mon.max_hp().max(1);
                    let cur_hp = own_live_hp[pi].unwrap_or(max_hp);
                    let status = obs
                        .own()
                        .roster
                        .get(r_slot)
                        .map_or(Status::None, |m| m.status);
                    slots.push(LivePartySlot {
                        mon: Some(mon),
                        cur_hp,
                        max_hp,
                        status,
                        species: mon.species,
                        level: mon.level(),
                        req_pos: own_party_req_pos[pi],
                        is_active: active_roster_slot == Some(r_slot) || (active_roster_slot.is_none() && pi == 0),
                    });
                }
            }
        }
    }

    slots
}

fn choose_battle_fallback(
    obs: &Observer,
    own_roster: &[Option<MonStatic>; 6],
    own_picked: Option<[usize; 3]>,
    own_live_hp: &[Option<u16>; 3],
    own_party_req_pos: &[usize; 3],
    raw_request: &Value,
    legal_actions: &[String],
) -> Option<String> {
    let party = build_live_party(
        obs,
        own_roster,
        own_picked,
        own_live_hp,
        own_party_req_pos,
        raw_request,
    );
    let active = party
        .iter()
        .copied()
        .find(|s| s.is_active)
        .or_else(|| party.first().copied());
    let own_alive = party
        .iter()
        .filter(|s| s.cur_hp > 0 && s.status != Status::Fnt)
        .count()
        .max(1);
    let own_statused_bench = party
        .iter()
        .filter(|s| !s.is_active && s.cur_hp > 0 && !matches!(s.status, Status::None | Status::Fnt))
        .count();

    let opp_side = obs.opp();
    let opp_active = opp_side
        .active_slot
        .and_then(|sl| opp_side.roster.get(sl))
        .or_else(|| opp_side.roster.iter().find(|m| m.appeared && !m.fainted));

    let has_any_move = legal_actions.iter().any(|a| a.starts_with("move "));

    // Precompute active mon's baseline best offensive/matchup score so voluntary switches
    // only trigger when the active mon is genuinely in a bad spot.
    let mut best_move_score = f64::NEG_INFINITY;
    let mut scored_moves: Vec<(usize, f64)> = Vec::new();
    let mut scored_switches: Vec<(usize, f64)> = Vec::new();

    for (idx, action) in legal_actions.iter().enumerate() {
        if let Some(rest) = action.strip_prefix("move ") {
            let sc = score_move_action(
                rest.trim(),
                active,
                opp_active,
                obs,
                raw_request,
                own_alive,
                own_statused_bench,
            );
            if sc > best_move_score {
                best_move_score = sc;
            }
            scored_moves.push((idx, sc));
        } else if let Some(rest) = action.strip_prefix("switch ") {
            let req_pos = rest.trim().parse::<usize>().unwrap_or(0);
            let target = party.iter().copied().find(|s| s.req_pos == req_pos);
            let sc = score_switch_action(target, active, opp_active, obs, !has_any_move);
            scored_switches.push((idx, sc));
        }
    }

    // If we have a non-boom move that cleanly KOs, slightly penalize Self-Destruct/Explosion
    // moves so we don't throw away a healthy mon unnecessarily.
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;

    for (idx, sc) in scored_moves {
        if sc > best_score {
            best_score = sc;
            best_idx = idx;
        }
    }

    for (idx, sc) in scored_switches {
        // Voluntary switches compete against moves with a hysteresis threshold so we
        // don't loop switches unless the active mon is walled/threatened.
        let effective = if has_any_move { sc - 18.0 } else { sc };
        if effective > best_score {
            best_score = effective;
            best_idx = idx;
        }
    }

    Some(legal_actions[best_idx].clone())
}

fn resolve_move_from_action(
    rest: &str,
    active: Option<LivePartySlot>,
    raw_request: &Value,
) -> (u8, Option<u8>) {
    if let Ok(slot_1based) = rest.parse::<usize>() {
        if (1..=4).contains(&slot_1based) {
            let slot_idx = slot_1based - 1;
            if let Some(mon) = active.and_then(|a| a.mon) {
                let mid = mon.moves[slot_idx];
                if mid != MOVE_NONE {
                    let hp_t = (mid == MOVE_HIDDENPOWER).then(|| mon.hp_type());
                    return (mid, hp_t);
                }
            }
            // Fall back to live request move IDs when private stats / MonStatic are unavailable.
            let req_move_name = raw_request
                .pointer(&format!("/active/0/moves/{slot_idx}/id"))
                .and_then(Value::as_str)
                .or_else(|| {
                    let act_req_idx = active.and_then(|a| a.req_pos.checked_sub(1)).unwrap_or(0);
                    raw_request
                        .pointer(&format!("/side/pokemon/{act_req_idx}/moves/{slot_idx}"))
                        .and_then(Value::as_str)
                });
            if let Some(mv_str) = req_move_name {
                return resolve_named_move(mv_str, active);
            }
        }
        return (MOVE_NONE, None);
    }
    resolve_named_move(rest, active)
}

fn resolve_named_move(name: &str, active: Option<LivePartySlot>) -> (u8, Option<u8>) {
    if name.eq_ignore_ascii_case("struggle") {
        return (MOVE_STRUGGLE, None);
    }
    if let Some(mid) = move_from_name(name) {
        let hp_t = if mid == MOVE_HIDDENPOWER {
            hidden_power_from_name(name)
                .map(|(t, _)| t)
                .or_else(|| active.and_then(|a| a.mon).map(|m| m.hp_type()))
        } else {
            None
        };
        return (mid, hp_t);
    }
    (MOVE_NONE, None)
}

fn estimate_opp_stats(opp: &MonObs) -> (i32, i32, i32, i32, i32, i32) {
    let sp = SPECIES_TABLE[opp.species as usize];
    let max_hp = opp
        .observed_maxhp
        .map(|v| v as i32)
        .unwrap_or_else(|| {
            (((2 * sp.base_hp as i32 + 30 + 63) * opp.level as i32) / 100 + opp.level as i32 + 10)
                .max(1)
        })
        .max(1);
    let cur_hp = if let Some(exact) = opp.hp_exact {
        exact as i32
    } else if opp.hp_den > 0 {
        ((max_hp * opp.hp_num as i32) / opp.hp_den as i32).max(1)
    } else {
        max_hp
    };
    let mid = |lo: u16, hi: u16| (((lo as i32) + (hi as i32)) / 2).max(1);
    (
        cur_hp.max(1),
        max_hp,
        mid(opp.atk_lb, opp.atk_ub),
        mid(opp.def_lb, opp.def_ub),
        mid(opp.spa_lb, opp.spa_ub),
        mid(opp.spd_lb, opp.spd_ub),
    )
}

#[allow(clippy::too_many_arguments)]
fn effective_move_damage_to_opp(
    move_id: u8,
    hp_type_override: Option<u8>,
    own_mon: Option<MonStatic>,
    own_species: u8,
    own_level: u8,
    own_hp_frac: f64,
    own_status: Status,
    own_boosts: &[i8; 7],
    opp: &MonObs,
    opp_boosts: &[i8; 7],
    opp_foresight: bool,
    opp_sub_active: bool,
    opp_reflect: bool,
    opp_lightscreen: bool,
    weather: Weather,
) -> (f64, bool) {
    let md = MOVE_TABLE[move_id as usize];
    if md.category == 0 {
        return (0.0, false);
    }

    // Gen 2: HP-draining attacks fail completely against an active Substitute.
    if opp_sub_active && (md.flags & MF_DRAIN_HALF) != 0 {
        return (0.0, true);
    }

    let opp_sp = SPECIES_TABLE[opp.species as usize];
    let own_sp = SPECIES_TABLE[own_species as usize];
    let move_type = if md.effect == MoveEffect::HiddenPower {
        hp_type_override
            .or_else(|| own_mon.map(|m| m.hp_type()))
            .unwrap_or(md.move_type)
    } else {
        md.move_type
    };
    let (type_mod, is_immune) = type_effectiveness(move_type, opp_sp.type1, opp_sp.type2, opp_foresight);

    let (opp_cur_hp, _opp_max_hp, _opp_atk, opp_def_raw, _opp_spa, opp_spd_raw) =
        estimate_opp_stats(opp);

    // Special damage formulas (fixed / level / super fang / psywave / counter / mirror coat)
    match md.effect {
        MoveEffect::FixedDmg => {
            if is_immune {
                return (0.0, true);
            }
            let dmg = md.effect_param as f64 * move_acc_prob(md.acc_idx);
            return (dmg / opp_cur_hp as f64, false);
        }
        MoveEffect::LevelDmg => {
            if is_immune {
                return (0.0, true);
            }
            let dmg = own_level as f64 * move_acc_prob(md.acc_idx);
            return (dmg / opp_cur_hp as f64, false);
        }
        MoveEffect::SuperFang => {
            if is_immune {
                return (0.0, true);
            }
            let dmg = ((opp_cur_hp as f64 * 0.5).max(1.0)) * move_acc_prob(md.acc_idx);
            return (dmg / opp_cur_hp as f64, false);
        }
        MoveEffect::Psywave => {
            if is_immune {
                return (0.0, true);
            }
            let dmg = (own_level as f64 * 0.75) * move_acc_prob(md.acc_idx);
            return (dmg / opp_cur_hp as f64, false);
        }
        MoveEffect::Counter | MoveEffect::MirrorCoat => {
            if is_immune {
                return (0.0, true);
            }
            return (0.18, false);
        }
        MoveEffect::FalseSwipe => {
            if is_immune || (!opp_sub_active && opp_cur_hp <= 1) {
                return (0.0, true);
            }
        }
        MoveEffect::DreamEater => {
            if opp.status != Status::Slp || is_immune {
                return (0.0, true);
            }
        }
        MoveEffect::Snore => {
            if own_status != Status::Slp {
                return (0.0, true);
            }
        }
        _ => {}
    }

    if is_immune {
        return (0.0, true);
    }

    let base_power: i32 = match md.effect {
        MoveEffect::HiddenPower => own_mon.map_or(70, |m| m.hp_power as i32),
        MoveEffect::Return => {
            let hap = own_mon.map_or(255, |m| m.happiness as i32);
            ((hap * 10) / 25).max(1)
        }
        MoveEffect::Frustration => {
            let hap = own_mon.map_or(0, |m| m.happiness as i32);
            (((255 - hap) * 10) / 25).max(1)
        }
        MoveEffect::ReversalFlail => {
            let p = (own_hp_frac * 48.0).floor() as i32;
            if p <= 1 {
                200
            } else if p <= 4 {
                150
            } else if p <= 9 {
                100
            } else if p <= 16 {
                80
            } else if p <= 32 {
                40
            } else {
                20
            }
        }
        MoveEffect::Magnitude => 71,
        MoveEffect::Present => 40,
        MoveEffect::BeatUp => 45,
        _ => md.power as i32,
    };
    if base_power <= 0 {
        return (0.0, false);
    }

    let is_physical = type_is_physical(move_type);
    let own_meta = SPECIES_OBS_META[own_species as usize];
    let (mut atk, mut def) = if is_physical {
        let raw_atk = own_mon.map_or_else(
            || (((2 * own_sp.base_atk as i32 + 30 + 63) * own_level as i32) / 100 + 5).max(1),
            |m| m.stat(0).max(1),
        );
        let a = apply_boost_stage(raw_atk, own_boosts[0]);
        let d = apply_boost_stage(opp_def_raw, opp_boosts[1]);
        (a, d)
    } else {
        let raw_spa = own_mon.map_or_else(
            || (((2 * own_meta.base_spa as i32 + 30 + 63) * own_level as i32) / 100 + 5).max(1),
            |m| m.stat(2).max(1),
        );
        let a = apply_boost_stage(raw_spa, own_boosts[2]);
        let d = apply_boost_stage(opp_spd_raw, opp_boosts[3]);
        (a, d)
    };

    if is_physical && own_status == Status::Brn {
        atk = (atk / 2).max(1);
    }
    if is_physical && opp_reflect {
        def = (def * 2).max(1);
    }
    if !is_physical && opp_lightscreen {
        def = (def * 2).max(1);
    }

    let own_item = own_mon.map_or(0, |m| m.item);
    if is_physical
        && own_sp.stat_item_kind == STAT_ITEM_THICK_CLUB
        && ITEM_TABLE[own_item as usize].kind == ItemKind::ThickClub
    {
        atk = (atk * 2).min(999);
    } else if !is_physical
        && own_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL
        && ITEM_TABLE[own_item as usize].kind == ItemKind::LightBall
    {
        atk = (atk * 2).min(999);
    }
    if opp_sp.stat_item_kind == STAT_ITEM_METAL_POWDER {
        if let Some(Some(it)) = opp.live_item {
            if ITEM_TABLE[it as usize].kind == ItemKind::MetalPowder {
                def = (def * 3 / 2).max(1);
            }
        }
    }

    let has_type_boost = own_item != 0
        && ITEM_TABLE[own_item as usize].kind == ItemKind::TypeBoost
        && ITEM_TABLE[own_item as usize].boost_type == move_type;
    let is_stab =
        move_type != TYPE_NONE && (own_sp.type1 == move_type || own_sp.type2 == move_type);
    let is_boom = md.effect == MoveEffect::SelfDestruct;

    let base = castle_damage_base(
        own_level as i32,
        base_power,
        atk,
        def,
        is_physical,
        is_boom,
        false,
        has_type_boost,
        weather,
        move_type,
        is_stab,
        type_mod,
        false,
        1,
        1,
    );

    let hits = if (md.flags & MF_MULTIHIT_2) != 0 {
        2.0
    } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
        3.0
    } else {
        1.0
    };
    let acc = move_acc_prob(md.acc_idx);
    let mut avg_dmg = (base as f64) * (236.0 / 255.0) * hits * acc;
    if md.effect == MoveEffect::FalseSwipe && !opp_sub_active {
        avg_dmg = avg_dmg.min((opp_cur_hp - 1).max(0) as f64);
    }
    (avg_dmg / opp_cur_hp as f64, false)
}

fn score_move_action(
    rest: &str,
    active: Option<LivePartySlot>,
    opp_active: Option<&MonObs>,
    obs: &Observer,
    raw_request: &Value,
    own_alive: usize,
    own_statused_bench: usize,
) -> f64 {
    let (move_id, hp_type_override) = resolve_move_from_action(rest, active, raw_request);
    if move_id == MOVE_NONE {
        // Unrecognized / excluded move (e.g., Mimic/Transform/Metronome copied slot)
        return 12.0;
    }

    let md = MOVE_TABLE[move_id as usize];
    let own_status = active.map_or(Status::None, |a| a.status);
    let own_hp_frac = active.map_or(1.0, |a| a.cur_hp as f64 / a.max_hp.max(1) as f64);
    let own_species = active.map_or(0, |a| a.species);
    let own_level = active.map_or(50, |a| a.level);
    let own_mon = active.and_then(|a| a.mon);

    // While frozen, only MF_DEFROST attacks (Flame Wheel, Sacred Fire) can thaw and execute.
    if own_status == Status::Frz {
        if (md.flags & MF_DEFROST) == 0 {
            return -65.0;
        }
    }

    // While asleep, prioritize sleep-usable moves (Sleep Talk / Snore); non-sleep-usable
    // moves fail while asleep (and fail 100% on Rest sleep turns).
    let sleep_blocked_scale = if own_status == Status::Slp {
        if md.effect == MoveEffect::SleepTalk {
            return 85.0;
        }
        if (md.flags & MF_SLEEP_USABLE) != 0 {
            1.0
        } else {
            let guaranteed_sleep = obs
                .own()
                .active_slot
                .and_then(|sl| obs.own().roster.get(sl))
                .is_some_and(|m| m.is_rest_sleep && m.sleep_turns < 2);
            if guaranteed_sleep {
                return -65.0;
            }
            0.25
        }
    } else if matches!(md.effect, MoveEffect::SleepTalk | MoveEffect::Snore) {
        return -80.0;
    } else {
        1.0
    };

    // Damaging moves
    if md.category != 0 {
        let Some(opp) = opp_active else {
            return (md.power as f64) * 0.4 * move_acc_prob(md.acc_idx) * sleep_blocked_scale;
        };
        let (frac, is_immune) = effective_move_damage_to_opp(
            move_id,
            hp_type_override,
            own_mon,
            own_species,
            own_level,
            own_hp_frac,
            own_status,
            &obs.own().boosts,
            opp,
            &obs.opp().boosts,
            obs.opp().foresight,
            obs.opp().sub_active,
            obs.opp().reflect > 0,
            obs.opp().lightscreen > 0,
            obs.weather,
        );
        if is_immune {
            return -100.0;
        }

        let capped = frac.min(1.35);
        let mut score = capped * 95.0;
        if frac >= 1.0 && md.effect != MoveEffect::FalseSwipe {
            score += 25.0 + (md.priority as f64) * 6.0;
        } else if md.priority > 0 && opp.hp_num <= 25 {
            score += 12.0;
        }

        if own_status == Status::Frz && (md.flags & MF_DEFROST) != 0 {
            score += 80.0;
        }
        if own_status == Status::Slp && md.effect == MoveEffect::Snore {
            score += 45.0;
        }

        if md.effect == MoveEffect::SelfDestruct {
            if own_alive <= 1 {
                score = score * 0.25 - 45.0;
            } else if frac >= 0.95 && own_hp_frac < 0.55 {
                score *= 0.85;
            } else {
                score *= 0.45;
            }
        } else if md.effect == MoveEffect::HyperBeam && frac < 1.0 {
            score *= 0.78;
        } else if (md.flags & MF_RECOIL_QTR) != 0 && frac < 1.0 {
            score *= 0.88;
        }

        return score * sleep_blocked_scale;
    }

    // Status / utility moves
    match md.effect {
        MoveEffect::Rest => {
            if own_status == Status::Slp || own_hp_frac > 0.85 {
                -30.0
            } else if own_hp_frac < 0.45 {
                88.0 - own_hp_frac * 50.0
            } else if own_hp_frac < 0.65 && own_status != Status::None {
                62.0
            } else {
                10.0
            }
        }
        MoveEffect::HalfHeal | MoveEffect::WeatherHeal => {
            if own_hp_frac > 0.85 {
                -30.0
            } else if own_hp_frac < 0.55 {
                85.0 - own_hp_frac * 55.0
            } else {
                15.0
            }
        }
        MoveEffect::HealBell => {
            if own_statused_bench > 0 || own_status != Status::None {
                55.0
            } else {
                -25.0
            }
        }
        MoveEffect::PainSplit => {
            let opp_frac = opp_active
                .map(|o| {
                    let (c, m, _, _, _, _) = estimate_opp_stats(o);
                    c as f64 / m as f64
                })
                .unwrap_or(0.5);
            if opp_frac > own_hp_frac + 0.25 {
                55.0
            } else {
                -15.0
            }
        }
        MoveEffect::StatusMove => {
            let Some(opp) = opp_active else {
                return 25.0;
            };
            if opp.status != Status::None || obs.opp().sub_active || obs.opp().safeguard > 0 {
                return -55.0;
            }
            let opp_sp = SPECIES_TABLE[opp.species as usize];
            let status_code = md.effect_param;
            // Check basic Gen 2 type immunities for status moves
            if status_code == 5 || status_code == 6 {
                // Poison / Toxic
                if opp_sp.type1 == TYPE_POISON
                    || opp_sp.type2 == TYPE_POISON
                    || opp_sp.type1 == TYPE_STEEL
                    || opp_sp.type2 == TYPE_STEEL
                {
                    return -65.0;
                }
            } else if status_code == 2 && md.move_type == gen2_castle_engine::dex_data::TYPE_ELECTRIC {
                // Thunder Wave vs Ground
                if opp_sp.type1 == TYPE_GROUND || opp_sp.type2 == TYPE_GROUND {
                    return -65.0;
                }
            } else if status_code == 1 {
                // Burn vs Fire
                if opp_sp.type1 == TYPE_FIRE || opp_sp.type2 == TYPE_FIRE {
                    return -65.0;
                }
            } else if status_code == 3 {
                // Sleep Clause check
                if obs.opp().roster.iter().any(|m| !m.fainted && m.status == Status::Slp) {
                    return -65.0;
                }
                return 52.0 * move_acc_prob(md.acc_idx);
            }
            42.0 * move_acc_prob(md.acc_idx)
        }
        MoveEffect::Spikes => {
            if !obs.opp().spikes && obs.opp().alive_count() > 1 {
                42.0
            } else {
                -45.0
            }
        }
        MoveEffect::Reflect => {
            if obs.own().reflect == 0 {
                35.0
            } else {
                -45.0
            }
        }
        MoveEffect::LightScreen => {
            if obs.own().lightscreen == 0 {
                35.0
            } else {
                -45.0
            }
        }
        MoveEffect::LeechSeed => {
            if let Some(opp) = opp_active {
                let opp_sp = SPECIES_TABLE[opp.species as usize];
                if !obs.opp().leech_seed
                    && !obs.opp().sub_active
                    && opp_sp.type1 != TYPE_GRASS
                    && opp_sp.type2 != TYPE_GRASS
                {
                    return 40.0;
                }
            }
            -45.0
        }
        MoveEffect::Curse => {
            let own_sp = SPECIES_TABLE[own_species as usize];
            if own_sp.type1 == TYPE_GHOST || own_sp.type2 == TYPE_GHOST {
                if own_hp_frac > 0.60 && !obs.opp().curse {
                    35.0
                } else {
                    -30.0
                }
            } else if own_hp_frac > 0.55 && obs.own().boosts[0] < 3 {
                38.0
            } else {
                -15.0
            }
        }
        MoveEffect::BellyDrum => {
            if own_hp_frac > 0.65 && obs.own().boosts[0] <= 0 {
                45.0
            } else {
                -45.0
            }
        }
        MoveEffect::BoostSelf => {
            if own_hp_frac > 0.55 && obs.own().boosts[0] < 3 && obs.own().boosts[2] < 3 {
                34.0
            } else {
                -15.0
            }
        }
        MoveEffect::Substitute => {
            if !obs.own().sub_active && own_hp_frac > 0.45 {
                32.0
            } else {
                -45.0
            }
        }
        MoveEffect::Protect | MoveEffect::Endure => {
            if obs.own().stall_counter > 0 {
                -40.0
            } else {
                5.0
            }
        }
        MoveEffect::Splash => -90.0,
        _ => 12.0,
    }
}

fn static_mon_vs_opp_obs_matchup(
    mon: &MonStatic,
    opp: &MonObs,
    weather: Weather,
    opp_foresight: bool,
) -> f64 {
    let mut best_off = 0.0f64;
    let zero_boosts = [0i8; 7];
    for &mid in &mon.moves {
        if mid == MOVE_NONE {
            continue;
        }
        let md = MOVE_TABLE[mid as usize];
        if md.category == 0 || md.effect == MoveEffect::SelfDestruct {
            continue;
        }
        let (frac, is_immune) = effective_move_damage_to_opp(
            mid,
            (mid == MOVE_HIDDENPOWER).then(|| mon.hp_type()),
            Some(*mon),
            mon.species,
            mon.level(),
            1.0,
            Status::None,
            &zero_boosts,
            opp,
            &zero_boosts,
            opp_foresight,
            false,
            false,
            false,
            weather,
        );
        if !is_immune && frac > best_off {
            best_off = frac;
        }
    }

    // Defensive typing penalty against opponent's STAB types + revealed damaging moves
    let own_sp = SPECIES_TABLE[mon.species as usize];
    let opp_sp = SPECIES_TABLE[opp.species as usize];
    let mut worst_def = 0i8;
    for opp_t in [opp_sp.type1, opp_sp.type2] {
        if opp_t == TYPE_NONE {
            continue;
        }
        let (m, imm) = type_effectiveness(opp_t, own_sp.type1, own_sp.type2, false);
        let eff = if imm { -3 } else { m };
        if eff > worst_def {
            worst_def = eff;
        }
    }
    for i in 0..(opp.n_revealed_moves as usize).min(4) {
        let mid = opp.revealed_moves[i];
        if mid == MOVE_NONE {
            continue;
        }
        let md = MOVE_TABLE[mid as usize];
        if md.category != 0 && md.power > 0 && md.effect != MoveEffect::HiddenPower {
            let (m, imm) = type_effectiveness(md.move_type, own_sp.type1, own_sp.type2, false);
            let eff = if imm { -3 } else { m };
            if eff > worst_def {
                worst_def = eff;
            }
        }
    }

    best_off.min(1.2) - (worst_def as f64) * 0.35
}

fn score_switch_action(
    target: Option<LivePartySlot>,
    active: Option<LivePartySlot>,
    opp_active: Option<&MonObs>,
    obs: &Observer,
    is_forced: bool,
) -> f64 {
    let Some(t) = target else {
        return if is_forced { 0.0 } else { -50.0 };
    };

    // Account for Gen 2 Spikes entry damage (`max_hp / 8`, grounded targets only).
    let t_sp = SPECIES_TABLE[t.species as usize];
    let grounded = t_sp.type1 != TYPE_FLYING && t_sp.type2 != TYPE_FLYING;
    let spikes_dmg = if obs.own().spikes && grounded {
        (t.max_hp / 8).max(1)
    } else {
        0
    };
    if spikes_dmg >= t.cur_hp {
        // Switching directly into lethal Spikes faints the target immediately before acting.
        return -250.0;
    }

    let eff_hp = t.cur_hp.saturating_sub(spikes_dmg);
    let hp_frac = eff_hp as f64 / t.max_hp.max(1) as f64;
    let status_pen = match t.status {
        Status::Frz => -35.0,
        Status::Slp => -20.0,
        Status::Par | Status::Brn | Status::Tox => -8.0,
        Status::Psn => -4.0,
        _ => 0.0,
    };

    let mut score = hp_frac * 35.0 + status_pen;
    if let (Some(mon), Some(opp)) = (t.mon, opp_active) {
        let target_mu = static_mon_vs_opp_obs_matchup(&mon, opp, obs.weather, obs.opp().foresight);
        score += target_mu * 45.0;

        if !is_forced {
            // Bonus when switching away from an active mon that has a terrible matchup
            if let Some(act_mon) = active.and_then(|a| a.mon) {
                let act_mu = static_mon_vs_opp_obs_matchup(
                    &act_mon,
                    opp,
                    obs.weather,
                    obs.opp().foresight,
                );
                score += (target_mu - act_mu) * 20.0;
            }
        }
    }
    score
}
