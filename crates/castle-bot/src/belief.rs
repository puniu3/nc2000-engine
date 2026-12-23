//! Soft Belief Engine (`S2a`: `AGENTS.md` P2, `ARCHITECTURE.md §2 & §3.2`) for `gen2-castle`.
//!
//! Strictly separated from the 100%-sound deductive `Observer` (`observer.rs`):
//! - **3-Tier Monotonic Prior (`BeliefPool`)**:
//!   1. Tier 1: Complete authentic 6-mon human teams (`belief-pool-v3`), canonically sorted &
//!      deduplicated for `0-ULP` order/irrelevant-shell invariance.
//!   2. Tier 2: Strictly observed partial human evidence (`observed-meta-v1`: `verified_sets`,
//!      `observed_cooccurrences`, `observed_teams`) + per-species empirical set library.
//!   3. Tier 3: Structured per-species fallback (carry marginals + conditional move co-occurrence +
//!      legal Gen 2 DV/stat synthesis) guaranteeing `legal_support` is never empty (`0` starvation).
//! - **Soft Hit-Time Likelihoods**:
//!   - Exact `39`-roll Gen 2 Castle damage likelihood (`step::castle_damage_base` + `apply_castle_roll`)
//!     over `obs.damage_events` (including dynamic `Hidden Power` type/power & special stages).
//!   - Soft speed/stat EV-creep clamping into `[lb, ub]` (never hard-pruning on exact `spe`).
//! - **Tempered Pick Posterior `P(B | L_obs)`**:
//!   - Over `opp.legal_pick_mask` (at most `20` 3-of-6 subsets; `<= 4` once 2 mons are revealed),
//!     with optional tempered Preview-LP Boltzmann scoring (`T >= 1.8`, `floor >= 0.20`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use gen2_castle_engine::dex_data::{
    hidden_power_type_from_name, is_excluded_move, item_from_name, move_from_name,
    species_from_name, type_is_physical, ItemKind, MoveEffect, ITEM_BERSERKGENE, ITEM_BERRY,
    ITEM_BERRYJUICE, ITEM_BRIGHTPOWDER, ITEM_BURNTBERRY, ITEM_FOCUSBAND, ITEM_GOLDBERRY,
    ITEM_ICEBERRY, ITEM_KINGSROCK, ITEM_LEFTOVERS, ITEM_LIGHTBALL, ITEM_METALPOWDER,
    ITEM_MINTBERRY, ITEM_MIRACLEBERRY, ITEM_MYSTERYBERRY, ITEM_NONE, ITEM_PRZCUREBERRY,
    ITEM_PSNCUREBERRY, ITEM_QUICKCLAW, ITEM_TABLE, ITEM_THICKCLUB, MF_MULTIHIT_2,
    MF_MULTIHIT_2_5, MF_STOMP_2X, MOVE_BATONPASS, MOVE_BELLYDRUM, MOVE_CURSE, MOVE_DESTINYBOND,
    MOVE_EXPLOSION, MOVE_HIDDENPOWER, MOVE_MEANLOOK, MOVE_NONE, MOVE_PERISHSONG, MOVE_REST,
    MOVE_ROAR, MOVE_SELFDESTRUCT, MOVE_SPIDERWEB, MOVE_STRUGGLE, MOVE_TABLE, MOVE_WHIRLWIND,
    SPECIES_OBS_META, SPECIES_TABLE, STAT_ITEM_LIGHT_BALL, STAT_ITEM_METAL_POWDER,
    STAT_ITEM_THICK_CLUB, TYPE_DARK, TYPE_FIGHTING, TYPE_NORMAL,
};
use gen2_castle_engine::step::{
    apply_boost_stage, apply_castle_roll, castle_damage_base, type_effectiveness,
};
use gen2_castle_engine::MonStatic;
use serde_json::Value;

use crate::observer::{
    atk_dv_range_for_gender, calc_hp_stat, calc_other_stat, EffKind, MonObs, ObsDamageEvent,
    ObservedTurnAction, Observer, SUBSETS_6_3,
};

// =========================================================================
// Discontinuous Binary Threat Mask (`WorldBuilder` stratification)
// =========================================================================

pub mod threat_bit {
    pub const BOOM: u32 = 1 << 0;
    pub const SETUP: u32 = 1 << 1;
    pub const HEAL: u32 = 1 << 2;
    pub const TRAP_PERISH_DBOND: u32 = 1 << 3;
    pub const SLEEP: u32 = 1 << 4;
    pub const BP_PHAZE: u32 = 1 << 5;
    pub const HIDDEN_POWER: u32 = 1 << 6;
    pub const QUICK_CLAW: u32 = 1 << 7;
    pub const RNG_DEF_ITEM: u32 = 1 << 8; // Focus Band / BrightPowder / King's Rock
    pub const STATUS_BERRY: u32 = 1 << 9; // Mint / Miracle / Cure berries
    pub const HEAL_BERRY: u32 = 1 << 10; // Gold Berry / Berry Juice / Berry
    pub const LEFTOVERS: u32 = 1 << 11;
    pub const DMG_BOOST: u32 = 1 << 12; // Thick Club / Light Ball / TypeBoost / Berserk Gene
    pub const FAST_SPE: u32 = 1 << 13; // Outspeeds own active mon (when known)
}

/// Classify a `MonStatic` into discontinuous tactical threat flags for VGC-style stratification.
pub fn classify_threats(m: &MonStatic, own_active_spe: Option<u16>) -> u32 {
    let mut mask = 0u32;
    for &mv in &m.moves {
        if mv == MOVE_NONE {
            continue;
        }
        let md = MOVE_TABLE[mv as usize];
        if mv == MOVE_EXPLOSION || mv == MOVE_SELFDESTRUCT {
            mask |= threat_bit::BOOM;
        }
        if mv == MOVE_CURSE
            || mv == MOVE_BELLYDRUM
            || matches!(
                md.effect,
                MoveEffect::BoostSelf | MoveEffect::BellyDrum | MoveEffect::Curse
            )
        {
            mask |= threat_bit::SETUP;
        }
        if mv == MOVE_REST
            || matches!(
                md.effect,
                MoveEffect::Rest | MoveEffect::HalfHeal | MoveEffect::WeatherHeal
            )
        {
            mask |= threat_bit::HEAL;
        }
        if mv == MOVE_PERISHSONG
            || mv == MOVE_DESTINYBOND
            || mv == MOVE_MEANLOOK
            || mv == MOVE_SPIDERWEB
        {
            mask |= threat_bit::TRAP_PERISH_DBOND;
        }
        if md.effect == MoveEffect::StatusMove
            && md.effect_param == gen2_castle_engine::Status::Slp as u8
        {
            mask |= threat_bit::SLEEP;
        }
        if mv == MOVE_BATONPASS || mv == MOVE_ROAR || mv == MOVE_WHIRLWIND {
            mask |= threat_bit::BP_PHAZE;
        }
        if mv == MOVE_HIDDENPOWER {
            mask |= threat_bit::HIDDEN_POWER;
        }
    }
    match ITEM_TABLE[m.item as usize].kind {
        ItemKind::QuickClaw => mask |= threat_bit::QUICK_CLAW,
        ItemKind::FocusBand | ItemKind::BrightPowder | ItemKind::KingsRock => {
            mask |= threat_bit::RNG_DEF_ITEM;
        }
        ItemKind::MiracleBerry
        | ItemKind::MintBerry
        | ItemKind::PrzCureBerry
        | ItemKind::PsnCureBerry
        | ItemKind::BurntBerry
        | ItemKind::IceBerry => mask |= threat_bit::STATUS_BERRY,
        ItemKind::GoldBerry | ItemKind::BerryJuice | ItemKind::Berry => {
            mask |= threat_bit::HEAL_BERRY;
        }
        ItemKind::Leftovers => mask |= threat_bit::LEFTOVERS,
        ItemKind::ThickClub | ItemKind::LightBall | ItemKind::TypeBoost | ItemKind::BerserkGene => {
            mask |= threat_bit::DMG_BOOST;
        }
        _ => {}
    }
    if let Some(ospe) = own_active_spe {
        if m.stat(4) as u16 >= ospe {
            mask |= threat_bit::FAST_SPE;
        }
    }
    mask
}

// =========================================================================
// Gen 2 DV / Stat Helpers & Canonical Ordering (`0-ULP` invariance)
// =========================================================================

/// Exact simplex projection enforcing `w_i >= floor` and `sum(w) == 1.0` for all `i`.
/// Automatically clamps `floor <= 1.0 / n` so feasibility is guaranteed.
pub(crate) fn apply_simplex_floor(ws: &mut [f64], floor: f64) {
    let n = ws.len();
    if n == 0 {
        return;
    }
    let f = floor.clamp(0.0, 1.0 / (n as f64));
    let sum: f64 = ws.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let u = 1.0 / (n as f64);
        for w in ws.iter_mut() {
            *w = u;
        }
        return;
    }
    for w in ws.iter_mut() {
        *w /= sum;
    }
    if f <= 0.0 {
        return;
    }
    let mut fixed = vec![false; n];
    loop {
        let mut n_fixed = 0usize;
        let mut free_sum = 0.0f64;
        for i in 0..n {
            if fixed[i] {
                n_fixed += 1;
            } else {
                free_sum += ws[i];
            }
        }
        let rem_mass = (1.0 - (n_fixed as f64) * f).max(0.0);
        if n_fixed == n || free_sum <= 0.0 {
            let fill = if n > n_fixed {
                rem_mass / ((n - n_fixed) as f64)
            } else {
                f
            };
            for i in 0..n {
                ws[i] = if fixed[i] { f } else { fill.max(f) };
            }
            break;
        }
        let scale = rem_mass / free_sum;
        let mut newly_fixed = false;
        for i in 0..n {
            if !fixed[i] && ws[i] * scale < f - 1e-15 {
                fixed[i] = true;
                ws[i] = f;
                newly_fixed = true;
            }
        }
        if !newly_fixed {
            for i in 0..n {
                if fixed[i] {
                    ws[i] = f;
                } else {
                    ws[i] *= scale;
                }
            }
            break;
        }
    }
}

/// Castle `51..=55` level-gated move legality (`castle-validation.json` `moveMinLevel`).
pub fn is_move_level_legal(species: u8, level: u8, move_id: u8) -> bool {
    if move_id == MOVE_NONE {
        return true;
    }
    let sp_key = gen2_castle_engine::dex_data::SPECIES_KEYS
        .get(species as usize)
        .copied()
        .unwrap_or("");
    let mv_key = gen2_castle_engine::dex_data::MOVE_KEYS
        .get(move_id as usize)
        .copied()
        .unwrap_or("");
    let min_lv = match (sp_key, mv_key) {
        ("espeon", "morningsun") => 52,
        ("hitmonlee", "reversal") => 51,
        ("moltres", "leer") => 51,
        ("raikou", "reflect") => 51,
        ("suicune", "mist") => 51,
        ("umbreon", "moonlight") => 52,
        ("vaporeon", "hydropump") => 52,
        _ => 1,
    };
    level >= min_lv
}

/// Exact Gen 2 Castle coupled-DV stat bounds `([lb; 5], [ub; 5], max_hp_power)` over all
/// `(atk_dv, def_dv, spe_dv, spc_dv)` legal for `(species, gender, hp_dv_mask, hp_type_opt)`
/// with Castle effort levels `0..=63`. Runs in `<= 16` iterations (`O(1)`).
pub fn coupled_dv_bounds(
    species: u8,
    level: u8,
    gender: u8,
    hp_dv_mask: u16,
    hp_type_opt: Option<u8>,
) -> ([u16; 5], [u16; 5], u8) {
    let sp = SPECIES_TABLE[species as usize];
    let meta = SPECIES_OBS_META[species as usize];
    let (atk_lo, atk_hi) = atk_dv_range_for_gender(species, gender);
    let eff_mask = if hp_dv_mask == 0 { u16::MAX } else { hp_dv_mask };
    let req_idx = hp_type_opt
        .filter(|&t| (TYPE_FIGHTING..=TYPE_DARK).contains(&t))
        .map(|t| t - TYPE_FIGHTING);

    let mut dv_min = [15u8; 4]; // [atk, def, spe, spc]
    let mut dv_max = [0u8; 4];
    let mut max_bp = 31u8;
    let mut found = false;

    for hdv in 0..16u8 {
        if (eff_mask & (1u16 << hdv)) == 0 {
            continue;
        }
        let a_lsb = (hdv >> 3) & 1;
        let d_lsb = (hdv >> 2) & 1;
        let spe_lsb = (hdv >> 1) & 1;
        let spc_lsb = hdv & 1;

        let (a_lo, a_hi, d_lo, d_hi) = if let Some(idx) = req_idx {
            let a_m4 = (idx >> 2) & 3;
            let d_m4 = idx & 3;
            if (a_m4 & 1) != a_lsb || (d_m4 & 1) != d_lsb {
                continue;
            }
            // Smallest/largest `a in atk_lo..=atk_hi` with `(a & 3) == a_m4`
            let mut lo = None;
            let mut hi = None;
            for k in 0..4u8 {
                let a = (k << 2) | a_m4;
                if a >= atk_lo && a <= atk_hi {
                    if lo.is_none() {
                        lo = Some(a);
                    }
                    hi = Some(a);
                }
            }
            let (Some(al), Some(ah)) = (lo, hi) else {
                continue;
            };
            (al, ah, d_m4, 12 | d_m4)
        } else {
            let al = if (atk_lo & 1) == a_lsb {
                atk_lo
            } else {
                atk_lo.saturating_add(1)
            };
            let ah = if (atk_hi & 1) == a_lsb {
                atk_hi
            } else {
                atk_hi.saturating_sub(1)
            };
            if al > ah || ah > atk_hi {
                continue;
            }
            (al, ah, d_lsb, 14 | d_lsb)
        };

        let spe_lo = spe_lsb;
        let spe_hi = 14 | spe_lsb;
        let spc_lo = spc_lsb;
        let spc_hi = 14 | spc_lsb;

        found = true;
        dv_min[0] = dv_min[0].min(a_lo);
        dv_max[0] = dv_max[0].max(a_hi);
        dv_min[1] = dv_min[1].min(d_lo);
        dv_max[1] = dv_max[1].max(d_hi);
        dv_min[2] = dv_min[2].min(spe_lo);
        dv_max[2] = dv_max[2].max(spe_hi);
        dv_min[3] = dv_min[3].min(spc_lo);
        dv_max[3] = dv_max[3].max(spc_hi);
        let (_, bp) = gen2_hp_from_dvs(a_hi, d_hi, spe_hi, spc_hi);
        if bp > max_bp {
            max_bp = bp;
        }
    }
    if !found {
        dv_min = [atk_lo, 0, 0, 0];
        dv_max = [atk_hi, 15, 15, 15];
        max_bp = 70;
    }
    let lb = [
        calc_other_stat(sp.base_atk, level, dv_min[0], 0),
        calc_other_stat(sp.base_def, level, dv_min[1], 0),
        calc_other_stat(meta.base_spa, level, dv_min[3], 0),
        calc_other_stat(meta.base_spd, level, dv_min[3], 0),
        calc_other_stat(sp.base_spe, level, dv_min[2], 0),
    ];
    let ub = [
        calc_other_stat(sp.base_atk, level, dv_max[0], 63),
        calc_other_stat(sp.base_def, level, dv_max[1], 63),
        calc_other_stat(meta.base_spa, level, dv_max[3], 63),
        calc_other_stat(meta.base_spd, level, dv_max[3], 63),
        calc_other_stat(sp.base_spe, level, dv_max[2], 63),
    ];
    (lb, ub, max_bp)
}

/// Canonical sort key for a `MonStatic` (independent of JSON ordering).
#[inline]
pub fn mon_canonical_key(m: &MonStatic) -> (u8, u8, u8, u8, [u8; 4], u64, u8, u8) {
    (
        m.species,
        m.level(),
        m.gender(),
        m.item,
        canonicalize_moves(m.moves),
        m.stats_meta,
        m.hp_power,
        m.happiness,
    )
}

/// Sort non-zero moves ascending and pack `MOVE_NONE` to the tail (deduplicating).
pub fn canonicalize_moves(mut moves: [u8; 4]) -> [u8; 4] {
    let mut vals = [0u8; 4];
    let mut n = 0usize;
    for mv in moves {
        if mv != MOVE_NONE && mv != MOVE_STRUGGLE && !vals[..n].contains(&mv) {
            vals[n] = mv;
            n += 1;
        }
    }
    vals[..n].sort_unstable();
    moves = [MOVE_NONE; 4];
    moves[..n].copy_from_slice(&vals[..n]);
    moves
}

/// Compute Gen 2 Hidden Power `(hp_type, hp_power)` from `(atk_dv, def_dv, spe_dv, spc_dv)`.
#[inline]
pub const fn gen2_hp_from_dvs(atk_dv: u8, def_dv: u8, spe_dv: u8, spc_dv: u8) -> (u8, u8) {
    let idx = ((atk_dv & 3) << 2) | (def_dv & 3);
    let hp_type = TYPE_FIGHTING + idx;
    let hi = ((atk_dv & 8) >> 0)
        | ((def_dv & 8) >> 1)
        | ((spe_dv & 8) >> 2)
        | ((spc_dv & 8) >> 3);
    let hp_power = (((hi as u16 * 5) + (spc_dv & 3) as u16) >> 1) as u8 + 31;
    (hp_type, hp_power)
}

/// Compute Gen 2 `HP_DV` from `(atk_dv, def_dv, spe_dv, spc_dv)`.
#[inline]
pub const fn gen2_hp_dv(atk_dv: u8, def_dv: u8, spe_dv: u8, spc_dv: u8) -> u8 {
    ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1)
}

/// Synthesize optimal legal Gen 2 DVs `(atk_dv, def_dv, spe_dv, spc_dv)` consistent with
/// `(species, gender, hp_type_opt, hp_dv_mask)`.
pub fn best_legal_dvs(
    species: u8,
    gender: u8,
    hp_type_opt: Option<u8>,
    hp_dv_mask: u16,
) -> (u8, u8, u8, u8) {
    let (atk_lo, atk_hi) = atk_dv_range_for_gender(species, gender);
    let mut best = (atk_hi, 15u8, 15u8, 15u8);
    let mut best_score: i32 = -1;
    for a in (atk_lo..=atk_hi).rev() {
        for d in (0..=15u8).rev() {
            if let Some(req_t) = hp_type_opt {
                if req_t >= TYPE_FIGHTING && req_t <= TYPE_DARK {
                    let req_idx = req_t - TYPE_FIGHTING;
                    if (((a & 3) << 2) | (d & 3)) != req_idx {
                        continue;
                    }
                }
            }
            for spe in (12..=15u8).rev() {
                for spc in (12..=15u8).rev() {
                    let hdv = gen2_hp_dv(a, d, spe, spc);
                    if hp_dv_mask != 0 && (hp_dv_mask & (1u16 << hdv)) == 0 {
                        continue;
                    }
                    let (_, bp) = gen2_hp_from_dvs(a, d, spe, spc);
                    let score = (bp as i32) * 100 + (spe as i32) * 10 + (a as i32) + (d as i32) + (spc as i32);
                    if score > best_score {
                        best_score = score;
                        best = (a, d, spe, spc);
                    }
                }
            }
        }
    }
    if best_score < 0 {
        // Broader fallback over all `spe, spc in 0..=15`
        for a in (atk_lo..=atk_hi).rev() {
            for d in (0..=15u8).rev() {
                if let Some(req_t) = hp_type_opt {
                    if req_t >= TYPE_FIGHTING && req_t <= TYPE_DARK {
                        let req_idx = req_t - TYPE_FIGHTING;
                        if (((a & 3) << 2) | (d & 3)) != req_idx {
                            continue;
                        }
                    }
                }
                for spe in (0..=15u8).rev() {
                    for spc in (0..=15u8).rev() {
                        let hdv = gen2_hp_dv(a, d, spe, spc);
                        if hp_dv_mask != 0 && (hp_dv_mask & (1u16 << hdv)) == 0 {
                            continue;
                        }
                        return (a, d, spe, spc);
                    }
                }
            }
        }
    }
    best
}

/// Build a canonical `MonStatic` from `(species, level, gender, item, moves, hp_type_opt, hp_dv_mask)`.
pub fn synthesize_mon_static(
    species: u8,
    level: u8,
    gender: u8,
    item: u8,
    moves: [u8; 4],
    hp_type_opt: Option<u8>,
    hp_dv_mask: u16,
    obs_maxhp: Option<u16>,
) -> MonStatic {
    let sp = SPECIES_TABLE[species as usize];
    let meta = SPECIES_OBS_META[species as usize];
    let g_eff = if meta.fixed_gender != 0 {
        if meta.fixed_gender == 3 { 0 } else { meta.fixed_gender }
    } else {
        gender
    };
    let (a_dv, d_dv, spe_dv, spc_dv) = best_legal_dvs(species, g_eff, hp_type_opt, hp_dv_mask);
    let hp_dv = gen2_hp_dv(a_dv, d_dv, spe_dv, spc_dv);
    let (hp_type, hp_power) = gen2_hp_from_dvs(a_dv, d_dv, spe_dv, spc_dv);
    let max_hp = obs_maxhp.unwrap_or_else(|| calc_hp_stat(sp.base_hp, level, hp_dv, 63));
    let stats = [
        calc_other_stat(sp.base_atk, level, a_dv, 63),
        calc_other_stat(sp.base_def, level, d_dv, 63),
        calc_other_stat(meta.base_spa, level, spc_dv, 63),
        calc_other_stat(meta.base_spd, level, spc_dv, 63),
        calc_other_stat(sp.base_spe, level, spe_dv, 63),
    ];
    MonStatic::new(
        species,
        level,
        max_hp,
        stats,
        canonicalize_moves(moves),
        item,
        g_eff,
        hp_type,
        hp_power,
        255,
    )
}

/// Parse one Showdown/NC2000 JSON set object into a canonical `MonStatic` (returns `None` if out of scope).
pub fn parse_json_mon_set(v: &Value) -> Option<MonStatic> {
    let sp_str = v.get("species").and_then(Value::as_str)?;
    let species = species_from_name(sp_str)?;
    let level = v.get("level").and_then(Value::as_u64).unwrap_or(50) as u8;
    if !(50..=55).contains(&level) {
        return None;
    }

    let mut moves = [MOVE_NONE; 4];
    let mut hp_type_from_move: Option<u8> = None;
    let move_arr = v.get("moves").and_then(Value::as_array)?;
    let mut mi = 0usize;
    for mv_v in move_arr {
        let Some(ms) = mv_v.as_str() else { continue };
        if is_excluded_move(ms) {
            return None;
        }
        let mv_id = move_from_name(ms)?;
        if mv_id == MOVE_HIDDENPOWER {
            if let Some(t) = hidden_power_type_from_name(ms) {
                hp_type_from_move = Some(t);
            }
        }
        if mi < 4 && !moves[..mi].contains(&mv_id) {
            moves[mi] = mv_id;
            mi += 1;
        }
    }
    if mi == 0 {
        return None;
    }

    let item = v
        .get("item")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .and_then(item_from_name)
        .unwrap_or(ITEM_NONE);

    let meta = SPECIES_OBS_META[species as usize];
    let gender_raw = match v.get("gender").and_then(Value::as_str).unwrap_or("") {
        "M" | "m" => 1u8,
        "F" | "f" => 2u8,
        _ => 0u8,
    };

    let iv_of = |k: &str| -> u8 {
        let iv = v
            .get("ivs")
            .and_then(|o| o.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(31) as u8;
        (iv / 2).min(15)
    };
    let ev_of = |k: &str| -> u8 {
        let ev = v
            .get("evs")
            .and_then(|o| o.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(255) as u16;
        ((ev / 4).min(63)) as u8
    };

    let mut atk_dv = iv_of("atk");
    let mut def_dv = iv_of("def");
    let spe_dv = iv_of("spe");
    let spc_dv = iv_of("spa");

    if let Some(req_t) = hp_type_from_move {
        if req_t >= TYPE_FIGHTING && req_t <= TYPE_DARK {
            let cur_idx = ((atk_dv & 3) << 2) | (def_dv & 3);
            let req_idx = req_t - TYPE_FIGHTING;
            if cur_idx != req_idx {
                atk_dv = (atk_dv & 12) | ((req_idx >> 2) & 3);
                def_dv = (def_dv & 12) | (req_idx & 3);
            }
        }
    }

    let gender = if meta.fixed_gender != 0 {
        if meta.fixed_gender == 3 { 0 } else { meta.fixed_gender }
    } else if gender_raw != 0 {
        gender_raw
    } else if atk_dv < meta.female_thresh_16 {
        2
    } else {
        1
    };

    let hp_dv = gen2_hp_dv(atk_dv, def_dv, spe_dv, spc_dv);
    let (hp_type, hp_power) = gen2_hp_from_dvs(atk_dv, def_dv, spe_dv, spc_dv);
    let sp = SPECIES_TABLE[species as usize];
    let max_hp = calc_hp_stat(sp.base_hp, level, hp_dv, ev_of("hp"));
    let stats = [
        calc_other_stat(sp.base_atk, level, atk_dv, ev_of("atk")),
        calc_other_stat(sp.base_def, level, def_dv, ev_of("def")),
        calc_other_stat(meta.base_spa, level, spc_dv, ev_of("spa")),
        calc_other_stat(meta.base_spd, level, spc_dv, ev_of("spd")),
        calc_other_stat(sp.base_spe, level, spe_dv, ev_of("spe")),
    ];
    let happiness = v.get("happiness").and_then(Value::as_u64).unwrap_or(255).min(255) as u8;

    Some(MonStatic::new(
        species,
        level,
        max_hp,
        stats,
        canonicalize_moves(moves),
        item,
        gender,
        hp_type,
        hp_power,
        happiness,
    ))
}

// =========================================================================
// 3-Tier Monotonic Prior (`BeliefPool`)
// =========================================================================

/// Complete 6-mon authentic team in Tier 1 (`belief-pool-v3`).
#[derive(Clone, Debug)]
pub struct PoolTeam {
    pub id: String,
    pub weight: f64,
    pub sets: [MonStatic; 6],
}

/// Strictly observed partial mon record from Tier 2 (`observed-meta-v1`).
#[derive(Clone, Debug)]
pub struct ObservedPartialMon {
    pub species: u8,
    pub level: u8,
    pub gender: u8,
    pub has_item: bool,
    pub moves: Vec<u8>,
    pub item: Option<u8>,
    pub hp_type_mask: u16,
    pub observed_maxhp: Option<u16>,
    pub weight: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SpeciesPrior {
    /// Canonical deduplicated complete sets `(MonStatic, weight)` sorted by `mon_canonical_key`.
    pub sets: Vec<(MonStatic, f64)>,
    /// Observed partial sets / co-occurrences from Tier 2.
    pub partials: Vec<ObservedPartialMon>,
    /// Sorted `(move_id, weight)` carry marginals.
    pub move_weights: Vec<(u8, f64)>,
    /// Pairwise `(min_mv, max_mv) -> weight` move co-occurrence table.
    pub move_cooccur: BTreeMap<(u8, u8), f64>,
    /// Sorted `(item_id, weight)` carry marginals.
    pub item_weights: Vec<(u8, f64)>,
    /// Prior weight over the 16 `Hidden Power` types (`TYPE_FIGHTING..=TYPE_DARK`).
    pub hp_type_weights: [f64; 16],
}

/// 3-Tier monotonic prior built exclusively from authentic human teams & observed meta.
#[derive(Clone, Debug)]
pub struct BeliefPool {
    /// Tier 1 complete 6-mon shells, canonically sorted & deduplicated (`0-ULP` order-invariant).
    pub tier1_teams: Vec<PoolTeam>,
    /// Per-species priors indexed by `species_id` (`0..256`).
    pub species: Vec<SpeciesPrior>,
}

impl BeliefPool {
    /// Empty pool (pure Tier-3 universal fallback).
    pub fn empty() -> Self {
        Self {
            tier1_teams: Vec::new(),
            species: vec![SpeciesPrior::default(); 256],
        }
    }

    /// Build a `BeliefPool` from explicit team lists and observed partial records
    /// (ideal for disjoint train/OOD splits in `belief_audit` and Belief Canary).
    pub fn from_components(
        bp3_teams: Vec<PoolTeam>,
        verified_sets: Vec<(MonStatic, f64)>,
        partials: Vec<ObservedPartialMon>,
    ) -> Self {
        // 1. Canonicalize & deduplicate Tier-1 teams (`0-ULP` order invariance — sort weights before summing!)
        let mut team_map: BTreeMap<
            [(u8, u8, u8, u8, [u8; 4], u64, u8, u8); 6],
            (String, Vec<f64>, [MonStatic; 6]),
        > = BTreeMap::new();
        for mut t in bp3_teams {
            if !(t.weight.is_finite() && t.weight > 0.0) {
                t.weight = 1.0;
            }
            t.sets.sort_by_key(mon_canonical_key);
            let key = [
                mon_canonical_key(&t.sets[0]),
                mon_canonical_key(&t.sets[1]),
                mon_canonical_key(&t.sets[2]),
                mon_canonical_key(&t.sets[3]),
                mon_canonical_key(&t.sets[4]),
                mon_canonical_key(&t.sets[5]),
            ];
            team_map
                .entry(key)
                .and_modify(|e| {
                    e.1.push(t.weight);
                    if t.id < e.0 {
                        e.0 = t.id.clone();
                    }
                })
                .or_insert((t.id, vec![t.weight], t.sets));
        }
        let tier1_teams: Vec<PoolTeam> = team_map
            .into_values()
            .map(|(id, mut ws, sets)| {
                ws.sort_by(f64::total_cmp);
                let weight: f64 = ws.into_iter().sum();
                PoolTeam { id, weight, sets }
            })
            .collect();

        // 2. Accumulate per-species sets, carry marginals, co-occurrence, items, HP types
        let mut sp_sets: Vec<BTreeMap<(u8, u8, u8, u8, [u8; 4], u64, u8, u8), (MonStatic, f64)>> =
            vec![BTreeMap::new(); 256];
        let mut sp_mv: Vec<BTreeMap<u8, f64>> = vec![BTreeMap::new(); 256];
        let mut sp_co: Vec<BTreeMap<(u8, u8), f64>> = vec![BTreeMap::new(); 256];
        let mut sp_it: Vec<BTreeMap<u8, f64>> = vec![BTreeMap::new(); 256];
        let mut sp_hp: Vec<[f64; 16]> = vec![[0.0; 16]; 256];
        let mut sp_partials: Vec<Vec<ObservedPartialMon>> = vec![Vec::new(); 256];

        let mut add_complete_mon = |m: MonStatic, w: f64| {
            if m.species == 0 || !(w.is_finite() && w > 0.0) {
                return;
            }
            let s = m.species as usize;
            let key = mon_canonical_key(&m);
            sp_sets[s]
                .entry(key)
                .and_modify(|e| e.1 += w)
                .or_insert((m, w));
            let mut active_mvs = [0u8; 4];
            let mut nm = 0usize;
            for &mv in &m.moves {
                if mv != MOVE_NONE && mv != MOVE_STRUGGLE {
                    *sp_mv[s].entry(mv).or_insert(0.0) += w;
                    active_mvs[nm] = mv;
                    nm += 1;
                }
            }
            for i in 0..nm {
                for j in (i + 1)..nm {
                    let pair = if active_mvs[i] <= active_mvs[j] {
                        (active_mvs[i], active_mvs[j])
                    } else {
                        (active_mvs[j], active_mvs[i])
                    };
                    *sp_co[s].entry(pair).or_insert(0.0) += w;
                }
            }
            if m.item != ITEM_NONE {
                *sp_it[s].entry(m.item).or_insert(0.0) += w;
            }
            if m.moves.contains(&MOVE_HIDDENPOWER)
                && m.hp_type() >= TYPE_FIGHTING
                && m.hp_type() <= TYPE_DARK
            {
                sp_hp[s][(m.hp_type() - TYPE_FIGHTING) as usize] += w;
            }
        };

        for t in &tier1_teams {
            for &m in &t.sets {
                add_complete_mon(m, t.weight);
            }
        }
        for (m, w) in verified_sets {
            add_complete_mon(m, w);
        }
        for p in partials {
            if p.species == 0 || !(p.weight.is_finite() && p.weight > 0.0) {
                continue;
            }
            let s = p.species as usize;
            for &mv in &p.moves {
                if mv != MOVE_NONE && mv != MOVE_STRUGGLE {
                    *sp_mv[s].entry(mv).or_insert(0.0) += p.weight * 0.5;
                }
            }
            for i in 0..p.moves.len() {
                for j in (i + 1)..p.moves.len() {
                    let a = p.moves[i];
                    let b = p.moves[j];
                    if a != b && a != MOVE_NONE && b != MOVE_NONE {
                        let pair = if a <= b { (a, b) } else { (b, a) };
                        *sp_co[s].entry(pair).or_insert(0.0) += p.weight * 0.5;
                    }
                }
            }
            if let Some(it) = p.item {
                if it != ITEM_NONE {
                    *sp_it[s].entry(it).or_insert(0.0) += p.weight * 0.5;
                }
            }
            sp_partials[s].push(p);
        }

        let mut species = Vec::with_capacity(256);
        for s in 0..256 {
            let sets: Vec<(MonStatic, f64)> = sp_sets[s].values().copied().collect();
            let mut move_weights: Vec<(u8, f64)> = sp_mv[s].iter().map(|(&k, &v)| (k, v)).collect();
            move_weights.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut item_weights: Vec<(u8, f64)> = sp_it[s].iter().map(|(&k, &v)| (k, v)).collect();
            item_weights.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut ps = std::mem::take(&mut sp_partials[s]);
            ps.sort_by(|a, b| {
                a.level
                    .cmp(&b.level)
                    .then_with(|| a.gender.cmp(&b.gender))
                    .then_with(|| a.item.cmp(&b.item))
                    .then_with(|| a.moves.cmp(&b.moves))
            });
            species.push(SpeciesPrior {
                sets,
                partials: ps,
                move_weights,
                move_cooccur: std::mem::take(&mut sp_co[s]),
                item_weights,
                hp_type_weights: sp_hp[s],
            });
        }

        Self {
            tier1_teams,
            species,
        }
    }

    /// Parse authentic `belief-pool-v3/belief-pool.json` and optional `observed-meta-v1/observed-meta.json`.
    pub fn from_json_strs(
        bp3_json: Option<&str>,
        obs_meta_json: Option<&str>,
    ) -> Result<Self, String> {
        let mut bp3_teams = Vec::new();
        if let Some(raw) = bp3_json {
            bp3_teams = parse_pool_teams_json(raw)?;
        }
        let mut verified = Vec::new();
        let mut partials = Vec::new();
        if let Some(raw) = obs_meta_json {
            let (v, p) = parse_observed_meta_json(raw)?;
            verified = v;
            partials = p;
        }
        Ok(Self::from_components(bp3_teams, verified, partials))
    }

    /// Build a `BeliefPool` from explicit Tier-1 `bp3` teams augmented with the three
    /// embedded authentic prior sources (`supplemental.json`, `observed-meta.json`, `rentals.json`),
    /// matching legacy's legal prior support even in WASM / standalone CLI / held-out `bp3-ood` eval.
    pub fn with_embedded_priors(mut bp3_teams: Vec<PoolTeam>) -> Self {
        if let Ok(supp) = parse_pool_teams_json(EMBEDDED_SUPPLEMENTAL_JSON) {
            bp3_teams.extend(supp);
        }
        let (mut verified, partials) =
            parse_observed_meta_json(EMBEDDED_OBSERVED_META_JSON).unwrap_or_default();
        if let Ok(rental_sets) = parse_rentals_json(EMBEDDED_RENTALS_JSON) {
            verified.extend(rental_sets);
        }
        Self::from_components(bp3_teams, verified, partials)
    }

    /// Convenience loader from the standard `gens/gen2/engine/data` directory,
    /// loading `belief-pool-v3`, `observed-meta-v1`, `training-v3/rentals.json`,
    /// and `training-v3/supplemental.json` (falling back to embedded copies if absent).
    pub fn load_from_data_dir(data_dir: &Path) -> Result<Self, String> {
        let bp3_path = data_dir.join("belief-pool-v3/belief-pool.json");
        let om_path = data_dir.join("observed-meta-v1/observed-meta.json");
        let rent_path = data_dir.join("training-v3/rentals.json");
        let supp_path = data_dir.join("training-v3/supplemental.json");
        let bp3 = fs::read_to_string(&bp3_path)
            .map_err(|e| format!("read {}: {e}", bp3_path.display()))?;
        let mut teams = parse_pool_teams_json(&bp3)?;
        let supp_raw = if supp_path.is_file() {
            fs::read_to_string(&supp_path)
                .map_err(|e| format!("read {}: {e}", supp_path.display()))?
        } else {
            EMBEDDED_SUPPLEMENTAL_JSON.to_string()
        };
        teams.extend(parse_pool_teams_json(&supp_raw)?);
        let om_raw = if om_path.is_file() {
            fs::read_to_string(&om_path)
                .map_err(|e| format!("read {}: {e}", om_path.display()))?
        } else {
            EMBEDDED_OBSERVED_META_JSON.to_string()
        };
        let (mut verified, partials) = parse_observed_meta_json(&om_raw)?;
        let rent_raw = if rent_path.is_file() {
            fs::read_to_string(&rent_path)
                .map_err(|e| format!("read {}: {e}", rent_path.display()))?
        } else {
            EMBEDDED_RENTALS_JSON.to_string()
        };
        verified.extend(parse_rentals_json(&rent_raw)?);
        Ok(Self::from_components(teams, verified, partials))
    }
}

pub const EMBEDDED_OBSERVED_META_JSON: &str = include_str!("../data/observed-meta.json");
pub const EMBEDDED_RENTALS_JSON: &str = include_str!("../data/rentals.json");
pub const EMBEDDED_SUPPLEMENTAL_JSON: &str = include_str!("../data/supplemental.json");

/// Parse `training-v3/rentals.json` into per-species authentic rental sets (`Tier 2` enrichment).
/// Filters out other-ruleset entries (`専用`), non-6-mon drafts, Item Clause violations, and
/// out-of-scope sets (OHKO/excluded moves or levels outside `50..=55`).
pub fn parse_rentals_json(raw: &str) -> Result<Vec<(MonStatic, f64)>, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("parse rentals json: {e}"))?;
    let arr = v
        .get("teams")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing `teams` array in rentals json".to_string())?;
    let mut out = Vec::new();
    for item in arr {
        let arch = item.get("archetype").and_then(Value::as_str).unwrap_or("");
        if arch.contains("専用") {
            continue;
        }
        let Some(sets_arr) = item.get("sets").and_then(Value::as_array) else {
            continue;
        };
        if sets_arr.len() != 6 {
            continue;
        }
        let mut parsed = [MonStatic::default(); 6];
        let mut ok = true;
        for (k, sv) in sets_arr.iter().enumerate() {
            if let Some(m) = parse_json_mon_set(sv) {
                parsed[k] = m;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        // Reject Item Clause duplicates within a 6-mon rental team
        let mut ic_ok = true;
        for i in 0..6 {
            if parsed[i].item == ITEM_NONE {
                continue;
            }
            for j in (i + 1)..6 {
                if parsed[i].item == parsed[j].item {
                    ic_ok = false;
                    break;
                }
            }
            if !ic_ok {
                break;
            }
        }
        if !ic_ok {
            continue;
        }
        for m in parsed {
            out.push((m, 0.30));
        }
    }
    Ok(out)
}

/// Parse a `belief-pool-v3` or `team-pool-v5` JSON string into `Vec<PoolTeam>` (skipping out-of-scope teams).
pub fn parse_pool_teams_json(raw: &str) -> Result<Vec<PoolTeam>, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("parse pool json: {e}"))?;
    let arr = v
        .get("teams")
        .or_else(|| v.get("entries"))
        .and_then(Value::as_array)
        .ok_or_else(|| "missing `teams` array in pool json".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("team-{idx}"));
        let weight = item
            .get("weight")
            .or_else(|| item.get("drawWeight"))
            .and_then(Value::as_f64)
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(1.0);
        let Some(sets_arr) = item.get("sets").and_then(Value::as_array) else {
            continue;
        };
        if sets_arr.len() != 6 {
            continue;
        }
        let mut parsed = [MonStatic::default(); 6];
        let mut ok = true;
        for (k, sv) in sets_arr.iter().enumerate() {
            if let Some(m) = parse_json_mon_set(sv) {
                parsed[k] = m;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(PoolTeam {
                id,
                weight,
                sets: parsed,
            });
        }
    }
    Ok(out)
}

/// Parse `observed-meta-v1/observed-meta.json` into `(verified_sets, observed_partials)`.
pub fn parse_observed_meta_json(
    raw: &str,
) -> Result<(Vec<(MonStatic, f64)>, Vec<ObservedPartialMon>), String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("parse observed-meta: {e}"))?;
    let mut verified = Vec::new();
    let mut partials = Vec::new();

    if let Some(vs) = v.get("verified_sets").and_then(Value::as_array) {
        for rec in vs {
            let Some(sp) = rec.get("species").and_then(Value::as_str).and_then(species_from_name) else {
                continue;
            };
            let level = rec.get("level").and_then(Value::as_u64).unwrap_or(50) as u8;
            if !(50..=55).contains(&level) {
                continue;
            }
            let gender = match rec.get("gender").and_then(Value::as_str).unwrap_or("") {
                "M" | "m" => 1,
                "F" | "f" => 2,
                _ => 0,
            };
            let has_item = rec.get("has_item").and_then(Value::as_bool).unwrap_or(true);
            let item_opt = if !has_item {
                Some(ITEM_NONE)
            } else {
                rec.get("item")
                    .and_then(Value::as_str)
                    .and_then(item_from_name)
            };
            let Some(mvs_v) = rec.get("moves").and_then(Value::as_array) else {
                continue;
            };
            let mut moves = [MOVE_NONE; 4];
            let mut hp_type_from_move: Option<u8> = None;
            let mut ok = true;
            let mut nm = 0usize;
            for mv_v in mvs_v {
                let Some(ms) = mv_v.as_str() else { continue };
                if is_excluded_move(ms) {
                    ok = false;
                    break;
                }
                let Some(mid) = move_from_name(ms) else {
                    ok = false;
                    break;
                };
                if mid == MOVE_HIDDENPOWER {
                    if let Some(t) = hidden_power_type_from_name(ms) {
                        hp_type_from_move = Some(t);
                    }
                }
                if nm < 4 && !moves[..nm].contains(&mid) {
                    moves[nm] = mid;
                    nm += 1;
                }
            }
            if !ok || nm == 0 {
                continue;
            }
            let mut hp_type_mask =
                rec.get("hp_type_mask").and_then(Value::as_u64).unwrap_or(0xFFFF) as u16;
            if let Some(t) = hp_type_from_move {
                if (TYPE_FIGHTING..=TYPE_DARK).contains(&t) {
                    hp_type_mask &= 1u16 << (t - TYPE_FIGHTING);
                }
            }
            let obs_mh = rec.get("observed_maxhp").and_then(Value::as_u64).map(|x| x as u16);
            let sessions = rec.get("sessions").and_then(Value::as_u64).unwrap_or(1).max(1) as f64;
            let w = (0.35 * sessions.sqrt()).clamp(0.25, 2.0);
            if let Some(item) = item_opt {
                let hp_t = if moves.contains(&MOVE_HIDDENPOWER) {
                    hp_type_from_move.or_else(|| {
                        if hp_type_mask != 0 {
                            let first_bit = hp_type_mask.trailing_zeros() as u8;
                            if first_bit < 16 {
                                Some(TYPE_FIGHTING + first_bit)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };
                let mon = synthesize_mon_static(sp, level, gender, item, moves, hp_t, 0xFFFF, obs_mh);
                verified.push((mon, w));
            } else {
                // Unknown held item (`has_item == true, item == null`): keep all 4 verified moves
                // in `partials` so `compute_opponent_belief` pairs them dynamically with legal items
                // instead of falsely assigning `ITEM_NONE`!
                let mut mv_vec: Vec<u8> = moves[..nm].to_vec();
                mv_vec.sort_unstable();
                partials.push(ObservedPartialMon {
                    species: sp,
                    level,
                    gender,
                    has_item,
                    moves: mv_vec,
                    item: None,
                    hp_type_mask,
                    observed_maxhp: obs_mh,
                    weight: (0.45 * sessions.sqrt()).clamp(0.30, 2.0),
                });
            }
        }
    }

    if let Some(ot_arr) = v.get("observed_teams").and_then(Value::as_array) {
        for team in ot_arr {
            let sessions = team
                .get("sessions")
                .or_else(|| team.get("games"))
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1) as f64;
            let w = (0.20 * sessions.sqrt()).clamp(0.15, 1.0);
            let Some(mons) = team.get("mons").and_then(Value::as_array) else {
                continue;
            };
            for rec in mons {
                let Some(sp) = rec.get("species").and_then(Value::as_str).and_then(species_from_name) else {
                    continue;
                };
                let level = rec.get("level").and_then(Value::as_u64).unwrap_or(50) as u8;
                if !(50..=55).contains(&level) {
                    continue;
                }
                let gender = match rec.get("gender").and_then(Value::as_str).unwrap_or("") {
                    "M" | "m" => 1,
                    "F" | "f" => 2,
                    _ => 0,
                };
                let has_item = rec.get("has_item").and_then(Value::as_bool).unwrap_or(true);
                let item = if !has_item {
                    Some(ITEM_NONE)
                } else {
                    rec.get("item").and_then(Value::as_str).and_then(item_from_name)
                };
                let mut moves = Vec::new();
                let mut hp_type_from_move: Option<u8> = None;
                let mut ok = true;
                if let Some(mvs_v) = rec.get("revealed_moves").and_then(Value::as_array) {
                    for mv_v in mvs_v {
                        let Some(ms) = mv_v.as_str() else { continue };
                        if is_excluded_move(ms) {
                            ok = false;
                            break;
                        }
                        let Some(mid) = move_from_name(ms) else {
                            ok = false;
                            break;
                        };
                        if mid == MOVE_HIDDENPOWER {
                            if let Some(t) = hidden_power_type_from_name(ms) {
                                hp_type_from_move = Some(t);
                            }
                        }
                        if !moves.contains(&mid) && moves.len() < 4 {
                            moves.push(mid);
                        }
                    }
                }
                if !ok || (moves.is_empty() && item.is_none()) {
                    continue;
                }
                moves.sort_unstable();
                let mut hp_type_mask =
                    rec.get("hp_type_mask").and_then(Value::as_u64).unwrap_or(0xFFFF) as u16;
                if let Some(t) = hp_type_from_move {
                    if (TYPE_FIGHTING..=TYPE_DARK).contains(&t) {
                        hp_type_mask &= 1u16 << (t - TYPE_FIGHTING);
                    }
                }
                let observed_maxhp = rec.get("observed_maxhp").and_then(Value::as_u64).map(|x| x as u16);
                partials.push(ObservedPartialMon {
                    species: sp,
                    level,
                    gender,
                    has_item,
                    moves,
                    item,
                    hp_type_mask,
                    observed_maxhp,
                    weight: w,
                });
            }
        }
    }

    if let Some(cos) = v.get("observed_cooccurrences").and_then(Value::as_array) {
        for rec in cos {
            let Some(sp) = rec.get("species").and_then(Value::as_str).and_then(species_from_name) else {
                continue;
            };
            let level = rec.get("level").and_then(Value::as_u64).unwrap_or(50) as u8;
            if !(50..=55).contains(&level) {
                continue;
            }
            let gender = match rec.get("gender").and_then(Value::as_str).unwrap_or("") {
                "M" | "m" => 1,
                "F" | "f" => 2,
                _ => 0,
            };
            let has_item = rec.get("has_item").and_then(Value::as_bool).unwrap_or(true);
            let item = if !has_item {
                Some(ITEM_NONE)
            } else {
                rec.get("item").and_then(Value::as_str).and_then(item_from_name)
            };
            let mut moves = Vec::new();
            let mut hp_type_from_move: Option<u8> = None;
            let mut ok = true;
            if let Some(mvs_v) = rec.get("moves").and_then(Value::as_array) {
                for mv_v in mvs_v {
                    let Some(ms) = mv_v.as_str() else { continue };
                    if is_excluded_move(ms) {
                        ok = false;
                        break;
                    }
                    let Some(mid) = move_from_name(ms) else {
                        ok = false;
                        break;
                    };
                    if mid == MOVE_HIDDENPOWER {
                        if let Some(t) = hidden_power_type_from_name(ms) {
                            hp_type_from_move = Some(t);
                        }
                    }
                    if !moves.contains(&mid) {
                        moves.push(mid);
                    }
                }
            }
            if !ok || moves.is_empty() {
                continue;
            }
            moves.sort_unstable();
            let mut hp_type_mask =
                rec.get("hp_type_mask").and_then(Value::as_u64).unwrap_or(0xFFFF) as u16;
            if let Some(t) = hp_type_from_move {
                if (TYPE_FIGHTING..=TYPE_DARK).contains(&t) {
                    hp_type_mask &= 1u16 << (t - TYPE_FIGHTING);
                }
            }
            let observed_maxhp = rec.get("observed_maxhp").and_then(Value::as_u64).map(|x| x as u16);
            let sessions = rec.get("sessions").and_then(Value::as_u64).unwrap_or(1).max(1) as f64;
            partials.push(ObservedPartialMon {
                species: sp,
                level,
                gender,
                has_item,
                moves,
                item,
                hp_type_mask,
                observed_maxhp,
                weight: (0.25 * sessions.sqrt()).clamp(0.15, 1.5),
            });
        }
    }

    Ok((verified, partials))
}

// =========================================================================
// Hard Deductive Consistency Gate (`0` impossible particles)
// =========================================================================

/// True iff `item` can boost damage for at least one move on `cand` (or `Thick Club`/`Light Ball`).
pub fn is_dmg_boost_item_for_mon(cand: &MonStatic) -> bool {
    boosts_moves(cand.species, &cand.moves, hp_type_bit(Some(cand.hp_type())), cand.item)
}

fn hp_type_bit(ty: Option<u8>) -> u16 {
    ty.map_or(0, |t| 1 << (t - TYPE_FIGHTING))
}

fn matches_boost_evidence(obs: &MonObs, moves: &[u8; 4], hp_type: Option<u8>, item: u8) -> bool {
    !obs.proven_dmg_boost_item
        || obs.original_item.is_some()
        || boosts_moves(obs.species, moves, hp_type_bit(hp_type), item)
}

fn boosts_moves(species: u8, moves: &[u8; 4], hp_mask: u16, item: u8) -> bool {
    let sp = SPECIES_TABLE[species as usize];
    let data = ITEM_TABLE[item as usize];
    match data.kind {
        ItemKind::ThickClub => sp.stat_item_kind == STAT_ITEM_THICK_CLUB,
        ItemKind::LightBall => sp.stat_item_kind == STAT_ITEM_LIGHT_BALL,
        ItemKind::TypeBoost => moves.iter().any(|&mv| {
            let t = data.boost_type;
            if mv == MOVE_HIDDENPOWER {
                (TYPE_FIGHTING..=TYPE_DARK).contains(&t) && hp_mask & (1 << (t - TYPE_FIGHTING)) != 0
            } else {
                mv != MOVE_NONE && MOVE_TABLE[mv as usize].move_type == t
            }
        }),
        _ => false,
    }
}

/// Hard soundness check: returns `true` iff `cand` satisfies EVERY deductive invariant of `obs_mon`.
pub fn is_candidate_legal(cand: &MonStatic, obs_mon: &MonObs) -> bool {
    if cand.species != obs_mon.species || cand.level() != obs_mon.level {
        return false;
    }
    if obs_mon.gender != 0 && cand.gender() != obs_mon.gender {
        return false;
    }
    if let Some(mh) = obs_mon.observed_maxhp {
        if cand.max_hp() != mh {
            return false;
        }
    }
    // Stat bounds
    let s_atk = cand.stat(0) as u16;
    let s_def = cand.stat(1) as u16;
    let s_spa = cand.stat(2) as u16;
    let s_spd = cand.stat(3) as u16;
    let s_spe = cand.stat(4) as u16;
    if s_atk < obs_mon.atk_lb
        || s_atk > obs_mon.atk_ub
        || s_def < obs_mon.def_lb
        || s_def > obs_mon.def_ub
        || s_spa < obs_mon.spa_lb
        || s_spa > obs_mon.spa_ub
        || s_spd < obs_mon.spd_lb
        || s_spd > obs_mon.spd_ub
        || s_spe < obs_mon.spe_lb
        || s_spe > obs_mon.spe_ub
    {
        return false;
    }
    // Revealed moves, level-gated moves, & no duplicate non-zero moves
    for k in 0..obs_mon.n_revealed_moves as usize {
        let rm = obs_mon.revealed_moves[k];
        if rm != MOVE_NONE && !cand.moves.contains(&rm) {
            return false;
        }
    }
    for i in 0..4 {
        if cand.moves[i] == MOVE_NONE {
            continue;
        }
        if !obs_mon.has_revealed_move(cand.moves[i])
            && !is_move_level_legal(cand.species, cand.level(), cand.moves[i])
        {
            return false;
        }
        for j in (i + 1)..4 {
            if cand.moves[i] == cand.moves[j] {
                return false;
            }
        }
    }
    // Hidden Power DV/type mask & gender/hp_dv-coupled max HP power + coupled stat upper bounds
    let has_hp = cand.moves.contains(&MOVE_HIDDENPOWER);
    let hp_opt = if has_hp {
        let ht = cand.hp_type();
        if !(TYPE_FIGHTING..=TYPE_DARK).contains(&ht) {
            return false;
        }
        if (obs_mon.hp_type_mask & (1u16 << (ht - TYPE_FIGHTING))) == 0 {
            return false;
        }
        Some(ht)
    } else {
        None
    };
    let g_eff = if obs_mon.gender != 0 {
        obs_mon.gender
    } else {
        cand.gender()
    };
    let (_, dv_ub, max_hp_bp) = coupled_dv_bounds(
        cand.species,
        cand.level(),
        g_eff,
        obs_mon.hp_dv_mask,
        hp_opt,
    );
    if has_hp && cand.hp_power > max_hp_bp {
        return false;
    }
    if obs_mon.hp_dv_mask != 0xFFFF {
        let cur_stats = [s_atk, s_def, s_spa, s_spd, s_spe];
        for idx in 0..5 {
            if cur_stats[idx] > dv_ub[idx] {
                return false;
            }
        }
    }
    // Original item & exclusions
    match obs_mon.original_item {
        Some(Some(orig)) => {
            if cand.item != orig {
                return false;
            }
        }
        Some(None) => {
            if cand.item != ITEM_NONE {
                return false;
            }
        }
        None => {
            if !obs_mon.has_item {
                if cand.item != ITEM_NONE {
                    return false;
                }
            } else if cand.item == ITEM_NONE || obs_mon.is_item_excluded(cand.item) {
                return false;
            }
        }
    }
    if obs_mon.original_item.is_none()
        && obs_mon.proven_dmg_boost_item
        && !is_dmg_boost_item_for_mon(cand)
    {
        return false;
    }
    true
}

/// Adapt a candidate `MonStatic`'s level/gender/stats smoothly into `obs_mon`'s deductive envelope
/// (clamping EV/DV creep into `[lb, ub]` instead of hard-pruning), returning `(adapted, creep_ll)`.
fn adapt_stats_to_obs(raw: MonStatic, obs_mon: &MonObs) -> Option<(MonStatic, f64)> {
    if raw.species != obs_mon.species {
        return None;
    }
    // Must contain all revealed moves and obey Castle level-gated move rules
    for k in 0..obs_mon.n_revealed_moves as usize {
        let rm = obs_mon.revealed_moves[k];
        if rm != MOVE_NONE && !raw.moves.contains(&rm) {
            return None;
        }
    }
    for &mv in &raw.moves {
        if mv != MOVE_NONE
            && !obs_mon.has_revealed_move(mv)
            && !is_move_level_legal(obs_mon.species, obs_mon.level, mv)
        {
            return None;
        }
    }
    // Hidden Power type must be consistent with `hp_type_mask`
    if raw.moves.contains(&MOVE_HIDDENPOWER) {
        let ht = raw.hp_type();
        if !(TYPE_FIGHTING..=TYPE_DARK).contains(&ht)
            || (obs_mon.hp_type_mask & (1u16 << (ht - TYPE_FIGHTING))) == 0
        {
            return None;
        }
    }
    // Item must be consistent with `obs_mon`
    match obs_mon.original_item {
        Some(Some(orig)) if raw.item != orig => return None,
        Some(None) if raw.item != ITEM_NONE => return None,
        None => {
            if !obs_mon.has_item {
                if raw.item != ITEM_NONE {
                    return None;
                }
            } else if raw.item == ITEM_NONE || obs_mon.is_item_excluded(raw.item) {
                return None;
            }
        }
        _ => {}
    }
    if obs_mon.original_item.is_none()
        && obs_mon.proven_dmg_boost_item
        && !is_dmg_boost_item_for_mon(&raw)
    {
        return None;
    }

    let mut creep_ll = 0.0f64;
    let level_mismatch = raw.level() != obs_mon.level;
    let gender_eff = if obs_mon.gender != 0 {
        obs_mon.gender
    } else {
        raw.gender()
    };
    let gender_mismatch = raw.gender() != gender_eff;
    let has_hp = raw.moves.contains(&MOVE_HIDDENPOWER);
    let hp_opt = if has_hp { Some(raw.hp_type()) } else { None };
    let (dv_lb, dv_ub, max_hp_bp) = coupled_dv_bounds(
        raw.species,
        obs_mon.level,
        gender_eff,
        obs_mon.hp_dv_mask,
        hp_opt,
    );

    let (mut max_hp, mut stats, hp_type, mut hp_power) =
        if level_mismatch || gender_mismatch || (has_hp && raw.hp_power > max_hp_bp) {
            if level_mismatch {
                creep_ll -= 1.05; // mild prior discount for Lv50 <-> Lv55 reuse
            }
            let synth = synthesize_mon_static(
                raw.species,
                obs_mon.level,
                gender_eff,
                raw.item,
                raw.moves,
                hp_opt,
                obs_mon.hp_dv_mask,
                obs_mon.observed_maxhp,
            );
            (
                synth.max_hp(),
                [
                    synth.stat(0) as u16,
                    synth.stat(1) as u16,
                    synth.stat(2) as u16,
                    synth.stat(3) as u16,
                    synth.stat(4) as u16,
                ],
                synth.hp_type(),
                synth.hp_power,
            )
        } else {
            (
                raw.max_hp(),
                [
                    raw.stat(0) as u16,
                    raw.stat(1) as u16,
                    raw.stat(2) as u16,
                    raw.stat(3) as u16,
                    raw.stat(4) as u16,
                ],
                raw.hp_type(),
                raw.hp_power,
            )
        };
    if has_hp && hp_power > max_hp_bp {
        hp_power = max_hp_bp;
    }

    if let Some(mh) = obs_mon.observed_maxhp {
        let diff = max_hp.abs_diff(mh);
        if diff > 0 {
            creep_ll -= 0.08 * (diff.min(20) as f64);
        }
        max_hp = mh;
    }

    let bounds = [
        (obs_mon.atk_lb, obs_mon.atk_ub),
        (obs_mon.def_lb, obs_mon.def_ub),
        (obs_mon.spa_lb, obs_mon.spa_ub),
        (obs_mon.spd_lb, obs_mon.spd_ub),
        (obs_mon.spe_lb, obs_mon.spe_ub),
    ];
    for idx in 0..5 {
        let (mut lb, mut ub) = bounds[idx];
        if obs_mon.hp_dv_mask != 0xFFFF {
            let eff_lb = lb.max(dv_lb[idx]);
            let eff_ub = ub.min(dv_ub[idx]);
            if eff_lb <= eff_ub {
                lb = eff_lb;
                ub = eff_ub;
            }
        }
        if lb > ub {
            return None;
        }
        if stats[idx] < lb {
            let delta = lb - stats[idx];
            creep_ll -= 0.12 * (delta.min(16) as f64);
            stats[idx] = lb;
        } else if stats[idx] > ub {
            let delta = stats[idx] - ub;
            creep_ll -= 0.12 * (delta.min(16) as f64);
            stats[idx] = ub;
        }
    }

    let adapted = MonStatic::new(
        raw.species,
        obs_mon.level,
        max_hp,
        stats,
        canonicalize_moves(raw.moves),
        raw.item,
        gender_eff,
        hp_type,
        hp_power,
        raw.happiness,
    );
    if is_candidate_legal(&adapted, obs_mon) {
        Some((adapted, creep_ll))
    } else {
        None
    }
}

// =========================================================================
// Exact 39-Roll Hit-Time Soft Damage Likelihood (`step()` 0-ULP parity)
// =========================================================================

fn eff_kind_from_mod(type_mod: i8, is_immune: bool) -> EffKind {
    if is_immune {
        EffKind::Immune
    } else if type_mod > 0 {
        EffKind::SuperEffective
    } else if type_mod < 0 {
        EffKind::Resisted
    } else {
        EffKind::Neutral
    }
}

/// Score one `ObsDamageEvent` under the exact Castle `39`-roll (`217..=255`) damage pipeline.
/// Returns `0.0` (neutral) for variable/non-standard damage moves so we never mis-score them.
pub fn damage_event_log_lik(
    ev: &ObsDamageEvent,
    att_spec: &MonStatic,
    def_spec: &MonStatic,
    att_item_id: u8,
    def_item_id: u8,
) -> f64 {
    if !ev.exact_hp || ev.dmg_lo == 0 {
        return 0.0;
    }
    let mdata = MOVE_TABLE[ev.move_id as usize];
    // Skip status & non-standard / multi-hit / variable-BP formulas
    if mdata.category == 0
        || matches!(
            mdata.effect,
            MoveEffect::FixedDmg
                | MoveEffect::LevelDmg
                | MoveEffect::SuperFang
                | MoveEffect::Psywave
                | MoveEffect::Counter
                | MoveEffect::MirrorCoat
                | MoveEffect::ReversalFlail
                | MoveEffect::Magnitude
                | MoveEffect::Present
                | MoveEffect::BeatUp
                | MoveEffect::Rollout
                | MoveEffect::PainSplit
                | MoveEffect::FalseSwipe
        )
    {
        return 0.0;
    }
    if (mdata.flags & (MF_MULTIHIT_2 | MF_MULTIHIT_2_5)) != 0 {
        return 0.0;
    }

    let is_struggle = ev.move_id == MOVE_STRUGGLE;
    let (mv_type, bp) = if is_struggle {
        // Castle #42: Struggle is 50 BP Physical Normal (Normal STAB + Pink/Polkadot Bow), neutral hits!
        (TYPE_NORMAL, 50)
    } else if ev.move_id == MOVE_HIDDENPOWER {
        (att_spec.hp_type(), att_spec.hp_power as i32)
    } else if matches!(mdata.effect, MoveEffect::Return | MoveEffect::Frustration) {
        // Castle fixes Return & Frustration at 102 BP regardless of happiness (`step.rs`).
        (mdata.move_type, 102)
    } else if mdata.effect == MoveEffect::Pursuit {
        (mdata.move_type, if ev.pursuit_doubled { 80 } else { 40 })
    } else {
        (mdata.move_type, mdata.power as i32)
    };
    if bp <= 0 {
        return 0.0;
    }

    let att_sp = SPECIES_TABLE[att_spec.species as usize];
    let def_sp = SPECIES_TABLE[def_spec.species as usize];
    let (type_mod, is_immune) = if is_struggle {
        (0i8, false)
    } else {
        type_effectiveness(mv_type, def_sp.type1, def_sp.type2, ev.foresight)
    };
    if !is_struggle && eff_kind_from_mod(type_mod, is_immune) != ev.eff {
        return -9.0; // effectiveness contradicts this Hidden Power type
    }
    if is_immune {
        return 0.0;
    }

    let is_phys = type_is_physical(mv_type);
    let (att_stage, def_stage, screen_up) = if ev.move_id == MOVE_HIDDENPOWER {
        if is_phys {
            (ev.att_stage, ev.def_stage, ev.screen_up)
        } else {
            (ev.att_stage_spec, ev.def_stage_spec, ev.lightscreen_up)
        }
    } else {
        (ev.att_stage, ev.def_stage, ev.screen_up)
    };

    let ignore_boosts = ev.crit && def_stage >= att_stage;
    let raw_atk = if is_phys { att_spec.stat(0) } else { att_spec.stat(2) };
    let raw_def = if is_phys { def_spec.stat(1) } else { def_spec.stat(3) };

    let mut atk = apply_boost_stage(raw_atk, if ignore_boosts { 0 } else { att_stage });
    let att_ik = ITEM_TABLE[att_item_id as usize].kind;
    if (att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB && att_ik == ItemKind::ThickClub && is_phys)
        || (att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL && att_ik == ItemKind::LightBall && !is_phys)
    {
        atk <<= 1;
    }
    atk = atk.clamp(1, 999);
    if is_phys && ev.att_burned && !ignore_boosts {
        atk = (atk >> 1).max(1);
    }

    let mut def = apply_boost_stage(raw_def, if ignore_boosts { 0 } else { def_stage });
    let def_ik = ITEM_TABLE[def_item_id as usize].kind;
    if def_sp.stat_item_kind == STAT_ITEM_METAL_POWDER && def_ik == ItemKind::MetalPowder {
        def += def >> 1;
    }
    if screen_up && !ignore_boosts {
        def <<= 1;
    }
    def = def.clamp(1, 999);

    let has_type_boost =
        att_ik == ItemKind::TypeBoost && ITEM_TABLE[att_item_id as usize].boost_type == mv_type;
    let is_stab = att_spec.has_type(mv_type);
    let is_boom = mdata.effect == MoveEffect::SelfDestruct;
    let extra_mult = if ev.def_minimize && (mdata.flags & MF_STOMP_2X) != 0 {
        2
    } else {
        1
    };

    let base_dmg = castle_damage_base(
        att_spec.level() as i32,
        bp,
        atk,
        def,
        is_phys,
        is_boom,
        ev.crit,
        has_type_boost,
        ev.weather,
        mv_type,
        is_stab,
        type_mod,
        false,
        1,
        extra_mult,
    );

    let mut hits = 0u32;
    for roll in 217..=255u32 {
        let d = apply_castle_roll(base_dmg, roll).clamp(0, 9999) as u16;
        if d >= ev.dmg_lo && d <= ev.dmg_hi {
            hits += 1;
        }
    }
    // Smooth Laplace floor (`0.05` pseudo-rolls) so edge rounding never hard-kills a valid set
    ((hits as f64 + 0.05) / (39.0 + 39.0 * 0.05)).ln()
}

// =========================================================================
// Candidate Scoring, 6-Mon Shell Matching, & Pick Posterior
// =========================================================================

/// One deductively legal candidate realization for a single opponent roster slot.
#[derive(Clone, Debug)]
pub struct MonCandidate {
    pub spec: MonStatic,
    /// Unhedged raw posterior probability (`sum == 1.0` across slot candidates).
    pub weight: f64,
    /// Total soft log-likelihood from damage events & EV-creep adjustments.
    pub log_lik: f64,
    /// Originating prior tier (`1` = 6-mon shell, `2` = bp3/obs-meta per-species, `3` = fallback).
    pub tier: u8,
    /// Discontinuous binary threat flags (`threat_bit::*`).
    pub threat_mask: u32,
}

/// Complete unhedged soft posterior over an opponent's 6-mon roster & 3-of-6 picks.
#[derive(Clone, Debug)]
pub struct OpponentBelief {
    /// Per-slot (`0..6`) normalized candidate distributions (never empty for valid roster slots!).
    pub slot_cands: Vec<Vec<MonCandidate>>,
    /// Normalized probability over the `20` subsets in `SUBSETS_6_3` (0 for illegal subsets).
    pub pick_probs: [f64; 20],
    /// Number of Tier-1 `bp3` 6-mon shells matching this preview roster.
    pub matching_shells: usize,
}

const UNIVERSAL_FALLBACK_ITEMS: &[u8] = &[
    ITEM_LEFTOVERS,
    ITEM_MIRACLEBERRY,
    ITEM_MINTBERRY,
    ITEM_GOLDBERRY,
    ITEM_BERRYJUICE,
    ITEM_QUICKCLAW,
    ITEM_FOCUSBAND,
    ITEM_BRIGHTPOWDER,
    ITEM_KINGSROCK,
    ITEM_PRZCUREBERRY,
    ITEM_PSNCUREBERRY,
    ITEM_BURNTBERRY,
    ITEM_ICEBERRY,
    ITEM_BERRY,
    ITEM_MYSTERYBERRY,
    ITEM_BERSERKGENE,
];

fn fallback_moves_for_species(
    species: u8,
    level: u8,
    prior: &SpeciesPrior,
    revealed: &[u8],
) -> [u8; 4] {
    let mut chosen = [MOVE_NONE; 4];
    let mut n = 0usize;
    for &rm in revealed {
        if rm != MOVE_NONE && rm != MOVE_STRUGGLE && n < 4 && !chosen[..n].contains(&rm) {
            chosen[n] = rm;
            n += 1;
        }
    }
    // Fill remaining slots greedily by conditional co-occurrence + carry marginal from pool
    while n < 4 {
        let mut best_mv = MOVE_NONE;
        let mut best_sc = -1.0f64;
        for &(mv, base_w) in &prior.move_weights {
            if mv == MOVE_NONE
                || mv == MOVE_STRUGGLE
                || chosen[..n].contains(&mv)
                || !is_move_level_legal(species, level, mv)
            {
                continue;
            }
            let mut co_bonus = 0.0f64;
            for &rm in &chosen[..n] {
                let pair = if rm <= mv { (rm, mv) } else { (mv, rm) };
                if let Some(&cw) = prior.move_cooccur.get(&pair) {
                    co_bonus += cw;
                }
            }
            let sc = base_w + 3.0 * co_bonus;
            if sc > best_sc {
                best_sc = sc;
                best_mv = mv;
            }
        }
        if best_mv == MOVE_NONE {
            break;
        }
        chosen[n] = best_mv;
        n += 1;
    }
    // If species is completely unseen in all pools and 0 moves revealed, never hallucinate illegal
    // species-specific STAB/TM moves (e.g. Surf on Magikarp): leave unrevealed slots as `MOVE_NONE`
    // (or `Tackle` only if 0 moves were revealed, which Magikarp & nearly all mons learn safely).
    if n == 0 {
        if let Some(tackle) = move_from_name("tackle") {
            chosen[0] = tackle;
        }
    }
    canonicalize_moves(chosen)
}

fn legal_items_for_obs(obs_mon: &MonObs, moves: &[u8; 4], prior: &SpeciesPrior) -> Vec<(u8, f64)> {
    match obs_mon.original_item {
        Some(Some(it)) => return vec![(it, 1.0)],
        Some(None) => return vec![(ITEM_NONE, 1.0)],
        None if !obs_mon.has_item => return vec![(ITEM_NONE, 1.0)],
        None => {}
    }
    let sp = SPECIES_TABLE[obs_mon.species as usize];
    let mut items: Vec<(u8, f64)> = Vec::new();
    let mut push_if_ok = |it: u8, w: f64| {
        if it == ITEM_NONE || obs_mon.is_item_excluded(it) {
            return;
        }
        if obs_mon.proven_dmg_boost_item
            && !boosts_moves(obs_mon.species, moves, obs_mon.hp_type_mask, it)
        {
            return;
        }
        if !items.iter().any(|&(x, _)| x == it) {
            items.push((it, w));
        }
    };

    for &(it, w) in &prior.item_weights {
        push_if_ok(it, w.max(0.05));
    }
    if sp.stat_item_kind == STAT_ITEM_THICK_CLUB {
        push_if_ok(ITEM_THICKCLUB, 1.0);
    } else if sp.stat_item_kind == STAT_ITEM_LIGHT_BALL {
        push_if_ok(ITEM_LIGHTBALL, 1.0);
    } else if sp.stat_item_kind == STAT_ITEM_METAL_POWDER {
        push_if_ok(ITEM_METALPOWDER, 1.0);
    }
    if obs_mon.proven_dmg_boost_item {
        // Ensure every legal TypeBoost item matching a move on this mon is considered
        for it in 1..=(ITEM_TABLE.len().saturating_sub(1) as u8) {
            if ITEM_TABLE[it as usize].kind == ItemKind::TypeBoost {
                push_if_ok(it, 0.25);
            }
        }
    }
    for (idx, &it) in UNIVERSAL_FALLBACK_ITEMS.iter().enumerate() {
        push_if_ok(it, 0.10 / (1.0 + idx as f64));
    }
    if items.is_empty() {
        // Last resort: scan all non-excluded items
        for it in 1..ITEM_TABLE.len() as u8 {
            if !obs_mon.is_item_excluded(it) {
                items.push((it, 0.01));
                break;
            }
        }
        if items.is_empty() {
            items.push((ITEM_NONE, 0.01));
        }
    }
    items
}

/// Find a canonical slot bijection `roster_slot -> team_set_idx` matching `(species, level, gender, has_item)`.
fn match_6mon_shell(opp_roster: &[MonObs], team: &PoolTeam) -> Option<[usize; 6]> {
    if opp_roster.len() != 6 {
        return None;
    }
    // Match exact `(species, level, has_item)` and compatible `gender` (0 matches any).
    // Backtracking over 6 slots (usually 0 or 1 branch per slot because of Species Clause!).
    let mut used = [false; 6];
    let mut assign = [0usize; 6];
    fn dfs(
        slot: usize,
        opp: &[MonObs],
        sets: &[MonStatic; 6],
        used: &mut [bool; 6],
        assign: &mut [usize; 6],
    ) -> bool {
        if slot == 6 {
            return true;
        }
        let m = &opp[slot];
        for ti in 0..6 {
            if used[ti] {
                continue;
            }
            let s = &sets[ti];
            if s.species != m.species || s.level() != m.level {
                continue;
            }
            if (s.item != ITEM_NONE) != m.has_item {
                continue;
            }
            if m.gender != 0 && s.gender() != m.gender {
                continue;
            }
            used[ti] = true;
            assign[slot] = ti;
            if dfs(slot + 1, opp, sets, used, assign) {
                return true;
            }
            used[ti] = false;
        }
        false
    }
    if dfs(0, opp_roster, &team.sets, &mut used, &mut assign) {
        Some(assign)
    } else {
        None
    }
}

/// Score all hit-time `ObsDamageEvent`s involving opponent `slot` against `own_roster`
/// using strictly the HIT-TIME `att_live_item`/`def_live_item` snapshot (never later Thief steals!).
fn score_slot_damage_events(
    obs: &Observer,
    own_roster: &[MonStatic; 6],
    opp_slot: usize,
    cand: &MonStatic,
) -> f64 {
    let own_side = obs.side as u8;
    let opp_side = obs.opp_side() as u8;
    let mut ll = 0.0f64;
    for ev in &obs.damage_events {
        if ev.att_side == opp_side && ev.att_slot as usize == opp_slot && ev.def_side == own_side {
            let ds = ev.def_slot as usize;
            if ds < 6 && own_roster[ds].species != 0 {
                let def_it = match ev.def_live_item {
                    Some(Some(it)) => it,
                    Some(None) => ITEM_NONE,
                    None => obs.own_exact_items[ds].unwrap_or(own_roster[ds].item),
                };
                let att_it = match ev.att_live_item {
                    Some(Some(it)) => it,
                    Some(None) => ITEM_NONE,
                    None => cand.item,
                };
                ll += damage_event_log_lik(ev, cand, &own_roster[ds], att_it, def_it);
            }
        } else if ev.def_side == opp_side
            && ev.def_slot as usize == opp_slot
            && ev.att_side == own_side
        {
            let as_ = ev.att_slot as usize;
            if as_ < 6 && own_roster[as_].species != 0 {
                let att_it = match ev.att_live_item {
                    Some(Some(it)) => it,
                    Some(None) => ITEM_NONE,
                    None => obs.own_exact_items[as_].unwrap_or(own_roster[as_].item),
                };
                let def_it = match ev.def_live_item {
                    Some(Some(it)) => it,
                    Some(None) => ITEM_NONE,
                    None => cand.item,
                };
                ll += damage_event_log_lik(ev, &own_roster[as_], cand, att_it, def_it);
            }
        }
    }
    ll
}

/// Persistent online Bayesian log-likelihood state accumulated from opponent voluntary battle actions
/// evaluated against our own deep `IS-DUCT` per-world opponent policies (`0` extra search cost).
#[derive(Clone, Debug)]
pub struct ActionBeliefState {
    /// Accumulated soft log-likelihood per 3-of-6 opponent pick subset (`0..20`), clamped `[-2.2, +2.2]`.
    pub pick_ll: [f64; 20],
    /// Accumulated soft log-likelihood per `(opp_roster_slot, move_id)` for unobserved moves, clamped `[-1.8, +1.8]`.
    pub slot_move_ll: [Vec<(u8, f64)>; 6],
}

impl Default for ActionBeliefState {
    fn default() -> Self {
        Self {
            pick_ll: [0.0; 20],
            slot_move_ll: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl ActionBeliefState {
    #[inline]
    pub fn move_ll(&self, slot: usize, mv: u8) -> f64 {
        if slot >= 6 || mv == MOVE_NONE {
            return 0.0;
        }
        self.slot_move_ll[slot]
            .iter()
            .find(|&&(m, _)| m == mv)
            .map(|&(_, ll)| ll)
            .unwrap_or(0.0)
    }

    #[inline]
    pub fn score_mon_moves(&self, slot: usize, moves: &[u8; 4]) -> f64 {
        if slot >= 6 || self.slot_move_ll[slot].is_empty() {
            return 0.0;
        }
        let mut s = 0.0f64;
        for &mv in moves {
            if mv != MOVE_NONE {
                s += self.move_ll(slot, mv);
            }
        }
        s.clamp(-1.8, 1.8)
    }

    fn add_move_ll(&mut self, slot: usize, mv: u8, delta: f64) {
        if slot >= 6 || mv == MOVE_NONE || delta.abs() <= 1e-12 {
            return;
        }
        if let Some(ent) = self.slot_move_ll[slot].iter_mut().find(|e| e.0 == mv) {
            ent.1 = (ent.1 + delta).clamp(-1.8, 1.8);
        } else {
            self.slot_move_ll[slot].push((mv, delta.clamp(-1.8, 1.8)));
        }
    }

    /// Update `pick_ll` and unobserved `slot_move_ll` from one turn's deep-search opponent root
    /// policies and the opponent's strictly public observed voluntary action on that turn.
    pub fn update_from_turn(
        &mut self,
        obs: &Observer,
        opp_active_slot: usize,
        policies: &[crate::belief_dag::OppWorldPolicy],
        obs_act: ObservedTurnAction,
        pick_beta: f64,
        move_beta: f64,
    ) {
        if policies.is_empty() || (pick_beta <= 0.0 && move_beta <= 0.0) {
            return;
        }
        let (is_move, target_id) = match obs_act {
            ObservedTurnAction::Move(mv) if mv != MOVE_NONE => (true, mv as usize),
            ObservedTurnAction::Switch(sl) if sl < 6 => (false, sl),
            _ => return,
        };

        const ALPHA: f64 = 1.5;
        const P_FLOOR: f64 = 0.04;
        const MIN_VISITS: u32 = 256;

        // Score every consistent, sufficiently-visited world `w` with smoothed empirical `P(obs_act | w)`.
        let mut scored: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(policies.len());
        // Tuple: (policy_idx, sub_idx, weight, p_obs)
        for (idx, pol) in policies.iter().enumerate() {
            if pol.total_visits < MIN_VISITS || pol.n_acts == 0 || pol.weight <= 0.0 {
                continue;
            }
            let mut sorted_pick = [
                pol.opp_picked[0] as u8,
                pol.opp_picked[1] as u8,
                pol.opp_picked[2] as u8,
            ];
            sorted_pick.sort_unstable();
            let Some(sub_idx) = SUBSETS_6_3.iter().position(|&s| s == sorted_pick) else {
                continue;
            };
            // Match `obs_act` to the corresponding engine Action in world `pol`.
            let target_act = if is_move {
                let mv = target_id as u8;
                let Some(mi) = pol.opp_active_moves.iter().position(|&m| m == mv) else {
                    continue; // World already contradicted by hard Observer move deduction
                };
                gen2_castle_engine::Action::move_slot(mi)
            } else {
                let Some(pi) = pol.opp_picked.iter().position(|&r| r == target_id) else {
                    continue; // World already contradicted by hard Observer switch deduction
                };
                gen2_castle_engine::Action::switch_slot(pi)
            };
            let v_match = (0..pol.n_acts)
                .find(|&j| pol.acts[j] == target_act)
                .map(|j| pol.visits[j])
                .unwrap_or(0);
            let denom = pol.total_visits as f64 + ALPHA * (pol.n_acts as f64);
            let p_obs = ((v_match as f64 + ALPHA) / denom.max(1.0)).clamp(P_FLOOR, 1.0);
            scored.push((idx, sub_idx, pol.weight, p_obs));
        }

        if scored.len() < 2 {
            return;
        }

        // 1. Backline Pick Log-Likelihood Update (`pick_ll[sub_idx]`)
        if pick_beta > 0.0 {
            let mut sub_w = [0.0f64; 20];
            let mut sub_wp = [0.0f64; 20];
            let mut active_subs = Vec::with_capacity(10);
            for &(_, sub_idx, w, p) in &scored {
                if sub_w[sub_idx] == 0.0 {
                    active_subs.push(sub_idx);
                }
                sub_w[sub_idx] += w;
                sub_wp[sub_idx] += w * p;
            }
            if active_subs.len() >= 2 {
                let mut tot_w = 0.0f64;
                let mut mean_ln = 0.0f64;
                for &s in &active_subs {
                    let ps = (sub_wp[s] / sub_w[s]).clamp(P_FLOOR, 1.0);
                    tot_w += sub_w[s];
                    mean_ln += sub_w[s] * ps.ln();
                }
                if tot_w > 0.0 {
                    mean_ln /= tot_w;
                    for &s in &active_subs {
                        let ps = (sub_wp[s] / sub_w[s]).clamp(P_FLOOR, 1.0);
                        let delta = (ps.ln() - mean_ln).clamp(-0.8, 0.8);
                        self.pick_ll[s] = (self.pick_ll[s] + pick_beta * delta).clamp(-2.2, 2.2);
                    }
                }
            }
        }

        // 2. Unobserved Active-Move Absence Log-Likelihood Update (`slot_move_ll[opp_active_slot]`)
        if move_beta > 0.0 && opp_active_slot < 6 {
            let opp_mon = obs.opp().roster.get(opp_active_slot);
            let mut cand_moves: Vec<u8> = Vec::with_capacity(16);
            for &(idx, _, _, _) in &scored {
                for &mv in &policies[idx].opp_active_moves {
                    if mv == MOVE_NONE || (is_move && mv == target_id as u8) {
                        continue;
                    }
                    if opp_mon.is_some_and(|m| m.has_revealed_move(mv)) {
                        continue;
                    }
                    if !cand_moves.contains(&mv) {
                        cand_moves.push(mv);
                    }
                }
            }
            let tot_w: f64 = scored.iter().map(|x| x.2).sum();
            if tot_w > 0.0 {
                for mv in cand_moves {
                    let mut w_with = 0.0f64;
                    let mut wp_with = 0.0f64;
                    let mut w_wo = 0.0f64;
                    let mut wp_wo = 0.0f64;
                    for &(idx, _, w, p) in &scored {
                        if policies[idx].opp_active_moves.contains(&mv) {
                            w_with += w;
                            wp_with += w * p;
                        } else {
                            w_wo += w;
                            wp_wo += w * p;
                        }
                    }
                    if w_with >= 0.08 * tot_w && w_wo >= 0.08 * tot_w {
                        let p_with = (wp_with / w_with).clamp(P_FLOOR, 1.0);
                        let p_wo = (wp_wo / w_wo).clamp(P_FLOOR, 1.0);
                        let delta = (p_with.ln() - p_wo.ln()).clamp(-0.7, 0.7);
                        self.add_move_ll(opp_active_slot, mv, move_beta * delta);
                    }
                }
            }
        }
    }
}

/// Configuration for `compute_opponent_belief` (unhedged raw posterior vs tempered pick posterior).
#[derive(Clone, Copy, Debug)]
pub struct BeliefEvalConfig {
    /// Weight share allocated to matching Tier-1 6-mon shells (capped `< 1.0` to hedge OOD tech).
    pub tier1_shell_share: f64,
    /// Small Laplace smoothing share for Tier-3 fallback when Tier 1/2 candidates exist.
    pub tier3_smooth_share: f64,
    /// Temperature for optional `preview_opp_ev` Boltzmann pick posterior (win-prob scale; `0.04` default).
    pub pick_temp: f64,
    /// Minimum probability floor ratio for legal subsets under `preview_opp_ev` (`>= 0.20` in search).
    pub pick_floor_ratio: f64,
    /// Online Bayesian action-likelihood weight on opponent backline pick subsets (`0.0` = disabled).
    pub action_pick_beta: f64,
    /// Online Bayesian action-likelihood weight on unobserved active moves (`0.0` = disabled).
    pub action_move_beta: f64,
}

impl Default for BeliefEvalConfig {
    fn default() -> Self {
        Self {
            tier1_shell_share: 0.92,
            tier3_smooth_share: 0.03,
            pick_temp: 0.15,
            pick_floor_ratio: 0.25,
            action_pick_beta: 0.0,
            action_move_beta: 0.0,
        }
    }
}

/// Default prior probability `P(same team | same opponent & same preview shell)`
/// when a rematch observer from the previous match is installed.
pub const DEFAULT_REMATCH_SAME_PROB: f64 = 0.75;

/// Compute two-hypothesis Bayesian rematch opponent belief:
/// - Hypothesis `S` (weight `same_prob`): same team as `prev_obs` (`obs.try_merge_rematch(prev_obs)`).
///   Automatically refuted to weight `0.0` on any shell mismatch or in-match deduction conflict.
/// - Hypothesis `¬S` (weight `1 - same_prob`): independent draw from current-match `obs` only.
///
/// Returns `(belief, rematch_active)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_opponent_belief_with_rematch(
    obs: &Observer,
    rematch: Option<(&Observer, f64)>,
    pool: &BeliefPool,
    own_roster: &[MonStatic; 6],
    preview_opp_ev: Option<&[f64; 60]>,
    action_belief: Option<&ActionBeliefState>,
    cfg: &BeliefEvalConfig,
) -> (OpponentBelief, bool) {
    let base = compute_opponent_belief_with_actions(
        obs,
        pool,
        own_roster,
        preview_opp_ev,
        action_belief,
        cfg,
    );
    let Some((prev_obs, same_prob)) = rematch else {
        return (base, false);
    };
    if !same_prob.is_finite() || same_prob <= 0.0 {
        return (base, false);
    }
    let Some(merged) = obs.try_merge_rematch(prev_obs) else {
        return (base, false);
    };
    let p_same = same_prob.clamp(0.0, 1.0);
    let rem_bel = compute_opponent_belief_with_actions(
        &merged,
        pool,
        own_roster,
        preview_opp_ev,
        action_belief,
        cfg,
    );
    if rem_bel.slot_cands.len() != base.slot_cands.len() {
        return (base, false);
    }
    let mut mixed_slots = Vec::with_capacity(base.slot_cands.len());
    for (base_cands, rem_cands) in base.slot_cands.iter().zip(rem_bel.slot_cands.iter()) {
        let mut by_key: BTreeMap<
            (u8, u8, u8, u8, [u8; 4], u64, u8, u8),
            MonCandidate,
        > = BTreeMap::new();
        for c in base_cands {
            let mut copy = c.clone();
            copy.weight *= 1.0 - p_same;
            let key = mon_canonical_key(&copy.spec);
            by_key
                .entry(key)
                .and_modify(|e| e.weight += copy.weight)
                .or_insert(copy);
        }
        for c in rem_cands {
            let mut copy = c.clone();
            copy.weight *= p_same;
            let key = mon_canonical_key(&copy.spec);
            by_key
                .entry(key)
                .and_modify(|e| {
                    e.weight += copy.weight;
                    e.log_lik = e.log_lik.max(copy.log_lik);
                })
                .or_insert(copy);
        }
        let mut merged_cands: Vec<MonCandidate> = by_key.into_values().collect();
        let sum: f64 = merged_cands.iter().map(|c| c.weight).sum();
        if sum > 0.0 {
            for c in &mut merged_cands {
                c.weight /= sum;
            }
        }
        merged_cands.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| mon_canonical_key(&a.spec).cmp(&mon_canonical_key(&b.spec)))
        });
        mixed_slots.push(merged_cands);
    }
    let mixed = OpponentBelief {
        slot_cands: mixed_slots,
        pick_probs: base.pick_probs,
        matching_shells: base.matching_shells.max(rem_bel.matching_shells),
    };
    (mixed, true)
}

/// Compute the complete unhedged raw soft posterior (`OpponentBelief`) strictly from
/// `&Observer`, `&BeliefPool`, and our own private `own_roster` (zero hidden-info leakage!).
///
/// Optional `preview_opp_ev`: 60-element opponent expected values indexed as `subset_idx * 3 + lead_pos`
/// (from Stage-1/Stage-2 Preview LP), converted into a tempered Boltzmann back-bench posterior `P(B | L_obs)`.
pub fn compute_opponent_belief(
    obs: &Observer,
    pool: &BeliefPool,
    own_roster: &[MonStatic; 6],
    preview_opp_ev: Option<&[f64; 60]>,
    cfg: &BeliefEvalConfig,
) -> OpponentBelief {
    compute_opponent_belief_with_actions(obs, pool, own_roster, preview_opp_ev, None, cfg)
}

/// Same as [`compute_opponent_belief`], additionally incorporating optional online Bayesian
/// opponent action log-likelihoods (`ActionBeliefState`).
pub fn compute_opponent_belief_with_actions(
    obs: &Observer,
    pool: &BeliefPool,
    own_roster: &[MonStatic; 6],
    preview_opp_ev: Option<&[f64; 60]>,
    action_belief: Option<&ActionBeliefState>,
    cfg: &BeliefEvalConfig,
) -> OpponentBelief {
    let opp = obs.opp();
    let n_slots = opp.roster.len().min(6);
    let own_active_spe = obs
        .own()
        .active_slot
        .filter(|&s| s < 6 && own_roster[s].species != 0)
        .map(|s| own_roster[s].stat(4) as u16);

    // -------------------------------------------------------------------------
    // 1. Tier-1 6-mon shell matching (`0-ULP` order-invariant via canonical `tier1_teams`)
    // -------------------------------------------------------------------------
    let mut shell_slot_cands: Vec<Vec<(MonStatic, f64, f64)>> = vec![Vec::new(); n_slots];
    let mut matching_shells = 0usize;
    if n_slots == 6 {
        let mut matched: Vec<([MonStatic; 6], [f64; 6], f64)> = Vec::new();
        for team in &pool.tier1_teams {
            let Some(assign) = match_6mon_shell(&opp.roster, team) else {
                continue;
            };
            let mut adapted = [MonStatic::default(); 6];
            let mut lls = [0.0f64; 6];
            let mut total_ll = 0.0f64;
            let mut ok = true;
            for slot in 0..6 {
                let raw = team.sets[assign[slot]];
                let Some((ad, creep_ll)) = adapt_stats_to_obs(raw, &opp.roster[slot]) else {
                    ok = false;
                    break;
                };
                let dmg_ll = score_slot_damage_events(obs, own_roster, slot, &ad);
                let act_ll = action_belief
                    .map(|ab| ab.score_mon_moves(slot, &ad.moves))
                    .unwrap_or(0.0);
                adapted[slot] = ad;
                lls[slot] = creep_ll + dmg_ll + act_ll;
                total_ll += lls[slot];
            }
            if ok {
                matched.push((adapted, lls, team.weight.ln() + total_ll));
            }
        }
        matching_shells = matched.len();
        if !matched.is_empty() {
            let max_lp = matched.iter().map(|x| x.2).fold(f64::NEG_INFINITY, f64::max);
            let mut sum_w = 0.0f64;
            let weights: Vec<f64> = matched
                .iter()
                .map(|x| {
                    let w = (x.2 - max_lp).exp();
                    sum_w += w;
                    w
                })
                .collect();
            for (idx, (adapted, lls, _)) in matched.into_iter().enumerate() {
                let w = weights[idx] / sum_w.max(1e-30);
                for slot in 0..6 {
                    shell_slot_cands[slot].push((adapted[slot], w, lls[slot]));
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Per-slot Tier-1b/2/3 candidate synthesis & unhedged posterior normalization
    // -------------------------------------------------------------------------
    let mut slot_cands = Vec::with_capacity(n_slots);
    for slot in 0..n_slots {
        let obs_mon = &opp.roster[slot];
        let sp_prior = &pool.species[obs_mon.species as usize];

        // Deduplicate by canonical key: exact-level matches strictly separated from cross-level fallback
        // so Lv55 sets (e.g. Lv55 Rest Snorlax) never bleed into Lv50 sets (e.g. Lv50 Self-Destruct Snorlax)!
        let mut t2_exact_map: BTreeMap<
            (u8, u8, u8, u8, [u8; 4], u64, u8, u8),
            (MonStatic, f64, f64),
        > = BTreeMap::new();
        let mut t2_cross_map: BTreeMap<
            (u8, u8, u8, u8, [u8; 4], u64, u8, u8),
            (MonStatic, f64, f64),
        > = BTreeMap::new();

        // Tier 1b + Tier 2 verified complete sets
        for &(raw, w) in &sp_prior.sets {
            let same_lv = raw.level() == obs_mon.level;
            if let Some((ad, creep_ll)) = adapt_stats_to_obs(raw, obs_mon) {
                let key = mon_canonical_key(&ad);
                let dst = if same_lv {
                    &mut t2_exact_map
                } else {
                    &mut t2_cross_map
                };
                dst.entry(key)
                    .and_modify(|e| e.1 += w)
                    .or_insert((ad, w, creep_ll));
            }
        }
        let mut t2_map = if !t2_exact_map.is_empty() {
            t2_exact_map
        } else {
            t2_cross_map
        };

        // Tier 2 observed partial sets (completed via conditional co-occurrence)
        for p in &sp_prior.partials {
            if p.level != obs_mon.level {
                continue;
            }
            if p.has_item != obs_mon.has_item {
                continue;
            }
            if obs_mon.gender != 0 && p.gender != 0 && p.gender != obs_mon.gender {
                continue;
            }
            // Merge observed partial moves with obs_mon's revealed moves
            let mut merged = Vec::with_capacity(4);
            for k in 0..obs_mon.n_revealed_moves as usize {
                let rm = obs_mon.revealed_moves[k];
                if rm != MOVE_NONE && !merged.contains(&rm) {
                    merged.push(rm);
                }
            }
            for &pm in &p.moves {
                if pm != MOVE_NONE && !merged.contains(&pm) {
                    merged.push(pm);
                }
            }
            if merged.len() > 4 {
                continue;
            }
            let moves =
                fallback_moves_for_species(obs_mon.species, obs_mon.level, sp_prior, &merged);
            let legal_items = if let Some(pit) = p.item {
                let item_ok = match obs_mon.original_item {
                    Some(Some(orig)) => pit == orig,
                    Some(None) => pit == ITEM_NONE,
                    None => {
                        (pit == ITEM_NONE && !obs_mon.has_item)
                            || (pit != ITEM_NONE
                                && obs_mon.has_item
                                && !obs_mon.is_item_excluded(pit))
                    }
                };
                if item_ok {
                    vec![(pit, 1.0)]
                } else {
                    continue;
                }
            } else {
                legal_items_for_obs(obs_mon, &moves, sp_prior)
            };
            let hp_t = if moves.contains(&MOVE_HIDDENPOWER) {
                let eff_mask = obs_mon.hp_type_mask & p.hp_type_mask;
                if eff_mask == 0 {
                    continue;
                }
                Some(TYPE_FIGHTING + eff_mask.trailing_zeros() as u8)
            } else {
                None
            };
            let items = legal_items
                .into_iter()
                .filter(|&(it, _)| matches_boost_evidence(obs_mon, &moves, hp_t, it));
            for (it, iw) in items.take(2) {
                let raw = synthesize_mon_static(
                    obs_mon.species,
                    obs_mon.level,
                    obs_mon.gender,
                    it,
                    moves,
                    hp_t,
                    obs_mon.hp_dv_mask,
                    obs_mon.observed_maxhp.or(p.observed_maxhp),
                );
                if let Some((ad, creep_ll)) = adapt_stats_to_obs(raw, obs_mon) {
                    let key = mon_canonical_key(&ad);
                    let w = p.weight * iw;
                    t2_map
                        .entry(key)
                        .and_modify(|e| e.1 += w)
                        .or_insert((ad, w, creep_ll));
                }
            }
        }

        // Tier 3 structured per-species fallback.
        let mut t3_list: Vec<(MonStatic, f64, f64)> = Vec::new();
        let rev_slice = &obs_mon.revealed_moves[..obs_mon.n_revealed_moves as usize];
        let fb_moves =
            fallback_moves_for_species(obs_mon.species, obs_mon.level, sp_prior, rev_slice);
        let fb_items = legal_items_for_obs(obs_mon, &fb_moves, sp_prior);
        let hp_types_to_try: Vec<(Option<u8>, f64)> = if fb_moves.contains(&MOVE_HIDDENPOWER) {
            let mut v = Vec::new();
            for idx in 0..16u8 {
                if (obs_mon.hp_type_mask & (1u16 << idx)) != 0 {
                    let w = sp_prior.hp_type_weights[idx as usize].max(0.05);
                    v.push((Some(TYPE_FIGHTING + idx), w));
                }
            }
            v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            v
        } else {
            vec![(None, 1.0)]
        };
        // Independent top-four lists can have no compatible pair. Apply the
        // type limit only after matching each proven boost item to its moves.
        for &(it, iw) in fb_items.iter().take(4) {
            let types = hp_types_to_try
                .iter()
                .filter(|&&(ty, _)| matches_boost_evidence(obs_mon, &fb_moves, ty, it));
            for &(hp_t, hw) in types.take(4) {
                let raw = synthesize_mon_static(
                    obs_mon.species,
                    obs_mon.level,
                    obs_mon.gender,
                    it,
                    fb_moves,
                    hp_t,
                    obs_mon.hp_dv_mask,
                    obs_mon.observed_maxhp,
                );
                if let Some((ad, creep_ll)) = adapt_stats_to_obs(raw, obs_mon) {
                    t3_list.push((ad, iw * hw, creep_ll));
                }
            }
        }
        // When Tier 2 has no exact moveset+item match (e.g. an opponent revealed an OOD tech move
        // or swapped items), generate both item-adapted variants AND 1-slot OOD move-swap variants
        // of top prior sets so every plausible replaced slot retains positive support!
        if t2_map.is_empty() {
            let mut seen_mv_sets: Vec<[u8; 4]> = vec![fb_moves];
            let mut push_variant = |mvs: [u8; 4], base_w: f64, raw_hp_t: u8| {
                let cmvs = canonicalize_moves(mvs);
                if seen_mv_sets.contains(&cmvs) || seen_mv_sets.len() > 16 {
                    return;
                }
                for &rm in rev_slice {
                    if rm != MOVE_NONE && !cmvs.contains(&rm) {
                        return;
                    }
                }
                seen_mv_sets.push(cmvs);
                let items = legal_items_for_obs(obs_mon, &cmvs, sp_prior);
                let hp_t = if cmvs.contains(&MOVE_HIDDENPOWER) {
                    if (TYPE_FIGHTING..=TYPE_DARK).contains(&raw_hp_t)
                        && (obs_mon.hp_type_mask & (1u16 << (raw_hp_t - TYPE_FIGHTING))) != 0
                    {
                        Some(raw_hp_t)
                    } else if obs_mon.hp_type_mask != 0 {
                        Some(TYPE_FIGHTING + obs_mon.hp_type_mask.trailing_zeros() as u8)
                    } else {
                        return;
                    }
                } else {
                    None
                };
                let items = items
                    .into_iter()
                    .filter(|&(it, _)| matches_boost_evidence(obs_mon, &cmvs, hp_t, it));
                for (it, iw) in items.take(2) {
                    let synth = synthesize_mon_static(
                        obs_mon.species,
                        obs_mon.level,
                        obs_mon.gender,
                        it,
                        cmvs,
                        hp_t,
                        obs_mon.hp_dv_mask,
                        obs_mon.observed_maxhp,
                    );
                    if let Some((ad, creep_ll)) = adapt_stats_to_obs(synth, obs_mon) {
                        t3_list.push((ad, base_w * iw, creep_ll));
                    }
                }
            };

            for &(raw, w) in &sp_prior.sets {
                let mut missing_rev = [MOVE_NONE; 4];
                let mut n_miss = 0usize;
                for &rm in rev_slice {
                    if rm != MOVE_NONE && !raw.moves.contains(&rm) && n_miss < 4 {
                        missing_rev[n_miss] = rm;
                        n_miss += 1;
                    }
                }
                if n_miss == 0 {
                    // All revealed moves already present (item-adapted variant)
                    push_variant(raw.moves, w, raw.hp_type());
                } else if n_miss == 1 {
                    // Single OOD tech move revealed: try replacing each unrevealed move in `raw.moves`
                    let ood_mv = missing_rev[0];
                    for rep in 0..4 {
                        if raw.moves[rep] == MOVE_NONE || rev_slice.contains(&raw.moves[rep]) {
                            continue;
                        }
                        let mut swapped = raw.moves;
                        swapped[rep] = ood_mv;
                        push_variant(swapped, w * 0.25, raw.hp_type());
                    }
                }
            }
        }

        // Score damage events & normalize each tier before monotonic blending
        let normalize_tier = |raw_items: Vec<(MonStatic, f64, f64)>,
                              already_scored_dmg: bool|
         -> Vec<(MonStatic, f64, f64)> {
            if raw_items.is_empty() {
                return Vec::new();
            }
            let scored: Vec<(MonStatic, f64, f64)> = raw_items
                .into_iter()
                .map(|(m, w, base_ll)| {
                    let act_ll = action_belief
                        .map(|ab| ab.score_mon_moves(slot, &m.moves))
                        .unwrap_or(0.0);
                    let ll = if already_scored_dmg {
                        base_ll + act_ll
                    } else {
                        base_ll + score_slot_damage_events(obs, own_roster, slot, &m) + act_ll
                    };
                    (m, w.max(1e-12).ln() + ll, ll)
                })
                .collect();
            let max_lp = scored.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
            let mut sum_w = 0.0f64;
            let exps: Vec<f64> = scored
                .iter()
                .map(|x| {
                    let v = (x.1 - max_lp).exp();
                    sum_w += v;
                    v
                })
                .collect();
            scored
                .into_iter()
                .zip(exps)
                .map(|((m, _, ll), w)| (m, w / sum_w.max(1e-30), ll))
                .collect()
        };

        let t1_norm = if shell_slot_cands[slot].is_empty() {
            Vec::new()
        } else {
            // Shell weights already normalized across matching shells
            let mut m: BTreeMap<(u8, u8, u8, u8, [u8; 4], u64, u8, u8), (MonStatic, f64, f64)> =
                BTreeMap::new();
            for (spec, w, ll) in &shell_slot_cands[slot] {
                let k = mon_canonical_key(spec);
                m.entry(k)
                    .and_modify(|e| {
                        e.1 += *w;
                        e.2 = e.2.max(*ll);
                    })
                    .or_insert((*spec, *w, *ll));
            }
            m.into_values().collect()
        };
        let t2_norm = normalize_tier(t2_map.into_values().collect(), false);
        let t3_norm = normalize_tier(t3_list, false);

        // Monotonic 3-tier mixture weights
        let (s1, s2, s3) = match (!t1_norm.is_empty(), !t2_norm.is_empty(), !t3_norm.is_empty()) {
            (true, true, true) => {
                let a = cfg.tier1_shell_share.clamp(0.0, 0.95);
                let c = cfg.tier3_smooth_share.clamp(0.0, 0.25).min(1.0 - a);
                (a, 1.0 - a - c, c)
            }
            (true, true, false) => {
                let a = cfg.tier1_shell_share.clamp(0.0, 1.0);
                (a, 1.0 - a, 0.0)
            }
            (true, false, true) => {
                let a = cfg.tier1_shell_share.clamp(0.0, 0.98);
                (a, 0.0, 1.0 - a)
            }
            (true, false, false) => (1.0, 0.0, 0.0),
            (false, true, true) => {
                let c = cfg.tier3_smooth_share.clamp(0.0, 0.25);
                (0.0, 1.0 - c, c)
            }
            (false, true, false) => (0.0, 1.0, 0.0),
            (false, false, true) => (0.0, 0.0, 1.0),
            (false, false, false) => (0.0, 0.0, 0.0),
        };

        // Merge across tiers cleanly by canonical key (zero duplicates, 0-ULP deterministic)
        let mut merged: BTreeMap<(u8, u8, u8, u8, [u8; 4], u64, u8, u8), MonCandidate> =
            BTreeMap::new();
        let mut add_tier = |list: Vec<(MonStatic, f64, f64)>, share: f64, tier: u8| {
            if share <= 0.0 {
                return;
            }
            for (spec, w, ll) in list {
                let key = mon_canonical_key(&spec);
                let add_w = w * share;
                merged
                    .entry(key)
                    .and_modify(|e| {
                        e.weight += add_w;
                        e.tier = e.tier.min(tier);
                    })
                    .or_insert(MonCandidate {
                        spec,
                        weight: add_w,
                        log_lik: ll,
                        tier,
                        threat_mask: classify_threats(&spec, own_active_spe),
                    });
            }
        };
        add_tier(t1_norm, s1, 1);
        add_tier(t2_norm, s2, 2);
        add_tier(t3_norm, s3, 3);

        let mut cands: Vec<MonCandidate> = merged.into_values().collect();
        let total_w: f64 = cands.iter().map(|c| c.weight).sum();
        if total_w > 0.0 {
            for c in &mut cands {
                c.weight /= total_w;
            }
        }
        // Sort deterministically by descending weight, breaking ties by canonical key
        cands.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| mon_canonical_key(&a.spec).cmp(&mon_canonical_key(&b.spec)))
        });
        // Zero-starvation guarantee: even on malformed/corrupted logs, always emit >= 1 candidate
        if cands.is_empty() {
            let fb_it = fb_items[0].0;
            let hp_t = hp_types_to_try
                .iter()
                .find(|&&(ty, _)| matches_boost_evidence(obs_mon, &fb_moves, ty, fb_it))
                .and_then(|&(ty, _)| ty);
            let spec = synthesize_mon_static(
                obs_mon.species,
                obs_mon.level,
                obs_mon.gender,
                fb_it,
                fb_moves,
                hp_t,
                obs_mon.hp_dv_mask,
                obs_mon.observed_maxhp,
            );
            cands.push(MonCandidate {
                threat_mask: classify_threats(&spec, own_active_spe),
                spec,
                weight: 1.0,
                log_lik: 0.0,
                tier: 3,
            });
        }
        slot_cands.push(cands);
    }

    // -------------------------------------------------------------------------
    // 3. Tempered Pick Posterior `P(B | L_obs)` over `opp.legal_pick_mask`
    // -------------------------------------------------------------------------
    let pick_probs = compute_pick_posterior_with_actions(
        obs,
        preview_opp_ev,
        action_belief.map(|ab| &ab.pick_ll),
        cfg,
    );

    OpponentBelief {
        slot_cands,
        pick_probs,
        matching_shells,
    }
}

/// Compute probability distribution over the 20 3-of-6 subsets in `SUBSETS_6_3` consistent with
/// `opp.legal_pick_mask` (with optional tempered Preview-LP Boltzmann scoring `P(B | L_obs)`).
pub fn compute_pick_posterior(
    obs: &Observer,
    preview_opp_ev: Option<&[f64; 60]>,
    cfg: &BeliefEvalConfig,
) -> [f64; 20] {
    compute_pick_posterior_with_actions(obs, preview_opp_ev, None, cfg)
}

/// Compute pick posterior combining Preview-LP Boltzmann scores and optional online action log-likelihoods.
pub fn compute_pick_posterior_with_actions(
    obs: &Observer,
    preview_opp_ev: Option<&[f64; 60]>,
    action_pick_ll: Option<&[f64; 20]>,
    cfg: &BeliefEvalConfig,
) -> [f64; 20] {
    let opp = obs.opp();
    let mut probs = [0.0f64; 20];
    let mask = if opp.roster.len() == 6 && opp.legal_pick_mask != 0 {
        opp.legal_pick_mask
    } else if opp.roster.len() == 3 {
        1u32 // subset 0 = [0, 1, 2]
    } else {
        // Emergency fallback if mask somehow empty
        1u32
    };

    let legal_indices: Vec<usize> = (0..20).filter(|&i| (mask & (1u32 << i)) != 0).collect();
    if legal_indices.is_empty() {
        probs[0] = 1.0;
        return probs;
    }

    let has_action_ll = action_pick_ll
        .is_some_and(|ll| legal_indices.iter().any(|&i| ll[i].abs() > 1e-12));

    if preview_opp_ev.is_some() || has_action_ll {
        let lead_slot = opp.lead_slot.or(opp.active_slot);
        let temp = cfg.pick_temp.max(1e-6);
        let mut log_scores = Vec::with_capacity(legal_indices.len());
        if let Some(ev60) = preview_opp_ev {
            let mut raw_ev = Vec::with_capacity(legal_indices.len());
            for &sub_idx in &legal_indices {
                let sub = SUBSETS_6_3[sub_idx];
                let best_ev = if let Some(ls) = lead_slot {
                    if let Some(pos) = sub.iter().position(|&x| x as usize == ls) {
                        ev60[sub_idx * 3 + pos]
                    } else {
                        (0..3)
                            .map(|p| ev60[sub_idx * 3 + p])
                            .fold(f64::NEG_INFINITY, f64::max)
                    }
                } else {
                    (0..3)
                        .map(|p| ev60[sub_idx * 3 + p])
                        .fold(f64::NEG_INFINITY, f64::max)
                };
                raw_ev.push(best_ev);
            }
            let max_ev = raw_ev.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (&sub_idx, &e) in legal_indices.iter().zip(&raw_ev) {
                let act_ll = action_pick_ll.map(|ll| ll[sub_idx]).unwrap_or(0.0);
                log_scores.push((e - max_ev) / temp + act_ll);
            }
        } else {
            for &sub_idx in &legal_indices {
                let act_ll = action_pick_ll.map(|ll| ll[sub_idx]).unwrap_or(0.0);
                log_scores.push(act_ll);
            }
        }
        let max_ls = log_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut ws: Vec<f64> = log_scores.iter().map(|&ls| (ls - max_ls).exp()).collect();
        let unif = 1.0 / (legal_indices.len() as f64);
        let floor_w = cfg.pick_floor_ratio.clamp(0.0, 1.0) * unif;
        apply_simplex_floor(&mut ws, floor_w);
        for (&sub_idx, w) in legal_indices.iter().zip(ws) {
            probs[sub_idx] = w;
        }
    } else {
        let p = 1.0 / (legal_indices.len() as f64);
        for sub_idx in legal_indices {
            probs[sub_idx] = p;
        }
    }
    probs
}

/// Check if three opponent candidate items obey Castle's Item Clause (unique non-`None` original items).
#[inline]
pub fn satisfies_item_clause(items: [u8; 3]) -> bool {
    for i in 0..3 {
        if items[i] == ITEM_NONE {
            continue;
        }
        for j in (i + 1)..3 {
            if items[i] == items[j] {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen2_castle_engine::dex_data::{
        ITEM_LEFTOVERS, ITEM_MIRACLEBERRY, ITEM_QUICKCLAW, TYPE_ELECTRIC, TYPE_GROUND,
    };

    #[test]
    fn embedded_priors_parse_and_rescue_unknown_item_verified_sets() {
        let supp = parse_pool_teams_json(EMBEDDED_SUPPLEMENTAL_JSON).expect("parse supplemental");
        assert!(supp.len() >= 35, "expected >=35 legal supplemental teams, got {}", supp.len());
        let rent = parse_rentals_json(EMBEDDED_RENTALS_JSON).expect("parse rentals");
        assert!(rent.len() >= 60, "expected >=60 legal rental sets, got {}", rent.len());
        let (ver, parts) = parse_observed_meta_json(EMBEDDED_OBSERVED_META_JSON).expect("parse obs-meta");
        assert!(ver.len() >= 40, "expected >=40 verified sets with known item, got {}", ver.len());
        assert!(
            parts.iter().any(|p| p.has_item && p.item.is_none() && p.moves.len() == 4),
            "expected rescued unknown-item verified 4-move sets in partials"
        );
        let pool = BeliefPool::with_embedded_priors(vec![]);
        assert_eq!(pool.tier1_teams.len(), supp.len());
    }

    #[test]
    fn canonical_pool_is_order_invariant() {
        let m1 = synthesize_mon_static(
            species_from_name("snorlax").unwrap(),
            55,
            1,
            ITEM_LEFTOVERS,
            [
                move_from_name("curse").unwrap(),
                move_from_name("rest").unwrap(),
                move_from_name("bodyslam").unwrap(),
                move_from_name("earthquake").unwrap(),
            ],
            None,
            0xFFFF,
            None,
        );
        let m2 = synthesize_mon_static(
            species_from_name("zapdos").unwrap(),
            50,
            0,
            ITEM_MIRACLEBERRY,
            [
                move_from_name("thunder").unwrap(),
                move_from_name("hiddenpower").unwrap(),
                move_from_name("rest").unwrap(),
                move_from_name("sleeptalk").unwrap(),
            ],
            Some(TYPE_GROUND),
            0xFFFF,
            None,
        );
        let m3 = synthesize_mon_static(
            species_from_name("raikou").unwrap(),
            50,
            0,
            ITEM_QUICKCLAW,
            [
                move_from_name("thunderbolt").unwrap(),
                move_from_name("crunch").unwrap(),
                move_from_name("rest").unwrap(),
                move_from_name("sleeptalk").unwrap(),
            ],
            None,
            0xFFFF,
            None,
        );
        let m4 = synthesize_mon_static(
            species_from_name("marowak").unwrap(),
            50,
            1,
            ITEM_THICKCLUB,
            [
                move_from_name("earthquake").unwrap(),
                move_from_name("rockslide").unwrap(),
                move_from_name("swordsdance").unwrap(),
                move_from_name("hiddenpower").unwrap(),
            ],
            Some(TYPE_ELECTRIC),
            0xFFFF,
            None,
        );
        let m5 = synthesize_mon_static(
            species_from_name("gengar").unwrap(),
            50,
            2,
            ITEM_BERRYJUICE,
            [
                move_from_name("thunderbolt").unwrap(),
                move_from_name("icepunch").unwrap(),
                move_from_name("explosion").unwrap(),
                move_from_name("destinybond").unwrap(),
            ],
            None,
            0xFFFF,
            None,
        );
        let m6 = synthesize_mon_static(
            species_from_name("starmie").unwrap(),
            50,
            0,
            ITEM_GOLDBERRY,
            [
                move_from_name("surf").unwrap(),
                move_from_name("psychic").unwrap(),
                move_from_name("recover").unwrap(),
                move_from_name("thunderwave").unwrap(),
            ],
            None,
            0xFFFF,
            None,
        );
        let t_a = PoolTeam {
            id: "t1".into(),
            weight: 1.0,
            sets: [m1, m2, m3, m4, m5, m6],
        };
        let t_b = PoolTeam {
            id: "t1-perm".into(),
            weight: 1.0,
            sets: [m6, m5, m4, m3, m2, m1],
        };
        let p_a = BeliefPool::from_components(vec![t_a.clone()], vec![], vec![]);
        let p_b = BeliefPool::from_components(vec![t_b], vec![], vec![]);
        assert_eq!(p_a.tier1_teams.len(), 1);
        assert_eq!(p_b.tier1_teams.len(), 1);
        assert_eq!(p_a.tier1_teams[0].sets, p_b.tier1_teams[0].sets);
        assert_eq!(
            p_a.tier1_teams[0].weight.to_bits(),
            p_b.tier1_teams[0].weight.to_bits()
        );
    }

    #[test]
    fn empty_pool_never_starves_and_is_100pct_legal() {
        let pool = BeliefPool::empty();
        let mut obs = Observer::new(0);
        for (sp, lv) in [
            ("Snorlax", 55),
            ("Zapdos", 50),
            ("Marowak", 50),
            ("Gengar", 50),
            ("Starmie", 50),
            ("Raikou", 50),
        ] {
            obs.push_line(&format!("|poke|p1|{sp}, L{lv}, M|item"));
            obs.push_line(&format!("|poke|p2|{sp}, L{lv}, F|item"));
        }
        obs.push_line("|turn|1");
        obs.push_line("|switch|p1a: Snorlax|Snorlax, L55, M|100/100");
        obs.push_line("|switch|p2a: Snorlax|Snorlax, L55, F|100/100");
        obs.push_line("|move|p2a: Snorlax|Curse|p2a: Snorlax");
        let own = [MonStatic::default(); 6];
        let bel = compute_opponent_belief(&obs, &pool, &own, None, &BeliefEvalConfig::default());
        assert_eq!(bel.slot_cands.len(), 6);
        for (slot, cands) in bel.slot_cands.iter().enumerate() {
            assert!(!cands.is_empty(), "slot {slot} starved");
            for c in cands {
                assert!(
                    is_candidate_legal(&c.spec, &obs.opp().roster[slot]),
                    "illegal candidate on slot {slot}"
                );
            }
        }
        assert!(bel.slot_cands[0][0]
            .spec
            .moves
            .contains(&MOVE_CURSE));
    }
}
