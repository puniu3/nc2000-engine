//! Compact-AlphaZero-DUCT: Universal Species-Free Interior Policy Prior (`P_net`),
//! Sound Interior No-Op Mask (`compact_interior_noop_mask`), and 0-ULP Antisymmetric
//! Siamese Value Network (`V_net`) natively on 256-byte `CompactBattle`.
//!
//! Zero heap allocations on inference, zero species/move/item/team IDs (100% general
//! across unseen Gen 2 rosters), WASM-friendly pure Rust `f32`, preserving exact `1v1`
//! `linear.rs` Schur-Bellman valuation and outer `relay.rs` Baton-Pass Bellman subgame.

use nc2000_engine::compact::{
    ext_vol_bit, get_damage_base_branchless, timer_idx, vol_bit, CompactBattle, CompactWeather,
    ItemStatKind, MatchTable, SpecialMoveKind, NO_TYPE_ID,
};
use nc2000_engine::state::Status;

use crate::compact_cf_weights::{
    CF_VALUE_H1, CF_VALUE_H2, CF_VALUE_SIDE_DIM, CF_VALUE_WEIGHTS_LOADED, CF_V_B1, CF_V_B2,
    CF_V_PERISH_RULE_DIM, CF_V_W1_MINUS_T, CF_V_W1_PLUS_T, CF_V_W2_MINUS_T, CF_V_W2_PLUS_T,
    CF_V_W_LIN, CF_V_W_OUT, CF_V_W_PERISH,
};
use crate::eval::{compact_eval01_blindspot_norelay, compact_turn_limit_outcome, EvalWeights};
use crate::tempo::{
    effective_speed, entry_hp, expected_sleep_turns, fast_ko_prob, scale_cached_move,
    spikes_layers, CacheView, TempoMatchCache,
};

pub use crate::compact_cf_weights::CF_VALUE_SIDE_DIM as CF_RAW_VALUE_SIDE_DIM;

#[allow(dead_code)]
#[inline(always)]
fn relu(x: f32) -> f32 {
    x.max(0.0)
}

// =========================================================================
// 1. Sound Interior No-Op Mask (`depth >= 1`)
// =========================================================================

#[inline]
fn compact_foe_has_residual(cb: &CompactBattle, table: &MatchTable, side: usize) -> bool {
    let opp = 1 - side;
    let d_slot = cb.sides[opp].active_idx as usize;
    if d_slot >= 3 || (cb.sides[opp].alive_mask & (1 << d_slot)) == 0 {
        return false;
    }
    let idx = opp * 3 + d_slot;
    let foe = &cb.mons[idx];
    if foe.hp() <= 0 {
        return false;
    }
    let st = foe.status_raw();
    if st == Status::Psn as u8 || st == Status::Tox as u8 || st == Status::Brn as u8 {
        return true;
    }
    if (foe.vol_flags & (vol_bit::CURSE | vol_bit::LEECH_SEED)) != 0 || foe.partially_trapped() {
        return true;
    }
    if (foe.vol_flags & vol_bit::NIGHTMARE) != 0
        && (st == Status::Slp as u8
            || (table.ruleset.is_castle()
                && (foe.ext_flags & ext_vol_bit::MIRACLE_NIGHTMARE) != 0))
    {
        return true;
    }
    cb.weather_turns > 0
        && cb.weather_kind == CompactWeather::Sandstorm
        && (table.mons[idx].type_mask & table.sandstorm_immune_mask) == 0
}

#[inline]
fn compact_wait_exempt(cb: &CompactBattle, table: &MatchTable, side: usize) -> bool {
    let opp = 1 - side;
    let a_slot = cb.sides[side].active_idx as usize;
    let d_slot = cb.sides[opp].active_idx as usize;
    if a_slot >= 3 || d_slot >= 3 {
        return true;
    }
    let a_idx = side * 3 + a_slot;
    let d_idx = opp * 3 + d_slot;
    let me = &cb.mons[a_idx];
    let foe = &cb.mons[d_idx];
    let foe_alive = (cb.sides[opp].alive_mask & (1 << d_slot)) != 0 && foe.hp() > 0;

    if (me.vol_flags & vol_bit::ENCORE) != 0
        && ((me.vol_flags & vol_bit::SUBSTITUTE) != 0
            || me.boosts.iter().take(5).any(|&b| b > 0)
            || (foe_alive && foe.is_trapped()))
    {
        return true;
    }
    if foe_alive && (foe.vol_flags & vol_bit::DESTINY_BOND) != 0 {
        return true;
    }
    if foe_alive && (foe.vol_flags & vol_bit::PERISH_SONG) != 0 && foe.perish_turns() == 1 {
        return true;
    }
    if compact_foe_has_residual(cb, table, side) {
        return true;
    }
    if me.hp() > 0
        && me.hp() < table.mons[a_idx].maxhp
        && table.item_spec(me.item).is_leftovers
        && foe_alive
    {
        let fst = foe.status_raw();
        if fst == Status::Slp as u8 || fst == Status::Frz as u8 {
            return true;
        }
        let n_fm = table.mons[d_idx].num_moves as usize;
        for m in 0..n_fm {
            if foe.pp[m] > 0
                && matches!(
                    table.move_specs[d_idx][m].special_kind,
                    SpecialMoveKind::Counter | SpecialMoveKind::MirrorCoat
                )
            {
                return true;
            }
        }
    }
    false
}

#[inline(always)]
fn mon_immune_to_type(table: &MatchTable, mon_idx: usize, move_type: u8) -> bool {
    move_type < 20 && table.mons[mon_idx].type_eff[move_type as usize] == -9
}

/// Strictly sound turn-order-independent interior no-op bitmask for `CompactBattle` (`depth >= 1`).
/// Bit `i` is `1` iff `acts[i]` is proven useless/self-forfeiting in this determinized state.
/// Never masks all legal actions (returns `0` if every action would be masked).
#[inline]
pub fn compact_interior_noop_mask(
    cb: &CompactBattle,
    table: &MatchTable,
    side: usize,
    acts: &[u8],
    n_acts: usize,
) -> u8 {
    if n_acts <= 1 || cb.sides[side].request != 1 {
        return 0;
    }
    let opp = 1 - side;
    let a_slot = cb.sides[side].active_idx as usize;
    let d_slot = cb.sides[opp].active_idx as usize;
    if a_slot >= 3 || d_slot >= 3 {
        return 0;
    }
    let a_idx = side * 3 + a_slot;
    let d_idx = opp * 3 + d_slot;
    if cb.is_forced_struggle(table, side) {
        return 0;
    }
    let me = &cb.mons[a_idx];
    let foe = &cb.mons[d_idx];
    let maxhp = table.mons[a_idx].maxhp.max(1);
    let my_alive = cb.sides[side].alive_mask.count_ones();
    let opp_alive = cb.sides[opp].alive_mask.count_ones();
    let is_castle = table.ruleset.is_castle();
    let wait_ex = compact_wait_exempt(cb, table, side);

    let foe_alive = (cb.sides[opp].alive_mask & (1 << d_slot)) != 0 && foe.hp() > 0;
    let sleep_clause_on = (cb.clause_flags & 1) != 0 || is_castle;

    let mut foe_has_sleep_move = false;
    let mut foe_has_rapid_spin = false;
    let mut foe_has_heal_bell = false;
    let mut foe_can_uncap_boost = false;
    let mut foe_has_pain_split = false;
    let mut foe_has_dmg_move = false;
    let mut foe_has_prio_dmg = false;

    // Scan foe active moves once (when wait_ex is true, only HealBell matters for rule 2 on PS).
    if foe_alive && (!wait_ex || (sleep_clause_on && !is_castle)) {
        let n_fm = (table.mons[d_idx].num_moves as usize).min(4);
        for m in 0..n_fm {
            if foe.pp[m] == 0 {
                continue;
            }
            let fms = &table.move_specs[d_idx][m];
            if fms.special_kind == SpecialMoveKind::HealBell {
                foe_has_heal_bell = true;
            }
            if wait_ex {
                continue;
            }
            if fms.primary_status == Status::Slp as u8 {
                foe_has_sleep_move = true;
            }
            if fms.special_kind == SpecialMoveKind::RapidSpin {
                foe_has_rapid_spin = true;
            }
            if fms.special_kind == SpecialMoveKind::Haze
                || (!fms.boosts_self && fms.boosts.iter().any(|&(st_i, d)| st_i < 7 && d < 0))
                || ((fms.sec_boost.0 & 0x80) == 0 && (fms.sec_boost.0 & 0x7F) < 7 && fms.sec_boost.1 < 0)
            {
                foe_can_uncap_boost = true;
            }
            if !foe.is_slot_disabled(m) {
                if fms.special_kind == SpecialMoveKind::PainSplit {
                    foe_has_pain_split = true;
                }
                if !fms.is_status {
                    if fms.base_power > 0 {
                        foe_has_dmg_move = true;
                    }
                    if fms.priority > 0 {
                        foe_has_prio_dmg = true;
                    }
                }
            }
        }
    }

    // Check living foe bench mons for sleep & Heal Bell (skip active d_slot already scanned above).
    let mut foe_bench_asleep = false;
    if sleep_clause_on && (!is_castle || !wait_ex) {
        let opp_mask = cb.sides[opp].alive_mask;
        for slot in 0..3usize {
            if slot == d_slot || (opp_mask & (1 << slot)) == 0 {
                continue;
            }
            let idx = opp * 3 + slot;
            let m = &cb.mons[idx];
            if m.hp() <= 0 {
                continue;
            }
            if m.status_raw() == Status::Slp as u8 {
                foe_bench_asleep = true;
            }
            if !foe_has_heal_bell {
                let nm = (table.mons[idx].num_moves as usize).min(4);
                for mi in 0..nm {
                    if m.pp[mi] > 0 && table.move_specs[idx][mi].special_kind == SpecialMoveKind::HealBell
                    {
                        foe_has_heal_bell = true;
                        break;
                    }
                }
            }
        }
    }

    let me_has_sub = (me.vol_flags & vol_bit::SUBSTITUTE) != 0;
    let me_st = me.status_raw();
    let me_waking_or_awake = me_st != Status::Slp as u8 || me.status_counter() <= 1;
    let mut me_has_heal_berry = false;
    let mut me_is_ghost = false;
    let mut castle_spin_util = false;
    let mut foe_foresight = false;
    let mut foe_may_break_sub_first = false;
    if !wait_ex {
        let me_item = table.item_spec(me.item);
        me_has_heal_berry = me_item.is_goldberry || me_item.is_berry_juice || me_item.is_berry;
        me_is_ghost = (table.mons[a_idx].type_mask & (1u32 << (table.ghost_type & 31))) != 0;
        castle_spin_util = is_castle
            && ((cb.sides[side].side_flags & 0x03) != 0
                || (me.vol_flags & vol_bit::LEECH_SEED) != 0
                || me.partially_trapped());
        foe_foresight = foe_alive && (foe.vol_flags & vol_bit::FORESIGHT) != 0;
        if me_has_sub && foe_has_dmg_move {
            foe_may_break_sub_first = true;
            if !foe_has_prio_dmg && !table.item_spec(foe.item).is_quick_claw {
                let my_spd = effective_speed(cb, table, side, a_slot);
                let foe_spd = effective_speed(cb, table, opp, d_slot);
                if my_spd > foe_spd {
                    foe_may_break_sub_first = false;
                }
            }
        }
    }

    let mut mask = 0u8;
    let num_my_moves = (table.mons[a_idx].num_moves as usize).min(4);
    for i in 0..n_acts.min(7) {
        let act = acts[i];
        if act >= 4 {
            continue;
        }
        let m_slot = act as usize;
        if m_slot >= num_my_moves {
            continue;
        }
        let ms = &table.move_specs[a_idx][m_slot];

        // 1. Unconditional last-mon Self-KO forfeit (even under wait_exempt).
        if my_alive <= 1 && ms.is_selfdestruct {
            mask |= 1u8 << i;
            continue;
        }
        // 2. Sleep Clause forfeit/fail against living sleeping bench mon (runs BEFORE wait_exempt
        //    on PS since inflicting sleep forfeits the game; final all-masked guard preserves safety).
        if sleep_clause_on
            && ms.primary_status == Status::Slp as u8
            && foe_bench_asleep
            && !foe_has_heal_bell
            && (is_castle || cb.sides[opp].safeguard_turns == 0)
            && (!is_castle || !wait_ex)
        {
            mask |= 1u8 << i;
            continue;
        }
        if wait_ex {
            continue;
        }

        // 3. Frozen or safely-awake Sleep Talk / Snore (never mask awake when foe has a sleep move).
        if ms.is_sleep_usable {
            if me_st == Status::Frz as u8
                || (me_waking_or_awake
                    && ((me_st != Status::None as u8 && me_st != Status::Slp as u8)
                        || me_has_sub
                        || cb.sides[side].safeguard_turns > 0
                        || !foe_has_sleep_move))
            {
                mask |= 1u8 << i;
                continue;
            }
        }

        // 4. Side conditions already active / Baton Pass on last mon / Phaze vs last foe / DBond on last mon.
        match ms.special_kind {
            SpecialMoveKind::Reflect if cb.sides[side].reflect_turns > 0 => {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::LightScreen if cb.sides[side].lightscreen_turns > 0 => {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::Safeguard if cb.sides[side].safeguard_turns > 0 => {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::Spikes
                if (cb.sides[opp].side_flags & 0x03) >= 1 && !foe_has_rapid_spin =>
            {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::BatonPass if my_alive <= 1 => {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::Phaze if opp_alive <= 1 => {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::DestinyBond if my_alive <= 1 => {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::BellyDrum
                if (me.boosts[0] >= 6 && !foe_can_uncap_boost)
                    || (!me_has_heal_berry
                        && !foe_has_pain_split
                        && (me.hp() as i32) * 16 <= (maxhp as i32) * 7) =>
            {
                mask |= 1u8 << i;
                continue;
            }
            SpecialMoveKind::Curse
                if !me_is_ghost
                    && !foe_can_uncap_boost
                    && me.boosts[0] >= 6
                    && me.boosts[1] >= 6
                    && me.boosts[4] <= -6 =>
            {
                mask |= 1u8 << i;
                continue;
            }
            _ => {}
        }

        // 5. Substitute already up (only when foe cannot break it first) or safely below HP-bucket-4 boundary.
        if ms.is_substitute
            && ((me_has_sub && !foe_may_break_sub_first)
                || maxhp <= 1
                || (!me_has_heal_berry
                    && !foe_has_pain_split
                    && (me.hp() as i32) * 16 <= (maxhp as i32) * 3))
        {
            mask |= 1u8 << i;
            continue;
        }

        // 6. Pure self-boost already capped at +6 (only when active foe cannot Haze/drop stats).
        if ms.is_status
            && ms.boosts_self
            && !foe_can_uncap_boost
            && !matches!(
                ms.special_kind,
                SpecialMoveKind::DefenseCurl | SpecialMoveKind::Minimize | SpecialMoveKind::Curse
            )
        {
            let mut any_b = false;
            let mut all_capped = true;
            for &(st_i, delta) in &ms.boosts {
                if st_i < 7 && delta != 0 {
                    any_b = true;
                    if delta <= 0 || me.boosts[st_i as usize] < 6 {
                        all_capped = false;
                        break;
                    }
                }
            }
            if any_b && all_capped {
                mask |= 1u8 << i;
                continue;
            }
        }

        // 7. Universally type-immune damaging move (EVERY living foe mon is immune).
        if !ms.is_status
            && !ms.ignore_immunity
            && !ms.is_selfdestruct
            && ms.base_power > 0
            && !foe_foresight
            && !(ms.special_kind == SpecialMoveKind::RapidSpin && castle_spin_util)
        {
            let mut any_foe = false;
            let mut all_immune = true;
            for slot in 0..3usize {
                if (cb.sides[opp].alive_mask & (1 << slot)) == 0 {
                    continue;
                }
                let f_idx = opp * 3 + slot;
                if cb.mons[f_idx].hp() <= 0 {
                    continue;
                }
                any_foe = true;
                if !mon_immune_to_type(table, f_idx, ms.move_type) {
                    all_immune = false;
                    break;
                }
            }
            if any_foe && all_immune {
                mask |= 1u8 << i;
                continue;
            }
        }
    }

    let all_bits = ((1u16 << n_acts.min(7)) - 1) as u8;
    if (mask & all_bits) == all_bits {
        0
    } else {
        mask
    }
}

// =========================================================================
// 2. Interior Policy Prior (`policy-v9`: `R5` 196-Rule Base + Sparse `32->16` Δ)
// =========================================================================

pub use crate::interior_policy::policy_priors_both;

// =========================================================================
// 7. Direct Raw-Board 0-ULP Antisymmetric Siamese NNUE (`CF-V_net`, 128/side)
//    Zero `FastGolf` / Zero `Blindspot` calls; <= 0.85 us/leaf!
// =========================================================================

#[derive(Clone, Copy)]
struct RawLeafMonMeta {
    ispec: &'static nc2000_engine::compact::CompactItemSpec,
    hp_f: f32,
    inv_maxhp: f32,
    inv_hp: f32,
    att_cache_ok: bool,
    def_cache_ok: bool,
    def_has_sub: bool,
    has_boosts: bool,
    att_burned: bool,
}

/// Fast O(1) pair query for `extract_raw_value_features` using hoisted per-mon metadata:
/// returns `(best_non_boom_dmg_vs_maxhp, best_non_boom_dmg_vs_curhp, ohko_prob, boom_dmg_vs_maxhp)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fast_raw_pair_stats_hoisted(
    cb: &CompactBattle,
    table: &MatchTable,
    cview: Option<&CacheView<'_>>,
    att_meta: &RawLeafMonMeta,
    def_meta: &RawLeafMonMeta,
    weather_active: bool,
    is_castle: bool,
    def_ref: u8,
    def_ls: u8,
    att_side: usize,
    att_slot: usize,
    def_side: usize,
    def_slot: usize,
) -> (f32, f32, f32, f32) {
    let att_idx = att_side * 3 + att_slot;
    let def_hp = def_meta.hp_f;
    if def_hp <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let att_mon = &cb.mons[att_idx];
    let def_mon = &cb.mons[def_side * 3 + def_slot];
    let inv_def_max = def_meta.inv_maxhp;
    let inv_def_hp = def_meta.inv_hp;

    if let Some(cv) = cview {
        if att_meta.att_cache_ok && def_meta.def_cache_ok {
            let ce = cv.pair(att_side, att_slot, def_slot);
            if !ce.any_dynamic_bp
                && !(ce.has_weather_acc && weather_active)
                && !(ce.has_drain && def_meta.def_has_sub)
            {
                let need_scale = att_meta.has_boosts
                    || def_meta.has_boosts
                    || att_meta.att_burned
                    || def_ref > 0
                    || def_ls > 0
                    || weather_active;

                // Fast path when unscaled, no recharge move, and `best_norm_slot` has PP & is not disabled!
                let bns = ce.best_norm_slot as usize;
                if !need_scale
                    && !ce.has_recharge
                    && bns < 4
                    && att_mon.pp[bns] > 0
                    && !att_mon.is_slot_disabled(bns)
                {
                    let mut best_d_max = 0.0f32;
                    let mut best_d_cur = 0.0f32;
                    let mut best_ko = 0.0f32;
                    let mut boom_d = 0.0f32;
                    let md = ce.moves[bns];
                    if md.mean_dmg > 0.0 {
                        best_ko = fast_ko_prob(&md, def_hp) as f32;
                        best_d_max = (md.mean_dmg * inv_def_max).clamp(0.0, 1.5);
                        best_d_cur = (md.mean_dmg * inv_def_hp).clamp(0.0, 1.5);
                        if best_ko < 0.999 && md.p_hit < 0.999 {
                            let nm = (table.mons[att_idx].num_moves as usize).min(4);
                            for m in 0..nm {
                                if m == bns || att_mon.pp[m] == 0 || att_mon.is_slot_disabled(m) {
                                    continue;
                                }
                                let ms = &table.move_specs[att_idx][m];
                                if ms.is_status || ms.is_selfdestruct {
                                    continue;
                                }
                                let md_alt = ce.moves[m];
                                if md_alt.max_norm > 0.0 || md_alt.mean_dmg > 0.0 {
                                    let ko_alt = fast_ko_prob(&md_alt, def_hp) as f32;
                                    if ko_alt > best_ko {
                                        best_ko = ko_alt;
                                    }
                                }
                            }
                        }
                    }
                    let bs = ce.boom_slot as usize;
                    if bs < 4 && att_mon.pp[bs] > 0 && !att_mon.is_slot_disabled(bs) {
                        boom_d = (ce.moves[bs].mean_dmg * inv_def_max).clamp(0.0, 1.5);
                    }
                    return (best_d_max, best_d_cur, best_ko, boom_d);
                }

                let mut best_eff = 0.0f32;
                let mut best_ko = 0.0f32;
                let mut best_boom_mean = 0.0f32;
                let nm = (table.mons[att_idx].num_moves as usize).min(4);
                for m in 0..nm {
                    if att_mon.pp[m] == 0 || att_mon.is_slot_disabled(m) {
                        continue;
                    }
                    let ms = &table.move_specs[att_idx][m];
                    if ms.is_status {
                        continue;
                    }
                    let mut md = ce.moves[m];
                    if md.max_norm <= 0.0 && md.mean_dmg <= 0.0 {
                        continue;
                    }
                    if need_scale {
                        md = scale_cached_move(
                            md,
                            &att_mon.boosts,
                            &def_mon.boosts,
                            att_meta.att_burned,
                            def_ref,
                            def_ls,
                            cb.weather_kind,
                            weather_active,
                            is_castle,
                        );
                    }
                    if ms.is_selfdestruct {
                        if md.mean_dmg > best_boom_mean {
                            best_boom_mean = md.mean_dmg;
                        }
                        continue;
                    }
                    let ko = fast_ko_prob(&md, def_hp) as f32;
                    let eff = if ms.is_recharge && ko < 0.85 {
                        md.mean_dmg * 0.55
                    } else {
                        md.mean_dmg
                    };
                    if eff > best_eff {
                        best_eff = eff;
                    }
                    if ko > best_ko {
                        best_ko = ko;
                    }
                }
                let best_d_max = (best_eff * inv_def_max).clamp(0.0, 1.5);
                let best_d_cur = (best_eff * inv_def_hp).clamp(0.0, 1.5);
                let boom_d = (best_boom_mean * inv_def_max).clamp(0.0, 1.5);
                return (best_d_max, best_d_cur, best_ko, boom_d);
            }
        }
    }

    // Slow fallback when dynamic BP / Foresight / no cache.
    let nm = (table.mons[att_idx].num_moves as usize).min(4);
    let mut best_d_max = 0.0f32;
    let mut best_d_cur = 0.0f32;
    let mut best_ko = 0.0f32;
    let mut boom_d = 0.0f32;
    let hp_frac = (def_hp * inv_def_max).clamp(0.0, 1.0);
    for m in 0..nm {
        if att_mon.pp[m] == 0 || att_mon.is_slot_disabled(m) {
            continue;
        }
        let ms = &table.move_specs[att_idx][m];
        if ms.is_status {
            continue;
        }
        let (frac, _) =
            cb.expected_hit_fraction_with_acc(table, att_side, att_slot, def_side, def_slot, m);
        let dc_raw = frac as f32;
        let dm = (dc_raw * hp_frac).clamp(0.0, 1.5);
        if ms.is_selfdestruct {
            if dm > boom_d {
                boom_d = dm;
            }
            continue;
        }
        let ko = dc_raw.clamp(0.0, 1.0);
        let eff_scale = if ms.is_recharge && ko < 0.85 { 0.55 } else { 1.0 };
        let eff_dm = (dm * eff_scale).clamp(0.0, 1.5);
        let dc = (dc_raw * eff_scale).clamp(0.0, 1.5);
        if eff_dm > best_d_max {
            best_d_max = eff_dm;
        }
        if dc > best_d_cur {
            best_d_cur = dc;
        }
        if ko > best_ko {
            best_ko = ko;
        }
    }
    (best_d_max, best_d_cur, best_ko, boom_d)
}

use crate::tempo::value_role_bit as role_bit;

#[derive(Clone, Copy)]
struct RawMonRoles {
    hpp: f32,
    rpp: f32,
    min_atk_pp: f32,
    tot_pp: f32,
    min_rec_frac: f32,
    flags: u32,
    sum_pp: u16,
    sum_max: u16,
    reversal_slot: u8,
}

impl RawMonRoles {
    #[inline(always)]
    fn flag(&self, bit: u32) -> f32 {
        if (self.flags & bit) != 0 { 1.0 } else { 0.0 }
    }
}

impl Default for RawMonRoles {
    fn default() -> Self {
        Self {
            hpp: 0.0,
            rpp: 0.0,
            min_atk_pp: 0.0,
            tot_pp: 0.0,
            min_rec_frac: 1.0,
            flags: 0,
            sum_pp: 0,
            sum_max: 0,
            reversal_slot: 0xFF,
        }
    }
}

#[inline(always)]
fn extract_mon_roles(
    cb: &CompactBattle,
    table: &MatchTable,
    cview: Option<&CacheView<'_>>,
    side: usize,
    slot: usize,
) -> RawMonRoles {
    let idx = side * 3 + slot;
    let m = &cb.mons[idx];
    let nm = (table.mons[idx].num_moves as usize).min(4);

    // Ultra-fast O(1) cached path (zero `CompactMoveSpec` loads, zero `fdiv`!).
    if let Some(cv) = cview {
        let cm = cv.mon(side, slot);
        let mut sum_pp = 0u32;
        let mut pp_pos_mask = 0u8;
        let mut all_full_pp = true;
        for mi in 0..nm {
            let pp = m.pp[mi];
            let mpp = table.mons[idx].max_pp[mi].max(1);
            sum_pp += u32::from(pp);
            if pp > 0 {
                pp_pos_mask |= 1u8 << mi;
            }
            if pp < mpp {
                all_full_pp = false;
            }
        }
        let sum_max = u32::from(cm.sum_max_pp);
        let (flags, min_atk_pp, min_rec_frac, tot_pp) = if all_full_pp {
            // Common fast path (~65% of mons): every move has `pp >= max_pp`!
            (
                cm.full_value_roles,
                if cm.atk_mask != 0 { 1.0 } else { 0.0 },
                1.0f32,
                if sum_max > 0 { 1.0 } else { 0.0 },
            )
        } else {
            let mut fl = if cm.rec_mask != 0 {
                role_bit::ANY_REC
            } else {
                0
            };
            let mut min_atk = 1.0f32;
            let mut min_rec = 1.0f32;
            if pp_pos_mask == cm.full_pp_mask {
                fl = cm.full_value_roles;
            } else {
                for mi in 0..nm {
                    if (pp_pos_mask & (1u8 << mi)) != 0 {
                        fl |= cm.move_value_roles[mi];
                    }
                }
            }
            for mi in 0..nm {
                let bit = 1u8 << mi;
                let pp = m.pp[mi];
                let mpp = table.mons[idx].max_pp[mi].max(1);
                if pp < mpp {
                    let frac = f32::from(pp) * cm.inv_max_pp[mi];
                    if (cm.atk_mask & bit) != 0 {
                        if frac < min_atk {
                            min_atk = frac;
                        }
                    } else if (cm.rec_mask & bit) != 0 && frac < min_rec {
                        min_rec = frac;
                    }
                }
            }
            (
                fl,
                if cm.atk_mask != 0 {
                    min_atk.clamp(0.0, 1.0)
                } else {
                    0.0
                },
                min_rec,
                if sum_max > 0 {
                    if sum_pp >= sum_max {
                        1.0
                    } else {
                        (sum_pp as f32 * cm.inv_sum_max_pp).clamp(0.0, 1.0)
                    }
                } else {
                    0.0
                },
            )
        };
        let hpp = if (cm.half_heal_slot as usize) < 4 {
            (f32::from(m.pp[cm.half_heal_slot as usize]) * (1.0 / 16.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rpp = if (cm.rest_slot as usize) < 4 {
            (f32::from(m.pp[cm.rest_slot as usize]) * (1.0 / 10.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let reversal_slot = if (cm.reversal_slot as usize) < 4
            && (pp_pos_mask & (1u8 << cm.reversal_slot)) != 0
            && !m.is_slot_disabled(cm.reversal_slot as usize)
        {
            cm.reversal_slot
        } else {
            0xFF
        };
        return RawMonRoles {
            hpp,
            rpp,
            min_atk_pp,
            tot_pp,
            min_rec_frac,
            flags,
            sum_pp: sum_pp as u16,
            sum_max: cm.sum_max_pp,
            reversal_slot,
        };
    }

    extract_mon_roles_uncached(cb, table, idx, nm)
}

#[cold]
#[inline(never)]
fn extract_mon_roles_uncached(
    cb: &CompactBattle,
    table: &MatchTable,
    idx: usize,
    nm: usize,
) -> RawMonRoles {
    let m = &cb.mons[idx];
    let mut r = RawMonRoles::default();
    let mut sum_pp = 0u32;
    let mut sum_max = 0u32;
    let mut min_atk = 1.0f32;
    let mut any_atk = false;
    let is_g = (table.mons[idx].type_mask & (1u32 << (table.ghost_type & 31))) != 0;

    for mi in 0..nm {
        let pp = m.pp[mi];
        let mpp = table.mons[idx].max_pp[mi].max(1);
        sum_pp += u32::from(pp);
        sum_max += u32::from(mpp);
        let ms = &table.move_specs[idx][mi];
        if !ms.is_status && !ms.is_selfdestruct {
            any_atk = true;
            if pp < mpp {
                let frac = f32::from(pp) / f32::from(mpp);
                if frac < min_atk {
                    min_atk = frac;
                }
            }
        } else if ms.is_rest || ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal {
            r.flags |= role_bit::ANY_REC;
            if pp < mpp {
                let rf = f32::from(pp) / f32::from(mpp);
                if rf < r.min_rec_frac {
                    r.min_rec_frac = rf;
                }
            }
        }
        if pp == 0 {
            continue;
        }
        if ms.is_selfdestruct {
            r.flags |= role_bit::BOOM;
        }
        if matches!(
            ms.special_kind,
            SpecialMoveKind::Counter | SpecialMoveKind::MirrorCoat | SpecialMoveKind::Pursuit
        ) {
            r.flags |= role_bit::CNT_PURS | role_bit::DISRUPT;
        }
        if ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal {
            r.hpp = r.hpp.max(f32::from(pp));
        }
        if ms.is_rest {
            r.rpp = r.rpp.max(f32::from(pp));
        }
        if ms.special_kind == SpecialMoveKind::SleepTalk {
            r.flags |= role_bit::ST;
        }
        if ms.special_kind == SpecialMoveKind::HealBell {
            r.flags |= role_bit::HB;
        }
        if (ms.special_kind == SpecialMoveKind::Curse && !is_g)
            || ms.special_kind == SpecialMoveKind::BellyDrum
            || (ms.is_status
                && ms.boosts_self
                && ms.boosts.iter().any(|&(st_i, d)| st_i < 5 && d > 0))
        {
            r.flags |= role_bit::SETUP;
        }
        if ms.special_kind == SpecialMoveKind::Phaze {
            r.flags |= role_bit::PHAZE | role_bit::TRUE_PHAZE;
        } else if ms.special_kind == SpecialMoveKind::Haze {
            r.flags |= role_bit::PHAZE;
        }
        if matches!(
            ms.primary_status,
            s if s == Status::Par as u8 || s == Status::Slp as u8 || s == Status::Tox as u8
        )
            || matches!(
                ms.special_kind,
                SpecialMoveKind::Encore | SpecialMoveKind::MeanLook | SpecialMoveKind::PerishSong
            )
        {
            r.flags |= role_bit::DISRUPT;
        }
        match ms.special_kind {
            SpecialMoveKind::Spikes => r.flags |= role_bit::SPIKES,
            SpecialMoveKind::RapidSpin => r.flags |= role_bit::SPIN,
            SpecialMoveKind::BatonPass => r.flags |= role_bit::BP,
            SpecialMoveKind::DestinyBond => r.flags |= role_bit::DBOND,
            SpecialMoveKind::FlailReversal => {
                if r.reversal_slot == 0xFF && !m.is_slot_disabled(mi) {
                    r.reversal_slot = mi as u8;
                }
            }
            SpecialMoveKind::Reflect
            | SpecialMoveKind::LightScreen
            | SpecialMoveKind::Safeguard
            | SpecialMoveKind::Sandstorm
            | SpecialMoveKind::RainDance
            | SpecialMoveKind::SunnyDay => r.flags |= role_bit::WEATHER_OR_SCREEN,
            _ => {}
        }
        if ms.primary_status == Status::Slp as u8 {
            r.flags |= role_bit::SLEEP;
        } else if ms.primary_status == Status::Par as u8
            || ms.primary_status == Status::Tox as u8
        {
            r.flags |= role_bit::PAR_TOX;
        }
        if (ms.primary_vol & vol_bit::LEECH_SEED) != 0 {
            r.flags |= role_bit::LEECH_SEED;
        }
        if ms.is_endure {
            r.flags |= role_bit::ENDURE;
        }
    }
    r.sum_pp = sum_pp as u16;
    r.sum_max = sum_max as u16;
    r.hpp = (r.hpp * (1.0 / 16.0)).clamp(0.0, 1.0);
    r.rpp = (r.rpp * (1.0 / 10.0)).clamp(0.0, 1.0);
    r.min_atk_pp = if any_atk { min_atk.clamp(0.0, 1.0) } else { 0.0 };
    r.tot_pp = if sum_max > 0 {
        if sum_pp >= sum_max {
            1.0
        } else {
            (sum_pp as f32 / sum_max as f32).clamp(0.0, 1.0)
        }
    } else {
        0.0
    };
    r
}

/// O(1) max 200-BP low-HP Flail/Reversal threat vs all living opposing mons (clamped `[0.0, 1.5]`).
/// Only executes when `rev_slot < 4` (zero cost for the ~98% of mons without Flail/Reversal).
#[inline]
fn reversal_threat_200bp(
    cb: &CompactBattle,
    table: &MatchTable,
    side: usize,
    slot: usize,
    rev_slot: u8,
    alive_opp: &[bool; 3],
) -> f32 {
    let rs = rev_slot as usize;
    if rs >= 4 {
        return 0.0;
    }
    let att_idx = side * 3 + slot;
    let opp = 1 - side;
    let att_mon = &cb.mons[att_idx];
    let att_spec = &table.mons[att_idx];
    let ms = &table.move_specs[att_idx][rs];
    let is_castle = table.ruleset.is_castle();
    let mut atk = cb.mon_stat(table, side, slot, 0, false, false);
    let att_is_active = cb.sides[side].active_idx as usize == slot;
    if !is_castle && !att_is_active && att_mon.status_raw() == Status::Brn as u8 {
        atk = (atk / 2).max(1);
    }
    let ispec = table.item_spec(att_mon.item);
    let boost_type = if is_castle { ispec.castle_boost_type } else { ispec.boost_type };
    let has_type_boost = ms.move_type != NO_TYPE_ID && boost_type == ms.move_type;

    let mut best = 0.0f32;
    for e in 0..3usize {
        if !alive_opp[e] {
            continue;
        }
        let def_idx = opp * 3 + e;
        let def_spec = &table.mons[def_idx];
        let foresight = (cb.mons[def_idx].vol_flags & vol_bit::FORESIGHT) != 0;
        let (type_mod, is_immune) = table.effectiveness_ext(ms.move_type, def_spec, foresight);
        if is_immune {
            continue;
        }
        let def = cb.mon_stat(table, opp, e, 1, false, false);
        let raw = get_damage_base_branchless(
            att_spec.level as i32,
            200,
            atk,
            def,
            true,
            false,
            false,
            has_type_boost,
            CompactWeather::None,
            false,
            false,
            false,
            ms.move_type,
            att_spec.type_mask,
            type_mod,
            false,
        );
        let frac = (raw as f32 / def_spec.maxhp.max(1) as f32).clamp(0.0, 1.5);
        if frac > best {
            best = frac;
        }
    }
    best
}

/// Extract strictly 0-ULP side-swap symmetric & 0-ULP bench-permutation invariant direct raw-board
/// value features `(x0[192], x1[192])` with ZERO `FastGolf` / ZERO `Blindspot` calls.
/// Channels `0..144` are bit-identical to `CF-V_net v2`; channels `144..192` add bench roles/items/speed,
/// active items/moves (`Focus Band`, `BrightPowder`, `Scope Lens`, `Destiny Bond`, `Leech Seed`,
/// `Endure`, 200-BP `Flail/Reversal`, weather/screen), and Turn-1 team interactions.
#[inline]
pub fn extract_raw_value_features(
    cb: &CompactBattle,
    table: &MatchTable,
    cache: Option<&TempoMatchCache>,
) -> ([f32; CF_VALUE_SIDE_DIM], [f32; CF_VALUE_SIDE_DIM]) {
    let view_opt = cache.and_then(|c| c.view_for(cb));
    let cview = view_opt.as_ref();
    let weather_active = cb.weather_turns > 0
        && matches!(cb.weather_kind, CompactWeather::Rain | CompactWeather::Sun);
    let is_castle = table.ruleset.is_castle();
    let fly_bit = 1u32 << (table.flying_type & 31);

    let mut alive = [[false; 3]; 2];
    let mut alive_cnt = [0u32; 2];
    let mut grounded_cnt = [0u32; 2];
    let mut side_has_asleep = [false; 2];
    let mut speeds = [[0i32; 3]; 2];
    let mut roles = [[RawMonRoles::default(); 3]; 2];
    let default_ispec = table.item_spec(0);
    let mut meta = [[RawLeafMonMeta {
        ispec: default_ispec,
        hp_f: 0.0,
        inv_maxhp: 1.0,
        inv_hp: 0.0,
        att_cache_ok: false,
        def_cache_ok: false,
        def_has_sub: false,
        has_boosts: false,
        att_burned: false,
    }; 3]; 2];

    for s in 0..2usize {
        let mask = cb.sides[s].alive_mask;
        let act_slot = cb.sides[s].active_idx as usize;
        alive_cnt[s] = mask.count_ones();
        for sl in 0..3usize {
            let idx = s * 3 + sl;
            let mon = &cb.mons[idx];
            let hp = mon.hp();
            let ok = (mask & (1 << sl)) != 0 && hp > 0;
            alive[s][sl] = ok;
            if ok {
                if (table.mons[idx].type_mask & fly_bit) == 0 {
                    grounded_cnt[s] += 1;
                }
                let st = mon.status_raw();
                if st == Status::Slp as u8 {
                    side_has_asleep[s] = true;
                }
                speeds[s][sl] = effective_speed(cb, table, s, sl);
                roles[s][sl] = extract_mon_roles(cb, table, cview, s, sl);

                let ispec = table.item_spec(mon.item);
                let maxhp = table.mons[idx].maxhp.max(1);
                let maxhp_f = maxhp as f32;
                let hp_f = hp as f32;
                let is_active = act_slot == sl;
                let (inv_maxhp, item_ok) = if let Some(cv) = cview {
                    let cm = cv.mon(s, sl);
                    (cm.inv_maxhp_f32, cm.item_matches_init(ispec))
                } else {
                    (1.0 / maxhp_f, false)
                };
                let inv_hp = if hp == maxhp { inv_maxhp } else { 1.0 / hp_f };
                let att_cache_ok = item_ok
                    && (mon.ext_flags
                        & (ext_vol_bit::FOCUS_ENERGY
                            | ext_vol_bit::LOCK_ON
                            | ext_vol_bit::DEFENSE_CURL
                            | ext_vol_bit::TRANSFORMED
                            | ext_vol_bit::RAGE))
                        == 0;
                let def_cache_ok = item_ok
                    && (mon.vol_flags & vol_bit::FORESIGHT) == 0
                    && (mon.ext_flags
                        & (ext_vol_bit::MINIMIZE
                            | ext_vol_bit::TRANSFORMED
                            | ext_vol_bit::DIGGING
                            | ext_vol_bit::FLYING))
                        == 0;
                let def_has_sub = is_active && mon.sub_hp() > 0;
                let has_boosts = mon.boosts != [0; 7];
                let att_burned = st == Status::Brn as u8
                    && (is_castle || !is_active || (mon.vol_flags & vol_bit::BRN_ATK_DROP) != 0);
                meta[s][sl] = RawLeafMonMeta {
                    ispec,
                    hp_f,
                    inv_maxhp,
                    inv_hp,
                    att_cache_ok,
                    def_cache_ok,
                    def_has_sub,
                    has_boosts,
                    att_burned,
                };
            }
        }
    }

    let mut pairs = [[[(0.0f32, 0.0f32, 0.0f32, 0.0f32); 3]; 3]; 2];
    for s in 0..2usize {
        let opp = 1 - s;
        let def_ref = cb.sides[opp].reflect_turns;
        let def_ls = cb.sides[opp].lightscreen_turns;
        for a in 0..3usize {
            if !alive[s][a] {
                continue;
            }
            for e in 0..3usize {
                if !alive[opp][e] {
                    continue;
                }
                pairs[s][a][e] = fast_raw_pair_stats_hoisted(
                    cb,
                    table,
                    cview,
                    &meta[s][a],
                    &meta[opp][e],
                    weather_active,
                    is_castle,
                    def_ref,
                    def_ls,
                    s,
                    a,
                    opp,
                    e,
                );
            }
        }
    }

    // 0-ULP canonical bench order per side (independent of FastGolf!).
    let mut ord = [[0usize; 3]; 2];
    for s in 0..2usize {
        let opp = 1 - s;
        let act = (cb.sides[s].active_idx as usize).min(2);
        let mut bench = [0usize; 2];
        let mut nb = 0usize;
        for sl in 0..3usize {
            if sl != act {
                bench[nb] = sl;
                nb += 1;
            }
        }
        let a0 = alive[s][bench[0]];
        let a1 = alive[s][bench[1]];
        if a1 && !a0 {
            bench.swap(0, 1);
        } else if a0 && a1 {
            let bkey = |sl: usize| -> (i32, i32, [i16; 5], i16, u8, u8) {
                let idx = s * 3 + sl;
                let maxhp = table.mons[idx].maxhp.max(1);
                let hp_q = ((cb.mons[idx].hp() as i32) * 10_000) / (maxhp as i32);
                let mut best_d = 0.0f32;
                for e in 0..3usize {
                    if alive[opp][e] && pairs[s][sl][e].0 > best_d {
                        best_d = pairs[s][sl][e].0;
                    }
                }
                let dmg_q = (best_d * 10_000.0) as i32;
                (
                    hp_q,
                    dmg_q,
                    table.mons[idx].stored_stats,
                    maxhp,
                    cb.mons[idx].status_raw(),
                    cb.mons[idx].item,
                )
            };
            if bkey(bench[1]) > bkey(bench[0]) {
                bench.swap(0, 1);
            }
        }
        ord[s] = [act, bench[0], bench[1]];
    }

    // Cross-side mirrored unwalled threat & hardest wall (0-ULP bench-invariant).
    let mut best_unwalled = [0.0f32; 2];
    let mut max_wall_hard_side = [0.0f32; 2];
    for s in 0..2usize {
        let opp = 1 - s;
        let mut max_wh = 0.0f32;
        let mut best_u = 0.0f32;
        for a in 0..3usize {
            if !alive[s][a] {
                continue;
            }
            let mut min_own_d = f32::INFINITY;
            for e in 0..3usize {
                if alive[opp][e] {
                    let d_me = pairs[s][a][e].0;
                    if d_me < min_own_d {
                        min_own_d = d_me;
                    }
                }
            }
            if min_own_d.is_finite() && min_own_d > best_u {
                best_u = min_own_d;
            }
        }
        for e in 0..3usize {
            if !alive[opp][e] {
                continue;
            }
            let mut best_dm = 0.0f32;
            for a in 0..3usize {
                if alive[s][a] {
                    let d_me = pairs[s][a][e].0;
                    if d_me > best_dm {
                        best_dm = d_me;
                    }
                }
            }
            let hard = (1.0 / (best_dm + 0.12)).min(8.0) * (1.0 / 8.0);
            if hard > max_wh {
                max_wh = hard;
            }
        }
        best_unwalled[s] = best_u;
        max_wall_hard_side[s] = max_wh;
    }

    let turn_prog = (cb.turn as f32 * (1.0 / 80.0)).clamp(0.0, 1.5);

    let mut out = ([0.0f32; CF_VALUE_SIDE_DIM], [0.0f32; CF_VALUE_SIDE_DIM]);
    for side in 0..2usize {
        let x: &mut [f32; CF_VALUE_SIDE_DIM] = if side == 0 { &mut out.0 } else { &mut out.1 };
        let opp = 1 - side;
        let act = ord[side][0];
        let opp_act = ord[opp][0];
        let a_idx = side * 3 + act;
        let a_mon = &cb.mons[a_idx];
        let a_ok = alive[side][act];
        let o_ok = alive[opp][opp_act];
        let a_r = &roles[side][act];

        // 1. Active mon (28 floats: 0..28) + Active v3 extra (8 floats: 176..184)
        let mut rec_sum = 0.0f32;
        let mut team_flags = 0u32;
        let mut team_pp_sum = 0u32;
        let mut team_max_sum = 0u32;
        let mut min_rec_frac = 1.0f32;
        let mut safe_sw = 0.0f32;
        let mut min_ratio = 1.0f32;

        if a_ok {
            let am = &meta[side][act];
            let inv_maxhp = am.inv_maxhp;
            let st = a_mon.status_raw();
            let cnt = a_mon.status_counter();
            let ispec = am.ispec;
            rec_sum += a_r.hpp * 16.0 + 2.0 * a_r.rpp * 10.0;
            team_flags |= a_r.flags;
            team_pp_sum += u32::from(a_r.sum_pp);
            team_max_sum += u32::from(a_r.sum_max);
            if (a_r.flags & role_bit::ANY_REC) != 0 && a_r.min_rec_frac < min_rec_frac {
                min_rec_frac = a_r.min_rec_frac;
            }
            x[0] = 1.0;
            x[1] = (am.hp_f * inv_maxhp).clamp(0.0, 1.0);
            x[2] = ((a_mon.sub_hp() as f32 * inv_maxhp) * 4.0).clamp(0.0, 1.0);
            x[3] = (expected_sleep_turns(cb, side, act) as f32 * 0.25).clamp(0.0, 1.0);
            x[4] = if st == Status::Par as u8 { 1.0 } else { 0.0 };
            x[5] = if st == Status::Brn as u8 { 1.0 } else { 0.0 };
            x[6] = if st == Status::Psn as u8 { 1.0 } else { 0.0 };
            x[7] = if st == Status::Tox as u8 {
                ((cnt & 0x0F) as f32 + 1.0).min(8.0) * 0.125
            } else {
                0.0
            };
            x[8] = if st == Status::Frz as u8 { 1.0 } else { 0.0 };
            x[9] = (a_mon.boosts[0] as f32 * 0.25).clamp(-1.5, 1.5);
            x[10] = (a_mon.boosts[1] as f32 * 0.25).clamp(-1.5, 1.5);
            x[11] = (a_mon.boosts[2] as f32 * 0.25).clamp(-1.5, 1.5);
            x[12] = (a_mon.boosts[3] as f32 * 0.25).clamp(-1.5, 1.5);
            x[13] = (a_mon.boosts[4] as f32 * 0.25).clamp(-1.5, 1.5);
            x[14] = if ispec.is_leftovers { 1.0 } else { 0.0 };
            x[15] = if ispec.is_mintberry || ispec.is_miracleberry { 1.0 } else { 0.0 };
            x[16] = if ispec.is_goldberry || ispec.is_berry_juice || ispec.is_berry {
                1.0
            } else {
                0.0
            };
            x[17] = if ispec.stat_kind != ItemStatKind::None || ispec.is_stick || ispec.is_lucky_punch
            {
                1.0
            } else {
                0.0
            };
            x[18] = if ispec.is_quick_claw { 1.0 } else { 0.0 };
            x[19] = a_r.hpp;
            x[20] = a_r.rpp;
            x[21] = a_r.min_atk_pp;
            x[22] = a_r.tot_pp;
            x[23] = a_r.flag(role_bit::ST);
            x[24] = if (a_mon.vol_flags & vol_bit::PERISH_SONG) != 0 {
                match a_mon.perish_turns() {
                    1 => 1.0,
                    2 => 0.5,
                    3 => 0.25,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            x[25] = if a_mon.is_trapped() || (a_mon.vol_flags & vol_bit::ENCORE) != 0 {
                1.0
            } else {
                0.0
            };
            x[26] = if (a_mon.vol_flags & vol_bit::DESTINY_BOND) != 0 { 1.0 } else { 0.0 };
            x[27] = if (a_mon.vol_flags & (vol_bit::LEECH_SEED | vol_bit::CURSE | vol_bit::CONFUSION))
                != 0
            {
                1.0
            } else {
                0.0
            };
            // v3 Active extra (8 floats: 176..184)
            x[176] = if ispec.is_focus_band { 1.0 } else { 0.0 };
            x[177] = if ispec.is_brightpowder { 1.0 } else { 0.0 };
            x[178] = if ispec.is_scope_lens { 1.0 } else { 0.0 };
            x[179] = a_r.flag(role_bit::DBOND);
            x[180] = a_r.flag(role_bit::LEECH_SEED);
            x[181] = a_r.flag(role_bit::ENDURE);
            x[182] = reversal_threat_200bp(cb, table, side, act, a_r.reversal_slot, &alive[opp]);
            x[183] = a_r.flag(role_bit::WEATHER_OR_SCREEN);
        }

        // 2. Canonical Bench 1 & 2 (2 * 20 = 40 floats: 28..68) + v3 Bench extra (2 * 16 = 32 floats: 144..176)
        for bi in 0..2usize {
            let base = 28 + bi * 20;
            let v3_base = 144 + bi * 16;
            let sl = ord[side][bi + 1];
            if !alive[side][sl] {
                continue;
            }
            let idx = side * 3 + sl;
            let m = &cb.mons[idx];
            let mm = &meta[side][sl];
            let inv_maxhp = mm.inv_maxhp;
            let ehp = entry_hp(cb, table, side, sl).max(0) as f32;
            let ehp_frac = (ehp * inv_maxhp).clamp(0.0, 1.0);
            let st = m.status_raw();
            let ispec = mm.ispec;
            let mr = &roles[side][sl];
            rec_sum += mr.hpp * 16.0 + 2.0 * mr.rpp * 10.0;
            team_flags |= mr.flags;
            team_pp_sum += u32::from(mr.sum_pp);
            team_max_sum += u32::from(mr.sum_max);
            if (mr.flags & role_bit::ANY_REC) != 0 && mr.min_rec_frac < min_rec_frac {
                min_rec_frac = mr.min_rec_frac;
            }
            if o_ok && ehp_frac > 0.05 {
                let f_dm = pairs[opp][opp_act][sl].0;
                let ratio = (f_dm / ehp_frac).clamp(0.0, 1.5);
                if ratio < 0.45 {
                    safe_sw += 1.0;
                }
                if ratio < min_ratio {
                    min_ratio = ratio;
                }
            }
            x[base] = 1.0;
            x[base + 1] = (mm.hp_f * inv_maxhp).clamp(0.0, 1.0);
            x[base + 2] = ehp_frac;
            x[base + 3] = (expected_sleep_turns(cb, side, sl) as f32 * 0.25).clamp(0.0, 1.0);
            x[base + 4] = if st == Status::Par as u8 { 1.0 } else { 0.0 };
            x[base + 5] = if st == Status::Brn as u8 { 1.0 } else { 0.0 };
            x[base + 6] = if st == Status::Psn as u8 || st == Status::Tox as u8 {
                1.0
            } else {
                0.0
            };
            x[base + 7] = if st == Status::Frz as u8 { 1.0 } else { 0.0 };
            x[base + 8] = if ispec.is_leftovers { 1.0 } else { 0.0 };
            x[base + 9] = if ispec.is_mintberry
                || ispec.is_miracleberry
                || ispec.is_goldberry
                || ispec.is_berry_juice
                || ispec.is_quick_claw
            {
                1.0
            } else {
                0.0
            };
            x[base + 10] = mr.hpp;
            x[base + 11] = mr.rpp;
            x[base + 12] = mr.min_atk_pp;
            x[base + 13] = mr.tot_pp;
            x[base + 14] = mr.flag(role_bit::ST);
            x[base + 15] = mr.flag(role_bit::HB);
            x[base + 16] = mr.flag(role_bit::BOOM);
            x[base + 17] = mr.flag(role_bit::SETUP);
            x[base + 18] = mr.flag(role_bit::PHAZE);
            x[base + 19] = mr.flag(role_bit::DISRUPT);

            // v3 Bench extra (16 floats per bench slot: 144..160 and 160..176)
            x[v3_base] = mr.flag(role_bit::SPIKES);
            x[v3_base + 1] = mr.flag(role_bit::SPIN);
            x[v3_base + 2] = mr.flag(role_bit::BP);
            x[v3_base + 3] = mr.flag(role_bit::SLEEP);
            x[v3_base + 4] = mr.flag(role_bit::PAR_TOX);
            x[v3_base + 5] = mr.flag(role_bit::DBOND);
            x[v3_base + 6] = mr.flag(role_bit::LEECH_SEED);
            x[v3_base + 7] = mr.flag(role_bit::ENDURE);
            x[v3_base + 8] = reversal_threat_200bp(cb, table, side, sl, mr.reversal_slot, &alive[opp]);
            x[v3_base + 9] = mr.flag(role_bit::WEATHER_OR_SCREEN);
            x[v3_base + 10] = if ispec.is_mintberry || ispec.is_miracleberry { 1.0 } else { 0.0 };
            x[v3_base + 11] = if ispec.is_goldberry || ispec.is_berry_juice || ispec.is_berry {
                1.0
            } else {
                0.0
            };
            x[v3_base + 12] = if ispec.is_focus_band { 1.0 } else { 0.0 };
            x[v3_base + 13] = if ispec.is_brightpowder || ispec.is_scope_lens || ispec.is_quick_claw {
                1.0
            } else {
                0.0
            };
            x[v3_base + 14] = if ispec.is_berserk_gene { 1.0 } else { 0.0 };
            x[v3_base + 15] = (f32::from(table.mons[idx].stored_stats[4]) * (1.0 / 350.0)).clamp(0.0, 2.0);
        }

        // 3. Ordered 3x3 Matchup Tensor (9 * 5 = 45 floats: 68..113)
        let my_alive_cnt = alive_cnt[side];
        let opp_alive_cnt = alive_cnt[opp];
        let mut off = 68usize;
        for i in 0..3usize {
            let a = ord[side][i];
            if !alive[side][a] {
                off += 15;
                continue;
            }
            let sa = speeds[side][a];
            for j in 0..3usize {
                let e = ord[opp][j];
                if alive[opp][e] {
                    let (dm, dc, ko, _) = pairs[side][a][e];
                    let se = speeds[opp][e];
                    let scmp = if sa > se { 1.0 } else if sa < se { -1.0 } else { 0.0 };
                    let er = &roles[opp][e];
                    let e_lefties = meta[opp][e].ispec.is_leftovers;
                    let walls = if er.hpp > 0.0 && dm < 0.45 {
                        1.0
                    } else if er.rpp > 0.0 && dm < 0.38 {
                        0.7
                    } else if e_lefties && dm < 0.22 {
                        0.4
                    } else {
                        0.0
                    };
                    x[off] = dm;
                    x[off + 1] = dc;
                    x[off + 2] = ko;
                    x[off + 3] = scmp;
                    x[off + 4] = walls;
                }
                off += 5;
            }
        }

        // 4. Global Side Summary (15 floats: 113..128)
        let opp_grounded = grounded_cnt[opp];
        let mut max_boom_vs_act = 0.0f32;
        if my_alive_cnt >= 2 && o_ok {
            for a in 0..3usize {
                if alive[side][a] && pairs[side][a][opp_act].3 > max_boom_vs_act {
                    max_boom_vs_act = pairs[side][a][opp_act].3;
                }
            }
        }

        x[113] = (my_alive_cnt as f32) * (1.0 / 3.0);
        x[114] = if opp_alive_cnt >= 2 && spikes_layers(cb, opp) > 0 {
            (opp_grounded as f32) * (1.0 / 3.0)
        } else {
            0.0
        };
        x[115] = (cb.sides[side].reflect_turns as f32 * 0.2).clamp(0.0, 1.0);
        x[116] = (cb.sides[side].lightscreen_turns as f32 * 0.2).clamp(0.0, 1.0);
        x[117] = (cb.sides[side].safeguard_turns as f32 * 0.2).clamp(0.0, 1.0);
        x[118] = if side_has_asleep[opp] { 1.0 } else { 0.0 };
        x[119] = if (team_flags & role_bit::HB) != 0 { 1.0 } else { 0.0 };
        x[120] = if a_ok { a_r.flag(role_bit::CNT_PURS) } else { 0.0 };
        x[121] = if a_ok { a_r.flag(role_bit::BOOM) } else { 0.0 };
        x[122] = if a_ok { a_r.flag(role_bit::SETUP) } else { 0.0 };
        x[123] = if a_ok { a_r.flag(role_bit::PHAZE) } else { 0.0 };
        x[124] = max_boom_vs_act;
        x[125] = if rec_sum > 0.0 {
            ((1.0 + rec_sum * 0.125).ln() * 0.25).clamp(0.0, 1.5)
        } else {
            0.0
        };
        x[126] = max_wall_hard_side[side];
        x[127] = turn_prog;

        // 5. v2 High-Signal Mechanical Extension (16 floats: 128..144)
        if a_ok {
            x[128] = a_r.flag(role_bit::BP);
            x[129] = a_r.flag(role_bit::SPIKES);
            x[130] = a_r.flag(role_bit::SPIN);
            x[131] = a_r.flag(role_bit::HB);
            x[132] = a_r.flag(role_bit::SLEEP);
            x[133] = a_r.flag(role_bit::PAR_TOX);

            if o_ok && my_alive_cnt >= 2 {
                x[138] = pairs[side][act][opp_act].3;
            }
            // x[139] is filled after both sides encode as exact mirror of opp's x[72]!
            let st = &table.mons[a_idx].stored_stats;
            x[140] = (f32::from(st[0]) * (1.0 / 350.0)).clamp(0.0, 2.0);
            x[141] = (f32::from(st[1]) * (1.0 / 350.0)).clamp(0.0, 2.0);
            x[142] = (f32::from(st[2]) * (1.0 / 350.0)).clamp(0.0, 2.0);
            x[143] = (f32::from(st[3]) * (1.0 / 350.0)).clamp(0.0, 2.0);
        }

        x[134] = (safe_sw * 0.5).clamp(0.0, 1.0);
        x[135] = (1.0 - min_ratio.min(1.0)).clamp(0.0, 1.0);
        x[136] = if team_max_sum > 0 {
            if team_pp_sum >= team_max_sum {
                1.0
            } else {
                (team_pp_sum as f32 / team_max_sum as f32).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        x[137] = if (team_flags & role_bit::ANY_REC) != 0 {
            min_rec_frac.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 6. v3 Team-level Turn-1 Interactions (8 floats: 184..192)
        let team_spikes = if (team_flags & role_bit::SPIKES) != 0 { 1.0 } else { 0.0 };
        let team_forced_phaze = if (team_flags & role_bit::TRUE_PHAZE) != 0 { 1.0 } else { 0.0 };
        let opp_grounded_frac = (opp_grounded as f32) * (1.0 / 3.0);
        x[184] = if opp_alive_cnt >= 2 { team_spikes * opp_grounded_frac } else { 0.0 };
        x[185] = if opp_alive_cnt >= 2 { team_spikes * team_forced_phaze } else { 0.0 };
        x[186] = if (team_flags & role_bit::SPIN) != 0 { 1.0 } else { 0.0 };
        x[187] = if (team_flags & role_bit::SLEEP) != 0 { 1.0 } else { 0.0 };
        x[188] = if (team_flags & role_bit::DBOND) != 0 { 1.0 } else { 0.0 };
        x[189] = if (team_flags & role_bit::LEECH_SEED) != 0 { 1.0 } else { 0.0 };
        x[190] = best_unwalled[opp];
        x[191] = best_unwalled[side];
    }

    // Active defensive wall vs foe active is bit-identical to opponent's active-vs-active wall x[72].
    out.0[139] = out.1[72];
    out.1[139] = out.0[72];
    out
}

// =========================================================================
// Compile-time dead-neuron compaction & 64B-aligned weight packing for CF-V_net.
// Automatically adapts to any updated weights in `compact_cf_weights.rs`.
// =========================================================================

#[repr(C, align(64))]
struct AlignedBuf<T>(T);

const fn cf_v_is_h1_live(h: usize) -> bool {
    let mut w2_nz = false;
    let mut j = 0;
    while j < CF_VALUE_H2 {
        if CF_V_W2_PLUS_T[h][j] != 0.0 || CF_V_W2_MINUS_T[h][j] != 0.0 {
            w2_nz = true;
            break;
        }
        j += 1;
    }
    if !w2_nz {
        return false;
    }
    if CF_V_B1[h] > 0.0 {
        return true;
    }
    let mut k = 0;
    while k < CF_VALUE_SIDE_DIM {
        if CF_V_W1_PLUS_T[k][h] != 0.0 || CF_V_W1_MINUS_T[k][h] != 0.0 {
            return true;
        }
        k += 1;
    }
    false
}

const fn cf_v_build_live_h1() -> (usize, [usize; CF_VALUE_H1]) {
    let mut map = [0usize; CF_VALUE_H1];
    let mut n = 0usize;
    let mut h = 0usize;
    while h < CF_VALUE_H1 {
        if cf_v_is_h1_live(h) {
            map[n] = h;
            n += 1;
        }
        h += 1;
    }
    (n, map)
}

const CF_V_LIVE_META: (usize, [usize; CF_VALUE_H1]) = cf_v_build_live_h1();
const CF_V_LIVE_H1: usize = CF_V_LIVE_META.0;
const CF_V_LIVE_MAP: [usize; CF_VALUE_H1] = CF_V_LIVE_META.1;
// Pad live H1 count up to next multiple of 16 on x86_64 (supports AVX-512, AVX2, and SSE2
// runtime dispatch with one 64B-aligned table) and multiple of 4 on NEON/WASM/scalar.
#[cfg(not(feature = "quant-i8"))]
#[cfg(target_arch = "x86_64")]
const CF_V_LIVE_H1_PAD: usize = (CF_V_LIVE_H1 + 15) & !15;
#[cfg(not(feature = "quant-i8"))]
#[cfg(not(target_arch = "x86_64"))]
const CF_V_LIVE_H1_PAD: usize = (CF_V_LIVE_H1 + 3) & !3;

#[cfg(not(feature = "quant-i8"))]
const fn cf_v_pack_b1() -> [f32; CF_V_LIVE_H1_PAD] {
    let mut out = [0.0f32; CF_V_LIVE_H1_PAD];
    let mut i = 0;
    while i < CF_V_LIVE_H1 {
        out[i] = CF_V_B1[CF_V_LIVE_MAP[i]];
        i += 1;
    }
    out
}

#[cfg(not(feature = "quant-i8"))]
const fn cf_v_pack_w1(src: &[[f32; CF_VALUE_H1]; CF_VALUE_SIDE_DIM]) -> [[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM] {
    let mut out = [[0.0f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM];
    let mut k = 0;
    while k < CF_VALUE_SIDE_DIM {
        let mut i = 0;
        while i < CF_V_LIVE_H1 {
            out[k][i] = src[k][CF_V_LIVE_MAP[i]];
            i += 1;
        }
        k += 1;
    }
    out
}

#[cfg(not(feature = "quant-i8"))]
const fn cf_v_pack_w2(src: &[[f32; CF_VALUE_H2]; CF_VALUE_H1]) -> [[f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD] {
    let mut out = [[0.0f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD];
    let mut i = 0;
    while i < CF_V_LIVE_H1 {
        let h = CF_V_LIVE_MAP[i];
        let mut j = 0;
        while j < CF_VALUE_H2 {
            out[i][j] = src[h][j];
            j += 1;
        }
        i += 1;
    }
    out
}

#[cfg(not(feature = "quant-i8"))]
const fn cf_v_row_nz_mask(src: &[[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM]) -> [u64; 3] {
    let mut out = [0u64; 3];
    let mut k = 0;
    while k < CF_VALUE_SIDE_DIM {
        let mut i = 0;
        while i < CF_V_LIVE_H1 {
            if src[k][i] != 0.0 {
                out[k >> 6] |= 1u64 << (k & 63);
                break;
            }
            i += 1;
        }
        k += 1;
    }
    out
}

#[cfg(not(feature = "quant-i8"))]
static CF_V_B1_PACK: AlignedBuf<[f32; CF_V_LIVE_H1_PAD]> = AlignedBuf(cf_v_pack_b1());
#[cfg(not(feature = "quant-i8"))]
static CF_V_W1_PLUS_PACK: AlignedBuf<[[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM]> =
    AlignedBuf(cf_v_pack_w1(&CF_V_W1_PLUS_T));
#[cfg(not(feature = "quant-i8"))]
static CF_V_W1_MINUS_PACK: AlignedBuf<[[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM]> =
    AlignedBuf(cf_v_pack_w1(&CF_V_W1_MINUS_T));
#[cfg(not(feature = "quant-i8"))]
static CF_V_W2_PLUS_PACK: AlignedBuf<[[f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD]> =
    AlignedBuf(cf_v_pack_w2(&CF_V_W2_PLUS_T));
#[cfg(not(feature = "quant-i8"))]
static CF_V_W2_MINUS_PACK: AlignedBuf<[[f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD]> =
    AlignedBuf(cf_v_pack_w2(&CF_V_W2_MINUS_T));
static CF_V_B2_PACK: AlignedBuf<[f32; CF_VALUE_H2]> = AlignedBuf(CF_V_B2);
static CF_V_W_OUT_PACK: AlignedBuf<[f32; CF_VALUE_H2]> = AlignedBuf(CF_V_W_OUT);
static CF_V_W_LIN_PACK: AlignedBuf<[f32; CF_VALUE_SIDE_DIM]> = AlignedBuf(CF_V_W_LIN);
#[cfg(not(feature = "quant-i8"))]
const CF_V_W1_PLUS_MASK: [u64; 3] = cf_v_row_nz_mask(&CF_V_W1_PLUS_PACK.0);
#[cfg(not(feature = "quant-i8"))]
const CF_V_W1_MINUS_MASK: [u64; 3] = cf_v_row_nz_mask(&CF_V_W1_MINUS_PACK.0);

#[cfg(feature = "eval-ablation")]
std::thread_local! {
    static VALUE_ABLATION: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Set Value evaluator ablation mode (`eval-ablation` feature only):
/// `0` = prod `CF-V_net v5` (`f32`), `1` = `v6_40x24_i8` (L1+L2 `i8` + 16 rules),
/// `2` = `v6_32x24_i8` (L1+L2 `i8` + 16 rules).
#[cfg(feature = "eval-ablation")]
pub fn set_value_ablation(mode: u8) {
    VALUE_ABLATION.with(|c| c.set(mode));
}

/// Pure forward logit of the embedded Direct Raw-Board `CF-V_net v8`:
/// 192-dim linear rule base (`CF_V_W_LIN`) + compact 0-ULP antisymmetric Siamese residual MLP
/// (`192 -> 48 -> 24 -> 1`, exact 0-ULP antisymmetry: `f(x0, x1) == -f(x1, x0)`).
#[inline]
pub fn eval_cf_value_logit_from_features(
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    #[cfg(feature = "eval-ablation")]
    {
        match VALUE_ABLATION.with(|c| c.get()) {
            1 => return v6_i8::eval_v6_40(x0, x1),
            2 => return v6_i8::eval_v6_32(x0, x1),
            3 => return v6_i8::eval_v7_clean(x0, x1),
            4 => return v6_i8::eval_v7_bal(x0, x1),
            5 => return v6_i8::eval_v8_qsym(x0, x1),
            6 => return v6_i8::eval_v8_tight(x0, x1),
            7 => return v6_i8::eval_v8_slim(x0, x1),
            _ => {}
        }
    }
    #[cfg(feature = "quant-i8")]
    {
        return quant_i8::eval_cf_quant_i8(x0, x1);
    }
    #[cfg(not(feature = "quant-i8"))]
    eval_cf_full_simd(x0, x1)
}

#[cfg(feature = "eval-ablation")]
mod v6_i8 {
    use super::*;
    use crate::v6_i8_weights::*;

    const SX: f32 = 42.0;

    #[inline(always)]
    fn eval_tempo_rules_16(
        x0: &[f32; CF_VALUE_SIDE_DIM],
        x1: &[f32; CF_VALUE_SIDE_DIM],
        w: &[f32; 16],
    ) -> f32 {
        #[inline(always)]
        fn s(x0: &[f32; 192], x1: &[f32; 192], a: usize, b: usize) -> f32 {
            x0[a] * x0[b] - x1[a] * x1[b]
        }
        #[inline(always)]
        fn c(x0: &[f32; 192], x1: &[f32; 192], a: usize, b: usize) -> f32 {
            x0[a] * x1[b] - x1[a] * x0[b]
        }
        #[inline(always)]
        fn h(x0: &[f32; 192], x1: &[f32; 192], a: usize, t: f32) -> f32 {
            (x0[a] - t).max(0.0) - (x1[a] - t).max(0.0)
        }
        let low_alive = (1.8 - (x0[113] + x1[113])).clamp(0.0, 1.0);
        let s71_70 = s(x0, x1, 71, 70);
        let r0 = w[0] * s71_70
            + w[1] * s(x0, x1, 71, 69)
            + w[2] * c(x0, x1, 70, 134)
            + w[3] * c(x0, x1, 69, 134);
        let r1 = w[4] * s(x0, x1, 71, 134)
            + w[5] * s(x0, x1, 71, 139)
            + w[6] * c(x0, x1, 122, 70)
            + w[7] * c(x0, x1, 20, 122);
        let r2 = w[8] * s(x0, x1, 76, 70)
            + w[9] * c(x0, x1, 69, 85)
            + w[10] * s(x0, x1, 50, 44)
            + w[11] * s(x0, x1, 48, 69);
        let r3 = w[12] * h(x0, x1, 69, 0.50)
            + w[13] * h(x0, x1, 69, 0.95)
            + w[14] * (x0[1] * x0[121] * x0[113] - x1[1] * x1[121] * x1[113])
            + w[15] * (low_alive * s71_70);
        (r0 + r1) + (r2 + r3)
    }

    #[inline]
    pub fn eval_v6_40(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_dispatch::<V6_40_H1, V6_40_H1_PAD16, V6_40_H2>(
            x0, x1, &V6_40_W_LIN, &V6_40_W_RUL, &V6_40_W1P_Q, &V6_40_W1M_Q, &V6_40_S1P_SH,
            &V6_40_S1M_SH, &V6_40_B1_SH, &V6_40_W2P_Q, &V6_40_W2M_Q, &V6_40_S2P, &V6_40_S2M,
            &V6_40_B2, &V6_40_W_OUT,
        )
    }

    #[inline]
    pub fn eval_v6_32(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_dispatch::<V6_32_H1, V6_32_H1_PAD16, V6_32_H2>(
            x0, x1, &V6_32_W_LIN, &V6_32_W_RUL, &V6_32_W1P_Q, &V6_32_W1M_Q, &V6_32_S1P_SH,
            &V6_32_S1M_SH, &V6_32_B1_SH, &V6_32_W2P_Q, &V6_32_W2M_Q, &V6_32_S2P, &V6_32_S2M,
            &V6_32_B2, &V6_32_W_OUT,
        )
    }

    #[inline]
    pub fn eval_v7_clean(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_dispatch::<V7_CLEAN_H1, V7_CLEAN_H1_PAD16, V7_CLEAN_H2>(
            x0, x1, &V7_CLEAN_W_LIN, &V7_CLEAN_W_RUL, &V7_CLEAN_W1P_Q, &V7_CLEAN_W1M_Q,
            &V7_CLEAN_S1P_SH, &V7_CLEAN_S1M_SH, &V7_CLEAN_B1_SH, &V7_CLEAN_W2P_Q,
            &V7_CLEAN_W2M_Q, &V7_CLEAN_S2P, &V7_CLEAN_S2M, &V7_CLEAN_B2, &V7_CLEAN_W_OUT,
        )
    }

    #[inline]
    pub fn eval_v7_bal(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_dispatch::<V7_BAL_H1, V7_BAL_H1_PAD16, V7_BAL_H2>(
            x0, x1, &V7_BAL_W_LIN, &V7_BAL_W_RUL, &V7_BAL_W1P_Q, &V7_BAL_W1M_Q,
            &V7_BAL_S1P_SH, &V7_BAL_S1M_SH, &V7_BAL_B1_SH, &V7_BAL_W2P_Q, &V7_BAL_W2M_Q,
            &V7_BAL_S2P, &V7_BAL_S2M, &V7_BAL_B2, &V7_BAL_W_OUT,
        )
    }

    #[inline]
    pub fn eval_v8_slim(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_dispatch::<V8_SLIM_H1, V8_SLIM_H1_PAD16, V8_SLIM_H2>(
            x0, x1, &V8_SLIM_W_LIN, &V8_SLIM_W_RUL, &V8_SLIM_W1P_Q, &V8_SLIM_W1M_Q,
            &V8_SLIM_S1P_SH, &V8_SLIM_S1M_SH, &V8_SLIM_B1_SH, &V8_SLIM_W2P_Q, &V8_SLIM_W2M_Q,
            &V8_SLIM_S2P, &V8_SLIM_S2M, &V8_SLIM_B2, &V8_SLIM_W_OUT,
        )
    }

    #[inline]
    pub fn eval_v8_qsym(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_48_f32(
            x0, x1, &V8_QSYM_W_LIN, &V8_QSYM_W1P_T, &V8_QSYM_W1M_T, &V8_QSYM_B1,
            &V8_QSYM_W2P_T, &V8_QSYM_W2M_T, &V8_QSYM_B2, &V8_QSYM_W_OUT,
        )
    }

    #[inline]
    pub fn eval_v8_tight(x0: &[f32; 192], x1: &[f32; 192]) -> f32 {
        eval_48_f32(
            x0, x1, &V8_TIGHT_W_LIN, &V8_TIGHT_W1P_T, &V8_TIGHT_W1M_T, &V8_TIGHT_B1,
            &V8_TIGHT_W2P_T, &V8_TIGHT_W2M_T, &V8_TIGHT_B2, &V8_TIGHT_W_OUT,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_48_f32(
        x0: &[f32; 192],
        x1: &[f32; 192],
        w_lin: &[f32; 192],
        w1p: &[[f32; 48]; 192],
        w1m: &[[f32; 48]; 192],
        b1: &[f32; 48],
        w2p: &[[f32; 24]; 48],
        w2m: &[[f32; 24]; 48],
        b2: &[f32; 24],
        wo: &[f32; 24],
    ) -> f32 {
        let mut a1 = *b1;
        let mut b1v = [0.0f32; 48];
        let mut z_lin = 0.0f32;
        for k in 0..192 {
            let xs = x0[k] + x1[k];
            let xd = x0[k] - x1[k];
            if xs != 0.0 {
                let row = &w1p[k];
                for h in 0..48 {
                    a1[h] += xs * row[h];
                }
            }
            if xd != 0.0 {
                z_lin += xd * w_lin[k];
                let row = &w1m[k];
                for h in 0..48 {
                    b1v[h] += xd * row[h];
                }
            }
        }
        let mut a2 = *b2;
        let mut b2v = [0.0f32; 24];
        for h in 0..48 {
            let h0 = (a1[h] + b1v[h]).max(0.0);
            let h1 = (a1[h] - b1v[h]).max(0.0);
            let hs = h0 + h1;
            let hd = h0 - h1;
            if hs != 0.0 {
                let row = &w2p[h];
                for j in 0..24 {
                    a2[j] += hs * row[j];
                }
            }
            if hd != 0.0 {
                let row = &w2m[h];
                for j in 0..24 {
                    b2v[j] += hd * row[j];
                }
            }
        }
        let mut z_mlp = 0.0f32;
        for j in 0..24 {
            let d2 = (a2[j] + b2v[j]).max(0.0) - (a2[j] - b2v[j]).max(0.0);
            z_mlp += wo[j] * d2;
        }
        let res = z_lin + z_mlp;
        if res == 0.0 { 0.0 } else { res }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_dispatch<const H1: usize, const H1_PAD16: usize, const H2: usize>(
        x0: &[f32; 192],
        x1: &[f32; 192],
        w_lin: &[f32; 192],
        w_rul: &[f32; 16],
        w1p: &[[i8; 192]; H1],
        w1m: &[[i8; 192]; H1],
        s1p_sh: &[f32; H1],
        s1m_sh: &[f32; H1],
        b1_sh: &[f32; H1],
        w2p: &[[i8; H1_PAD16]; H2],
        w2m: &[[i8; H1_PAD16]; H2],
        s2p: &[f32; H2],
        s2m: &[f32; H2],
        b2: &[f32; H2],
        wo: &[f32; H2],
    ) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return unsafe {
                    eval_neon_l1l2::<H1, H1_PAD16, H2>(
                        x0, x1, w_lin, w_rul, w1p, w1m, s1p_sh, s1m_sh, b1_sh, w2p, w2m, s2p,
                        s2m, b2, wo,
                    )
                };
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        {
            return unsafe {
                eval_avx2_l1l2::<H1, H1_PAD16, H2>(
                    x0, x1, w_lin, w_rul, w1p, w1m, s1p_sh, s1m_sh, b1_sh, w2p, w2m, s2p, s2m, b2,
                    wo,
                )
            };
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return unsafe {
                    eval_avx2_l1l2::<H1, H1_PAD16, H2>(
                        x0, x1, w_lin, w_rul, w1p, w1m, s1p_sh, s1m_sh, b1_sh, w2p, w2m, s2p, s2m,
                        b2, wo,
                    )
                };
            }
            eval_scalar_l1l2::<H1, H1_PAD16, H2>(
                x0, x1, w_lin, w_rul, w1p, w1m, s1p_sh, s1m_sh, b1_sh, w2p, w2m, s2p, s2m, b2, wo,
            )
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_neon_l1l2<const H1: usize, const H1_PAD16: usize, const H2: usize>(
        x0: &[f32; 192],
        x1: &[f32; 192],
        w_lin: &[f32; 192],
        w_rul: &[f32; 16],
        w1p: &[[i8; 192]; H1],
        w1m: &[[i8; 192]; H1],
        s1p_sh: &[f32; H1],
        s1m_sh: &[f32; H1],
        b1_sh: &[f32; H1],
        w2p: &[[i8; H1_PAD16]; H2],
        w2m: &[[i8; H1_PAD16]; H2],
        s2p: &[f32; H2],
        s2m: &[f32; H2],
        bias2: &[f32; H2],
        wo: &[f32; H2],
    ) -> f32 {
        use core::arch::aarch64::*;
        unsafe {
            let sx_v = vdupq_n_f32(SX);
            let zero_f = vdupq_n_f32(0.0);
            let zero32 = vdupq_n_s32(0);
            let lo127 = vdupq_n_s32(-127);
            let hi127 = vdupq_n_s32(127);

            let mut qxs = AlignedBuf([0i8; 192]);
            let mut qxd = AlignedBuf([0i8; 192]);
            let mut z_lin_v = zero_f;
            let p0 = x0.as_ptr();
            let p1 = x1.as_ptr();
            let wl = w_lin.as_ptr();

            for c in 0..24usize {
                let k = c * 8;
                let fa0 = vld1q_f32(p0.add(k));
                let fb0 = vld1q_f32(p1.add(k));
                let fa1 = vld1q_f32(p0.add(k + 4));
                let fb1 = vld1q_f32(p1.add(k + 4));
                z_lin_v = vfmaq_f32(z_lin_v, vld1q_f32(wl.add(k)), vsubq_f32(fa0, fb0));
                z_lin_v = vfmaq_f32(z_lin_v, vld1q_f32(wl.add(k + 4)), vsubq_f32(fa1, fb1));

                let a0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fa0, sx_v)), lo127), hi127);
                let b0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fb0, sx_v)), lo127), hi127);
                let a1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fa1, sx_v)), lo127), hi127);
                let b1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fb1, sx_v)), lo127), hi127);
                let s0 = vminq_s32(vmaxq_s32(vaddq_s32(a0, b0), lo127), hi127);
                let d0 = vminq_s32(vmaxq_s32(vsubq_s32(a0, b0), lo127), hi127);
                let s1 = vminq_s32(vmaxq_s32(vaddq_s32(a1, b1), lo127), hi127);
                let d1 = vminq_s32(vmaxq_s32(vsubq_s32(a1, b1), lo127), hi127);
                vst1_s8(
                    qxs.0.as_mut_ptr().add(k),
                    vmovn_s16(vcombine_s16(vmovn_s32(s0), vmovn_s32(s1))),
                );
                vst1_s8(
                    qxd.0.as_mut_ptr().add(k),
                    vmovn_s16(vcombine_s16(vmovn_s32(d0), vmovn_s32(d1))),
                );
            }

            // Layer 1: 192 -> H1 (4-neuron tiled sdot -> direct i8 hs_q, hd_q!)
            let mut hs_q = AlignedBuf([0i8; H1_PAD16]);
            let mut hd_q = AlignedBuf([0i8; H1_PAD16]);
            let sp = qxs.0.as_ptr();
            let dp = qxd.0.as_ptr();
            let mut h = 0usize;
            while h < H1 {
                let mut a0 = zero32;
                let mut a1 = zero32;
                let mut a2 = zero32;
                let mut a3 = zero32;
                let mut b0 = zero32;
                let mut b1 = zero32;
                let mut b2 = zero32;
                let mut b3 = zero32;
                let wp0 = w1p.get_unchecked(h).as_ptr();
                let wp1 = w1p.get_unchecked(h + 1).as_ptr();
                let wp2 = w1p.get_unchecked(h + 2).as_ptr();
                let wp3 = w1p.get_unchecked(h + 3).as_ptr();
                let wm0 = w1m.get_unchecked(h).as_ptr();
                let wm1 = w1m.get_unchecked(h + 1).as_ptr();
                let wm2 = w1m.get_unchecked(h + 2).as_ptr();
                let wm3 = w1m.get_unchecked(h + 3).as_ptr();
                for c in 0..12usize {
                    let k = c * 16;
                    let xs = vld1q_s8(sp.add(k));
                    let xd = vld1q_s8(dp.add(k));
                    a0 = vdotq_s32(a0, xs, vld1q_s8(wp0.add(k)));
                    a1 = vdotq_s32(a1, xs, vld1q_s8(wp1.add(k)));
                    a2 = vdotq_s32(a2, xs, vld1q_s8(wp2.add(k)));
                    a3 = vdotq_s32(a3, xs, vld1q_s8(wp3.add(k)));
                    b0 = vdotq_s32(b0, xd, vld1q_s8(wm0.add(k)));
                    b1 = vdotq_s32(b1, xd, vld1q_s8(wm1.add(k)));
                    b2 = vdotq_s32(b2, xd, vld1q_s8(wm2.add(k)));
                    b3 = vdotq_s32(b3, xd, vld1q_s8(wm3.add(k)));
                }
                let a_vec = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let b_vec = vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3));
                let a_sh = vfmaq_f32(
                    vld1q_f32(b1_sh.as_ptr().add(h)),
                    vcvtq_f32_s32(a_vec),
                    vld1q_f32(s1p_sh.as_ptr().add(h)),
                );
                let b_sh = vmulq_f32(vcvtq_f32_s32(b_vec), vld1q_f32(s1m_sh.as_ptr().add(h)));
                let h0q = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vaddq_f32(a_sh, b_sh)), zero32),
                    hi127,
                );
                let h1q = vminq_s32(
                    vmaxq_s32(vcvtnq_s32_f32(vsubq_f32(a_sh, b_sh)), zero32),
                    hi127,
                );
                let hsq = vminq_s32(vaddq_s32(h0q, h1q), hi127);
                let hdq = vsubq_s32(h0q, h1q);
                let hs8 = vmovn_s16(vcombine_s16(vmovn_s32(hsq), vdup_n_s16(0)));
                let hd8 = vmovn_s16(vcombine_s16(vmovn_s32(hdq), vdup_n_s16(0)));
                let hs_u32 = vget_lane_u32::<0>(vreinterpret_u32_s8(hs8));
                let hd_u32 = vget_lane_u32::<0>(vreinterpret_u32_s8(hd8));
                core::ptr::write_unaligned(hs_q.0.as_mut_ptr().add(h) as *mut u32, hs_u32);
                core::ptr::write_unaligned(hd_q.0.as_mut_ptr().add(h) as *mut u32, hd_u32);
                h += 4;
            }

            // Layer 2: H1_PAD16 -> H2 (all-register sdot!)
            let hsp = hs_q.0.as_ptr();
            let hdp = hd_q.0.as_ptr();
            let mut z_mlp_v = zero_f;
            let mut j = 0usize;
            while j < H2 {
                let mut a0 = zero32;
                let mut a1 = zero32;
                let mut a2 = zero32;
                let mut a3 = zero32;
                let mut b0 = zero32;
                let mut b1 = zero32;
                let mut b2 = zero32;
                let mut b3 = zero32;
                let wp0 = w2p.get_unchecked(j).as_ptr();
                let wp1 = w2p.get_unchecked(j + 1).as_ptr();
                let wp2 = w2p.get_unchecked(j + 2).as_ptr();
                let wp3 = w2p.get_unchecked(j + 3).as_ptr();
                let wm0 = w2m.get_unchecked(j).as_ptr();
                let wm1 = w2m.get_unchecked(j + 1).as_ptr();
                let wm2 = w2m.get_unchecked(j + 2).as_ptr();
                let wm3 = w2m.get_unchecked(j + 3).as_ptr();
                let mut k = 0usize;
                while k < H1_PAD16 {
                    let hsv = vld1q_s8(hsp.add(k));
                    let hdv = vld1q_s8(hdp.add(k));
                    a0 = vdotq_s32(a0, hsv, vld1q_s8(wp0.add(k)));
                    a1 = vdotq_s32(a1, hsv, vld1q_s8(wp1.add(k)));
                    a2 = vdotq_s32(a2, hsv, vld1q_s8(wp2.add(k)));
                    a3 = vdotq_s32(a3, hsv, vld1q_s8(wp3.add(k)));
                    b0 = vdotq_s32(b0, hdv, vld1q_s8(wm0.add(k)));
                    b1 = vdotq_s32(b1, hdv, vld1q_s8(wm1.add(k)));
                    b2 = vdotq_s32(b2, hdv, vld1q_s8(wm2.add(k)));
                    b3 = vdotq_s32(b3, hdv, vld1q_s8(wm3.add(k)));
                    k += 16;
                }
                let a_vec = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let b_vec = vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3));
                let a2f = vfmaq_f32(
                    vld1q_f32(bias2.as_ptr().add(j)),
                    vcvtq_f32_s32(a_vec),
                    vld1q_f32(s2p.as_ptr().add(j)),
                );
                let b2f = vmulq_f32(vcvtq_f32_s32(b_vec), vld1q_f32(s2m.as_ptr().add(j)));
                let d2 = vsubq_f32(
                    vmaxq_f32(vaddq_f32(a2f, b2f), zero_f),
                    vmaxq_f32(vsubq_f32(a2f, b2f), zero_f),
                );
                z_mlp_v = vfmaq_f32(z_mlp_v, vld1q_f32(wo.as_ptr().add(j)), d2);
                j += 4;
            }

            let z_rul = eval_tempo_rules_16(x0, x1, w_rul);
            let res = vaddvq_f32(vaddq_f32(z_lin_v, z_mlp_v)) + z_rul;
            if res == 0.0 { 0.0 } else { res }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_avx2_l1l2<const H1: usize, const H1_PAD16: usize, const H2: usize>(
        x0: &[f32; 192],
        x1: &[f32; 192],
        w_lin: &[f32; 192],
        w_rul: &[f32; 16],
        w1p: &[[i8; 192]; H1],
        w1m: &[[i8; 192]; H1],
        s1p_sh: &[f32; H1],
        s1m_sh: &[f32; H1],
        b1_sh: &[f32; H1],
        w2p: &[[i8; H1_PAD16]; H2],
        w2m: &[[i8; H1_PAD16]; H2],
        s2p: &[f32; H2],
        s2m: &[f32; H2],
        b2: &[f32; H2],
        wo: &[f32; H2],
    ) -> f32 {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn hsum_i32_256(v: __m256i) -> i32 {
            let hi = _mm256_extracti128_si256::<1>(v);
            let lo = _mm256_castsi256_si128(v);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
            _mm_cvtsi128_si32(s1)
        }
        unsafe {
            let sx_v = _mm256_set1_ps(SX);
            let zero_f = _mm256_setzero_ps();
            let lo127 = _mm256_set1_epi32(-127);
            let hi127 = _mm256_set1_epi32(127);
            let ones16 = _mm256_set1_epi16(1);
            let mut z_lin_v = zero_f;
            let mut qxs = AlignedBuf([0i8; 192]);
            let mut qxd = AlignedBuf([0i8; 192]);
            let p0 = x0.as_ptr();
            let p1 = x1.as_ptr();
            let wl = w_lin.as_ptr();

            for c in 0..24usize {
                let k = c * 8;
                let fa = _mm256_loadu_ps(p0.add(k));
                let fb = _mm256_loadu_ps(p1.add(k));
                z_lin_v = _mm256_fmadd_ps(_mm256_loadu_ps(wl.add(k)), _mm256_sub_ps(fa, fb), z_lin_v);
                let a = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(fa, sx_v)), lo127), hi127);
                let b = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(fb, sx_v)), lo127), hi127);
                let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(a, b), lo127), hi127);
                let d = _mm256_min_epi32(_mm256_max_epi32(_mm256_sub_epi32(a, b), lo127), hi127);
                let mut sb = [0i32; 8];
                let mut db = [0i32; 8];
                _mm256_storeu_si256(sb.as_mut_ptr() as *mut __m256i, s);
                _mm256_storeu_si256(db.as_mut_ptr() as *mut __m256i, d);
                for u in 0..8usize {
                    *qxs.0.get_unchecked_mut(k + u) = sb[u] as i8;
                    *qxd.0.get_unchecked_mut(k + u) = db[u] as i8;
                }
            }

            let mut axs = [_mm256_setzero_si256(); 6];
            let mut axd = [_mm256_setzero_si256(); 6];
            let mut sxs = [_mm256_setzero_si256(); 6];
            let mut sxd = [_mm256_setzero_si256(); 6];
            for c in 0..6usize {
                let vs = _mm256_loadu_si256(qxs.0.as_ptr().add(c * 32) as *const __m256i);
                let vd = _mm256_loadu_si256(qxd.0.as_ptr().add(c * 32) as *const __m256i);
                sxs[c] = vs;
                sxd[c] = vd;
                axs[c] = _mm256_abs_epi8(vs);
                axd[c] = _mm256_abs_epi8(vd);
            }

            let mut hs_q = AlignedBuf([0i8; H1_PAD16]);
            let mut hd_q = AlignedBuf([0i8; H1_PAD16]);
            for h in 0..H1 {
                let mut ap = _mm256_setzero_si256();
                let mut am = _mm256_setzero_si256();
                let wp = w1p.get_unchecked(h).as_ptr();
                let wm = w1m.get_unchecked(h).as_ptr();
                for c in 0..6usize {
                    let vp = _mm256_loadu_si256(wp.add(c * 32) as *const __m256i);
                    let vm = _mm256_loadu_si256(wm.add(c * 32) as *const __m256i);
                    let pp = _mm256_maddubs_epi16(axs[c], _mm256_sign_epi8(vp, sxs[c]));
                    let pm = _mm256_maddubs_epi16(axd[c], _mm256_sign_epi8(vm, sxd[c]));
                    ap = _mm256_add_epi32(ap, _mm256_madd_epi16(pp, ones16));
                    am = _mm256_add_epi32(am, _mm256_madd_epi16(pm, ones16));
                }
                let a_sh = *b1_sh.get_unchecked(h) + (hsum_i32_256(ap) as f32) * *s1p_sh.get_unchecked(h);
                let b_sh = (hsum_i32_256(am) as f32) * *s1m_sh.get_unchecked(h);
                let h0q = ((a_sh + b_sh).round_ties_even() as i32).clamp(0, 127);
                let h1q = ((a_sh - b_sh).round_ties_even() as i32).clamp(0, 127);
                *hs_q.0.get_unchecked_mut(h) = (h0q + h1q).min(127) as i8;
                *hd_q.0.get_unchecked_mut(h) = (h0q - h1q) as i8;
            }

            let mut z_mlp = 0.0f32;
            if H1_PAD16 == 32 {
                let hs0 = _mm256_loadu_si256(hs_q.0.as_ptr() as *const __m256i);
                let hd0 = _mm256_loadu_si256(hd_q.0.as_ptr() as *const __m256i);
                let ahd0 = _mm256_abs_epi8(hd0);
                for j in 0..H2 {
                    let wp = _mm256_loadu_si256(w2p.get_unchecked(j).as_ptr() as *const __m256i);
                    let wm = _mm256_loadu_si256(w2m.get_unchecked(j).as_ptr() as *const __m256i);
                    let ap = _mm256_madd_epi16(_mm256_maddubs_epi16(hs0, wp), ones16);
                    let am = _mm256_madd_epi16(_mm256_maddubs_epi16(ahd0, _mm256_sign_epi8(wm, hd0)), ones16);
                    let a2 = *b2.get_unchecked(j) + (hsum_i32_256(ap) as f32) * *s2p.get_unchecked(j);
                    let b2v = (hsum_i32_256(am) as f32) * *s2m.get_unchecked(j);
                    z_mlp += *wo.get_unchecked(j) * ((a2 + b2v).max(0.0) - (a2 - b2v).max(0.0));
                }
            } else {
                // H1_PAD16 == 48 (32 + 16)
                let hs0 = _mm256_loadu_si256(hs_q.0.as_ptr() as *const __m256i);
                let hd0 = _mm256_loadu_si256(hd_q.0.as_ptr() as *const __m256i);
                let ahd0 = _mm256_abs_epi8(hd0);
                let hs1 = _mm_loadu_si128(hs_q.0.as_ptr().add(32) as *const __m128i);
                let hd1 = _mm_loadu_si128(hd_q.0.as_ptr().add(32) as *const __m128i);
                let ahd1 = _mm_abs_epi8(hd1);
                let ones16_128 = _mm_set1_epi16(1);
                for j in 0..H2 {
                    let wp_ptr = w2p.get_unchecked(j).as_ptr();
                    let wm_ptr = w2m.get_unchecked(j).as_ptr();
                    let wp0 = _mm256_loadu_si256(wp_ptr as *const __m256i);
                    let wm0 = _mm256_loadu_si256(wm_ptr as *const __m256i);
                    let ap0 = _mm256_madd_epi16(_mm256_maddubs_epi16(hs0, wp0), ones16);
                    let am0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ahd0, _mm256_sign_epi8(wm0, hd0)), ones16);
                    let wp1 = _mm_loadu_si128(wp_ptr.add(32) as *const __m128i);
                    let wm1 = _mm_loadu_si128(wm_ptr.add(32) as *const __m128i);
                    let ap1 = _mm_madd_epi16(_mm_maddubs_epi16(hs1, wp1), ones16_128);
                    let am1 = _mm_madd_epi16(_mm_maddubs_epi16(ahd1, _mm_sign_epi8(wm1, hd1)), ones16_128);
                    let p_tot = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(ap0), _mm256_extracti128_si256::<1>(ap0)), ap1);
                    let m_tot = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(am0), _mm256_extracti128_si256::<1>(am0)), am1);
                    let p2 = _mm_add_epi32(p_tot, _mm_shuffle_epi32::<0x4E>(p_tot));
                    let p1 = _mm_cvtsi128_si32(_mm_add_epi32(p2, _mm_shuffle_epi32::<0xB1>(p2)));
                    let m2 = _mm_add_epi32(m_tot, _mm_shuffle_epi32::<0x4E>(m_tot));
                    let m1 = _mm_cvtsi128_si32(_mm_add_epi32(m2, _mm_shuffle_epi32::<0xB1>(m2)));
                    let a2 = *b2.get_unchecked(j) + (p1 as f32) * *s2p.get_unchecked(j);
                    let b2v = (m1 as f32) * *s2m.get_unchecked(j);
                    z_mlp += *wo.get_unchecked(j) * ((a2 + b2v).max(0.0) - (a2 - b2v).max(0.0));
                }
            }

            let hi = _mm256_extractf128_ps::<1>(z_lin_v);
            let lo = _mm256_castps256_ps128(z_lin_v);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            let res = _mm_cvtss_f32(s1) + eval_tempo_rules_16(x0, x1, w_rul) + z_mlp;
            if res == 0.0 { 0.0 } else { res }
        }
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    fn eval_scalar_l1l2<const H1: usize, const H1_PAD16: usize, const H2: usize>(
        x0: &[f32; 192],
        x1: &[f32; 192],
        w_lin: &[f32; 192],
        w_rul: &[f32; 16],
        w1p: &[[i8; 192]; H1],
        w1m: &[[i8; 192]; H1],
        s1p_sh: &[f32; H1],
        s1m_sh: &[f32; H1],
        b1_sh: &[f32; H1],
        w2p: &[[i8; H1_PAD16]; H2],
        w2m: &[[i8; H1_PAD16]; H2],
        s2p: &[f32; H2],
        s2m: &[f32; H2],
        b2: &[f32; H2],
        wo: &[f32; H2],
    ) -> f32 {
        let mut qxs = [0i8; 192];
        let mut qxd = [0i8; 192];
        let mut z_lin = 0.0f32;
        for k in 0..192 {
            z_lin += w_lin[k] * (x0[k] - x1[k]);
            let a = ((x0[k] * SX).round_ties_even() as i32).clamp(-127, 127);
            let b = ((x1[k] * SX).round_ties_even() as i32).clamp(-127, 127);
            qxs[k] = (a + b).clamp(-127, 127) as i8;
            qxd[k] = (a - b).clamp(-127, 127) as i8;
        }
        let mut hs_q = [0i8; H1_PAD16];
        let mut hd_q = [0i8; H1_PAD16];
        for h in 0..H1 {
            let mut ap = 0i32;
            let mut am = 0i32;
            for k in 0..192 {
                ap += i32::from(qxs[k]) * i32::from(w1p[h][k]);
                am += i32::from(qxd[k]) * i32::from(w1m[h][k]);
            }
            let a_sh = b1_sh[h] + (ap as f32) * s1p_sh[h];
            let b_sh = (am as f32) * s1m_sh[h];
            let h0q = ((a_sh + b_sh).round_ties_even() as i32).clamp(0, 127);
            let h1q = ((a_sh - b_sh).round_ties_even() as i32).clamp(0, 127);
            hs_q[h] = (h0q + h1q).min(127) as i8;
            hd_q[h] = (h0q - h1q) as i8;
        }
        let mut z_mlp = 0.0f32;
        for j in 0..H2 {
            let mut ap = 0i32;
            let mut am = 0i32;
            for h in 0..H1 {
                ap += i32::from(hs_q[h]) * i32::from(w2p[j][h]);
                am += i32::from(hd_q[h]) * i32::from(w2m[j][h]);
            }
            let a2 = b2[j] + (ap as f32) * s2p[j];
            let b2v = (am as f32) * s2m[j];
            z_mlp += wo[j] * ((a2 + b2v).max(0.0) - (a2 - b2v).max(0.0));
        }
        let res = z_lin + eval_tempo_rules_16(x0, x1, w_rul) + z_mlp;
        if res == 0.0 { 0.0 } else { res }
    }
}

#[cfg(feature = "quant-i8")]
mod quant_i8 {
    use super::*;

    const SX: f32 = 42.0;
    const Q8_H1_PAD4: usize = (CF_V_LIVE_H1 + 3) & !3;

    const fn round_i32(x: f32) -> i32 {
        if x >= 0.0 {
            (x + 0.5) as i32
        } else {
            (x - 0.5) as i32
        }
    }

    const fn clamp_i8_127(v: i32) -> i8 {
        if v > 127 {
            127
        } else if v < -127 {
            -127
        } else {
            v as i8
        }
    }

    const fn abs_f32(x: f32) -> f32 {
        if x < 0.0 { -x } else { x }
    }

    const fn chan_sw1(i: usize) -> f32 {
        if i >= CF_V_LIVE_H1 {
            return 1.0;
        }
        let h = CF_V_LIVE_MAP[i];
        let mut mw = 1e-6f32;
        let mut k = 0;
        while k < CF_VALUE_SIDE_DIM {
            let ap = abs_f32(CF_V_W1_PLUS_T[k][h]);
            let am = abs_f32(CF_V_W1_MINUS_T[k][h]);
            if ap > mw { mw = ap; }
            if am > mw { mw = am; }
            k += 1;
        }
        127.0 / mw
    }

    const fn pack_w1_q8(is_plus: bool) -> [[i8; CF_VALUE_SIDE_DIM]; Q8_H1_PAD4] {
        let mut out = [[0i8; CF_VALUE_SIDE_DIM]; Q8_H1_PAD4];
        let mut i = 0;
        while i < CF_V_LIVE_H1 {
            let h = CF_V_LIVE_MAP[i];
            let sw = chan_sw1(i);
            let mut k = 0;
            while k < CF_VALUE_SIDE_DIM {
                let w = if is_plus { CF_V_W1_PLUS_T[k][h] } else { CF_V_W1_MINUS_T[k][h] };
                out[i][k] = clamp_i8_127(round_i32(w * sw));
                k += 1;
            }
            i += 1;
        }
        out
    }

    const fn pack_b1_q32() -> [i32; Q8_H1_PAD4] {
        let mut out = [0i32; Q8_H1_PAD4];
        let mut i = 0;
        while i < CF_V_LIVE_H1 {
            let h = CF_V_LIVE_MAP[i];
            let sw = chan_sw1(i);
            out[i] = round_i32(CF_V_B1[h] * SX * sw);
            i += 1;
        }
        out
    }

    const fn pack_w2_deq(is_plus: bool) -> [[f32; CF_VALUE_H2]; Q8_H1_PAD4] {
        let mut out = [[0.0f32; CF_VALUE_H2]; Q8_H1_PAD4];
        let mut i = 0;
        while i < CF_V_LIVE_H1 {
            let h = CF_V_LIVE_MAP[i];
            let deq = 1.0 / (SX * chan_sw1(i));
            let mut j = 0;
            while j < CF_VALUE_H2 {
                let w = if is_plus { CF_V_W2_PLUS_T[h][j] } else { CF_V_W2_MINUS_T[h][j] };
                out[i][j] = w * deq;
                j += 1;
            }
            i += 1;
        }
        out
    }

    static Q8_W1P: AlignedBuf<[[i8; CF_VALUE_SIDE_DIM]; Q8_H1_PAD4]> = AlignedBuf(pack_w1_q8(true));
    static Q8_W1M: AlignedBuf<[[i8; CF_VALUE_SIDE_DIM]; Q8_H1_PAD4]> = AlignedBuf(pack_w1_q8(false));
    static Q8_B1: AlignedBuf<[i32; Q8_H1_PAD4]> = AlignedBuf(pack_b1_q32());
    static Q8_W2P: AlignedBuf<[[f32; CF_VALUE_H2]; Q8_H1_PAD4]> = AlignedBuf(pack_w2_deq(true));
    static Q8_W2M: AlignedBuf<[[f32; CF_VALUE_H2]; Q8_H1_PAD4]> = AlignedBuf(pack_w2_deq(false));

    #[inline]
    pub fn eval_cf_quant_i8(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return unsafe { eval_neon_sdot(x0, x1) };
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        {
            return unsafe { eval_avx2_i8(x0, x1) };
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
        {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return unsafe { eval_avx2_i8(x0, x1) };
            }
            eval_scalar_i8(x0, x1)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn eval_neon_sdot(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
        use core::arch::aarch64::*;
        unsafe {
            let sx_v = vdupq_n_f32(SX);
            let zero_f = vdupq_n_f32(0.0);
            let zero32 = vdupq_n_s32(0);
            let lo63 = vdupq_n_s32(-63);
            let hi63 = vdupq_n_s32(63);
            let bit_w = vld1q_u32([1u32, 2, 4, 8].as_ptr());

            let mut qxs = AlignedBuf([0i8; CF_VALUE_SIDE_DIM]);
            let mut qxd = AlignedBuf([0i8; CF_VALUE_SIDE_DIM]);
            let mut z_lin_v = zero_f;
            let p0 = x0.as_ptr();
            let p1 = x1.as_ptr();
            let wl = CF_V_W_LIN_PACK.0.as_ptr();

            for c in 0..24usize {
                let k = c * 8;
                let fa0 = vld1q_f32(p0.add(k));
                let fb0 = vld1q_f32(p1.add(k));
                let fa1 = vld1q_f32(p0.add(k + 4));
                let fb1 = vld1q_f32(p1.add(k + 4));
                z_lin_v = vfmaq_f32(z_lin_v, vld1q_f32(wl.add(k)), vsubq_f32(fa0, fb0));
                z_lin_v = vfmaq_f32(z_lin_v, vld1q_f32(wl.add(k + 4)), vsubq_f32(fa1, fb1));

                let a0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fa0, sx_v)), lo63), hi63);
                let b0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fb0, sx_v)), lo63), hi63);
                let a1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fa1, sx_v)), lo63), hi63);
                let b1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(fb1, sx_v)), lo63), hi63);
                let s0_16 = vmovn_s32(vaddq_s32(a0, b0));
                let d0_16 = vmovn_s32(vsubq_s32(a0, b0));
                let s1_16 = vmovn_s32(vaddq_s32(a1, b1));
                let d1_16 = vmovn_s32(vsubq_s32(a1, b1));
                vst1_s8(qxs.0.as_mut_ptr().add(k), vmovn_s16(vcombine_s16(s0_16, s1_16)));
                vst1_s8(qxd.0.as_mut_ptr().add(k), vmovn_s16(vcombine_s16(d0_16, d1_16)));
            }

            let mut hs_f = AlignedBuf([0.0f32; Q8_H1_PAD4]);
            let mut hd_f = AlignedBuf([0.0f32; Q8_H1_PAD4]);
            let mut hs_mask = 0u64;
            let mut hd_mask = 0u64;
            let sp = qxs.0.as_ptr();
            let dp = qxd.0.as_ptr();

            let mut h = 0usize;
            while h < Q8_H1_PAD4 {
                let mut a0 = zero32;
                let mut a1 = zero32;
                let mut a2 = zero32;
                let mut a3 = zero32;
                let mut b0 = zero32;
                let mut b1 = zero32;
                let mut b2 = zero32;
                let mut b3 = zero32;
                let wp0 = Q8_W1P.0.get_unchecked(h).as_ptr();
                let wp1 = Q8_W1P.0.get_unchecked(h + 1).as_ptr();
                let wp2 = Q8_W1P.0.get_unchecked(h + 2).as_ptr();
                let wp3 = Q8_W1P.0.get_unchecked(h + 3).as_ptr();
                let wm0 = Q8_W1M.0.get_unchecked(h).as_ptr();
                let wm1 = Q8_W1M.0.get_unchecked(h + 1).as_ptr();
                let wm2 = Q8_W1M.0.get_unchecked(h + 2).as_ptr();
                let wm3 = Q8_W1M.0.get_unchecked(h + 3).as_ptr();
                for c in 0..12usize {
                    let off = c * 16;
                    let sv = vld1q_s8(sp.add(off));
                    let dv = vld1q_s8(dp.add(off));
                    a0 = vdotq_s32(a0, sv, vld1q_s8(wp0.add(off)));
                    a1 = vdotq_s32(a1, sv, vld1q_s8(wp1.add(off)));
                    a2 = vdotq_s32(a2, sv, vld1q_s8(wp2.add(off)));
                    a3 = vdotq_s32(a3, sv, vld1q_s8(wp3.add(off)));
                    b0 = vdotq_s32(b0, dv, vld1q_s8(wm0.add(off)));
                    b1 = vdotq_s32(b1, dv, vld1q_s8(wm1.add(off)));
                    b2 = vdotq_s32(b2, dv, vld1q_s8(wm2.add(off)));
                    b3 = vdotq_s32(b3, dv, vld1q_s8(wm3.add(off)));
                }
                let pa = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let pb = vpaddq_s32(vpaddq_s32(b0, b1), vpaddq_s32(b2, b3));
                let a = vaddq_s32(pa, vld1q_s32(Q8_B1.0.as_ptr().add(h)));
                let h0 = vmaxq_s32(vaddq_s32(a, pb), zero32);
                let h1 = vmaxq_s32(vsubq_s32(a, pb), zero32);
                let hs = vcvtq_f32_s32(vaddq_s32(h0, h1));
                let hd = vcvtq_f32_s32(vsubq_s32(h0, h1));
                vst1q_f32(hs_f.0.as_mut_ptr().add(h), hs);
                vst1q_f32(hd_f.0.as_mut_ptr().add(h), hd);
                let sb = vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(hs, zero_f)), bit_w)) as u64;
                let db = vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(hd, zero_f)), bit_w)) as u64;
                hs_mask |= sb << h;
                hd_mask |= db << h;
                h += 4;
            }
            let live_clip = if CF_V_LIVE_H1 >= 64 { u64::MAX } else { (1u64 << CF_V_LIVE_H1) - 1 };
            hs_mask &= live_clip;
            hd_mask &= live_clip;

            let mut a2 = [zero_f; CF_VALUE_H2 / 4];
            let b2_ptr = CF_V_B2_PACK.0.as_ptr();
            for c in 0..(CF_VALUE_H2 / 4) {
                a2[c] = vld1q_f32(b2_ptr.add(c * 4));
            }
            let mut b2 = [zero_f; CF_VALUE_H2 / 4];
            while hs_mask != 0 {
                let hh = hs_mask.trailing_zeros() as usize;
                hs_mask &= hs_mask - 1;
                let s = vdupq_n_f32(*hs_f.0.get_unchecked(hh));
                let rp = Q8_W2P.0.get_unchecked(hh).as_ptr();
                for c in 0..(CF_VALUE_H2 / 4) {
                    a2[c] = vfmaq_f32(a2[c], vld1q_f32(rp.add(c * 4)), s);
                }
            }
            while hd_mask != 0 {
                let hh = hd_mask.trailing_zeros() as usize;
                hd_mask &= hd_mask - 1;
                let d = vdupq_n_f32(*hd_f.0.get_unchecked(hh));
                let rp = Q8_W2M.0.get_unchecked(hh).as_ptr();
                for c in 0..(CF_VALUE_H2 / 4) {
                    b2[c] = vfmaq_f32(b2[c], vld1q_f32(rp.add(c * 4)), d);
                }
            }

            let mut acc = zero_f;
            let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
            for c in 0..(CF_VALUE_H2 / 4) {
                let d = vsubq_f32(
                    vmaxq_f32(vaddq_f32(a2[c], b2[c]), zero_f),
                    vmaxq_f32(vsubq_f32(a2[c], b2[c]), zero_f),
                );
                acc = vfmaq_f32(acc, vld1q_f32(wo_ptr.add(c * 4)), d);
            }
            let tot = vaddq_f32(z_lin_v, acc);
            let sum2 = vadd_f32(vget_low_f32(tot), vget_high_f32(tot));
            let res = vget_lane_f32::<0>(sum2) + vget_lane_f32::<1>(sum2);
            if res == 0.0 { 0.0 } else { res }
        }
    }

    /// Exact 0-ULP antisymmetric AVX2 `vpmaddubsw + vpmaddwd` i8 Layer-1 kernel (32 MACs/op!).
    /// Proven zero i16 overflow: |qxs|, |qxd| <= 126, |w| <= 127 => 2*126*127 = 32004 < 32767!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_avx2_i8(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
        use core::arch::x86_64::*;
        unsafe {
            let sx_v = _mm256_set1_ps(SX);
            let zero_f = _mm256_setzero_ps();
            let zero_i = _mm256_setzero_si256();
            let ones16 = _mm256_set1_epi16(1);
            let lo63 = _mm256_set1_epi32(-63);
            let hi63 = _mm256_set1_epi32(63);

            let mut qxs = AlignedBuf([0i8; CF_VALUE_SIDE_DIM]);
            let mut qxd = AlignedBuf([0i8; CF_VALUE_SIDE_DIM]);
            let mut z_lin_v = zero_f;
            let p0 = x0.as_ptr();
            let p1 = x1.as_ptr();
            let wl = CF_V_W_LIN_PACK.0.as_ptr();

            for c in 0..24usize {
                let k = c * 8;
                let fa = _mm256_loadu_ps(p0.add(k));
                let fb = _mm256_loadu_ps(p1.add(k));
                z_lin_v = _mm256_fmadd_ps(_mm256_load_ps(wl.add(k)), _mm256_sub_ps(fa, fb), z_lin_v);

                let a = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(fa, sx_v)), lo63), hi63);
                let b = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(fb, sx_v)), lo63), hi63);
                let s32 = _mm256_add_epi32(a, b);
                let d32 = _mm256_sub_epi32(a, b);
                // Pack 8 i32 -> 8 i8 (exact, since in [-126, 126])
                let s_lo = _mm256_castsi256_si128(s32);
                let s_hi = _mm256_extracti128_si256::<1>(s32);
                let s16 = _mm_packs_epi32(s_lo, s_hi);
                let s8 = _mm_packs_epi16(s16, s16);
                let d_lo = _mm256_castsi256_si128(d32);
                let d_hi = _mm256_extracti128_si256::<1>(d32);
                let d16 = _mm_packs_epi32(d_lo, d_hi);
                let d8 = _mm_packs_epi16(d16, d16);
                *(qxs.0.as_mut_ptr().add(k) as *mut i64) = _mm_cvtsi128_si64(s8);
                *(qxd.0.as_mut_ptr().add(k) as *mut i64) = _mm_cvtsi128_si64(d8);
            }

            // Precompute 6 AVX2 chunks of abs(qxs) and abs(qxd) (each chunk = 32 bytes!)
            let sp = qxs.0.as_ptr();
            let dp = qxd.0.as_ptr();
            let mut s_raw = [zero_i; 6];
            let mut s_abs = [zero_i; 6];
            let mut d_raw = [zero_i; 6];
            let mut d_abs = [zero_i; 6];
            for c in 0..6usize {
                let sv = _mm256_load_si256(sp.add(c * 32) as *const __m256i);
                let dv = _mm256_load_si256(dp.add(c * 32) as *const __m256i);
                s_raw[c] = sv;
                s_abs[c] = _mm256_abs_epi8(sv);
                d_raw[c] = dv;
                d_abs[c] = _mm256_abs_epi8(dv);
            }

            let hsum8 = |v: __m256i| -> i32 {
                let hi = _mm256_extracti128_si256::<1>(v);
                let lo = _mm256_castsi256_si128(v);
                let s4 = _mm_add_epi32(lo, hi);
                let s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
                let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0x55>(s2));
                _mm_cvtsi128_si32(s1)
            };

            let mut hs_f = AlignedBuf([0.0f32; Q8_H1_PAD4]);
            let mut hd_f = AlignedBuf([0.0f32; Q8_H1_PAD4]);
            let mut hs_mask = 0u64;
            let mut hd_mask = 0u64;

            for h in 0..CF_V_LIVE_H1 {
                let mut acc_a = zero_i;
                let mut acc_b = zero_i;
                let wp = Q8_W1P.0.get_unchecked(h).as_ptr();
                let wm = Q8_W1M.0.get_unchecked(h).as_ptr();
                for c in 0..6usize {
                    let wvp = _mm256_load_si256(wp.add(c * 32) as *const __m256i);
                    let wvm = _mm256_load_si256(wm.add(c * 32) as *const __m256i);
                    let pp = _mm256_maddubs_epi16(s_abs[c], _mm256_sign_epi8(wvp, s_raw[c]));
                    let pm = _mm256_maddubs_epi16(d_abs[c], _mm256_sign_epi8(wvm, d_raw[c]));
                    acc_a = _mm256_add_epi32(acc_a, _mm256_madd_epi16(pp, ones16));
                    acc_b = _mm256_add_epi32(acc_b, _mm256_madd_epi16(pm, ones16));
                }
                let a = Q8_B1.0[h] + hsum8(acc_a);
                let b = hsum8(acc_b);
                let h0 = (a + b).max(0);
                let h1 = (a - b).max(0);
                let hs = (h0 + h1) as f32;
                let hd = (h0 - h1) as f32;
                *hs_f.0.get_unchecked_mut(h) = hs;
                *hd_f.0.get_unchecked_mut(h) = hd;
                if hs != 0.0 { hs_mask |= 1u64 << h; }
                if hd != 0.0 { hd_mask |= 1u64 << h; }
            }

            let mut a2 = [zero_f; CF_VALUE_H2 / 8];
            let b2_ptr = CF_V_B2_PACK.0.as_ptr();
            for c in 0..(CF_VALUE_H2 / 8) {
                a2[c] = _mm256_loadu_ps(b2_ptr.add(c * 8));
            }
            let mut b2 = [zero_f; CF_VALUE_H2 / 8];
            while hs_mask != 0 {
                let hh = hs_mask.trailing_zeros() as usize;
                hs_mask &= hs_mask - 1;
                let s = _mm256_set1_ps(*hs_f.0.get_unchecked(hh));
                let rp = Q8_W2P.0.get_unchecked(hh).as_ptr();
                for c in 0..(CF_VALUE_H2 / 8) {
                    a2[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), s, a2[c]);
                }
            }
            while hd_mask != 0 {
                let hh = hd_mask.trailing_zeros() as usize;
                hd_mask &= hd_mask - 1;
                let d = _mm256_set1_ps(*hd_f.0.get_unchecked(hh));
                let rp = Q8_W2M.0.get_unchecked(hh).as_ptr();
                for c in 0..(CF_VALUE_H2 / 8) {
                    b2[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), d, b2[c]);
                }
            }
            let mut acc = zero_f;
            let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
            for c in 0..(CF_VALUE_H2 / 8) {
                let d = _mm256_sub_ps(
                    _mm256_max_ps(_mm256_add_ps(a2[c], b2[c]), zero_f),
                    _mm256_max_ps(_mm256_sub_ps(a2[c], b2[c]), zero_f),
                );
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(wo_ptr.add(c * 8)), d, acc);
            }
            let tot = _mm256_add_ps(z_lin_v, acc);
            let hi = _mm256_extractf128_ps::<1>(tot);
            let lo = _mm256_castps256_ps128(tot);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            let res = _mm_cvtss_f32(s1);
            if res == 0.0 { 0.0 } else { res }
        }
    }

    #[allow(dead_code)]
    fn eval_scalar_i8(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
        let mut qxs = [0i32; CF_VALUE_SIDE_DIM];
        let mut qxd = [0i32; CF_VALUE_SIDE_DIM];
        let mut z_lin = 0.0f32;
        for k in 0..CF_VALUE_SIDE_DIM {
            z_lin += CF_V_W_LIN_PACK.0[k] * (x0[k] - x1[k]);
            let a = (x0[k] * SX).round().clamp(-63.0, 63.0) as i32;
            let b = (x1[k] * SX).round().clamp(-63.0, 63.0) as i32;
            qxs[k] = a + b;
            qxd[k] = a - b;
        }
        let mut a2 = CF_V_B2_PACK.0;
        let mut b2 = [0.0f32; CF_VALUE_H2];
        for h in 0..CF_V_LIVE_H1 {
            let mut a = Q8_B1.0[h];
            let mut b = 0i32;
            for k in 0..CF_VALUE_SIDE_DIM {
                a += qxs[k] * (Q8_W1P.0[h][k] as i32);
                b += qxd[k] * (Q8_W1M.0[h][k] as i32);
            }
            let h0 = (a + b).max(0);
            let h1 = (a - b).max(0);
            let hs = (h0 + h1) as f32;
            let hd = (h0 - h1) as f32;
            if hs != 0.0 {
                for j in 0..CF_VALUE_H2 { a2[j] += hs * Q8_W2P.0[h][j]; }
            }
            if hd != 0.0 {
                for j in 0..CF_VALUE_H2 { b2[j] += hd * Q8_W2M.0[h][j]; }
            }
        }
        let mut z_res = 0.0f32;
        for j in 0..CF_VALUE_H2 {
            let d = relu(a2[j] + b2[j]) - relu(a2[j] - b2[j]);
            z_res += CF_V_W_OUT_PACK.0[j] * d;
        }
        let res = z_lin + z_res;
        if res == 0.0 { 0.0 } else { res }
    }
}

#[cfg(all(not(feature = "quant-i8"), target_arch = "aarch64"))]
#[inline]
fn eval_cf_full_simd(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    use core::arch::aarch64::*;
    use core::mem::MaybeUninit;
    const VEC_H1: usize = CF_V_LIVE_H1_PAD / 4;
    const VEC_H2: usize = CF_VALUE_H2 / 4;
    unsafe {
        let mut xs_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
        let mut xd_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
        let xsp = xs_buf.as_mut_ptr() as *mut f32;
        let xdp = xd_buf.as_mut_ptr() as *mut f32;
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let wl_ptr = CF_V_W_LIN_PACK.0.as_ptr();

        let zero = vdupq_n_f32(0.0);
        let bit_w = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut z_lin_v = zero;
        let mut xs_mask = [0u64; 3];
        let mut xd_mask = [0u64; 3];

        // Branchless 4-wide NEON feature sum/diff + linear dot + 192-bit non-zero bitmasks.
        for g in 0..3usize {
            let mut sm = 0u64;
            let mut dm = 0u64;
            let base = g * 64;
            for c in 0..16usize {
                let k = base + c * 4;
                let a = vld1q_f32(p0.add(k));
                let b = vld1q_f32(p1.add(k));
                let xs = vaddq_f32(a, b);
                let xd = vsubq_f32(a, b);
                vst1q_f32(xsp.add(k), xs);
                vst1q_f32(xdp.add(k), xd);
                z_lin_v = vfmaq_f32(z_lin_v, vld1q_f32(wl_ptr.add(k)), xd);
                let s_nz = vmvnq_u32(vceqq_f32(xs, zero));
                let d_nz = vmvnq_u32(vceqq_f32(xd, zero));
                let sb = vaddvq_u32(vandq_u32(s_nz, bit_w)) as u64;
                let db = vaddvq_u32(vandq_u32(d_nz, bit_w)) as u64;
                sm |= sb << (c * 4);
                dm |= db << (c * 4);
            }
            xs_mask[g] = sm & CF_V_W1_PLUS_MASK[g];
            xd_mask[g] = dm & CF_V_W1_MINUS_MASK[g];
        }

        // Layer 1A: accumulate a1[0..PAD] in NEON registers (zero stack spills).
        let mut a1_v = [zero; VEC_H1];
        let b1_ptr = CF_V_B1_PACK.0.as_ptr();
        for c in 0..VEC_H1 {
            a1_v[c] = vld1q_f32(b1_ptr.add(c * 4));
        }
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xs_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let s = vdupq_n_f32(*xsp.add(k));
                let rp = CF_V_W1_PLUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    a1_v[c] = vfmaq_f32(a1_v[c], vld1q_f32(rp.add(c * 4)), s);
                }
            }
        }
        // Spill a1 once (176B) before Pass 1B so Pass 1B also gets all registers cleanly.
        let mut a1_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let a1p = a1_buf.as_mut_ptr() as *mut f32;
        for c in 0..VEC_H1 {
            vst1q_f32(a1p.add(c * 4), a1_v[c]);
        }

        // Layer 1B: accumulate b1[0..PAD] in NEON registers.
        let mut b1_v = [zero; VEC_H1];
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xd_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let d = vdupq_n_f32(*xdp.add(k));
                let rp = CF_V_W1_MINUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    b1_v[c] = vfmaq_f32(b1_v[c], vld1q_f32(rp.add(c * 4)), d);
                }
            }
        }

        // ReLU + Siamese sum/diff + 64-bit active masks for Layer 2 (zero _bzero!).
        let mut hs_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let mut hd_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let hsp = hs_buf.as_mut_ptr() as *mut f32;
        let hdp = hd_buf.as_mut_ptr() as *mut f32;
        let mut hs_mask = 0u64;
        let mut hd_mask = 0u64;
        for c in 0..VEC_H1 {
            let a = vld1q_f32(a1p.add(c * 4));
            let b = b1_v[c];
            let h0 = vmaxq_f32(vaddq_f32(a, b), zero);
            let h1 = vmaxq_f32(vsubq_f32(a, b), zero);
            let hs = vaddq_f32(h0, h1);
            let hd = vsubq_f32(h0, h1);
            vst1q_f32(hsp.add(c * 4), hs);
            vst1q_f32(hdp.add(c * 4), hd);
            let sb = vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(hs, zero)), bit_w)) as u64;
            let db = vaddvq_u32(vandq_u32(vmvnq_u32(vceqq_f32(hd, zero)), bit_w)) as u64;
            hs_mask |= sb << (c * 4);
            hd_mask |= db << (c * 4);
        }
        let live_clip = if CF_V_LIVE_H1 >= 64 { u64::MAX } else { (1u64 << CF_V_LIVE_H1) - 1 };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        // Layer 2: split a2 and b2 over sparse bitmasks (6 NEON regs each, zero spills!).
        let mut a2_v = [zero; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = vld1q_f32(b2_ptr.add(c * 4));
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = vdupq_n_f32(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                a2_v[c] = vfmaq_f32(a2_v[c], vld1q_f32(rp.add(c * 4)), s);
            }
        }
        let mut b2_v = [zero; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = vdupq_n_f32(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                b2_v[c] = vfmaq_f32(b2_v[c], vld1q_f32(rp.add(c * 4)), d);
            }
        }

        // Output layer + symmetric pairwise reduction (0-ULP antisymmetric!).
        let mut acc = zero;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let a = a2_v[c];
            let b = b2_v[c];
            let d = vsubq_f32(vmaxq_f32(vaddq_f32(a, b), zero), vmaxq_f32(vsubq_f32(a, b), zero));
            acc = vfmaq_f32(acc, vld1q_f32(wo_ptr.add(c * 4)), d);
        }
        let tot = vaddq_f32(z_lin_v, acc);
        let sum2 = vadd_f32(vget_low_f32(tot), vget_high_f32(tot));
        vget_lane_f32::<0>(sum2) + vget_lane_f32::<1>(sum2)
    }
}

#[cfg(all(not(feature = "quant-i8"), target_arch = "x86_64"))]
#[inline]
fn eval_cf_full_simd(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx2", target_feature = "fma"))]
    {
        return unsafe { eval_cf_full_avx512(x0, x1) };
    }
    #[cfg(all(
        target_feature = "avx2",
        target_feature = "fma",
        not(target_feature = "avx512f")
    ))]
    {
        return unsafe { eval_cf_full_avx2(x0, x1) };
    }
    #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe { eval_cf_full_avx512(x0, x1) };
            }
            return unsafe { eval_cf_full_avx2(x0, x1) };
        }
        eval_cf_full_scalar(x0, x1)
    }
}

#[cfg(all(not(feature = "quant-i8"), target_arch = "x86_64"))]
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn eval_cf_full_avx512(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    use core::arch::x86_64::*;
    use core::mem::MaybeUninit;
    const VEC_H1: usize = CF_V_LIVE_H1_PAD / 16;
    const VEC_H2: usize = CF_VALUE_H2 / 8;
    unsafe {
        let mut xs_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
        let mut xd_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
        let xsp = xs_buf.as_mut_ptr() as *mut f32;
        let xdp = xd_buf.as_mut_ptr() as *mut f32;
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let wl_ptr = CF_V_W_LIN_PACK.0.as_ptr();
        let zero512 = _mm512_setzero_ps();
        let mut z_lin_v = zero512;
        let mut xs_mask = [0u64; 3];
        let mut xd_mask = [0u64; 3];
        for g in 0..3usize {
            let mut sm = 0u64;
            let mut dm = 0u64;
            let base = g * 64;
            for c in 0..4usize {
                let k = base + c * 16;
                let a = _mm512_loadu_ps(p0.add(k));
                let b = _mm512_loadu_ps(p1.add(k));
                let xs = _mm512_add_ps(a, b);
                let xd = _mm512_sub_ps(a, b);
                _mm512_storeu_ps(xsp.add(k), xs);
                _mm512_storeu_ps(xdp.add(k), xd);
                z_lin_v = _mm512_fmadd_ps(_mm512_load_ps(wl_ptr.add(k)), xd, z_lin_v);
                let sb = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(xs, zero512) as u64;
                let db = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(xd, zero512) as u64;
                sm |= sb << (c * 16);
                dm |= db << (c * 16);
            }
            xs_mask[g] = sm & CF_V_W1_PLUS_MASK[g];
            xd_mask[g] = dm & CF_V_W1_MINUS_MASK[g];
        }
        let mut a1_v = [zero512; VEC_H1];
        let b1_ptr = CF_V_B1_PACK.0.as_ptr();
        for c in 0..VEC_H1 {
            a1_v[c] = _mm512_load_ps(b1_ptr.add(c * 16));
        }
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xs_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let s = _mm512_set1_ps(*xsp.add(k));
                let rp = CF_V_W1_PLUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    a1_v[c] = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(c * 16)), s, a1_v[c]);
                }
            }
        }
        let mut b1_v = [zero512; VEC_H1];
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xd_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let d = _mm512_set1_ps(*xdp.add(k));
                let rp = CF_V_W1_MINUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    b1_v[c] = _mm512_fmadd_ps(_mm512_loadu_ps(rp.add(c * 16)), d, b1_v[c]);
                }
            }
        }
        let mut hs_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let mut hd_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let hsp = hs_buf.as_mut_ptr() as *mut f32;
        let hdp = hd_buf.as_mut_ptr() as *mut f32;
        let mut hs_mask = 0u64;
        let mut hd_mask = 0u64;
        for c in 0..VEC_H1 {
            let h0 = _mm512_max_ps(_mm512_add_ps(a1_v[c], b1_v[c]), zero512);
            let h1 = _mm512_max_ps(_mm512_sub_ps(a1_v[c], b1_v[c]), zero512);
            let hs = _mm512_add_ps(h0, h1);
            let hd = _mm512_sub_ps(h0, h1);
            _mm512_storeu_ps(hsp.add(c * 16), hs);
            _mm512_storeu_ps(hdp.add(c * 16), hd);
            hs_mask |= (_mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(hs, zero512) as u64) << (c * 16);
            hd_mask |= (_mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(hd, zero512) as u64) << (c * 16);
        }
        let live_clip = if CF_V_LIVE_H1 >= 64 { u64::MAX } else { (1u64 << CF_V_LIVE_H1) - 1 };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        let zero256 = _mm256_setzero_ps();
        let mut a2_v = [zero256; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = _mm256_loadu_ps(b2_ptr.add(c * 8));
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = _mm256_set1_ps(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                a2_v[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), s, a2_v[c]);
            }
        }
        let mut b2_v = [zero256; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = _mm256_set1_ps(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                b2_v[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), d, b2_v[c]);
            }
        }
        let mut acc = zero256;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let d = _mm256_sub_ps(
                _mm256_max_ps(_mm256_add_ps(a2_v[c], b2_v[c]), zero256),
                _mm256_max_ps(_mm256_sub_ps(a2_v[c], b2_v[c]), zero256),
            );
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wo_ptr.add(c * 8)), d, acc);
        }
        let zl_lo = _mm512_castps512_ps256(z_lin_v);
        let zl_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(z_lin_v)));
        let tot = _mm256_add_ps(acc, _mm256_add_ps(zl_lo, zl_hi));
        let hi = _mm256_extractf128_ps::<1>(tot);
        let lo = _mm256_castps256_ps128(tot);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s1)
    }
}

#[cfg(all(not(feature = "quant-i8"), target_arch = "x86_64"))]
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_cf_full_avx2(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    use core::arch::x86_64::*;
    use core::mem::MaybeUninit;
    const VEC_H1: usize = CF_V_LIVE_H1_PAD / 8;
    const VEC_H2: usize = CF_VALUE_H2 / 8;
    unsafe {
        let mut xs_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
        let mut xd_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
        let xsp = xs_buf.as_mut_ptr() as *mut f32;
        let xdp = xd_buf.as_mut_ptr() as *mut f32;
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let wl_ptr = CF_V_W_LIN_PACK.0.as_ptr();
        let zero = _mm256_setzero_ps();
        let mut z_lin_v = zero;
        let mut xs_mask = [0u64; 3];
        let mut xd_mask = [0u64; 3];
        for g in 0..3usize {
            let mut sm = 0u64;
            let mut dm = 0u64;
            let base = g * 64;
            for c in 0..8usize {
                let k = base + c * 8;
                let a = _mm256_loadu_ps(p0.add(k));
                let b = _mm256_loadu_ps(p1.add(k));
                let xs = _mm256_add_ps(a, b);
                let xd = _mm256_sub_ps(a, b);
                _mm256_storeu_ps(xsp.add(k), xs);
                _mm256_storeu_ps(xdp.add(k), xd);
                z_lin_v = _mm256_fmadd_ps(_mm256_load_ps(wl_ptr.add(k)), xd, z_lin_v);
                let sb = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(xs, zero)) as u32 as u64;
                let db = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(xd, zero)) as u32 as u64;
                sm |= sb << (c * 8);
                dm |= db << (c * 8);
            }
            xs_mask[g] = sm & CF_V_W1_PLUS_MASK[g];
            xd_mask[g] = dm & CF_V_W1_MINUS_MASK[g];
        }
        let mut a1_v = [zero; VEC_H1];
        let b1_ptr = CF_V_B1_PACK.0.as_ptr();
        for c in 0..VEC_H1 {
            a1_v[c] = _mm256_loadu_ps(b1_ptr.add(c * 8));
        }
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xs_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let s = _mm256_set1_ps(*xsp.add(k));
                let rp = CF_V_W1_PLUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    a1_v[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), s, a1_v[c]);
                }
            }
        }
        let mut a1_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let a1p = a1_buf.as_mut_ptr() as *mut f32;
        for c in 0..VEC_H1 {
            _mm256_storeu_ps(a1p.add(c * 8), a1_v[c]);
        }

        let mut b1_v = [zero; VEC_H1];
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xd_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let d = _mm256_set1_ps(*xdp.add(k));
                let rp = CF_V_W1_MINUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    b1_v[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), d, b1_v[c]);
                }
            }
        }
        let mut hs_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let mut hd_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let hsp = hs_buf.as_mut_ptr() as *mut f32;
        let hdp = hd_buf.as_mut_ptr() as *mut f32;
        let mut hs_mask = 0u64;
        let mut hd_mask = 0u64;
        for c in 0..VEC_H1 {
            let a = _mm256_loadu_ps(a1p.add(c * 8));
            let b = b1_v[c];
            let h0 = _mm256_max_ps(_mm256_add_ps(a, b), zero);
            let h1 = _mm256_max_ps(_mm256_sub_ps(a, b), zero);
            let hs = _mm256_add_ps(h0, h1);
            let hd = _mm256_sub_ps(h0, h1);
            _mm256_storeu_ps(hsp.add(c * 8), hs);
            _mm256_storeu_ps(hdp.add(c * 8), hd);
            hs_mask |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(hs, zero)) as u32 as u64) << (c * 8);
            hd_mask |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(hd, zero)) as u32 as u64) << (c * 8);
        }
        let live_clip = if CF_V_LIVE_H1 >= 64 { u64::MAX } else { (1u64 << CF_V_LIVE_H1) - 1 };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        let mut a2_v = [zero; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = _mm256_loadu_ps(b2_ptr.add(c * 8));
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = _mm256_set1_ps(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                a2_v[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), s, a2_v[c]);
            }
        }
        let mut b2_v = [zero; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = _mm256_set1_ps(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                b2_v[c] = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(c * 8)), d, b2_v[c]);
            }
        }
        let mut acc = zero;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let d = _mm256_sub_ps(
                _mm256_max_ps(_mm256_add_ps(a2_v[c], b2_v[c]), zero),
                _mm256_max_ps(_mm256_sub_ps(a2_v[c], b2_v[c]), zero),
            );
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wo_ptr.add(c * 8)), d, acc);
        }
        let tot = _mm256_add_ps(z_lin_v, acc);
        let hi = _mm256_extractf128_ps::<1>(tot);
        let lo = _mm256_castps256_ps128(tot);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s1)
    }
}

#[cfg(all(not(feature = "quant-i8"), not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[inline]
fn eval_cf_full_simd(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    eval_cf_full_scalar(x0, x1)
}

#[cfg(all(not(feature = "quant-i8"), not(target_arch = "aarch64")))]
#[allow(dead_code)]
#[inline]
fn eval_cf_full_scalar(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    use core::mem::MaybeUninit;
    let mut z_lin = 0.0f32;
    let mut xs_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
    let mut xd_buf = MaybeUninit::<[f32; CF_VALUE_SIDE_DIM]>::uninit();
    let mut xs_mask = [0u64; 3];
    let mut xd_mask = [0u64; 3];
    let xsp = xs_buf.as_mut_ptr() as *mut f32;
    let xdp = xd_buf.as_mut_ptr() as *mut f32;
    unsafe {
        for k in 0..CF_VALUE_SIDE_DIM {
            let a = x0[k];
            let b = x1[k];
            let xs = a + b;
            let xd = a - b;
            *xsp.add(k) = xs;
            *xdp.add(k) = xd;
            if xs != 0.0 {
                xs_mask[k >> 6] |= 1u64 << (k & 63);
            }
            if xd != 0.0 {
                z_lin += CF_V_W_LIN_PACK.0[k] * xd;
                xd_mask[k >> 6] |= 1u64 << (k & 63);
            }
        }
        let mut a1 = CF_V_B1_PACK.0;
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xs_mask[g] & CF_V_W1_PLUS_MASK[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let s = *xsp.add(k);
                let row = &CF_V_W1_PLUS_PACK.0[k];
                for h in 0..CF_V_LIVE_H1_PAD {
                    a1[h] += s * row[h];
                }
            }
        }
        let mut b1 = [0.0f32; CF_V_LIVE_H1_PAD];
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xd_mask[g] & CF_V_W1_MINUS_MASK[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let d = *xdp.add(k);
                let row = &CF_V_W1_MINUS_PACK.0[k];
                for h in 0..CF_V_LIVE_H1_PAD {
                    b1[h] += d * row[h];
                }
            }
        }
        let mut a2 = CF_V_B2_PACK.0;
        let mut b2 = [0.0f32; CF_VALUE_H2];
        for h in 0..CF_V_LIVE_H1 {
            let h0 = relu(a1[h] + b1[h]);
            let h1 = relu(a1[h] - b1[h]);
            let hs = h0 + h1;
            if hs != 0.0 {
                let row = &CF_V_W2_PLUS_PACK.0[h];
                for j in 0..CF_VALUE_H2 {
                    a2[j] += hs * row[j];
                }
            }
            let hd = h0 - h1;
            if hd != 0.0 {
                let row = &CF_V_W2_MINUS_PACK.0[h];
                for j in 0..CF_VALUE_H2 {
                    b2[j] += hd * row[j];
                }
            }
        }
        let mut z_res = 0.0f32;
        for j in 0..CF_VALUE_H2 {
            let d = relu(a2[j] + b2[j]) - relu(a2[j] - b2[j]);
            z_res += CF_V_W_OUT_PACK.0[j] * d;
        }
        z_lin + z_res
    }
}

#[inline]
fn active_perish_extra_side(cb: &CompactBattle, table: &MatchTable, side: usize) -> [f32; 16] {
    let mut e = [0.0f32; 16];
    let opp = 1 - side;
    let act = (cb.sides[side].active_idx as usize).min(2);
    let a_idx = side * 3 + act;
    if (cb.sides[side].alive_mask & (1 << act)) == 0 || cb.mons[a_idx].hp() <= 0 {
        return e;
    }
    let my_alive_cnt = cb.sides[side].alive_mask.count_ones();
    let opp_alive_cnt = cb.sides[opp].alive_mask.count_ones();
    let a_mon = &cb.mons[a_idx];
    let nm = table.mons[a_idx].num_moves as usize;
    let is_encored = (a_mon.vol_flags & vol_bit::ENCORE) != 0;
    let enc_slot = a_mon.encore_slot() as usize;
    let mut has_ml = false;
    let mut has_ps = false;
    let mut has_prot = false;
    let mut has_true_phaze = false;
    let mut has_bp = false;
    let mut has_rec = false;
    for m in 0..nm {
        if a_mon.pp[m] == 0 || a_mon.is_slot_disabled(m) || (is_encored && m != enc_slot) {
            continue;
        }
        let ms = &table.move_specs[a_idx][m];
        if ms.is_protect {
            has_prot = true;
        }
        if ms.is_half_heal || ms.is_rest || ms.special_kind == SpecialMoveKind::WeatherHeal {
            has_rec = true;
        }
        match ms.special_kind {
            SpecialMoveKind::MeanLook => has_ml = true,
            SpecialMoveKind::PerishSong => has_ps = true,
            SpecialMoveKind::Phaze => has_true_phaze = true,
            SpecialMoveKind::BatonPass => has_bp = true,
            _ => {}
        }
    }
    let is_trapped = a_mon.is_trapped();
    let has_perish = (a_mon.vol_flags & vol_bit::PERISH_SONG) != 0;
    let p_turns = if has_perish { a_mon.perish_turns() } else { 0 };
    let sc = a_mon.stall_counter_ext().min(3);

    e[0] = if is_trapped { 1.0 } else { 0.0 };
    e[1] = if is_encored { 1.0 } else { 0.0 };
    e[2] = if has_ml { 1.0 } else { 0.0 };
    e[3] = if has_ps { 1.0 } else { 0.0 };
    e[4] = if has_ml && has_ps { 1.0 } else { 0.0 };
    e[5] = if has_prot { 1.0 } else { 0.0 };
    e[6] = (sc as f32) / 3.0;
    e[7] = if p_turns == 1 { 1.0 } else { 0.0 };
    e[8] = if p_turns == 2 { 1.0 } else { 0.0 };
    e[9] = if p_turns == 3 { 1.0 } else { 0.0 };
    e[10] = if has_true_phaze { 1.0 } else { 0.0 };
    e[11] = if has_bp { 1.0 } else { 0.0 };
    let can_sw = !is_trapped && my_alive_cnt >= 2;
    let trap_ne = is_trapped && !has_bp && !(has_true_phaze && opp_alive_cnt >= 2);
    let can_stall = can_sw && (has_prot || has_rec);
    e[13] = if can_sw { 1.0 } else { 0.0 };
    e[14] = if trap_ne { 1.0 } else { 0.0 };
    e[15] = if can_stall { 1.0 } else { 0.0 };
    e
}

#[inline]
fn perish_rules_side(
    x_me: &[f32; CF_VALUE_SIDE_DIM],
    x_foe: &[f32; CF_VALUE_SIDE_DIM],
    e_me: &[f32; 16],
    e_foe: &[f32; 16],
) -> [f32; CF_V_PERISH_RULE_DIM] {
    let trap_ne = e_me[14];
    let p1 = e_me[7];
    let p2 = e_me[8];
    let p3 = e_me[9];
    let p_any = (p1 + p2 + p3).clamp(0.0, 1.0);
    let p0 = 1.0 - p_any;

    let foe_ps = e_foe[3];
    let foe_can_esc = e_foe[13];
    let foe_can_stall = e_foe[15];
    let foe_stall = e_foe[6];
    let foe_hp = x_foe[1];

    let my_dm_vs_foe = x_me[68];
    let my_dmg_low = (1.0 - my_dm_vs_foe / 0.50).clamp(0.0, 1.0);
    let my_dmg_hi = ((my_dm_vs_foe - 0.35) / 0.50).clamp(0.0, 1.0);
    let no_bench = if x_me[113] < 0.45 { 1.0 } else { 0.0 };
    let has_esc_move = e_me[10].max(e_me[11]);

    [
        trap_ne * p0 * foe_ps * foe_can_esc,
        trap_ne * p0 * (1.0 - foe_ps),
        trap_ne * p3 * foe_can_esc,
        trap_ne * p2 * foe_can_esc,
        trap_ne * p1 * foe_can_esc,
        trap_ne * p_any * foe_can_stall,
        trap_ne * p_any * foe_can_esc * foe_hp,
        trap_ne * p_any * foe_can_esc * my_dmg_low,
        trap_ne * p_any * foe_can_esc * foe_stall,
        trap_ne * p0 * foe_ps * foe_can_esc * foe_stall,
        trap_ne * p0 * foe_ps * foe_can_esc * my_dmg_low,
        trap_ne * p0 * foe_ps * foe_can_esc * my_dmg_hi,
        (p1 + 0.75 * p2) * no_bench,
        e_me[0] * p_any * has_esc_move,
        e_me[1],
    ]
}

/// Fast-path 0-ULP antisymmetric 15-rule mechanical Perish/Trap/Protect/Encore logit patch.
/// Returns exact `0.0` in `< 1 ns` on ordinary boards where neither active mon is trapped,
/// Encored, or under Perish Song.
#[inline]
pub fn eval_cf_perish_patch_logit(
    cb: &CompactBattle,
    table: &MatchTable,
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    let a0 = &cb.mons[(cb.sides[0].active_idx as usize).min(2)];
    let a1 = &cb.mons[3 + (cb.sides[1].active_idx as usize).min(2)];
    const MASK: u16 = vol_bit::PERISH_SONG | vol_bit::ENCORE | vol_bit::TRAPPED_OR_LOCKED;
    if ((a0.vol_flags | a1.vol_flags) & MASK) == 0
        && !a0.partially_trapped()
        && !a1.partially_trapped()
    {
        return 0.0;
    }
    let e0 = active_perish_extra_side(cb, table, 0);
    let e1 = active_perish_extra_side(cb, table, 1);
    let r0 = perish_rules_side(x0, x1, &e0, &e1);
    let r1 = perish_rules_side(x1, x0, &e1, &e0);
    let mut z = 0.0f32;
    for k in 0..CF_V_PERISH_RULE_DIM {
        z += CF_V_W_PERISH[k] * (r0[k] - r1[k]);
    }
    z
}

/// Evaluate embedded Direct Raw-Board `CF-V_net v8` (`Lin192 + 48 -> 24` Siamese residual
/// + 15-rule `V_perish`, exact 0-ULP antisymmetry).
/// Preserves exact terminals, `n0 + n1 <= 3` `EvalBlindspot + linear.rs`, and outer `relay.rs` lift.
#[inline]
pub fn evaluate_cf_value(
    cb: &CompactBattle,
    table: &MatchTable,
    cache: Option<&TempoMatchCache>,
    leaf_temp: f64,
) -> f64 {
    if cb.outcome != 0 {
        return match cb.outcome {
            1 => 1.0,
            2 => 0.0,
            _ => 0.5,
        };
    }
    if let Some(v) = compact_turn_limit_outcome(cb, table) {
        return v;
    }
    let w = EvalWeights::default();
    let n0 = cb.sides[0].alive_mask.count_ones();
    let n1 = cb.sides[1].alive_mask.count_ones();
    if n0 + n1 <= 3 {
        return compact_eval01_blindspot_norelay(cb, table, &w);
    }
    if !CF_VALUE_WEIGHTS_LOADED {
        return compact_eval01_blindspot_norelay(cb, table, &w);
    }

    let (x0, x1) = extract_raw_value_features(cb, table, cache);
    let z = eval_cf_value_logit_from_features(&x0, &x1)
        + eval_cf_perish_patch_logit(cb, table, &x0, &x1);

    let z64 = (f64::from(z) / leaf_temp.max(0.1)).clamp(-20.0, 20.0);
    let v_base = 1.0 / (1.0 + (-z64).exp());
    crate::relay::apply_relay_leaf_lift(cb, table, &w, v_base).clamp(0.000_1, 0.999_9)
}

/// Evaluate `CF-V_net` on a `0r` leaf while resolving any pending post-KO / Baton-Pass forced
/// switches (`request == 2`) directly with `evaluate_cf_value` (replacing slow `EvalBlindspot`
/// double-evaluations with exact `CF-V_net` minimax over the `<= 2` legal bench targets!).
#[inline]
pub fn evaluate_cf_value_resolving_switches(
    cb: &CompactBattle,
    table: &MatchTable,
    cache: Option<&TempoMatchCache>,
    leaf_temp: f64,
) -> f64 {
    if cb.sides[0].request != 2 && cb.sides[1].request != 2 {
        return evaluate_cf_value(cb, table, cache, leaf_temp);
    }
    evaluate_cf_value_resolving_switches_depth(cb, table, cache, leaf_temp, 0)
}

fn evaluate_cf_value_resolving_switches_depth(
    cb: &CompactBattle,
    table: &MatchTable,
    cache: Option<&TempoMatchCache>,
    leaf_temp: f64,
    depth: u8,
) -> f64 {
    if cb.outcome != 0 {
        return match cb.outcome {
            1 => 1.0,
            2 => 0.0,
            _ => 0.5,
        };
    }
    if let Some(v) = compact_turn_limit_outcome(cb, table) {
        return v;
    }
    let r0 = cb.sides[0].request == 2;
    let r1 = cb.sides[1].request == 2;
    if !r0 && !r1 {
        return evaluate_cf_value(cb, table, cache, leaf_temp);
    }
    if depth >= 2 {
        let mut sim = *cb;
        crate::tempo::resolve_compact_forced_switches(&mut sim, table, &EvalWeights::default());
        return evaluate_cf_value(&sim, table, cache, leaf_temp);
    }
    let mut a0 = [0u8; 7];
    let mut a1 = [0u8; 7];
    let n0 = if r0 { cb.legal_actions(table, 0, &mut a0).min(2) } else { 0 };
    let n1 = if r1 { cb.legal_actions(table, 1, &mut a1).min(2) } else { 0 };
    if r0 && !r1 && n0 > 0 {
        let mut best_v = f64::NEG_INFINITY;
        for i in 0..n0 {
            let mut sim = *cb;
            crate::mcts::apply_compact_actions_with_bp_target(&mut sim, table, [a0[i], 7]);
            let v = if sim.outcome == 0 && (sim.sides[0].request == 2 || sim.sides[1].request == 2) {
                evaluate_cf_value_resolving_switches_depth(&sim, table, cache, leaf_temp, depth + 1)
            } else {
                evaluate_cf_value(&sim, table, cache, leaf_temp)
            };
            if v > best_v {
                best_v = v;
            }
        }
        return best_v;
    }
    if r1 && !r0 && n1 > 0 {
        let mut best_v = f64::INFINITY;
        for j in 0..n1 {
            let mut sim = *cb;
            crate::mcts::apply_compact_actions_with_bp_target(&mut sim, table, [7, a1[j]]);
            let v = if sim.outcome == 0 && (sim.sides[0].request == 2 || sim.sides[1].request == 2) {
                evaluate_cf_value_resolving_switches_depth(&sim, table, cache, leaf_temp, depth + 1)
            } else {
                evaluate_cf_value(&sim, table, cache, leaf_temp)
            };
            if v < best_v {
                best_v = v;
            }
        }
        return best_v;
    }
    if r0 && r1 && n0 > 0 && n1 > 0 {
        // Simultaneous double-KO switch (at most 2x2): exact security value (or 2x2 Nash!).
        let mut mat = [[0.5f64; 2]; 2];
        for i in 0..n0 {
            for j in 0..n1 {
                let mut sim = *cb;
                crate::mcts::apply_compact_actions_with_bp_target(&mut sim, table, [a0[i], a1[j]]);
                mat[i][j] = if sim.outcome == 0 && (sim.sides[0].request == 2 || sim.sides[1].request == 2) {
                    evaluate_cf_value_resolving_switches_depth(&sim, table, cache, leaf_temp, depth + 1)
                } else {
                    evaluate_cf_value(&sim, table, cache, leaf_temp)
                };
            }
        }
        if n0 == 1 && n1 == 1 {
            return mat[0][0];
        } else if n0 == 1 {
            return mat[0][0].min(mat[0][1]);
        } else if n1 == 1 {
            return mat[0][0].max(mat[1][0]);
        } else {
            // Exact 2x2 zero-sum value
            let row0_min = mat[0][0].min(mat[0][1]);
            let row1_min = mat[1][0].min(mat[1][1]);
            let maxmin = row0_min.max(row1_min);
            let col0_max = mat[0][0].max(mat[1][0]);
            let col1_max = mat[0][1].max(mat[1][1]);
            let minmax = col0_max.min(col1_max);
            if maxmin >= minmax - 1e-12 {
                return 0.5 * (maxmin + minmax);
            }
            let denom = (mat[0][0] + mat[1][1]) - (mat[0][1] + mat[1][0]);
            if denom.abs() > 1e-12 {
                return ((mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]) / denom)
                    .clamp(0.000_1, 0.999_9);
            }
            return 0.5 * (maxmin + minmax);
        }
    }
    evaluate_cf_value(cb, table, cache, leaf_temp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc2000_engine::battle::PokemonSet;
    use nc2000_engine::dex::Dex;
    use nc2000_engine::state::Battle;
    use serde_json::json;

    fn mk(species: &str, level: u8, item: &str, moves: &[&str]) -> PokemonSet {
        serde_json::from_value(json!({
            "name": species,
            "species": species,
            "item": item,
            "ability": "No Ability",
            "moves": moves,
            "level": level,
            "evs": {"hp": 255, "atk": 255, "def": 255, "spa": 255, "spd": 255, "spe": 255},
            "ivs": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30, "spe": 30},
            "happiness": 255,
            "gender": "M"
        }))
        .unwrap()
    }

    fn start_b(dex: &Dex, p1: &[PokemonSet], p2: &[PokemonSet]) -> Battle {
        let mut b = Battle::from_fixture(dex, "1,2,3,4", p1, p2).unwrap();
        let pk = |n| match n {
            1 => "team 1",
            2 => "team 1,2",
            _ => "team 1,2,3",
        };
        b.choose(dex, 0, pk(p1.len())).unwrap();
        b.choose(dex, 1, pk(p2.len())).unwrap();
        b
    }

    #[test]
    fn adversarial_perish_encore_blocks_baton_pass_escape() {
        let dex = conformance::load_dex();
        let team = vec![
            mk("Umbreon", 50, "", &["Tackle", "Baton Pass"]),
            mk("Snorlax", 50, "", &["Body Slam"]),
        ];
        let foe = vec![
            mk("Misdreavus", 50, "", &["Mean Look", "Perish Song"]),
            mk("Zapdos", 50, "", &["Thunderbolt"]),
        ];
        let (table, mut cb) = CompactBattle::from_battle(&start_b(&dex, &team, &foe), &dex);
        cb.mons[0].vol_flags |= vol_bit::TRAPPED_OR_LOCKED | vol_bit::ENCORE;
        cb.mons[0].set_encore_slot(0);
        let mut actions = [0; 7];
        let n = cb.legal_actions(&table, 0, &mut actions);
        assert_eq!(&actions[..n], &[0], "only the encored move is legal");
        let extra = active_perish_extra_side(&cb, &table, 0);
        assert_eq!(extra[14], 1.0, "an inaccessible Baton Pass cannot escape the trap");
    }

    #[test]
    fn adversarial_perish_encore_blocks_protect_stall() {
        let dex = conformance::load_dex();
        let team = vec![
            mk("Umbreon", 50, "", &["Tackle", "Protect"]),
            mk("Snorlax", 50, "", &["Body Slam"]),
        ];
        let foe = vec![
            mk("Misdreavus", 50, "", &["Perish Song"]),
            mk("Zapdos", 50, "", &["Thunderbolt"]),
        ];
        let (table, mut cb) = CompactBattle::from_battle(&start_b(&dex, &team, &foe), &dex);
        cb.mons[0].vol_flags |= vol_bit::ENCORE;
        cb.mons[0].set_encore_slot(0);
        let mut actions = [0; 7];
        let n = cb.legal_actions(&table, 0, &mut actions);
        assert!(!actions[..n].contains(&1), "Protect is blocked by Encore");
        let extra = active_perish_extra_side(&cb, &table, 0);
        assert_eq!(extra[15], 0.0, "an inaccessible Protect cannot stall");
    }

    #[test]
    fn adversarial_value_logit_is_exactly_antisymmetric() {
        let mut state = 17u32;
        for _ in 0..128 {
            let mut x = [0.0; CF_VALUE_SIDE_DIM];
            let mut y = [0.0; CF_VALUE_SIDE_DIM];
            for k in 0..CF_VALUE_SIDE_DIM {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                x[k] = (state >> 16) as f32 / 65535.0;
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                y[k] = (state >> 16) as f32 / 65535.0;
            }
            let xy = eval_cf_value_logit_from_features(&x, &y);
            let yx = eval_cf_value_logit_from_features(&y, &x);
            assert_eq!(xy.to_bits(), (-yx).to_bits());
            assert_eq!(eval_cf_value_logit_from_features(&x, &x), 0.0);
        }
    }

    #[test]
    fn compact_az_symmetry_bench_invariance_and_noop_soundness() {
        let dex = conformance::load_dex();
        let t1 = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
        ];
        let t2 = vec![
            mk("Raikou", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"]),
            mk("Skarmory", 50, "Leftovers", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
        ];

        // 1. Exact 0-ULP side-swap symmetry of Gen-1 `P_net` priors & `compact_interior_noop_mask`.
        let mut b_ab = start_b(&dex, &t1, &t2);
        b_ab.choose(&dex, 0, "move 3").unwrap(); // Curse
        b_ab.choose(&dex, 1, "move 1").unwrap(); // Thunderbolt
        let mut b_ba = start_b(&dex, &t2, &t1);
        b_ba.choose(&dex, 0, "move 1").unwrap();
        b_ba.choose(&dex, 1, "move 3").unwrap();

        let (tbl_ab, cb_ab) = CompactBattle::from_battle(&b_ab, &dex);
        let (tbl_ba, cb_ba) = CompactBattle::from_battle(&b_ba, &dex);
        let c_ab = TempoMatchCache::build(&cb_ab, &tbl_ab);
        let c_ba = TempoMatchCache::build(&cb_ba, &tbl_ba);

        let mut acts0 = [0u8; 7];
        let n0 = cb_ab.legal_actions(&tbl_ab, 0, &mut acts0);
        let mut acts1 = [0u8; 7];
        let n1 = cb_ba.legal_actions(&tbl_ba, 1, &mut acts1);
        let mut acts0_opp = [0u8; 7];
        let n0_opp = cb_ab.legal_actions(&tbl_ab, 1, &mut acts0_opp);
        let mut acts1_opp = [0u8; 7];
        let n1_opp = cb_ba.legal_actions(&tbl_ba, 0, &mut acts1_opp);
        assert_eq!(n0, n1);
        let ((p0, m0), _) = policy_priors_both(
            &cb_ab, &tbl_ab, Some(&c_ab), &acts0, n0, &acts0_opp, n0_opp, 0.02,
        );
        let (_, (p1, m1)) = policy_priors_both(
            &cb_ba, &tbl_ba, Some(&c_ba), &acts1_opp, n1_opp, &acts1, n1, 0.02,
        );
        assert_eq!(m0, m1);
        for i in 0..n0 {
            assert!((p0[i] - p1[i]).abs() < 1e-6, "policy_priors side-swap mismatch at {i}");
        }

        // 2. No-op mask soundness checks.
        // 3a. Awake Sleep Talk masked vs non-sleep foe, NOT masked vs Hypnosis Gengar!
        let zap = vec![mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Rest", "Sleep Talk"])];
        let lax = vec![mk("Snorlax", 50, "Leftovers", &["Body Slam", "Rest"])];
        let gar = vec![mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Hypnosis"])];
        let (tzl, cbzl) = CompactBattle::from_battle(&start_b(&dex, &zap, &lax), &dex);
        let mut azl = [0u8; 7];
        let nzl = cbzl.legal_actions(&tzl, 0, &mut azl);
        let mzl = compact_interior_noop_mask(&cbzl, &tzl, 0, &azl, nzl);
        assert_ne!(mzl & (1 << 2), 0, "awake Sleep Talk vs non-sleep Snorlax must be masked");

        let (tzg, cbzg) = CompactBattle::from_battle(&start_b(&dex, &zap, &gar), &dex);
        let mut azg = [0u8; 7];
        let nzg = cbzg.legal_actions(&tzg, 0, &mut azg);
        let mzg = compact_interior_noop_mask(&cbzg, &tzg, 0, &azg, nzg);
        assert_eq!(mzg & (1 << 2), 0, "awake Sleep Talk vs Hypnosis Gengar must NOT be masked");

        // 3b. Last-mon Explosion ALWAYS masked even under Destiny Bond wait_exempt.
        let boom_m = vec![mk("Gengar", 50, "", &["Thunderbolt", "Explosion"])];
        let db_m = vec![mk("Misdreavus", 50, "", &["Thunder", "Destiny Bond"])];
        let (tbm, mut cbbm) = CompactBattle::from_battle(&start_b(&dex, &boom_m, &db_m), &dex);
        cbbm.mons[3].vol_flags |= vol_bit::DESTINY_BOND;
        let mut abm = [0u8; 7];
        let nbm = cbbm.legal_actions(&tbm, 0, &mut abm);
        let mbm = compact_interior_noop_mask(&cbbm, &tbm, 0, &abm, nbm);
        assert_ne!(mbm & (1 << 1), 0, "last-mon Explosion must be masked even vs Destiny Bond");

        // 3c. Spikes already up: masked vs non-Spinner, NOT masked vs Rapid Spin foe.
        let cloy = vec![mk("Cloyster", 50, "", &["Surf", "Spikes"])];
        let spin_f = vec![mk("Forretress", 50, "", &["Rapid Spin", "Spikes"])];
        let (tcl, mut cbcl) = CompactBattle::from_battle(&start_b(&dex, &cloy, &lax), &dex);
        cbcl.sides[1].side_flags |= 1;
        let mut acl = [0u8; 7];
        let ncl = cbcl.legal_actions(&tcl, 0, &mut acl);
        assert_ne!(
            compact_interior_noop_mask(&cbcl, &tcl, 0, &acl, ncl) & (1 << 1),
            0,
            "duplicate Spikes vs non-Spinner must be masked"
        );
        let (tcs, mut cbcs) = CompactBattle::from_battle(&start_b(&dex, &cloy, &spin_f), &dex);
        cbcs.sides[1].side_flags |= 1;
        let mut acs = [0u8; 7];
        let ncs = cbcs.legal_actions(&tcs, 0, &mut acs);
        assert_eq!(
            compact_interior_noop_mask(&cbcs, &tcs, 0, &acs, ncs) & (1 << 1),
            0,
            "duplicate Spikes vs Rapid Spin foe must NOT be masked"
        );

        // 3d. Universal Ground immunity vs Zapdos-only team masked, vs Zapdos+Snorlax NOT masked.
        let eq_m = vec![mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide"])];
        let (tez, cbez) = CompactBattle::from_battle(&start_b(&dex, &eq_m, &zap), &dex);
        let mut aez = [0u8; 7];
        let nez = cbez.legal_actions(&tez, 0, &mut aez);
        assert_ne!(
            compact_interior_noop_mask(&cbez, &tez, 0, &aez, nez) & (1 << 0),
            0,
            "Earthquake vs Zapdos-only team must be masked"
        );
        let zap_lax = vec![zap[0].clone(), lax[0].clone()];
        let (tezl, cbezl) = CompactBattle::from_battle(&start_b(&dex, &eq_m, &zap_lax), &dex);
        let mut aezl = [0u8; 7];
        let nezl = cbezl.legal_actions(&tezl, 0, &mut aezl);
        assert_eq!(
            compact_interior_noop_mask(&cbezl, &tezl, 0, &aezl, nezl) & (1 << 0),
            0,
            "Earthquake vs Zapdos+Snorlax must NOT be masked (switch read!)"
        );
    }

    #[test]
    fn raw_value_features_symmetry_invariance_and_cf_perturbations() {
        let dex = conformance::load_dex();
        let t1 = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
        ];
        let t2 = vec![
            mk("Raikou", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"]),
            mk("Skarmory", 50, "Leftovers", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
        ];

        // 1. Exact 0-ULP side-swap symmetry of `extract_raw_value_features` and `evaluate_cf_value`.
        let mut b_ab = start_b(&dex, &t1, &t2);
        b_ab.choose(&dex, 0, "move 3").unwrap();
        b_ab.choose(&dex, 1, "move 1").unwrap();
        let mut b_ba = start_b(&dex, &t2, &t1);
        b_ba.choose(&dex, 0, "move 1").unwrap();
        b_ba.choose(&dex, 1, "move 3").unwrap();

        let (tbl_ab, cb_ab) = CompactBattle::from_battle(&b_ab, &dex);
        let (tbl_ba, cb_ba) = CompactBattle::from_battle(&b_ba, &dex);
        let c_ab = TempoMatchCache::build(&cb_ab, &tbl_ab);
        let c_ba = TempoMatchCache::build(&cb_ba, &tbl_ba);

        let (rx0_ab, rx1_ab) = extract_raw_value_features(&cb_ab, &tbl_ab, Some(&c_ab));
        let (rx0_ba, rx1_ba) = extract_raw_value_features(&cb_ba, &tbl_ba, Some(&c_ba));
        assert_eq!(rx0_ab, rx1_ba, "raw x0(A,B) must equal raw x1(B,A) bit-for-bit");
        assert_eq!(rx1_ab, rx0_ba, "raw x1(A,B) must equal raw x0(B,A) bit-for-bit");

        let cv_ab = evaluate_cf_value(&cb_ab, &tbl_ab, Some(&c_ab), 1.0);
        let cv_ba = evaluate_cf_value(&cb_ba, &tbl_ba, Some(&c_ba), 1.0);
        assert!(
            (cv_ab + cv_ba - 1.0).abs() < 1e-12,
            "evaluate_cf_value must sum to 1.0: {cv_ab} + {cv_ba}"
        );

        // 2. Exact 0-ULP bench-slot permutation invariance (both x0 AND x1 bit-for-bit!).
        let t1_perm = vec![t1[0].clone(), t1[2].clone(), t1[1].clone()];
        let b_orig = start_b(&dex, &t1, &t2);
        let b_perm = start_b(&dex, &t1_perm, &t2);
        let (to, cbo) = CompactBattle::from_battle(&b_orig, &dex);
        let (tp, cbp) = CompactBattle::from_battle(&b_perm, &dex);
        let co = TempoMatchCache::build(&cbo, &to);
        let cp = TempoMatchCache::build(&cbp, &tp);
        let (ox0, ox1) = extract_raw_value_features(&cbo, &to, Some(&co));
        let (px0, px1) = extract_raw_value_features(&cbp, &tp, Some(&cp));
        assert_eq!(ox0, px0, "raw bench swap must leave x0 bit-identical");
        assert_eq!(ox1, px1, "raw bench swap must leave x1 bit-identical");
    }

    #[test]
    fn cf_v3_192_features_symmetry_preview_parity_activations_and_rb_guard() {
        use crate::tempo::PreviewTempoCache;
        use nc2000_engine::compact::CompactPreviewRoster;

        let dex = conformance::load_dex();
        assert_eq!(CF_VALUE_SIDE_DIM, 192);

        // Team A: 6-mon roster exercising ALL new v3 bench/active mechanics:
        //   1: Raikou (Roar -> forced phaze, Reflect -> screen, BrightPowder)
        //   2: Cloyster (Spikes, Rapid Spin, Explosion, Surf)
        //   3: Gengar (Destiny Bond, Hypnosis, Thunderbolt, Explosion, Scope Lens)
        //   4: Venusaur (Leech Seed, Sleep Powder, Razor Leaf, Synthesis, MiracleBerry)
        //   5: Heracross (Endure, Reversal, Megahorn, Earthquake, Focus Band)
        //   6: Tauros (Double-Edge, Earthquake, Rest, Sleep Talk, Berserk Gene)
        let team_a = vec![
            mk("Raikou", 55, "BrightPowder", &["Thunderbolt", "Hidden Power Ice", "Roar", "Reflect"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Rapid Spin", "Explosion"]),
            mk("Gengar", 50, "Scope Lens", &["Thunderbolt", "Ice Punch", "Hypnosis", "Destiny Bond"]),
            mk("Venusaur", 50, "MiracleBerry", &["Razor Leaf", "Leech Seed", "Sleep Powder", "Synthesis"]),
            mk("Heracross", 50, "Focus Band", &["Endure", "Reversal", "Megahorn", "Earthquake"]),
            mk("Tauros", 50, "Berserk Gene", &["Double-Edge", "Earthquake", "Rest", "Sleep Talk"]),
        ];
        // Team B: Vaporeon (Haze - NOT forced phaze!), Snorlax, Tyranitar (Sandstorm), Skarmory, Zapdos, Starmie
        let team_b = vec![
            mk("Vaporeon", 50, "Leftovers", &["Surf", "Haze", "Rest", "Acid Armor"]),
            mk("Cloyster", 50, "Gold Berry", &["Surf", "Spikes", "Ice Beam", "Explosion"]),
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Tyranitar", 50, "Quick Claw", &["Rock Slide", "Crunch", "Sandstorm", "Earthquake"]),
            mk("Zapdos", 50, "Mint Berry", &["Thunderbolt", "Hidden Power Ice", "Rest", "Whirlwind"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Destiny Bond", "Explosion"]),
        ];

        // 1. Exact 0-ULP PreviewTempoCache::slice_for parity vs TempoMatchCache::build across multiple picks!
        let b_tp = Battle::from_fixture(&dex, "1,2,3,4", &team_a, &team_b).unwrap();
        let roster = CompactPreviewRoster::from_battle(&b_tp, &dex, None);
        let pcache = PreviewTempoCache::build_for_preview_roster(&roster, [team_a.len(), team_b.len()]);

        for &(pa, pb) in &[
            ([1u8, 2, 5], [1u8, 2, 3]), // Raikou/Cloyster/Heracross vs Vaporeon/Cloyster/Snorlax
            ([4u8, 3, 6], [4u8, 5, 6]), // Venusaur/Gengar/Tauros vs TTar/Zapdos/Gengar
            ([5u8, 2, 4], [3u8, 4, 5]), // Heracross lead vs Snorlax/TTar/Zapdos
        ] {
            let (tbl, mut cb) = roster.build_turn1([pa, pb], 0);
            cb.quick_claw_roll = 0;
            let built = TempoMatchCache::build(&cb, &tbl);
            let sliced = pcache.slice_for(&cb);
            let (xb0, xb1) = extract_raw_value_features(&cb, &tbl, Some(&built));
            let (xs0, xs1) = extract_raw_value_features(&cb, &tbl, Some(&sliced));
            let (xn0, xn1) = extract_raw_value_features(&cb, &tbl, None);
            assert_eq!(xb0, xs0, "slice_for must match TempoMatchCache::build 0-ULP on x0");
            assert_eq!(xb1, xs1, "slice_for must match TempoMatchCache::build 0-ULP on x1");
            assert_eq!(xb0[144..190], xn0[144..190], "cache=Some vs cache=None must match 0-ULP on 144..190 x0");
            assert_eq!(xb1[144..190], xn1[144..190], "cache=Some vs cache=None must match 0-ULP on 144..190 x1");
            assert!(
                (xb0[190] - xn0[190]).abs() < 0.08 && (xb0[191] - xn0[191]).abs() < 0.08,
                "unwalled threat cache=Some vs None drift too large: ({}, {}) vs ({}, {})",
                xb0[190], xb0[191], xn0[190], xn0[191]
            );
            assert!(
                (xb1[190] - xn1[190]).abs() < 0.08 && (xb1[191] - xn1[191]).abs() < 0.08,
                "unwalled threat cache=Some vs None drift too large on x1"
            );
            let vb = evaluate_cf_value(&cb, &tbl, Some(&built), 1.0);
            let vs = evaluate_cf_value(&cb, &tbl, Some(&sliced), 1.0);
            assert_eq!(vb.to_bits(), vs.to_bits(), "evaluate_cf_value slice_for parity must be 0-ULP");
        }

        // 2. Exact 0-ULP side-swap symmetry & bench-permutation invariance on all 192 features!
        let p_a = vec![team_a[0].clone(), team_a[1].clone(), team_a[4].clone()]; // Raikou, Cloyster, Heracross
        let p_a_perm = vec![team_a[0].clone(), team_a[4].clone(), team_a[1].clone()];
        let p_b = vec![team_b[0].clone(), team_b[1].clone(), team_b[2].clone()]; // Vaporeon, Cloyster, Snorlax
        let p_b_perm = vec![team_b[0].clone(), team_b[2].clone(), team_b[1].clone()];

        let (tab, cb_ab) = CompactBattle::from_battle(&start_b(&dex, &p_a, &p_b), &dex);
        let (tba, cb_ba) = CompactBattle::from_battle(&start_b(&dex, &p_b, &p_a), &dex);
        let (tap, cb_ap) = CompactBattle::from_battle(&start_b(&dex, &p_a_perm, &p_b_perm), &dex);
        let cab = TempoMatchCache::build(&cb_ab, &tab);
        let cba = TempoMatchCache::build(&cb_ba, &tba);
        let cap = TempoMatchCache::build(&cb_ap, &tap);

        let (x0_ab, x1_ab) = extract_raw_value_features(&cb_ab, &tab, Some(&cab));
        let (x0_ba, x1_ba) = extract_raw_value_features(&cb_ba, &tba, Some(&cba));
        let (x0_ap, x1_ap) = extract_raw_value_features(&cb_ap, &tap, Some(&cap));
        assert_eq!(x0_ab, x1_ba, "192-dim x0(A,B) must equal x1(B,A) 0-ULP");
        assert_eq!(x1_ab, x0_ba, "192-dim x1(A,B) must equal x0(B,A) 0-ULP");
        assert_eq!(x0_ab, x0_ap, "192-dim bench swap must leave x0 0-ULP identical");
        assert_eq!(x1_ab, x1_ap, "192-dim bench swap must leave x1 0-ULP identical");

        // 3. Verify non-zero mechanical activations on benched & active mons!
        // Side 0 = Raikou(@BrightPowder, Roar, Reflect) + benched Cloyster(Spikes, Rapid Spin) + Heracross(@Focus Band, Endure, Reversal)
        // Side 1 = Vaporeon(Haze) + benched Cloyster(@Gold Berry, Spikes) + Snorlax (all 3 grounded!)
        assert_eq!(x0_ab[177], 1.0, "active Raikou BrightPowder");
        assert_eq!(x0_ab[183], 1.0, "active Raikou Reflect screen move");
        assert_eq!(x0_ab[184], 1.0, "team_has_spikes * opp_grounded_frac = 1.0 * 3/3");
        assert_eq!(x0_ab[185], 1.0, "Raikou(Roar) + Cloyster(Spikes) must activate forced_phaze*spikes");
        assert_eq!(x0_ab[186], 1.0, "benched Cloyster Rapid Spin must activate team_has_spin");
        assert_eq!(x1_ab[184], 1.0, "Side 1 Cloyster Spikes vs 3 grounded foes = 1.0");
        assert_eq!(x1_ab[185], 0.0, "Vaporeon Haze + Cloyster Spikes must NOT activate forced_phaze*spikes");
        // Verify Cloyster & Heracross bench slots activated (one of bench 0/1 has Spikes+Spin, other has Focus Band+Endure+Reversal!)
        let b0 = &x0_ab[144..160];
        let b1 = &x0_ab[160..176];
        assert!((b0[0] + b1[0]) == 1.0, "benched Cloyster has_spikes");
        assert!((b0[1] + b1[1]) == 1.0, "benched Cloyster has_spin");
        assert!((b0[7] + b1[7]) == 1.0, "benched Heracross has_endure");
        assert!((b0[8] + b1[8]) > 0.9, "benched Heracross 200-BP Reversal threat vs Snorlax must be > 0.9, got {}", b0[8] + b1[8]);
        assert!((b0[12] + b1[12]) == 1.0, "benched Heracross Focus Band");
        assert!(b0[15] > 0.3 && b1[15] > 0.3, "bench_spe_norm populated for both bench slots");
        assert!(x0_ab[190] > 0.0 && x0_ab[191] > 0.0, "unwalled threat features populated");

        // Second check: benched Gengar(Destiny Bond, Hypnosis, Scope Lens), Venusaur(Leech Seed, MiracleBerry), Tauros(@Berserk Gene)
        let p_c = vec![team_a[3].clone(), team_a[2].clone(), team_a[5].clone()]; // Venusaur lead, Gengar + Tauros bench
        let p_d = vec![team_b[5].clone(), team_b[3].clone(), team_b[4].clone()]; // Gengar, TTar, Zapdos
        let (tcd, cb_cd) = CompactBattle::from_battle(&start_b(&dex, &p_c, &p_d), &dex);
        let ccd = TempoMatchCache::build(&cb_cd, &tcd);
        let (xc0, _) = extract_raw_value_features(&cb_cd, &tcd, Some(&ccd));
        assert_eq!(xc0[180], 1.0, "active Venusaur has_leech_seed_move");
        assert_eq!(xc0[187], 1.0, "team_has_sleep (Venusaur/Gengar)");
        assert_eq!(xc0[188], 1.0, "benched Gengar Destiny Bond activates team_has_dbond");
        assert_eq!(xc0[189], 1.0, "Venusaur activates team_has_leech_seed");
        let cb0 = &xc0[144..160];
        let cb1 = &xc0[160..176];
        assert_eq!(cb0[3] + cb1[3], 1.0, "benched Gengar has_sleep");
        assert_eq!(cb0[5] + cb1[5], 1.0, "benched Gengar has_dbond");
        assert_eq!(cb0[13] + cb1[13], 1.0, "benched Gengar Scope Lens item_rng_or_crit");
        assert_eq!(cb0[14] + cb1[14], 1.0, "benched Tauros untriggered Berserk Gene");

        // Ghost immunity check for Reversal threat: Heracross vs Gengar-only -> reversal_threat == 0.0!
        let hera_only = vec![team_a[4].clone()];
        let gar_only = vec![team_b[5].clone()];
        let (thg, cbhg) = CompactBattle::from_battle(&start_b(&dex, &hera_only, &gar_only), &dex);
        let chg = TempoMatchCache::build(&cbhg, &thg);
        let (xhg0, _) = extract_raw_value_features(&cbhg, &thg, Some(&chg));
        assert_eq!(xhg0[176], 1.0, "active Heracross Focus Band");
        assert_eq!(xhg0[181], 1.0, "active Heracross Endure");
        assert_eq!(xhg0[182], 0.0, "Heracross Reversal vs Gengar-only must be 0.0 (Ghost immune!)");
    }

    #[cfg(feature = "eval-ablation")]
    #[test]
    fn v6_i8_l1l2_antisymmetry_and_trapped_dominance() {
        let mut state = 31u32;
        for mode in [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8] {
            set_value_ablation(mode);
            for _ in 0..64 {
                let mut x = [0.0; CF_VALUE_SIDE_DIM];
                let mut y = [0.0; CF_VALUE_SIDE_DIM];
                for k in 0..CF_VALUE_SIDE_DIM {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    x[k] = (state >> 16) as f32 / 65535.0;
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    y[k] = (state >> 16) as f32 / 65535.0;
                }
                let xy = eval_cf_value_logit_from_features(&x, &y);
                let yx = eval_cf_value_logit_from_features(&y, &x);
                assert_eq!(xy.to_bits(), (-yx).to_bits(), "mode {mode} antisymmetry");
                assert_eq!(eval_cf_value_logit_from_features(&x, &x), 0.0, "mode {mode} diag");
                if mode == 5 {
                    set_value_ablation(0);
                    let prod_xy = eval_cf_value_logit_from_features(&x, &y);
                    assert!(
                        (xy - prod_xy).abs() < 1e-4,
                        "prod v8 must match V8_QSYM ablation: {prod_xy} vs {xy}"
                    );
                    set_value_ablation(mode);
                }
            }
        }
        // Check trapped-dominance invariance under v6_40x24_i8 and v6_32x24_i8
        let dex = conformance::load_dex();
        let victim = [
            mk("Snorlax", 50, "", &["Curse", "Body Slam"]),
            mk("Raikou", 50, "", &["Thunderbolt"]),
            mk("Starmie", 50, "", &["Surf"]),
        ];
        let trapper = [
            mk("Misdreavus", 50, "", &["Mean Look", "Protect", "Thunder", "Pain Split"]),
            mk("Zapdos", 50, "", &["Thunderbolt"]),
            mk("Skarmory", 50, "", &["Drill Peck"]),
        ];
        let (table, mut trapped) = CompactBattle::from_battle(&start_b(&dex, &victim, &trapper), &dex);
        trapped.step_turn(&table, [0, 0]);
        assert!(trapped.mons[0].is_trapped());
        let mut free = trapped;
        free.mons[0].vol_flags &= !vol_bit::TRAPPED_OR_LOCKED;
        let cache = TempoMatchCache::build(&free, &table);
        for mode in [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8] {
            set_value_ablation(mode);
            let restricted = evaluate_cf_value(&trapped, &table, Some(&cache), 1.0);
            let unrestricted = evaluate_cf_value(&free, &table, Some(&cache), 1.0);
            assert!(
                restricted <= unrestricted + 1e-6,
                "mode {mode}: trapped={restricted:.6} > free={unrestricted:.6}"
            );
        }
        set_value_ablation(0);
    }
}
