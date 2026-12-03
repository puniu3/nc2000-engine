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

#[inline(always)]
fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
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

#[inline]
fn mon_immune_to_type(table: &MatchTable, mon_idx: usize, move_type: u8) -> bool {
    if move_type >= 20 {
        return false;
    }
    let mt = move_type as usize;
    let spec = &table.mons[mon_idx];
    let t0 = spec.types[0] as usize;
    if t0 < 20 && table.type_chart[mt][t0] == -9 {
        return true;
    }
    if spec.num_types > 1 {
        let t1 = spec.types[1] as usize;
        if t1 < 20 && table.type_chart[mt][t1] == -9 {
            return true;
        }
    }
    false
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
    let me = &cb.mons[a_idx];
    let foe = &cb.mons[d_idx];
    let maxhp = table.mons[a_idx].maxhp.max(1);
    let my_alive = cb.sides[side].alive_mask.count_ones();
    let opp_alive = cb.sides[opp].alive_mask.count_ones();
    let is_castle = table.ruleset.is_castle();
    let wait_ex = compact_wait_exempt(cb, table, side);

    let foe_alive = (cb.sides[opp].alive_mask & (1 << d_slot)) != 0 && foe.hp() > 0;
    let mut foe_has_sleep_move = false;
    let mut foe_has_rapid_spin = false;
    let mut foe_has_heal_bell = false;
    let mut foe_can_uncap_boost = false;
    if foe_alive {
        let n_fm = table.mons[d_idx].num_moves as usize;
        for m in 0..n_fm {
            if foe.pp[m] == 0 {
                continue;
            }
            let fms = &table.move_specs[d_idx][m];
            if fms.primary_status == Status::Slp as u8 {
                foe_has_sleep_move = true;
            }
            if fms.special_kind == SpecialMoveKind::RapidSpin {
                foe_has_rapid_spin = true;
            }
            if fms.special_kind == SpecialMoveKind::HealBell {
                foe_has_heal_bell = true;
            }
            if fms.special_kind == SpecialMoveKind::Haze
                || (!fms.boosts_self && fms.boosts.iter().any(|&(st_i, d)| st_i < 7 && d < 0))
                || ((fms.sec_boost.0 & 0x80) == 0 && (fms.sec_boost.0 & 0x7F) < 7 && fms.sec_boost.1 < 0)
            {
                foe_can_uncap_boost = true;
            }
        }
    }
    let me_item = table.item_spec(me.item);
    let me_has_heal_berry = me_item.is_goldberry || me_item.is_berry_juice || me_item.is_berry;
    // Check if any living foe bench mon is asleep (or carries Heal Bell).
    let mut foe_bench_asleep = false;
    for slot in 0..3usize {
        if (cb.sides[opp].alive_mask & (1 << slot)) == 0 {
            continue;
        }
        let idx = opp * 3 + slot;
        let m = &cb.mons[idx];
        if m.hp() <= 0 {
            continue;
        }
        if slot != d_slot && m.status_raw() == Status::Slp as u8 {
            foe_bench_asleep = true;
        }
        if !foe_has_heal_bell {
            for mi in 0..table.mons[idx].num_moves as usize {
                if m.pp[mi] > 0 && table.move_specs[idx][mi].special_kind == SpecialMoveKind::HealBell
                {
                    foe_has_heal_bell = true;
                    break;
                }
            }
        }
    }
    let sleep_clause_on = (cb.clause_flags & 1) != 0 || is_castle;
    let me_is_ghost = (table.mons[a_idx].type_mask & (1u32 << (table.ghost_type & 31))) != 0;
    let me_has_sub = (me.vol_flags & vol_bit::SUBSTITUTE) != 0;
    let me_st = me.status_raw();
    let me_waking_or_awake = me_st != Status::Slp as u8 || me.status_counter() <= 1;
    let castle_spin_util = is_castle
        && ((cb.sides[side].side_flags & 0x03) != 0
            || (me.vol_flags & vol_bit::LEECH_SEED) != 0
            || me.partially_trapped());
    let foe_foresight = foe_alive && (foe.vol_flags & vol_bit::FORESIGHT) != 0;

    let mut foe_has_pain_split = false;
    let mut foe_may_break_sub_first = false;
    if foe_alive {
        let f_nm = table.mons[d_idx].num_moves as usize;
        for m in 0..f_nm {
            if foe.pp[m] > 0 && !foe.is_slot_disabled(m) {
                let fms = &table.move_specs[d_idx][m];
                if fms.special_kind == SpecialMoveKind::PainSplit {
                    foe_has_pain_split = true;
                }
                if !fms.is_status && fms.base_power > 0 {
                    foe_may_break_sub_first = true;
                }
            }
        }
        let my_spd = effective_speed(cb, table, side, a_slot);
        let foe_spd = effective_speed(cb, table, opp, d_slot);
        let foe_has_qc = table.item_spec(foe.item).is_quick_claw;
        let foe_has_prio_dmg = (0..f_nm).any(|m| {
            foe.pp[m] > 0
                && !foe.is_slot_disabled(m)
                && !table.move_specs[d_idx][m].is_status
                && table.move_specs[d_idx][m].priority > 0
        });
        if my_spd > foe_spd && !foe_has_qc && !foe_has_prio_dmg {
            foe_may_break_sub_first = false;
        }
    }
    let forced_struggle = cb.is_forced_struggle(table, side);

    let mut mask = 0u8;
    for i in 0..n_acts.min(7) {
        let act = acts[i];
        if act >= 4 || forced_struggle {
            continue;
        }
        let m_slot = act as usize;
        if m_slot >= table.mons[a_idx].num_moves as usize {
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

/// Fast O(1) pair query for `extract_raw_value_features`:
/// returns `(best_non_boom_dmg_vs_maxhp, best_non_boom_dmg_vs_curhp, ohko_prob, boom_dmg_vs_maxhp)`.
#[inline]
fn fast_raw_pair_stats(
    cb: &CompactBattle,
    table: &MatchTable,
    cview: Option<&CacheView<'_>>,
    att_side: usize,
    att_slot: usize,
    def_side: usize,
    def_slot: usize,
) -> (f32, f32, f32, f32) {
    let att_idx = att_side * 3 + att_slot;
    let def_idx = def_side * 3 + def_slot;
    let def_hp = cb.mons[def_idx].hp().max(0) as f32;
    let def_maxhp = table.mons[def_idx].maxhp.max(1) as f32;
    if def_hp <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let att_mon = &cb.mons[att_idx];
    let def_mon = &cb.mons[def_idx];
    let inv_def_max = 1.0 / def_maxhp;
    let inv_def_hp = 1.0 / def_hp;

    if let Some(cv) = cview {
        let ce = cv.pair(att_side, att_slot, def_slot);
        let weather_active = cb.weather_turns > 0
            && matches!(cb.weather_kind, CompactWeather::Rain | CompactWeather::Sun);
        let def_has_sub =
            cb.sides[def_side].active_idx as usize == def_slot && def_mon.sub_hp() > 0;
        let cache_ok = !ce.any_dynamic_bp
            && !(ce.has_weather_acc && weather_active)
            && !(ce.has_drain && def_has_sub)
            && cv.mon(att_side, att_slot).item_matches_init(&table.item_spec(att_mon.item))
            && cv.mon(def_side, def_slot).item_matches_init(&table.item_spec(def_mon.item))
            && (def_mon.vol_flags & vol_bit::FORESIGHT) == 0
            && (att_mon.ext_flags
                & (ext_vol_bit::FOCUS_ENERGY
                    | ext_vol_bit::LOCK_ON
                    | ext_vol_bit::DEFENSE_CURL
                    | ext_vol_bit::TRANSFORMED
                    | ext_vol_bit::RAGE))
                == 0
            && (def_mon.ext_flags
                & (ext_vol_bit::MINIMIZE
                    | ext_vol_bit::TRANSFORMED
                    | ext_vol_bit::DIGGING
                    | ext_vol_bit::FLYING))
                == 0;
        if cache_ok {
            let att_is_active = cb.sides[att_side].active_idx as usize == att_slot;
            let att_burned = att_mon.status_raw() == Status::Brn as u8
                && (table.ruleset.is_castle()
                    || !att_is_active
                    || (att_mon.vol_flags & vol_bit::BRN_ATK_DROP) != 0);
            let def_ref = cb.sides[def_side].reflect_turns;
            let def_ls = cb.sides[def_side].lightscreen_turns;
            let need_scale = att_mon.boosts != [0; 7]
                || def_mon.boosts != [0; 7]
                || att_burned
                || def_ref > 0
                || def_ls > 0
                || weather_active;

            let mut best_d_max = 0.0f32;
            let mut best_d_cur = 0.0f32;
            let mut best_ko = 0.0f32;
            let mut boom_d = 0.0f32;

            // Fast path when unscaled, no recharge move, and `best_norm_slot` has PP & is not disabled!
            let bns = ce.best_norm_slot as usize;
            if !need_scale
                && !ce.has_recharge
                && bns < 4
                && att_mon.pp[bns] > 0
                && !att_mon.is_slot_disabled(bns)
            {
                let md = ce.moves[bns];
                if md.mean_dmg > 0.0 {
                    best_ko = fast_ko_prob(&md, def_hp) as f32;
                    best_d_max = (md.mean_dmg * inv_def_max).clamp(0.0, 1.5);
                    best_d_cur = (md.mean_dmg * inv_def_hp).clamp(0.0, 1.5);
                    // A higher-accuracy lower-BP move can still have strictly higher OHKO probability
                    // when `best_norm_slot` is inaccurate (e.g. Thunder vs Thunderbolt at low foe HP).
                    if best_ko < 0.999 && md.p_hit < 0.999 {
                        let nm = table.mons[att_idx].num_moves as usize;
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

            let nm = table.mons[att_idx].num_moves as usize;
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
                        att_burned,
                        def_ref,
                        def_ls,
                        cb.weather_kind,
                        weather_active,
                        table.ruleset.is_castle(),
                    );
                }
                if ms.is_selfdestruct {
                    let bd = (md.mean_dmg * inv_def_max).clamp(0.0, 1.5);
                    if bd > boom_d {
                        boom_d = bd;
                    }
                    continue;
                }
                let ko = fast_ko_prob(&md, def_hp) as f32;
                let eff = if ms.is_recharge && ko < 0.85 {
                    md.mean_dmg * 0.55
                } else {
                    md.mean_dmg
                };
                let dm = (eff * inv_def_max).clamp(0.0, 1.5);
                let dc = (eff * inv_def_hp).clamp(0.0, 1.5);
                if dm > best_d_max {
                    best_d_max = dm;
                }
                if dc > best_d_cur {
                    best_d_cur = dc;
                }
                if ko > best_ko {
                    best_ko = ko;
                }
            }
            return (best_d_max, best_d_cur, best_ko, boom_d);
        }
    }

    // Slow fallback when dynamic BP / Foresight / no cache.
    let nm = table.mons[att_idx].num_moves as usize;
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
        // `expected_hit_fraction_with_acc` already returns expected damage / current `def_hp`.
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

#[derive(Clone, Copy)]
struct RawMonRoles {
    hpp: f32,
    rpp: f32,
    min_atk_pp: f32,
    tot_pp: f32,
    has_st: f32,
    has_hb: f32,
    has_boom: f32,
    has_setup: f32,
    has_phaze: f32,
    has_true_phaze: f32,
    has_disrupt: f32,
    has_cnt_purs: f32,
    has_spikes: f32,
    has_spin: f32,
    has_bp: f32,
    has_sleep: f32,
    has_par_tox: f32,
    has_dbond: f32,
    has_leech_seed: f32,
    has_endure: f32,
    reversal_slot: u8,
    has_weather_or_screen: f32,
    sum_pp: u32,
    sum_max: u32,
    min_rec_frac: f32,
    any_rec: bool,
}

impl Default for RawMonRoles {
    fn default() -> Self {
        Self {
            hpp: 0.0,
            rpp: 0.0,
            min_atk_pp: 0.0,
            tot_pp: 0.0,
            has_st: 0.0,
            has_hb: 0.0,
            has_boom: 0.0,
            has_setup: 0.0,
            has_phaze: 0.0,
            has_true_phaze: 0.0,
            has_disrupt: 0.0,
            has_cnt_purs: 0.0,
            has_spikes: 0.0,
            has_spin: 0.0,
            has_bp: 0.0,
            has_sleep: 0.0,
            has_par_tox: 0.0,
            has_dbond: 0.0,
            has_leech_seed: 0.0,
            has_endure: 0.0,
            reversal_slot: 0xFF,
            has_weather_or_screen: 0.0,
            sum_pp: 0,
            sum_max: 0,
            min_rec_frac: 1.0,
            any_rec: false,
        }
    }
}

#[inline]
fn extract_mon_roles(
    cb: &CompactBattle,
    table: &MatchTable,
    cview: Option<&CacheView<'_>>,
    side: usize,
    slot: usize,
) -> RawMonRoles {
    let idx = side * 3 + slot;
    let m = &cb.mons[idx];
    let nm = table.mons[idx].num_moves as usize;
    let mut r = RawMonRoles::default();
    let mut sum_pp = 0u32;
    let mut sum_max = 0u32;
    let mut min_atk = 1.0f32;
    let mut any_atk = false;

    for mi in 0..nm {
        let pp = m.pp[mi];
        let mpp = table.mons[idx].max_pp[mi].max(1);
        sum_pp += u32::from(pp);
        sum_max += u32::from(mpp);
        let ms = &table.move_specs[idx][mi];
        if !ms.is_status && !ms.is_selfdestruct {
            any_atk = true;
            let frac = f32::from(pp) / f32::from(mpp);
            if frac < min_atk {
                min_atk = frac;
            }
        }
        if ms.is_rest || ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal {
            r.any_rec = true;
            let rf = f32::from(pp) / f32::from(mpp);
            if rf < r.min_rec_frac {
                r.min_rec_frac = rf;
            }
        }
        if pp == 0 {
            continue;
        }
        if ms.is_selfdestruct {
            r.has_boom = 1.0;
        }
        if matches!(
            ms.special_kind,
            SpecialMoveKind::Counter | SpecialMoveKind::MirrorCoat | SpecialMoveKind::Pursuit
        ) {
            r.has_cnt_purs = 1.0;
            r.has_disrupt = 1.0;
        }
        if cview.is_none() {
            if ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal {
                r.hpp = r.hpp.max(f32::from(pp));
            }
            if ms.is_rest {
                r.rpp = r.rpp.max(f32::from(pp));
            }
            if ms.special_kind == SpecialMoveKind::SleepTalk {
                r.has_st = 1.0;
            }
            if ms.special_kind == SpecialMoveKind::HealBell {
                r.has_hb = 1.0;
            }
            let is_g = (table.mons[idx].type_mask & (1u32 << (table.ghost_type & 31))) != 0;
            if (ms.special_kind == SpecialMoveKind::Curse && !is_g)
                || ms.special_kind == SpecialMoveKind::BellyDrum
                || (ms.is_status
                    && ms.boosts_self
                    && ms.boosts.iter().any(|&(st_i, d)| st_i < 5 && d > 0))
            {
                r.has_setup = 1.0;
            }
            if ms.special_kind == SpecialMoveKind::Phaze {
                r.has_phaze = 1.0;
                r.has_true_phaze = 1.0;
            } else if ms.special_kind == SpecialMoveKind::Haze {
                r.has_phaze = 1.0;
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
                r.has_disrupt = 1.0;
            }
            match ms.special_kind {
                SpecialMoveKind::Spikes => r.has_spikes = 1.0,
                SpecialMoveKind::RapidSpin => r.has_spin = 1.0,
                SpecialMoveKind::BatonPass => r.has_bp = 1.0,
                SpecialMoveKind::DestinyBond => r.has_dbond = 1.0,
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
                | SpecialMoveKind::SunnyDay => r.has_weather_or_screen = 1.0,
                _ => {}
            }
            if ms.primary_status == Status::Slp as u8 {
                r.has_sleep = 1.0;
            } else if ms.primary_status == Status::Par as u8
                || ms.primary_status == Status::Tox as u8
            {
                r.has_par_tox = 1.0;
            }
            if (ms.primary_vol & vol_bit::LEECH_SEED) != 0 {
                r.has_leech_seed = 1.0;
            }
            if ms.is_endure {
                r.has_endure = 1.0;
            }
        }
    }
    if let Some(cv) = cview {
        let cm = cv.mon(side, slot);
        if (cm.half_heal_slot as usize) < 4 {
            r.hpp = f32::from(m.pp[cm.half_heal_slot as usize]);
        }
        if (cm.rest_slot as usize) < 4 {
            r.rpp = f32::from(m.pp[cm.rest_slot as usize]);
        }
        if (cm.sleep_talk_slot as usize) < 4 && m.pp[cm.sleep_talk_slot as usize] > 0 {
            r.has_st = 1.0;
        }
        if (cm.healbell_slot as usize) < 4 && m.pp[cm.healbell_slot as usize] > 0 {
            r.has_hb = 1.0;
        }
        if cm.setup_mask != 0
            && (0..nm).any(|mi| ((cm.setup_mask >> mi) & 1) != 0 && m.pp[mi] > 0)
        {
            r.has_setup = 1.0;
        }
        if (cm.phaze_slot as usize) < 4 && m.pp[cm.phaze_slot as usize] > 0 {
            r.has_phaze = 1.0;
            r.has_true_phaze = 1.0;
        }
        if (cm.haze_slot as usize) < 4 && m.pp[cm.haze_slot as usize] > 0 {
            r.has_phaze = 1.0;
        }
        if cm.sleep_mask != 0
            && (0..nm).any(|mi| ((cm.sleep_mask >> mi) & 1) != 0 && m.pp[mi] > 0)
        {
            r.has_sleep = 1.0;
        }
        let ptox_mask = cm.toxic_mask | cm.twave_mask;
        if ptox_mask != 0 && (0..nm).any(|mi| ((ptox_mask >> mi) & 1) != 0 && m.pp[mi] > 0) {
            r.has_par_tox = 1.0;
        }
        if r.has_sleep > 0.0
            || r.has_par_tox > 0.0
            || ((cm.encore_slot as usize) < 4 && m.pp[cm.encore_slot as usize] > 0)
            || ((cm.meanlook_slot as usize) < 4 && m.pp[cm.meanlook_slot as usize] > 0)
            || ((cm.perish_slot as usize) < 4 && m.pp[cm.perish_slot as usize] > 0)
        {
            r.has_disrupt = 1.0;
        }
        if (cm.spikes_slot as usize) < 4 && m.pp[cm.spikes_slot as usize] > 0 {
            r.has_spikes = 1.0;
        }
        if (cm.spin_slot as usize) < 4 && m.pp[cm.spin_slot as usize] > 0 {
            r.has_spin = 1.0;
        }
        if (cm.bp_slot as usize) < 4 && m.pp[cm.bp_slot as usize] > 0 {
            r.has_bp = 1.0;
        }
        if (cm.dbond_slot as usize) < 4 && m.pp[cm.dbond_slot as usize] > 0 {
            r.has_dbond = 1.0;
        }
        if (cm.leech_seed_slot as usize) < 4 && m.pp[cm.leech_seed_slot as usize] > 0 {
            r.has_leech_seed = 1.0;
        }
        if (cm.endure_slot as usize) < 4 && m.pp[cm.endure_slot as usize] > 0 {
            r.has_endure = 1.0;
        }
        if (cm.reversal_slot as usize) < 4
            && m.pp[cm.reversal_slot as usize] > 0
            && !m.is_slot_disabled(cm.reversal_slot as usize)
        {
            r.reversal_slot = cm.reversal_slot;
        }
        let ws_mask = cm.screen_mask | cm.weather_mask;
        if ws_mask != 0 && (0..nm).any(|mi| ((ws_mask >> mi) & 1) != 0 && m.pp[mi] > 0) {
            r.has_weather_or_screen = 1.0;
        }
    }
    r.sum_pp = sum_pp;
    r.sum_max = sum_max;
    r.hpp = (r.hpp / 16.0).clamp(0.0, 1.0);
    r.rpp = (r.rpp / 10.0).clamp(0.0, 1.0);
    r.min_atk_pp = if any_atk { min_atk.clamp(0.0, 1.0) } else { 0.0 };
    r.tot_pp = if sum_max > 0 {
        (sum_pp as f32 / sum_max as f32).clamp(0.0, 1.0)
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

    let mut alive = [[false; 3]; 2];
    let mut speeds = [[0i32; 3]; 2];
    let mut roles = [[RawMonRoles::default(); 3]; 2];
    for s in 0..2usize {
        let mask = cb.sides[s].alive_mask;
        for sl in 0..3usize {
            let ok = (mask & (1 << sl)) != 0 && cb.mons[s * 3 + sl].hp() > 0;
            alive[s][sl] = ok;
            if ok {
                speeds[s][sl] = effective_speed(cb, table, s, sl);
                roles[s][sl] = extract_mon_roles(cb, table, cview, s, sl);
            }
        }
    }

    let mut pairs = [[[(0.0f32, 0.0f32, 0.0f32, 0.0f32); 3]; 3]; 2];
    for s in 0..2usize {
        let opp = 1 - s;
        for a in 0..3usize {
            if !alive[s][a] {
                continue;
            }
            for e in 0..3usize {
                if !alive[opp][e] {
                    continue;
                }
                pairs[s][a][e] = fast_raw_pair_stats(cb, table, cview, s, a, opp, e);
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
        let bkey = |sl: usize| -> (u8, i32, i32, [i16; 5], i16, u8, u8) {
            let idx = s * 3 + sl;
            let ok = alive[s][sl];
            let maxhp = table.mons[idx].maxhp.max(1);
            let hp_q = if ok {
                ((cb.mons[idx].hp() as i32) * 10_000) / (maxhp as i32)
            } else {
                -1
            };
            let mut best_d = 0.0f32;
            for e in 0..3usize {
                if alive[opp][e] && pairs[s][sl][e].0 > best_d {
                    best_d = pairs[s][sl][e].0;
                }
            }
            let dmg_q = (best_d * 10_000.0) as i32;
            (
                u8::from(ok),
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
        ord[s] = [act, bench[0], bench[1]];
    }

    let turn_prog = (cb.turn as f32 / 80.0).clamp(0.0, 1.5);
    let fly_bit = 1u32 << (table.flying_type & 31);

    let encode_side = |side: usize| -> [f32; CF_VALUE_SIDE_DIM] {
        let mut x = [0.0f32; CF_VALUE_SIDE_DIM];
        let opp = 1 - side;
        let act = ord[side][0];
        let a_idx = side * 3 + act;
        let a_mon = &cb.mons[a_idx];
        let a_ok = alive[side][act];
        let a_r = roles[side][act];

        // 1. Active mon (28 floats: 0..28) + Active v3 extra (8 floats: 176..184)
        let mut rec_sum = 0.0f32;
        let mut team_hb = 0.0f32;
        let mut team_spikes = 0.0f32;
        let mut team_forced_phaze = 0.0f32;
        let mut team_spin = 0.0f32;
        let mut team_sleep = 0.0f32;
        let mut team_dbond = 0.0f32;
        let mut team_leech = 0.0f32;
        if a_ok {
            let a_maxhp = table.mons[a_idx].maxhp.max(1) as f32;
            let st = a_mon.status_raw();
            let cnt = a_mon.status_counter();
            let ispec = table.item_spec(a_mon.item);
            rec_sum += a_r.hpp * 16.0 + 2.0 * a_r.rpp * 10.0;
            team_hb = team_hb.max(a_r.has_hb);
            team_spikes = team_spikes.max(a_r.has_spikes);
            team_forced_phaze = team_forced_phaze.max(a_r.has_true_phaze);
            team_spin = team_spin.max(a_r.has_spin);
            team_sleep = team_sleep.max(a_r.has_sleep);
            team_dbond = team_dbond.max(a_r.has_dbond);
            team_leech = team_leech.max(a_r.has_leech_seed);
            x[0] = 1.0;
            x[1] = (a_mon.hp() as f32 / a_maxhp).clamp(0.0, 1.0);
            x[2] = ((a_mon.sub_hp() as f32 / a_maxhp) * 4.0).clamp(0.0, 1.0);
            x[3] = (expected_sleep_turns(cb, side, act) as f32 / 4.0).clamp(0.0, 1.0);
            x[4] = if st == Status::Par as u8 { 1.0 } else { 0.0 };
            x[5] = if st == Status::Brn as u8 { 1.0 } else { 0.0 };
            x[6] = if st == Status::Psn as u8 { 1.0 } else { 0.0 };
            x[7] = if st == Status::Tox as u8 {
                ((cnt & 0x0F) as f32 + 1.0).min(8.0) / 8.0
            } else {
                0.0
            };
            x[8] = if st == Status::Frz as u8 { 1.0 } else { 0.0 };
            x[9] = (a_mon.boosts[0] as f32 / 4.0).clamp(-1.5, 1.5);
            x[10] = (a_mon.boosts[1] as f32 / 4.0).clamp(-1.5, 1.5);
            x[11] = (a_mon.boosts[2] as f32 / 4.0).clamp(-1.5, 1.5);
            x[12] = (a_mon.boosts[3] as f32 / 4.0).clamp(-1.5, 1.5);
            x[13] = (a_mon.boosts[4] as f32 / 4.0).clamp(-1.5, 1.5);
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
            x[23] = a_r.has_st;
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
            x[179] = a_r.has_dbond;
            x[180] = a_r.has_leech_seed;
            x[181] = a_r.has_endure;
            x[182] = reversal_threat_200bp(cb, table, side, act, a_r.reversal_slot, &alive[opp]);
            x[183] = a_r.has_weather_or_screen;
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
            let maxhp = table.mons[idx].maxhp.max(1) as f32;
            let ehp = entry_hp(cb, table, side, sl).max(0) as f32;
            let st = m.status_raw();
            let ispec = table.item_spec(m.item);
            let mr = roles[side][sl];
            rec_sum += mr.hpp * 16.0 + 2.0 * mr.rpp * 10.0;
            team_hb = team_hb.max(mr.has_hb);
            team_spikes = team_spikes.max(mr.has_spikes);
            team_forced_phaze = team_forced_phaze.max(mr.has_true_phaze);
            team_spin = team_spin.max(mr.has_spin);
            team_sleep = team_sleep.max(mr.has_sleep);
            team_dbond = team_dbond.max(mr.has_dbond);
            team_leech = team_leech.max(mr.has_leech_seed);
            x[base] = 1.0;
            x[base + 1] = (m.hp() as f32 / maxhp).clamp(0.0, 1.0);
            x[base + 2] = (ehp / maxhp).clamp(0.0, 1.0);
            x[base + 3] = (expected_sleep_turns(cb, side, sl) as f32 / 4.0).clamp(0.0, 1.0);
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
            x[base + 14] = mr.has_st;
            x[base + 15] = mr.has_hb;
            x[base + 16] = mr.has_boom;
            x[base + 17] = mr.has_setup;
            x[base + 18] = mr.has_phaze;
            x[base + 19] = mr.has_disrupt;

            // v3 Bench extra (16 floats per bench slot: 144..160 and 160..176)
            x[v3_base] = mr.has_spikes;
            x[v3_base + 1] = mr.has_spin;
            x[v3_base + 2] = mr.has_bp;
            x[v3_base + 3] = mr.has_sleep;
            x[v3_base + 4] = mr.has_par_tox;
            x[v3_base + 5] = mr.has_dbond;
            x[v3_base + 6] = mr.has_leech_seed;
            x[v3_base + 7] = mr.has_endure;
            x[v3_base + 8] = reversal_threat_200bp(cb, table, side, sl, mr.reversal_slot, &alive[opp]);
            x[v3_base + 9] = mr.has_weather_or_screen;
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
            x[v3_base + 15] = (f32::from(table.mons[idx].stored_stats[4]) / 350.0).clamp(0.0, 2.0);
        }

        // 3. Ordered 3x3 Matchup Tensor (9 * 5 = 45 floats: 68..113)
        let my_alive_cnt = cb.sides[side].alive_mask.count_ones();
        let opp_alive_cnt = cb.sides[opp].alive_mask.count_ones();
        let mut off = 68usize;
        let mut max_wall_hard = 0.0f32;
        for i in 0..3usize {
            let a = ord[side][i];
            for j in 0..3usize {
                let e = ord[opp][j];
                if alive[side][a] && alive[opp][e] {
                    let (dm, dc, ko, _) = pairs[side][a][e];
                    let sa = speeds[side][a];
                    let se = speeds[opp][e];
                    let scmp = if sa > se { 1.0 } else if sa < se { -1.0 } else { 0.0 };
                    let er = roles[opp][e];
                    let e_lefties = table.item_spec(cb.mons[opp * 3 + e].item).is_leftovers;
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
        // Hardest living foe to break + unwalled threats (0-ULP bench-invariant min/max over pairs).
        let mut worst_unwalled_foe = 0.0f32;
        for e in 0..3usize {
            if !alive[opp][e] {
                continue;
            }
            let mut best_dm = 0.0f32;
            let mut min_foe_d = f32::INFINITY;
            for a in 0..3usize {
                if alive[side][a] {
                    let d_me = pairs[side][a][e].0;
                    if d_me > best_dm {
                        best_dm = d_me;
                    }
                    let d_foe = pairs[opp][e][a].0;
                    if d_foe < min_foe_d {
                        min_foe_d = d_foe;
                    }
                }
            }
            let hard = (1.0 / (best_dm + 0.12)).min(8.0) / 8.0;
            if hard > max_wall_hard {
                max_wall_hard = hard;
            }
            if min_foe_d.is_finite() && min_foe_d > worst_unwalled_foe {
                worst_unwalled_foe = min_foe_d;
            }
        }
        let mut best_unwalled_own = 0.0f32;
        for a in 0..3usize {
            if !alive[side][a] {
                continue;
            }
            let mut min_own_d = f32::INFINITY;
            for e in 0..3usize {
                if alive[opp][e] {
                    let d_me = pairs[side][a][e].0;
                    if d_me < min_own_d {
                        min_own_d = d_me;
                    }
                }
            }
            if min_own_d.is_finite() && min_own_d > best_unwalled_own {
                best_unwalled_own = min_own_d;
            }
        }

        // 4. Global Side Summary (15 floats: 113..128)
        let mut opp_grounded = 0u32;
        let mut opp_asleep = false;
        for sl in 0..3usize {
            if alive[opp][sl] {
                if (table.mons[opp * 3 + sl].type_mask & fly_bit) == 0 {
                    opp_grounded += 1;
                }
                if cb.mons[opp * 3 + sl].status_raw() == Status::Slp as u8 {
                    opp_asleep = true;
                }
            }
        }
        let opp_act = ord[opp][0];
        let mut max_boom_vs_act = 0.0f32;
        if my_alive_cnt >= 2 && alive[opp][opp_act] {
            for a in 0..3usize {
                if alive[side][a] && pairs[side][a][opp_act].3 > max_boom_vs_act {
                    max_boom_vs_act = pairs[side][a][opp_act].3;
                }
            }
        }

        x[113] = (my_alive_cnt as f32) / 3.0;
        x[114] = if opp_alive_cnt >= 2 && spikes_layers(cb, opp) > 0 {
            (opp_grounded as f32) / 3.0
        } else {
            0.0
        };
        x[115] = (cb.sides[side].reflect_turns as f32 / 5.0).clamp(0.0, 1.0);
        x[116] = (cb.sides[side].lightscreen_turns as f32 / 5.0).clamp(0.0, 1.0);
        x[117] = (cb.sides[side].safeguard_turns as f32 / 5.0).clamp(0.0, 1.0);
        x[118] = if opp_asleep { 1.0 } else { 0.0 };
        x[119] = team_hb;
        x[120] = if a_ok { a_r.has_cnt_purs } else { 0.0 };
        x[121] = if a_ok { a_r.has_boom } else { 0.0 };
        x[122] = if a_ok { a_r.has_setup } else { 0.0 };
        x[123] = if a_ok { a_r.has_phaze } else { 0.0 };
        x[124] = max_boom_vs_act;
        x[125] = ((1.0 + rec_sum / 8.0).ln() / 4.0).clamp(0.0, 1.5);
        x[126] = max_wall_hard;
        x[127] = turn_prog;

        // 5. v2 High-Signal Mechanical Extension (16 floats: 128..144, O(1) reusing `roles` & `pairs`)
        let o_ok = alive[opp][opp_act];
        if a_ok {
            x[128] = a_r.has_bp;
            x[129] = a_r.has_spikes;
            x[130] = a_r.has_spin;
            x[131] = a_r.has_hb;
            x[132] = a_r.has_sleep;
            x[133] = a_r.has_par_tox;

            // Active Boom threat vs foe active (when alive >= 2)
            if o_ok && my_alive_cnt >= 2 {
                x[138] = pairs[side][act][opp_act].3;
            }
            // Active defensive wall vs foe active
            if o_ok {
                let f_dm = pairs[opp][opp_act][act].0;
                let a_hpp = x[19];
                let a_rpp = x[20];
                let a_left = x[14];
                x[139] = if a_hpp > 0.0 && f_dm < 0.45 {
                    1.0
                } else if a_rpp > 0.0 && f_dm < 0.38 {
                    0.7
                } else if a_left > 0.0 && f_dm < 0.22 {
                    0.4
                } else {
                    0.0
                };
            }
            // Pure mechanical stored stat magnitudes (species-ID-free)
            let st = &table.mons[a_idx].stored_stats;
            x[140] = (f32::from(st[0]) / 350.0).clamp(0.0, 2.0);
            x[141] = (f32::from(st[1]) / 350.0).clamp(0.0, 2.0);
            x[142] = (f32::from(st[2]) / 350.0).clamp(0.0, 2.0);
            x[143] = (f32::from(st[3]) / 350.0).clamp(0.0, 2.0);
        }

        let mut safe_sw = 0.0f32;
        let mut min_ratio = 1.0f32;
        let mut team_pp_sum = 0u32;
        let mut team_max_sum = 0u32;
        let mut min_rec_frac = 1.0f32;
        let mut any_rec = false;
        for sl in 0..3usize {
            if !alive[side][sl] {
                continue;
            }
            let mr = roles[side][sl];
            team_pp_sum += mr.sum_pp;
            team_max_sum += mr.sum_max;
            if mr.any_rec {
                any_rec = true;
                if mr.min_rec_frac < min_rec_frac {
                    min_rec_frac = mr.min_rec_frac;
                }
            }
            if sl != act && o_ok {
                let idx = side * 3 + sl;
                let maxhp = table.mons[idx].maxhp.max(1) as f32;
                let ehp_frac = (entry_hp(cb, table, side, sl).max(0) as f32 / maxhp).clamp(0.0, 1.0);
                if ehp_frac > 0.05 {
                    let f_dm = pairs[opp][opp_act][sl].0;
                    let ratio = (f_dm / ehp_frac).clamp(0.0, 1.5);
                    if ratio < 0.45 {
                        safe_sw += 1.0;
                    }
                    if ratio < min_ratio {
                        min_ratio = ratio;
                    }
                }
            }
        }
        x[134] = (safe_sw / 2.0).clamp(0.0, 1.0);
        x[135] = (1.0 - min_ratio.min(1.0)).clamp(0.0, 1.0);
        x[136] = if team_max_sum > 0 {
            (team_pp_sum as f32 / team_max_sum as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        x[137] = if any_rec { min_rec_frac.clamp(0.0, 1.0) } else { 0.0 };

        // 6. v3 Team-level Turn-1 Interactions (8 floats: 184..192)
        let opp_grounded_frac = (opp_grounded as f32) / 3.0;
        x[184] = if opp_alive_cnt >= 2 { team_spikes * opp_grounded_frac } else { 0.0 };
        x[185] = if opp_alive_cnt >= 2 { team_spikes * team_forced_phaze } else { 0.0 };
        x[186] = team_spin;
        x[187] = team_sleep;
        x[188] = team_dbond;
        x[189] = team_leech;
        x[190] = worst_unwalled_foe;
        x[191] = best_unwalled_own;
        x
    };

    (encode_side(0), encode_side(1))
}

/// Pure forward logit of the embedded Direct Raw-Board `CF-V_net v4`:
/// 192-dim linear rule base (`CF_V_W_LIN`) + compact 0-ULP antisymmetric Siamese residual MLP
/// (`192 -> 48 -> 24 -> 1`, exact 0-ULP antisymmetry: `f(x0, x1) == -f(x1, x0)`).
#[inline]
pub fn eval_cf_value_logit_from_features(
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    let mut z_lin = 0.0f32;
    let mut a1 = CF_V_B1;
    let mut b1 = [0.0f32; CF_VALUE_H1];
    for k in 0..CF_VALUE_SIDE_DIM {
        let xs = x0[k] + x1[k];
        if xs != 0.0 {
            let row = &CF_V_W1_PLUS_T[k];
            for h in 0..CF_VALUE_H1 {
                a1[h] += xs * row[h];
            }
        }
        let xd = x0[k] - x1[k];
        if xd != 0.0 {
            z_lin += CF_V_W_LIN[k] * xd;
            let row = &CF_V_W1_MINUS_T[k];
            for h in 0..CF_VALUE_H1 {
                b1[h] += xd * row[h];
            }
        }
    }

    let mut a2 = CF_V_B2;
    let mut b2 = [0.0f32; CF_VALUE_H2];
    for h in 0..CF_VALUE_H1 {
        let h0 = relu(a1[h] + b1[h]);
        let h1 = relu(a1[h] - b1[h]);
        let hs = h0 + h1;
        if hs != 0.0 {
            let row = &CF_V_W2_PLUS_T[h];
            for j in 0..CF_VALUE_H2 {
                a2[j] += hs * row[j];
            }
        }
        let hd = h0 - h1;
        if hd != 0.0 {
            let row = &CF_V_W2_MINUS_T[h];
            for j in 0..CF_VALUE_H2 {
                b2[j] += hd * row[j];
            }
        }
    }

    let mut z_res = 0.0f32;
    for j in 0..CF_VALUE_H2 {
        let d = relu(a2[j] + b2[j]) - relu(a2[j] - b2[j]);
        z_res += CF_V_W_OUT[j] * d;
    }
    z_lin + z_res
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

/// Evaluate embedded Direct Raw-Board `CF-V_net v4` (`Lin192 + 48 -> 24` Siamese residual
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
}
