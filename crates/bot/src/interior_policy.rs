//! Production Interior Policy Prior (`depth >= 1`) natively on `CompactBattle`.
//!
//! Architecture: Distilled 196-rule mechanical Gen-2 base (`R5_pure`, 0 hidden layers),
//! scaled by entropy-matched inverse temperature `POLICY_INV_TEMP = 0.60` for PUCT & `TrajCalib`.
//!
//! Invariants: 100% species-ID-free, zero heap allocations, 0-ULP side-swap symmetric,
//! WASM32-safe pure `f32`, and gated by the untouched `compact_interior_noop_mask`.

use nc2000_engine::compact::{
    ext_vol_bit, vol_bit, CompactBattle, CompactWeather, MatchTable, SpecialMoveKind,
};
use nc2000_engine::state::Status;

use crate::compact_az::compact_interior_noop_mask;
use crate::interior_policy_weights::{POLICY_INV_TEMP, POLICY_R5_DIM, POLICY_R5_W};
use crate::tempo::{
    effective_speed, entry_hp, expected_sleep_turns, fast_ko_prob, scale_cached_move,
    spikes_layers, CacheView, TempoMatchCache,
};

pub const POLICY_CTX_DIM: usize = 50;
pub const POLICY_ACT_DIM: usize = 44;

#[inline(always)]
fn mon_normal_resist_feat(table: &MatchTable, mon_idx: usize) -> f32 {
    let move_type = table.normal_type;
    if move_type >= 20 {
        return 0.0;
    }
    let e = table.mons[mon_idx].type_eff[move_type as usize];
    if e == -9 {
        1.0
    } else if e < 0 {
        0.5
    } else {
        0.0
    }
}

#[inline(always)]
fn mon_immune_to_type(table: &MatchTable, mon_idx: usize, move_type: u8) -> bool {
    move_type < 20 && table.mons[mon_idx].type_eff[move_type as usize] == -9
}

use crate::tempo::policy_trait_bit as mtrait;

#[derive(Clone, Copy)]
struct RichMonMeta {
    ispec: &'static nc2000_engine::compact::CompactItemSpec,
    hp_f: f32,
    inv_maxhp: f32,
    att_cache_ok: bool,
    def_cache_ok: bool,
    def_has_sub: bool,
    has_boosts: bool,
    att_burned: bool,
    alive: bool,
    status_raw: u8,
}

struct RichScratch {
    weather_active: bool,
    is_castle: bool,
    active_slot: [usize; 2],
    alive_cnt: [u32; 2],
    team_has_asleep: [bool; 2],
    team_statused: [bool; 2],
    ref_turns: [u8; 2],
    ls_turns: [u8; 2],
    meta: [[RichMonMeta; 3]; 2],
    speeds: [[i32; 3]; 2],
    speed_ok: [[bool; 3]; 2],
    pair_dmg: [[[(f32, f32); 3]; 3]; 2],
    pair_ok: [[[bool; 3]; 3]; 2],
    // Per-move cached stats for the 6 active-attacker pairs `(att_side, def_slot, move_slot)`.
    act_move_dmg: [[[(f32, f32, f32); 4]; 3]; 2],
    act_move_mask: [[u8; 3]; 2],
    traits: [u32; 6],
    rpp: [f32; 6],
    traits_ok: u8,
}

impl RichScratch {
    #[inline]
    fn new(cb: &CompactBattle, table: &MatchTable, cview: Option<&CacheView<'_>>) -> Self {
        let weather_active = cb.weather_turns > 0
            && matches!(cb.weather_kind, CompactWeather::Rain | CompactWeather::Sun);
        let is_castle = table.ruleset.is_castle();
        let active_slot = [
            (cb.sides[0].active_idx as usize).min(2),
            (cb.sides[1].active_idx as usize).min(2),
        ];
        let alive_cnt = [
            cb.sides[0].alive_mask.count_ones(),
            cb.sides[1].alive_mask.count_ones(),
        ];
        let ref_turns = [cb.sides[0].reflect_turns, cb.sides[1].reflect_turns];
        let ls_turns = [cb.sides[0].lightscreen_turns, cb.sides[1].lightscreen_turns];
        let default_ispec = table.item_spec(0);
        let mut team_has_asleep = [false; 2];
        let mut team_statused = [false; 2];
        let mut meta = [[RichMonMeta {
            ispec: default_ispec,
            hp_f: 0.0,
            inv_maxhp: 1.0,
            att_cache_ok: false,
            def_cache_ok: false,
            def_has_sub: false,
            has_boosts: false,
            att_burned: false,
            alive: false,
            status_raw: 0,
        }; 3]; 2];

        for s in 0..2usize {
            let mask = cb.sides[s].alive_mask;
            let act_sl = cb.sides[s].active_idx as usize;
            for sl in 0..3usize {
                let idx = s * 3 + sl;
                let mon = &cb.mons[idx];
                let hp = mon.hp();
                let alive = (mask & (1 << sl)) != 0 && hp > 0;
                let st = mon.status_raw();
                let maxhp_f = table.mons[idx].maxhp.max(1) as f32;
                let hp_f = hp.max(0) as f32;
                let ispec = table.item_spec(mon.item);
                let (inv_maxhp, item_ok) = if let Some(cv) = cview {
                    let cm = cv.mon(s, sl);
                    (cm.inv_maxhp_f32, cm.item_matches_init(ispec))
                } else {
                    (1.0 / maxhp_f, false)
                };
                if alive && st != 0 {
                    team_statused[s] = true;
                    if st == Status::Slp as u8 {
                        team_has_asleep[s] = true;
                    }
                }
                let is_active = act_sl == sl;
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
                meta[s][sl] = RichMonMeta {
                    ispec,
                    hp_f,
                    inv_maxhp,
                    att_cache_ok,
                    def_cache_ok,
                    def_has_sub,
                    has_boosts,
                    att_burned,
                    alive,
                    status_raw: st,
                };
            }
        }

        Self {
            weather_active,
            is_castle,
            active_slot,
            alive_cnt,
            team_has_asleep,
            team_statused,
            ref_turns,
            ls_turns,
            meta,
            speeds: [[0; 3]; 2],
            speed_ok: [[false; 3]; 2],
            pair_dmg: [[[(0.0, 0.0); 3]; 3]; 2],
            pair_ok: [[[false; 3]; 3]; 2],
            act_move_dmg: [[[(0.0, 0.0, 0.0); 4]; 3]; 2],
            act_move_mask: [[0; 3]; 2],
            traits: [0; 6],
            rpp: [0.0; 6],
            traits_ok: 0,
        }
    }

    #[inline(always)]
    fn speed(&mut self, cb: &CompactBattle, table: &MatchTable, side: usize, slot: usize) -> i32 {
        if !self.speed_ok[side][slot] {
            self.speeds[side][slot] = effective_speed(cb, table, side, slot);
            self.speed_ok[side][slot] = true;
        }
        self.speeds[side][slot]
    }

    #[inline(always)]
    fn mon_traits(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        cview: Option<&CacheView<'_>>,
        idx: usize,
    ) -> (u32, f32) {
        if (self.traits_ok & (1u8 << idx)) == 0 {
            let mon = &cb.mons[idx];
            let nm = (table.mons[idx].num_moves as usize).min(4);
            let mut tr = 0u32;
            let mut rpp = 0.0f32;
            if let Some(cv) = cview {
                let cm = cv.mon(idx / 3, idx % 3);
                let mut usable_mask = 0u8;
                let has_dis = (mon.vol_flags & vol_bit::DISABLE) != 0;
                let dis_sl = if has_dis { mon.disable_slot() as usize } else { 4 };
                for m in 0..nm {
                    let pp = mon.pp[m];
                    if pp > 0 {
                        let bit = 1u8 << m;
                        if (cm.half_heal_mask & bit) != 0 {
                            rpp += pp as f32;
                        }
                        if (cm.rest_mask & bit) != 0 {
                            rpp += 2.0 * (pp as f32);
                        }
                        if m != dis_sl {
                            usable_mask |= bit;
                        }
                    }
                }
                if usable_mask == cm.full_pp_mask {
                    tr = cm.full_policy_traits;
                } else {
                    for m in 0..nm {
                        if (usable_mask & (1u8 << m)) != 0 {
                            tr |= cm.move_policy_traits[m];
                        }
                    }
                }
            } else {
                let is_ghost =
                    (table.mons[idx].type_mask & (1u32 << (table.ghost_type & 31))) != 0;
                let elec_type = table.electric_type;
                for m in 0..nm {
                    let pp = mon.pp[m];
                    if pp == 0 {
                        continue;
                    }
                    let ms = &table.move_specs[idx][m];
                    if ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal {
                        rpp += pp as f32;
                    }
                    if ms.is_rest {
                        rpp += 2.0 * (pp as f32);
                    }
                    if mon.is_slot_disabled(m) {
                        continue;
                    }
                    if ms.is_selfdestruct {
                        tr |= mtrait::BOOM;
                    }
                    if ms.is_rest
                        || ms.is_half_heal
                        || ms.special_kind == SpecialMoveKind::WeatherHeal
                    {
                        tr |= mtrait::REC;
                    }
                    if ms.is_fire
                        || ms.is_solarbeam
                        || ms.special_kind == SpecialMoveKind::WeatherHeal
                    {
                        tr |= mtrait::SUN_BEN;
                    }
                    if ms.is_water
                        || (ms.move_type == elec_type && !ms.is_status && ms.base_acc_pct <= 75)
                    {
                        tr |= mtrait::RAIN_BEN;
                    }
                    if ms.primary_status == Status::Slp as u8 {
                        tr |= mtrait::SLP_MV;
                    }
                    if ms.is_sleep_usable {
                        tr |= mtrait::SLPTALK;
                    }
                    if (ms.special_kind == SpecialMoveKind::Curse && !is_ghost)
                        || ms.special_kind == SpecialMoveKind::BellyDrum
                        || (ms.is_status
                            && ms.boosts_self
                            && ms.boosts.iter().any(|&(st_i, d)| st_i < 5 && d > 0))
                    {
                        tr |= mtrait::SETUP;
                    }
                    match ms.special_kind {
                        SpecialMoveKind::MeanLook => tr |= mtrait::ML,
                        SpecialMoveKind::PerishSong => tr |= mtrait::PS,
                        SpecialMoveKind::FlailReversal => tr |= mtrait::REV,
                        SpecialMoveKind::Phaze => tr |= mtrait::PHAZE,
                        SpecialMoveKind::Haze => tr |= mtrait::HAZE,
                        SpecialMoveKind::BatonPass => tr |= mtrait::BP,
                        SpecialMoveKind::DestinyBond => tr |= mtrait::DBOND,
                        SpecialMoveKind::HealBell => tr |= mtrait::HB,
                        SpecialMoveKind::RapidSpin => tr |= mtrait::SPIN,
                        _ => {}
                    }
                }
            }
            self.traits[idx] = tr;
            self.rpp[idx] = rpp;
            self.traits_ok |= 1u8 << idx;
        }
        (self.traits[idx], self.rpp[idx])
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn compute_move_dmg(
        &self,
        cb: &CompactBattle,
        table: &MatchTable,
        cview: Option<&CacheView<'_>>,
        att_side: usize,
        att_slot: usize,
        def_side: usize,
        def_slot: usize,
        m_slot: usize,
    ) -> (f32, f32, f32) {
        let att_idx = att_side * 3 + att_slot;
        let ms = &table.move_specs[att_idx][m_slot];
        if ms.is_status {
            return (0.0, 0.0, (ms.base_acc_pct as f32 * 0.01).clamp(0.0, 1.0));
        }
        let dm = &self.meta[def_side][def_slot];
        let def_hp = dm.hp_f;
        if def_hp <= 0.0 {
            return (0.0, 0.0, 1.0);
        }
        let am = &self.meta[att_side][att_slot];
        if let Some(cv) = cview {
            if am.att_cache_ok && dm.def_cache_ok {
                let ce = cv.pair(att_side, att_slot, def_slot);
                if !ce.any_dynamic_bp
                    && !(ce.has_weather_acc && self.weather_active)
                    && !(ce.has_drain && dm.def_has_sub)
                {
                    let mut md = ce.moves[m_slot];
                    if md.max_norm <= 0.0 && md.mean_dmg <= 0.0 {
                        return (0.0, 0.0, 0.0);
                    }
                    let def_ref = self.ref_turns[def_side];
                    let def_ls = self.ls_turns[def_side];
                    if am.has_boosts
                        || dm.has_boosts
                        || am.att_burned
                        || def_ref > 0
                        || def_ls > 0
                        || self.weather_active
                    {
                        md = scale_cached_move(
                            md,
                            &cb.mons[att_idx].boosts,
                            &cb.mons[def_side * 3 + def_slot].boosts,
                            am.att_burned,
                            def_ref,
                            def_ls,
                            cb.weather_kind,
                            self.weather_active,
                            self.is_castle,
                        );
                    }
                    let p_ko = fast_ko_prob(&md, def_hp) as f32;
                    let mean_frac = (md.mean_dmg * dm.inv_maxhp).clamp(0.0, 2.0);
                    return (mean_frac, p_ko, md.p_hit);
                }
            }
        }
        let (frac, acc) = cb.expected_hit_fraction_with_acc(
            table, att_side, att_slot, def_side, def_slot, m_slot,
        );
        let hp_frac = (def_hp * dm.inv_maxhp).clamp(0.0, 1.0);
        let d_cur = frac as f32;
        let d_max = (d_cur * hp_frac).clamp(0.0, 2.0);
        let p_ko = d_cur.clamp(0.0, 1.0);
        (d_max, p_ko, (acc as f32).clamp(0.0, 1.0))
    }

    #[inline]
    fn active_move_dmg(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        cview: Option<&CacheView<'_>>,
        att_side: usize,
        def_side: usize,
        def_slot: usize,
        m_slot: usize,
    ) -> (f32, f32, f32) {
        let bit = 1u8 << m_slot;
        if (self.act_move_mask[att_side][def_slot] & bit) == 0 {
            let att_slot = self.active_slot[att_side];
            let res = self.compute_move_dmg(
                cb, table, cview, att_side, att_slot, def_side, def_slot, m_slot,
            );
            self.act_move_dmg[att_side][def_slot][m_slot] = res;
            self.act_move_mask[att_side][def_slot] |= bit;
        }
        self.act_move_dmg[att_side][def_slot][m_slot]
    }

    #[inline(always)]
    fn pair(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        cview: Option<&CacheView<'_>>,
        att_side: usize,
        att_slot: usize,
        def_side: usize,
        def_slot: usize,
    ) -> (f32, f32) {
        if !self.pair_ok[att_side][att_slot][def_slot] {
            let dm = &self.meta[def_side][def_slot];
            let res = if dm.hp_f <= 0.0 {
                (0.0, 0.0)
            } else {
                let att_idx = att_side * 3 + att_slot;
                let att_mon = &cb.mons[att_idx];
                let n_moves = (table.mons[att_idx].num_moves as usize).min(4);
                let is_active_att = att_slot == self.active_slot[att_side];
                // Fast O(1) `best_norm_slot` path for non-active (bench) attackers when unscaled.
                let am = &self.meta[att_side][att_slot];
                let mut fast_done = None;
                if !is_active_att {
                    if let Some(cv) = cview {
                        if am.att_cache_ok && dm.def_cache_ok {
                            let ce = cv.pair(att_side, att_slot, def_slot);
                            let def_ref = self.ref_turns[def_side];
                            let def_ls = self.ls_turns[def_side];
                            let need_scale = am.has_boosts
                                || dm.has_boosts
                                || am.att_burned
                                || def_ref > 0
                                || def_ls > 0
                                || self.weather_active;
                            let bns = ce.best_norm_slot as usize;
                            if !ce.any_dynamic_bp
                                && !(ce.has_weather_acc && self.weather_active)
                                && !(ce.has_drain && dm.def_has_sub)
                                && !need_scale
                                && !ce.has_recharge
                                && bns < 4
                                && att_mon.pp[bns] > 0
                                && !att_mon.is_slot_disabled(bns)
                            {
                                let md = ce.moves[bns];
                                let mut best_d = 0.0f32;
                                let mut best_ko = 0.0f32;
                                if md.mean_dmg > 0.0 {
                                    best_ko = fast_ko_prob(&md, dm.hp_f) as f32;
                                    best_d = (md.mean_dmg * dm.inv_maxhp).clamp(0.0, 2.0);
                                    if best_ko < 0.999 {
                                        for m in 0..n_moves {
                                            if m == bns || att_mon.pp[m] == 0 || att_mon.is_slot_disabled(m) {
                                                continue;
                                            }
                                            let ms = &table.move_specs[att_idx][m];
                                            if ms.is_status || ms.is_selfdestruct {
                                                continue;
                                            }
                                            let md_alt = ce.moves[m];
                                            if md_alt.max_crit >= dm.hp_f {
                                                let ko_alt = fast_ko_prob(&md_alt, dm.hp_f) as f32;
                                                if ko_alt > best_ko {
                                                    best_ko = ko_alt;
                                                }
                                            }
                                        }
                                    }
                                }
                                fast_done = Some((best_d, best_ko));
                            }
                        }
                    }
                }
                if let Some(v) = fast_done {
                    v
                } else {
                    let mut best_d = 0.0f32;
                    let mut best_ko = 0.0f32;
                    for m in 0..n_moves {
                        if att_mon.pp[m] == 0 || att_mon.is_slot_disabled(m) {
                            continue;
                        }
                        let ms = &table.move_specs[att_idx][m];
                        if ms.is_status || ms.is_selfdestruct {
                            continue;
                        }
                        let (d, ko, _) = if is_active_att {
                            self.active_move_dmg(cb, table, cview, att_side, def_side, def_slot, m)
                        } else {
                            self.compute_move_dmg(
                                cb, table, cview, att_side, att_slot, def_side, def_slot, m,
                            )
                        };
                        let eff_d = if ms.is_recharge && ko < 0.85 { d * 0.55 } else { d };
                        if eff_d > best_d {
                            best_d = eff_d;
                        }
                        if ko > best_ko {
                            best_ko = ko;
                        }
                    }
                    (best_d, best_ko)
                }
            };
            self.pair_dmg[att_side][att_slot][def_slot] = res;
            self.pair_ok[att_side][att_slot][def_slot] = true;
        }
        self.pair_dmg[att_side][att_slot][def_slot]
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn extract_rich_features_inner(
    cb: &CompactBattle,
    table: &MatchTable,
    cview: Option<&CacheView<'_>>,
    scratch: &mut RichScratch,
    side: usize,
    acts: &[u8],
    n_acts: usize,
    noop_mask: u8,
) -> ([f32; POLICY_CTX_DIM], [[f32; POLICY_ACT_DIM]; 7]) {
    let mut ctx = [0.0f32; POLICY_CTX_DIM];
    let mut af = [[0.0f32; POLICY_ACT_DIM]; 7];

    let opp = 1 - side;
    let a_slot = scratch.active_slot[side];
    let d_slot = scratch.active_slot[opp];
    let a_idx = side * 3 + a_slot;
    let d_idx = opp * 3 + d_slot;
    let me = &cb.mons[a_idx];
    let foe = &cb.mons[d_idx];
    let my_meta = scratch.meta[side][a_slot];
    let foe_meta = scratch.meta[opp][d_slot];
    let my_alive_u = scratch.alive_cnt[side];
    let opp_alive_u = scratch.alive_cnt[opp];
    let me_alive = my_meta.alive;
    let foe_alive = foe_meta.alive;
    let is_forced_sw = cb.sides[side].request == 2;

    let my_hp_f = if me_alive { (my_meta.hp_f * my_meta.inv_maxhp).clamp(0.0, 1.0) } else { 0.0 };
    let foe_hp_f = if foe_alive { (foe_meta.hp_f * foe_meta.inv_maxhp).clamp(0.0, 1.0) } else { 0.0 };
    let my_st = my_meta.status_raw;
    let foe_st = foe_meta.status_raw;

    let my_spd = scratch.speed(cb, table, side, a_slot);
    let foe_spd = scratch.speed(cb, table, opp, d_slot);
    let spd_cmp = if my_spd > foe_spd {
        1.0
    } else if my_spd < foe_spd {
        -1.0
    } else {
        0.0
    };
    let mut my_pos_i = 0i32;
    let mut my_neg_i = 0i32;
    let mut foe_pos_i = 0i32;
    let mut foe_neg_i = 0i32;
    for k in 0..5usize {
        let mb = me.boosts[k] as i32;
        if mb > 0 { my_pos_i += mb; } else { my_neg_i -= mb; }
        let fb = foe.boosts[k] as i32;
        if fb > 0 { foe_pos_i += fb; } else { foe_neg_i -= fb; }
    }
    let my_pos_b = my_pos_i as f32 * 0.25;
    let foe_pos_b = foe_pos_i as f32 * 0.25;
    let my_neg_b = my_neg_i as f32 * 0.25;
    let foe_neg_b = foe_neg_i as f32 * 0.25;

    let (my_best_d, my_best_ko) = if me_alive && foe_alive {
        scratch.pair(cb, table, cview, side, a_slot, opp, d_slot)
    } else {
        (0.0, 0.0)
    };
    let (foe_best_d, foe_best_ko) = if me_alive && foe_alive {
        scratch.pair(cb, table, cview, opp, d_slot, side, a_slot)
    } else {
        (0.0, 0.0)
    };
    let inv_foe_hp_f = if foe_hp_f > 0.01 { 1.0 / foe_hp_f } else { 0.0 };
    let my_best_hp = if foe_hp_f > 0.01 { (my_best_d * inv_foe_hp_f).min(1.5) } else { 0.0 };
    let foe_best_hp = if my_hp_f > 0.01 { (foe_best_d / my_hp_f).min(1.5) } else { 0.0 };

    let perish_urg = |m: &nc2000_engine::compact::CompactMon| -> f32 {
        if (m.vol_flags & vol_bit::PERISH_SONG) == 0 {
            return 0.0;
        }
        match m.perish_turns() {
            1 => 1.0,
            2 => 0.5,
            3 => 0.25,
            _ => 0.0,
        }
    };
    let passing_alive = is_forced_sw
        && me_alive
        && (my_pos_b > 0.0 || (me.vol_flags & vol_bit::SUBSTITUTE) != 0);

    let me_tr = if me_alive { scratch.mon_traits(cb, table, cview, a_idx).0 } else { 0 };
    let foe_tr = if foe_alive { scratch.mon_traits(cb, table, cview, d_idx).0 } else { 0 };
    let me_has_ml = (me_tr & mtrait::ML) != 0;
    let me_has_ps = (me_tr & mtrait::PS) != 0;
    let me_has_rev = (me_tr & mtrait::REV) != 0;
    let me_has_rec = (me_tr & mtrait::REC) != 0;
    let me_has_boom = (me_tr & mtrait::BOOM) != 0;
    let me_has_sun_ben = (me_tr & mtrait::SUN_BEN) != 0;
    let me_has_rain_ben = (me_tr & mtrait::RAIN_BEN) != 0;

    let foe_has_phaze = (foe_tr & mtrait::PHAZE) != 0;
    let foe_has_ml = (foe_tr & mtrait::ML) != 0;
    let foe_has_ps = (foe_tr & mtrait::PS) != 0;
    let foe_has_boom = (foe_tr & mtrait::BOOM) != 0;
    let foe_has_rec = (foe_tr & mtrait::REC) != 0;
    let foe_has_slp_mv = (foe_tr & mtrait::SLP_MV) != 0;

    let sleep_clause_off = (cb.clause_flags & 1) == 0 && !scratch.is_castle;
    let my_sleep_open = sleep_clause_off || !scratch.team_has_asleep[side];
    let foe_has_sleep_live = foe_has_slp_mv
        && my_sleep_open
        && me_alive
        && my_st == 0
        && me.sub_hp() == 0
        && cb.sides[side].safeguard_turns == 0;

    let my_team_statused = scratch.team_statused[side];
    let me_ispec = my_meta.ispec;
    let foe_trapped_ml = foe_alive && (foe.vol_flags & vol_bit::TRAPPED_OR_LOCKED) != 0;
    let me_perish = (me.vol_flags & vol_bit::PERISH_SONG) != 0;
    let foe_perish = foe_alive && (foe.vol_flags & vol_bit::PERISH_SONG) != 0;
    let my_spikes = spikes_layers(cb, side);
    let opp_spikes = spikes_layers(cb, opp);

    ctx[0] = my_hp_f;
    ctx[1] = foe_hp_f;
    ctx[2] = (expected_sleep_turns(cb, side, a_slot) as f32 * 0.25).clamp(0.0, 1.0);
    ctx[3] = if my_st == Status::Par as u8 { 1.0 } else { 0.0 };
    ctx[4] = if my_st == Status::Brn as u8 { 1.0 } else { 0.0 };
    ctx[5] = if my_st == Status::Psn as u8 || my_st == Status::Tox as u8 { 1.0 } else { 0.0 };
    ctx[6] = if my_st == Status::Frz as u8 { 1.0 } else { 0.0 };
    ctx[7] = (expected_sleep_turns(cb, opp, d_slot) as f32 * 0.25).clamp(0.0, 1.0);
    // ctx[8], ctx[9], ctx[25], ctx[28], ctx[31], ctx[37] are unused by R5_pure (remain 0.0).
    ctx[10] = ((me.sub_hp() as f32 * my_meta.inv_maxhp) * 4.0).clamp(0.0, 1.0);
    ctx[11] = ((foe.sub_hp() as f32 * foe_meta.inv_maxhp) * 4.0).clamp(0.0, 1.0);
    ctx[12] = spd_cmp;
    ctx[13] = my_pos_b.min(1.5);
    ctx[14] = foe_pos_b.min(1.5);
    ctx[15] = my_neg_b.min(1.5);
    ctx[16] = my_best_hp;
    ctx[17] = my_best_ko;
    ctx[18] = foe_best_hp;
    ctx[19] = foe_best_ko;
    ctx[20] = my_alive_u as f32 * (1.0 / 3.0);
    ctx[21] = opp_alive_u as f32 * (1.0 / 3.0);
    ctx[22] = perish_urg(me);
    ctx[23] = perish_urg(foe);
    ctx[24] = if me.is_trapped() { 1.0 } else { 0.0 };
    ctx[26] = if foe_trapped_ml { 1.0 } else { 0.0 };
    ctx[27] = (me.stall_counter().min(3) as f32) * (1.0 / 3.0);
    ctx[29] = if foe_alive && (foe.vol_flags & vol_bit::DESTINY_BOND) != 0 { 1.0 } else { 0.0 };
    ctx[30] = if opp_spikes > 0 { 1.0 } else { 0.0 };
    ctx[32] = if passing_alive { 1.5 } else if is_forced_sw { 1.0 } else { 0.0 };
    ctx[33] = if my_team_statused { 1.0 } else { 0.0 };
    ctx[34] = if me_ispec.is_mintberry || me_ispec.is_miracleberry { 1.0 } else { 0.0 };
    ctx[35] = if me_ispec.is_leftovers {
        1.0
    } else if me_ispec.is_goldberry || me_ispec.is_berry_juice || me_ispec.is_berry {
        0.5
    } else {
        0.0
    };
    ctx[36] = if foe_has_phaze { 1.0 } else { 0.0 };
    ctx[38] = if foe_has_ml && foe_has_ps {
        1.0
    } else if foe_has_ml || foe_has_ps {
        0.5
    } else {
        0.0
    };
    ctx[39] = if foe_has_boom { 1.0 } else { 0.0 };
    ctx[40] = if foe_has_rec { 1.0 } else { 0.0 };
    ctx[41] = if me_has_ml && me_has_ps { 1.0 } else { 0.0 };
    ctx[42] = if me_has_rev { 1.0 } else { 0.0 };
    ctx[43] = if opp_alive_u > 1 && !foe.is_trapped() { 1.0 } else { 0.0 };
    ctx[44] = if foe_has_sleep_live { 1.0 } else { 0.0 };
    ctx[45] = my_best_d.min(1.5);
    ctx[46] = foe_best_d.min(1.5);
    ctx[47] = foe_neg_b.min(1.5);
    ctx[48] = if me_has_rec { 1.0 } else { 0.0 };
    ctx[49] = if me_has_boom { 1.0 } else { 0.0 };

    let sleep_open = sleep_clause_off || !scratch.team_has_asleep[opp];
    let me_is_ghost = (table.mons[a_idx].type_mask & (1u32 << (table.ghost_type & 31))) != 0;
    let flying_bit = 1u32 << (table.flying_type & 31);
    let grass_bit = 1u32 << (table.grass_type & 31);
    let foe_status_open = foe_alive
        && foe_st == 0
        && foe.sub_hp() == 0
        && cb.sides[opp].safeguard_turns == 0;
    let num_my_moves = (table.mons[a_idx].num_moves as usize).min(4);

    let mut max_legal_move_d = 0.0f32;
    let mut move_dmgs = [(0.0f32, 0.0f32, 0.0f32); 7];
    let mut best_sw_def_v = f32::INFINITY;
    let mut best_sw_off_v = -1.0f32;
    let mut best_sw_hp_v = -1.0f32;
    let mut sw_cache = [(0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32); 7];

    for i in 0..n_acts.min(7) {
        let act = acts[i];
        if act < 4 {
            let m_slot = act as usize;
            if m_slot < num_my_moves && me_alive && foe_alive {
                let (d, ko, acc) =
                    scratch.active_move_dmg(cb, table, cview, side, opp, d_slot, m_slot);
                move_dmgs[i] = (d, ko, acc);
                if !table.move_specs[a_idx][m_slot].is_selfdestruct && d > max_legal_move_d {
                    max_legal_move_d = d;
                }
            }
        } else if (4..7).contains(&act) {
            let t_slot = (act - 4) as usize;
            let tm = scratch.meta[side][t_slot];
            let t_hp_f = (tm.hp_f * tm.inv_maxhp).clamp(0.0, 1.0);
            let (t2f_d, t2f_ko) = if foe_alive {
                scratch.pair(cb, table, cview, side, t_slot, opp, d_slot)
            } else {
                (0.0, 0.0)
            };
            let (f2t_d, f2t_ko) = if foe_alive {
                scratch.pair(cb, table, cview, opp, d_slot, side, t_slot)
            } else {
                (0.0, 0.0)
            };
            sw_cache[i] = (t_hp_f, t2f_d, t2f_ko, f2t_d, f2t_ko);
            if f2t_d < best_sw_def_v {
                best_sw_def_v = f2t_d;
            }
            if t2f_d > best_sw_off_v {
                best_sw_off_v = t2f_d;
            }
            if t_hp_f > best_sw_hp_v {
                best_sw_hp_v = t_hp_f;
            }
        }
    }

    let inv_max_legal_move_d = if max_legal_move_d > 0.01 { 1.0 / max_legal_move_d } else { 0.0 };
    let my_ref_active = cb.sides[side].reflect_turns > 0;
    let my_ls_active = cb.sides[side].lightscreen_turns > 0;
    let my_sg_active = cb.sides[side].safeguard_turns > 0;
    let sun_active = cb.weather_turns > 0 && cb.weather_kind == CompactWeather::Sun;
    let rain_active = cb.weather_turns > 0 && cb.weather_kind == CompactWeather::Rain;
    let sand_active = cb.weather_turns > 0 && cb.weather_kind == CompactWeather::Sandstorm;
    let spin_useful = my_spikes > 0 || (me.vol_flags & vol_bit::LEECH_SEED) != 0 || me.partially_trapped();
    let sand_syn_ok = (table.mons[a_idx].type_mask & table.sandstorm_immune_mask) != 0
        && foe_alive
        && (table.mons[d_idx].type_mask & table.sandstorm_immune_mask) == 0;

    for i in 0..n_acts.min(7) {
        if ((noop_mask >> i) & 1) != 0 {
            continue;
        }
        let act = acts[i];
        let row = &mut af[i];
        if act < 4 {
            let m_slot = act as usize;
            if m_slot >= num_my_moves {
                continue;
            }
            let ms = &table.move_specs[a_idx][m_slot];
            let (d_max, ko, acc) = move_dmgs[i];
            let d_hp = if foe_hp_f > 0.01 { (d_max * inv_foe_hp_f).min(1.5) } else { 0.0 };
            let primary_st_live = if ms.primary_status == Status::Tox as u8
                || ms.primary_status == Status::Psn as u8
            {
                foe_status_open && (table.mons[d_idx].type_mask & table.poison_immune_mask) == 0
            } else if ms.primary_status == Status::Par as u8 {
                foe_status_open && (ms.ignore_immunity || !mon_immune_to_type(table, d_idx, ms.move_type))
            } else if ms.primary_status != 0 && ms.primary_status != Status::Slp as u8 {
                foe_status_open
            } else {
                false
            };
            let vol_st_live = foe_alive
                && foe.sub_hp() == 0
                && (((ms.primary_vol & vol_bit::CONFUSION) != 0 && cb.sides[opp].safeguard_turns == 0)
                    || ((ms.primary_vol & vol_bit::LEECH_SEED) != 0
                        && (table.mons[d_idx].type_mask & grass_bit) == 0
                        && (foe.vol_flags & vol_bit::LEECH_SEED) == 0)
                    || ((ms.primary_vol & vol_bit::NIGHTMARE) != 0 && foe_st == Status::Slp as u8)
                    || (ms.special_kind == SpecialMoveKind::Curse
                        && me_is_ghost
                        && (foe.vol_flags & vol_bit::CURSE) == 0));

            row[0] = 0.0;
            row[1] = d_hp;
            row[2] = d_max.min(1.5);
            row[3] = ko;
            row[4] = (2.0 * d_hp).clamp(0.0, 1.0);
            row[5] = if !ms.is_selfdestruct
                && max_legal_move_d > 0.01
                && d_max >= max_legal_move_d - 1e-6
            {
                1.0
            } else {
                0.0
            };
            row[6] = if max_legal_move_d > 0.01 && !ms.is_selfdestruct {
                (d_max * inv_max_legal_move_d).clamp(0.0, 1.0)
            } else {
                0.0
            };
            row[7] = acc;
            row[8] = if ms.priority > 0 { 1.0 } else if ms.priority < 0 { -1.0 } else { 0.0 };
            row[9] = if ms.is_selfdestruct { 1.0 } else { 0.0 };
            row[10] = if ms.is_rest { 1.0 } else { 0.0 };
            row[11] = if ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal { 1.0 } else { 0.0 };
            row[12] = if (ms.special_kind == SpecialMoveKind::Curse && !me_is_ghost)
                || ms.special_kind == SpecialMoveKind::BellyDrum
                || (ms.is_status && ms.boosts_self && ms.boosts.iter().any(|&(st_i, d)| st_i < 5 && d > 0))
            {
                1.0
            } else {
                0.0
            };
            row[13] = if ms.is_substitute { 1.0 } else { 0.0 };
            row[14] = if ms.primary_status == Status::Slp as u8 && sleep_open && foe_status_open { 1.0 } else { 0.0 };
            row[15] = if primary_st_live || vol_st_live || ms.special_kind == SpecialMoveKind::Swagger { 1.0 } else { 0.0 };
            row[16] = if ms.special_kind == SpecialMoveKind::Phaze { 1.0 } else { 0.0 };
            row[17] = if ms.special_kind == SpecialMoveKind::Haze { 1.0 } else { 0.0 };
            row[18] = if ms.special_kind == SpecialMoveKind::BatonPass { 1.0 } else { 0.0 };
            row[19] = if ms.special_kind == SpecialMoveKind::Spikes { 1.0 } else { 0.0 };
            row[20] = if ms.is_protect { 1.0 } else { 0.0 };
            row[21] = if ms.is_endure { 1.0 } else { 0.0 };
            row[22] = if ms.special_kind == SpecialMoveKind::MeanLook { 1.0 } else { 0.0 };
            row[23] = if ms.special_kind == SpecialMoveKind::PerishSong { 1.0 } else { 0.0 };
            row[24] = if ms.special_kind == SpecialMoveKind::DestinyBond { 1.0 } else { 0.0 };
            row[25] = if ms.is_sleep_usable { 1.0 } else { 0.0 };
            row[26] = if matches!(ms.special_kind, SpecialMoveKind::Counter | SpecialMoveKind::MirrorCoat) { 1.0 } else { 0.0 };
            row[27] = if matches!(ms.special_kind, SpecialMoveKind::Pursuit | SpecialMoveKind::Thief | SpecialMoveKind::PainSplit) { 1.0 } else { 0.0 };
            row[28] = if ms.sec_chance_256 > 0 { (ms.sec_chance_256 as f32 * (1.0 / 256.0)).clamp(0.0, 1.0) } else { 0.0 };
            let pp = me.pp[m_slot];
            row[29] = if pp <= 2 { 1.0 } else if pp <= 4 { 0.5 } else { 0.0 };
            if !ms.is_status && me_alive {
                let mut b_sum = 0.0f32;
                let mut b_cnt = 0.0f32;
                for bs in 0..3usize {
                    if bs == d_slot || !scratch.meta[opp][bs].alive {
                        continue;
                    }
                    let (bd, _, _) =
                        scratch.active_move_dmg(cb, table, cview, side, opp, bs, m_slot);
                    b_sum += bd.min(1.5);
                    b_cnt += 1.0;
                }
                row[30] = if b_cnt > 0.0 { b_sum / b_cnt } else { 0.0 };
            }
            row[31] = if foe_alive
                && !ms.is_status
                && !ms.ignore_immunity
                && ms.base_power > 0
                && (foe.vol_flags & vol_bit::FORESIGHT) == 0
                && mon_immune_to_type(table, d_idx, ms.move_type)
            {
                1.0
            } else {
                0.0
            };
            row[32] = if ms.is_recharge || ms.recoil_quarter { 1.0 } else { 0.0 };
            row[33] = if matches!(ms.special_kind, SpecialMoveKind::Reflect | SpecialMoveKind::LightScreen | SpecialMoveKind::Safeguard) { 1.0 } else { 0.0 };
            row[34] = if ms.special_kind == SpecialMoveKind::RapidSpin {
                if spin_useful { 1.0 } else { 0.25 }
            } else {
                0.0
            };
            row[35] = if ms.special_kind == SpecialMoveKind::HealBell { 1.0 } else { 0.0 };
            row[36] = if matches!(ms.special_kind, SpecialMoveKind::Encore | SpecialMoveKind::Disable) { 1.0 } else { 0.0 };
            row[37] = if ms.is_status
                && !ms.boosts_self
                && ms.boosts.iter().any(|&(st_i, d)| st_i < 5 && d < 0)
                && foe.sub_hp() == 0
            {
                1.0
            } else {
                0.0
            };
            row[38] = if matches!(ms.special_kind, SpecialMoveKind::Sandstorm | SpecialMoveKind::RainDance | SpecialMoveKind::SunnyDay) {
                1.0
            } else {
                0.0
            };
            let useless = (ms.special_kind == SpecialMoveKind::MeanLook && (foe_trapped_ml || opp_alive_u <= 1))
                || (ms.special_kind == SpecialMoveKind::PerishSong
                    && (my_alive_u <= 1 || (me_perish && foe_perish && foe_trapped_ml)))
                || ((ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal) && my_hp_f >= 0.99)
                || (ms.is_rest && my_hp_f >= 0.99 && my_st == 0);
            row[39] = if useless { 1.0 } else { 0.0 };
            let scr_wea_red = (ms.special_kind == SpecialMoveKind::Reflect && my_ref_active)
                || (ms.special_kind == SpecialMoveKind::LightScreen && my_ls_active)
                || (ms.special_kind == SpecialMoveKind::Safeguard && my_sg_active)
                || (ms.special_kind == SpecialMoveKind::SunnyDay && sun_active)
                || (ms.special_kind == SpecialMoveKind::RainDance && rain_active)
                || (ms.special_kind == SpecialMoveKind::Sandstorm && sand_active);
            row[40] = if scr_wea_red { 1.0 } else { 0.0 };
            let wea_syn = !scr_wea_red
                && ((ms.special_kind == SpecialMoveKind::SunnyDay && me_has_sun_ben)
                    || (ms.special_kind == SpecialMoveKind::RainDance && me_has_rain_ben)
                    || (ms.special_kind == SpecialMoveKind::Sandstorm && sand_syn_ok));
            row[41] = if wea_syn { 1.0 } else { 0.0 };
            row[42] = if ms.is_solarbeam && !sun_active { 1.0 } else { 0.0 };
            row[43] = if !ms.is_status && !ms.is_selfdestruct && (d_max > 0.001 || ko > 0.001) {
                1.0
            } else {
                0.0
            };
        } else if (4..7).contains(&act) {
            let t_slot = (act - 4) as usize;
            let t_idx = side * 3 + t_slot;
            let t_meta = scratch.meta[side][t_slot];
            let (t_hp_f, t2f_d, t2f_ko, f2t_d, f2t_ko) = sw_cache[i];
            let t_ehp_f = (entry_hp(cb, table, side, t_slot).max(0) as f32 * t_meta.inv_maxhp).clamp(0.0, 1.0);
            let t_st = t_meta.status_raw;
            let t_spd = scratch.speed(cb, table, side, t_slot);
            let t_spd_cmp = if t_spd > foe_spd { 1.0 } else if t_spd < foe_spd { -1.0 } else { 0.0 };
            let t2f_hp = if foe_hp_f > 0.01 { (t2f_d * inv_foe_hp_f).min(1.5) } else { 0.0 };
            let f2t_hp = if t_ehp_f > 0.01 { (f2t_d / t_ehp_f).min(1.5) } else { 1.5 };

            let (t_tr, rpp) = scratch.mon_traits(cb, table, cview, t_idx);
            let t_has_ml = (t_tr & mtrait::ML) != 0;
            let t_has_ps = (t_tr & mtrait::PS) != 0;
            let t_has_db = (t_tr & mtrait::DBOND) != 0;
            let t_has_hb = (t_tr & mtrait::HB) != 0;
            let t_has_spin = (t_tr & mtrait::SPIN) != 0;
            let t_has_phaze = (t_tr & (mtrait::PHAZE | mtrait::HAZE)) != 0;
            let t_has_boom = (t_tr & mtrait::BOOM) != 0;
            let t_has_slp = (t_tr & mtrait::SLP_MV) != 0;
            let t_has_setup = (t_tr & mtrait::SETUP) != 0;
            let has_rec = rpp > 0.0;
            let rec_pp_f = (rpp * 0.05).clamp(0.0, 1.0);

            let mut bp_dmg = 0.0f32;
            if passing_alive && foe_alive {
                let mut tmp = *cb;
                tmp.mons[t_idx].boosts = me.boosts;
                tmp.mons[t_idx].vol_flags |= me.vol_flags & vol_bit::SUBSTITUTE;
                bp_dmg = (tmp.best_hit_fraction(table, side, t_slot, opp, d_slot) as f32).min(1.5);
            }
            let mut team_d = 0.0f32;
            let mut team_n = 0.0f32;
            for es in 0..3usize {
                if scratch.meta[opp][es].alive {
                    let ed = if es == d_slot {
                        t2f_d
                    } else {
                        scratch.pair(cb, table, cview, side, t_slot, opp, es).0
                    };
                    team_d += ed.min(1.5);
                    team_n += 1.0;
                }
            }

            row[0] = 1.0;
            row[1] = t_hp_f;
            row[2] = t_ehp_f;
            row[3] = (expected_sleep_turns(cb, side, t_slot) as f32 * 0.25).clamp(0.0, 1.0);
            row[4] = if t_st != 0 && t_st != Status::Slp as u8 { 1.0 } else { 0.0 };
            row[5] = t2f_hp;
            row[6] = t2f_d.min(1.5);
            row[7] = t2f_ko;
            row[8] = f2t_hp;
            row[9] = f2t_d.min(1.5);
            row[10] = f2t_ko;
            row[11] = t_spd_cmp;
            row[12] = if has_rec && f2t_d < 0.45 && t_st != Status::Frz as u8 { 1.0 } else { 0.0 };
            row[13] = (t2f_d - my_best_d).clamp(-1.5, 1.5);
            row[14] = (foe_best_d - f2t_d).clamp(-1.5, 1.5);
            row[15] = if t_has_phaze { 1.0 } else { 0.0 };
            row[16] = if t_has_boom { 1.0 } else { 0.0 };
            row[17] = if t_has_slp && sleep_open { 1.0 } else { 0.0 };
            row[18] = if t_has_setup { 1.0 } else { 0.0 };
            row[19] = if t_meta.ispec.is_leftovers { 1.0 } else { 0.0 };
            row[20] = if my_spikes > 0 && (table.mons[t_idx].type_mask & flying_bit) == 0 {
                1.0
            } else {
                0.0
            };
            row[21] = if t_ehp_f > f2t_d * 1.1 && t_ehp_f > 0.05 { 1.0 } else { 0.0 };
            row[22] = bp_dmg;
            row[23] = if team_n > 0.0 { team_d / team_n } else { 0.0 };
            row[24] = rec_pp_f;
            row[25] = if f2t_d <= best_sw_def_v + 1e-6 { 1.0 } else { 0.0 };
            row[26] = if t2f_d >= best_sw_off_v - 1e-6 { 1.0 } else { 0.0 };
            row[27] = if t_hp_f >= best_sw_hp_v - 1e-6 { 1.0 } else { 0.0 };
            row[28] = if t_has_ml && t_has_ps { 1.0 } else { 0.0 };
            row[29] = if t_has_db { 1.0 } else { 0.0 };
            row[30] = if f2t_d < 0.25 && t_ehp_f > 0.35 { 1.0 } else { 0.0 };
            row[31] = if f2t_ko > 0.5 || f2t_hp >= 0.95 { 1.0 } else { 0.0 };
            row[32] = if !is_forced_sw && foe_trapped_ml && foe_perish && me_perish && me.perish_turns() >= 2 {
                1.0
            } else {
                0.0
            };
            row[33] = if !is_forced_sw && me_perish && me.perish_turns() == 1 { 1.0 } else { 0.0 };
            row[34] = if t_has_hb && my_team_statused { 1.0 } else { 0.0 };
            row[35] = if t_has_spin && my_spikes > 0 { 1.0 } else { 0.0 };
            row[36] = (2.0 * t2f_hp).clamp(0.0, 1.0);
            row[37] = (t_ehp_f - 2.0 * f2t_d).clamp(-1.0, 1.0);
            row[38] = if f2t_d < 0.35 && t2f_d > 0.30 { 1.0 } else { 0.0 };
            row[39] = if t_ehp_f < 0.25 && f2t_hp > 0.8 { 1.0 } else { 0.0 };
            row[40] = mon_normal_resist_feat(table, t_idx);
            let t_has_slptalk = t_st == Status::Slp as u8 && (t_tr & mtrait::SLPTALK) != 0;
            row[41] = if t_has_slptalk { 1.0 } else { 0.0 };
            row[42] = if has_rec { 1.0 } else { 0.0 };
            row[43] = if (foe_has_ml || foe_has_ps)
                && (t_has_phaze || t2f_hp >= 0.50 || t_has_boom || (t_has_slp && sleep_open))
            {
                1.0
            } else {
                0.0
            };
        }
    }
    (ctx, af)
}

/// Evaluate pure mechanical distilled `R5` rule logits directly from `(ctx, af)` (zero hidden layers, 196 named weights).
#[inline]
fn eval_r5_rule_logits(
    ctx: &[f32; POLICY_CTX_DIM],
    af: &[[f32; POLICY_ACT_DIM]; 7],
    n: usize,
    noop_mask: u8,
) -> [f32; 7] {
    let mut z = [0.0f32; 7];
    let w = &POLICY_R5_W;
    debug_assert_eq!(POLICY_R5_DIM, 196);

    let my_hp = ctx[0];
    let foe_hp = ctx[1];
    let my_slp = ctx[2];
    let my_st = ctx[3].max(ctx[4]).max(ctx[5]).max(ctx[6]);
    let my_frz = ctx[6];
    let foe_slp = ctx[7];
    let my_sub = ctx[10];
    let foe_sub = ctx[11];
    let spd_cmp = ctx[12];
    let my_pos_b = ctx[13];
    let foe_pos_b = ctx[14];
    let my_neg_b = ctx[15];
    let my_best_hp = ctx[16];
    let my_best_ko = ctx[17];
    let foe_best_hp = ctx[18];
    let foe_best_ko = ctx[19];
    let my_alive = ctx[20];
    let opp_alive = ctx[21];
    let perish_me = ctx[22];
    let perish_foe = ctx[23];
    let me_trapped = ctx[24];
    let foe_trapped_ml = ctx[26];
    let me_stall = ctx[27];
    let foe_dbond = ctx[29];
    let opp_spikes = ctx[30];
    let is_fsw = ctx[32];
    let team_st = ctx[33];
    let me_mint = ctx[34];
    let me_left = ctx[35];
    let foe_phaze = ctx[36];
    let foe_ml_ps = ctx[38];
    let foe_boom = ctx[39];
    let foe_rec = ctx[40];
    let me_ml_ps = ctx[41];
    let me_rev = ctx[42];
    let foe_can_sw = ctx[43];
    let foe_has_slp = ctx[44];
    let my_best_d = ctx[45];
    let foe_best_d = ctx[46];
    let foe_neg_b = ctx[47];
    let me_has_rec = ctx[48];
    let me_has_boom = ctx[49];

    let spd_pos = spd_cmp.max(0.0);
    let spd_neg = (-spd_cmp).max(0.0);
    let foe_bhp_c = foe_best_hp.min(1.5);
    let asleep_m = my_slp > 0.01;
    let has_my_sub = if my_sub > 0.01 { 1.0f32 } else { 0.0f32 };
    let has_foe_sub = if foe_sub > 0.01 { 1.0f32 } else { 0.0f32 };
    let perish_stall_ok = perish_me > 0.0 && perish_me < 0.9 && foe_trapped_ml > 0.5;
    let perish_bad = perish_me > 0.0 && !perish_stall_ok;
    let stall_hi = me_stall > 0.01;

    let sw_ctx_base = w[88]
        + w[97] * my_pos_b
        + w[98] * my_neg_b
        + w[99] * if asleep_m { 1.0 } else { 0.0 }
        + w[106] * spd_neg
        + w[109] * (foe_ml_ps * (1.0 - me_trapped) * (0.55 - my_best_hp).max(0.0))
        + w[115] * my_hp
        + w[119] * my_best_ko
        + w[120] * my_best_d
        + w[121] * (me_has_rec * (1.0 - my_hp))
        + w[122] * (me_has_boom * (1.0 - my_hp))
        + w[173] * foe_slp
        + w[174] * has_my_sub
        + w[194] * my_frz;

    for i in 0..n.min(7) {
        if ((noop_mask >> i) & 1) != 0 {
            continue;
        }
        let r = &af[i];
        let mut s = 0.0f32;
        if r[0] <= 0.5 {
            let d_hp = r[1];
            let d_max = r[2];
            let ko = r[3];
            let h2 = r[4];
            let is_best = r[5];
            let rel_d = r[6];
            let acc = r[7];
            let prio = r[8];
            let is_boom = r[9];
            let is_rest = r[10];
            let is_heal = r[11];
            let is_setup = r[12];
            let is_sub = r[13];
            let is_slp = r[14];
            let is_st = r[15];
            let is_phaze = r[16];
            let is_haze = r[17];
            let is_bp = r[18];
            let is_spk = r[19];
            let is_prot = r[20];
            let is_end = r[21];
            let is_ml = r[22];
            let is_ps = r[23];
            let is_db = r[24];
            let is_slpu = r[25];
            let is_cnt = r[26];
            let is_misc = r[27];
            let sec = r[28];
            let bdmg = r[30];
            let imm = r[31];
            let rech = r[32];
            let is_scr = r[33];
            let is_spin = r[34];
            let is_hb = r[35];
            let is_enc = r[36];
            let is_deb = r[37];
            let is_wea = r[38];
            let scr_wea_red = r[40];
            let wea_syn = r[41];
            let solar_ns = r[42];

            let d_hp_c = d_hp.min(1.3);
            let atk_m = is_boom < 0.5 && (d_max > 0.001 || ko > 0.001);

            if atk_m {
                s += w[0] * ko
                    + w[1] * d_hp_c
                    + w[2] * h2
                    + w[3] * is_best
                    + w[4] * rel_d
                    + w[5] * bdmg
                    + w[6] * sec
                    + w[8] * (rech * (1.0 - ko))
                    + w[10] * (ko * foe_dbond)
                    + w[11] * (ko * spd_pos)
                    + w[12] * (is_best * spd_cmp)
                    + w[16] * (me_ml_ps * rel_d * (1.0 - foe_trapped_ml))
                    + w[18] * (rel_d * my_pos_b)
                    + w[19] * (rel_d * my_neg_b)
                    + w[20] * (ko * my_pos_b)
                    + w[21] * (ko * my_neg_b)
                    + w[22] * (is_best * foe_boom * my_hp)
                    + w[62] * (rel_d * foe_neg_b)
                    + w[168] * my_slp
                    + w[169] * (is_best * my_slp)
                    + w[171] * (rel_d * foe_slp)
                    + w[175] * has_my_sub
                    + w[177] * (has_foe_sub * d_hp_c)
                    + w[178] * (rel_d * perish_foe)
                    + w[179] * (rel_d * perish_me)
                    + w[180] * (is_best * perish_foe)
                    + w[192] * (ko * (1.0 - foe_can_sw));
                if prio > 0.5 {
                    if ko > 0.2 || d_hp > 0.6 {
                        s += w[7];
                    }
                    s += w[166] * (foe_best_ko * d_hp.min(1.0));
                }
            }
            if prio > 0.5 {
                s += w[167];
            }
            if imm > 0.5 {
                s += w[9] * (1.0 - 0.5 * bdmg.min(1.0));
            }
            if prio < 0.5 && is_prot < 0.5 && is_end < 0.5 && is_db < 0.5 {
                s += w[13] * (spd_neg * foe_bhp_c);
            }
            if solar_ns > 0.5 {
                s += w[17];
            }

            if is_boom > 0.5 {
                s += w[23]
                    + w[24] * (d_hp_c + 0.7 * ko)
                    + w[25] * ((0.55 - my_hp).max(0.0) + 0.7 * foe_best_ko)
                    + w[26] * my_hp
                    + w[182] * (d_hp_c - my_best_hp).max(0.0)
                    + w[183] * perish_me.max(me_trapped)
                    + w[184] * foe_pos_b
                    + w[189] * foe_bhp_c
                    + w[190] * foe_best_d;
                if my_alive <= 0.35 {
                    s += w[27];
                }
            }

            let mut heal_or_rest_live = false;
            if is_heal > 0.5 {
                if perish_stall_ok {
                    s += w[35];
                } else if perish_bad {
                    s += w[37];
                } else if my_hp >= 0.96 {
                    s += w[33];
                } else {
                    heal_or_rest_live = true;
                    s += w[28] * (1.0 - my_hp)
                        + w[29] * if foe_best_hp < 0.52 { 1.0 } else { -0.5 };
                }
            }
            if is_rest > 0.5 {
                s += w[170] * my_slp;
                if perish_stall_ok {
                    s += w[36];
                } else if perish_bad {
                    s += w[37];
                } else if my_hp >= 0.96 && my_st < 0.5 {
                    s += w[34];
                } else {
                    heal_or_rest_live = true;
                    s += w[30] * ((1.0 - my_hp) + 0.4 * my_st)
                        + w[31] * (me_mint + if foe_best_hp < 0.45 { 0.7 } else { -0.5 })
                        + w[32] * (foe_bhp_c * (1.0 - me_mint));
                }
            }
            if heal_or_rest_live {
                s += w[63] * my_pos_b;
            }

            if is_setup > 0.5 {
                s += w[38] * (1.0 - 0.5 * my_pos_b)
                    + w[39] * ((0.55 - foe_best_hp).max(0.0) * my_hp * if perish_me > 0.0 { 0.0 } else { 1.0 })
                    + w[41] * my_neg_b
                    + w[172] * foe_slp
                    + w[176] * has_my_sub;
                if foe_ml_ps > 0.5 && me_trapped < 0.5 && my_best_hp < 0.4 {
                    s += w[40];
                }
            }
            if is_sub > 0.5 {
                s += w[42] * if my_sub < 0.01 && my_hp > 0.28 {
                    1.0 + 0.5 * spd_pos
                } else {
                    -1.0
                };
            }

            if is_slp > 0.5 {
                s += w[43] * acc + w[15] * (acc * spd_cmp);
            }
            if is_st > 0.5 {
                s += w[44] * (acc * if foe_rec > 0.5 { 1.2 } else { 1.0 })
                    + w[15] * (acc * spd_cmp);
            }
            if is_phaze > 0.5 {
                if me_trapped > 0.5 && perish_me >= 0.25 {
                    s += w[45];
                } else if foe_pos_b >= 0.4 || (opp_spikes > 0.5 && opp_alive > 0.35) {
                    s += w[46] * (1.0 + foe_pos_b);
                } else {
                    s += w[47];
                }
            }
            if is_haze > 0.5 {
                s += w[48] * if foe_pos_b >= 0.4 { 1.0 } else { -0.8 };
            }
            if is_bp > 0.5 {
                if my_pos_b >= 0.25 || my_sub > 0.01 || foe_trapped_ml > 0.5 {
                    s += w[49];
                } else {
                    s += w[50];
                }
            }
            if is_spk > 0.5 {
                s += w[51] * if opp_spikes < 0.5 && opp_alive > 0.35 { 1.0 } else { -1.0 };
            }
            if is_spin > 0.5 {
                s += w[52] * if is_spin > 0.8 { 1.0 } else { -0.5 };
            }
            if is_hb > 0.5 {
                s += w[53] * if team_st > 0.5 { 1.0 } else { -1.0 };
            }
            if is_scr > 0.5 && scr_wea_red < 0.5 {
                s += w[54] * if foe_best_hp > 0.25 { 1.0 } else { 0.2 };
            }
            if is_enc > 0.5 {
                s += w[55] * if spd_cmp >= 0.0 { 1.0 } else { 0.3 };
            }
            if is_deb > 0.5 {
                s += w[56] * if foe_best_hp > 0.22 { 1.0 } else { 0.1 };
            }
            if is_cnt > 0.5 {
                s += w[57] * if my_hp > 0.38 && foe_best_hp > 0.22 { 1.0 } else { -0.5 }
                    + w[185] * (foe_bhp_c * my_hp);
            }
            if is_misc > 0.5 && d_max < 0.001 {
                s += w[58] * (foe_hp - my_hp + 0.15).max(0.0);
            }
            if is_wea > 0.5 {
                if wea_syn > 0.5 {
                    s += w[59];
                } else if scr_wea_red < 0.5 {
                    s += w[60];
                }
            }
            if scr_wea_red > 0.5 {
                s += w[61];
            }

            if is_ml > 0.5 {
                if foe_trapped_ml > 0.5 || opp_alive <= 0.35 {
                    s += w[67];
                } else {
                    s += w[14] * spd_cmp
                        + w[65] * (0.55 - foe_best_hp).max(0.0)
                        + w[191] * foe_best_d;
                    if me_ml_ps > 0.5 && my_alive > 0.35 {
                        s += w[64] * (1.0 - 0.5 * foe_phaze - 0.5 * foe_best_ko);
                    } else {
                        s += w[66] * (1.0 - 0.4 * foe_phaze);
                    }
                }
            }
            if is_ps > 0.5 {
                if perish_me >= 0.9 {
                    s += w[71];
                } else if my_alive <= 0.35
                    || (perish_me > 0.0 && perish_foe > 0.0 && foe_trapped_ml > 0.5)
                {
                    s += w[70];
                } else if foe_trapped_ml > 0.5 && perish_foe < 0.01 {
                    s += w[68];
                } else {
                    s += w[69] * (1.0 + foe_pos_b);
                }
            }
            if is_db > 0.5 {
                if my_alive <= 0.35 {
                    s += w[75];
                } else if foe_trapped_ml > 0.5 && perish_foe >= 0.25 {
                    s += w[72];
                } else if (foe_best_ko > 0.30 || my_hp < 0.48) && spd_cmp >= 0.0 {
                    s += w[73];
                } else {
                    s += w[74];
                }
            }
            if is_prot > 0.5 {
                s += w[186] * foe_best_ko + w[187] * foe_bhp_c + w[188] * foe_trapped_ml;
                if stall_hi {
                    s += w[78] * (me_stall * 3.0);
                } else if perish_me >= 0.9 && my_alive > 0.35 {
                    s += w[77];
                } else if foe_trapped_ml > 0.5 && perish_foe >= 0.25 && perish_me <= 0.55 {
                    s += w[76];
                } else {
                    s += w[81];
                    if foe_boom > 0.5 {
                        s += w[79];
                    }
                    if me_left > 0.8 && my_hp < 0.90 {
                        s += w[80];
                    }
                }
            }
            if is_end > 0.5 {
                if stall_hi {
                    s += w[78] * (me_stall * 3.0);
                } else if me_rev > 0.5 && foe_best_ko > 0.35 && my_hp > 0.2 {
                    s += w[82];
                } else {
                    s += w[83];
                }
            }

            if is_slpu > 0.5 {
                if asleep_m {
                    s += w[84];
                } else if foe_has_slp > 0.5 {
                    s += w[85];
                } else {
                    s += w[86];
                }
            } else if asleep_m {
                s += w[87];
            }

            s += w[193] * my_frz;
        } else {
            let t_ehp = r[2];
            let t_slp = r[3];
            let t_ost = r[4];
            let t2f_hp = r[5];
            let t2f_ko = r[7];
            let f2t_hp = r[8];
            let f2t_ko = r[10];
            let t_spd = r[11];
            let t_walls = r[12];
            let off_g = r[13];
            let t_phaze = r[15];
            let t_boom = r[16];
            let t_slp_mv = r[17];
            let t_setup = r[18];
            let t_left = r[19];
            let t_spk = r[20];
            let t_safe = r[21];
            let bp_dmg = r[22];
            let team_d = r[23];
            let rec_pp = r[24];
            let b_def = r[25];
            let b_off = r[26];
            let t_ml_ps = r[28];
            let t_db = r[29];
            let t_hwall = r[30];
            let t_ohko_r = r[31];
            let rel_perish = r[32];
            let perish_esc = r[33];
            let t_hb = r[34];
            let t_spin_n = r[35];
            let t_2hko = r[36];
            let t_surv2 = r[37];
            let t_wall_thr = r[38];
            let t_fodder = r[39];
            let t_res_boom = r[40];
            let t_slp_st = r[41];
            let t_has_rec = r[42];
            let t_beats_trap = r[43];

            let t_slp_no_st = if t_slp > 0.01 && t_slp_st < 0.5 { t_slp } else { 0.0 };
            let t2f_hp_c = t2f_hp.min(1.3);
            let f2t_hp_c = f2t_hp.min(1.5);

            if is_fsw < 0.5 {
                s += sw_ctx_base
                    + w[89] * (foe_best_hp - f2t_hp).clamp(-1.0, 1.5)
                    + w[90] * off_g
                    + w[91] * t_walls
                    + w[92] * t_hwall
                    + w[93] * t_safe
                    + w[94] * t_ehp
                    + w[95] * t_ohko_r
                    + w[96] * t_spk
                    + w[100] * perish_esc
                    + w[101] * rel_perish
                    + w[102] * b_def
                    + w[103] * b_off
                    + w[104] * t_spd
                    + w[105] * t_fodder
                    + w[107] * (spd_neg * foe_bhp_c * t_safe)
                    + w[108] * (foe_best_ko * (1.0 - t_ohko_r))
                    + w[110] * t2f_hp_c
                    + w[111] * team_d
                    + w[112] * rec_pp
                    + w[113] * t_left
                    + w[114] * t_surv2
                    + w[116] * (my_hp * foe_bhp_c * t_safe)
                    + w[117] * (my_hp * b_def)
                    + w[118] * (foe_hp * b_def)
                    + w[123] * (foe_boom * t_res_boom)
                    + w[124] * (foe_boom * t_safe)
                    + w[125] * (foe_pos_b * t_phaze)
                    + w[126] * t_slp_st
                    + w[127] * t_slp_no_st
                    + w[128] * t_has_rec
                    + w[129] * t_hb
                    + w[130] * t_spin_n
                    + w[131] * (t_beats_trap * (1.0 - me_trapped))
                    + w[132] * (t_ml_ps * (1.0 - foe_trapped_ml))
                    + w[181] * (perish_me * (1.0 - rel_perish) * (1.0 - perish_esc))
                    + w[195] * (t_hwall.max(t_wall_thr) * foe_best_d);
            } else {
                s += w[133] * t_hwall
                    + w[134] * t_walls
                    + w[135] * t_wall_thr
                    + w[136] * t2f_hp_c
                    + w[137] * t2f_ko
                    + w[138] * (t_spd.max(0.0) * t2f_ko)
                    + w[139] * (t_spd.max(0.0) * t_2hko)
                    + w[140] * f2t_hp_c
                    + w[141] * f2t_ko
                    + w[142] * ((-t_spd).max(0.0) * f2t_ko)
                    + w[143] * t_ohko_r
                    + w[144] * t_spd
                    + w[145] * t_ehp
                    + w[146] * t_surv2
                    + w[147] * t_slp_st
                    + w[148] * t_slp_no_st
                    + w[149] * t_ost
                    + w[150] * if is_fsw > 1.2 { bp_dmg } else { 0.0 }
                    + w[151] * b_def
                    + w[152] * b_off
                    + w[153] * t_ml_ps
                    + w[154] * (t_phaze * foe_pos_b)
                    + w[155] * (t_boom + t_db)
                    + w[156] * (t_slp_mv + t_setup)
                    + w[157] * rec_pp
                    + w[158] * t_has_rec
                    + w[159] * t_left
                    + w[160] * t_spk
                    + w[161] * team_d
                    + w[162] * t_fodder
                    + w[163] * (foe_boom * t_res_boom)
                    + w[164] * t_beats_trap
                    + w[165] * (t_hb + t_spin_n);
            }
        }
        z[i] = s;
    }
    z
}
/// Evaluate production interior priors (`R5_pure` 196-rule mechanical base, `inv_temp = 0.60`)
/// for BOTH sides at an interior `CompactBattle` node, sharing `TempoMatchCache::view_for`,
/// speeds, move traits, and pair/move damage queries across sides.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn policy_priors_both(
    cb: &CompactBattle,
    table: &MatchTable,
    cache: Option<&TempoMatchCache>,
    acts0: &[u8],
    n0: usize,
    acts1: &[u8],
    n1: usize,
    eps_p: f32,
) -> (([f32; 7], u8), ([f32; 7], u8)) {
    if n0 <= 1 && n1 <= 1 {
        let mut p0 = [0.0f32; 7];
        let mut p1 = [0.0f32; 7];
        if n0 == 1 { p0[0] = 1.0; }
        if n1 == 1 { p1[0] = 1.0; }
        return ((p0, 0), (p1, 0));
    }
    let view_opt = cache.and_then(|c| c.view_for(cb));
    let cview = view_opt.as_ref();
    let mut scratch = RichScratch::new(cb, table, cview);
    let r0 = policy_priors_inner(cb, table, cview, &mut scratch, 0, acts0, n0, eps_p);
    let r1 = policy_priors_inner(cb, table, cview, &mut scratch, 1, acts1, n1, eps_p);
    (r0, r1)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn policy_priors_inner(
    cb: &CompactBattle,
    table: &MatchTable,
    cview: Option<&CacheView<'_>>,
    scratch: &mut RichScratch,
    side: usize,
    acts: &[u8],
    n_acts: usize,
    eps_p: f32,
) -> ([f32; 7], u8) {
    let mut priors = [0.0f32; 7];
    let n = n_acts.min(7);
    if n == 0 {
        return (priors, 0);
    }
    if n == 1 {
        priors[0] = 1.0;
        return (priors, 0);
    }
    let noop_mask = compact_interior_noop_mask(cb, table, side, acts, n);
    let safe_bits = ((1u8 << n) - 1) & !noop_mask;
    let safe_cnt = safe_bits.count_ones() as usize;
    if safe_cnt == 1 {
        priors[safe_bits.trailing_zeros() as usize] = 1.0;
        return (priors, noop_mask);
    }
    let safe_cnt_f = safe_cnt.max(1) as f32;
    let inv_safe = 1.0 / safe_cnt_f;

    let (ctx, af) =
        extract_rich_features_inner(cb, table, cview, scratch, side, acts, n, noop_mask);
    let rule_z = eval_r5_rule_logits(&ctx, &af, n, noop_mask);

    let mut logits = [f32::NEG_INFINITY; 7];
    let mut max_l = f32::NEG_INFINITY;
    let mut bits = safe_bits;
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let l = rule_z[i] * POLICY_INV_TEMP;
        logits[i] = l;
        if l > max_l {
            max_l = l;
        }
    }

    let mut exp_sum = 0.0f32;
    let mut bits = safe_bits;
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let diff = logits[i] - max_l;
        let e = if diff == 0.0 { 1.0 } else { diff.clamp(-40.0, 0.0).exp() };
        priors[i] = e;
        exp_sum += e;
    }
    let eps = eps_p.clamp(0.0, 0.25);
    let unif = eps * inv_safe;
    let scale = if exp_sum > 1e-12 { (1.0 - eps) / exp_sum } else { 0.0 };
    let mut bits = safe_bits;
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        priors[i] = if scale > 0.0 {
            #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
            { priors[i].mul_add(scale, unif) }
            #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
            { priors[i] * scale + unif }
        } else {
            inv_safe
        };
    }
    (priors, noop_mask)
}
