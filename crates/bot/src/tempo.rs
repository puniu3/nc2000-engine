//! Precomputed per-match / per-preview static damage and trait caches
//! (`TempoMatchCache`, `PreviewTempoCache`) plus shared `CompactBattle`
//! speed/hazard/sleep/forced-switch helpers used by `compact_az`, `smmcts`,
//! `blind`, and `preview_search`.

use nc2000_engine::compact::{
    ext_vol_bit, vol_bit, CompactBattle, CompactMoveSpec, CompactWeather, MatchTable,
    SpecialMoveKind,
};
use nc2000_engine::state::{stat_idx, Status};

use crate::eval::{compact_turn_limit_outcome, EvalWeights};
use crate::linear::DmgKernel1D;

#[inline(always)]
pub(crate) fn effective_speed(cb: &CompactBattle, table: &MatchTable, side: usize, slot: usize) -> i32 {
    if table.ruleset.is_castle() {
        return cb.castle_speed_x3360(table, side, slot) as i32;
    }
    let idx = side * 3 + slot;
    let mon = &cb.mons[idx];
    let is_active = cb.sides[side].active_idx as usize == slot;
    // In PS, `exec_switch` clears `vol_flags = 0` on bench and re-attaches `PAR_SPEED_DROP` on switch-in.
    if !is_active {
        let base = (table.mons[idx].stored_stats[stat_idx::SPE] as i32).max(1);
        return if mon.status_raw() == Status::Par as u8 {
            (base / 4).max(1)
        } else {
            base.min(999)
        };
    }
    cb.mon_stat(table, side, slot, stat_idx::SPE, false, false)
}

#[inline]
fn is_grounded(table: &MatchTable, idx: usize) -> bool {
    (table.mons[idx].type_mask & (1u32 << (table.flying_type & 31))) == 0
}

#[inline]
pub(crate) fn spikes_layers(cb: &CompactBattle, side: usize) -> u8 {
    cb.sides[side].side_flags & 0x03
}

/// Effective starting HP for a mon if it fights now (deducting Spikes if benched & grounded).
#[inline]
pub(crate) fn entry_hp(cb: &CompactBattle, table: &MatchTable, side: usize, slot: usize) -> i16 {
    let idx = side * 3 + slot;
    let mut hp = cb.mons[idx].hp();
    if hp <= 0 {
        return 0;
    }
    let is_active = cb.sides[side].active_idx as usize == slot;
    let layers = spikes_layers(cb, side);
    if !is_active && layers > 0 && is_grounded(table, idx) {
        let spike_dmg = match layers {
            1 => table.mons[idx].quantum_1_8,
            2 => (table.mons[idx].maxhp / 6).max(1),
            _ => (table.mons[idx].maxhp / 4).max(1),
        };
        hp = (hp - spike_dmg).max(0);
    }
    hp
}

/// Expected remaining asleep turns before waking (0 if not asleep).
#[inline]
pub(crate) fn expected_sleep_turns(cb: &CompactBattle, side: usize, slot: usize) -> f64 {
    let mon = &cb.mons[side * 3 + slot];
    if mon.status_raw() != Status::Slp as u8 {
        return 0.0;
    }
    // In `CompactBattle`, `status_counter()` is the exact remaining sleep turns:
    // counter == 1 means wakes on this turn before acting (0 wasted turns).
    // counter >= 2 means sleeps `counter - 1` more turns.
    let c = mon.status_counter();
    if c <= 1 {
        0.0
    } else {
        (c - 1) as f64
    }
}

/// Gen 2 exact stat-stage multipliers for stages `-6..=+6` (`idx = stage + 6`).
const GEN2_STAGE_MULT: [f32; 13] = [
    0.25, 0.28, 0.33, 0.40, 0.50, 0.66, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0,
];

/// Castle PBS exact rational stat-stage multipliers `2/(2-s)` / `(2+s)/2` for stages `-6..=+6`.
const CASTLE_STAGE_MULT: [f32; 13] = [
    2.0 / 8.0,
    2.0 / 7.0,
    2.0 / 6.0,
    2.0 / 5.0,
    2.0 / 4.0,
    2.0 / 3.0,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
];

/// Gen 2 exact accuracy / evasion stage multipliers for stages `-6..=+6` (`3/(3-s)` / `(3+s)/3`).
const GEN2_ACC_STAGE_MULT: [f32; 13] = [
    0.33, 0.36, 0.43, 0.50, 0.60, 0.75, 1.0, 1.33, 1.66, 2.0, 2.33, 2.66, 3.0,
];

/// Castle PBS exact rational accuracy / evasion stage multipliers `3/(3-s)` / `(3+s)/3`.
const CASTLE_ACC_STAGE_MULT: [f32; 13] = [
    3.0 / 9.0,
    3.0 / 8.0,
    3.0 / 7.0,
    3.0 / 6.0,
    3.0 / 5.0,
    3.0 / 4.0,
    1.0,
    4.0 / 3.0,
    5.0 / 3.0,
    6.0 / 3.0,
    7.0 / 3.0,
    8.0 / 3.0,
    9.0 / 3.0,
];

const MOVE_FLAG_USABLE: u16 = 1 << 0;
const MOVE_FLAG_PHYSICAL: u16 = 1 << 1;
const MOVE_FLAG_FIXED: u16 = 1 << 2;
const MOVE_FLAG_WATER: u16 = 1 << 3;
const MOVE_FLAG_FIRE: u16 = 1 << 4;
const MOVE_FLAG_SOLARBEAM: u16 = 1 << 5;
const MOVE_FLAG_SELFDESTRUCT: u16 = 1 << 6;
pub(crate) const MOVE_FLAG_RECHARGE: u16 = 1 << 7;
const MOVE_FLAG_ALWAYS_HIT: u16 = 1 << 8;

#[derive(Clone, Copy, Default)]
pub(crate) struct CachedMoveDmg {
    pub(crate) mean_dmg: f32,
    pub(crate) min_norm: f32,
    pub(crate) max_norm: f32,
    pub(crate) max_crit: f32,
    pub(crate) p_hit: f32,
    pub(crate) p_crit: f32,
    pub(crate) flags: u16,
}

/// Shared bitflags for `compact_az::extract_mon_roles` (precomputed per-move in `StaticMonCache`).
pub(crate) mod value_role_bit {
    pub const ST: u32 = 1 << 0;
    pub const HB: u32 = 1 << 1;
    pub const BOOM: u32 = 1 << 2;
    pub const SETUP: u32 = 1 << 3;
    pub const PHAZE: u32 = 1 << 4;
    pub const TRUE_PHAZE: u32 = 1 << 5;
    pub const DISRUPT: u32 = 1 << 6;
    pub const CNT_PURS: u32 = 1 << 7;
    pub const SPIKES: u32 = 1 << 8;
    pub const SPIN: u32 = 1 << 9;
    pub const BP: u32 = 1 << 10;
    pub const SLEEP: u32 = 1 << 11;
    pub const PAR_TOX: u32 = 1 << 12;
    pub const DBOND: u32 = 1 << 13;
    pub const LEECH_SEED: u32 = 1 << 14;
    pub const ENDURE: u32 = 1 << 15;
    pub const WEATHER_OR_SCREEN: u32 = 1 << 16;
    pub const ANY_REC: u32 = 1 << 17;
}

/// Shared bitflags for `interior_policy::RichScratch::mon_traits` (precomputed per-move in `StaticMonCache`).
pub(crate) mod policy_trait_bit {
    pub const ML: u32 = 1 << 0;
    pub const PS: u32 = 1 << 1;
    pub const REV: u32 = 1 << 2;
    pub const REC: u32 = 1 << 3;
    pub const BOOM: u32 = 1 << 4;
    pub const SUN_BEN: u32 = 1 << 5;
    pub const RAIN_BEN: u32 = 1 << 6;
    pub const PHAZE: u32 = 1 << 7;
    pub const HAZE: u32 = 1 << 8;
    pub const BP: u32 = 1 << 9;
    pub const SLP_MV: u32 = 1 << 10;
    pub const DBOND: u32 = 1 << 11;
    pub const HB: u32 = 1 << 12;
    pub const SPIN: u32 = 1 << 13;
    pub const SETUP: u32 = 1 << 14;
    pub const SLPTALK: u32 = 1 << 15;
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) struct StaticMonCache {
    pub(crate) half_heal_slot: u8,
    pub(crate) half_heal_is_weather: bool,
    pub(crate) rest_slot: u8,
    pub(crate) sleep_talk_slot: u8,
    pub(crate) phaze_slot: u8,
    pub(crate) haze_slot: u8,
    pub(crate) bp_slot: u8,
    pub(crate) perish_slot: u8,
    pub(crate) dbond_slot: u8,
    pub(crate) encore_slot: u8,
    pub(crate) meanlook_slot: u8,
    pub(crate) pursuit_slot: u8,
    pub(crate) healbell_slot: u8,
    pub(crate) spikes_slot: u8,
    pub(crate) spin_slot: u8,
    pub(crate) leech_seed_slot: u8,
    pub(crate) endure_slot: u8,
    pub(crate) reversal_slot: u8,
    pub(crate) screen_mask: u8,
    pub(crate) weather_mask: u8,
    pub(crate) setup_mask: u8,
    pub(crate) sleep_mask: u8,
    pub(crate) toxic_mask: u8,
    pub(crate) twave_mask: u8,
    pub(crate) atk_mask: u8,
    pub(crate) rec_mask: u8,
    pub(crate) half_heal_mask: u8,
    pub(crate) rest_mask: u8,
    pub(crate) full_pp_mask: u8,
    pub(crate) sum_max_pp: u16,
    pub(crate) inv_sum_max_pp: f32,
    pub(crate) inv_max_pp: [f32; 4],
    pub(crate) inv_maxhp_f32: f32,
    pub(crate) move_value_roles: [u32; 4],
    pub(crate) full_value_roles: u32,
    pub(crate) move_policy_traits: [u32; 4],
    pub(crate) full_policy_traits: u32,
    pub(crate) st_attack_rate: f64,
    pub(crate) inv_maxhp: f64,
    pub(crate) q16_frac: f64,
    pub(crate) q8_frac: f64,
    pub(crate) sand_immune: bool,
    pub(crate) init_boost_type: u8,
    pub(crate) init_castle_boost_type: u8,
    pub(crate) init_stat_kind: nc2000_engine::compact::ItemStatKind,
    pub(crate) init_brightpowder: bool,
    pub(crate) init_scope_lens: bool,
}

impl Default for StaticMonCache {
    fn default() -> Self {
        Self {
            half_heal_slot: 0xFF,
            half_heal_is_weather: false,
            rest_slot: 0xFF,
            sleep_talk_slot: 0xFF,
            phaze_slot: 0xFF,
            haze_slot: 0xFF,
            bp_slot: 0xFF,
            perish_slot: 0xFF,
            dbond_slot: 0xFF,
            encore_slot: 0xFF,
            meanlook_slot: 0xFF,
            pursuit_slot: 0xFF,
            healbell_slot: 0xFF,
            spikes_slot: 0xFF,
            spin_slot: 0xFF,
            leech_seed_slot: 0xFF,
            endure_slot: 0xFF,
            reversal_slot: 0xFF,
            screen_mask: 0,
            weather_mask: 0,
            setup_mask: 0,
            sleep_mask: 0,
            toxic_mask: 0,
            twave_mask: 0,
            atk_mask: 0,
            rec_mask: 0,
            half_heal_mask: 0,
            rest_mask: 0,
            full_pp_mask: 0,
            sum_max_pp: 0,
            inv_sum_max_pp: 0.0,
            inv_max_pp: [1.0; 4],
            inv_maxhp_f32: 1.0,
            move_value_roles: [0; 4],
            full_value_roles: 0,
            move_policy_traits: [0; 4],
            full_policy_traits: 0,
            st_attack_rate: 0.0,
            inv_maxhp: 1.0,
            q16_frac: 0.0625,
            q8_frac: 0.125,
            sand_immune: false,
            init_boost_type: 0xFF,
            init_castle_boost_type: 0xFF,
            init_stat_kind: nc2000_engine::compact::ItemStatKind::None,
            init_brightpowder: false,
            init_scope_lens: false,
        }
    }
}

impl StaticMonCache {
    #[inline(always)]
    pub(crate) fn item_matches_init(&self, ispec: &nc2000_engine::compact::CompactItemSpec) -> bool {
        self.init_boost_type == ispec.boost_type
            && self.init_castle_boost_type == ispec.castle_boost_type
            && self.init_stat_kind == ispec.stat_kind
            && self.init_brightpowder == ispec.is_brightpowder
            && self.init_scope_lens == ispec.is_scope_lens
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CachedPairEntry {
    pub(crate) moves: [CachedMoveDmg; 4],
    pub(crate) best_norm_slot: u8,
    pub(crate) boom_slot: u8,
    pub(crate) any_dynamic_bp: bool,
    pub(crate) has_weather_acc: bool,
    pub(crate) has_drain: bool,
    pub(crate) has_recharge: bool,
}

impl Default for CachedPairEntry {
    fn default() -> Self {
        Self {
            moves: [CachedMoveDmg::default(); 4],
            best_norm_slot: 0xFF,
            boom_slot: 0xFF,
            any_dynamic_bp: false,
            has_weather_acc: false,
            has_drain: false,
            has_recharge: false,
        }
    }
}

/// Per-search precomputed static damage & trait table across all 6 mons and 18 directed pairs.
/// Built once at search root (~2 us) and reused across thousands of MCTS leaves with O(1) lookup,
/// including O(1) analytical Gen 2 boost/burn/screen/weather scaling (zero `DmgKernel1D` on leaves).
/// Tracks `party_roster` so switched `Battle` clones (which permute `side.party`) remap O(1) safely.
#[derive(Clone)]
pub struct TempoMatchCache {
    party_roster: [[u8; 3]; 2],
    mons: [StaticMonCache; 6],
    entries: [[[CachedPairEntry; 3]; 3]; 2],
}

#[derive(Clone, Copy)]
pub(crate) struct CacheView<'a> {
    cache: &'a TempoMatchCache,
    map: [[usize; 3]; 2],
}

impl<'a> CacheView<'a> {
    #[inline(always)]
    pub(crate) fn mon(&self, side: usize, slot: usize) -> &'a StaticMonCache {
        &self.cache.mons[side * 3 + self.map[side][slot]]
    }

    #[inline(always)]
    pub(crate) fn pair(&self, att_side: usize, att_slot: usize, def_slot: usize) -> &'a CachedPairEntry {
        let ca = self.map[att_side][att_slot];
        let cd = self.map[1 - att_side][def_slot];
        &self.cache.entries[att_side][ca][cd]
    }
}

impl TempoMatchCache {
    #[inline]
    pub(crate) fn view_for(&self, cb: &CompactBattle) -> Option<CacheView<'_>> {
        if cb.sides[0].party_roster == self.party_roster[0]
            && cb.sides[1].party_roster == self.party_roster[1]
        {
            return Some(CacheView { cache: self, map: [[0, 1, 2], [0, 1, 2]] });
        }
        let mut map = [[0usize; 3]; 2];
        for s in 0..2 {
            for slot in 0..3 {
                let r = cb.sides[s].party_roster[slot];
                let pos = (0..3).find(|&k| self.party_roster[s][k] == r)?;
                map[s][slot] = pos;
            }
        }
        Some(CacheView { cache: self, map })
    }

    pub fn build(base_cb: &CompactBattle, table: &MatchTable) -> Self {
        let mut clean_cb = *base_cb;
        clean_cb.weather_turns = 0;
        for s in 0..2 {
            clean_cb.sides[s].reflect_turns = 0;
            clean_cb.sides[s].lightscreen_turns = 0;
        }
        let mut mons = [StaticMonCache::default(); 6];
        for i in 0..6 {
            clean_cb.mons[i].boosts = [0; 7];
            clean_cb.mons[i].vol_flags = 0;
            clean_cb.mons[i].ext_flags = 0;
            clean_cb.mons[i].ext_timers = [0; 4];
            clean_cb.mons[i].rollout_rage = 0;
            clean_cb.mons[i].status_packed = 0;
            let maxhp = table.mons[i].maxhp.max(1);
            clean_cb.mons[i].hp_pool[0] = maxhp;
            clean_cb.mons[i].hp_pool[1] = 0;
            let n_moves = table.mons[i].num_moves as usize;
            let mut half_heal_slot = 0xFFu8;
            let mut half_heal_is_weather = false;
            let mut rest_slot = 0xFFu8;
            let mut sleep_talk_slot = 0xFFu8;
            let mut phaze_slot = 0xFFu8;
            let mut haze_slot = 0xFFu8;
            let mut bp_slot = 0xFFu8;
            let mut perish_slot = 0xFFu8;
            let mut dbond_slot = 0xFFu8;
            let mut encore_slot = 0xFFu8;
            let mut meanlook_slot = 0xFFu8;
            let mut pursuit_slot = 0xFFu8;
            let mut healbell_slot = 0xFFu8;
            let mut spikes_slot = 0xFFu8;
            let mut spin_slot = 0xFFu8;
            let mut leech_seed_slot = 0xFFu8;
            let mut endure_slot = 0xFFu8;
            let mut reversal_slot = 0xFFu8;
            let mut screen_mask = 0u8;
            let mut weather_mask = 0u8;
            let mut setup_mask = 0u8;
            let mut sleep_mask = 0u8;
            let mut toxic_mask = 0u8;
            let mut twave_mask = 0u8;
            let mut atk_mask = 0u8;
            let mut rec_mask = 0u8;
            let mut half_heal_mask = 0u8;
            let mut rest_mask = 0u8;
            let mut sum_max_pp = 0u16;
            let mut inv_max_pp = [1.0f32; 4];
            let mut move_value_roles = [0u32; 4];
            let mut move_policy_traits = [0u32; 4];
            let mut usable_st_attacks = 0usize;
            let is_ghost = (table.mons[i].type_mask & (1u32 << (table.ghost_type & 31))) != 0;
            let elec_type = table.electric_type;
            for m in 0..n_moves {
                let mpp = table.mons[i].max_pp[m].max(1);
                clean_cb.mons[i].pp[m] = mpp;
                sum_max_pp += u16::from(mpp);
                inv_max_pp[m] = 1.0 / f32::from(mpp);
                let ms = &table.move_specs[i][m];
                let mut vr = 0u32;
                let mut pt = 0u32;
                if !ms.is_status && !ms.is_selfdestruct {
                    atk_mask |= 1u8 << m;
                } else if ms.is_rest
                    || ms.is_half_heal
                    || ms.special_kind == SpecialMoveKind::WeatherHeal
                {
                    rec_mask |= 1u8 << m;
                }
                if ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal {
                    half_heal_mask |= 1u8 << m;
                }
                if ms.is_rest {
                    rest_mask |= 1u8 << m;
                }
                if ms.is_selfdestruct {
                    vr |= value_role_bit::BOOM;
                    pt |= policy_trait_bit::BOOM;
                }
                if ms.is_rest || ms.is_half_heal || ms.special_kind == SpecialMoveKind::WeatherHeal
                {
                    pt |= policy_trait_bit::REC;
                }
                if ms.is_fire || ms.is_solarbeam || ms.special_kind == SpecialMoveKind::WeatherHeal
                {
                    pt |= policy_trait_bit::SUN_BEN;
                }
                if ms.is_water
                    || (ms.move_type == elec_type && !ms.is_status && ms.base_acc_pct <= 75)
                {
                    pt |= policy_trait_bit::RAIN_BEN;
                }
                if ms.is_sleep_usable {
                    pt |= policy_trait_bit::SLPTALK;
                }
                if matches!(
                    ms.special_kind,
                    SpecialMoveKind::Counter | SpecialMoveKind::MirrorCoat | SpecialMoveKind::Pursuit
                ) {
                    vr |= value_role_bit::CNT_PURS | value_role_bit::DISRUPT;
                }
                if ms.is_half_heal {
                    half_heal_slot = m as u8;
                    half_heal_is_weather = false;
                } else if ms.special_kind == SpecialMoveKind::WeatherHeal && half_heal_slot == 0xFF
                {
                    half_heal_slot = m as u8;
                    half_heal_is_weather = true;
                }
                if ms.is_rest {
                    rest_slot = m as u8;
                }
                if ms.special_kind == SpecialMoveKind::Phaze {
                    if phaze_slot == 0xFF {
                        phaze_slot = m as u8;
                    }
                    vr |= value_role_bit::PHAZE | value_role_bit::TRUE_PHAZE;
                    pt |= policy_trait_bit::PHAZE;
                }
                if ms.special_kind == SpecialMoveKind::Haze {
                    if haze_slot == 0xFF {
                        haze_slot = m as u8;
                    }
                    vr |= value_role_bit::PHAZE;
                    pt |= policy_trait_bit::HAZE;
                }
                if ms.special_kind == SpecialMoveKind::BatonPass {
                    if bp_slot == 0xFF {
                        bp_slot = m as u8;
                    }
                    vr |= value_role_bit::BP;
                    pt |= policy_trait_bit::BP;
                }
                if ms.special_kind == SpecialMoveKind::PerishSong {
                    if perish_slot == 0xFF {
                        perish_slot = m as u8;
                    }
                    vr |= value_role_bit::DISRUPT;
                    pt |= policy_trait_bit::PS;
                }
                if ms.special_kind == SpecialMoveKind::DestinyBond {
                    if dbond_slot == 0xFF {
                        dbond_slot = m as u8;
                    }
                    vr |= value_role_bit::DBOND;
                    pt |= policy_trait_bit::DBOND;
                }
                if ms.special_kind == SpecialMoveKind::Encore {
                    if encore_slot == 0xFF {
                        encore_slot = m as u8;
                    }
                    vr |= value_role_bit::DISRUPT;
                }
                if ms.special_kind == SpecialMoveKind::MeanLook {
                    if meanlook_slot == 0xFF {
                        meanlook_slot = m as u8;
                    }
                    vr |= value_role_bit::DISRUPT;
                    pt |= policy_trait_bit::ML;
                }
                if ms.special_kind == SpecialMoveKind::Pursuit && pursuit_slot == 0xFF {
                    pursuit_slot = m as u8;
                }
                if ms.special_kind == SpecialMoveKind::HealBell {
                    if healbell_slot == 0xFF {
                        healbell_slot = m as u8;
                    }
                    vr |= value_role_bit::HB;
                    pt |= policy_trait_bit::HB;
                }
                if ms.special_kind == SpecialMoveKind::Spikes {
                    if spikes_slot == 0xFF {
                        spikes_slot = m as u8;
                    }
                    vr |= value_role_bit::SPIKES;
                }
                if ms.special_kind == SpecialMoveKind::RapidSpin {
                    if spin_slot == 0xFF {
                        spin_slot = m as u8;
                    }
                    vr |= value_role_bit::SPIN;
                    pt |= policy_trait_bit::SPIN;
                }
                if (ms.primary_vol & vol_bit::LEECH_SEED) != 0 {
                    if leech_seed_slot == 0xFF {
                        leech_seed_slot = m as u8;
                    }
                    vr |= value_role_bit::LEECH_SEED;
                }
                if ms.is_endure {
                    if endure_slot == 0xFF {
                        endure_slot = m as u8;
                    }
                    vr |= value_role_bit::ENDURE;
                }
                if ms.special_kind == SpecialMoveKind::FlailReversal {
                    if reversal_slot == 0xFF {
                        reversal_slot = m as u8;
                    }
                    pt |= policy_trait_bit::REV;
                }
                if matches!(
                    ms.special_kind,
                    SpecialMoveKind::Reflect
                        | SpecialMoveKind::LightScreen
                        | SpecialMoveKind::Safeguard
                ) {
                    screen_mask |= 1u8 << m;
                    vr |= value_role_bit::WEATHER_OR_SCREEN;
                }
                if matches!(
                    ms.special_kind,
                    SpecialMoveKind::Sandstorm
                        | SpecialMoveKind::RainDance
                        | SpecialMoveKind::SunnyDay
                ) {
                    weather_mask |= 1u8 << m;
                    vr |= value_role_bit::WEATHER_OR_SCREEN;
                }
                if (ms.special_kind == SpecialMoveKind::Curse && !is_ghost)
                    || ms.special_kind == SpecialMoveKind::BellyDrum
                    || (ms.is_status
                        && ms.boosts_self
                        && ms.boosts.iter().any(|&(st, d)| st < 5 && d > 0))
                {
                    setup_mask |= 1u8 << m;
                    vr |= value_role_bit::SETUP;
                    pt |= policy_trait_bit::SETUP;
                }
                if ms.primary_status == Status::Slp as u8 {
                    sleep_mask |= 1u8 << m;
                    vr |= value_role_bit::SLEEP | value_role_bit::DISRUPT;
                    pt |= policy_trait_bit::SLP_MV;
                } else if ms.primary_status == Status::Tox as u8 {
                    toxic_mask |= 1u8 << m;
                    vr |= value_role_bit::PAR_TOX | value_role_bit::DISRUPT;
                } else if ms.primary_status == Status::Par as u8 {
                    twave_mask |= 1u8 << m;
                    vr |= value_role_bit::PAR_TOX | value_role_bit::DISRUPT;
                }
                if ms.special_kind == SpecialMoveKind::SleepTalk {
                    sleep_talk_slot = m as u8;
                    vr |= value_role_bit::ST;
                } else if !ms.is_status && !ms.is_selfdestruct && ms.can_sleep_talk {
                    usable_st_attacks += 1;
                }
                move_value_roles[m] = vr;
                move_policy_traits[m] = pt;
            }
            let full_pp_mask = ((1u32 << n_moves) - 1) as u8;
            let full_value_roles = move_value_roles[0]
                | move_value_roles[1]
                | move_value_roles[2]
                | move_value_roles[3]
                | if rec_mask != 0 {
                    value_role_bit::ANY_REC
                } else {
                    0
                };
            let full_policy_traits = move_policy_traits[0]
                | move_policy_traits[1]
                | move_policy_traits[2]
                | move_policy_traits[3];
            let inv_maxhp = 1.0 / (maxhp as f64);
            let inv_maxhp_f32 = 1.0f32 / (maxhp as f32);
            let inv_sum_max_pp = if sum_max_pp > 0 {
                1.0f32 / f32::from(sum_max_pp)
            } else {
                0.0
            };
            let ispec = table.item_spec(base_cb.mons[i].item);
            mons[i] = StaticMonCache {
                half_heal_slot,
                half_heal_is_weather,
                rest_slot,
                sleep_talk_slot,
                phaze_slot,
                haze_slot,
                bp_slot,
                perish_slot,
                dbond_slot,
                encore_slot,
                meanlook_slot,
                pursuit_slot,
                healbell_slot,
                spikes_slot,
                spin_slot,
                leech_seed_slot,
                endure_slot,
                reversal_slot,
                screen_mask,
                weather_mask,
                setup_mask,
                sleep_mask,
                toxic_mask,
                twave_mask,
                atk_mask,
                rec_mask,
                half_heal_mask,
                rest_mask,
                full_pp_mask,
                sum_max_pp,
                inv_sum_max_pp,
                inv_max_pp,
                inv_maxhp_f32,
                move_value_roles,
                full_value_roles,
                move_policy_traits,
                full_policy_traits,
                st_attack_rate: if sleep_talk_slot != 0xFF && n_moves > 1 {
                    usable_st_attacks as f64 / (n_moves - 1) as f64
                } else {
                    0.0
                },
                inv_maxhp,
                q16_frac: (table.mons[i].quantum_1_16 as f64) * inv_maxhp,
                q8_frac: (table.mons[i].quantum_1_8 as f64) * inv_maxhp,
                sand_immune: (table.mons[i].type_mask & table.sandstorm_immune_mask) != 0,
                init_boost_type: ispec.boost_type,
                init_castle_boost_type: ispec.castle_boost_type,
                init_stat_kind: ispec.stat_kind,
                init_brightpowder: ispec.is_brightpowder,
                init_scope_lens: ispec.is_scope_lens,
            };
        }

        let mut entries = [[[CachedPairEntry::default(); 3]; 3]; 2];
        for att_side in 0..2 {
            let def_side = 1 - att_side;
            for att_slot in 0..3 {
                let att_idx = att_side * 3 + att_slot;
                let n_moves = table.mons[att_idx].num_moves as usize;
                for def_slot in 0..3 {
                    let def_idx = def_side * 3 + def_slot;
                    let mut entry = CachedPairEntry::default();
                    let mut best_norm_dmg = 0.0f32;
                    let mut best_boom_dmg = 0.0f32;
                    for m_i in 0..n_moves {
                        let ms = &table.move_specs[att_idx][m_i];
                        if ms.is_status {
                            continue;
                        }
                        if ms.drain_half {
                            entry.has_drain = true;
                        }
                        if ms.is_recharge {
                            entry.has_recharge = true;
                        }
                        if matches!(
                            ms.special_kind,
                            SpecialMoveKind::FlailReversal
                                | SpecialMoveKind::SuperFang
                                | SpecialMoveKind::PainSplit
                                | SpecialMoveKind::Counter
                                | SpecialMoveKind::MirrorCoat
                                | SpecialMoveKind::Rollout
                                | SpecialMoveKind::FuryCutter
                                | SpecialMoveKind::Rage
                                | SpecialMoveKind::DreamEater
                                | SpecialMoveKind::BeatUp
                                | SpecialMoveKind::Ohko
                        ) {
                            entry.any_dynamic_bp = true;
                        }
                        if ms.special_kind == SpecialMoveKind::Thunder {
                            entry.has_weather_acc = true;
                        }
                        let kern = DmgKernel1D::for_move(
                            &clean_cb,
                            table,
                            att_side,
                            att_slot,
                            def_side,
                            def_slot,
                            m_i,
                        );
                        if kern.max_dmg <= 0 {
                            continue;
                        }
                        let sm = summarize_kernel(&kern, ms);
                        entry.moves[m_i] = sm;
                        if (sm.flags & MOVE_FLAG_SELFDESTRUCT) != 0 {
                            if sm.mean_dmg > best_boom_dmg {
                                best_boom_dmg = sm.mean_dmg;
                                entry.boom_slot = m_i as u8;
                            }
                        } else {
                            let eff = if (sm.flags & MOVE_FLAG_RECHARGE) != 0 {
                                sm.mean_dmg * 0.55
                            } else {
                                sm.mean_dmg
                            };
                            if eff > best_norm_dmg {
                                best_norm_dmg = eff;
                                entry.best_norm_slot = m_i as u8;
                            }
                        }
                    }
                    entries[att_side][att_slot][def_slot] = entry;
                }
            }
        }
        Self {
            party_roster: [base_cb.sides[0].party_roster, base_cb.sides[1].party_roster],
            mons,
            entries,
        }
    }
}

/// Per-world 6×6 precomputed static damage & trait table for Team Preview.
/// Built once per opponent candidate world (~8 μs via <= 4 synthetic 3v3 blocks) and
/// sliced O(1) (~40 ns) into a 3×3 `TempoMatchCache` for every `(pick0, pick1)` pair
/// across both Stage-1 screening (up to 3,600 cells) and Stage-2 persistent PUCT trees.
#[derive(Clone)]
pub struct PreviewTempoCache {
    mons: [[StaticMonCache; 6]; 2],
    entries: [[[CachedPairEntry; 6]; 6]; 2],
}

impl PreviewTempoCache {
    pub fn build_for_preview_roster(
        roster: &nc2000_engine::compact::CompactPreviewRoster,
        party_lens: [usize; 2],
    ) -> Self {
        let mut mons = [[StaticMonCache::default(); 6]; 2];
        let mut entries = [[[CachedPairEntry::default(); 6]; 6]; 2];

        let make_blocks = |plen: usize| -> ([[u8; 3]; 2], usize) {
            let p = plen.clamp(1, 6) as u8;
            let b0 = [1, if p >= 2 { 2 } else { 0 }, if p >= 3 { 3 } else { 0 }];
            if p <= 3 {
                ([b0, b0], 1)
            } else {
                let b1 = [
                    4,
                    if p >= 5 { 5 } else { 1 },
                    if p >= 6 { 6 } else if p == 5 { 1 } else { 2 },
                ];
                ([b0, b1], 2)
            }
        };

        let (blk0, n0) = make_blocks(party_lens[0]);
        let (blk1, n1) = make_blocks(party_lens[1]);
        let picked0 = party_lens[0].min(3);
        let picked1 = party_lens[1].min(3);

        for b0 in 0..n0 {
            for b1 in 0..n1 {
                let (table, cb) = roster.build_turn1([blk0[b0], blk1[b1]], 0);
                let sub = TempoMatchCache::build(&cb, &table);
                let r0 = cb.sides[0].party_roster;
                let r1 = cb.sides[1].party_roster;
                for a in 0..picked0 {
                    let ra = (r0[a] as usize).min(5);
                    mons[0][ra] = sub.mons[a];
                    for d in 0..picked1 {
                        let rd = (r1[d] as usize).min(5);
                        entries[0][ra][rd] = sub.entries[0][a][d];
                    }
                }
                for a in 0..picked1 {
                    let ra = (r1[a] as usize).min(5);
                    mons[1][ra] = sub.mons[3 + a];
                    for d in 0..picked0 {
                        let rd = (r0[d] as usize).min(5);
                        entries[1][ra][rd] = sub.entries[1][a][d];
                    }
                }
            }
        }
        Self { mons, entries }
    }

    /// O(1) slice into a 3×3 `TempoMatchCache` matching `cb.sides[*].party_roster`
    /// (bit-for-bit identical to `TempoMatchCache::build(&cb, &table)`).
    #[inline]
    pub fn slice_for(&self, cb: &CompactBattle) -> TempoMatchCache {
        let mut mons = [StaticMonCache::default(); 6];
        let mut entries = [[[CachedPairEntry::default(); 3]; 3]; 2];
        let r0 = cb.sides[0].party_roster;
        let r1 = cb.sides[1].party_roster;
        for a in 0..3usize {
            let ra = (r0[a] as usize).min(5);
            mons[a] = self.mons[0][ra];
            for d in 0..3usize {
                let rd = (r1[d] as usize).min(5);
                entries[0][a][d] = self.entries[0][ra][rd];
            }
        }
        for a in 0..3usize {
            let ra = (r1[a] as usize).min(5);
            mons[3 + a] = self.mons[1][ra];
            for d in 0..3usize {
                let rd = (r0[d] as usize).min(5);
                entries[1][a][d] = self.entries[1][ra][rd];
            }
        }
        TempoMatchCache {
            party_roster: [r0, r1],
            mons,
            entries,
        }
    }
}

#[inline]
fn summarize_kernel(kern: &DmgKernel1D, ms: &CompactMoveSpec) -> CachedMoveDmg {
    let p_hit = kern.p_hit.clamp(0.0, 1.0);
    let min_norm = if kern.min_norm > 0 || kern.max_norm > 0 {
        kern.min_norm as f32
    } else {
        kern.mean_dmg
    };
    let max_norm = if kern.max_norm > 0 {
        kern.max_norm as f32
    } else {
        kern.max_dmg as f32
    };
    let crit_frac = kern.p_crit.clamp(0.0, 1.0);
    let mut flags = MOVE_FLAG_USABLE;
    if ms.is_physical {
        flags |= MOVE_FLAG_PHYSICAL;
    }
    if ms.fixed_damage != 0 {
        flags |= MOVE_FLAG_FIXED;
    }
    if ms.is_water {
        flags |= MOVE_FLAG_WATER;
    }
    if ms.is_fire {
        flags |= MOVE_FLAG_FIRE;
    }
    if ms.is_solarbeam {
        flags |= MOVE_FLAG_SOLARBEAM;
    }
    if ms.is_selfdestruct {
        flags |= MOVE_FLAG_SELFDESTRUCT;
    }
    if ms.is_recharge {
        flags |= MOVE_FLAG_RECHARGE;
    }
    if ms.always_hit {
        flags |= MOVE_FLAG_ALWAYS_HIT;
    }
    CachedMoveDmg {
        mean_dmg: kern.mean_dmg,
        min_norm,
        max_norm,
        max_crit: (kern.max_dmg as f32).max(max_norm),
        p_hit: p_hit.clamp(0.0, 1.0),
        p_crit: crit_frac,
        flags,
    }
}

/// Apply Gen 2 boosts, Burn, duration-weighted Screens, Weather, and Acc/Eva to a cached clean `CachedMoveDmg` in O(1).
#[inline(always)]
pub(crate) fn scale_cached_move(
    md: CachedMoveDmg,
    att_boosts: &[i8; 7],
    def_boosts: &[i8; 7],
    att_burned: bool,
    def_reflect_turns: u8,
    def_lightscreen_turns: u8,
    weather_kind: CompactWeather,
    weather_active: bool,
    is_castle: bool,
) -> CachedMoveDmg {
    let mut out = md;
    let acc_b = att_boosts[5];
    let eva_b = def_boosts[6];
    let acc_lut = if is_castle { &CASTLE_ACC_STAGE_MULT } else { &GEN2_ACC_STAGE_MULT };
    if (md.flags & MOVE_FLAG_ALWAYS_HIT) == 0 && (acc_b != 0 || eva_b != 0) {
        let ratio = acc_lut[(acc_b + 6).clamp(0, 12) as usize]
            / acc_lut[(eva_b + 6).clamp(0, 12) as usize];
        let old_h = out.p_hit.max(1e-4);
        let new_h = (out.p_hit * ratio).clamp(0.05, 1.0);
        out.mean_dmg *= new_h / old_h;
        out.p_hit = new_h;
    }
    if (md.flags & MOVE_FLAG_FIXED) != 0 {
        return out;
    }
    let is_phys = (md.flags & MOVE_FLAG_PHYSICAL) != 0;
    let (atk_b, def_b) = if is_phys {
        (att_boosts[0], def_boosts[1])
    } else {
        (att_boosts[2], def_boosts[3])
    };
    let stage_lut = if is_castle { &CASTLE_STAGE_MULT } else { &GEN2_STAGE_MULT };
    let stat_mult = if atk_b != 0 || def_b != 0 {
        stage_lut[(atk_b + 6).clamp(0, 12) as usize]
            / stage_lut[(def_b + 6).clamp(0, 12) as usize]
    } else {
        1.0
    };
    let burn_mult = if is_phys && att_burned { 0.5 } else { 1.0 };
    // Duration-weighted Reflect/Light Screen (never treat a 1-turn-remaining screen as permanent 0.5x!).
    let rem_screen = if is_phys { def_reflect_turns } else { def_lightscreen_turns };
    let screen_mult = if rem_screen > 0 {
        let w = ((rem_screen.min(5) as f32) / 4.5).clamp(0.25, 0.85);
        1.0 - 0.5 * w
    } else {
        1.0
    };
    let weather_mult = if weather_active {
        match weather_kind {
            CompactWeather::Rain => {
                if (md.flags & MOVE_FLAG_WATER) != 0 {
                    1.5
                } else if (md.flags & (MOVE_FLAG_FIRE | MOVE_FLAG_SOLARBEAM)) != 0 {
                    0.5
                } else {
                    1.0
                }
            }
            CompactWeather::Sun => {
                if (md.flags & MOVE_FLAG_FIRE) != 0 {
                    1.5
                } else if (md.flags & MOVE_FLAG_WATER) != 0 {
                    0.5
                } else {
                    1.0
                }
            }
            _ => 1.0,
        }
    } else {
        1.0
    };

    let norm_mult = stat_mult * burn_mult * screen_mult * weather_mult;
    // Gen 2 crit: ignores boosts/burn/screens iff atk_boost <= def_boost.
    let crit_mult = if atk_b <= def_b { weather_mult } else { stat_mult * weather_mult };
    if (norm_mult - 1.0).abs() > 1e-4 || (crit_mult - 1.0).abs() > 1e-4 {
        let eff_mean_mult = (1.0 - out.p_crit) * norm_mult + out.p_crit * crit_mult;
        out.mean_dmg *= eff_mean_mult;
        out.min_norm *= norm_mult;
        out.max_norm *= norm_mult;
        out.max_crit = (out.max_crit * crit_mult).max(out.max_norm);
    }
    out
}

#[inline(always)]
pub(crate) fn fast_ko_prob(m: &CachedMoveDmg, hp: f32) -> f64 {
    if hp <= 0.0 {
        return 1.0;
    }
    if hp > m.max_crit {
        return 0.0;
    }
    let p_norm = if hp <= m.min_norm {
        1.0f32
    } else if hp >= m.max_norm {
        0.0f32
    } else {
        (m.max_norm - hp) / (m.max_norm - m.min_norm).max(1.0)
    };
    let min_crit = m.max_crit * 0.85;
    let p_c = if hp <= min_crit {
        1.0f32
    } else {
        ((m.max_crit - hp) / (m.max_crit - min_crit).max(1.0)).clamp(0.0, 1.0)
    };
    (m.p_hit * ((1.0 - m.p_crit) * p_norm + m.p_crit * p_c)).clamp(0.0, 1.0) as f64
}

/// Deterministic forced-switch / mid-turn Baton Pass resolver for the 1-ply prior sweep and `0r` leaves.
#[inline]
pub(crate) fn resolve_compact_forced_switches(
    cb: &mut CompactBattle,
    table: &MatchTable,
    weights: &EvalWeights,
) {
    for _ in 0..4usize {
        if cb.outcome != 0
            || (cb.sides[0].request != 2 && cb.sides[1].request != 2)
            || compact_turn_limit_outcome(cb, table).is_some()
        {
            break;
        }
        let mut picks = [7u8; 2];
        for s in 0..2usize {
            if cb.sides[s].request != 2 {
                continue;
            }
            let mut cs = [0u8; 7];
            let n = cb.legal_actions(table, s, &mut cs);
            if n == 0 {
                continue;
            }
            if n == 1 {
                picks[s] = cs[0];
                continue;
            }
            let def_side = 1 - s;
            let def_slot = cb.sides[def_side].active_idx as usize;
            let foe_alive = (cb.sides[def_side].alive_mask & (1 << def_slot)) != 0
                && cb.mons[def_side * 3 + def_slot].hp() > 0;
            let att_slot = cb.sides[s].active_idx as usize;
            let att_idx = s * 3 + att_slot;
            let passing_alive = att_slot < 3
                && cb.mons[att_idx].hp() > 0
                && foe_alive
                && (cb.mons[att_idx].boosts[0] > 0
                    || cb.mons[att_idx].boosts[1] > 0
                    || cb.mons[att_idx].boosts[2] > 0
                    || cb.mons[att_idx].boosts[3] > 0
                    || cb.mons[att_idx].boosts[4] > 0
                    || cb.mons[att_idx].boosts[6] > 0
                    || (cb.mons[att_idx].vol_flags & vol_bit::SUBSTITUTE) != 0);
            if passing_alive {
                if let Some(sw) = crate::relay::best_midturn_bp_switch(cb, table, weights, s, &cs[..n])
                {
                    picks[s] = sw;
                    continue;
                }
            }
            let mut best_sw = cs[0];
            let mut best_sc = f64::NEG_INFINITY;
            for &c in &cs[..n] {
                if (4..7).contains(&c) {
                    let sl = (c - 4) as usize;
                    let sc = if foe_alive {
                        cb.best_hit_fraction(table, s, sl, def_side, def_slot).min(1.5)
                            - cb.best_hit_fraction(table, def_side, def_slot, s, sl).min(1.5)
                    } else {
                        (cb.mons[s * 3 + sl].hp() as f64)
                            / (table.mons[s * 3 + sl].maxhp.max(1) as f64)
                    };
                    if sc > best_sc {
                        best_sc = sc;
                        best_sw = c;
                    }
                }
            }
            picks[s] = best_sw;
        }
        crate::mcts::apply_compact_actions_with_bp_target(cb, table, picks);
    }
}
