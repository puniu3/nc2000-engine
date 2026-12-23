//! Production Interior Policy Prior (`depth >= 1`) natively on `64 B` [`BattleState`].
//!
//! Architecture: Distilled 196-rule mechanical Gen-2 base (`R5_pure`, 0 hidden layers),
//! scaled by entropy-matched inverse temperature `POLICY_INV_TEMP = 0.60` for PUCT.
//!
//! Invariants:
//! - 100% species-ID-free, zero heap allocations, WASM32-safe pure `f32`.
//! - Exact `0-ULP` side-swap symmetry (`swap_battle_sides`).
//! - Gated by `crate::mask::interior_noop_mask` (`B1`).

use gen2_castle_engine::dex_data::{
    type_is_physical, ItemKind, MoveEffect, CASTLE_ACC_LUT, ITEM_TABLE, MF_ALWAYS_HIT,
    MF_DRAIN_HALF, MF_RECOIL_QTR, MF_SLEEP_USABLE, MOVE_NONE, MOVE_TABLE, TYPE_ELECTRIC,
    TYPE_FIRE, TYPE_FLYING, TYPE_GHOST, TYPE_GRASS, TYPE_GROUND, TYPE_NONE, TYPE_NORMAL,
    TYPE_POISON, TYPE_ROCK, TYPE_STEEL, TYPE_WATER,
};
use gen2_castle_engine::state::{stat_idx, vol_flag, Phase, Status, Weather};
use gen2_castle_engine::step::{castle_speed_x3360, exact_single_hit_bounds, type_effectiveness};
use gen2_castle_engine::{Action, BattleState, BattleStatic};

use crate::mask::interior_noop_mask;
use crate::nash::MAX_MAT;
use crate::physics::PhysicsWorldLut;

pub const POLICY_CTX_DIM: usize = 50;
pub const POLICY_ACT_DIM: usize = 44;

/// Entropy-matched inverse temperature for PUCT (`R5_pure`).
pub const POLICY_INV_TEMP: f32 = 0.60;
pub const POLICY_R5_DIM: usize = 196;

/// Distilled 196-rule mechanical Gen-2 interior policy weights (`R5_pure`).
pub static POLICY_R5_W: [f32; 196] = [
    0.242913, 0.895828, 0.795171, 0.860826, -0.407305, 0.124714, 0.494062, -0.035851, -0.692771,
    -0.018924, -2.517057, 0.870893, -0.004877, -0.699297, 0.082279, 0.260647, 0.342198, -0.998200,
    -0.019593, 0.036644, -0.342548, -0.557259, -0.138587, -0.927053, 0.460154, -0.585420,
    -1.474960, 0.000000, 4.111081, 0.010870, 3.639134, -0.560485, -1.266643, -0.913624, -0.981153,
    0.000000, 1.068017, -0.107026, 0.558991, 1.342746, -0.710266, 0.521380, 1.035293, 1.962808,
    1.191470, 1.319494, 0.408574, 0.185855, -0.381528, 0.891871, 0.024593, 1.499328, 0.227275,
    1.176235, 0.725760, 0.311867, 0.664591, 0.459163, 3.363574, 1.055804, -0.493254, 0.443167,
    0.019598, 0.006422, 1.196660, 0.778896, 0.301012, -0.150622, 2.321823, 0.595955, -0.195094,
    0.657598, 1.290486, 1.943436, -0.316630, -0.007517, 0.976419, -0.490681, 0.022272, 0.353352,
    0.257170, 0.140064, 1.156193, -0.276148, 2.077916, -0.670310, -0.712425, -1.201464, 0.124349,
    0.342889, 0.271193, 0.236373, 0.111312, -0.544401, -1.082815, 0.068944, -0.382451, -0.886228,
    0.048846, -0.921472, 2.697515, -1.587430, 0.104788, 0.006189, 0.083206, -0.374232, -0.286933,
    0.392909, 0.469272, 1.407595, 0.698120, -1.304248, -0.349124, -0.031853, 0.919136, 0.798037,
    0.879470, 0.062555, -0.101429, 0.197577, 0.847261, 0.264791, -0.268628, 0.941907, -0.212111,
    0.579886, 0.289659, -0.016104, 0.010590, -0.030359, -0.524931, 0.352611, 0.216198, -0.014701,
    0.008997, 0.226300, 1.006319, 0.119155, 1.554690, 0.034759, 0.218961, -0.480455, -1.023525,
    0.082517, 0.215819, -0.807911, 0.588558, -0.123989, -1.182859, -0.260555, 0.816345, 0.036884,
    0.066635, 0.319688, -0.535746, 0.263377, 0.110438, -0.374177, 0.204673, 0.258034, -0.054497,
    -0.104831, -0.028935, -0.064297, 0.341033, 0.322903, -0.141968, -0.171411, -0.806696,
    -1.794846, 1.063063, 1.583381, 1.449141, -0.075951, -1.491982, -0.154862, 0.061636, -0.573782,
    -0.858594, -0.434796, -0.091459, 3.758747, 0.531955, 1.969001, -0.186880, 0.935143, 0.952939,
    0.033936, 0.877761, 2.087991, -0.169013, -0.341818, 0.972656, -0.887716, 0.887717, 0.540513,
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

const CASTLE_ACC_STAGE_MULT: [f32; 13] = [
    0.33, 0.36, 0.43, 0.50, 0.60, 0.75, 1.0, 1.33, 1.66, 2.0, 2.33, 2.66, 3.0,
];

mod mtrait {
    pub const BOOM: u32 = 1 << 0;
    pub const REC: u32 = 1 << 1;
    pub const SUN_BEN: u32 = 1 << 2;
    pub const RAIN_BEN: u32 = 1 << 3;
    pub const SLP_MV: u32 = 1 << 4;
    pub const SLPTALK: u32 = 1 << 5;
    pub const SETUP: u32 = 1 << 6;
    pub const ML: u32 = 1 << 7;
    pub const PS: u32 = 1 << 8;
    pub const REV: u32 = 1 << 9;
    pub const PHAZE: u32 = 1 << 10;
    pub const HAZE: u32 = 1 << 11;
    pub const BP: u32 = 1 << 12;
    pub const DBOND: u32 = 1 << 13;
    pub const HB: u32 = 1 << 14;
    pub const SPIN: u32 = 1 << 15;
}

#[inline(always)]
fn mon_normal_resist_feat(info: &BattleStatic, side: usize, slot: usize) -> f32 {
    let sp = info.mon(side, slot).species_data();
    let (m, imm) = type_effectiveness(TYPE_NORMAL, sp.type1, sp.type2, false);
    if imm {
        1.0
    } else if m < 0 {
        0.5
    } else {
        0.0
    }
}

#[inline(always)]
fn is_sandstorm_immune(info: &BattleStatic, side: usize, slot: usize) -> bool {
    let sp = info.mon(side, slot).species_data();
    matches!(sp.type1, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
        || matches!(sp.type2, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
}

#[inline(always)]
fn expected_sleep_turns(st: &BattleState, side: usize, slot: usize) -> f32 {
    let m = st.mons[side][slot];
    if m.status() != Status::Slp {
        return 0.0;
    }
    let c = m.sleep_turns();
    if c <= 1 {
        0.0
    } else {
        (c - 1) as f32
    }
}

#[inline(always)]
fn entry_hp(st: &BattleState, info: &BattleStatic, side: usize, slot: usize) -> u16 {
    let hp = st.mons[side][slot].hp();
    if hp == 0 {
        return 0;
    }
    if slot != st.active_idx(side) && st.has_spikes(side) {
        let sp = info.mon(side, slot).species_data();
        if sp.type1 != TYPE_FLYING && sp.type2 != TYPE_FLYING {
            let max_hp = info.mon(side, slot).max_hp().max(1);
            let spike_dmg = (max_hp / 8).max(1);
            return hp.saturating_sub(spike_dmg);
        }
    }
    hp
}

#[inline(always)]
fn fast_ko_prob_frac(
    min_nc: f32,
    max_nc: f32,
    max_cr: f32,
    p_hit: f32,
    p_crit: f32,
    hp_frac: f32,
) -> f32 {
    if hp_frac <= 0.0 {
        return 1.0;
    }
    if hp_frac > max_cr {
        return 0.0;
    }
    let p_norm = if hp_frac <= min_nc {
        1.0f32
    } else if hp_frac >= max_nc {
        0.0f32
    } else {
        (max_nc - hp_frac) / (max_nc - min_nc).max(1e-5)
    };
    let min_cr = max_cr * 0.85;
    let p_c = if hp_frac <= min_cr {
        1.0f32
    } else {
        ((max_cr - hp_frac) / (max_cr - min_cr).max(1e-5)).clamp(0.0, 1.0)
    };
    (p_hit * ((1.0 - p_crit) * p_norm + p_crit * p_c)).clamp(0.0, 1.0)
}

#[derive(Clone, Copy)]
struct RichMonMeta {
    item_kind: ItemKind,
    hp_f: f32,
    inv_maxhp: f32,
    hp_frac: f32,
    alive: bool,
    status: Status,
    att_burned: bool,
    att_lut_ok: bool,
    def_lut_ok: bool,
    def_has_sub: bool,
    has_boosts: bool,
}

struct RichScratch {
    weather: Weather,
    weather_active: bool,
    active_slot: [usize; 2],
    alive_cnt: [u8; 2],
    team_has_asleep: [bool; 2],
    team_statused: [bool; 2],
    ref_turns: [u8; 2],
    ls_turns: [u8; 2],
    meta: [[RichMonMeta; 3]; 2],
    speeds: [[u32; 3]; 2],
    speed_ok: [[bool; 3]; 2],
    pair_dmg: [[[(f32, f32); 3]; 3]; 2],
    pair_ok: [[[bool; 3]; 3]; 2],
    act_move_dmg: [[[(f32, f32, f32); 4]; 3]; 2],
    act_move_mask: [[u8; 3]; 2],
    traits: [u32; 6],
    rpp: [f32; 6],
    traits_ok: u8,
}

impl RichScratch {
    #[inline]
    fn new(st: &BattleState, info: &BattleStatic, phys_lut: Option<&PhysicsWorldLut>) -> Self {
        let weather = if st.weather_turns() > 0 {
            st.weather()
        } else {
            Weather::None
        };
        let weather_active = matches!(weather, Weather::Rain | Weather::Sun);
        let active_slot = [st.active_idx(0), st.active_idx(1)];
        let alive_cnt = [st.alive_count(0), st.alive_count(1)];
        let ref_turns = [st.reflect_turns(0), st.reflect_turns(1)];
        let ls_turns = [st.lightscreen_turns(0), st.lightscreen_turns(1)];
        let mut team_has_asleep = [false; 2];
        let mut team_statused = [false; 2];
        let mut meta = [[RichMonMeta {
            item_kind: ItemKind::None,
            hp_f: 0.0,
            inv_maxhp: 1.0,
            hp_frac: 0.0,
            alive: false,
            status: Status::Fnt,
            att_burned: false,
            att_lut_ok: false,
            def_lut_ok: false,
            def_has_sub: false,
            has_boosts: false,
        }; 3]; 2];

        for s in 0..2usize {
            let act_sl = active_slot[s];
            let s_has_boosts = (st.boosts_tc[s] & 0x0FFF_FFFF)
                != (gen2_castle_engine::state::NEUTRAL_BOOSTS_TC & 0x0FFF_FFFF);
            let s_focus = st.has_vol(s, vol_flag::FOCUS_ENERGY);
            let s_dcurl = st.has_vol(s, vol_flag::DEFENSE_CURL);
            let s_foresight = st.has_foresight(s);
            let s_min = st.has_vol(s, vol_flag::MINIMIZE);
            for sl in 0..3usize {
                let md = st.mons[s][sl];
                let alive = md.is_alive();
                let st_k = md.status();
                let max_hp = phys_lut.map_or_else(
                    || info.mon(s, sl).max_hp().max(1) as f32,
                    |l| l.max_hp_f[s][sl] as f32,
                );
                let inv_maxhp = 1.0 / max_hp;
                let hp_f = md.hp() as f32;
                let hp_frac = (hp_f * inv_maxhp).clamp(0.0, 1.0);
                let cur_item = st.mon_item(info, s, sl);
                let item_kind = ITEM_TABLE[cur_item as usize].kind;
                if alive && st_k != Status::None {
                    team_statused[s] = true;
                    if st_k == Status::Slp {
                        team_has_asleep[s] = true;
                    }
                }
                let is_active = sl == act_sl;
                let att_item_ok = phys_lut.is_some_and(|l| {
                    l.orig_item[s][sl] == cur_item
                        || (!l.orig_item_affects_att[s][sl]
                            && !crate::physics::item_affects_phys_att(cur_item))
                });
                let def_item_ok = phys_lut.is_some_and(|l| {
                    l.orig_item[s][sl] == cur_item
                        || (!l.orig_item_affects_def[s][sl]
                            && !crate::physics::item_affects_phys_def(cur_item))
                });
                let att_lut_ok = att_item_ok && (!is_active || (!s_focus && !s_dcurl));
                let def_lut_ok = def_item_ok && (!is_active || (!s_foresight && !s_min));
                meta[s][sl] = RichMonMeta {
                    item_kind,
                    hp_f,
                    inv_maxhp,
                    hp_frac,
                    alive,
                    status: st_k,
                    att_burned: st_k == Status::Brn,
                    att_lut_ok,
                    def_lut_ok,
                    def_has_sub: is_active && st.sub_hp[s] > 0,
                    has_boosts: is_active && s_has_boosts,
                };
            }
        }

        Self {
            weather,
            weather_active,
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
    fn speed(&mut self, st: &BattleState, info: &BattleStatic, side: usize, slot: usize) -> u32 {
        if !self.speed_ok[side][slot] {
            let is_active = slot == self.active_slot[side];
            let boost = if is_active {
                st.boost(side, stat_idx::SPE)
            } else {
                0
            };
            let par = self.meta[side][slot].status == Status::Par;
            self.speeds[side][slot] =
                castle_speed_x3360(info.mon(side, slot).stat(stat_idx::SPE), boost, par);
            self.speed_ok[side][slot] = true;
        }
        self.speeds[side][slot]
    }

    #[inline(always)]
    fn mon_traits(&mut self, st: &BattleState, info: &BattleStatic, side: usize, slot: usize) -> (u32, f32) {
        let idx = side * 3 + slot;
        if (self.traits_ok & (1u8 << idx)) == 0 {
            let spec = info.mon(side, slot);
            let mon = st.mons[side][slot];
            let is_ghost = spec.has_type(TYPE_GHOST);
            let mut tr = 0u32;
            let mut rpp = 0.0f32;
            for mi in 0..4usize {
                let mid = spec.moves[mi];
                let pp = mon.pp[mi];
                if mid == MOVE_NONE || pp == 0 {
                    continue;
                }
                let md = &MOVE_TABLE[mid as usize];
                match md.effect {
                    MoveEffect::HalfHeal | MoveEffect::WeatherHeal => {
                        rpp += pp as f32;
                        tr |= mtrait::REC;
                    }
                    MoveEffect::Rest => {
                        rpp += 2.0 * (pp as f32);
                        tr |= mtrait::REC;
                    }
                    MoveEffect::SelfDestruct => tr |= mtrait::BOOM,
                    MoveEffect::SleepTalk | MoveEffect::Snore => tr |= mtrait::SLPTALK,
                    MoveEffect::MeanLook => tr |= mtrait::ML,
                    MoveEffect::PerishSong => tr |= mtrait::PS,
                    MoveEffect::ReversalFlail => tr |= mtrait::REV,
                    MoveEffect::Phaze => tr |= mtrait::PHAZE,
                    MoveEffect::Haze => tr |= mtrait::HAZE,
                    MoveEffect::BatonPass => tr |= mtrait::BP,
                    MoveEffect::DestinyBond => tr |= mtrait::DBOND,
                    MoveEffect::HealBell => tr |= mtrait::HB,
                    MoveEffect::RapidSpin => tr |= mtrait::SPIN,
                    MoveEffect::BellyDrum => tr |= mtrait::SETUP,
                    MoveEffect::Curse if !is_ghost => tr |= mtrait::SETUP,
                    MoveEffect::BoostSelf => {
                        let st_i = (md.effect_param & 7) as usize;
                        let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
                        if st_i < 5 && delta > 0 {
                            tr |= mtrait::SETUP;
                        }
                    }
                    MoveEffect::StatusMove if md.effect_param == Status::Slp as u8 => {
                        tr |= mtrait::SLP_MV;
                    }
                    _ => {}
                }
                if md.effect == MoveEffect::WeatherHeal
                    || (md.category != 0 && spec.move_type(md) == TYPE_FIRE)
                {
                    tr |= mtrait::SUN_BEN;
                }
                if (md.category != 0 && spec.move_type(md) == TYPE_WATER)
                    || md.effect == MoveEffect::Thunder
                {
                    tr |= mtrait::RAIN_BEN;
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
        st: &BattleState,
        info: &BattleStatic,
        phys_lut: Option<&PhysicsWorldLut>,
        att_side: usize,
        att_slot: usize,
        def_side: usize,
        def_slot: usize,
        m_slot: usize,
    ) -> (f32, f32, f32) {
        let spec = info.mon(att_side, att_slot);
        let mid = spec.moves[m_slot];
        if mid == MOVE_NONE {
            return (0.0, 0.0, 1.0);
        }
        let md = &MOVE_TABLE[mid as usize];
        let base_acc = if (md.flags & MF_ALWAYS_HIT) != 0 || md.acc_idx == 0 {
            1.0f32
        } else {
            let t = CASTLE_ACC_LUT[(md.acc_idx as usize - 1).min(9)][6][6];
            if t >= 255 {
                1.0f32
            } else {
                (t as f32) * (1.0 / 256.0)
            }
        };
        if md.category == 0 {
            return (0.0, 0.0, base_acc);
        }
        let dm = &self.meta[def_side][def_slot];
        if !dm.alive {
            return (0.0, 0.0, 1.0);
        }
        let am = &self.meta[att_side][att_slot];

        // Drain moves (incl. Dream Eater) fail against Substitute.
        if (md.flags & MF_DRAIN_HALF) != 0 && dm.def_has_sub {
            return (0.0, 0.0, base_acc);
        }
        if md.effect == MoveEffect::DreamEater && dm.status != Status::Slp {
            return (0.0, 0.0, base_acc);
        }
        if md.effect == MoveEffect::Snore && am.status != Status::Slp {
            return (0.0, 0.0, base_acc);
        }
        if matches!(md.effect, MoveEffect::Counter | MoveEffect::MirrorCoat) {
            return (0.0, 0.0, base_acc);
        }

        // Fast path via PhysicsWorldLut when un-transformed / standard items.
        if let Some(lut) = phys_lut {
            if am.att_lut_ok && dm.def_lut_ok {
                let ent = &lut.move_entries[att_side][att_slot][def_slot][m_slot];
                if ent.valid && !ent.is_super_fang {
                    let mut p_hit = ent.acc as f32;
                    let mut min_nc = ent.nc_fracs[0] as f32;
                    let mut max_nc = ent.nc_fracs[2] as f32;
                    let mut max_cr = ent.cr_fracs[1] as f32;
                    let mut mean_frac = ent.eff_exp as f32;
                    let p_crit = ent.crit_p as f32;

                    let att_active = att_slot == self.active_slot[att_side];
                    let def_active = def_slot == self.active_slot[def_side];
                    let acc_b = if att_active { st.boost(att_side, stat_idx::ACC) } else { 0 };
                    let eva_b = if def_active { st.boost(def_side, stat_idx::EVA) } else { 0 };
                    if (md.flags & MF_ALWAYS_HIT) == 0 && (acc_b != 0 || eva_b != 0) {
                        let ratio = CASTLE_ACC_STAGE_MULT[(acc_b + 6).clamp(0, 12) as usize]
                            / CASTLE_ACC_STAGE_MULT[(eva_b + 6).clamp(0, 12) as usize];
                        let old_h = p_hit.max(1e-4);
                        let new_h = (p_hit * ratio).clamp(0.05, 1.0);
                        mean_frac *= new_h / old_h;
                        p_hit = new_h;
                    }
                    if md.effect == MoveEffect::Thunder && self.weather_active {
                        let old_h = p_hit.max(1e-4);
                        let new_h = if self.weather == Weather::Rain { 1.0 } else { 0.5 };
                        mean_frac *= new_h / old_h;
                        p_hit = new_h;
                    }

                    let fixed = matches!(
                        md.effect,
                        MoveEffect::FixedDmg | MoveEffect::LevelDmg | MoveEffect::Psywave
                    );
                    if !fixed {
                        let mt = spec.move_type(md);
                        let is_phys = type_is_physical(mt);
                        let (atk_b, def_b) = if is_phys {
                            (
                                if att_active { st.boost(att_side, stat_idx::ATK) } else { 0 },
                                if def_active { st.boost(def_side, stat_idx::DEF) } else { 0 },
                            )
                        } else {
                            (
                                if att_active { st.boost(att_side, stat_idx::SPA) } else { 0 },
                                if def_active { st.boost(def_side, stat_idx::SPD) } else { 0 },
                            )
                        };
                        let mut mult_nc = 1.0f32;
                        let mut mult_cr = 1.0f32;
                        if atk_b != 0 || def_b != 0 {
                            let amul = CASTLE_STAGE_MULT[(atk_b + 6).clamp(0, 12) as usize];
                            let dmul = CASTLE_STAGE_MULT[(def_b + 6).clamp(0, 12) as usize];
                            mult_nc *= amul / dmul;
                            if atk_b > def_b {
                                mult_cr *= amul / dmul;
                            }
                        }
                        if is_phys && am.att_burned {
                            mult_nc *= 0.5;
                            if atk_b > def_b {
                                mult_cr *= 0.5;
                            }
                        }
                        if is_phys && self.ref_turns[def_side] > 0 {
                            mult_nc *= 0.5;
                            if atk_b > def_b {
                                mult_cr *= 0.5;
                            }
                        } else if !is_phys && self.ls_turns[def_side] > 0 {
                            mult_nc *= 0.5;
                            if atk_b > def_b {
                                mult_cr *= 0.5;
                            }
                        }
                        if self.weather_active {
                            let wmult = match (self.weather, mt) {
                                (Weather::Rain, TYPE_WATER) | (Weather::Sun, TYPE_FIRE) => 1.5,
                                (Weather::Rain, TYPE_FIRE) | (Weather::Sun, TYPE_WATER) => 0.5,
                                _ => 1.0,
                            };
                            mult_nc *= wmult;
                            mult_cr *= wmult;
                        }
                        if (mult_nc - 1.0).abs() > 1e-6 || (mult_cr - 1.0).abs() > 1e-6 {
                            min_nc *= mult_nc;
                            max_nc *= mult_nc;
                            max_cr *= mult_cr;
                            let exp_nc = 0.5 * (min_nc + max_nc);
                            let exp_cr = 0.925 * max_cr;
                            mean_frac = p_hit * ((1.0 - p_crit) * exp_nc + p_crit * exp_cr);
                        }
                    }

                    let p_ko = fast_ko_prob_frac(min_nc, max_nc, max_cr, p_hit, p_crit, dm.hp_frac);
                    return (mean_frac.clamp(0.0, 2.0), p_ko, p_hit);
                }
            }
        }

        // Exact fallback (also handles Super Fang, dynamic HP moves, Thief item swaps, Foresight).
        if md.effect == MoveEffect::SuperFang {
            let def_sp = info.mon(def_side, def_slot).species_data();
            let def_fs = def_slot == self.active_slot[def_side] && st.has_foresight(def_side);
            let (_, imm) = type_effectiveness(TYPE_NORMAL, def_sp.type1, def_sp.type2, def_fs);
            if imm {
                return (0.0, 0.0, 0.0);
            }
            let dmg_f = ((dm.hp_f * 0.5).floor().max(1.0)) * dm.inv_maxhp;
            let p_ko = if dm.hp_f <= 1.0 { base_acc } else { 0.0 };
            return ((dmg_f * base_acc).clamp(0.0, 2.0), p_ko, base_acc);
        }

        let mut tmp = *st;
        tmp.set_active_idx(att_side, att_slot);
        tmp.set_active_idx(def_side, def_slot);
        if att_slot != self.active_slot[att_side] {
            tmp.boosts_tc[att_side] = gen2_castle_engine::state::NEUTRAL_BOOSTS_TC;
            tmp.active_vol[att_side] = 4u32 << 13;
        }
        if def_slot != self.active_slot[def_side] {
            tmp.boosts_tc[def_side] = gen2_castle_engine::state::NEUTRAL_BOOSTS_TC;
            tmp.active_vol[def_side] = 4u32 << 13;
            tmp.set_foresight(def_side, false);
        }
        if let Some((min_nc, max_nc, max_cr)) =
            exact_single_hit_bounds(&tmp, info, att_side, mid, false, None)
        {
            let min_f = min_nc as f32 * dm.inv_maxhp;
            let max_f = max_nc as f32 * dm.inv_maxhp;
            let cr_f = max_cr as f32 * dm.inv_maxhp;
            let p_crit = 17.0f32 / 256.0;
            let mean = base_acc * ((1.0 - p_crit) * 0.5 * (min_f + max_f) + p_crit * 0.925 * cr_f);
            let p_ko = fast_ko_prob_frac(min_f, max_f, cr_f, base_acc, p_crit, dm.hp_frac);
            (mean.clamp(0.0, 2.0), p_ko, base_acc)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn active_move_dmg(
        &mut self,
        st: &BattleState,
        info: &BattleStatic,
        phys_lut: Option<&PhysicsWorldLut>,
        att_side: usize,
        def_side: usize,
        def_slot: usize,
        m_slot: usize,
    ) -> (f32, f32, f32) {
        let bit = 1u8 << m_slot;
        if (self.act_move_mask[att_side][def_slot] & bit) == 0 {
            let att_slot = self.active_slot[att_side];
            let res = self.compute_move_dmg(
                st, info, phys_lut, att_side, att_slot, def_side, def_slot, m_slot,
            );
            self.act_move_dmg[att_side][def_slot][m_slot] = res;
            self.act_move_mask[att_side][def_slot] |= bit;
        }
        self.act_move_dmg[att_side][def_slot][m_slot]
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pair(
        &mut self,
        st: &BattleState,
        info: &BattleStatic,
        phys_lut: Option<&PhysicsWorldLut>,
        att_side: usize,
        att_slot: usize,
        def_side: usize,
        def_slot: usize,
    ) -> (f32, f32) {
        if !self.pair_ok[att_side][att_slot][def_slot] {
            let dm = &self.meta[def_side][def_slot];
            let res = if !dm.alive {
                (0.0, 0.0)
            } else {
                let spec = info.mon(att_side, att_slot);
                let mon = st.mons[att_side][att_slot];
                let is_active_att = att_slot == self.active_slot[att_side];
                let mut best_d = 0.0f32;
                let mut best_ko = 0.0f32;
                for m in 0..4usize {
                    let mid = spec.moves[m];
                    if mid == MOVE_NONE || mon.pp[m] == 0 {
                        continue;
                    }
                    let md = &MOVE_TABLE[mid as usize];
                    if md.category == 0 || md.effect == MoveEffect::SelfDestruct {
                        continue;
                    }
                    let (d, ko, _) = if is_active_att {
                        self.active_move_dmg(st, info, phys_lut, att_side, def_side, def_slot, m)
                    } else {
                        self.compute_move_dmg(
                            st, info, phys_lut, att_side, att_slot, def_side, def_slot, m,
                        )
                    };
                    let eff_d = if md.effect == MoveEffect::HyperBeam && ko < 0.85 {
                        d * 0.55
                    } else {
                        d
                    };
                    if eff_d > best_d {
                        best_d = eff_d;
                    }
                    if ko > best_ko {
                        best_ko = ko;
                    }
                }
                (best_d, best_ko)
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
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    scratch: &mut RichScratch,
    side: usize,
    acts: &[Action],
    n_acts: usize,
    noop_mask: u8,
) -> ([f32; POLICY_CTX_DIM], [[f32; POLICY_ACT_DIM]; MAX_MAT]) {
    let mut ctx = [0.0f32; POLICY_CTX_DIM];
    let mut af = [[0.0f32; POLICY_ACT_DIM]; MAX_MAT];

    let own = side & 1;
    let opp = own ^ 1;
    let a_slot = scratch.active_slot[own];
    let d_slot = scratch.active_slot[opp];
    let my_meta = scratch.meta[own][a_slot];
    let foe_meta = scratch.meta[opp][d_slot];
    let my_alive_u = scratch.alive_cnt[own];
    let opp_alive_u = scratch.alive_cnt[opp];
    let me_alive = my_meta.alive;
    let foe_alive = foe_meta.alive;
    let phase = st.phase();
    let is_forced_sw = phase != Phase::Normal;
    let is_bp_sw = matches!(
        (own, phase),
        (0, Phase::BatonPassP1) | (1, Phase::BatonPassP2)
    );

    let my_hp_f = if me_alive { my_meta.hp_frac } else { 0.0 };
    let foe_hp_f = if foe_alive { foe_meta.hp_frac } else { 0.0 };
    let my_st = my_meta.status;
    let foe_st = foe_meta.status;

    let my_spd = scratch.speed(st, info, own, a_slot);
    let foe_spd = scratch.speed(st, info, opp, d_slot);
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
        let mb = st.boost(own, k) as i32;
        if mb > 0 { my_pos_i += mb; } else { my_neg_i -= mb; }
        let fb = st.boost(opp, k) as i32;
        if fb > 0 { foe_pos_i += fb; } else { foe_neg_i -= fb; }
    }
    let my_pos_b = my_pos_i as f32 * 0.25;
    let foe_pos_b = foe_pos_i as f32 * 0.25;
    let my_neg_b = my_neg_i as f32 * 0.25;
    let foe_neg_b = foe_neg_i as f32 * 0.25;

    let (my_best_d, my_best_ko) = if me_alive && foe_alive {
        scratch.pair(st, info, phys_lut, own, a_slot, opp, d_slot)
    } else {
        (0.0, 0.0)
    };
    let (foe_best_d, foe_best_ko) = if me_alive && foe_alive {
        scratch.pair(st, info, phys_lut, opp, d_slot, own, a_slot)
    } else {
        (0.0, 0.0)
    };
    let inv_foe_hp_f = if foe_hp_f > 0.01 { 1.0 / foe_hp_f } else { 0.0 };
    let my_best_hp = if foe_hp_f > 0.01 { (my_best_d * inv_foe_hp_f).min(1.5) } else { 0.0 };
    let foe_best_hp = if my_hp_f > 0.01 { (foe_best_d / my_hp_f).min(1.5) } else { 0.0 };

    let perish_urg = |p: u8| -> f32 {
        match p {
            1 => 1.0,
            2 => 0.5,
            3 => 0.25,
            _ => 0.0,
        }
    };
    let passing_alive = is_bp_sw && me_alive && (my_pos_b > 0.0 || st.sub_hp[own] > 0);

    let me_tr = if me_alive { scratch.mon_traits(st, info, own, a_slot).0 } else { 0 };
    let foe_tr = if foe_alive { scratch.mon_traits(st, info, opp, d_slot).0 } else { 0 };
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

    let my_sleep_open = !scratch.team_has_asleep[own];
    let foe_has_sleep_live = foe_has_slp_mv
        && my_sleep_open
        && me_alive
        && my_st == Status::None
        && st.sub_hp[own] == 0
        && st.safeguard_turns(own) == 0;

    let my_team_statused = scratch.team_statused[own];
    let me_item = my_meta.item_kind;
    let foe_trapped_ml = foe_alive && st.has_vol(opp, vol_flag::TRAPPED);
    let me_trapped = st.has_vol(own, vol_flag::TRAPPED);
    let me_perish = st.perish_turns(own) > 0;
    let foe_perish = foe_alive && st.perish_turns(opp) > 0;
    let my_spikes = st.has_spikes(own);
    let opp_spikes = st.has_spikes(opp);

    ctx[0] = my_hp_f;
    ctx[1] = foe_hp_f;
    ctx[2] = (expected_sleep_turns(st, own, a_slot) * 0.25).clamp(0.0, 1.0);
    ctx[3] = if my_st == Status::Par { 1.0 } else { 0.0 };
    ctx[4] = if my_st == Status::Brn { 1.0 } else { 0.0 };
    ctx[5] = if matches!(my_st, Status::Psn | Status::Tox) { 1.0 } else { 0.0 };
    ctx[6] = if my_st == Status::Frz { 1.0 } else { 0.0 };
    ctx[7] = (expected_sleep_turns(st, opp, d_slot) * 0.25).clamp(0.0, 1.0);
    ctx[10] = ((st.sub_hp[own] as f32 * my_meta.inv_maxhp) * 4.0).clamp(0.0, 1.0);
    ctx[11] = ((st.sub_hp[opp] as f32 * foe_meta.inv_maxhp) * 4.0).clamp(0.0, 1.0);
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
    ctx[22] = perish_urg(st.perish_turns(own));
    ctx[23] = if foe_alive { perish_urg(st.perish_turns(opp)) } else { 0.0 };
    ctx[24] = if me_trapped { 1.0 } else { 0.0 };
    ctx[26] = if foe_trapped_ml { 1.0 } else { 0.0 };
    ctx[27] = (st.stall_counter(own).min(3) as f32) * (1.0 / 3.0);
    ctx[29] = if foe_alive && st.has_vol(opp, vol_flag::DESTINY_BOND) { 1.0 } else { 0.0 };
    ctx[30] = if opp_spikes { 1.0 } else { 0.0 };
    ctx[32] = if passing_alive { 1.5 } else if is_forced_sw { 1.0 } else { 0.0 };
    ctx[33] = if my_team_statused { 1.0 } else { 0.0 };
    ctx[34] = if matches!(me_item, ItemKind::MintBerry | ItemKind::MiracleBerry) { 1.0 } else { 0.0 };
    ctx[35] = if me_item == ItemKind::Leftovers {
        1.0
    } else if matches!(me_item, ItemKind::GoldBerry | ItemKind::BerryJuice | ItemKind::Berry) {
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
    ctx[43] = if opp_alive_u > 1 && !foe_trapped_ml { 1.0 } else { 0.0 };
    ctx[44] = if foe_has_sleep_live { 1.0 } else { 0.0 };
    ctx[45] = my_best_d.min(1.5);
    ctx[46] = foe_best_d.min(1.5);
    ctx[47] = foe_neg_b.min(1.5);
    ctx[48] = if me_has_rec { 1.0 } else { 0.0 };
    ctx[49] = if me_has_boom { 1.0 } else { 0.0 };

    let sleep_open = !scratch.team_has_asleep[opp];
    let my_spec = info.mon(own, a_slot);
    let foe_spec = info.mon(opp, d_slot);
    let me_is_ghost = my_spec.has_type(TYPE_GHOST);
    let foe_status_open =
        foe_alive && foe_st == Status::None && st.sub_hp[opp] == 0 && st.safeguard_turns(opp) == 0;

    let mut max_legal_move_d = 0.0f32;
    let mut move_dmgs = [(0.0f32, 0.0f32, 0.0f32); MAX_MAT];
    let mut best_sw_def_v = f32::INFINITY;
    let mut best_sw_off_v = -1.0f32;
    let mut best_sw_hp_v = -1.0f32;
    let mut sw_cache = [(0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32); MAX_MAT];

    let lim = n_acts.min(MAX_MAT);
    for i in 0..lim {
        let act = acts[i];
        if act.0 < 4 {
            let m_slot = act.0 as usize;
            let mid = my_spec.moves[m_slot];
            if mid != MOVE_NONE && me_alive && foe_alive {
                let (d, ko, acc) =
                    scratch.active_move_dmg(st, info, phys_lut, own, opp, d_slot, m_slot);
                move_dmgs[i] = (d, ko, acc);
                if MOVE_TABLE[mid as usize].effect != MoveEffect::SelfDestruct
                    && d > max_legal_move_d
                {
                    max_legal_move_d = d;
                }
            }
        } else if act.is_switch() {
            let t_slot = act.switch_target();
            let tm = scratch.meta[own][t_slot];
            let t_hp_f = tm.hp_frac;
            let (t2f_d, t2f_ko) = if foe_alive {
                scratch.pair(st, info, phys_lut, own, t_slot, opp, d_slot)
            } else {
                (0.0, 0.0)
            };
            let (f2t_d, f2t_ko) = if foe_alive {
                scratch.pair(st, info, phys_lut, opp, d_slot, own, t_slot)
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

    let inv_max_legal_move_d = if max_legal_move_d > 0.01 {
        1.0 / max_legal_move_d
    } else {
        0.0
    };
    let my_ref_active = st.reflect_turns(own) > 0;
    let my_ls_active = st.lightscreen_turns(own) > 0;
    let my_sg_active = st.safeguard_turns(own) > 0;
    let sun_active = scratch.weather == Weather::Sun;
    let rain_active = scratch.weather == Weather::Rain;
    let sand_active = scratch.weather == Weather::Sandstorm;
    let spin_useful = my_spikes || st.has_vol(own, vol_flag::LEECH_SEED);
    let sand_syn_ok = is_sandstorm_immune(info, own, a_slot)
        && foe_alive
        && !is_sandstorm_immune(info, opp, d_slot);
    let foe_sp = foe_spec.species_data();

    for i in 0..lim {
        if ((noop_mask >> i) & 1) != 0 {
            continue;
        }
        let act = acts[i];
        let row = &mut af[i];
        if act.0 < 4 {
            let m_slot = act.0 as usize;
            let mid = my_spec.moves[m_slot];
            if mid == MOVE_NONE {
                continue;
            }
            let md = &MOVE_TABLE[mid as usize];
            let (d_max, ko, acc) = move_dmgs[i];
            let d_hp = if foe_hp_f > 0.01 {
                (d_max * inv_foe_hp_f).min(1.5)
            } else {
                0.0
            };

            let primary_st_live = if md.effect == MoveEffect::StatusMove {
                let target_st = Status::from_u8(md.effect_param);
                match target_st {
                    Status::Tox | Status::Psn => {
                        foe_status_open
                            && !foe_spec.has_type(TYPE_POISON)
                            && !foe_spec.has_type(TYPE_STEEL)
                    }
                    Status::Par => {
                        let (_, imm) = type_effectiveness(
                            md.move_type,
                            foe_sp.type1,
                            foe_sp.type2,
                            st.has_foresight(opp),
                        );
                        foe_status_open
                            && ((md.flags & gen2_castle_engine::dex_data::MF_IGNORE_IMMUNITY) != 0
                                || !imm)
                    }
                    Status::Slp => false,
                    _ => foe_status_open,
                }
            } else {
                false
            };

            let vol_st_live = foe_alive
                && st.sub_hp[opp] == 0
                && ((md.effect == MoveEffect::ConfusionMove && st.safeguard_turns(opp) == 0)
                    || (md.effect == MoveEffect::LeechSeed
                        && !foe_spec.has_type(TYPE_GRASS)
                        && !st.has_vol(opp, vol_flag::LEECH_SEED))
                    || (md.effect == MoveEffect::Nightmare && foe_st == Status::Slp)
                    || (md.effect == MoveEffect::Curse
                        && me_is_ghost
                        && !st.has_vol(opp, vol_flag::CURSE)));

            let is_setup = (md.effect == MoveEffect::Curse && !me_is_ghost)
                || md.effect == MoveEffect::BellyDrum
                || (md.effect == MoveEffect::BoostSelf && {
                    let st_i = (md.effect_param & 7) as usize;
                    let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
                    st_i < 5 && delta > 0
                });
            let is_deb = md.effect == MoveEffect::BoostFoe
                && st.sub_hp[opp] == 0
                && {
                    let st_i = (md.effect_param & 7) as usize;
                    let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
                    st_i < 5 && delta < 0
                };

            row[0] = 0.0;
            row[1] = d_hp;
            row[2] = d_max.min(1.5);
            row[3] = ko;
            row[4] = (2.0 * d_hp).clamp(0.0, 1.0);
            row[5] = if md.effect != MoveEffect::SelfDestruct
                && max_legal_move_d > 0.01
                && d_max >= max_legal_move_d - 1e-6
            {
                1.0
            } else {
                0.0
            };
            row[6] = if max_legal_move_d > 0.01 && md.effect != MoveEffect::SelfDestruct {
                (d_max * inv_max_legal_move_d).clamp(0.0, 1.0)
            } else {
                0.0
            };
            row[7] = acc;
            row[8] = if md.priority > 0 { 1.0 } else if md.priority < 0 { -1.0 } else { 0.0 };
            row[9] = if md.effect == MoveEffect::SelfDestruct { 1.0 } else { 0.0 };
            row[10] = if md.effect == MoveEffect::Rest { 1.0 } else { 0.0 };
            row[11] = if matches!(md.effect, MoveEffect::HalfHeal | MoveEffect::WeatherHeal) {
                1.0
            } else {
                0.0
            };
            row[12] = if is_setup { 1.0 } else { 0.0 };
            row[13] = if md.effect == MoveEffect::Substitute { 1.0 } else { 0.0 };
            row[14] = if md.effect == MoveEffect::StatusMove
                && md.effect_param == Status::Slp as u8
                && sleep_open
                && foe_status_open
            {
                1.0
            } else {
                0.0
            };
            row[15] = if primary_st_live || vol_st_live || md.effect == MoveEffect::Swagger {
                1.0
            } else {
                0.0
            };
            row[16] = if md.effect == MoveEffect::Phaze { 1.0 } else { 0.0 };
            row[17] = if md.effect == MoveEffect::Haze { 1.0 } else { 0.0 };
            row[18] = if md.effect == MoveEffect::BatonPass { 1.0 } else { 0.0 };
            row[19] = if md.effect == MoveEffect::Spikes { 1.0 } else { 0.0 };
            row[20] = if md.effect == MoveEffect::Protect { 1.0 } else { 0.0 };
            row[21] = if md.effect == MoveEffect::Endure { 1.0 } else { 0.0 };
            row[22] = if md.effect == MoveEffect::MeanLook { 1.0 } else { 0.0 };
            row[23] = if md.effect == MoveEffect::PerishSong { 1.0 } else { 0.0 };
            row[24] = if md.effect == MoveEffect::DestinyBond { 1.0 } else { 0.0 };
            row[25] = if (md.flags & MF_SLEEP_USABLE) != 0 { 1.0 } else { 0.0 };
            row[26] = if matches!(md.effect, MoveEffect::Counter | MoveEffect::MirrorCoat) {
                1.0
            } else {
                0.0
            };
            row[27] = if matches!(
                md.effect,
                MoveEffect::Pursuit | MoveEffect::Thief | MoveEffect::PainSplit
            ) {
                1.0
            } else {
                0.0
            };
            row[28] = if md.sec_chance_256 > 0 {
                (md.sec_chance_256 as f32 * (1.0 / 256.0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let pp = st.mons[own][a_slot].pp[m_slot];
            row[29] = if pp <= 2 { 1.0 } else if pp <= 4 { 0.5 } else { 0.0 };
            if md.category != 0 && me_alive {
                let mut b_sum = 0.0f32;
                let mut b_cnt = 0.0f32;
                for bs in 0..3usize {
                    if bs == d_slot || !scratch.meta[opp][bs].alive {
                        continue;
                    }
                    let (bd, _, _) =
                        scratch.active_move_dmg(st, info, phys_lut, own, opp, bs, m_slot);
                    b_sum += bd.min(1.5);
                    b_cnt += 1.0;
                }
                row[30] = if b_cnt > 0.0 { b_sum / b_cnt } else { 0.0 };
            }
            let mt = my_spec.move_type(md);
            let (_, act_imm) = if foe_alive && mt != TYPE_NONE {
                type_effectiveness(mt, foe_sp.type1, foe_sp.type2, st.has_foresight(opp))
            } else {
                (0, false)
            };
            row[31] = if foe_alive
                && md.category != 0
                && (md.flags & gen2_castle_engine::dex_data::MF_IGNORE_IMMUNITY) == 0
                && md.effect != MoveEffect::BeatUp
                && md.power > 0
                && act_imm
            {
                1.0
            } else {
                0.0
            };
            row[32] = if md.effect == MoveEffect::HyperBeam || (md.flags & MF_RECOIL_QTR) != 0 {
                1.0
            } else {
                0.0
            };
            row[33] = if matches!(
                md.effect,
                MoveEffect::Reflect | MoveEffect::LightScreen | MoveEffect::Safeguard
            ) {
                1.0
            } else {
                0.0
            };
            row[34] = if md.effect == MoveEffect::RapidSpin {
                if spin_useful { 1.0 } else { 0.25 }
            } else {
                0.0
            };
            row[35] = if md.effect == MoveEffect::HealBell { 1.0 } else { 0.0 };
            row[36] = if md.effect == MoveEffect::Encore { 1.0 } else { 0.0 };
            row[37] = if is_deb { 1.0 } else { 0.0 };
            row[38] = if md.effect == MoveEffect::Weather { 1.0 } else { 0.0 };
            let useless = (md.effect == MoveEffect::MeanLook && (foe_trapped_ml || opp_alive_u <= 1))
                || (md.effect == MoveEffect::PerishSong
                    && (my_alive_u <= 1 || (me_perish && foe_perish && foe_trapped_ml)))
                || (matches!(md.effect, MoveEffect::HalfHeal | MoveEffect::WeatherHeal)
                    && my_hp_f >= 0.99)
                || (md.effect == MoveEffect::Rest && my_hp_f >= 0.99 && my_st == Status::None);
            row[39] = if useless { 1.0 } else { 0.0 };
            let w_kind = Weather::from_u8(md.effect_param);
            let scr_wea_red = (md.effect == MoveEffect::Reflect && my_ref_active)
                || (md.effect == MoveEffect::LightScreen && my_ls_active)
                || (md.effect == MoveEffect::Safeguard && my_sg_active)
                || (md.effect == MoveEffect::Weather
                    && ((w_kind == Weather::Sun && sun_active)
                        || (w_kind == Weather::Rain && rain_active)
                        || (w_kind == Weather::Sandstorm && sand_active)));
            row[40] = if scr_wea_red { 1.0 } else { 0.0 };
            let wea_syn = !scr_wea_red
                && md.effect == MoveEffect::Weather
                && ((w_kind == Weather::Sun && me_has_sun_ben)
                    || (w_kind == Weather::Rain && me_has_rain_ben)
                    || (w_kind == Weather::Sandstorm && sand_syn_ok));
            row[41] = if wea_syn { 1.0 } else { 0.0 };
            row[42] = 0.0; // SolarBeam is out of scope in gen2-castle.
            row[43] = if md.category != 0
                && md.effect != MoveEffect::SelfDestruct
                && (d_max > 0.001 || ko > 0.001)
            {
                1.0
            } else {
                0.0
            };
        } else if act.is_switch() {
            let t_slot = act.switch_target();
            let t_meta = scratch.meta[own][t_slot];
            let (t_hp_f, t2f_d, t2f_ko, f2t_d, f2t_ko) = sw_cache[i];
            let t_ehp_f = (entry_hp(st, info, own, t_slot) as f32 * t_meta.inv_maxhp).clamp(0.0, 1.0);
            let t_st = t_meta.status;
            let t_spd = scratch.speed(st, info, own, t_slot);
            let t_spd_cmp = if t_spd > foe_spd {
                1.0
            } else if t_spd < foe_spd {
                -1.0
            } else {
                0.0
            };
            let t2f_hp = if foe_hp_f > 0.01 { (t2f_d * inv_foe_hp_f).min(1.5) } else { 0.0 };
            let f2t_hp = if t_ehp_f > 0.01 { (f2t_d / t_ehp_f).min(1.5) } else { 1.5 };

            let (t_tr, rpp) = scratch.mon_traits(st, info, own, t_slot);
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
                // Estimate receiver damage with passed offensive boosts.
                let atk_b = st.boost(own, stat_idx::ATK);
                let spa_b = st.boost(own, stat_idx::SPA);
                let atk_m = CASTLE_STAGE_MULT[(atk_b + 6).clamp(0, 12) as usize];
                let spa_m = CASTLE_STAGE_MULT[(spa_b + 6).clamp(0, 12) as usize];
                let t_spec = info.mon(own, t_slot);
                let t_mon = st.mons[own][t_slot];
                let mut best_bp = 0.0f32;
                for m in 0..4usize {
                    let mid = t_spec.moves[m];
                    if mid == MOVE_NONE || t_mon.pp[m] == 0 {
                        continue;
                    }
                    let md = &MOVE_TABLE[mid as usize];
                    if md.category == 0 || md.effect == MoveEffect::SelfDestruct {
                        continue;
                    }
                    let (base_d, _, _) =
                        scratch.compute_move_dmg(st, info, phys_lut, own, t_slot, opp, d_slot, m);
                    let mult = if type_is_physical(t_spec.move_type(md)) {
                        atk_m
                    } else {
                        spa_m
                    };
                    let d_scaled = (base_d * mult).min(1.5);
                    if d_scaled > best_bp {
                        best_bp = d_scaled;
                    }
                }
                bp_dmg = if foe_hp_f > 0.01 {
                    (best_bp * inv_foe_hp_f).min(1.5)
                } else {
                    0.0
                };
            }

            let mut team_d = 0.0f32;
            let mut team_n = 0.0f32;
            for es in 0..3usize {
                if scratch.meta[opp][es].alive {
                    let ed = if es == d_slot {
                        t2f_d
                    } else {
                        scratch.pair(st, info, phys_lut, own, t_slot, opp, es).0
                    };
                    team_d += ed.min(1.5);
                    team_n += 1.0;
                }
            }

            let t_sp = info.mon(own, t_slot).species_data();
            let t_grounded = t_sp.type1 != TYPE_FLYING && t_sp.type2 != TYPE_FLYING;

            row[0] = 1.0;
            row[1] = t_hp_f;
            row[2] = t_ehp_f;
            row[3] = (expected_sleep_turns(st, own, t_slot) * 0.25).clamp(0.0, 1.0);
            row[4] = if t_st != Status::None && t_st != Status::Slp { 1.0 } else { 0.0 };
            row[5] = t2f_hp;
            row[6] = t2f_d.min(1.5);
            row[7] = t2f_ko;
            row[8] = f2t_hp;
            row[9] = f2t_d.min(1.5);
            row[10] = f2t_ko;
            row[11] = t_spd_cmp;
            row[12] = if has_rec && f2t_d < 0.45 && t_st != Status::Frz { 1.0 } else { 0.0 };
            row[13] = (t2f_d - my_best_d).clamp(-1.5, 1.5);
            row[14] = (foe_best_d - f2t_d).clamp(-1.5, 1.5);
            row[15] = if t_has_phaze { 1.0 } else { 0.0 };
            row[16] = if t_has_boom { 1.0 } else { 0.0 };
            row[17] = if t_has_slp && sleep_open { 1.0 } else { 0.0 };
            row[18] = if t_has_setup { 1.0 } else { 0.0 };
            row[19] = if t_meta.item_kind == ItemKind::Leftovers { 1.0 } else { 0.0 };
            row[20] = if my_spikes && t_grounded { 1.0 } else { 0.0 };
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
            row[32] = if !is_forced_sw
                && foe_trapped_ml
                && foe_perish
                && me_perish
                && st.perish_turns(own) >= 2
            {
                1.0
            } else {
                0.0
            };
            row[33] = if !is_forced_sw && me_perish && st.perish_turns(own) == 1 {
                1.0
            } else {
                0.0
            };
            row[34] = if t_has_hb && my_team_statused { 1.0 } else { 0.0 };
            row[35] = if t_has_spin && my_spikes { 1.0 } else { 0.0 };
            row[36] = (2.0 * t2f_hp).clamp(0.0, 1.0);
            row[37] = (t_ehp_f - 2.0 * f2t_d).clamp(-1.0, 1.0);
            row[38] = if f2t_d < 0.35 && t2f_d > 0.30 { 1.0 } else { 0.0 };
            row[39] = if t_ehp_f < 0.25 && f2t_hp > 0.8 { 1.0 } else { 0.0 };
            row[40] = mon_normal_resist_feat(info, own, t_slot);
            let t_has_slptalk = t_st == Status::Slp && (t_tr & mtrait::SLPTALK) != 0;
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

/// Evaluate pure mechanical distilled `R5` rule logits directly from `(ctx, af)`.
#[inline]
fn eval_r5_rule_logits(
    ctx: &[f32; POLICY_CTX_DIM],
    af: &[[f32; POLICY_ACT_DIM]; MAX_MAT],
    n: usize,
    noop_mask: u8,
) -> [f32; MAX_MAT] {
    let mut z = [0.0f32; MAX_MAT];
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

    for i in 0..n.min(MAX_MAT) {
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
                    + w[39]
                        * ((0.55 - foe_best_hp).max(0.0)
                            * my_hp
                            * if perish_me > 0.0 { 0.0 } else { 1.0 })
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn policy_priors_inner(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    scratch: &mut RichScratch,
    side: usize,
    acts: &[Action],
    n_acts: usize,
    apply_noop_mask: bool,
    eps_p: f32,
) -> ([f32; MAX_MAT], u8) {
    let mut priors = [0.0f32; MAX_MAT];
    let n = n_acts.min(MAX_MAT);
    if n == 0 {
        return (priors, 0);
    }
    if n == 1 {
        priors[0] = 1.0;
        return (priors, 0);
    }
    let noop_mask = if apply_noop_mask {
        interior_noop_mask(st, info, side, acts, n)
    } else {
        0
    };
    let safe_bits = ((1u8 << n) - 1) & !noop_mask;
    let safe_cnt = safe_bits.count_ones() as usize;
    if safe_cnt == 1 {
        priors[safe_bits.trailing_zeros() as usize] = 1.0;
        return (priors, noop_mask);
    }
    let inv_safe = 1.0 / (safe_cnt.max(1) as f32);

    let (ctx, af) =
        extract_rich_features_inner(st, info, phys_lut, scratch, side, acts, n, noop_mask);
    let rule_z = eval_r5_rule_logits(&ctx, &af, n, noop_mask);

    let mut logits = [f32::NEG_INFINITY; MAX_MAT];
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
        let e = if diff == 0.0 {
            1.0
        } else {
            diff.clamp(-40.0, 0.0).exp()
        };
        priors[i] = e;
        exp_sum += e;
    }

    let eps = eps_p.clamp(0.0, 0.25);
    let unif = eps * inv_safe;
    let scale = if exp_sum > 1e-12 {
        (1.0 - eps) / exp_sum
    } else {
        0.0
    };
    let mut bits = safe_bits;
    while bits != 0 {
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        priors[i] = if scale > 0.0 {
            priors[i] * scale + unif
        } else {
            inv_safe
        };
    }
    (priors, noop_mask)
}

#[inline(always)]
pub fn quantize_priors_u16(priors: &[f32; MAX_MAT], n: usize) -> [u16; MAX_MAT] {
    let mut out = [0u16; MAX_MAT];
    for i in 0..n.min(MAX_MAT) {
        out[i] = (priors[i].clamp(0.0, 1.0) * 65535.0).round() as u16;
    }
    out
}

/// Quantized `u16` (`0..=65535`) single-side wrapper for compact PUCT storage.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn policy_priors_side_u16(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    side: usize,
    acts: &[Action],
    n: usize,
    apply_noop_mask: bool,
    eps_p: f32,
) -> [u16; MAX_MAT] {
    let (p, _) = policy_priors_side(st, info, phys_lut, side, acts, n, apply_noop_mask, eps_p);
    quantize_priors_u16(&p, n)
}

/// Evaluate production `R5_pure` interior priors for a single side.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn policy_priors_side(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    side: usize,
    acts: &[Action],
    n: usize,
    apply_noop_mask: bool,
    eps_p: f32,
) -> ([f32; MAX_MAT], u8) {
    if n <= 1 {
        let mut p = [0.0f32; MAX_MAT];
        if n == 1 {
            p[0] = 1.0;
        }
        return (p, 0);
    }
    let mut scratch = RichScratch::new(st, info, phys_lut);
    policy_priors_inner(st, info, phys_lut, &mut scratch, side, acts, n, apply_noop_mask, eps_p)
}

/// Evaluate production `R5_pure` interior priors for BOTH sides (`own` and `opp`),
/// sharing `RichScratch` speeds, move traits, and pair/move damage queries across sides.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn policy_priors_both(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    own: usize,
    own_acts: &[Action],
    m: usize,
    opp_acts: &[Action],
    n: usize,
    apply_noop_mask_own: bool,
    apply_noop_mask_opp: bool,
    eps_p: f32,
) -> (([f32; MAX_MAT], u8), ([f32; MAX_MAT], u8)) {
    let own_s = own & 1;
    let opp_s = own_s ^ 1;
    if m <= 1 && n <= 1 {
        let mut p0 = [0.0f32; MAX_MAT];
        let mut p1 = [0.0f32; MAX_MAT];
        if m == 1 {
            p0[0] = 1.0;
        }
        if n == 1 {
            p1[0] = 1.0;
        }
        return ((p0, 0), (p1, 0));
    }
    let mut scratch = RichScratch::new(st, info, phys_lut);
    let r_own = policy_priors_inner(
        st,
        info,
        phys_lut,
        &mut scratch,
        own_s,
        own_acts,
        m,
        apply_noop_mask_own,
        eps_p,
    );
    let r_opp = policy_priors_inner(
        st,
        info,
        phys_lut,
        &mut scratch,
        opp_s,
        opp_acts,
        n,
        apply_noop_mask_opp,
        eps_p,
    );
    (r_own, r_opp)
}

/// Quantized `u16` (`0..=65535`) wrapper for `DuctNode` compact PUCT storage.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn policy_priors_both_u16(
    st: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
    own: usize,
    own_acts: &[Action],
    m: usize,
    opp_acts: &[Action],
    n: usize,
    apply_noop_mask_own: bool,
    apply_noop_mask_opp: bool,
    eps_p: f32,
) -> ([u16; MAX_MAT], [u16; MAX_MAT]) {
    let ((p_own, _), (p_opp, _)) = policy_priors_both(
        st,
        info,
        phys_lut,
        own,
        own_acts,
        m,
        opp_acts,
        n,
        apply_noop_mask_own,
        apply_noop_mask_opp,
        eps_p,
    );
    (quantize_priors_u16(&p_own, m), quantize_priors_u16(&p_opp, n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief_dag::extract_actions;
    use crate::physics::swap_battle_sides;
    use gen2_castle_engine::dex_data::{
        ITEM_LEFTOVERS, ITEM_NONE, MOVE_CURSE, MOVE_EXPLOSION, MOVE_NONE, MOVE_REST,
        MOVE_SLEEPTALK, MOVE_SPIKES,
    };
    use gen2_castle_engine::state::MonStatic;

    #[test]
    fn r5_pure_exact_zero_ulp_side_swap_symmetry() {
        let m0 = MonStatic::new(143, 55, 260, [160, 115, 115, 160, 80], [17, MOVE_CURSE, MOVE_REST, MOVE_SLEEPTALK], ITEM_LEFTOVERS, 1, 1, 70, 255);
        let m1 = MonStatic::new(145, 50, 196, [130, 125, 165, 130, 140], [202, 77, MOVE_REST, MOVE_SLEEPTALK], ITEM_LEFTOVERS, 0, 14, 70, 255);
        let m2 = MonStatic::new(91, 50, 156, [135, 220, 125, 85, 110], [190, MOVE_SPIKES, MOVE_EXPLOSION, 84], ITEM_LEFTOVERS, 1, 1, 70, 255);

        let o0 = MonStatic::new(243, 55, 200, [135, 125, 175, 155, 175], [202, 32, MOVE_REST, MOVE_SLEEPTALK], ITEM_LEFTOVERS, 0, 14, 70, 255);
        let o1 = MonStatic::new(248, 50, 206, [174, 150, 135, 140, 101], [146, 48, 57, 133], ITEM_NONE, 1, 1, 70, 255);
        let o2 = MonStatic::new(227, 50, 171, [120, 180, 80, 110, 110], [46, 215, MOVE_REST, MOVE_CURSE], ITEM_LEFTOVERS, 2, 1, 70, 255);

        let info = BattleStatic::new([m0, m1, m2], [o0, o1, o2]);
        let mut st = BattleState::new(&info);
        st.mons[0][0].set_hp(180);
        st.mons[1][0].set_hp(110);
        st.set_spikes(1, true);
        st.set_boost(0, stat_idx::ATK, 1);

        let lut = PhysicsWorldLut::new(&info);
        let (a0, n0) = extract_actions(&st, &info, 0);
        let (a1, n1) = extract_actions(&st, &info, 1);
        let ((p0, m0_mask), (p1, m1_mask)) =
            policy_priors_both(&st, &info, Some(&lut), 0, &a0, n0, &a1, n1, true, true, 0.08);

        let (sw_st, sw_info) = swap_battle_sides(&st, &info);
        let sw_lut = PhysicsWorldLut::new(&sw_info);
        let ((sp1, sm1), (sp0, sm0)) = policy_priors_both(
            &sw_st,
            &sw_info,
            Some(&sw_lut),
            0,
            &a1,
            n1,
            &a0,
            n0,
            true,
            true,
            0.08,
        );

        assert_eq!(m0_mask, sm0);
        assert_eq!(m1_mask, sm1);
        for i in 0..n0 {
            assert_eq!(p0[i].to_bits(), sp0[i].to_bits(), "side 0 prior mismatch at {i}");
        }
        for i in 0..n1 {
            assert_eq!(p1[i].to_bits(), sp1[i].to_bits(), "side 1 prior mismatch at {i}");
        }
        let sum0: f32 = p0[..n0].iter().sum();
        let sum1: f32 = p1[..n1].iter().sum();
        assert!((sum0 - 1.0).abs() < 1e-5, "sum0={sum0}");
        assert!((sum1 - 1.0).abs() < 1e-5, "sum1={sum1}");
    }
}
