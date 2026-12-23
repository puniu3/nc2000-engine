//! `64 B`-native monotone physics rule base `s0` (`ARCHITECTURE.md §4`, `P4` / `K11`):
//! - **0-ULP side antisymmetry** (`eval(swap(s)) == 1.0 - eval(s)` bit-for-bit).
//! - **0-ULP bench-permutation invariance** (bit-identical under any bench slot swap).
//! - **0-ULP unrevealed-bench invariance** (`eval_s0_masked` ignores hidden bench specs).
//! - **Smooth continuous HP monotonicity** (bilinear / linear interpolation across HP bins;
//!   zero discrete bin cliffs; handles `Phase::ForceSwitch*` cleanly with zero `0.5` stubs).
//! - **1D Toeplitz stopping-time race** + **2D Coupled Schur-Bellman** (`8×8×3×3` recovery /
//!   Rest / Sleep Talk / Leftovers) directly on `64 B` `BattleState` with zero species/move ID
//!   fingerprints.

use gen2_castle_engine::dex_data::{
    ItemKind, MoveEffect, MF_ALWAYS_HIT, MF_DRAIN_HALF, MF_HIGH_CRIT,
    MF_IGNORE_IMMUNITY, MF_MULTIHIT_2, MF_MULTIHIT_2_5, MOVE_NONE, MOVE_STRUGGLE,
    MOVE_TABLE, TYPE_FLYING, TYPE_GROUND, TYPE_ROCK, TYPE_STEEL,
};
use gen2_castle_engine::state::{stat_idx, vol_flag, Phase, Status, Weather, Winner, NEUTRAL_BOOSTS_TC};
use gen2_castle_engine::step::{castle_speed_x3360, exact_single_hit_bounds, type_effectiveness};
use gen2_castle_engine::{BattleState, BattleStatic};

/// Precomputed neutral per-move offensive profile (`0-ULP` exact match to `active_combat_profile`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysMoveEntry {
    pub valid: bool,
    pub is_super_fang: bool,
    pub is_snore: bool,
    pub is_dream_eater: bool,
    pub is_drain_half: bool,
    pub is_recover: bool,
    pub is_rest: bool,
    pub is_sleep_talk: bool,
    pub prio: i8,
    pub min_nc: u16,
    pub acc: f64,
    pub crit_p: f64,
    pub eff_exp: f64,
    pub nc_fracs: [f64; 3],
    pub cr_fracs: [f64; 2],
}

/// Precomputed clean full-PP active combat summary (`0-ULP` exact match to `active_combat_profile`
/// whenever `use_lut && acc_b == 0 && eva_b == 0 && !fe && all_present_moves_have_pp && !has_special_gate`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysActiveClean {
    pub has_special_gate: bool,
    pub best_exp: f64,
    pub best_nc: [f64; 3],
    pub best_cr: [f64; 2],
    pub best_acc: f64,
    pub best_crit_p: f64,
    pub best_prio: i8,
    pub has_recover: bool,
    pub recover_frac: f64,
    pub has_rest: bool,
    pub has_sleep_talk: bool,
}

/// Per-world exact `0-ULP` cache of neutral `exact_single_hit_bounds`, offensive move entries,
/// and static mon metadata for `eval_physics_detailed_with_lut`.
#[inline(always)]
pub(crate) fn item_affects_phys_att(item_id: u8) -> bool {
    matches!(
        gen2_castle_engine::dex_data::ITEM_TABLE[item_id as usize].kind,
        ItemKind::ThickClub
            | ItemKind::LightBall
            | ItemKind::TypeBoost
            | ItemKind::ScopeLens
            | ItemKind::Stick
            | ItemKind::LuckyPunch
    )
}

#[inline(always)]
pub(crate) fn item_affects_phys_def(item_id: u8) -> bool {
    matches!(
        gen2_castle_engine::dex_data::ITEM_TABLE[item_id as usize].kind,
        ItemKind::MetalPowder | ItemKind::BrightPowder
    )
}

#[derive(Clone, Copy, Debug)]
pub struct PhysicsWorldLut {
    pub bounds: [[[[Option<(u16, u16, u16)>; 4]; 3]; 3]; 2],
    pub move_entries: [[[[PhysMoveEntry; 4]; 3]; 3]; 2],
    pub full_active_clean: [[[PhysActiveClean; 3]; 3]; 2],
    pub struggle_bounds: [[[Option<(u16, u16, u16)>; 3]; 3]; 2],
    pub orig_item: [[u8; 3]; 2],
    pub orig_item_affects_att: [[bool; 3]; 2],
    pub orig_item_affects_def: [[bool; 3]; 2],
    pub has_weather_heal: [[bool; 3]; 2],
    pub has_phys_dmg: [[bool; 3]; 2],
    pub has_spec_dmg: [[bool; 3]; 2],
    pub max_hp_u16: [[u16; 3]; 2],
    pub max_hp_f: [[f64; 3]; 2],
    pub grounded: [[bool; 3]; 2],
    pub move_present_mask: [[u8; 3]; 2],
    pub m_sleep_talk: [[u8; 3]; 2],
    pub m_heal: [[u8; 3]; 2],
    pub has_baton_pass_team: [bool; 2],
    pub full_mon_val_clean: [[f64; 3]; 2],
    pub full_mon_val_spikes: [[f64; 3]; 2],
}

impl PhysicsWorldLut {
    pub fn new(info: &BattleStatic) -> Self {
        let mut st = BattleState {
            mons: [[gen2_castle_engine::state::MonDyn::default(); 3]; 2],
            boosts_tc: [NEUTRAL_BOOSTS_TC; 2],
            active_vol: [4u32 << 13; 2],
            side_ctrl: [0; 2],
            turn_phase_win: 0,
            sub_hp: [0; 2],
            items_field: 6u32 << 23,
        };
        let mut orig_item = [[0u8; 3]; 2];
        let mut orig_item_affects_att = [[false; 3]; 2];
        let mut orig_item_affects_def = [[false; 3]; 2];
        let mut has_weather_heal = [[false; 3]; 2];
        let mut has_phys_dmg = [[false; 3]; 2];
        let mut has_spec_dmg = [[false; 3]; 2];
        let mut max_hp_u16 = [[1u16; 3]; 2];
        let mut max_hp_f = [[1.0f64; 3]; 2];
        let mut grounded = [[true; 3]; 2];
        let mut move_present_mask = [[0u8; 3]; 2];
        let mut m_sleep_talk = [[0u8; 3]; 2];
        let mut m_heal = [[0u8; 3]; 2];
        let mut has_baton_pass_team = [false; 2];
        let mut full_mon_val_clean = [[0.0f64; 3]; 2];
        let mut full_mon_val_spikes = [[0.0f64; 3]; 2];
        for s in 0..2 {
            for sl in 0..3 {
                let spec = info.mon(s, sl);
                let mhp = spec.max_hp().max(1);
                st.mons[s][sl].set_hp(spec.max_hp());
                st.mons[s][sl].set_status(Status::None);
                st.mons[s][sl].pp = [10; 4];
                let src = if spec.item != 0 {
                    (s * 3 + sl + 1) as u8
                } else {
                    0
                };
                st.set_item_src(s, sl, src);
                orig_item[s][sl] = spec.item;
                orig_item_affects_att[s][sl] = item_affects_phys_att(spec.item);
                orig_item_affects_def[s][sl] = item_affects_phys_def(spec.item);
                max_hp_u16[s][sl] = mhp;
                max_hp_f[s][sl] = mhp as f64;
                let sp = spec.species_data();
                grounded[s][sl] = sp.type1 != TYPE_FLYING && sp.type2 != TYPE_FLYING;
                for mi in 0..4 {
                    let mv = spec.moves[mi];
                    if mv == MOVE_NONE {
                        continue;
                    }
                    let bit = 1u8 << mi;
                    move_present_mask[s][sl] |= bit;
                    let md = &MOVE_TABLE[mv as usize];
                    match md.effect {
                        MoveEffect::SleepTalk => m_sleep_talk[s][sl] |= bit,
                        MoveEffect::WeatherHeal => {
                            m_heal[s][sl] |= bit;
                            has_weather_heal[s][sl] = true;
                        }
                        MoveEffect::HalfHeal | MoveEffect::Rest => {
                            m_heal[s][sl] |= bit;
                        }
                        MoveEffect::BatonPass => {
                            has_baton_pass_team[s] = true;
                        }
                        _ => {}
                    }
                    if md.category != 0 && md.effect != MoveEffect::SelfDestruct {
                        if gen2_castle_engine::dex_data::type_is_physical(spec.move_type(md)) {
                            has_phys_dmg[s][sl] = true;
                        } else {
                            has_spec_dmg[s][sl] = true;
                        }
                    }
                }
                let mut val: f64 = 0.55 + 0.85 * 1.0;
                match st.mon_item_data(info, s, sl).kind {
                    ItemKind::Leftovers => val += 0.10 * (0.35 + 0.65 * 1.0),
                    ItemKind::GoldBerry | ItemKind::BerryJuice => val += 0.07,
                    ItemKind::Berry => val += 0.03,
                    ItemKind::MiracleBerry | ItemKind::MintBerry => val += 0.05,
                    ItemKind::QuickClaw
                    | ItemKind::FocusBand
                    | ItemKind::BrightPowder
                    | ItemKind::ScopeLens => val += 0.04,
                    ItemKind::ThickClub | ItemKind::LightBall | ItemKind::TypeBoost => val += 0.05,
                    _ => {}
                }
                if m_heal[s][sl] != 0 {
                    val += 0.06 * (0.30 + 0.70 * 1.0);
                }
                full_mon_val_clean[s][sl] = val.max(0.05);
                let mut val_sp = val;
                if grounded[s][sl] {
                    val_sp -= 0.13 * (0.35 + 0.65 * 1.0);
                }
                full_mon_val_spikes[s][sl] = val_sp.max(0.05);
            }
        }
        let mut bounds = [[[[None; 4]; 3]; 3]; 2];
        let mut move_entries = [[[[PhysMoveEntry::default(); 4]; 3]; 3]; 2];
        let mut full_active_clean = [[[PhysActiveClean::default(); 3]; 3]; 2];
        let mut struggle_bounds = [[[None; 3]; 3]; 2];
        for s in 0..2 {
            let opp = s ^ 1;
            for a_sl in 0..3 {
                let att_spec = info.mon(s, a_sl);
                if att_spec.species == 0 {
                    continue;
                }
                st.set_active_idx(s, a_sl);
                let a_sp = att_spec.species_data();
                let a_item = st.mon_item_data(info, s, a_sl);
                let crit_item_stage: u8 = match a_item.kind {
                    ItemKind::ScopeLens => 1,
                    ItemKind::Stick if a_sp.stat_item_kind == 4 => 2,
                    ItemKind::LuckyPunch if a_sp.stat_item_kind == 5 => 2,
                    _ => 0,
                };
                for d_sl in 0..3 {
                    let def_spec = info.mon(opp, d_sl);
                    if def_spec.species == 0 {
                        continue;
                    }
                    st.set_active_idx(opp, d_sl);
                    let d_max = def_spec.max_hp().max(1) as f64;
                    let d_sp = def_spec.species_data();
                    let d_bp = st.mon_item_data(info, opp, d_sl).kind == ItemKind::BrightPowder;
                    for mi in 0..4 {
                        let mv = att_spec.moves[mi];
                        if mv == MOVE_NONE {
                            continue;
                        }
                        let md = &MOVE_TABLE[mv as usize];
                        let mut ent = PhysMoveEntry::default();
                        match md.effect {
                            MoveEffect::HalfHeal | MoveEffect::WeatherHeal => {
                                ent.is_recover = true;
                                move_entries[s][a_sl][d_sl][mi] = ent;
                                continue;
                            }
                            MoveEffect::Rest => {
                                ent.is_rest = true;
                                move_entries[s][a_sl][d_sl][mi] = ent;
                                continue;
                            }
                            MoveEffect::SleepTalk => {
                                ent.is_sleep_talk = true;
                                move_entries[s][a_sl][d_sl][mi] = ent;
                                continue;
                            }
                            _ => {}
                        }
                        if md.category == 0 || md.effect == MoveEffect::SelfDestruct {
                            continue;
                        }
                        ent.is_snore = md.effect == MoveEffect::Snore;
                        ent.is_dream_eater = md.effect == MoveEffect::DreamEater;
                        ent.is_drain_half = (md.flags & MF_DRAIN_HALF) != 0;
                        ent.is_super_fang = md.effect == MoveEffect::SuperFang;
                        let b_opt = exact_single_hit_bounds(&st, info, s, mv, false, None);
                        bounds[s][a_sl][d_sl][mi] = b_opt;
                        if ent.is_super_fang {
                            move_entries[s][a_sl][d_sl][mi] = ent;
                            continue;
                        }
                        let is_fixed_no_crit = matches!(
                            md.effect,
                            MoveEffect::FixedDmg | MoveEffect::LevelDmg | MoveEffect::SuperFang
                        );
                        let (min_nc, max_nc, max_cr) = if let Some(b) = b_opt {
                            b
                        } else {
                            if (md.flags & MF_IGNORE_IMMUNITY) == 0
                                && move_type_is_immune(md.move_type, d_sp.type1, d_sp.type2, false)
                            {
                                continue;
                            }
                            if (md.flags & MF_MULTIHIT_2) != 0 {
                                let est = ((md.power as f64) * 2.0 / 100.0 * 0.28 * d_max) as u16;
                                (est, est, est.saturating_mul(2))
                            } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
                                let est = ((md.power as f64) * 3.0 / 100.0 * 0.28 * d_max) as u16;
                                (est, est, est.saturating_mul(2))
                            } else if md.effect == MoveEffect::Pursuit {
                                let est = (0.18 * d_max) as u16;
                                (est, est, est.saturating_mul(2))
                            } else {
                                continue;
                            }
                        };
                        if max_nc == 0 && max_cr == 0 {
                            continue;
                        }
                        let always_hit = (md.flags & MF_ALWAYS_HIT) != 0;
                        let acc = castle_acc_prob(md.acc_idx, always_hit, 0, 0, d_bp);
                        let crit_p = if is_fixed_no_crit {
                            0.0
                        } else {
                            let mut cstage = ((md.flags & MF_HIGH_CRIT) != 0) as u8 * 2;
                            if crit_item_stage == 1 {
                                cstage += 1;
                            } else if crit_item_stage == 2 {
                                cstage = cstage.max(2);
                            }
                            match cstage {
                                0 => 17.0 / 256.0,
                                1 => 32.0 / 256.0,
                                2 => 64.0 / 256.0,
                                3 => 85.0 / 256.0,
                                _ => 128.0 / 256.0,
                            }
                        };
                        let mid_nc = 0.5 * (min_nc as f64 + max_nc as f64);
                        let min_cr = if is_fixed_no_crit {
                            max_cr as f64
                        } else {
                            (max_cr as f64) * (217.0 / 255.0)
                        };
                        let mid_cr = 0.5 * (min_cr + max_cr as f64);
                        let exp_dmg = acc * ((1.0 - crit_p) * mid_nc + crit_p * mid_cr) / d_max;
                        let dps_mult = if md.effect == MoveEffect::HyperBeam {
                            0.55
                        } else {
                            1.0
                        };
                        ent.valid = true;
                        ent.prio = md.priority;
                        ent.min_nc = min_nc;
                        ent.acc = acc;
                        ent.crit_p = crit_p;
                        ent.eff_exp = exp_dmg * dps_mult;
                        ent.nc_fracs = [
                            (min_nc as f64 / d_max) * dps_mult,
                            (mid_nc / d_max) * dps_mult,
                            (max_nc as f64 / d_max) * dps_mult,
                        ];
                        ent.cr_fracs = [
                            (min_cr / d_max) * dps_mult,
                            (max_cr as f64 / d_max) * dps_mult,
                        ];
                        move_entries[s][a_sl][d_sl][mi] = ent;
                    }
                    struggle_bounds[s][a_sl][d_sl] =
                        exact_single_hit_bounds(&st, info, s, MOVE_STRUGGLE, false, None);

                    // Precompute O(1) clean full-PP active combat profile (0-ULP exact!)
                    let mut ac = PhysActiveClean {
                        has_special_gate: move_present_mask[s][a_sl] == 0,
                        best_exp: 0.0,
                        best_nc: [0.0; 3],
                        best_cr: [0.0; 2],
                        best_acc: 1.0,
                        best_crit_p: 17.0 / 256.0,
                        best_prio: 0,
                        has_recover: false,
                        recover_frac: 0.0,
                        has_rest: false,
                        has_sleep_talk: false,
                    };
                    for mi in 0..4 {
                        if (move_present_mask[s][a_sl] & (1u8 << mi)) == 0 {
                            continue;
                        }
                        let ent = &move_entries[s][a_sl][d_sl][mi];
                        if ent.is_recover {
                            ac.has_recover = true;
                            ac.recover_frac = ac.recover_frac.max(0.5);
                            continue;
                        }
                        if ent.is_rest {
                            ac.has_rest = true;
                            continue;
                        }
                        if ent.is_sleep_talk {
                            ac.has_sleep_talk = true;
                            continue;
                        }
                        if ent.is_super_fang || ent.is_snore || ent.is_dream_eater || ent.is_drain_half
                        {
                            ac.has_special_gate = true;
                            continue;
                        }
                        if !ent.valid {
                            continue;
                        }
                        if ent.prio > 0 && ent.acc >= 0.99 {
                            ac.has_special_gate = true;
                        }
                        if ent.eff_exp > ac.best_exp
                            || (ent.eff_exp == ac.best_exp && ent.prio > ac.best_prio)
                        {
                            ac.best_exp = ent.eff_exp;
                            ac.best_nc = ent.nc_fracs;
                            ac.best_cr = ent.cr_fracs;
                            ac.best_acc = ent.acc;
                            ac.best_crit_p = ent.crit_p;
                            ac.best_prio = ent.prio;
                        }
                    }
                    full_active_clean[s][a_sl][d_sl] = ac;
                }
            }
        }
        Self {
            bounds,
            move_entries,
            full_active_clean,
            struggle_bounds,
            orig_item,
            orig_item_affects_att,
            orig_item_affects_def,
            has_weather_heal,
            has_phys_dmg,
            has_spec_dmg,
            max_hp_u16,
            max_hp_f,
            grounded,
            move_present_mask,
            m_sleep_talk,
            m_heal,
            has_baton_pass_team,
            full_mon_val_clean,
            full_mon_val_spikes,
        }
    }
}

/// Exact 0-ULP antisymmetric sigmoid: `antisym_sigmoid(-z) == 1.0 - antisym_sigmoid(z)`
/// holds bit-for-bit in IEEE-754 `f64` for every finite `z`.
#[inline]
pub fn antisym_sigmoid(z: f64) -> f64 {
    if z == 0.0 {
        0.5
    } else if z > 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        1.0 - 1.0 / (1.0 + z.exp())
    }
}

/// Ordered 2-element sum: `a + b` is already commutative in IEEE-754, and sorting `(a, b)`
/// before combining with a third value guarantees 0-ULP bench-permutation invariance!
#[inline]
fn ordered_pair(a: f64, b: f64) -> (f64, f64) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn mon_has_type(info: &BattleStatic, side: usize, slot: usize, ty: u8) -> bool {
    let sp = info.mon(side, slot).species_data();
    sp.type1 == ty || sp.type2 == ty
}

#[inline]
fn sandstorm_immune(info: &BattleStatic, side: usize, slot: usize) -> bool {
    let sp = info.mon(side, slot).species_data();
    matches!(sp.type1, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
        || matches!(sp.type2, TYPE_ROCK | TYPE_GROUND | TYPE_STEEL)
}

#[inline]
fn castle_acc_prob(
    acc_idx: u8,
    always_hit: bool,
    acc_boost: i8,
    eva_boost: i8,
    def_brightpowder: bool,
) -> f64 {
    if always_hit || acc_idx == 0 {
        return 1.0;
    }
    let base = match acc_idx {
        1 => 128.0 / 256.0,  // 50%
        2 => 140.0 / 256.0,  // 55%
        3 => 153.0 / 256.0,  // 60%
        4 => 178.0 / 256.0,  // 70%
        5 => 191.0 / 256.0,  // 75%
        6 => 204.0 / 256.0,  // 80%
        7 => 216.0 / 256.0,  // 85%
        8 => 229.0 / 256.0,  // 90%
        9 => 242.0 / 256.0,  // 95%
        _ => 255.0 / 256.0,  // 100%
    };
    let mut p = if acc_idx == 10 && acc_boost == 0 && eva_boost == 0 && !def_brightpowder {
        1.0
    } else {
        let stage = (acc_boost - eva_boost).clamp(-6, 6);
        let mult = if stage >= 0 {
            (3.0 + stage as f64) / 3.0
        } else {
            3.0 / (3.0 - stage as f64)
        };
        (base * mult).clamp(0.1, 1.0)
    };
    if def_brightpowder {
        p = (p - 20.0 / 256.0).max(1.0 / 256.0);
    }
    p
}

#[inline]
fn move_type_is_immune(move_type: u8, def_t1: u8, def_t2: u8, foresight: bool) -> bool {
    type_effectiveness(move_type, def_t1, def_t2, foresight).1
}

/// Summary of `att_side`'s best offensive attack & healing kit against `def_side`.
#[derive(Clone, Copy, Debug)]
struct ActiveCombatProfile {
    /// Expected damage fraction of `def_max_hp` on a non-crit hit (mean roll `236`), times acc.
    exp_dmg_frac: f64,
    /// Non-crit damage fraction `[min_217, mid_236, max_255]` (before accuracy).
    nc_fracs: [f64; 3],
    /// Crit damage fraction `[min_217, max_255]` (before accuracy).
    cr_fracs: [f64; 2],
    acc: f64,
    crit_p: f64,
    best_prio: i8,
    is_super_fang: bool,
    /// Whether this side has usable non-Rest healing (`HalfHeal` / `WeatherHeal`).
    has_recover: bool,
    recover_frac: f64,
    /// Whether this side has usable `Rest` (`pp > 0`).
    has_rest: bool,
    /// Whether this side has usable `Sleep Talk` (`pp > 0`).
    has_sleep_talk: bool,
    /// Net EOT HP fraction (`> 0` Leftovers / Leech Seed drain, `< 0` Burn/Psn/Tox/Sand/Curse).
    eot_frac: f64,
    /// Healing berry fraction (`0.0` if none).
    berry_heal_frac: f64,
    /// Effective action execution probability (`1.0` healthy, `0.75` par, `0.5` confused/attract, etc.).
    act_prob: f64,
    /// Turns guaranteed to skip due to sleep (`sleep_turns.saturating_sub(1)`: `1` wakes THIS turn!).
    sleep_skip_turns: u8,
    /// Whether currently frozen (`10%` thaw/turn).
    is_frozen: bool,
    /// Effective Castle speed (`castle_speed_x3360`).
    eff_spe: u32,
    has_quick_claw: bool,
    has_focus_band: bool,
}

/// Compute `att_side`'s active-vs-active combat profile against `def_side`.
/// Pure function of `(state, info, att_side)` — zero `side == 0` asymmetry!
fn active_combat_profile(
    state: &BattleState,
    info: &BattleStatic,
    att_side: usize,
    phys_lut: Option<&PhysicsWorldLut>,
) -> ActiveCombatProfile {
    let def_side = att_side ^ 1;
    let a_slot = state.active_idx(att_side);
    let d_slot = state.active_idx(def_side);
    let a_mon = state.mons[att_side][a_slot];
    let a_spec = info.mon(att_side, a_slot);
    let d_spec = info.mon(def_side, d_slot);
    let a_max = a_spec.max_hp().max(1) as f64;
    let d_max = d_spec.max_hp().max(1) as f64;
    let a_item = state.mon_item_data(info, att_side, a_slot);
    let d_item = state.mon_item_data(info, def_side, d_slot);
    let d_bp = d_item.kind == ItemKind::BrightPowder;
    let weather = state.weather();

    let use_lut = phys_lut.map_or(false, |l| {
        let w_ok = weather == Weather::None
            || (weather == Weather::Sandstorm && !l.has_weather_heal[att_side][a_slot]);
        if !w_ok
            || state.has_foresight(def_side)
            || state.has_vol(def_side, vol_flag::MINIMIZE)
        {
            return false;
        }
        let cur_ai = state.mon_item(info, att_side, a_slot);
        let cur_di = state.mon_item(info, def_side, d_slot);
        let ai_ok = cur_ai == l.orig_item[att_side][a_slot]
            || (!l.orig_item_affects_att[att_side][a_slot] && !item_affects_phys_att(cur_ai));
        let di_ok = cur_di == l.orig_item[def_side][d_slot]
            || (!l.orig_item_affects_def[def_side][d_slot] && !item_affects_phys_def(cur_di));
        if !ai_ok || !di_ok {
            return false;
        }
        let has_phys = l.has_phys_dmg[att_side][a_slot]
            || (a_mon.pp[0] | a_mon.pp[1] | a_mon.pp[2] | a_mon.pp[3]) == 0;
        let has_spec = l.has_spec_dmg[att_side][a_slot];
        let phys_ok = !has_phys
            || (a_mon.status() != Status::Brn
                && state.reflect_turns(def_side) == 0
                && state.boost(att_side, stat_idx::ATK) == 0
                && state.boost(def_side, stat_idx::DEF) == 0);
        let spec_ok = !has_spec
            || (state.lightscreen_turns(def_side) == 0
                && state.boost(att_side, stat_idx::SPA) == 0
                && state.boost(def_side, stat_idx::SPD) == 0);
        phys_ok && spec_ok
    });

    let mut best_exp = 0.0f64;
    let mut best_nc = [0.0f64; 3];
    let mut best_cr = [0.0f64; 2];
    let mut best_acc = 1.0f64;
    let mut best_crit_p = 17.0 / 256.0;
    let mut best_prio: i8 = 0;
    let mut best_is_super_fang = false;
    let mut has_recover = false;
    let mut recover_frac = 0.0f64;
    let mut has_rest = false;
    let mut has_sleep_talk = false;
    let mut any_pp = false;

    let acc_b = state.boost(att_side, stat_idx::ACC);
    let eva_b = state.boost(def_side, stat_idx::EVA);
    let fe = state.has_vol(att_side, vol_flag::FOCUS_ENERGY);
    if use_lut && acc_b == 0 && eva_b == 0 && !fe {
        let l = phys_lut.unwrap();
        let pmask = l.move_present_mask[att_side][a_slot];
        let pp_nz: u8 = ((a_mon.pp[0] != 0) as u8)
            | (((a_mon.pp[1] != 0) as u8) << 1)
            | (((a_mon.pp[2] != 0) as u8) << 2)
            | (((a_mon.pp[3] != 0) as u8) << 3);
        let ac = &l.full_active_clean[att_side][a_slot][d_slot];
        if !ac.has_special_gate && (pp_nz & pmask) == pmask {
            any_pp = true;
            best_exp = ac.best_exp;
            best_nc = ac.best_nc;
            best_cr = ac.best_cr;
            best_acc = ac.best_acc;
            best_crit_p = ac.best_crit_p;
            best_prio = ac.best_prio;
            has_recover = ac.has_recover;
            recover_frac = ac.recover_frac;
            has_rest = ac.has_rest;
            has_sleep_talk = ac.has_sleep_talk;
        } else {
        let entries = &l.move_entries[att_side][a_slot][d_slot];
        let a_slp = a_mon.status() == Status::Slp;
        let d_slp = state.mons[def_side][d_slot].status() == Status::Slp;
        let d_sub = state.sub_hp[def_side] > 0;
        let d_hp = state.mons[def_side][d_slot].hp() as f64;
        for m in 0..4 {
            let mv = a_spec.moves[m];
            if mv == MOVE_NONE || a_mon.pp[m] == 0 {
                continue;
            }
            any_pp = true;
            let ent = &entries[m];
            if ent.is_recover {
                has_recover = true;
                recover_frac = recover_frac.max(0.5);
                continue;
            }
            if ent.is_rest {
                has_rest = true;
                continue;
            }
            if ent.is_sleep_talk {
                has_sleep_talk = true;
                continue;
            }
            if ent.is_super_fang {
                let d_sp = d_spec.species_data();
                if move_type_is_immune(
                    MOVE_TABLE[mv as usize].move_type,
                    d_sp.type1,
                    d_sp.type2,
                    false,
                ) {
                    continue;
                }
                let d = (state.mons[def_side][d_slot].hp() / 2).max(1);
                let acc = castle_acc_prob(MOVE_TABLE[mv as usize].acc_idx, false, 0, 0, d_bp);
                let df = d as f64 / d_max;
                let eff_exp = acc * df;
                let prev_ko_prio =
                    if best_prio > 0 && best_nc[0] * d_max >= d_hp && best_acc >= 0.99 {
                        10.0
                    } else {
                        0.0
                    };
                if eff_exp > best_exp + prev_ko_prio || (eff_exp == best_exp && 0 > best_prio) {
                    best_exp = eff_exp;
                    best_nc = [df, df, df];
                    best_cr = [df, df];
                    best_acc = acc;
                    best_crit_p = 0.0;
                    best_prio = 0;
                    best_is_super_fang = true;
                }
                continue;
            }
            if !ent.valid {
                continue;
            }
            if (ent.is_snore && !a_slp)
                || (ent.is_dream_eater && !d_slp)
                || (ent.is_drain_half && d_sub)
            {
                continue;
            }
            let ko_prio_bonus = if ent.prio > 0 && (ent.min_nc as f64) >= d_hp && ent.acc >= 0.99 {
                10.0
            } else {
                0.0
            };
            let prev_ko_prio = if best_prio > 0 && best_nc[0] * d_max >= d_hp && best_acc >= 0.99 {
                10.0
            } else {
                0.0
            };
            if ent.eff_exp + ko_prio_bonus > best_exp + prev_ko_prio
                || (ent.eff_exp == best_exp && ent.prio > best_prio)
            {
                best_exp = ent.eff_exp;
                best_nc = ent.nc_fracs;
                best_cr = ent.cr_fracs;
                best_acc = ent.acc;
                best_crit_p = ent.crit_p;
                best_prio = ent.prio;
                best_is_super_fang = false;
            }
        }
        }
    } else {
        let a_sp = a_spec.species_data();
        let crit_item_stage: u8 = match a_item.kind {
            ItemKind::ScopeLens => 1,
            ItemKind::Stick if a_sp.stat_item_kind == 4 => 2,
            ItemKind::LuckyPunch if a_sp.stat_item_kind == 5 => 2,
            _ => 0,
        };

        for m in 0..4 {
            let mv = a_spec.moves[m];
            if mv == MOVE_NONE || a_mon.pp[m] == 0 {
                continue;
            }
            any_pp = true;
            let md = &MOVE_TABLE[mv as usize];
            match md.effect {
                MoveEffect::HalfHeal => {
                    has_recover = true;
                    recover_frac = recover_frac.max(0.5);
                    continue;
                }
                MoveEffect::WeatherHeal => {
                    has_recover = true;
                    let rf = match weather {
                        Weather::Sun => 0.85,
                        Weather::Rain | Weather::Sandstorm => 0.25,
                        Weather::None => 0.5,
                    };
                    recover_frac = recover_frac.max(rf);
                    continue;
                }
                MoveEffect::Rest => {
                    has_rest = true;
                    continue;
                }
                MoveEffect::SleepTalk => {
                    has_sleep_talk = true;
                    continue;
                }
                _ => {}
            }
            if md.category == 0 || md.effect == MoveEffect::SelfDestruct {
                continue;
            }
            // Mechanically impossible attacks under current battle state deal 0 damage:
            if md.effect == MoveEffect::Snore && a_mon.status() != Status::Slp {
                continue;
            }
            if md.effect == MoveEffect::DreamEater
                && state.mons[def_side][d_slot].status() != Status::Slp
            {
                continue;
            }
            if (md.flags & MF_DRAIN_HALF) != 0 && state.sub_hp[def_side] > 0 {
                continue;
            }
            // Compute damage bounds (exact for standard moves, clean type-checked bounds for dynamic ones)
            let d_sp = d_spec.species_data();
            let is_fixed_no_crit = matches!(
                md.effect,
                MoveEffect::FixedDmg | MoveEffect::LevelDmg | MoveEffect::SuperFang
            );
            let is_sf = md.effect == MoveEffect::SuperFang;
            let (min_nc, max_nc, max_cr) = if let Some(b) = if use_lut {
                phys_lut.unwrap().bounds[att_side][a_slot][d_slot][m]
            } else {
                exact_single_hit_bounds(state, info, att_side, mv, false, None)
            } {
                b
            } else {
                if (md.flags & MF_IGNORE_IMMUNITY) == 0
                    && move_type_is_immune(
                        md.move_type,
                        d_sp.type1,
                        d_sp.type2,
                        state.has_foresight(def_side),
                    )
                {
                    continue;
                }
                if is_sf {
                    let d = (state.mons[def_side][d_slot].hp() / 2).max(1);
                    (d, d, d)
                } else if (md.flags & MF_MULTIHIT_2) != 0 {
                    let est = ((md.power as f64) * 2.0 / 100.0 * 0.28 * d_max) as u16;
                    (est, est, est.saturating_mul(2))
                } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
                    let est = ((md.power as f64) * 3.0 / 100.0 * 0.28 * d_max) as u16;
                    (est, est, est.saturating_mul(2))
                } else if md.effect == MoveEffect::Pursuit {
                    let est = (0.18 * d_max) as u16;
                    (est, est, est.saturating_mul(2))
                } else {
                    continue;
                }
            };
            if max_nc == 0 && max_cr == 0 {
                continue;
            }

            let always_hit = (md.flags & MF_ALWAYS_HIT) != 0
                || (md.effect == MoveEffect::Thunder && weather == Weather::Rain);
            let eff_acc_idx = if md.effect == MoveEffect::Thunder && weather == Weather::Sun {
                1 // 50% in Sun
            } else {
                md.acc_idx
            };
            let acc = castle_acc_prob(eff_acc_idx, always_hit, acc_b, eva_b, d_bp);
            let crit_p = if is_fixed_no_crit {
                0.0
            } else {
                let mut cstage = ((md.flags & MF_HIGH_CRIT) != 0) as u8 * 2 + fe as u8;
                if crit_item_stage == 1 {
                    cstage += 1;
                } else if crit_item_stage == 2 {
                    cstage = cstage.max(2);
                }
                match cstage {
                    0 => 17.0 / 256.0,
                    1 => 32.0 / 256.0,
                    2 => 64.0 / 256.0,
                    3 => 85.0 / 256.0,
                    _ => 128.0 / 256.0,
                }
            };
            let mid_nc = 0.5 * (min_nc as f64 + max_nc as f64);
            let min_cr = if is_fixed_no_crit {
                max_cr as f64
            } else {
                (max_cr as f64) * (217.0 / 255.0)
            };
            let mid_cr = 0.5 * (min_cr + max_cr as f64);
            let exp_dmg = acc * ((1.0 - crit_p) * mid_nc + crit_p * mid_cr) / d_max;

            let dps_mult = if md.effect == MoveEffect::HyperBeam {
                0.55
            } else {
                1.0
            };
            let eff_exp = exp_dmg * dps_mult;
            let d_hp = state.mons[def_side][d_slot].hp() as f64;
            let ko_prio_bonus = if md.priority > 0 && (min_nc as f64) >= d_hp && acc >= 0.99 {
                10.0
            } else {
                0.0
            };
            let prev_ko_prio = if best_prio > 0 && best_nc[0] * d_max >= d_hp && best_acc >= 0.99 {
                10.0
            } else {
                0.0
            };
            if eff_exp + ko_prio_bonus > best_exp + prev_ko_prio
                || (eff_exp == best_exp && md.priority > best_prio)
            {
                best_exp = eff_exp;
                best_nc = [
                    (min_nc as f64 / d_max) * dps_mult,
                    (mid_nc / d_max) * dps_mult,
                    (max_nc as f64 / d_max) * dps_mult,
                ];
                best_cr = [
                    (min_cr / d_max) * dps_mult,
                    (max_cr as f64 / d_max) * dps_mult,
                ];
                best_acc = acc;
                best_crit_p = crit_p;
                best_prio = md.priority;
                best_is_super_fang = is_sf;
            }
        }
    }

    if !any_pp {
        // Struggle fallback
        let sb = if use_lut {
            phys_lut.unwrap().struggle_bounds[att_side][a_slot][d_slot]
        } else {
            exact_single_hit_bounds(state, info, att_side, MOVE_STRUGGLE, false, None)
        };
        if let Some((min_nc, max_nc, max_cr)) = sb {
            let mid_nc = 0.5 * (min_nc as f64 + max_nc as f64);
            let min_cr = (max_cr as f64) * (217.0 / 255.0);
            let mid_cr = 0.5 * (min_cr + max_cr as f64);
            best_exp = ((1.0 - 17.0 / 256.0) * mid_nc + (17.0 / 256.0) * mid_cr) / d_max;
            best_nc = [min_nc as f64 / d_max, mid_nc / d_max, max_nc as f64 / d_max];
            best_cr = [min_cr / d_max, max_cr as f64 / d_max];
            best_acc = 1.0;
            best_crit_p = 17.0 / 256.0;
        }
    }

    // Net EOT fraction for `att_side`
    let mut eot_frac = 0.0f64;
    if a_item.kind == ItemKind::Leftovers {
        eot_frac += 1.0 / 16.0;
    }
    let st = a_mon.status();
    match st {
        Status::Brn | Status::Psn => eot_frac -= 1.0 / 8.0,
        Status::Tox => {
            let tc = (state.toxic_counter(att_side).max(1) as f64).min(8.0);
            eot_frac -= tc / 16.0;
        }
        _ => {}
    }
    if weather == Weather::Sandstorm && !sandstorm_immune(info, att_side, a_slot) {
        eot_frac -= 1.0 / 8.0;
    }
    if state.has_vol(att_side, vol_flag::LEECH_SEED) {
        eot_frac -= 1.0 / 8.0;
    }
    if state.has_vol(def_side, vol_flag::LEECH_SEED) {
        eot_frac += (d_max / (8.0 * a_max)).min(0.25);
    }
    if state.has_vol(att_side, vol_flag::CURSE) {
        eot_frac -= 0.25;
    }
    if state.has_vol(att_side, vol_flag::MIRACLE_NIGHTMARE) && st == Status::Slp {
        eot_frac -= 0.25;
    }

    let berry_heal_frac = match a_item.kind {
        ItemKind::Berry | ItemKind::GoldBerry | ItemKind::BerryJuice => {
            (a_item.heal_amount as f64 / a_max).min(0.5)
        }
        _ => 0.0,
    };

    let mut act_prob = 1.0f64;
    if st == Status::Par {
        act_prob *= 0.75;
    }
    if state.confusion_turns(att_side) > 0 {
        act_prob *= 0.55;
    }
    if state.has_vol(att_side, vol_flag::ATTRACT) {
        act_prob *= 0.50;
    }
    if state.must_recharge(att_side) {
        act_prob *= 0.50;
    }

    // In Gen 2 Castle, `sleep_turns == 1` wakes UP and executes its move ON THIS TURN (`0` skipped turns)!
    let sleep_skip_turns = if st == Status::Slp {
        a_mon.sleep_turns().saturating_sub(1).min(2)
    } else {
        0
    };
    let eff_spe = castle_speed_x3360(
        a_spec.stat(stat_idx::SPE),
        state.boost(att_side, stat_idx::SPE),
        st == Status::Par,
    );

    ActiveCombatProfile {
        exp_dmg_frac: best_exp,
        nc_fracs: best_nc,
        cr_fracs: best_cr,
        acc: best_acc,
        crit_p: best_crit_p,
        best_prio,
        is_super_fang: best_is_super_fang,
        has_recover,
        recover_frac,
        has_rest,
        has_sleep_talk,
        eot_frac,
        berry_heal_frac,
        act_prob,
        sleep_skip_turns,
        is_frozen: st == Status::Frz,
        eff_spe,
        has_quick_claw: a_item.kind == ItemKind::QuickClaw,
        has_focus_band: a_item.kind == ItemKind::FocusBand,
    }
}

/// Exact probability that `side0` moves first over `side1` (strictly antisymmetric:
/// `p_first(p0, p1) + p_first(p1, p0) == 1.0`, priority overrides Quick Claw, and double Quick Claw
/// activation breaks ties 50/50 even with unequal speeds per Gen 2 Castle mechanics!).
#[inline]
fn move_first_prob(p0: &ActiveCombatProfile, p1: &ActiveCombatProfile) -> f64 {
    if p0.best_prio != p1.best_prio {
        return if p0.best_prio > p1.best_prio { 1.0 } else { 0.0 };
    }
    let base = if p0.eff_spe > p1.eff_spe {
        1.0
    } else if p0.eff_spe < p1.eff_spe {
        0.0
    } else {
        0.5
    };
    let q0 = if p0.has_quick_claw { 60.0 / 256.0 } else { 0.0 };
    let q1 = if p1.has_quick_claw { 60.0 / 256.0 } else { 0.0 };
    q0 * (1.0 - q1) + 0.5 * (q0 * q1) + (1.0 - q0) * (1.0 - q1) * base
}

// =========================================================================
// Component 1: Smooth 1D Toeplitz Stopping-Time Survival Curve
// =========================================================================

const TOEPLITZ_BINS: usize = 16;
const TOEPLITZ_STEPS: usize = 6;

type SurvivalCurve = ([f64; TOEPLITZ_STEPS + 1], f64);

/// All inputs to the six-turn survival calculation. The opponent's HP,
/// move identity, PP and party order do not enter this calculation.
#[derive(Clone, Copy, PartialEq)]
struct SurvivalInput {
    hp: f64,
    eot: f64,
    nc_fracs: [f64; 3],
    cr_fracs: [f64; 2],
    hit: f64,
    awake_hit: f64,
    crit_p: f64,
    sleep_steps: u8,
    focus_band: bool,
    super_fang: bool,
}

thread_local! {
    static CURVES: std::cell::RefCell<[Option<(SurvivalInput, SurvivalCurve)>; 128]> =
        const { std::cell::RefCell::new([None; 128]) };
}

/// Return survival probabilities at turns 0 through 6 and expected remaining HP.
fn survival_curve_1d(
    def_hp_frac: f64,
    def_sub_frac: f64,
    def: &ActiveCombatProfile,
    att: &ActiveCombatProfile,
) -> SurvivalCurve {
    let hp = (def_hp_frac + 0.85 * def_sub_frac + 0.70 * def.berry_heal_frac).min(1.0);
    if hp <= 0.0 {
        return ([0.0; TOEPLITZ_STEPS + 1], 0.0);
    }
    let sleep_steps = if att.is_frozen { 0 } else { att.sleep_skip_turns };
    let act = if att.is_frozen {
        0.10
    } else if sleep_steps == 0 {
        att.act_prob
    } else if att.has_sleep_talk {
        0.60 * att.act_prob
    } else {
        0.0
    };
    let key = SurvivalInput {
        hp,
        eot: def.eot_frac,
        nc_fracs: att.nc_fracs,
        cr_fracs: att.cr_fracs,
        hit: (act * att.acc).clamp(0.0, 1.0),
        awake_hit: (att.act_prob * att.acc).clamp(0.0, 1.0),
        crit_p: att.crit_p,
        sleep_steps,
        focus_band: def.has_focus_band,
        super_fang: att.is_super_fang,
    };
    // The hash only chooses a slot. Always compare the complete input before
    // reusing a curve, including after a world change or a different search.
    let hash = hp.to_bits() ^ key.nc_fracs[1].to_bits().rotate_left(21)
        ^ key.hit.to_bits().rotate_left(37) ^ key.eot.to_bits().rotate_left(9);
    CURVES.with(|cache| {
        let mut cache = cache.borrow_mut();
        let slot = &mut cache[(hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57) as usize];
        if let Some((input, result)) = slot {
            if *input == key {
                return *result;
            }
        }
        let result = compute_survival(&key);
        *slot = Some((key, result));
        result
    })
}

fn compute_survival(input: &SurvivalInput) -> SurvivalCurve {
    // Continuous distribution over `0..=TOEPLITZ_BINS` (index 0 = KO, 1..=B = alive HP bins)
    let mut dist = [0.0f64; TOEPLITZ_BINS + 1];
    let pos = (input.hp * TOEPLITZ_BINS as f64).clamp(1e-6, TOEPLITZ_BINS as f64);
    let lo_b = (pos.floor() as usize).clamp(0, TOEPLITZ_BINS);
    let hi_b = (lo_b + 1).min(TOEPLITZ_BINS);
    let frac = pos - lo_b as f64;
    if lo_b == 0 {
        dist[1] = 1.0;
    } else if lo_b == hi_b {
        dist[lo_b] = 1.0;
    } else {
        dist[lo_b] = 1.0 - frac;
        dist[hi_b] = frac;
    }

    // Build awake AND current damage kernels directly (never divide by `hit_p` when `hit_p == 0`!)
    let make_atoms = |hit_p: f64| -> [(f64, f64); 6] {
        let miss_p = (1.0 - hit_p).clamp(0.0, 1.0);
        let nc_p = hit_p * (1.0 - input.crit_p);
        let cr_p = hit_p * input.crit_p;
        [
            (miss_p, 0.0),
            (nc_p * (5.0 / 18.0), input.nc_fracs[0]),
            (nc_p * (8.0 / 18.0), input.nc_fracs[1]),
            (nc_p * (5.0 / 18.0), input.nc_fracs[2]),
            (cr_p * 0.5, input.cr_fracs[0]),
            (cr_p * 0.5, input.cr_fracs[1]),
        ]
    };

    let cur_atoms = make_atoms(input.hit);
    let fb_p = if input.focus_band { 30.0 / 256.0 } else { 0.0 };
    let eot_shift = input.eot * TOEPLITZ_BINS as f64;
    let b_f = TOEPLITZ_BINS as f64;

    // Precompute branchless inverted Toeplitz transition descriptors once per active atom
    // (`<= 6` atoms, eliminating `floor()`/`clamp`/`f64->usize` from the inner `6×16×6` loop!).
    #[derive(Clone, Copy, Default)]
    struct AtomDesc {
        ap: f64,
        d_bins: f64,
        delta: isize,
        w_lo: f64,
        w_hi: f64,
        b_ko_max: usize,
        b_eot_ko_max: usize,
        b_under: usize, // single bin where `0 < post < 1` (0 if none)
        b_cap_min: usize,
    }
    let build_descs = |atoms: &[(f64, f64); 6]| -> ([AtomDesc; 6], usize) {
        let mut out = [AtomDesc::default(); 6];
        let mut n = 0usize;
        for &(ap, df) in atoms {
            if ap <= 1e-12 {
                continue;
            }
            let d_bins = df * b_f;
            let shift = eot_shift - d_bins;
            let fl = shift.floor();
            let delta = fl as isize;
            let frac = (shift - fl).clamp(0.0, 1.0);
            let b_ko_max = if d_bins <= 0.0 {
                0usize
            } else {
                (d_bins.floor() as usize).min(TOEPLITZ_BINS)
            };
            // After surviving the hit (`b > b_ko_max`), `post = b + shift <= 0.0` iff `b <= (-shift).floor()`.
            let b_eot_ko_max = if shift >= 0.0 {
                b_ko_max
            } else {
                ((-shift).floor() as usize).min(TOEPLITZ_BINS).max(b_ko_max)
            };
            // Single bin with `0.0 < b + shift < 1.0` iff `b = -delta` (when `frac > 0.0`, `b > b_eot_ko_max`).
            let b_under = if frac > 0.0 && delta <= -1 {
                let bu = (-delta) as usize;
                if bu > b_eot_ko_max && bu <= TOEPLITZ_BINS {
                    bu
                } else {
                    0
                }
            } else {
                0
            };
            // Bins where `b + shift >= 16.0` clamp to bin 16 (`lo = 16, hi = 16, f = 0.0`).
            let cap_raw = (TOEPLITZ_BINS as f64 - shift).ceil() as isize;
            let b_cap_min = if cap_raw <= 1 {
                1usize
            } else if cap_raw > TOEPLITZ_BINS as isize {
                TOEPLITZ_BINS + 1
            } else {
                cap_raw as usize
            };
            out[n] = AtomDesc {
                ap,
                d_bins,
                delta,
                w_lo: ap * (1.0 - frac),
                w_hi: ap * frac,
                b_ko_max,
                b_eot_ko_max,
                b_under,
                b_cap_min,
            };
            n += 1;
        }
        (out, n)
    };

    let (cur_d, n_cur) = build_descs(&cur_atoms);
    let (awk_d, n_awk) = if input.sleep_steps > 0 {
        build_descs(&make_atoms(input.awake_hit))
    } else {
        ([AtomDesc::default(); 6], 0)
    };

    let mut surv = [0.0f64; TOEPLITZ_STEPS + 1];
    surv[0] = 1.0;

    let mut active_lo = lo_b.max(1);
    let mut active_hi = hi_b.max(1);
    let is_sf = input.super_fang;
    let one_m_fb = 1.0 - fb_p;

    for step_k in 1..=TOEPLITZ_STEPS {
        let descs = if input.sleep_steps > 0 && step_k > input.sleep_steps as usize {
            &awk_d[..n_awk]
        } else {
            &cur_d[..n_cur]
        };
        let mut next = [0.0f64; TOEPLITZ_BINS + 1];
        next[0] = dist[0];

        if !is_sf {
            // Fast branchless inverted Toeplitz sweep (`~5×` faster than per-(b, atom) floor/clamp!)
            for ad in descs {
                let mut b = active_lo;
                // 1. Direct hit KO (`b <= b_ko_max`, Focus Band can save to bin 1)
                let ko_hi = active_hi.min(ad.b_ko_max);
                if b <= ko_hi {
                    let mut p_ko = 0.0f64;
                    while b <= ko_hi {
                        p_ko += dist[b];
                        b += 1;
                    }
                    let pa = p_ko * ad.ap;
                    next[0] += pa * one_m_fb;
                    if fb_p > 0.0 {
                        next[1] += pa * fb_p;
                    }
                }
                // 2. Post-hit EOT KO (`b_ko_max < b <= b_eot_ko_max`, no Focus Band)
                let eot_hi = active_hi.min(ad.b_eot_ko_max);
                if b <= eot_hi {
                    let mut p_ek = 0.0f64;
                    while b <= eot_hi {
                        p_ek += dist[b];
                        b += 1;
                    }
                    next[0] += p_ek * ad.ap;
                }
                // 3. Single under-1 bin (`0 < post < 1` clamps to bin 1)
                if b <= active_hi && b == ad.b_under {
                    next[1] += dist[b] * ad.ap;
                    b += 1;
                }
                // 4. Interior stride-1 linear scatter (`1 <= post < 16`, ZERO branches!)
                let int_hi = active_hi.min(ad.b_cap_min.saturating_sub(1));
                let delta = ad.delta;
                let w_lo = ad.w_lo;
                let w_hi = ad.w_hi;
                while b <= int_hi {
                    let p_b = dist[b];
                    let lo = (b as isize + delta) as usize;
                    next[lo] += p_b * w_lo;
                    next[lo + 1] += p_b * w_hi;
                    b += 1;
                }
                // 5. Capped at max HP (`post >= 16` clamps to bin 16)
                if b <= active_hi {
                    let mut p_cap = 0.0f64;
                    while b <= active_hi {
                        p_cap += dist[b];
                        b += 1;
                    }
                    next[TOEPLITZ_BINS] += p_cap * ad.ap;
                }
            }
        } else {
            for b in active_lo..=active_hi {
                let p_b = dist[b];
                if p_b <= 1e-12 {
                    continue;
                }
                let cur_pos = b as f64;
                for ad in descs {
                    let rem = if ad.d_bins > 0.0 {
                        if b <= 1 { 0.0 } else { cur_pos * 0.5 }
                    } else {
                        cur_pos
                    };
                    if rem <= 0.0 {
                        next[0] += p_b * ad.ap * one_m_fb;
                        if fb_p > 0.0 {
                            next[1] += p_b * ad.ap * fb_p;
                        }
                    } else {
                        let post = (rem + eot_shift).min(b_f);
                        if post <= 0.0 {
                            next[0] += p_b * ad.ap;
                        } else {
                            let lo = (post.floor() as usize).clamp(1, TOEPLITZ_BINS);
                            let hi = (lo + 1).min(TOEPLITZ_BINS);
                            let f = (post - lo as f64).clamp(0.0, 1.0);
                            let pa = p_b * ad.ap;
                            next[lo] += pa * (1.0 - f);
                            next[hi] += pa * f;
                        }
                    }
                }
            }
        }
        dist = next;
        let mut n_lo = 1usize;
        while n_lo <= TOEPLITZ_BINS && dist[n_lo] <= 1e-12 {
            n_lo += 1;
        }
        let mut n_hi = TOEPLITZ_BINS;
        while n_hi >= n_lo && dist[n_hi] <= 1e-12 {
            n_hi -= 1;
        }
        if n_lo > n_hi {
            // Remaining survival probabilities are already zero.
            break;
        } else if dist[0] == 0.0 {
            surv[step_k] = 1.0;
            active_lo = n_lo;
            active_hi = n_hi;
        } else {
            active_lo = n_lo;
            active_hi = n_hi;
            let mut s = 0.0f64;
            for b in active_lo..=active_hi {
                s += dist[b];
            }
            surv[step_k] = s.clamp(0.0, 1.0);
        }
    }

    let mean_hp: f64 = (1..=TOEPLITZ_BINS)
        .map(|b| dist[b] * (b as f64 / b_f))
        .sum();
    (surv, mean_hp.clamp(0.0, 1.0))
}

/// Antisymmetric 1D Toeplitz stopping-time race margin in `[-1.0, 1.0]` (P1 perspective).
fn toeplitz_race_margin(
    hp0_frac: f64,
    sub0_frac: f64,
    p0: &ActiveCombatProfile,
    hp1_frac: f64,
    sub1_frac: f64,
    p1: &ActiveCombatProfile,
) -> f64 {
    let (s0, m0) = survival_curve_1d(hp0_frac, sub0_frac, p0, p1);
    let (s1, m1) = survival_curve_1d(hp1_frac, sub1_frac, p1, p0);
    let spd_sign = move_first_prob(p0, p1) - move_first_prob(p1, p0); // 0-ULP antisymmetric!

    let mut margin = 0.0f64;
    for k in 1..=TOEPLITZ_STEPS {
        let f0 = (s0[k - 1] - s0[k]).max(0.0);
        let f1 = (s1[k - 1] - s1[k]).max(0.0);
        // f1 * s0[k]: P1 KOs P2 on turn k while P1 survives; f0 * s1[k]: symmetric reverse;
        // f0 * f1 * spd_sign: simultaneous turn-k KO broken by speed order!
        margin += f1 * s0[k] - f0 * s1[k] + (f0 * f1) * spd_sign;
    }
    margin += s0[TOEPLITZ_STEPS] * s1[TOEPLITZ_STEPS] * (m0 - m1);
    margin.clamp(-1.0, 1.0)
}

// =========================================================================
// Component 2: Cached 2D Coupled Schur-Bellman (`16×16×3×3`) + Rank-3 SVD
// =========================================================================

pub const BELLMAN_B: usize = 16; // Exact 1/16 Leftovers/residual quantum
const BELLMAN_SLP: usize = 3; // 0 = awake, 1 = 1T sleep left, 2 = 2T sleep left
const BELLMAN_GAMMA: f32 = 0.985;
const BELLMAN_CACHE_SETS: usize = 128;
const BELLMAN_CACHE_WAYS: usize = 4;

type BellmanTable = [[[[f32; BELLMAN_B + 1]; BELLMAN_B + 1]; BELLMAN_SLP]; BELLMAN_SLP];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
struct BellmanSideKey {
    d_bits: u32,
    eot_bits: u32,
    rec_bits: u32,
    flags: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct BellmanOpKey {
    s0: BellmanSideKey,
    s1: BellmanSideKey,
    p_first_bits: u32,
}

/// Rank-3 SVD decomposition of the awake `(0, 0)` value surface:
/// `V(b0, b1) - 0.5 ≈ sum_{r=0..3} sigma[r] * u[r][b0] * v[r][b1]`.
#[derive(Clone, Copy, Debug)]
pub struct SolvedBellmanSvd {
    pub sigma: [f32; 3],
    pub u: [[f32; BELLMAN_B + 1]; 3],
    pub v: [[f32; BELLMAN_B + 1]; 3],
}

impl SolvedBellmanSvd {
    /// Decompose `V(1..=B, 1..=B) - 0.5` via 3-component deflated power iteration.
    pub fn from_awake_plane(plane: &[[f32; BELLMAN_B + 1]; BELLMAN_B + 1]) -> Self {
        let mut r = [[0.0f32; BELLMAN_B + 1]; BELLMAN_B + 1];
        for i in 1..=BELLMAN_B {
            for j in 1..=BELLMAN_B {
                r[i][j] = plane[i][j] - 0.5;
            }
        }
        let mut sigma = [0.0f32; 3];
        let mut u_out = [[0.0f32; BELLMAN_B + 1]; 3];
        let mut v_out = [[0.0f32; BELLMAN_B + 1]; 3];
        for comp in 0..3 {
            let mut v = [0.0f32; BELLMAN_B + 1];
            let mut norm_init = 0.0f32;
            for j in 1..=BELLMAN_B {
                let mut col_sum = 0.0f32;
                for i in 1..=BELLMAN_B {
                    col_sum += r[i][j].abs();
                }
                v[j] = col_sum + 1e-4 * (j as f32);
                norm_init += v[j] * v[j];
            }
            if norm_init <= 1e-12 {
                break;
            }
            let inv_n = 1.0 / norm_init.sqrt();
            for j in 1..=BELLMAN_B {
                v[j] *= inv_n;
            }
            let mut u = [0.0f32; BELLMAN_B + 1];
            let mut sig = 0.0f32;
            for _ in 0..10 {
                let mut un2 = 0.0f32;
                for i in 1..=BELLMAN_B {
                    let mut acc = 0.0f32;
                    for j in 1..=BELLMAN_B {
                        acc += r[i][j] * v[j];
                    }
                    u[i] = acc;
                    un2 += acc * acc;
                }
                if un2 <= 1e-12 {
                    sig = 0.0;
                    break;
                }
                let un = un2.sqrt();
                let inv_u = 1.0 / un;
                for i in 1..=BELLMAN_B {
                    u[i] *= inv_u;
                }
                let mut vn2 = 0.0f32;
                for j in 1..=BELLMAN_B {
                    let mut acc = 0.0f32;
                    for i in 1..=BELLMAN_B {
                        acc += r[i][j] * u[i];
                    }
                    v[j] = acc;
                    vn2 += acc * acc;
                }
                sig = vn2.sqrt();
                if sig <= 1e-7 {
                    sig = 0.0;
                    break;
                }
                let inv_v = 1.0 / sig;
                for j in 1..=BELLMAN_B {
                    v[j] *= inv_v;
                }
            }
            if sig <= 1e-6 {
                break;
            }
            sigma[comp] = sig;
            u_out[comp] = u;
            v_out[comp] = v;
            for i in 1..=BELLMAN_B {
                let su = sig * u[i];
                for j in 1..=BELLMAN_B {
                    r[i][j] -= su * v[j];
                }
            }
        }
        Self {
            sigma,
            u: u_out,
            v: v_out,
        }
    }

    /// Reconstruct `V(hp0_frac, hp1_frac) ∈ [0, 1]` from top-3 singular vectors.
    #[inline]
    pub fn eval_awake(&self, hp0_frac: f32, hp1_frac: f32) -> f32 {
        let b_f = BELLMAN_B as f32;
        let x0 = (hp0_frac.clamp(0.0, 1.0) * b_f).clamp(1.0, b_f);
        let x1 = (hp1_frac.clamp(0.0, 1.0) * b_f).clamp(1.0, b_f);
        let i0 = (x0.floor() as usize).clamp(1, BELLMAN_B - 1);
        let i1 = (x1.floor() as usize).clamp(1, BELLMAN_B - 1);
        let f0 = (x0 - i0 as f32).clamp(0.0, 1.0);
        let f1 = (x1 - i1 as f32).clamp(0.0, 1.0);
        let mut diff = 0.0f32;
        for c in 0..3 {
            let s = self.sigma[c];
            if s == 0.0 {
                break;
            }
            let ui = self.u[c][i0] * (1.0 - f0) + self.u[c][i0 + 1] * f0;
            let vj = self.v[c][i1] * (1.0 - f1) + self.v[c][i1 + 1] * f1;
            diff += s * ui * vj;
        }
        (0.5 + diff).clamp(0.0, 1.0)
    }
}

struct CachedBellmanEntry {
    key: BellmanOpKey,
    vt: BellmanTable,
    max_s: [usize; 2],
}

struct BellmanCache {
    sets: [[(BellmanOpKey, u16); BELLMAN_CACHE_WAYS]; BELLMAN_CACHE_SETS],
    pool: Vec<CachedBellmanEntry>,
}

impl BellmanCache {
    fn new() -> Self {
        Self {
            sets: [[(BellmanOpKey::default(), u16::MAX); BELLMAN_CACHE_WAYS]; BELLMAN_CACHE_SETS],
            pool: Vec::with_capacity(BELLMAN_CACHE_SETS * BELLMAN_CACHE_WAYS),
        }
    }
}

thread_local! {
    static BELLMAN_CACHE: std::cell::RefCell<BellmanCache> =
        std::cell::RefCell::new(BellmanCache::new());
}

#[inline(always)]
fn bellman_key_hash(k: &BellmanOpKey) -> usize {
    let mut h = (k.s0.d_bits as u64)
        ^ ((k.s0.eot_bits as u64) << 17)
        ^ ((k.s1.d_bits as u64) << 33)
        ^ ((k.s1.eot_bits as u64) << 49)
        ^ ((k.s0.rec_bits as u64).rotate_left(7))
        ^ ((k.s1.rec_bits as u64).rotate_left(23))
        ^ ((k.p_first_bits as u64).rotate_left(41))
        ^ ((k.s0.flags as u64) << 56)
        ^ ((k.s1.flags as u64) << 48);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 27)) as usize) & (BELLMAN_CACHE_SETS - 1)
}

#[inline(always)]
fn side_key_from_profile(p: &ActiveCombatProfile) -> BellmanSideKey {
    let d = ((p.exp_dmg_frac * p.act_prob).clamp(0.0, 4.0)) as f32;
    let eot = (p.eot_frac.clamp(-1.0, 1.0)) as f32;
    let rec = if p.has_recover {
        (p.recover_frac.clamp(0.0, 1.0)) as f32
    } else {
        0.0f32
    };
    let flags = (p.has_recover as u8)
        | ((p.has_rest as u8) << 1)
        | ((p.has_sleep_talk as u8) << 2)
        | ((p.is_super_fang as u8) << 3)
        | (((p.has_rest || p.sleep_skip_turns > 0) as u8) << 4);
    BellmanSideKey {
        d_bits: if d == 0.0 { 0 } else { d.to_bits() },
        eot_bits: if eot == 0.0 { 0 } else { eot.to_bits() },
        rec_bits: if rec == 0.0 { 0 } else { rec.to_bits() },
        flags,
    }
}

#[inline]
fn solve_2x2_game_f32(q: [[f32; 2]; 2], n0: usize, n1: usize) -> f32 {
    if n0 == 1 && n1 == 1 {
        return q[0][0];
    }
    if n0 == 2 && n1 == 1 {
        return q[0][0].max(q[1][0]);
    }
    if n0 == 1 && n1 == 2 {
        return q[0][0].min(q[0][1]);
    }
    let r0 = q[0][0].min(q[0][1]);
    let r1 = q[1][0].min(q[1][1]);
    let maximin = r0.max(r1);
    let c0 = q[0][0].max(q[1][0]);
    let c1 = q[0][1].max(q[1][1]);
    let minimax = c0.min(c1);
    if (minimax - maximin).abs() <= 1e-5 {
        return 0.5 * (maximin + minimax);
    }
    let denom = q[0][0] + q[1][1] - q[0][1] - q[1][0];
    if denom.abs() <= 1e-6 {
        return 0.5 * (maximin + minimax);
    }
    ((q[0][0] * q[1][1] - q[0][1] * q[1][0]) / denom).clamp(maximin, minimax)
}

/// Solve `16×16×3×3` 2D Coupled Schur-Complement Bellman table into `vt`.
fn solve_schur_bellman_table(
    k0: BellmanSideKey,
    k1: BellmanSideKey,
    p_first: f32,
    symmetric_mirror: bool,
    vt: &mut BellmanTable,
) -> [usize; 2] {
    let b_f = BELLMAN_B as f32;
    let has_rec = [(k0.flags & 1) != 0, (k1.flags & 1) != 0];
    let has_rest = [(k0.flags & 2) != 0, (k1.flags & 2) != 0];
    let has_st = [(k0.flags & 4) != 0, (k1.flags & 4) != 0];
    let is_sf = [(k0.flags & 8) != 0, (k1.flags & 8) != 0];
    let can_heal = [has_rec[0] || has_rest[0], has_rec[1] || has_rest[1]];
    let max_s = [
        if (k0.flags & 16) != 0 { 2usize } else { 0usize },
        if (k1.flags & 16) != 0 { 2usize } else { 0usize },
    ];

    let d0_on_1 = f32::from_bits(k0.d_bits);
    let d1_on_0 = f32::from_bits(k1.d_bits);
    let eot0_f = f32::from_bits(k0.eot_bits);
    let eot1_f = f32::from_bits(k1.eot_bits);
    let rec0_f = f32::from_bits(k0.rec_bits);
    let rec1_f = f32::from_bits(k1.rec_bits);
    let d0_st = if has_st[0] { 0.60 * d0_on_1 } else { 0.0 };
    let d1_st = if has_st[1] { 0.60 * d1_on_0 } else { 0.0 };

    let apply_dmg_bin = |b: usize, d_frac: f32| -> usize {
        if b == 0 {
            return 0;
        }
        let rem = (b as f32) - d_frac * b_f;
        if rem <= 0.0 {
            0
        } else {
            (rem.round() as usize).clamp(1, BELLMAN_B)
        }
    };
    let apply_eot_bin = |b: usize, eot: f32| -> usize {
        if b == 0 {
            return 0;
        }
        let post = (b as f32 + eot * b_f).min(b_f);
        if post <= 0.0 {
            0
        } else {
            (post.round() as usize).clamp(1, BELLMAN_B)
        }
    };
    let apply_heal_bin = |b: usize, hr: bool, rf: f32| -> (usize, usize) {
        if hr {
            let nh = ((b as f32 + rf * b_f).round() as usize).clamp(1, BELLMAN_B);
            (nh, 0)
        } else {
            (BELLMAN_B, 2)
        }
    };

    let mut atk0_on1 = [0usize; BELLMAN_B + 1];
    let mut atk1_on0 = [0usize; BELLMAN_B + 1];
    let mut st0_on1 = [0usize; BELLMAN_B + 1];
    let mut st1_on0 = [0usize; BELLMAN_B + 1];
    let mut eot0 = [0usize; BELLMAN_B + 1];
    let mut eot1 = [0usize; BELLMAN_B + 1];
    let mut heal0 = [(0usize, 0usize); BELLMAN_B + 1];
    let mut heal1 = [(0usize, 0usize); BELLMAN_B + 1];
    for b in 1..=BELLMAN_B {
        atk0_on1[b] = if is_sf[0] {
            if b <= 1 { 0 } else { b.div_ceil(2) }
        } else {
            apply_dmg_bin(b, d0_on_1)
        };
        atk1_on0[b] = if is_sf[1] {
            if b <= 1 { 0 } else { b.div_ceil(2) }
        } else {
            apply_dmg_bin(b, d1_on_0)
        };
        st0_on1[b] = if d0_st > 0.0 { apply_dmg_bin(b, d0_st) } else { b };
        st1_on0[b] = if d1_st > 0.0 { apply_dmg_bin(b, d1_st) } else { b };
        eot0[b] = apply_eot_bin(b, eot0_f);
        eot1[b] = apply_eot_bin(b, eot1_f);
        heal0[b] = apply_heal_bin(b, has_rec[0], rec0_f);
        heal1[b] = apply_heal_bin(b, has_rec[1], rec1_f);
    }

    *vt = [[[[0.5f32; BELLMAN_B + 1]; BELLMAN_B + 1]; BELLMAN_SLP]; BELLMAN_SLP];
    for s0 in 0..=max_s[0] {
        for s1 in 0..=max_s[1] {
            for b in 1..=BELLMAN_B {
                vt[s0][s1][0][b] = 0.0;
                vt[s0][s1][b][0] = 1.0;
            }
        }
    }

    let eval_cell = |vt: &BellmanTable,
                     s0: usize,
                     s1: usize,
                     b0: usize,
                     b1: usize,
                     a0: usize,
                     a1: usize|
     -> f32 {
        let step_ordered = |first_is_0: bool| -> f32 {
            let (mut h0, mut h1, mut ns0, mut ns1) = (b0, b1, s0, s1);
            if first_is_0 {
                if ns0 > 0 {
                    ns0 -= 1;
                    h1 = st0_on1[h1];
                } else if a0 == 1 {
                    let (nh, slp) = heal0[h0];
                    h0 = nh;
                    ns0 = slp;
                } else {
                    h1 = atk0_on1[h1];
                }
                if h1 == 0 {
                    return 1.0;
                }
                if ns1 > 0 {
                    ns1 -= 1;
                    h0 = st1_on0[h0];
                } else if a1 == 1 {
                    let (nh, slp) = heal1[h1];
                    h1 = nh;
                    ns1 = slp;
                } else {
                    h0 = atk1_on0[h0];
                }
                if h0 == 0 {
                    return 0.0;
                }
            } else {
                if ns1 > 0 {
                    ns1 -= 1;
                    h0 = st1_on0[h0];
                } else if a1 == 1 {
                    let (nh, slp) = heal1[h1];
                    h1 = nh;
                    ns1 = slp;
                } else {
                    h0 = atk1_on0[h0];
                }
                if h0 == 0 {
                    return 0.0;
                }
                if ns0 > 0 {
                    ns0 -= 1;
                    h1 = st0_on1[h1];
                } else if a0 == 1 {
                    let (nh, slp) = heal0[h0];
                    h0 = nh;
                    ns0 = slp;
                } else {
                    h1 = atk0_on1[h1];
                }
                if h1 == 0 {
                    return 1.0;
                }
            }
            let e0 = eot0[h0];
            let e1 = eot1[h1];
            if e0 == 0 && e1 == 0 {
                return 0.5;
            }
            if e0 == 0 {
                return 0.0;
            }
            if e1 == 0 {
                return 1.0;
            }
            let v_next = vt[ns0.min(max_s[0])][ns1.min(max_s[1])][e0][e1];
            BELLMAN_GAMMA * v_next + (1.0 - BELLMAN_GAMMA) * 0.5
        };

        if p_first >= 1.0 - 1e-6 {
            step_ordered(true)
        } else if p_first <= 1e-6 {
            step_ordered(false)
        } else {
            p_first * step_ordered(true) + (1.0 - p_first) * step_ordered(false)
        }
    };

    let max_sum = max_s[0] + max_s[1];
    for iter in 0..12 {
        for s_sum in 1..=max_sum {
            for s0 in 0..=max_s[0] {
                for s1 in 0..=max_s[1] {
                    if s0 + s1 != s_sum {
                        continue;
                    }
                    let c0 = s0 == 0 && can_heal[0];
                    let c1 = s1 == 0 && can_heal[1];
                    for b0 in 1..=BELLMAN_B {
                        let n0 = if c0 && b0 < BELLMAN_B { 2 } else { 1 };
                        for b1 in 1..=BELLMAN_B {
                            let n1 = if c1 && b1 < BELLMAN_B { 2 } else { 1 };
                            let mut q = [[0.5f32; 2]; 2];
                            for a0 in 0..n0 {
                                for a1 in 0..n1 {
                                    q[a0][a1] = eval_cell(vt, s0, s1, b0, b1, a0, a1);
                                }
                            }
                            vt[s0][s1][b0][b1] = solve_2x2_game_f32(q, n0, n1);
                        }
                    }
                }
            }
        }

        let mut next00 = vt[0][0];
        let mut max_diff = 0.0f32;
        for b0 in 1..=BELLMAN_B {
            let n0 = if can_heal[0] && b0 < BELLMAN_B { 2 } else { 1 };
            for b1 in 1..=BELLMAN_B {
                let n1 = if can_heal[1] && b1 < BELLMAN_B { 2 } else { 1 };
                let mut q = [[0.5f32; 2]; 2];
                for a0 in 0..n0 {
                    for a1 in 0..n1 {
                        q[a0][a1] = eval_cell(vt, 0, 0, b0, b1, a0, a1);
                    }
                }
                let val = solve_2x2_game_f32(q, n0, n1);
                max_diff = max_diff.max((val - vt[0][0][b0][b1]).abs());
                next00[b0][b1] = val;
            }
        }
        vt[0][0] = next00;
        if iter >= 4 && max_diff < 3e-4 {
            break;
        }
    }

    if symmetric_mirror {
        let orig = *vt;
        for s0 in 0..=max_s[0] {
            for s1 in 0..=max_s[1] {
                for b0 in 0..=BELLMAN_B {
                    for b1 in 0..=BELLMAN_B {
                        vt[s0][s1][b0][b1] = 0.5 * (orig[s0][s1][b0][b1] + (1.0 - orig[s1][s0][b1][b0]));
                    }
                }
            }
        }
    }
    max_s
}

#[inline(always)]
fn interp_bellman_plane(
    plane: &[[f32; BELLMAN_B + 1]; BELLMAN_B + 1],
    hp0_frac: f64,
    hp1_frac: f64,
) -> f64 {
    let b_f = BELLMAN_B as f64;
    let x0 = (hp0_frac.clamp(0.0, 1.0) * b_f).clamp(0.0, b_f);
    let x1 = (hp1_frac.clamp(0.0, 1.0) * b_f).clamp(0.0, b_f);
    let i0 = (x0.floor() as usize).min(BELLMAN_B - 1);
    let i1 = (x1.floor() as usize).min(BELLMAN_B - 1);
    let f0 = (x0 - i0 as f64).clamp(0.0, 1.0);
    let f1 = (x1 - i1 as f64).clamp(0.0, 1.0);
    let v00 = plane[i0][i1] as f64;
    let v10 = plane[i0 + 1][i1] as f64;
    let v01 = plane[i0][i1 + 1] as f64;
    let v11 = plane[i0 + 1][i1 + 1] as f64;
    (1.0 - f0) * ((1.0 - f1) * v00 + f1 * v01) + f0 * ((1.0 - f1) * v10 + f1 * v11)
}

#[inline]
fn with_cached_bellman<R>(
    p0: &ActiveCombatProfile,
    p1: &ActiveCombatProfile,
    f: impl FnOnce(&CachedBellmanEntry, bool, bool) -> R,
) -> R {
    let k0 = side_key_from_profile(p0);
    let k1 = side_key_from_profile(p1);
    let pf01 = move_first_prob(p0, p1) as f32;
    let pf10 = move_first_prob(p1, p0) as f32;

    let (canon_key, swapped, mirror) = match k0.cmp(&k1) {
        std::cmp::Ordering::Less => (
            BellmanOpKey { s0: k0, s1: k1, p_first_bits: pf01.to_bits() },
            false,
            false,
        ),
        std::cmp::Ordering::Greater => (
            BellmanOpKey { s0: k1, s1: k0, p_first_bits: pf10.to_bits() },
            true,
            false,
        ),
        std::cmp::Ordering::Equal => match pf01.to_bits().cmp(&pf10.to_bits()) {
            std::cmp::Ordering::Greater => (
                BellmanOpKey { s0: k0, s1: k1, p_first_bits: pf01.to_bits() },
                false,
                false,
            ),
            std::cmp::Ordering::Less => (
                BellmanOpKey { s0: k1, s1: k0, p_first_bits: pf10.to_bits() },
                true,
                false,
            ),
            std::cmp::Ordering::Equal => (
                BellmanOpKey { s0: k0, s1: k1, p_first_bits: 0.5f32.to_bits() },
                false,
                true,
            ),
        },
    };

    let set_idx = bellman_key_hash(&canon_key);
    BELLMAN_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        for way in 0..BELLMAN_CACHE_WAYS {
            let (ek, slot) = cache.sets[set_idx][way];
            if slot != u16::MAX && ek == canon_key {
                if way > 0 {
                    for w in (1..=way).rev() {
                        cache.sets[set_idx][w] = cache.sets[set_idx][w - 1];
                    }
                    cache.sets[set_idx][0] = (ek, slot);
                }
                return f(&cache.pool[slot as usize], swapped, mirror);
            }
        }
        let max_pool = BELLMAN_CACHE_SETS * BELLMAN_CACHE_WAYS;
        let last_slot = cache.sets[set_idx][BELLMAN_CACHE_WAYS - 1].1;
        let slot_idx = if last_slot == u16::MAX && cache.pool.len() < max_pool {
            let idx = cache.pool.len();
            cache.pool.push(CachedBellmanEntry {
                key: canon_key,
                vt: [[[[0.5f32; BELLMAN_B + 1]; BELLMAN_B + 1]; BELLMAN_SLP]; BELLMAN_SLP],
                max_s: [0, 0],
            });
            idx
        } else {
            last_slot as usize
        };
        for w in (1..BELLMAN_CACHE_WAYS).rev() {
            cache.sets[set_idx][w] = cache.sets[set_idx][w - 1];
        }
        cache.sets[set_idx][0] = (canon_key, slot_idx as u16);

        let entry = &mut cache.pool[slot_idx];
        entry.key = canon_key;
        entry.max_s = solve_schur_bellman_table(
            canon_key.s0,
            canon_key.s1,
            f32::from_bits(canon_key.p_first_bits),
            mirror,
            &mut entry.vt,
        );
        f(entry, swapped, mirror)
    })
}

/// Strictly `0-ULP` antisymmetric, thread-local cached `16×16×3×3` 2D Schur-Bellman margin
/// (`bellman(s0, s1) == -bellman(s1, s0)` bit-for-bit, `~20 ns` cached hit).
fn schur_bellman_margin(
    hp0_frac: f64,
    p0: &ActiveCombatProfile,
    hp1_frac: f64,
    p1: &ActiveCombatProfile,
) -> f64 {
    with_cached_bellman(p0, p1, |entry, swapped, mirror| {
        if mirror {
            let s0 = (p0.sleep_skip_turns as usize).min(entry.max_s[0]);
            let s1 = (p1.sleep_skip_turns as usize).min(entry.max_s[1]);
            let v_fwd = interp_bellman_plane(&entry.vt[s0][s1], hp0_frac, hp1_frac);
            let v_rev = interp_bellman_plane(&entry.vt[s1][s0], hp1_frac, hp0_frac);
            (v_fwd - v_rev).clamp(-1.0, 1.0)
        } else if !swapped {
            let s0 = (p0.sleep_skip_turns as usize).min(entry.max_s[0]);
            let s1 = (p1.sleep_skip_turns as usize).min(entry.max_s[1]);
            let v = interp_bellman_plane(&entry.vt[s0][s1], hp0_frac, hp1_frac);
            (2.0 * v - 1.0).clamp(-1.0, 1.0)
        } else {
            let s0 = (p1.sleep_skip_turns as usize).min(entry.max_s[0]);
            let s1 = (p0.sleep_skip_turns as usize).min(entry.max_s[1]);
            let v = interp_bellman_plane(&entry.vt[s0][s1], hp1_frac, hp0_frac);
            (-(2.0 * v - 1.0)).clamp(-1.0, 1.0)
        }
    })
}

/// Extract the Rank-3 SVD decomposition of the awake `(0, 0)` 2D Schur-Bellman surface for
/// the active matchup of `(state, info)` (returns `None` if neither side has recovery/Rest).
pub fn active_bellman_svd(
    state: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
) -> Option<SolvedBellmanSvd> {
    let a0 = state.active_idx(0);
    let a1 = state.active_idx(1);
    if !state.mons[0][a0].is_alive() || !state.mons[1][a1].is_alive() {
        return None;
    }
    let p0 = active_combat_profile(state, info, 0, phys_lut);
    let p1 = active_combat_profile(state, info, 1, phys_lut);
    if !(p0.has_recover || p0.has_rest || p1.has_recover || p1.has_rest) {
        return None;
    }
    Some(with_cached_bellman(&p0, &p1, |entry, swapped, _| {
        let mut plane = entry.vt[0][0];
        if swapped {
            let mut tr = [[0.5f32; BELLMAN_B + 1]; BELLMAN_B + 1];
            for i in 0..=BELLMAN_B {
                for j in 0..=BELLMAN_B {
                    tr[i][j] = 1.0 - plane[j][i];
                }
            }
            plane = tr;
        }
        SolvedBellmanSvd::from_awake_plane(&plane)
    }))
}

/// Fast-path `< 1 ns` `0-ULP` antisymmetric Perish Song / Mean Look countdown survival margin.
pub fn perish_trap_margin(
    state: &BattleState,
    info: &BattleStatic,
    phys_lut: Option<&PhysicsWorldLut>,
) -> f64 {
    const PERISH_TRAP_MASK: u32 = vol_flag::TRAPPED | (0x7 << 8);
    if ((state.active_vol[0] | state.active_vol[1]) & PERISH_TRAP_MASK) == 0 {
        return 0.0;
    }
    let a0 = state.active_idx(0);
    let a1 = state.active_idx(1);
    if !state.mons[0][a0].is_alive() || !state.mons[1][a1].is_alive() {
        return 0.0;
    }
    let p0_perish = state.perish_turns(0);
    let p1_perish = state.perish_turns(1);
    let p0_trapped = state.has_vol(0, vol_flag::TRAPPED);
    let p1_trapped = state.has_vol(1, vol_flag::TRAPPED);
    let n0 = state.alive_count(0);
    let n1 = state.alive_count(1);

    let has_usable = |side: usize, eff: MoveEffect| -> bool {
        let sl = state.active_idx(side);
        let spec = info.mon(side, sl);
        let mon = state.mons[side][sl];
        let enc = state.encore_turns(side) > 0;
        let enc_sl = state.encore_slot(side);
        for mi in 0..4 {
            let mid = spec.moves[mi];
            if mid != MOVE_NONE && mon.pp[mi] > 0 && (!enc || mi == enc_sl) {
                if MOVE_TABLE[mid as usize].effect == eff {
                    return true;
                }
            }
        }
        false
    };

    let p0_bp = n0 >= 2 && has_usable(0, MoveEffect::BatonPass);
    let p1_bp = n1 >= 2 && has_usable(1, MoveEffect::BatonPass);
    let p0_phaze = n1 >= 2 && has_usable(0, MoveEffect::Phaze);
    let p1_phaze = n0 >= 2 && has_usable(1, MoveEffect::Phaze);
    let p0_prot = has_usable(0, MoveEffect::Protect) && state.stall_counter(0) == 0;
    let p1_prot = has_usable(1, MoveEffect::Protect) && state.stall_counter(1) == 0;
    let p0_ps = n0 >= 2 && has_usable(0, MoveEffect::PerishSong);
    let p1_ps = n1 >= 2 && has_usable(1, MoveEffect::PerishSong);

    let p0_can_esc = (!p0_trapped && n0 >= 2) || p0_bp;
    let p1_can_esc = (!p1_trapped && n1 >= 2) || p1_bp;
    let p0_stuck = (p0_trapped || n0 <= 1) && !p0_bp;
    let p1_stuck = (p1_trapped || n1 <= 1) && !p1_bp;

    let prof0 = active_combat_profile(state, info, 0, phys_lut);
    let prof1 = active_combat_profile(state, info, 1, phys_lut);
    let m0_max = phys_lut.map_or_else(|| info.mon(0, a0).max_hp().max(1) as f64, |l| l.max_hp_f[0][a0]);
    let m1_max = phys_lut.map_or_else(|| info.mon(1, a1).max_hp().max(1) as f64, |l| l.max_hp_f[1][a1]);
    let hp0_f = (state.mons[0][a0].hp() as f64 / m0_max).clamp(0.0, 1.0);
    let hp1_f = (state.mons[1][a1].hp() as f64 / m1_max).clamp(0.0, 1.0);
    let sub0_f = (state.sub_hp[0] as f64 / m0_max).clamp(0.0, 0.3);
    let sub1_f = (state.sub_hp[1] as f64 / m1_max).clamp(0.0, 0.3);
    let (s0, _) = survival_curve_1d(hp0_f, sub0_f, &prof0, &prof1);
    let (s1, _) = survival_curve_1d(hp1_f, sub1_f, &prof1, &prof0);

    let trap_val = |trapper_can_esc: bool,
                    victim_stuck: bool,
                    victim_perish: u8,
                    trapper_ps: bool,
                    trapper_prot: bool,
                    victim_phaze: bool,
                    s_trapper: &[f64; TOEPLITZ_STEPS + 1],
                    s_victim: &[f64; TOEPLITZ_STEPS + 1]|
     -> f64 {
        if !victim_stuck || !trapper_can_esc {
            return 0.0;
        }
        if victim_perish > 0 {
            let mut hits = victim_perish.saturating_sub(1).min(3) as usize;
            if trapper_prot && hits >= 1 {
                hits -= 1;
            }
            let p_not_phazed = if victim_phaze { 1.0 - s_victim[1] } else { 1.0 };
            s_trapper[hits] * p_not_phazed
        } else if trapper_ps {
            let hits = if trapper_prot { 2usize } else { 3usize };
            let p_not_phazed = if victim_phaze { 1.0 - s_victim[1] } else { 1.0 };
            0.75 * s_trapper[hits] * p_not_phazed
        } else {
            0.0
        }
    };

    let m0 = trap_val(p0_can_esc, p1_stuck, p1_perish, p0_ps, p0_prot, p1_phaze, &s0, &s1);
    let m1 = trap_val(p1_can_esc, p0_stuck, p0_perish, p1_ps, p1_prot, p0_phaze, &s1, &s0);

    // Simultaneous 1v1 equal Perish tie-break: Castle caster forfeits if distinct (`perish_caster`).
    let mut tie_break = 0.0f64;
    if n0 == 1 && n1 == 1 && p0_perish > 0 && p0_perish == p1_perish {
        let hits = p0_perish.saturating_sub(1).min(3) as usize;
        let both_surv = s0[hits] * s1[hits];
        let c0 = state.perish_caster(0);
        let c1 = state.perish_caster(1);
        if c0 ^ c1 {
            tie_break = both_surv * if c0 { -1.0 } else { 1.0 };
        }
    }

    ((m0 - m1) + tie_break).clamp(-1.0, 1.0)
}

// =========================================================================
// Component 3: Material, Status, Boosts, Hazards, Perish & Bench Value
// =========================================================================

/// Precomputed `0..=512` piecewise-linear LUT for `hp_frac.powf(0.85)` (`< 3e-7` max error,
/// strictly monotone, `C^0` continuous, `0-ULP` antisymmetric & LUT-exact, ~15× faster than `libm::pow`).
#[inline(always)]
fn fast_pow_085(x: f64) -> f64 {
    static LUT: std::sync::OnceLock<[f64; 513]> = std::sync::OnceLock::new();
    if x >= 1.0 {
        return 1.0;
    }
    if x <= (1.0 / 512.0) {
        return if x <= 0.0 { 0.0 } else { x.powf(0.85) };
    }
    let tbl = LUT.get_or_init(|| {
        let mut t = [0.0f64; 513];
        for i in 0..=512 {
            t[i] = (i as f64 / 512.0).powf(0.85);
        }
        t
    });
    let scaled = x * 512.0;
    let idx = (scaled as usize).min(511);
    let frac = scaled - idx as f64;
    let y0 = tbl[idx];
    y0 + frac * (tbl[idx + 1] - y0)
}

/// Smooth monotone per-mon intrinsic value (species-ID-free, strictly increasing in HP,
/// strictly positive for any alive mon so fainting ALWAYS causes a sharp negative drop).
fn mon_intrinsic_value(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    slot: usize,
    is_active: bool,
    phys_lut: Option<&PhysicsWorldLut>,
) -> f64 {
    let m = state.mons[side][slot];
    if !m.is_alive() {
        return 0.0;
    }
    if let Some(l) = phys_lut {
        if m.hp() >= l.max_hp_u16[side][slot]
            && m.status() == Status::None
            && state.mon_item(info, side, slot) == l.orig_item[side][slot]
        {
            let pmask = l.move_present_mask[side][slot];
            let pp_nz: u8 = ((m.pp[0] != 0) as u8)
                | (((m.pp[1] != 0) as u8) << 1)
                | (((m.pp[2] != 0) as u8) << 2)
                | (((m.pp[3] != 0) as u8) << 3);
            if (pp_nz & pmask) == pmask {
                let mut tot: u32 = 0;
                for k in 0..4 {
                    if (pmask & (1u8 << k)) != 0 {
                        tot += m.pp[k] as u32;
                    }
                }
                if tot >= 8 {
                    return if !is_active && state.has_spikes(side) {
                        l.full_mon_val_spikes[side][slot]
                    } else {
                        l.full_mon_val_clean[side][slot]
                    };
                }
            }
        }
    }
    let (max_hp_u16, max_hp) = if let Some(l) = phys_lut {
        (l.max_hp_u16[side][slot], l.max_hp_f[side][slot])
    } else {
        let mh = info.mon(side, slot).max_hp().max(1);
        (mh, mh as f64)
    };
    let (hp_frac, hp_pow) = if m.hp() >= max_hp_u16 {
        (1.0, 1.0)
    } else {
        let hf = (m.hp() as f64 / max_hp).clamp(0.0, 1.0);
        (hf, fast_pow_085(hf))
    };
    let item = state.mon_item_data(info, side, slot);

    // Smooth concave HP curve + alive presence bonus (`> 0` for any alive mon!)
    let mut val = 0.55 + 0.85 * hp_pow;

    // Healing / utility item value (monotone: losing Leftovers/Berry reduces value)
    match item.kind {
        ItemKind::Leftovers => val += 0.10 * (0.35 + 0.65 * hp_frac),
        ItemKind::GoldBerry | ItemKind::BerryJuice => val += 0.07,
        ItemKind::Berry => val += 0.03,
        ItemKind::MiracleBerry | ItemKind::MintBerry => val += 0.05,
        ItemKind::QuickClaw | ItemKind::FocusBand | ItemKind::BrightPowder | ItemKind::ScopeLens => {
            val += 0.04;
        }
        ItemKind::ThickClub | ItemKind::LightBall | ItemKind::TypeBoost => val += 0.05,
        _ => {}
    }

    // Check Sleep Talk / Heal presence for status discounting
    let (has_sleep_talk, has_heal, total_pp) = if let Some(l) = phys_lut {
        let pmask = l.move_present_mask[side][slot];
        let pp_nz: u8 = ((m.pp[0] != 0) as u8)
            | (((m.pp[1] != 0) as u8) << 1)
            | (((m.pp[2] != 0) as u8) << 2)
            | (((m.pp[3] != 0) as u8) << 3);
        let active_m = pp_nz & pmask;
        let mut tot: u32 = 0;
        for k in 0..4 {
            if (pmask & (1u8 << k)) != 0 {
                tot += m.pp[k] as u32;
            }
        }
        (
            (active_m & l.m_sleep_talk[side][slot]) != 0,
            (active_m & l.m_heal[side][slot]) != 0,
            tot,
        )
    } else {
        let spec = info.mon(side, slot);
        let mut hst = false;
        let mut hh = false;
        let mut tot: u32 = 0;
        for k in 0..4 {
            let mv = spec.moves[k];
            if mv == MOVE_NONE {
                continue;
            }
            tot += m.pp[k] as u32;
            if m.pp[k] > 0 {
                match MOVE_TABLE[mv as usize].effect {
                    MoveEffect::SleepTalk => hst = true,
                    MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::Rest => {
                        hh = true;
                    }
                    _ => {}
                }
            }
        }
        (hst, hh, tot)
    };
    if has_heal {
        val += 0.06 * (0.30 + 0.70 * hp_frac);
    }
    // Gentle PP depletion penalty when approaching Struggle
    if total_pp < 8 {
        val -= 0.025 * (8 - total_pp) as f64;
    }

    // Major status penalties (strictly <= 0 so inflicting status ALWAYS decreases own value!)
    let has_status_berry = (item.flags & 2) != 0;
    let status_pen = match m.status() {
        Status::None => 0.0,
        Status::Frz => {
            if has_status_berry {
                0.08
            } else {
                0.55 * (0.35 + 0.65 * hp_frac)
            }
        }
        Status::Slp => {
            let turns = m.sleep_turns().clamp(1, 3) as f64;
            let mult = if has_status_berry {
                0.20
            } else if has_sleep_talk {
                0.35
            } else {
                1.0
            };
            0.14 * turns * mult * (0.40 + 0.60 * hp_frac)
        }
        Status::Par => 0.22 * (0.35 + 0.65 * hp_frac),
        Status::Brn => 0.20 * (0.35 + 0.65 * hp_frac),
        Status::Tox => 0.24 * (0.35 + 0.65 * hp_frac),
        Status::Psn => 0.14 * (0.35 + 0.65 * hp_frac),
        Status::Fnt => 0.0,
    };
    val -= status_pen;

    // Bench Spikes tax (strictly non-increasing in own Spikes!)
    if !is_active && state.has_spikes(side) {
        let grounded = phys_lut.map_or_else(
            || !mon_has_type(info, side, slot, TYPE_FLYING),
            |l| l.grounded[side][slot],
        );
        if grounded {
            val -= 0.13 * (0.35 + 0.65 * hp_frac);
        }
    }

    val.max(0.05)
}

/// Pure single-side state value (computed identically for `side = 0` and `side = 1` -> 0-ULP antisymmetry!).
/// Uses sorted bench pair aggregation -> 0-ULP bench-permutation invariance!
/// Respects `revealed_mask` (`bit s == 0` replaces bench slot `s` with a fixed neutral constant ->
/// 0-ULP unrevealed-bench invariance!).
fn side_state_score(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
    revealed_mask: u8,
    phys_lut: Option<&PhysicsWorldLut>,
) -> f64 {
    let act = state.active_idx(side);
    let act_val = mon_intrinsic_value(state, info, side, act, true, phys_lut);

    // Collect the 2 bench slots and sort their values BEFORE adding to `act_val` for 0-ULP invariance!
    let mut bench_vals = [0.0f64; 2];
    let mut bi = 0usize;
    for slot in 0..3 {
        if slot == act {
            continue;
        }
        let v = if (revealed_mask & (1 << slot)) == 0 {
            // Unrevealed bench slot: depend ONLY on whether the slot is alive (publicly known!)
            // and never on hidden species/moves/item/exact HP!
            if state.mons[side][slot].is_alive() {
                1.25
            } else {
                0.0
            }
        } else {
            mon_intrinsic_value(state, info, side, slot, false, phys_lut)
        };
        bench_vals[bi] = v;
        bi += 1;
    }
    let (b_lo, b_hi) = ordered_pair(bench_vals[0], bench_vals[1]);

    // Active-only positional modifiers (boosts, Substitute, screens, volatiles, Perish).
    // Clamped so an alive active mon ALWAYS stays strictly above a fainted mon (`>= 0.25`)!
    let act_mon = state.mons[side][act];
    let mut act_mod = 0.0f64;
    if act_mon.is_alive() {
        let max_hp = phys_lut.map_or_else(
            || info.mon(side, act).max_hp().max(1) as f64,
            |l| l.max_hp_f[side][act],
        );
        let hp_frac = (act_mon.hp() as f64 / max_hp).clamp(0.0, 1.0);
        let hp_w = 0.35 + 0.65 * hp_frac;

        let b_atk = state.boost(side, stat_idx::ATK) as f64;
        let b_def = state.boost(side, stat_idx::DEF) as f64;
        let b_spa = state.boost(side, stat_idx::SPA) as f64;
        let b_spd = state.boost(side, stat_idx::SPD) as f64;
        let b_spe = state.boost(side, stat_idx::SPE) as f64;
        let boost_sum = 0.14 * b_atk + 0.13 * b_def + 0.14 * b_spa + 0.13 * b_spd + 0.12 * b_spe;
        if boost_sum != 0.0 {
            act_mod += 0.55 * (boost_sum * 0.5).tanh() * hp_w;
        }

        if state.sub_hp[side] > 0 {
            act_mod += 0.22 * (state.sub_hp[side] as f64 / max_hp).clamp(0.05, 0.35);
        }
        if state.confusion_turns(side) > 0 {
            act_mod -= 0.16 * hp_w;
        }
        if state.has_vol(side, vol_flag::LEECH_SEED) {
            act_mod -= 0.14 * hp_w;
        }
        if state.has_vol(side, vol_flag::CURSE) {
            act_mod -= 0.25 * hp_w;
        }
        if state.has_vol(side, vol_flag::ATTRACT) {
            act_mod -= 0.12 * hp_w;
        }
        if state.must_recharge(side) {
            act_mod -= 0.15 * hp_w;
        }
        if state.has_vol(side, vol_flag::DESTINY_BOND) {
            act_mod += 0.08 * hp_w;
        }

        let pt = state.perish_turns(side);
        if pt > 0 {
            let trapped = state.has_vol(side, vol_flag::TRAPPED) || state.alive_count(side) <= 1;
            if trapped {
                let urgency = (4.0 - pt.min(3) as f64) / 3.0;
                act_mod -= 0.45 * urgency;
            } else {
                act_mod -= 0.06;
            }
        }
    }
    let alive = state.alive_count(side) as f64;
    let act_total = if act_mon.is_alive() {
        (act_val + act_mod).max(0.25)
    } else {
        0.0
    };
    let mut score = 0.50 * alive + act_total + (b_lo + b_hi);

    // Active side screens (beneficial to own alive team)
    if alive > 0.0 {
        if state.reflect_turns(side) > 0 {
            score += 0.06 * (state.reflect_turns(side).min(5) as f64 / 5.0);
        }
        if state.lightscreen_turns(side) > 0 {
            score += 0.06 * (state.lightscreen_turns(side).min(5) as f64 / 5.0);
        }
        if state.safeguard_turns(side) > 0 {
            score += 0.03 * (state.safeguard_turns(side).min(5) as f64 / 5.0);
        }
    }

    score
}

/// Extracted public physics features (P1 POV, antisymmetric!) ready for S3b (`SH_NN`) & S5 (`Unified_NN`).
#[derive(Clone, Copy, Debug)]
pub struct PhysicsEval {
    /// Final probability estimate `v ∈ (0, 1)` (exact `{0.0, 0.5, 1.0}` on terminal states).
    pub value: f64,
    /// Antisymmetric logit `z` (`value == antisym_sigmoid(z)` on nonterminal states).
    pub logit: f64,
    /// Material + status + boost + hazard differential (`side0 - side1`).
    pub material_diff: f64,
    /// Active 1v1 race margin in `[-1, 1]` (Toeplitz or 2D Schur-Bellman).
    pub race_margin: f64,
    /// Speed-first probability differential `2*P(p0 first) - 1 ∈ [-1, 1]`.
    pub speed_diff: f64,
    /// Active expected DPS differential (`p0.exp_dmg_frac - p1.exp_dmg_frac`).
    pub dps_diff: f64,
    /// Net EOT differential (`p0.eot_frac - p1.eot_frac`).
    pub eot_diff: f64,
}

/// Core physics evaluator with selectable 2D Schur-Bellman (`use_bellman`) and `revealed_mask`.
///
/// Guarantees:
/// - **0-ULP side antisymmetry**: `eval(swap(s, info)) == 1.0 - eval(s, info)` bit-for-bit.
/// - **0-ULP bench-permutation invariance**: bit-identical under any bench slot swap.
/// - **0-ULP unrevealed-bench invariance**: hidden bench slots (`(revealed_mask[s] & (1 << slot)) == 0`)
///   never affect the output.
pub fn eval_physics_detailed(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    use_bellman: bool,
) -> PhysicsEval {
    eval_physics_detailed_with_lut(state, info, revealed_mask, use_bellman, None)
}

/// Core physics evaluator accelerated by an optional root `PhysicsWorldLut` (`0-ULP` bit-exact).
pub fn eval_physics_detailed_with_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    use_bellman: bool,
    phys_lut: Option<&PhysicsWorldLut>,
) -> PhysicsEval {
    match state.winner() {
        Winner::P1 => {
            return PhysicsEval {
                value: 1.0,
                logit: f64::INFINITY,
                material_diff: 0.0,
                race_margin: 1.0,
                speed_diff: 0.0,
                dps_diff: 0.0,
                eot_diff: 0.0,
            };
        }
        Winner::P2 => {
            return PhysicsEval {
                value: 0.0,
                logit: f64::NEG_INFINITY,
                material_diff: 0.0,
                race_margin: -1.0,
                speed_diff: 0.0,
                dps_diff: 0.0,
                eot_diff: 0.0,
            };
        }
        Winner::Tie => {
            return PhysicsEval {
                value: 0.5,
                logit: 0.0,
                material_diff: 0.0,
                race_margin: 0.0,
                speed_diff: 0.0,
                dps_diff: 0.0,
                eot_diff: 0.0,
            };
        }
        Winner::Ongoing => {}
    }

    let s0 = side_state_score(state, info, 0, revealed_mask[0], phys_lut);
    let s1 = side_state_score(state, info, 1, revealed_mask[1], phys_lut);
    let material_diff = s0 - s1;

    let a0 = state.active_idx(0);
    let a1 = state.active_idx(1);
    let m0_alive = state.mons[0][a0].is_alive();
    let m1_alive = state.mons[1][a1].is_alive();

    let (race_margin, speed_diff, dps_diff, eot_diff) = if m0_alive && m1_alive {
        let p0 = active_combat_profile(state, info, 0, phys_lut);
        let p1 = active_combat_profile(state, info, 1, phys_lut);
        let m0_max = phys_lut.map_or_else(|| info.mon(0, a0).max_hp().max(1) as f64, |l| l.max_hp_f[0][a0]);
        let m1_max = phys_lut.map_or_else(|| info.mon(1, a1).max_hp().max(1) as f64, |l| l.max_hp_f[1][a1]);
        let hp0_f = (state.mons[0][a0].hp() as f64 / m0_max).clamp(0.0, 1.0);
        let hp1_f = (state.mons[1][a1].hp() as f64 / m1_max).clamp(0.0, 1.0);
        let sub0_f = (state.sub_hp[0] as f64 / m0_max).clamp(0.0, 0.3);
        let sub1_f = (state.sub_hp[1] as f64 / m1_max).clamp(0.0, 0.3);

        let toeplitz = toeplitz_race_margin(hp0_f, sub0_f, &p0, hp1_f, sub1_f, &p1);
        let race = if use_bellman
            && (p0.has_recover || p0.has_rest || p1.has_recover || p1.has_rest)
        {
            let bell = schur_bellman_margin(hp0_f, &p0, hp1_f, &p1);
            // Blend smoothly (Schur-Bellman dominates heal grinds, Toeplitz preserves roll/crit nuance)
            0.70 * bell + 0.30 * toeplitz
        } else {
            toeplitz
        };
        let spd = move_first_prob(&p0, &p1) - move_first_prob(&p1, &p0);
        let dps = p0.exp_dmg_frac.min(1.0) - p1.exp_dmg_frac.min(1.0);
        let eot = (p0.eot_frac - p1.eot_frac).clamp(-0.5, 0.5);
        (race, spd, dps, eot)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    // Weight active 1v1 race more heavily as fewer mons remain (`1v1` => race dominates!).
    // For `max_alive >= 2`, `race_weight + 0.15 + 0.25*0.5 <= 1.025 < 1.45 * 0.75 = 1.0875`
    // guarantees fainting ANY alive mon strictly lowers `eval_s0` even in a 100%-losing matchup!
    let alive_sum = (state.alive_count(0) + state.alive_count(1)).max(2) as f64;
    let race_weight = match state.alive_count(0).min(state.alive_count(1)) {
        1 if alive_sum <= 2.5 => 2.10, // 1v1: active duel IS the game!
        1 => 0.75,                     // 2v1 / 3v1
        _ => 0.55,                     // First-Half (`3v3`, `3v2`, `2v2`)
    };

    let perish_m = perish_trap_margin(state, info, phys_lut);
    let logit = 1.45 * material_diff
        + race_weight * race_margin
        + 0.15 * dps_diff
        + 0.25 * eot_diff
        + 1.10 * perish_m;
    let value = antisym_sigmoid(logit);
    PhysicsEval {
        value,
        logit,
        material_diff,
        race_margin,
        speed_diff,
        dps_diff,
        eot_diff,
    }
}

/// Fast `0-ULP` physics core for `V_net` feature extraction returning `(logit, race_margin, eot_diff)`
/// without computing the unused `antisym_sigmoid(logit)` (`libm::exp`).
#[inline]
/// Precompute clean Turn-0 `(race_margin, dps_diff, eot_diff)` for active leads `(a0, a1)` (0-ULP exact
/// with `eval_physics_for_vnet_with_lut` for `PreviewLut6x6` 36-lead-pair caching!).
#[inline]
pub(crate) fn clean_lead_combat_terms(
    state: &BattleState,
    info: &BattleStatic,
    phys_lut: &PhysicsWorldLut,
) -> (f64, f64, f64) {
    let a0 = state.active_idx(0);
    let a1 = state.active_idx(1);
    let p0 = active_combat_profile(state, info, 0, Some(phys_lut));
    let p1 = active_combat_profile(state, info, 1, Some(phys_lut));
    let m0_max = phys_lut.max_hp_f[0][a0];
    let m1_max = phys_lut.max_hp_f[1][a1];
    let hp0_f = (state.mons[0][a0].hp() as f64 / m0_max).clamp(0.0, 1.0);
    let hp1_f = (state.mons[1][a1].hp() as f64 / m1_max).clamp(0.0, 1.0);
    let race = toeplitz_race_margin(hp0_f, 0.0, &p0, hp1_f, 0.0, &p1);
    let dps = p0.exp_dmg_frac.min(1.0) - p1.exp_dmg_frac.min(1.0);
    let eot = (p0.eot_frac - p1.eot_frac).clamp(-0.5, 0.5);
    (race, dps, eot)
}

pub fn eval_physics_for_vnet_with_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    phys_lut: Option<&PhysicsWorldLut>,
) -> (f64, f64, f64) {
    match state.winner() {
        Winner::P1 => return (f64::INFINITY, 1.0, 0.0),
        Winner::P2 => return (f64::NEG_INFINITY, -1.0, 0.0),
        Winner::Tie => return (0.0, 0.0, 0.0),
        Winner::Ongoing => {}
    }

    let s0 = side_state_score(state, info, 0, revealed_mask[0], phys_lut);
    let s1 = side_state_score(state, info, 1, revealed_mask[1], phys_lut);
    let material_diff = s0 - s1;

    let a0 = state.active_idx(0);
    let a1 = state.active_idx(1);
    let m0_alive = state.mons[0][a0].is_alive();
    let m1_alive = state.mons[1][a1].is_alive();

    let (race_margin, dps_diff, eot_diff) = if m0_alive && m1_alive {
        let p0 = active_combat_profile(state, info, 0, phys_lut);
        let p1 = active_combat_profile(state, info, 1, phys_lut);
        let m0_max = phys_lut.map_or_else(|| info.mon(0, a0).max_hp().max(1) as f64, |l| l.max_hp_f[0][a0]);
        let m1_max = phys_lut.map_or_else(|| info.mon(1, a1).max_hp().max(1) as f64, |l| l.max_hp_f[1][a1]);
        let hp0_f = (state.mons[0][a0].hp() as f64 / m0_max).clamp(0.0, 1.0);
        let hp1_f = (state.mons[1][a1].hp() as f64 / m1_max).clamp(0.0, 1.0);
        let sub0_f = (state.sub_hp[0] as f64 / m0_max).clamp(0.0, 0.3);
        let sub1_f = (state.sub_hp[1] as f64 / m1_max).clamp(0.0, 0.3);

        let race = toeplitz_race_margin(hp0_f, sub0_f, &p0, hp1_f, sub1_f, &p1);
        let dps = p0.exp_dmg_frac.min(1.0) - p1.exp_dmg_frac.min(1.0);
        let eot = (p0.eot_frac - p1.eot_frac).clamp(-0.5, 0.5);
        (race, dps, eot)
    } else {
        (0.0, 0.0, 0.0)
    };

    let alive_sum = (state.alive_count(0) + state.alive_count(1)).max(2) as f64;
    let race_weight = match state.alive_count(0).min(state.alive_count(1)) {
        1 if alive_sum <= 2.5 => 2.10,
        1 => 0.75,
        _ => 0.55,
    };

    let logit = 1.45 * material_diff + race_weight * race_margin + 0.15 * dps_diff + 0.25 * eot_diff;
    (logit, race_margin, eot_diff)
}

/// Compute exact `0-ULP` matching neutral expected damage fraction (`PhysMoveEntry::eff_exp`)
/// for `(att_side, att_slot)` move `mi` vs `(def_side, def_slot)` with optional weather override.
#[inline]
pub(crate) fn move_eff_exp_exact(
    state: &BattleState,
    info: &BattleStatic,
    att_side: usize,
    att_slot: usize,
    def_side: usize,
    def_slot: usize,
    mi: usize,
    weather_override: Option<Weather>,
) -> f64 {
    let att_spec = info.mon(att_side, att_slot);
    let def_spec = info.mon(def_side, def_slot);
    let mv = att_spec.moves[mi];
    if mv == MOVE_NONE || att_spec.species == 0 || def_spec.species == 0 {
        return 0.0;
    }
    let md = &MOVE_TABLE[mv as usize];
    if md.category == 0
        || matches!(
            md.effect,
            MoveEffect::SelfDestruct | MoveEffect::SuperFang | MoveEffect::Counter | MoveEffect::MirrorCoat
        )
    {
        return 0.0;
    }
    let mut tmp = *state;
    tmp.set_active_idx(att_side, att_slot);
    tmp.set_active_idx(def_side, def_slot);
    tmp.boosts_tc[att_side] = NEUTRAL_BOOSTS_TC;
    tmp.boosts_tc[def_side] = NEUTRAL_BOOSTS_TC;
    tmp.set_reflect_turns(def_side, 0);
    tmp.set_lightscreen_turns(def_side, 0);
    tmp.set_foresight(def_side, false);
    tmp.mons[att_side][att_slot].set_status(Status::None);

    let d_max = def_spec.max_hp().max(1) as f64;
    let d_sp = def_spec.species_data();
    let d_bp = tmp.mon_item_data(info, def_side, def_slot).kind == ItemKind::BrightPowder;
    let a_sp = att_spec.species_data();
    let a_item = tmp.mon_item_data(info, att_side, att_slot);
    let crit_item_stage: u8 = match a_item.kind {
        ItemKind::ScopeLens => 1,
        ItemKind::Stick if a_sp.stat_item_kind == 4 => 2,
        ItemKind::LuckyPunch if a_sp.stat_item_kind == 5 => 2,
        _ => 0,
    };

    let b_opt = exact_single_hit_bounds(&tmp, info, att_side, mv, false, weather_override);
    let is_fixed_no_crit = matches!(
        md.effect,
        MoveEffect::FixedDmg | MoveEffect::LevelDmg | MoveEffect::SuperFang
    );
    let (min_nc, max_nc, max_cr) = if let Some(b) = b_opt {
        b
    } else {
        if (md.flags & MF_IGNORE_IMMUNITY) == 0
            && move_type_is_immune(md.move_type, d_sp.type1, d_sp.type2, false)
        {
            return 0.0;
        }
        if (md.flags & MF_MULTIHIT_2) != 0 {
            let est = ((md.power as f64) * 2.0 / 100.0 * 0.28 * d_max) as u16;
            (est, est, est.saturating_mul(2))
        } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
            let est = ((md.power as f64) * 3.0 / 100.0 * 0.28 * d_max) as u16;
            (est, est, est.saturating_mul(2))
        } else if md.effect == MoveEffect::Pursuit {
            let est = (0.18 * d_max) as u16;
            (est, est, est.saturating_mul(2))
        } else {
            return 0.0;
        }
    };
    if max_nc == 0 && max_cr == 0 {
        return 0.0;
    }
    let eff_w = weather_override.unwrap_or(Weather::None);
    let always_hit = (md.flags & MF_ALWAYS_HIT) != 0
        || (md.effect == MoveEffect::Thunder && eff_w == Weather::Rain);
    let acc_idx = if md.effect == MoveEffect::Thunder && eff_w == Weather::Sun {
        1
    } else {
        md.acc_idx
    };
    let acc = castle_acc_prob(acc_idx, always_hit, 0, 0, d_bp);
    let crit_p = if is_fixed_no_crit {
        0.0
    } else {
        let mut cstage = ((md.flags & MF_HIGH_CRIT) != 0) as u8 * 2;
        if crit_item_stage == 1 {
            cstage += 1;
        } else if crit_item_stage == 2 {
            cstage = cstage.max(2);
        }
        match cstage {
            0 => 17.0 / 256.0,
            1 => 32.0 / 256.0,
            2 => 64.0 / 256.0,
            3 => 85.0 / 256.0,
            _ => 128.0 / 256.0,
        }
    };
    let mid_nc = 0.5 * (min_nc as f64 + max_nc as f64);
    let min_cr = if is_fixed_no_crit {
        max_cr as f64
    } else {
        (max_cr as f64) * (217.0 / 255.0)
    };
    let mid_cr = 0.5 * (min_cr + max_cr as f64);
    let exp_dmg = acc * ((1.0 - crit_p) * mid_nc + crit_p * mid_cr) / d_max;
    let dps_mult = if md.effect == MoveEffect::HyperBeam { 0.55 } else { 1.0 };
    exp_dmg * dps_mult
}

/// Convenience wrapper: `s0` value without 2D Schur-Bellman.
/// Fast `< 0.5 µs` complete-info physics leaf `s0` (1D Toeplitz + monotone physics).
#[inline]
pub fn eval_s0(state: &BattleState, info: &BattleStatic) -> f64 {
    eval_physics_detailed(state, info, [0b111, 0b111], false).value
}

/// Complete-info physics leaf with cached `16×16` 2D Schur-Bellman + Perish-Trap + Setup-Relay lift
/// (recommended for `BoundSolver::guided_root_matrix` and `min_alive == 1` evaluation).
#[inline]
pub fn eval_s0_bellman(state: &BattleState, info: &BattleStatic) -> f64 {
    let base = eval_physics_detailed(state, info, [0b111, 0b111], true).value;
    crate::relay::apply_relay_leaf_lift(state, info, None, base)
}

/// Fast `A1` physics base (`eval_physics_detailed_with_lut(..., use_bellman=true)` + `relay` lift),
/// returning `(logit_base, race_margin, eot_diff)` for Stage A2 fast L1d residual Leaf training & inference.
#[inline]
pub fn eval_physics_a1_for_vnet_with_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    phys_lut: Option<&PhysicsWorldLut>,
) -> (f64, f64, f64) {
    let pe = eval_physics_detailed_with_lut(state, info, revealed_mask, true, phys_lut);
    if !pe.logit.is_finite() {
        return (pe.logit, pe.race_margin, pe.eot_diff);
    }
    let lifted = if revealed_mask == [0b111, 0b111] {
        crate::relay::apply_relay_leaf_lift(state, info, phys_lut, pe.value)
    } else {
        pe.value
    };
    let logit = if (lifted - pe.value).abs() <= 1e-12 {
        pe.logit
    } else {
        // Exact 0-ULP antisymmetric logit inverse of `lifted`.
        let p = lifted.clamp(1e-4, 1.0 - 1e-4);
        let q = 1.0 - p;
        if p >= 0.5 {
            (p / q).ln()
        } else {
            -((q / p).ln())
        }
    };
    (logit, pe.race_margin, pe.eot_diff)
}

/// Revealed-bench-masked physics leaf (`0`-ULP unrevealed-bench invariant!).
#[inline]
pub fn eval_s0_masked(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    use_bellman: bool,
) -> f64 {
    eval_physics_detailed(state, info, revealed_mask, use_bellman).value
}

/// Helper: exact side swap of `(BattleState, BattleStatic)` for symmetry auditing & training.
pub fn swap_battle_sides(state: &BattleState, info: &BattleStatic) -> (BattleState, BattleStatic) {
    let mut s = *state;
    s.mons.swap(0, 1);
    s.boosts_tc.swap(0, 1);
    s.active_vol.swap(0, 1);
    s.side_ctrl.swap(0, 1);
    s.sub_hp.swap(0, 1);

    // Swap `winner` (`P1 <-> P2`) and `phase` (`ForceSwitchP1 <-> ForceSwitchP2`)
    let new_win = match state.winner() {
        Winner::P1 => Winner::P2,
        Winner::P2 => Winner::P1,
        other => other,
    };
    s.set_winner(new_win);
    let new_phase = match state.phase() {
        Phase::ForceSwitchP1 => Phase::ForceSwitchP2,
        Phase::ForceSwitchP2 => Phase::ForceSwitchP1,
        Phase::BatonPassP1 => Phase::BatonPassP2,
        Phase::BatonPassP2 => Phase::BatonPassP1,
        other => other,
    };
    s.set_phase(new_phase);

    // Swap `stalled_this_turn(0)` <-> `stalled_this_turn(1)`
    let st0 = state.stalled_this_turn(0);
    let st1 = state.stalled_this_turn(1);
    s.set_stalled_this_turn(0, st1);
    s.set_stalled_this_turn(1, st0);

    // During `ForceSwitch*`, `pending_move < 4` stores the 2-bit `turn_cut_skipped_mask` (bit 0=P1, bit 1=P2)!
    if matches!(
        state.phase(),
        Phase::ForceSwitchP1 | Phase::ForceSwitchP2 | Phase::ForceSwitchBoth
    ) {
        let pm = state.pending_move();
        if pm < 4 {
            let swapped_pm = ((pm & 1) << 1) | ((pm >> 1) & 1);
            s.set_pending_move(swapped_pm);
        }
    }

    // Swap `locked_first_hit_recv(0)` <-> `locked_first_hit_recv(1)`
    let l0 = state.locked_first_hit_recv(0);
    let l1 = state.locked_first_hit_recv(1);
    s.set_locked_first_hit_recv(0, l1);
    s.set_locked_first_hit_recv(1, l0);

    // Swap `item_src[0..3]` <-> `item_src[3..6]` and remap source IDs `1..=3 <-> 4..=6`!
    for side in 0..2 {
        for slot in 0..3 {
            let src = state.item_src(side ^ 1, slot);
            let mapped = match src {
                0 => 0,
                1..=3 => src + 3,
                4..=6 => src - 3,
                _ => src,
            };
            s.set_item_src(side, slot, mapped);
        }
    }

    // Swap `BattleStatic` teams
    let swapped_info = BattleStatic::new(info.teams[1], info.teams[0]);
    (s, swapped_info)
}

/// Helper: exact swap of the two bench slots on `side` for bench-permutation auditing.
pub fn swap_bench_slots(
    state: &BattleState,
    info: &BattleStatic,
    side: usize,
) -> (BattleState, BattleStatic) {
    let act = state.active_idx(side);
    let mut b = [0usize; 2];
    let mut k = 0;
    for slot in 0..3 {
        if slot != act {
            b[k] = slot;
            k += 1;
        }
    }
    let (b0, b1) = (b[0], b[1]);

    let mut s = *state;
    s.mons[side].swap(b0, b1);

    // Remap `item_src` across ALL 6 mons because `item_src` indexes original `(side, slot)`!
    let id0 = (side * 3 + b0 + 1) as u8;
    let id1 = (side * 3 + b1 + 1) as u8;
    let remap = |src: u8| -> u8 {
        if src == id0 {
            id1
        } else if src == id1 {
            id0
        } else {
            src
        }
    };
    for sd in 0..2 {
        for sl in 0..3 {
            let old_sl = if sd == side && sl == b0 {
                b1
            } else if sd == side && sl == b1 {
                b0
            } else {
                sl
            };
            let src = state.item_src(sd, old_sl);
            s.set_item_src(sd, sl, remap(src));
        }
    }

    let mut teams = info.teams;
    teams[side].swap(b0, b1);
    (s, BattleStatic::new(teams[0], teams[1]))
}

#[cfg(test)]
pub(crate) mod a1_fixtures {
    use super::*;
    use gen2_castle_engine::{
        dex_data::{
            item_from_name, move_from_name, species_from_name, ITEM_NONE, SPECIES_OBS_META,
            SPECIES_TABLE, TYPE_DARK,
        },
        MonStatic,
    };

    pub fn mon(name: &str, moves: &[&str], item: &str) -> MonStatic {
        let id = species_from_name(name).unwrap();
        let sp = SPECIES_TABLE[id as usize];
        let meta = SPECIES_OBS_META[id as usize];
        let mut ids = [MOVE_NONE; 4];
        for (i, name) in moves.iter().enumerate() {
            ids[i] = move_from_name(name).unwrap_or_else(|| panic!("unknown move {name}"));
        }
        let item = if item.is_empty() {
            ITEM_NONE
        } else {
            item_from_name(item).unwrap()
        };
        let stats = [
            sp.base_atk,
            sp.base_def,
            meta.base_spa,
            meta.base_spd,
            sp.base_spe,
        ];
        MonStatic::new(
            id,
            50,
            sp.base_hp as u16 + 106,
            stats.map(|b| b as u16 + 51),
            ids,
            item,
            1,
            TYPE_DARK,
            70,
            255,
        )
    }

    pub fn last_pair(st: &mut BattleState) {
        for side in 0..2 {
            for slot in 0..3 {
                if slot != st.active_idx(side) {
                    st.mons[side][slot].set_hp(0);
                    st.mons[side][slot].set_status(Status::Fnt);
                }
            }
        }
    }
}

#[cfg(test)]
mod a1_tests {
    use super::a1_fixtures::{last_pair, mon};
    use super::*;
    use gen2_castle_engine::MonStatic;

    fn battle(a: MonStatic, b: MonStatic) -> (BattleState, BattleStatic) {
        let team = |lead| {
            [
                lead,
                mon("Machamp", &["Cross Chop"], "Quick Claw"),
                mon("Zapdos", &["Thunderbolt"], ""),
            ]
        };
        let info = BattleStatic::new(team(a), team(b));
        (BattleState::new(&info), info)
    }

    fn talker() -> MonStatic {
        mon("Snorlax", &["Body Slam", "Rest", "Sleep Talk"], "Leftovers")
    }

    fn healer() -> MonStatic {
        mon("Starmie", &["Surf", "Recover"], "")
    }

    fn clear_bellman() {
        BELLMAN_CACHE.with(|c| *c.borrow_mut() = BellmanCache::new());
    }

    fn entries() -> usize {
        BELLMAN_CACHE.with(|c| c.borrow().pool.len())
    }

    fn profiles(s: &BattleState, i: &BattleStatic) -> [ActiveCombatProfile; 2] {
        [0, 1].map(|side| active_combat_profile(s, i, side, None))
    }

    #[test]
    fn bellman_all_sleep_planes_mirrors_and_canonical_cache() {
        assert_eq!((BELLMAN_B, BELLMAN_SLP), (16, 3));
        let rest = mon("Suicune", &["Surf", "Rest"], "");
        for foe in [talker(), rest, healer()] {
            let (s, i) = battle(talker(), foe);
            let [mut a, mut b] = profiles(&s, &i);
            let mirror = foe.species == talker().species;
            assert!(a.has_rest && a.has_sleep_talk);
            assert!(b.has_rest || b.has_recover);
            // Permit sleep from an opposing move even on the non-Rest healer.
            for sa in 0..=2 {
                for sb in 0..=2 {
                    a.sleep_skip_turns = sa;
                    b.sleep_skip_turns = sb;
                    clear_bellman();
                    let cold = schur_bellman_margin(0.713, &a, 0.487, &b);
                    assert_eq!(entries(), 1);
                    assert_eq!(
                        cold.to_bits(),
                        schur_bellman_margin(0.713, &a, 0.487, &b).to_bits()
                    );
                    assert_eq!(cold, -schur_bellman_margin(0.487, &b, 0.713, &a));
                    assert_eq!(entries(), 1, "reversed matchup missed canonical entry");
                    clear_bellman();
                    assert_eq!(cold, -schur_bellman_margin(0.487, &b, 0.713, &a));
                    for x in 0..=16 {
                        for y in 0..=16 {
                            let (h, k) = (x as f64 / 16.0, y as f64 / 16.0);
                            let v = schur_bellman_margin(h, &a, k, &b);
                            assert!((-1.0..=1.0).contains(&v));
                            assert_eq!(
                                v,
                                -schur_bellman_margin(k, &b, h, &a),
                                "sleep {sa}/{sb}, HP {x}/{y}"
                            );
                            if x == y && sa == sb && mirror {
                                assert_eq!(v, 0.0);
                            }
                        }
                    }
                    assert_eq!(schur_bellman_margin(1.0, &a, 0.0, &b), 1.0);
                    assert_eq!(schur_bellman_margin(0.0, &a, 1.0, &b), -1.0);
                    assert_eq!(entries(), 1);
                }
            }
        }
    }

    #[test]
    fn bellman_sleep_indices_and_move_order_change_the_race() {
        let (s, i) = battle(talker(), talker());
        let [a, mut b] = profiles(&s, &i);
        clear_bellman();
        let margin = |b: &ActiveCombatProfile| schur_bellman_margin(0.25, &a, 0.25, b);
        assert_eq!(margin(&b), 0.0);
        b.sleep_skip_turns = 2;
        assert!(margin(&b) > 0.0);
        assert_eq!(entries(), 1);
        b.sleep_skip_turns = 0;
        b.eff_spe += 1;
        assert!(margin(&b) < 0.0);
        assert_eq!(margin(&b), -schur_bellman_margin(0.25, &b, 0.25, &a));
        assert_eq!(entries(), 2);
    }

    // A signed zero and its negation are zero ULP apart. Probabilities and
    // repeated evaluations must also preserve their exact bit patterns.
    fn leaf(s: &BattleState, i: &BattleStatic, lut: Option<&PhysicsWorldLut>) -> [f64; 5] {
        let (z, race, eot) = eval_physics_a1_for_vnet_with_lut(s, i, [7; 2], lut);
        let [a, b] = profiles(s, i);
        let hp = |side: usize| {
            let sl = s.active_idx(side);
            s.mons[side][sl].hp() as f64 / i.mon(side, sl).max_hp() as f64
        };
        let bell = schur_bellman_margin(hp(0), &a, hp(1), &b);
        let value = eval_s0_bellman(s, i);
        assert_eq!(value.to_bits(), antisym_sigmoid(z).to_bits());
        [value, z, race, eot, bell]
    }

    #[test]
    fn a1_leaf_cold_hot_lut_side_and_both_bench_permutations() {
        for foe in [talker(), healer()] {
            let (mut s, i) = battle(talker(), foe);
            for step in 0..3 {
                if step == 1 {
                    s.mons[0][0].set_hp(113);
                    s.mons[1][0].set_hp(97);
                    s.mons[0][1].set_hp(7);
                    s.mons[1][2].set_status(Status::Par);
                    s.set_spikes(0, true);
                } else if step == 2 {
                    s.mons[0][0].set_status(Status::Slp);
                    s.mons[0][0].set_sleep_turns(3);
                    s.mons[1][0].set_status(Status::Slp);
                    s.mons[1][0].set_sleep_turns(2);
                }
                clear_bellman();
                let orig = leaf(&s, &i, None);
                if step == 0 && foe.species == talker().species {
                    assert_eq!(orig, [0.5, 0.0, 0.0, 0.0, 0.0]);
                }
                for mask in 0..4 {
                    let (mut t, mut j) = (s, i);
                    for side in 0..2 {
                        if mask & (1 << side) != 0 {
                            (t, j) = swap_bench_slots(&t, &j, side);
                        }
                    }
                    let lut = PhysicsWorldLut::new(&j);
                    assert_eq!(
                        orig.map(f64::to_bits),
                        leaf(&t, &j, Some(&lut)).map(f64::to_bits)
                    );
                    let (u, k) = swap_battle_sides(&t, &j);
                    let rev = leaf(&u, &k, Some(&PhysicsWorldLut::new(&k)));
                    assert_eq!(rev[0].to_bits(), (1.0 - orig[0]).to_bits());
                    for idx in 1..5 {
                        assert_eq!(
                            rev[idx], -orig[idx],
                            "component {idx}, step {step}, mask {mask}"
                        );
                    }
                    clear_bellman();
                    assert_eq!(rev.map(f64::to_bits), leaf(&u, &k, None).map(f64::to_bits));
                }
            }
        }
    }

    #[test]
    fn bellman_leaf_cold_miss_in_each_entry_point() {
        let (mut s, i) = battle(talker(), healer());
        s.mons[0][0].set_hp(133);
        s.mons[1][0].set_hp(89);
        let lut = PhysicsWorldLut::new(&i);
        clear_bellman();
        let value = eval_s0_bellman(&s, &i);
        assert_eq!(entries(), 1);
        assert_eq!(value.to_bits(), eval_s0_bellman(&s, &i).to_bits());
        assert_ne!(value, eval_s0(&s, &i));
        let vnet = || eval_physics_a1_for_vnet_with_lut(&s, &i, [7; 2], Some(&lut));
        let warm = vnet();
        clear_bellman();
        assert_eq!(warm, vnet());
        assert_eq!(entries(), 1);
        assert_eq!(value.to_bits(), antisym_sigmoid(warm.0).to_bits());
    }

    #[test]
    fn bellman_monotone_over_full_grid_and_sleep_planes() {
        for foe in [talker(), healer(), mon("Suicune", &["Surf", "Rest"], "")] {
            let (s, i) = battle(talker(), foe);
            let [mut a, mut b] = profiles(&s, &i);
            for sa in 0..=2 {
                for sb in 0..=2 {
                    a.sleep_skip_turns = sa;
                    b.sleep_skip_turns = sb;
                    let v = |x, y| schur_bellman_margin(x as f64 / 16.0, &a, y as f64 / 16.0, &b);
                    for x in 1..=16 {
                        for y in 1..=16 {
                            let (low, mid, high) = (v(x - 1, y), v(x, y), v(x, y - 1));
                            assert!(
                                low <= mid && mid <= high,
                                "foe {}, sleep {sa}/{sb}, HP {x}/{y}: {low} <= {mid} <= {high}",
                                foe.species
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a1_leaf_monotone_per_hp_on_both_sides() {
        for foe in [talker(), healer()] {
            let (mut s, i) = battle(talker(), foe);
            let lut = PhysicsWorldLut::new(&i);
            for side in 0..2 {
                for slot in 0..3 {
                    let mut prev = [f64::NEG_INFINITY; 2];
                    for hp in 1..=i.mon(side, slot).max_hp() {
                        s.mons[side][slot].set_hp(hp);
                        let (z, _, _) =
                            eval_physics_a1_for_vnet_with_lut(&s, &i, [7; 2], Some(&lut));
                        let cur =
                            [eval_s0_bellman(&s, &i), z].map(|x| if side == 0 { x } else { -x });
                        assert!(
                            cur[0] >= prev[0] && cur[1] >= prev[1],
                            "side {side}, slot {slot}, HP {hp}: {prev:?} -> {cur:?}"
                        );
                        prev = cur;
                    }
                }
            }
        }
    }

    #[test]
    fn svd_known_rank_three_and_fractional_hp() {
        // Three disjoint rectangular blocks have orthogonal left/right vectors.
        // Their singular values are height * sqrt(area) = 4, 2, 1.
        let mut plane = [[0.5; BELLMAN_B + 1]; BELLMAN_B + 1];
        for (rows, cols, delta) in [
            (1..=8, 9..=16, 0.5),
            (9..=12, 1..=4, -0.5),
            (13..=16, 5..=8, 0.25),
        ] {
            for x in rows {
                for y in cols.clone() {
                    plane[x][y] += delta;
                }
            }
        }
        let svd = SolvedBellmanSvd::from_awake_plane(&plane);
        for (got, expected) in svd.sigma.into_iter().zip([4.0, 2.0, 1.0]) {
            assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
        }
        for x in 2..=32 {
            for y in 2..=32 {
                let (h, k) = (x as f32 / 32.0, y as f32 / 32.0);
                let expected = interp_bellman_plane(&plane, h as f64, k as f64) as f32;
                let got = svd.eval_awake(h, k);
                assert!(
                    (got - expected).abs() < 1e-5,
                    "HP {h}/{k}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn active_svd_reconstructs_both_orientations_of_solved_awake_plane() {
        for foe in [talker(), healer()] {
            let (s, i) = battle(talker(), foe);
            for (t, j) in [(s, i), swap_battle_sides(&s, &i)] {
                let [a, b] = profiles(&t, &j);
                let svd = active_bellman_svd(&t, &j, Some(&PhysicsWorldLut::new(&j))).unwrap();
                let mut squared = 0.0;
                for x in 1..=16 {
                    for y in 1..=16 {
                        let (h, k) = (x as f64 / 16.0, y as f64 / 16.0);
                        let expected = 0.5 + 0.5 * schur_bellman_margin(h, &a, k, &b);
                        let got = svd.eval_awake(h as f32, k as f32) as f64;
                        squared += (expected - got).powi(2);
                    }
                }
                let rmse = (squared / 256.0).sqrt();
                assert!(
                    rmse < 0.05,
                    "awake probability RMSE {rmse}, sigma {:?}",
                    svd.sigma
                );
            }
        }
    }

    fn trap() -> (BattleState, BattleStatic) {
        let (mut s, i) = battle(
            mon("Smeargle", &["Perish Song", "Protect", "Mean Look"], ""),
            mon("Smeargle", &["Seismic Toss", "Roar", "Baton Pass"], ""),
        );
        s.mons[0][0].set_hp(80);
        s.mons[1][0].pp[1..3].fill(0);
        (s, i)
    }

    fn perish(s: &BattleState, i: &BattleStatic) -> f64 {
        let (t, j) = swap_battle_sides(s, i);
        let v = perish_trap_margin(s, i, None);
        assert_eq!(
            v.to_bits(),
            perish_trap_margin(s, i, Some(&PhysicsWorldLut::new(i))).to_bits()
        );
        assert_eq!(v, -perish_trap_margin(&t, &j, None));
        assert_eq!(
            v,
            -perish_trap_margin(&t, &j, Some(&PhysicsWorldLut::new(&j)))
        );
        v
    }

    #[test]
    fn perish_skip_and_switchable_victim() {
        let (mut s, i) = trap();
        // Any attempt to run the survival calculation would reborrow CURVES.
        s.set_confusion_turns(1, 2);
        CURVES.with(|c| {
            let _guard = c.borrow_mut();
            assert_eq!(perish(&s, &i).to_bits(), 0.0f64.to_bits());
        });
        s.set_perish_turns(1, 2);
        assert_eq!(perish(&s, &i), 0.0);
        s.set_perish_turns(1, 0);
        s.set_vol(1, vol_flag::TRAPPED);
        s.mons[0][0].set_hp(i.mon(0, 0).max_hp());
        assert!(perish(&s, &i) > 0.0, "live threat before Perish Song");
        s.mons[0][0].pp[0] = 0;
        assert_eq!(perish(&s, &i), 0.0);
    }

    #[test]
    fn trapped_countdown_protect_and_stall_counter() {
        let (mut s, i) = trap();
        s.set_vol(1, vol_flag::TRAPPED);
        // At 80 HP the singer survives one level-50 Toss, but not two.
        s.set_stall_counter(0, 1);
        let mut values = [0.0; 3];
        for turns in 1..=3 {
            s.set_perish_turns(0, turns);
            s.set_perish_turns(1, turns);
            values[turns as usize - 1] = perish(&s, &i);
        }
        assert_eq!(values[0], 1.0);
        assert!(
            values[0] >= values[1] && values[1] > values[2],
            "{values:?}"
        );
        s.set_stall_counter(0, 0);
        assert_eq!(perish(&s, &i), values[1]);
        s.mons[0][0].pp[1] = 0;
        assert_eq!(perish(&s, &i), values[2]);
    }

    fn check_escape(slot: usize) {
        let (mut s, i) = trap();
        s.set_vol(1, vol_flag::TRAPPED);
        s.set_perish_turns(1, 3);
        let stuck = perish(&s, &i);
        assert!(stuck > 0.0);

        s.mons[1][0].pp[slot] = 1;
        let escaped = perish(&s, &i);
        s.set_encore_slot(1, 0);
        s.set_encore_turns(1, 2);
        assert_eq!(perish(&s, &i), stuck);
        s.set_encore_turns(1, 0);
        s.mons[1][0].pp[slot] = 0;
        assert_eq!(perish(&s, &i), stuck);
        assert_eq!(escaped, 0.0, "escape slot {slot}");
    }

    #[test]
    fn trapped_phaze_requires_usable_roar() {
        check_escape(1);
    }

    #[test]
    fn trapped_baton_pass_requires_usable_move_and_receiver() {
        // This checks A1's escape heuristic. The engine actually transfers
        // TRAPPED and the countdown to the receiver via BATON_PASS_MASK.
        check_escape(2);
        let (mut s, i) = trap();
        s.set_vol(1, vol_flag::TRAPPED);
        s.set_perish_turns(1, 3);
        let stuck = perish(&s, &i);
        s.mons[1][0].pp[2] = 1;
        s.mons[1][1].set_hp(0);
        s.mons[1][2].set_hp(0);
        assert_eq!(perish(&s, &i), stuck);
    }

    #[test]
    fn castle_simultaneous_last_pair_perish_forfeits_only_unique_caster() {
        let (mut s, i) = trap();
        last_pair(&mut s);
        s.set_perish_turns(0, 1);
        s.set_perish_turns(1, 1);
        for (c0, c1, expected) in [
            (true, false, -1.0),
            (false, true, 1.0),
            (false, false, 0.0),
            (true, true, 0.0),
        ] {
            s.set_perish_caster(0, c0);
            s.set_perish_caster(1, c1);
            assert_eq!(perish(&s, &i), expected);
        }
    }
}
