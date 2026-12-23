//! Native `64 B` port of `CF-V_net v8` (`Lin192 + 48 -> 24 -> 1` Siamese residual MLP
//! + 15-rule Perish/Trap/Protect/Encore patch + `CfV8WorldLut` + `relay.rs` lift).
//!
//! Structural guarantees:
//! - **0-ULP side antisymmetry** (`eval(swap(s, info)) == 1.0 - eval(s, info)` bit-for-bit).
//! - **0-ULP bench-permutation invariance** (canonical bench ordering).
//! - **Zero `s0_logit` base / zero `eval_physics_for_vnet` overhead** on `n0 + n1 >= 4`.
//! - **Zero heap allocations** on hot inference (`aarch64` NEON + `x86_64` AVX-512F/AVX2+FMA/SSE2 + `wasm32 +simd128` + scalar).

#![allow(clippy::needless_range_loop)]

use gen2_castle_engine::dex_data::{
    type_is_physical, ItemKind, MoveEffect, CASTLE_ACC_LUT, ITEM_TABLE, MF_ALWAYS_HIT,
    MF_DRAIN_HALF, MF_HIGH_CRIT, MF_IGNORE_IMMUNITY, MF_MULTIHIT_2, MF_MULTIHIT_2_5, MOVE_NONE,
    MOVE_TABLE, STAT_ITEM_LIGHT_BALL, STAT_ITEM_METAL_POWDER, STAT_ITEM_THICK_CLUB, TYPE_FIRE,
    TYPE_FLYING, TYPE_GHOST, TYPE_NONE, TYPE_WATER,
};
use gen2_castle_engine::state::{stat_idx, vol_flag, Phase, Status, Weather, Winner};
use gen2_castle_engine::step::{castle_damage_base, castle_speed_x3360, type_effectiveness};
use gen2_castle_engine::{legal_actions, step_noop, Action, BattleState, BattleStatic, FastRng};

use crate::cf_v8_weights::{
    CF_VALUE_H1, CF_VALUE_H2, CF_VALUE_SIDE_DIM, CF_V_B1, CF_V_B2, CF_V_PERISH_RULE_DIM,
    CF_V_W1_MINUS_T, CF_V_W1_PLUS_T, CF_V_W2_MINUS_T, CF_V_W2_PLUS_T, CF_V_W_LIN, CF_V_W_OUT,
    CF_V_W_PERISH,
};
use crate::leaf_net::{eval_vnet_with_weights_lut, VnetWeights, VnetWorldLut};
use crate::physics::{eval_physics_detailed_with_lut, PhysicsWorldLut};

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

mod role_bit {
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

const MF_USABLE: u16 = 1 << 0;
const MF_PHYSICAL: u16 = 1 << 1;
const MF_FIXED: u16 = 1 << 2;
const MF_WATER: u16 = 1 << 3;
const MF_FIRE: u16 = 1 << 4;
const MF_SOLARBEAM: u16 = 1 << 5;
const MF_SELFDESTRUCT: u16 = 1 << 6;
const MF_RECHARGE: u16 = 1 << 7;
const MF_ALWAYS_HIT_BIT: u16 = 1 << 8;

#[derive(Clone, Copy, Default)]
pub struct CfCachedMoveDmg {
    pub mean_dmg: f32,
    pub min_norm: f32,
    pub max_norm: f32,
    pub max_crit: f32,
    pub p_hit: f32,
    pub p_crit: f32,
    pub flags: u16,
}

#[derive(Clone, Copy, Default)]
pub struct CfPairCache {
    pub moves: [CfCachedMoveDmg; 4],
    pub best_norm_slot: u8,
    pub boom_slot: u8,
    pub any_dynamic_bp: bool,
    pub has_weather_acc: bool,
    pub has_drain: bool,
    pub has_recharge: bool,
}

#[derive(Clone, Copy, Default)]
pub struct CfMonCache {
    pub max_hp: i32,
    pub inv_maxhp: f32,
    pub quantum_1_8: i32,
    pub orig_item_src: u8,
    pub orig_item_affects_att: bool,
    pub orig_item_affects_def: bool,
    pub grounded: bool,
    pub is_ghost: bool,
    pub num_moves: u8,
    pub atk_mask: u8,
    pub rec_mask: u8,
    pub full_pp_mask: u8,
    pub half_heal_slot: u8,
    pub rest_slot: u8,
    pub reversal_slot: u8,
    pub full_value_roles: u32,
    pub move_value_roles: [u32; 4],
    pub max_pp: [u8; 4],
    pub inv_max_pp: [f32; 4],
    pub sum_max_pp: u16,
    pub inv_sum_max_pp: f32,
    pub stored_stats: [i16; 5],
    pub base_spe_x3360: i32,
}

/// Per-world L1d-resident precomputed combat & role cache for `CF-V_net v8` on `64 B BattleState`.
#[derive(Clone, Copy)]
pub struct CfV8WorldLut {
    pub mons: [[CfMonCache; 3]; 2],
    pub pairs: [[[CfPairCache; 3]; 3]; 2],
}

#[inline]
fn move_role_bits(mid: u8, is_ghost: bool) -> (u32, bool, bool) {
    let md = &MOVE_TABLE[mid as usize];
    let mut fl = 0u32;
    let is_status = md.category == 0;
    let is_boom = md.effect == MoveEffect::SelfDestruct;
    let is_rec = matches!(
        md.effect,
        MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::Rest
    );
    let is_atk = !is_status && !is_boom;
    if is_rec {
        fl |= role_bit::ANY_REC;
    }
    if is_boom {
        fl |= role_bit::BOOM;
    }
    match md.effect {
        MoveEffect::Counter | MoveEffect::MirrorCoat | MoveEffect::Pursuit => {
            fl |= role_bit::CNT_PURS | role_bit::DISRUPT;
        }
        MoveEffect::SleepTalk => fl |= role_bit::ST,
        MoveEffect::HealBell => fl |= role_bit::HB,
        MoveEffect::Curse if !is_ghost => fl |= role_bit::SETUP,
        MoveEffect::BellyDrum => fl |= role_bit::SETUP,
        MoveEffect::BoostSelf => {
            let st_i = (md.effect_param & 7) as usize;
            let delta = ((md.effect_param >> 3) & 15) as i8 - 6;
            if st_i < 5 && delta > 0 {
                fl |= role_bit::SETUP;
            }
        }
        MoveEffect::Phaze => fl |= role_bit::PHAZE | role_bit::TRUE_PHAZE,
        MoveEffect::Haze => fl |= role_bit::PHAZE,
        MoveEffect::Encore | MoveEffect::MeanLook | MoveEffect::PerishSong => {
            fl |= role_bit::DISRUPT;
        }
        MoveEffect::Spikes => fl |= role_bit::SPIKES,
        MoveEffect::RapidSpin => fl |= role_bit::SPIN,
        MoveEffect::BatonPass => fl |= role_bit::BP,
        MoveEffect::DestinyBond => fl |= role_bit::DBOND,
        MoveEffect::LeechSeed => fl |= role_bit::LEECH_SEED,
        MoveEffect::Endure => fl |= role_bit::ENDURE,
        MoveEffect::Reflect
        | MoveEffect::LightScreen
        | MoveEffect::Safeguard
        | MoveEffect::Weather => fl |= role_bit::WEATHER_OR_SCREEN,
        MoveEffect::StatusMove => {
            // Status: 1=Brn, 2=Par, 3=Slp, 4=Frz, 5=Psn, 6=Tox
            match md.effect_param {
                3 => fl |= role_bit::SLEEP | role_bit::DISRUPT,
                2 | 6 => fl |= role_bit::PAR_TOX | role_bit::DISRUPT,
                _ => {}
            }
        }
        _ => {}
    }
    (fl, is_atk, is_rec)
}

#[inline]
fn castle_acc_neutral(acc_idx: u8, def_bp: bool) -> f32 {
    if acc_idx == 0 {
        return 1.0;
    }
    let mut thr = CASTLE_ACC_LUT[(acc_idx.wrapping_sub(1) & 15) as usize][6][6] as i32;
    if def_bp {
        thr = (thr - 20).max(1);
    }
    if thr >= 255 {
        1.0
    } else {
        (thr as f32 / 256.0).clamp(0.0, 1.0)
    }
}

#[inline]
fn crit_prob_stage(stage: u8) -> f32 {
    match stage {
        0 => 17.0 / 256.0,
        1 => 32.0 / 256.0,
        2 => 64.0 / 256.0,
        3 => 85.0 / 256.0,
        _ => 128.0 / 256.0,
    }
}

fn compute_neutral_move_dmg(
    info: &BattleStatic,
    att_side: usize,
    att_slot: usize,
    def_side: usize,
    def_slot: usize,
    mi: usize,
) -> CfCachedMoveDmg {
    let att_spec = info.mon(att_side, att_slot);
    let def_spec = info.mon(def_side, def_slot);
    let mid = att_spec.moves[mi];
    if mid == MOVE_NONE {
        return CfCachedMoveDmg::default();
    }
    let md = &MOVE_TABLE[mid as usize];
    if md.category == 0 {
        return CfCachedMoveDmg::default();
    }
    let att_sp = att_spec.species_data();
    let def_sp = def_spec.species_data();
    let att_item = &ITEM_TABLE[att_spec.item as usize];
    let def_item = &ITEM_TABLE[def_spec.item as usize];
    let mv_type = att_spec.move_type(md);
    let is_phys = type_is_physical(mv_type);
    let always_hit = (md.flags & MF_ALWAYS_HIT) != 0 || md.acc_idx == 0;
    let p_hit = if always_hit {
        1.0
    } else {
        castle_acc_neutral(md.acc_idx, def_item.kind == ItemKind::BrightPowder)
    };

    let mut flags = MF_USABLE;
    if is_phys {
        flags |= MF_PHYSICAL;
    }
    if mv_type == TYPE_WATER {
        flags |= MF_WATER;
    }
    if mv_type == TYPE_FIRE {
        flags |= MF_FIRE;
    }
    if md.effect == MoveEffect::SelfDestruct {
        flags |= MF_SELFDESTRUCT;
    }
    if md.effect == MoveEffect::HyperBeam {
        flags |= MF_RECHARGE;
    }
    if always_hit {
        flags |= MF_ALWAYS_HIT_BIT;
    }

    // Fixed damage moves (Seismic Toss / Night Shade / Sonic Boom / Dragon Rage / Super Fang)
    match md.effect {
        MoveEffect::LevelDmg => {
            let (tm, imm) = type_effectiveness(mv_type, def_sp.type1, def_sp.type2, false);
            let _ = tm;
            if imm && (md.flags & MF_IGNORE_IMMUNITY) == 0 {
                return CfCachedMoveDmg::default();
            }
            let d = att_spec.level() as f32;
            flags |= MF_FIXED;
            return CfCachedMoveDmg {
                mean_dmg: d * p_hit,
                min_norm: d,
                max_norm: d,
                max_crit: d,
                p_hit,
                p_crit: 0.0,
                flags,
            };
        }
        MoveEffect::FixedDmg => {
            let (_, imm) = type_effectiveness(mv_type, def_sp.type1, def_sp.type2, false);
            if imm && (md.flags & MF_IGNORE_IMMUNITY) == 0 {
                return CfCachedMoveDmg::default();
            }
            let d = md.effect_param as f32;
            flags |= MF_FIXED;
            return CfCachedMoveDmg {
                mean_dmg: d * p_hit,
                min_norm: d,
                max_norm: d,
                max_crit: d,
                p_hit,
                p_crit: 0.0,
                flags,
            };
        }
        MoveEffect::SuperFang => {
            let (_, imm) = type_effectiveness(mv_type, def_sp.type1, def_sp.type2, false);
            if imm {
                return CfCachedMoveDmg::default();
            }
            let d = (def_spec.max_hp() as f32 * 0.5).max(1.0);
            flags |= MF_FIXED;
            return CfCachedMoveDmg {
                mean_dmg: d * p_hit,
                min_norm: d,
                max_norm: d,
                max_crit: d,
                p_hit,
                p_crit: 0.0,
                flags,
            };
        }
        MoveEffect::Counter | MoveEffect::MirrorCoat | MoveEffect::Psywave | MoveEffect::DreamEater | MoveEffect::Snore => {
            return CfCachedMoveDmg::default();
        }
        _ => {}
    }

    let (type_mod, imm) = type_effectiveness(mv_type, def_sp.type1, def_sp.type2, false);
    if imm {
        return CfCachedMoveDmg::default();
    }
    let bp: i32 = match md.effect {
        MoveEffect::HiddenPower => att_spec.hp_power as i32,
        MoveEffect::Return => 102,
        MoveEffect::Frustration => 102,
        MoveEffect::Magnitude => 71,
        MoveEffect::Present => 48,
        MoveEffect::ReversalFlail => 20,
        _ => md.power as i32,
    };
    if bp == 0 {
        return CfCachedMoveDmg::default();
    }

    let mut atk = if is_phys {
        att_spec.stat(stat_idx::ATK)
    } else {
        att_spec.stat(stat_idx::SPA)
    };
    let mut def = if is_phys {
        def_spec.stat(stat_idx::DEF)
    } else {
        def_spec.stat(stat_idx::SPD)
    };
    if is_phys && att_item.kind == ItemKind::ThickClub && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB
    {
        atk = (atk * 2).min(999);
    }
    if !is_phys && att_item.kind == ItemKind::LightBall && att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL
    {
        atk = (atk * 2).min(999);
    }
    if def_item.kind == ItemKind::MetalPowder && def_sp.stat_item_kind == STAT_ITEM_METAL_POWDER {
        def = (def * 3 / 2).min(999);
    }
    let is_boom = md.effect == MoveEffect::SelfDestruct;
    let stab = mv_type != TYPE_NONE && (mv_type == att_sp.type1 || mv_type == att_sp.type2);
    let type_boost = att_item.kind == ItemKind::TypeBoost && att_item.boost_type == mv_type;

    let base_norm = castle_damage_base(
        att_spec.level() as i32,
        bp,
        atk,
        def,
        is_phys,
        is_boom,
        false,
        type_boost,
        Weather::None,
        mv_type,
        stab,
        type_mod,
        false,
        1,
        1,
    );
    let base_crit = castle_damage_base(
        att_spec.level() as i32,
        bp,
        atk,
        def,
        is_phys,
        is_boom,
        true,
        type_boost,
        Weather::None,
        mv_type,
        stab,
        type_mod,
        false,
        1,
        1,
    );

    let multihit: f32 = if (md.flags & MF_MULTIHIT_2) != 0 {
        2.0
    } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
        3.0
    } else {
        1.0
    };
    let mut crit_stage: u8 = 0;
    if (md.flags & MF_HIGH_CRIT) != 0 {
        crit_stage += 2;
    }
    match att_item.kind {
        ItemKind::ScopeLens => crit_stage += 1,
        ItemKind::Stick if att_sp.stat_item_kind == 4 => crit_stage += 2,
        ItemKind::LuckyPunch if att_sp.stat_item_kind == 5 => crit_stage += 2,
        _ => {}
    }
    let p_crit = crit_prob_stage(crit_stage);

    const ROLL_NUMS: [i32; 4] = [221, 231, 242, 253];
    let min_norm = (((base_norm * ROLL_NUMS[0] / 255).max(0) as f32) * multihit).round();
    let max_norm = (((base_norm * ROLL_NUMS[3] / 255).max(0) as f32) * multihit).round();
    let max_crit = (((base_crit * ROLL_NUMS[3] / 255).max(0) as f32) * multihit).round();
    let mut mean_norm = 0.0f32;
    let mut mean_crit = 0.0f32;
    for &r in &ROLL_NUMS {
        mean_norm += (((base_norm * r / 255).max(0) as f32) * multihit).round();
        mean_crit += (((base_crit * r / 255).max(0) as f32) * multihit).round();
    }
    mean_norm *= 0.25;
    mean_crit *= 0.25;
    let mean_dmg = p_hit * ((1.0 - p_crit) * mean_norm + p_crit * mean_crit);

    CfCachedMoveDmg {
        mean_dmg,
        min_norm,
        max_norm,
        max_crit,
        p_hit,
        p_crit,
        flags,
    }
}

impl CfV8WorldLut {
    pub fn new(info: &BattleStatic) -> Self {
        let mut mons = [[CfMonCache::default(); 3]; 2];
        for s in 0..2 {
            for sl in 0..3 {
                let spec = info.mon(s, sl);
                if spec.species == 0 {
                    continue;
                }
                let sp = spec.species_data();
                let mhp = spec.max_hp().max(1) as i32;
                let is_ghost = sp.type1 == TYPE_GHOST || sp.type2 == TYPE_GHOST;
                let grounded = sp.type1 != TYPE_FLYING && sp.type2 != TYPE_FLYING;
                let orig_item_src = if spec.item != 0 {
                    (s * 3 + sl + 1) as u8
                } else {
                    0
                };
                let mut c = CfMonCache {
                    max_hp: mhp,
                    inv_maxhp: 1.0 / (mhp as f32),
                    quantum_1_8: (mhp / 8).max(1),
                    orig_item_src,
                    orig_item_affects_att: crate::physics::item_affects_phys_att(spec.item),
                    orig_item_affects_def: crate::physics::item_affects_phys_def(spec.item),
                    grounded,
                    is_ghost,
                    num_moves: 0,
                    atk_mask: 0,
                    rec_mask: 0,
                    full_pp_mask: 0,
                    half_heal_slot: 0xFF,
                    rest_slot: 0xFF,
                    reversal_slot: 0xFF,
                    full_value_roles: 0,
                    move_value_roles: [0; 4],
                    max_pp: [0; 4],
                    inv_max_pp: [0.0; 4],
                    sum_max_pp: 0,
                    inv_sum_max_pp: 0.0,
                    stored_stats: [
                        spec.stat(stat_idx::ATK) as i16,
                        spec.stat(stat_idx::DEF) as i16,
                        spec.stat(stat_idx::SPA) as i16,
                        spec.stat(stat_idx::SPD) as i16,
                        spec.stat(stat_idx::SPE) as i16,
                    ],
                    base_spe_x3360: 0,
                };
                let mut sum_max = 0u16;
                for mi in 0..4 {
                    let mid = spec.moves[mi];
                    if mid == MOVE_NONE {
                        continue;
                    }
                    c.num_moves = (mi + 1) as u8;
                    let mpp = MOVE_TABLE[mid as usize].max_pp.max(1);
                    c.max_pp[mi] = mpp;
                    c.inv_max_pp[mi] = 1.0 / (mpp as f32);
                    sum_max += mpp as u16;
                    let bit = 1u8 << mi;
                    c.full_pp_mask |= bit;
                    let (fl, is_atk, is_rec) = move_role_bits(mid, is_ghost);
                    c.move_value_roles[mi] = fl;
                    c.full_value_roles |= fl;
                    if is_atk {
                        c.atk_mask |= bit;
                    }
                    if is_rec {
                        c.rec_mask |= bit;
                    }
                    let md = &MOVE_TABLE[mid as usize];
                    match md.effect {
                        MoveEffect::HalfHeal | MoveEffect::WeatherHeal => {
                            if c.half_heal_slot == 0xFF {
                                c.half_heal_slot = mi as u8;
                            }
                        }
                        MoveEffect::Rest => {
                            if c.rest_slot == 0xFF {
                                c.rest_slot = mi as u8;
                            }
                        }
                        MoveEffect::ReversalFlail => {
                            if c.reversal_slot == 0xFF {
                                c.reversal_slot = mi as u8;
                            }
                        }
                        _ => {}
                    }
                }
                c.sum_max_pp = sum_max;
                c.inv_sum_max_pp = if sum_max > 0 {
                    1.0 / (sum_max as f32)
                } else {
                    0.0
                };
                c.base_spe_x3360 = castle_speed_x3360(c.stored_stats[4] as i32, 0, false) as i32;
                mons[s][sl] = c;
            }
        }

        let mut pairs = [[[CfPairCache::default(); 3]; 3]; 2];
        for s in 0..2 {
            let opp = s ^ 1;
            for a in 0..3 {
                let att_spec = info.mon(s, a);
                if att_spec.species == 0 {
                    continue;
                }
                for d in 0..3 {
                    let def_spec = info.mon(opp, d);
                    if def_spec.species == 0 {
                        continue;
                    }
                    let mut pc = CfPairCache {
                        moves: [CfCachedMoveDmg::default(); 4],
                        best_norm_slot: 0xFF,
                        boom_slot: 0xFF,
                        any_dynamic_bp: false,
                        has_weather_acc: false,
                        has_drain: false,
                        has_recharge: false,
                    };
                    let mut best_norm_mean = 0.0f32;
                    let mut best_boom_mean = 0.0f32;
                    for mi in 0..4 {
                        let mid = att_spec.moves[mi];
                        if mid == MOVE_NONE {
                            continue;
                        }
                        let md = &MOVE_TABLE[mid as usize];
                        if matches!(
                            md.effect,
                            MoveEffect::ReversalFlail | MoveEffect::SuperFang | MoveEffect::Rollout
                        ) {
                            pc.any_dynamic_bp = true;
                        }
                        if md.effect == MoveEffect::Thunder {
                            pc.has_weather_acc = true;
                        }
                        if (md.flags & MF_DRAIN_HALF) != 0 {
                            pc.has_drain = true;
                        }
                        if md.effect == MoveEffect::HyperBeam {
                            pc.has_recharge = true;
                        }
                        let cm = compute_neutral_move_dmg(info, s, a, opp, d, mi);
                        pc.moves[mi] = cm;
                        if (cm.flags & MF_SELFDESTRUCT) != 0 {
                            if cm.mean_dmg > best_boom_mean {
                                best_boom_mean = cm.mean_dmg;
                                pc.boom_slot = mi as u8;
                            }
                        } else if cm.mean_dmg > best_norm_mean {
                            best_norm_mean = cm.mean_dmg;
                            pc.best_norm_slot = mi as u8;
                        }
                    }
                    pairs[s][a][d] = pc;
                }
            }
        }
        Self { mons, pairs }
    }
}

#[inline(always)]
fn scale_cached_move(
    md: CfCachedMoveDmg,
    att_boosts: &[i8; 7],
    def_boosts: &[i8; 7],
    att_burned: bool,
    def_ref: u8,
    def_ls: u8,
    weather: Weather,
    weather_active: bool,
) -> CfCachedMoveDmg {
    let mut out = md;
    let acc_b = att_boosts[5];
    let eva_b = def_boosts[6];
    if (md.flags & MF_ALWAYS_HIT_BIT) == 0 && (acc_b != 0 || eva_b != 0) {
        let ratio = CASTLE_ACC_STAGE_MULT[(acc_b + 6).clamp(0, 12) as usize]
            / CASTLE_ACC_STAGE_MULT[(eva_b + 6).clamp(0, 12) as usize];
        let old_h = out.p_hit.max(1e-4);
        let new_h = (out.p_hit * ratio).clamp(0.05, 1.0);
        out.mean_dmg *= new_h / old_h;
        out.p_hit = new_h;
    }
    if (md.flags & MF_FIXED) != 0 {
        return out;
    }
    let is_phys = (md.flags & MF_PHYSICAL) != 0;
    let (atk_b, def_b) = if is_phys {
        (att_boosts[0], def_boosts[1])
    } else {
        (att_boosts[2], def_boosts[3])
    };
    let stat_mult = if atk_b != 0 || def_b != 0 {
        CASTLE_STAGE_MULT[(atk_b + 6).clamp(0, 12) as usize]
            / CASTLE_STAGE_MULT[(def_b + 6).clamp(0, 12) as usize]
    } else {
        1.0
    };
    let burn_mult = if is_phys && att_burned { 0.5 } else { 1.0 };
    let rem_screen = if is_phys { def_ref } else { def_ls };
    let screen_mult = if rem_screen > 0 {
        let w = ((rem_screen.min(5) as f32) / 4.5).clamp(0.25, 0.85);
        1.0 - 0.5 * w
    } else {
        1.0
    };
    let weather_mult = if weather_active {
        match weather {
            Weather::Rain => {
                if (md.flags & MF_WATER) != 0 {
                    1.5
                } else if (md.flags & (MF_FIRE | MF_SOLARBEAM)) != 0 {
                    0.5
                } else {
                    1.0
                }
            }
            Weather::Sun => {
                if (md.flags & MF_FIRE) != 0 {
                    1.5
                } else if (md.flags & MF_WATER) != 0 {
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
    let crit_mult = if atk_b <= def_b {
        weather_mult
    } else {
        stat_mult * weather_mult
    };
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
fn fast_ko_prob(m: &CfCachedMoveDmg, hp: f32) -> f32 {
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
    (m.p_hit * ((1.0 - m.p_crit) * p_norm + m.p_crit * p_c)).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Default)]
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

#[inline(always)]
fn extract_mon_roles(st: &BattleState, cm: &CfMonCache, side: usize, slot: usize) -> RawMonRoles {
    let m = &st.mons[side][slot];
    let nm = cm.num_moves as usize;
    let mut sum_pp = 0u32;
    let mut pp_pos_mask = 0u8;
    let mut all_full_pp = true;
    for mi in 0..nm {
        let pp = m.pp[mi];
        let mpp = cm.max_pp[mi];
        sum_pp += pp as u32;
        if pp > 0 {
            pp_pos_mask |= 1u8 << mi;
        }
        if pp < mpp {
            all_full_pp = false;
        }
    }
    let sum_max = cm.sum_max_pp as u32;
    let (flags, min_atk_pp, min_rec_frac, tot_pp) = if all_full_pp {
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
            let mpp = cm.max_pp[mi];
            if pp < mpp {
                let frac = (pp as f32) * cm.inv_max_pp[mi];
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
        (m.pp[cm.half_heal_slot as usize] as f32 * (1.0 / 16.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rpp = if (cm.rest_slot as usize) < 4 {
        (m.pp[cm.rest_slot as usize] as f32 * (1.0 / 10.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let reversal_slot = if (cm.reversal_slot as usize) < 4 && (pp_pos_mask & (1u8 << cm.reversal_slot)) != 0 {
        cm.reversal_slot
    } else {
        0xFF
    };
    RawMonRoles {
        hpp,
        rpp,
        min_atk_pp,
        tot_pp,
        min_rec_frac,
        flags,
        sum_pp: sum_pp as u16,
        sum_max: cm.sum_max_pp,
        reversal_slot,
    }
}

#[inline]
fn reversal_threat_200bp(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
    slot: usize,
    rev_slot: u8,
    alive_opp: &[bool; 3],
) -> f32 {
    let rs = rev_slot as usize;
    if rs >= 4 {
        return 0.0;
    }
    let att_spec = info.mon(side, slot);
    let mid = att_spec.moves[rs];
    if mid == MOVE_NONE {
        return 0.0;
    }
    let md = &MOVE_TABLE[mid as usize];
    let mv_type = att_spec.move_type(md);
    let att_sp = att_spec.species_data();
    let att_item = st.mon_item_data(info, side, slot);
    let mut atk = att_spec.stat(stat_idx::ATK);
    if att_item.kind == ItemKind::ThickClub && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB {
        atk = (atk * 2).min(999);
    }
    if st.active_idx(side) == slot {
        let ab = st.boost(side, stat_idx::ATK);
        if ab != 0 {
            atk = ((atk as f32) * CASTLE_STAGE_MULT[(ab + 6).clamp(0, 12) as usize]) as i32;
        }
    }
    let type_boost = att_item.kind == ItemKind::TypeBoost && att_item.boost_type == mv_type;
    let stab = mv_type != TYPE_NONE && (mv_type == att_sp.type1 || mv_type == att_sp.type2);
    let opp = side ^ 1;
    let mut best = 0.0f32;
    for e in 0..3 {
        if !alive_opp[e] {
            continue;
        }
        let def_spec = info.mon(opp, e);
        let def_sp = def_spec.species_data();
        let foresight = st.active_idx(opp) == e && st.has_foresight(opp);
        let (tm, imm) = type_effectiveness(mv_type, def_sp.type1, def_sp.type2, foresight);
        if imm {
            continue;
        }
        let mut def = def_spec.stat(stat_idx::DEF);
        if st.active_idx(opp) == e {
            let db = st.boost(opp, stat_idx::DEF);
            if db != 0 {
                def = ((def as f32) * CASTLE_STAGE_MULT[(db + 6).clamp(0, 12) as usize]) as i32;
            }
        }
        let raw = castle_damage_base(
            att_spec.level() as i32,
            200,
            atk.max(1),
            def.max(1),
            true,
            false,
            false,
            type_boost,
            Weather::None,
            mv_type,
            stab,
            tm,
            false,
            1,
            1,
        );
        let frac = (raw as f32 / def_spec.max_hp().max(1) as f32).clamp(0.0, 1.5);
        if frac > best {
            best = frac;
        }
    }
    best
}

#[derive(Clone, Copy)]
struct MonEvalMeta {
    item_kind: ItemKind,
    hp_f: f32,
    inv_maxhp: f32,
    inv_hp: f32,
    att_cache_ok: bool,
    def_cache_ok: bool,
    has_boosts: bool,
    att_burned: bool,
    boosts: [i8; 7],
    status: Status,
}

#[inline(always)]
fn fast_pair_stats(
    st: &BattleState,
    info: &BattleStatic,
    lut: &CfV8WorldLut,
    att_m: &MonEvalMeta,
    def_m: &MonEvalMeta,
    weather: Weather,
    weather_active: bool,
    def_ref: u8,
    def_ls: u8,
    att_side: usize,
    att_slot: usize,
    def_slot: usize,
) -> (f32, f32, f32, f32) {
    let def_hp = def_m.hp_f;
    if def_hp <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let att_mon = &st.mons[att_side][att_slot];
    let ce = &lut.pairs[att_side][att_slot][def_slot];
    let cm_att = &lut.mons[att_side][att_slot];
    let inv_def_max = def_m.inv_maxhp;
    let inv_def_hp = def_m.inv_hp;

    let need_scale = att_m.has_boosts
        || def_m.has_boosts
        || att_m.att_burned
        || def_ref > 0
        || def_ls > 0
        || weather_active
        || !att_m.att_cache_ok
        || !def_m.def_cache_ok;

    let bns = ce.best_norm_slot as usize;
    if !need_scale && !ce.has_recharge && !ce.any_dynamic_bp && bns < 4 && att_mon.pp[bns] > 0 {
        let mut best_d_max = 0.0f32;
        let mut best_d_cur = 0.0f32;
        let mut best_ko = 0.0f32;
        let mut boom_d = 0.0f32;
        let md = ce.moves[bns];
        if md.mean_dmg > 0.0 {
            best_ko = fast_ko_prob(&md, def_hp);
            best_d_max = (md.mean_dmg * inv_def_max).clamp(0.0, 1.5);
            best_d_cur = (md.mean_dmg * inv_def_hp).clamp(0.0, 1.5);
            if best_ko < 0.999 && md.p_hit < 0.999 {
                let nm = cm_att.num_moves as usize;
                for m in 0..nm {
                    if m == bns || att_mon.pp[m] == 0 {
                        continue;
                    }
                    let ma = ce.moves[m];
                    if (ma.flags & MF_USABLE) == 0 || (ma.flags & MF_SELFDESTRUCT) != 0 {
                        continue;
                    }
                    let ko_alt = fast_ko_prob(&ma, def_hp);
                    if ko_alt > best_ko {
                        best_ko = ko_alt;
                    }
                }
            }
        }
        let bs = ce.boom_slot as usize;
        if bs < 4 && att_mon.pp[bs] > 0 {
            boom_d = (ce.moves[bs].mean_dmg * inv_def_max).clamp(0.0, 1.5);
        }
        return (best_d_max, best_d_cur, best_ko, boom_d);
    }

    let mut best_eff = 0.0f32;
    let mut best_ko = 0.0f32;
    let mut best_boom_mean = 0.0f32;
    let nm = cm_att.num_moves as usize;
    for m in 0..nm {
        if att_mon.pp[m] == 0 {
            continue;
        }
        let mut md = ce.moves[m];
        if (md.flags & MF_USABLE) == 0 || (md.max_norm <= 0.0 && md.mean_dmg <= 0.0) {
            continue;
        }
        if need_scale {
            md = scale_cached_move(
                md,
                &att_m.boosts,
                &def_m.boosts,
                att_m.att_burned,
                def_ref,
                def_ls,
                weather,
                weather_active,
            );
        }
        if (md.flags & MF_SELFDESTRUCT) != 0 {
            if md.mean_dmg > best_boom_mean {
                best_boom_mean = md.mean_dmg;
            }
            continue;
        }
        // Live HP scaling for Super Fang (0.5 * cur_hp) and Reversal/Flail
        if ce.any_dynamic_bp {
            let mid = info.mon(att_side, att_slot).moves[m];
            let meff = MOVE_TABLE[mid as usize].effect;
            if meff == MoveEffect::SuperFang {
                let d = (def_hp * 0.5).floor().max(1.0);
                md.mean_dmg = d * md.p_hit;
                md.min_norm = d;
                md.max_norm = d;
                md.max_crit = d;
            } else if meff == MoveEffect::ReversalFlail {
                let ahp = att_m.hp_f as i64;
                let amax = cm_att.max_hp.max(1) as i64;
                let ratio = ((ahp * 48) / amax).max(1);
                let bp = if ratio < 2 {
                    200.0
                } else if ratio < 5 {
                    150.0
                } else if ratio < 10 {
                    100.0
                } else if ratio < 17 {
                    80.0
                } else if ahp * 40 < amax * 31 {
                    40.0
                } else {
                    20.0
                };
                let sc = bp * 0.05; // cached at 20 BP
                md.mean_dmg *= sc;
                md.min_norm *= sc;
                md.max_norm *= sc;
                md.max_crit *= sc;
            }
        }
        let ko = fast_ko_prob(&md, def_hp);
        let eff = if (md.flags & MF_RECHARGE) != 0 && ko < 0.85 {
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
    (best_d_max, best_d_cur, best_ko, boom_d)
}

#[inline(always)]
fn expected_sleep_turns_64b(st: &BattleState, side: usize, slot: usize) -> f32 {
    let m = st.mons[side][slot];
    if m.status() != Status::Slp {
        return 0.0;
    }
    let c = m.sleep_turns();
    if c <= 1 { 0.0 } else { (c - 1) as f32 }
}

/// Extract strictly 0-ULP side-swap symmetric & 0-ULP bench-permutation invariant
/// 192-dim `CF-V_net v8` raw-board features directly on `64 B BattleState`.
#[inline]
pub fn extract_cf_v8_features(
    st: &BattleState,
    info: &BattleStatic,
    lut: &CfV8WorldLut,
) -> ([f32; CF_VALUE_SIDE_DIM], [f32; CF_VALUE_SIDE_DIM]) {
    let mut x0 = [0.0f32; CF_VALUE_SIDE_DIM];
    let mut x1 = [0.0f32; CF_VALUE_SIDE_DIM];
    extract_cf_v8_features_into(st, info, lut, &mut x0, &mut x1);
    (x0, x1)
}

/// Zero-copy `0-ULP` feature extractor writing directly into caller-owned `[f32; 192]` buffers
/// (eliminates 1,536-byte return-by-value `memcpy` on the hot leaf path).
#[inline(always)]
pub fn extract_cf_v8_features_into(
    st: &BattleState,
    info: &BattleStatic,
    lut: &CfV8WorldLut,
    out0: &mut [f32; CF_VALUE_SIDE_DIM],
    out1: &mut [f32; CF_VALUE_SIDE_DIM],
) {
    let weather = st.weather();
    let weather_active = st.weather_turns() > 0 && matches!(weather, Weather::Rain | Weather::Sun);

    let mut alive = [[false; 3]; 2];
    let mut alive_cnt = [0u32; 2];
    let mut grounded_cnt = [0u32; 2];
    let mut side_has_asleep = [false; 2];
    let mut speeds = [[0i32; 3]; 2];
    let mut roles = [[RawMonRoles::default(); 3]; 2];
    let mut meta = [[MonEvalMeta {
        item_kind: ItemKind::None,
        hp_f: 0.0,
        inv_maxhp: 1.0,
        inv_hp: 0.0,
        att_cache_ok: true,
        def_cache_ok: true,
        has_boosts: false,
        att_burned: false,
        boosts: [0; 7],
        status: Status::None,
    }; 3]; 2];

    for s in 0..2usize {
        let act_slot = st.active_idx(s);
        let act_boosts = [
            st.boost(s, 0),
            st.boost(s, 1),
            st.boost(s, 2),
            st.boost(s, 3),
            st.boost(s, 4),
            st.boost(s, 5),
            st.boost(s, 6),
        ];
        let act_has_boosts = act_boosts != [0; 7];
        for sl in 0..3usize {
            let mon = &st.mons[s][sl];
            let hp = mon.hp();
            let ok = hp > 0 && info.mon(s, sl).species != 0;
            alive[s][sl] = ok;
            if !ok {
                continue;
            }
            alive_cnt[s] += 1;
            let cm = &lut.mons[s][sl];
            if cm.grounded {
                grounded_cnt[s] += 1;
            }
            let status = mon.status();
            if status == Status::Slp {
                side_has_asleep[s] = true;
            }
            let is_active = act_slot == sl;
            let spe_b = if is_active { act_boosts[4] } else { 0 };
            speeds[s][sl] = if spe_b == 0 && status != Status::Par {
                cm.base_spe_x3360
            } else {
                castle_speed_x3360(cm.stored_stats[4] as i32, spe_b, status == Status::Par) as i32
            };
            roles[s][sl] = extract_mon_roles(st, cm, s, sl);

            let item_src = st.item_src(s, sl);
            let item_kind = st.mon_item_data(info, s, sl).kind;
            let hp_f = hp as f32;
            let inv_maxhp = cm.inv_maxhp;
            let inv_hp = if hp as i32 == cm.max_hp {
                inv_maxhp
            } else {
                1.0 / hp_f
            };
            let cur_item = info.item_by_src(item_src);
            let att_item_ok = item_src == cm.orig_item_src
                || (!cm.orig_item_affects_att && !crate::physics::item_affects_phys_att(cur_item));
            let def_item_ok = item_src == cm.orig_item_src
                || (!cm.orig_item_affects_def && !crate::physics::item_affects_phys_def(cur_item));
            let att_cache_ok = att_item_ok
                && (!is_active || !st.has_vol(s, vol_flag::FOCUS_ENERGY | vol_flag::DEFENSE_CURL));
            let def_cache_ok = def_item_ok
                && (!is_active || (!st.has_foresight(s) && !st.has_vol(s, vol_flag::MINIMIZE)));
            meta[s][sl] = MonEvalMeta {
                item_kind,
                hp_f,
                inv_maxhp,
                inv_hp,
                att_cache_ok,
                def_cache_ok,
                has_boosts: is_active && act_has_boosts,
                att_burned: status == Status::Brn,
                boosts: if is_active { act_boosts } else { [0; 7] },
                status,
            };
        }
    }

    let mut pairs = [[[(0.0f32, 0.0f32, 0.0f32, 0.0f32); 3]; 3]; 2];
    for s in 0..2usize {
        let opp = s ^ 1;
        let def_ref = st.reflect_turns(opp);
        let def_ls = st.lightscreen_turns(opp);
        for a in 0..3usize {
            if !alive[s][a] {
                continue;
            }
            for e in 0..3usize {
                if !alive[opp][e] {
                    continue;
                }
                pairs[s][a][e] = fast_pair_stats(
                    st,
                    info,
                    lut,
                    &meta[s][a],
                    &meta[opp][e],
                    weather,
                    weather_active,
                    def_ref,
                    def_ls,
                    s,
                    a,
                    e,
                );
            }
        }
    }

    // 0-ULP canonical bench order per side.
    let mut ord = [[0usize; 3]; 2];
    for s in 0..2usize {
        let opp = s ^ 1;
        let act = st.active_idx(s).min(2);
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
            let bkey = |sl: usize| -> (i32, i32, [i16; 5], i32, u8, u8) {
                let cm = &lut.mons[s][sl];
                let hp_q = ((st.mons[s][sl].hp() as i32) * 10_000) / cm.max_hp.max(1);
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
                    cm.stored_stats,
                    cm.max_hp,
                    st.mons[s][sl].status_raw(),
                    info.item_by_src(st.item_src(s, sl)),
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
        let opp = s ^ 1;
        let mut max_wh = 0.0f32;
        let mut best_u = 0.0f32;
        for a in 0..3usize {
            if !alive[s][a] {
                continue;
            }
            let mut min_own_d = f32::INFINITY;
            for e in 0..3usize {
                if alive[opp][e] && pairs[s][a][e].0 < min_own_d {
                    min_own_d = pairs[s][a][e].0;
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
                if alive[s][a] && pairs[s][a][e].0 > best_dm {
                    best_dm = pairs[s][a][e].0;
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

    let turn_prog = (st.turn() as f32 * (1.0 / 80.0)).clamp(0.0, 1.5);

    for side in 0..2usize {
        let x: &mut [f32; CF_VALUE_SIDE_DIM] = if side == 0 { &mut *out0 } else { &mut *out1 };
        let opp = side ^ 1;
        let act = ord[side][0];
        let opp_act = ord[opp][0];
        let a_ok = alive[side][act];
        let o_ok = alive[opp][opp_act];
        let a_r = &roles[side][act];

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
            let ik = am.item_kind;
            rec_sum += a_r.hpp * 16.0 + 2.0 * a_r.rpp * 10.0;
            team_flags |= a_r.flags;
            team_pp_sum += a_r.sum_pp as u32;
            team_max_sum += a_r.sum_max as u32;
            if (a_r.flags & role_bit::ANY_REC) != 0 && a_r.min_rec_frac < min_rec_frac {
                min_rec_frac = a_r.min_rec_frac;
            }
            x[0] = 1.0;
            x[1] = (am.hp_f * inv_maxhp).clamp(0.0, 1.0);
            x[2] = ((st.sub_hp[side] as f32 * inv_maxhp) * 4.0).clamp(0.0, 1.0);
            x[3] = (expected_sleep_turns_64b(st, side, act) * 0.25).clamp(0.0, 1.0);
            x[4] = if am.status == Status::Par { 1.0 } else { 0.0 };
            x[5] = if am.status == Status::Brn { 1.0 } else { 0.0 };
            x[6] = if am.status == Status::Psn { 1.0 } else { 0.0 };
            x[7] = if am.status == Status::Tox {
                ((st.toxic_counter(side) as f32) + 1.0).min(8.0) * 0.125
            } else {
                0.0
            };
            x[8] = if am.status == Status::Frz { 1.0 } else { 0.0 };
            x[9] = (am.boosts[0] as f32 * 0.25).clamp(-1.5, 1.5);
            x[10] = (am.boosts[1] as f32 * 0.25).clamp(-1.5, 1.5);
            x[11] = (am.boosts[2] as f32 * 0.25).clamp(-1.5, 1.5);
            x[12] = (am.boosts[3] as f32 * 0.25).clamp(-1.5, 1.5);
            x[13] = (am.boosts[4] as f32 * 0.25).clamp(-1.5, 1.5);
            x[14] = if ik == ItemKind::Leftovers { 1.0 } else { 0.0 };
            x[15] = if matches!(ik, ItemKind::MintBerry | ItemKind::MiracleBerry) { 1.0 } else { 0.0 };
            x[16] = if matches!(ik, ItemKind::GoldBerry | ItemKind::BerryJuice | ItemKind::Berry) { 1.0 } else { 0.0 };
            x[17] = if matches!(
                ik,
                ItemKind::ThickClub | ItemKind::LightBall | ItemKind::MetalPowder | ItemKind::Stick | ItemKind::LuckyPunch
            ) {
                1.0
            } else {
                0.0
            };
            x[18] = if ik == ItemKind::QuickClaw { 1.0 } else { 0.0 };
            x[19] = a_r.hpp;
            x[20] = a_r.rpp;
            x[21] = a_r.min_atk_pp;
            x[22] = a_r.tot_pp;
            x[23] = a_r.flag(role_bit::ST);
            let pt = st.perish_turns(side);
            x[24] = match pt {
                1 => 1.0,
                2 => 0.5,
                3 => 0.25,
                _ => 0.0,
            };
            x[25] = if st.has_vol(side, vol_flag::TRAPPED) || st.encore_turns(side) > 0 {
                1.0
            } else {
                0.0
            };
            x[26] = if st.has_vol(side, vol_flag::DESTINY_BOND) { 1.0 } else { 0.0 };
            x[27] = if st.has_vol(side, vol_flag::LEECH_SEED | vol_flag::CURSE)
                || st.confusion_turns(side) > 0
            {
                1.0
            } else {
                0.0
            };
            x[176] = if ik == ItemKind::FocusBand { 1.0 } else { 0.0 };
            x[177] = if ik == ItemKind::BrightPowder { 1.0 } else { 0.0 };
            x[178] = if ik == ItemKind::ScopeLens { 1.0 } else { 0.0 };
            x[179] = a_r.flag(role_bit::DBOND);
            x[180] = a_r.flag(role_bit::LEECH_SEED);
            x[181] = a_r.flag(role_bit::ENDURE);
            x[182] = reversal_threat_200bp(st, info, side, act, a_r.reversal_slot, &alive[opp]);
            x[183] = a_r.flag(role_bit::WEATHER_OR_SCREEN);
        }

        // 2. Canonical Bench 1 & 2
        let my_spikes = st.has_spikes(side);
        for bi in 0..2usize {
            let base = 28 + bi * 20;
            let v3_base = 144 + bi * 16;
            let sl = ord[side][bi + 1];
            if !alive[side][sl] {
                continue;
            }
            let cm = &lut.mons[side][sl];
            let mm = &meta[side][sl];
            let inv_maxhp = mm.inv_maxhp;
            let mut ehp = st.mons[side][sl].hp() as i32;
            if my_spikes && cm.grounded {
                ehp = (ehp - cm.quantum_1_8).max(0);
            }
            let ehp_frac = ((ehp as f32) * inv_maxhp).clamp(0.0, 1.0);
            let ik = mm.item_kind;
            let mr = &roles[side][sl];
            rec_sum += mr.hpp * 16.0 + 2.0 * mr.rpp * 10.0;
            team_flags |= mr.flags;
            team_pp_sum += mr.sum_pp as u32;
            team_max_sum += mr.sum_max as u32;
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
            x[base + 3] = (expected_sleep_turns_64b(st, side, sl) * 0.25).clamp(0.0, 1.0);
            x[base + 4] = if mm.status == Status::Par { 1.0 } else { 0.0 };
            x[base + 5] = if mm.status == Status::Brn { 1.0 } else { 0.0 };
            x[base + 6] = if matches!(mm.status, Status::Psn | Status::Tox) { 1.0 } else { 0.0 };
            x[base + 7] = if mm.status == Status::Frz { 1.0 } else { 0.0 };
            x[base + 8] = if ik == ItemKind::Leftovers { 1.0 } else { 0.0 };
            x[base + 9] = if matches!(
                ik,
                ItemKind::MintBerry
                    | ItemKind::MiracleBerry
                    | ItemKind::GoldBerry
                    | ItemKind::BerryJuice
                    | ItemKind::QuickClaw
            ) {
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

            x[v3_base] = mr.flag(role_bit::SPIKES);
            x[v3_base + 1] = mr.flag(role_bit::SPIN);
            x[v3_base + 2] = mr.flag(role_bit::BP);
            x[v3_base + 3] = mr.flag(role_bit::SLEEP);
            x[v3_base + 4] = mr.flag(role_bit::PAR_TOX);
            x[v3_base + 5] = mr.flag(role_bit::DBOND);
            x[v3_base + 6] = mr.flag(role_bit::LEECH_SEED);
            x[v3_base + 7] = mr.flag(role_bit::ENDURE);
            x[v3_base + 8] = reversal_threat_200bp(st, info, side, sl, mr.reversal_slot, &alive[opp]);
            x[v3_base + 9] = mr.flag(role_bit::WEATHER_OR_SCREEN);
            x[v3_base + 10] = if matches!(ik, ItemKind::MintBerry | ItemKind::MiracleBerry) { 1.0 } else { 0.0 };
            x[v3_base + 11] = if matches!(ik, ItemKind::GoldBerry | ItemKind::BerryJuice | ItemKind::Berry) { 1.0 } else { 0.0 };
            x[v3_base + 12] = if ik == ItemKind::FocusBand { 1.0 } else { 0.0 };
            x[v3_base + 13] = if matches!(ik, ItemKind::BrightPowder | ItemKind::ScopeLens | ItemKind::QuickClaw) {
                1.0
            } else {
                0.0
            };
            x[v3_base + 14] = if ik == ItemKind::BerserkGene { 1.0 } else { 0.0 };
            x[v3_base + 15] = ((cm.stored_stats[4] as f32) * (1.0 / 350.0)).clamp(0.0, 2.0);
        }

        // 3. Ordered 3x3 Matchup Tensor (68..113)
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
                    let e_lefties = meta[opp][e].item_kind == ItemKind::Leftovers;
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

        // 4. Global Side Summary (113..128)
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
        x[114] = if opp_alive_cnt >= 2 && st.has_spikes(opp) {
            (opp_grounded as f32) * (1.0 / 3.0)
        } else {
            0.0
        };
        x[115] = (st.reflect_turns(side) as f32 * 0.2).clamp(0.0, 1.0);
        x[116] = (st.lightscreen_turns(side) as f32 * 0.2).clamp(0.0, 1.0);
        x[117] = (st.safeguard_turns(side) as f32 * 0.2).clamp(0.0, 1.0);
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

        // 5. v2 High-Signal Mechanical Extension (128..144)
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
            let st_arr = &lut.mons[side][act].stored_stats;
            x[140] = ((st_arr[0] as f32) * (1.0 / 350.0)).clamp(0.0, 2.0);
            x[141] = ((st_arr[1] as f32) * (1.0 / 350.0)).clamp(0.0, 2.0);
            x[142] = ((st_arr[2] as f32) * (1.0 / 350.0)).clamp(0.0, 2.0);
            x[143] = ((st_arr[3] as f32) * (1.0 / 350.0)).clamp(0.0, 2.0);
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

        // 6. v3 Team-level Turn-1 Interactions (184..192)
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

    out0[139] = out1[72];
    out1[139] = out0[72];
}

// =========================================================================
// Compile-time dead-neuron compaction & SIMD forward pass (0-ULP antisym)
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
// Pad live H1 count up to next multiple of 16 on x86_64 (supports AVX-512F, AVX2+FMA,
// and SSE2 runtime dispatch with one 64B-aligned table) and multiple of 4 on NEON/WASM/scalar.
#[cfg(target_arch = "x86_64")]
const CF_V_LIVE_H1_PAD: usize = (CF_V_LIVE_H1 + 15) & !15;
#[cfg(not(target_arch = "x86_64"))]
const CF_V_LIVE_H1_PAD: usize = (CF_V_LIVE_H1 + 3) & !3;

const fn cf_v_pack_b1() -> [f32; CF_V_LIVE_H1_PAD] {
    let mut out = [0.0f32; CF_V_LIVE_H1_PAD];
    let mut i = 0;
    while i < CF_V_LIVE_H1 {
        out[i] = CF_V_B1[CF_V_LIVE_MAP[i]];
        i += 1;
    }
    out
}

const fn cf_v_pack_w1(
    src: &[[f32; CF_VALUE_H1]; CF_VALUE_SIDE_DIM],
) -> [[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM] {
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

const fn cf_v_pack_w2(
    src: &[[f32; CF_VALUE_H2]; CF_VALUE_H1],
) -> [[f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD] {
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

static CF_V_B1_PACK: AlignedBuf<[f32; CF_V_LIVE_H1_PAD]> = AlignedBuf(cf_v_pack_b1());
static CF_V_W1_PLUS_PACK: AlignedBuf<[[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM]> =
    AlignedBuf(cf_v_pack_w1(&CF_V_W1_PLUS_T));
static CF_V_W1_MINUS_PACK: AlignedBuf<[[f32; CF_V_LIVE_H1_PAD]; CF_VALUE_SIDE_DIM]> =
    AlignedBuf(cf_v_pack_w1(&CF_V_W1_MINUS_T));
static CF_V_W2_PLUS_PACK: AlignedBuf<[[f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD]> =
    AlignedBuf(cf_v_pack_w2(&CF_V_W2_PLUS_T));
static CF_V_W2_MINUS_PACK: AlignedBuf<[[f32; CF_VALUE_H2]; CF_V_LIVE_H1_PAD]> =
    AlignedBuf(cf_v_pack_w2(&CF_V_W2_MINUS_T));
static CF_V_B2_PACK: AlignedBuf<[f32; CF_VALUE_H2]> = AlignedBuf(CF_V_B2);
static CF_V_W_OUT_PACK: AlignedBuf<[f32; CF_VALUE_H2]> = AlignedBuf(CF_V_W_OUT);
static CF_V_W_LIN_PACK: AlignedBuf<[f32; CF_VALUE_SIDE_DIM]> = AlignedBuf(CF_V_W_LIN);
const CF_V_W1_PLUS_MASK: [u64; 3] = cf_v_row_nz_mask(&CF_V_W1_PLUS_PACK.0);
const CF_V_W1_MINUS_MASK: [u64; 3] = cf_v_row_nz_mask(&CF_V_W1_MINUS_PACK.0);

#[inline]
pub fn eval_cf_v8_logit_from_features(
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    eval_cf_full_simd(x0, x1)
}

#[cfg(target_arch = "aarch64")]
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
        let mut a1_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let a1p = a1_buf.as_mut_ptr() as *mut f32;
        for c in 0..VEC_H1 {
            vst1q_f32(a1p.add(c * 4), a1_v[c]);
        }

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
        let live_clip = if CF_V_LIVE_H1 >= 64 {
            u64::MAX
        } else {
            (1u64 << CF_V_LIVE_H1) - 1
        };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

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

        let mut acc = zero;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let a = a2_v[c];
            let b = b2_v[c];
            let d = vsubq_f32(
                vmaxq_f32(vaddq_f32(a, b), zero),
                vmaxq_f32(vsubq_f32(a, b), zero),
            );
            acc = vfmaq_f32(acc, vld1q_f32(wo_ptr.add(c * 4)), d);
        }
        let tot = vaddq_f32(z_lin_v, acc);
        let sum2 = vadd_f32(vget_low_f32(tot), vget_high_f32(tot));
        vget_lane_f32::<0>(sum2) + vget_lane_f32::<1>(sum2)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn eval_cf_full_simd(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    use core::arch::wasm32::*;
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

        let zero = f32x4_splat(0.0);
        let mut z_lin_v = zero;
        let mut xs_mask = [0u64; 3];
        let mut xd_mask = [0u64; 3];

        for g in 0..3usize {
            let mut sm = 0u64;
            let mut dm = 0u64;
            let base = g * 64;
            for c in 0..16usize {
                let k = base + c * 4;
                let a = v128_load(p0.add(k) as *const v128);
                let b = v128_load(p1.add(k) as *const v128);
                let xs = f32x4_add(a, b);
                let xd = f32x4_sub(a, b);
                v128_store(xsp.add(k) as *mut v128, xs);
                v128_store(xdp.add(k) as *mut v128, xd);
                let wl = v128_load(wl_ptr.add(k) as *const v128);
                z_lin_v = f32x4_add(z_lin_v, f32x4_mul(wl, xd));
                let sb = (i32x4_bitmask(f32x4_ne(xs, zero)) as u64) & 0xF;
                let db = (i32x4_bitmask(f32x4_ne(xd, zero)) as u64) & 0xF;
                sm |= sb << (c * 4);
                dm |= db << (c * 4);
            }
            xs_mask[g] = sm & CF_V_W1_PLUS_MASK[g];
            xd_mask[g] = dm & CF_V_W1_MINUS_MASK[g];
        }

        let mut a1_v = [zero; VEC_H1];
        let b1_ptr = CF_V_B1_PACK.0.as_ptr();
        for c in 0..VEC_H1 {
            a1_v[c] = v128_load(b1_ptr.add(c * 4) as *const v128);
        }
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xs_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let s = f32x4_splat(*xsp.add(k));
                let rp = CF_V_W1_PLUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    let w = v128_load(rp.add(c * 4) as *const v128);
                    a1_v[c] = f32x4_add(a1_v[c], f32x4_mul(w, s));
                }
            }
        }
        let mut a1_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let a1p = a1_buf.as_mut_ptr() as *mut f32;
        for c in 0..VEC_H1 {
            v128_store(a1p.add(c * 4) as *mut v128, a1_v[c]);
        }
        let mut b1_v = [zero; VEC_H1];
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xd_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let d = f32x4_splat(*xdp.add(k));
                let rp = CF_V_W1_MINUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    let w = v128_load(rp.add(c * 4) as *const v128);
                    b1_v[c] = f32x4_add(b1_v[c], f32x4_mul(w, d));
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
            let a = v128_load(a1p.add(c * 4) as *const v128);
            let b = b1_v[c];
            let h0 = f32x4_pmax(zero, f32x4_add(a, b));
            let h1 = f32x4_pmax(zero, f32x4_sub(a, b));
            let hs = f32x4_add(h0, h1);
            let hd = f32x4_sub(h0, h1);
            v128_store(hsp.add(c * 4) as *mut v128, hs);
            v128_store(hdp.add(c * 4) as *mut v128, hd);
            let sb = (i32x4_bitmask(f32x4_ne(hs, zero)) as u64) & 0xF;
            let db = (i32x4_bitmask(f32x4_ne(hd, zero)) as u64) & 0xF;
            hs_mask |= sb << (c * 4);
            hd_mask |= db << (c * 4);
        }
        let live_clip = if CF_V_LIVE_H1 >= 64 {
            u64::MAX
        } else {
            (1u64 << CF_V_LIVE_H1) - 1
        };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        let mut a2_v = [zero; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = v128_load(b2_ptr.add(c * 4) as *const v128);
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = f32x4_splat(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                let w = v128_load(rp.add(c * 4) as *const v128);
                a2_v[c] = f32x4_add(a2_v[c], f32x4_mul(w, s));
            }
        }
        let mut b2_v = [zero; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = f32x4_splat(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                let w = v128_load(rp.add(c * 4) as *const v128);
                b2_v[c] = f32x4_add(b2_v[c], f32x4_mul(w, d));
            }
        }
        let mut acc = zero;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let a = a2_v[c];
            let b = b2_v[c];
            let d = f32x4_sub(
                f32x4_pmax(zero, f32x4_add(a, b)),
                f32x4_pmax(zero, f32x4_sub(a, b)),
            );
            let wo = v128_load(wo_ptr.add(c * 4) as *const v128);
            acc = f32x4_add(acc, f32x4_mul(wo, d));
        }
        let tot = f32x4_add(z_lin_v, acc);
        let s0 = f32x4_extract_lane::<0>(tot) + f32x4_extract_lane::<2>(tot);
        let s1 = f32x4_extract_lane::<1>(tot) + f32x4_extract_lane::<3>(tot);
        s0 + s1
    }
}

#[cfg(target_arch = "x86_64")]
static X86_CF_DISPATCH: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline]
fn eval_cf_full_simd(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "bmi1"
    ))]
    {
        return unsafe { eval_cf_full_avx512(x0, x1) };
    }
    #[cfg(all(
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "bmi1",
        not(target_feature = "avx512f")
    ))]
    {
        return unsafe { eval_cf_full_avx2(x0, x1) };
    }
    #[cfg(not(all(
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "bmi1"
    )))]
    {
        use core::sync::atomic::Ordering;
        let mut mode = X86_CF_DISPATCH.load(Ordering::Relaxed);
        if mode == 0 {
            mode = if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("bmi1")
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    3
                } else {
                    2
                }
            } else {
                1
            };
            X86_CF_DISPATCH.store(mode, Ordering::Relaxed);
        }
        match mode {
            3 => unsafe { eval_cf_full_avx512(x0, x1) },
            2 => unsafe { eval_cf_full_avx2(x0, x1) },
            _ => unsafe { eval_cf_full_sse2(x0, x1) },
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx2,fma,bmi1")]
unsafe fn eval_cf_full_avx512(
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    use core::arch::x86_64::*;
    use core::mem::MaybeUninit;
    const _: () = assert!(CF_V_LIVE_H1_PAD % 16 == 0 && CF_VALUE_H2 % 8 == 0);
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
                    a1_v[c] = _mm512_fmadd_ps(_mm512_load_ps(rp.add(c * 16)), s, a1_v[c]);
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
                    b1_v[c] = _mm512_fmadd_ps(_mm512_load_ps(rp.add(c * 16)), d, b1_v[c]);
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
        let live_clip = if CF_V_LIVE_H1 >= 64 {
            u64::MAX
        } else {
            (1u64 << CF_V_LIVE_H1) - 1
        };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        let zero256 = _mm256_setzero_ps();
        let mut a2_v = [zero256; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = _mm256_load_ps(b2_ptr.add(c * 8));
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = _mm256_set1_ps(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                a2_v[c] = _mm256_fmadd_ps(_mm256_load_ps(rp.add(c * 8)), s, a2_v[c]);
            }
        }
        let mut b2_v = [zero256; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = _mm256_set1_ps(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                b2_v[c] = _mm256_fmadd_ps(_mm256_load_ps(rp.add(c * 8)), d, b2_v[c]);
            }
        }
        let mut acc = zero256;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let d = _mm256_sub_ps(
                _mm256_max_ps(_mm256_add_ps(a2_v[c], b2_v[c]), zero256),
                _mm256_max_ps(_mm256_sub_ps(a2_v[c], b2_v[c]), zero256),
            );
            acc = _mm256_fmadd_ps(_mm256_load_ps(wo_ptr.add(c * 8)), d, acc);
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

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma,bmi1")]
unsafe fn eval_cf_full_avx2(
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    use core::arch::x86_64::*;
    use core::mem::MaybeUninit;
    const _: () = assert!(CF_V_LIVE_H1_PAD % 8 == 0 && CF_VALUE_H2 % 8 == 0);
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
                let sb =
                    _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(xs, zero)) as u32 as u64;
                let db =
                    _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(xd, zero)) as u32 as u64;
                sm |= sb << (c * 8);
                dm |= db << (c * 8);
            }
            xs_mask[g] = sm & CF_V_W1_PLUS_MASK[g];
            xd_mask[g] = dm & CF_V_W1_MINUS_MASK[g];
        }
        let mut a1_v = [zero; VEC_H1];
        let b1_ptr = CF_V_B1_PACK.0.as_ptr();
        for c in 0..VEC_H1 {
            a1_v[c] = _mm256_load_ps(b1_ptr.add(c * 8));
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
                    a1_v[c] = _mm256_fmadd_ps(_mm256_load_ps(rp.add(c * 8)), s, a1_v[c]);
                }
            }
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
                    b1_v[c] = _mm256_fmadd_ps(_mm256_load_ps(rp.add(c * 8)), d, b1_v[c]);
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
            let a = a1_v[c];
            let b = b1_v[c];
            let h0 = _mm256_max_ps(_mm256_add_ps(a, b), zero);
            let h1 = _mm256_max_ps(_mm256_sub_ps(a, b), zero);
            let hs = _mm256_add_ps(h0, h1);
            let hd = _mm256_sub_ps(h0, h1);
            _mm256_storeu_ps(hsp.add(c * 8), hs);
            _mm256_storeu_ps(hdp.add(c * 8), hd);
            hs_mask |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(hs, zero)) as u32 as u64)
                << (c * 8);
            hd_mask |= (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(hd, zero)) as u32 as u64)
                << (c * 8);
        }
        let live_clip = if CF_V_LIVE_H1 >= 64 {
            u64::MAX
        } else {
            (1u64 << CF_V_LIVE_H1) - 1
        };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        let mut a2_v = [zero; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = _mm256_load_ps(b2_ptr.add(c * 8));
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = _mm256_set1_ps(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                a2_v[c] = _mm256_fmadd_ps(_mm256_load_ps(rp.add(c * 8)), s, a2_v[c]);
            }
        }
        let mut b2_v = [zero; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = _mm256_set1_ps(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                b2_v[c] = _mm256_fmadd_ps(_mm256_load_ps(rp.add(c * 8)), d, b2_v[c]);
            }
        }
        let mut acc = zero;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let d = _mm256_sub_ps(
                _mm256_max_ps(_mm256_add_ps(a2_v[c], b2_v[c]), zero),
                _mm256_max_ps(_mm256_sub_ps(a2_v[c], b2_v[c]), zero),
            );
            acc = _mm256_fmadd_ps(_mm256_load_ps(wo_ptr.add(c * 8)), d, acc);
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

/// Pure baseline SSE2 4-lane kernel (zero SSE4.1/AVX instructions; 100% SIGILL-safe on all x86-64).
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
unsafe fn eval_cf_full_sse2(
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    use core::arch::x86_64::*;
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
        let zero = _mm_setzero_ps();
        let mut z_lin_v = zero;
        let mut xs_mask = [0u64; 3];
        let mut xd_mask = [0u64; 3];
        for g in 0..3usize {
            let mut sm = 0u64;
            let mut dm = 0u64;
            let base = g * 64;
            for c in 0..16usize {
                let k = base + c * 4;
                let a = _mm_loadu_ps(p0.add(k));
                let b = _mm_loadu_ps(p1.add(k));
                let xs = _mm_add_ps(a, b);
                let xd = _mm_sub_ps(a, b);
                _mm_storeu_ps(xsp.add(k), xs);
                _mm_storeu_ps(xdp.add(k), xd);
                z_lin_v = _mm_add_ps(z_lin_v, _mm_mul_ps(_mm_load_ps(wl_ptr.add(k)), xd));
                let sb = _mm_movemask_ps(_mm_cmpneq_ps(xs, zero)) as u32 as u64;
                let db = _mm_movemask_ps(_mm_cmpneq_ps(xd, zero)) as u32 as u64;
                sm |= sb << (c * 4);
                dm |= db << (c * 4);
            }
            xs_mask[g] = sm & CF_V_W1_PLUS_MASK[g];
            xd_mask[g] = dm & CF_V_W1_MINUS_MASK[g];
        }
        let mut a1_v = [zero; VEC_H1];
        let b1_ptr = CF_V_B1_PACK.0.as_ptr();
        for c in 0..VEC_H1 {
            a1_v[c] = _mm_loadu_ps(b1_ptr.add(c * 4));
        }
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xs_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let s = _mm_set1_ps(*xsp.add(k));
                let rp = CF_V_W1_PLUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    a1_v[c] = _mm_add_ps(a1_v[c], _mm_mul_ps(_mm_loadu_ps(rp.add(c * 4)), s));
                }
            }
        }
        let mut a1_buf = MaybeUninit::<[f32; CF_V_LIVE_H1_PAD]>::uninit();
        let a1p = a1_buf.as_mut_ptr() as *mut f32;
        for c in 0..VEC_H1 {
            _mm_storeu_ps(a1p.add(c * 4), a1_v[c]);
        }

        let mut b1_v = [zero; VEC_H1];
        for g in 0..3usize {
            let base = g * 64;
            let mut m = xd_mask[g];
            while m != 0 {
                let k = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let d = _mm_set1_ps(*xdp.add(k));
                let rp = CF_V_W1_MINUS_PACK.0.get_unchecked(k).as_ptr();
                for c in 0..VEC_H1 {
                    b1_v[c] = _mm_add_ps(b1_v[c], _mm_mul_ps(_mm_loadu_ps(rp.add(c * 4)), d));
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
            let a = _mm_loadu_ps(a1p.add(c * 4));
            let b = b1_v[c];
            let h0 = _mm_max_ps(_mm_add_ps(a, b), zero);
            let h1 = _mm_max_ps(_mm_sub_ps(a, b), zero);
            let hs = _mm_add_ps(h0, h1);
            let hd = _mm_sub_ps(h0, h1);
            _mm_storeu_ps(hsp.add(c * 4), hs);
            _mm_storeu_ps(hdp.add(c * 4), hd);
            hs_mask |= (_mm_movemask_ps(_mm_cmpneq_ps(hs, zero)) as u32 as u64) << (c * 4);
            hd_mask |= (_mm_movemask_ps(_mm_cmpneq_ps(hd, zero)) as u32 as u64) << (c * 4);
        }
        let live_clip = if CF_V_LIVE_H1 >= 64 {
            u64::MAX
        } else {
            (1u64 << CF_V_LIVE_H1) - 1
        };
        hs_mask &= live_clip;
        hd_mask &= live_clip;

        let mut a2_v = [zero; VEC_H2];
        let b2_ptr = CF_V_B2_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            a2_v[c] = _mm_loadu_ps(b2_ptr.add(c * 4));
        }
        while hs_mask != 0 {
            let h = hs_mask.trailing_zeros() as usize;
            hs_mask &= hs_mask - 1;
            let s = _mm_set1_ps(*hsp.add(h));
            let rp = CF_V_W2_PLUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                a2_v[c] = _mm_add_ps(a2_v[c], _mm_mul_ps(_mm_loadu_ps(rp.add(c * 4)), s));
            }
        }
        let mut b2_v = [zero; VEC_H2];
        while hd_mask != 0 {
            let h = hd_mask.trailing_zeros() as usize;
            hd_mask &= hd_mask - 1;
            let d = _mm_set1_ps(*hdp.add(h));
            let rp = CF_V_W2_MINUS_PACK.0.get_unchecked(h).as_ptr();
            for c in 0..VEC_H2 {
                b2_v[c] = _mm_add_ps(b2_v[c], _mm_mul_ps(_mm_loadu_ps(rp.add(c * 4)), d));
            }
        }
        let mut acc = zero;
        let wo_ptr = CF_V_W_OUT_PACK.0.as_ptr();
        for c in 0..VEC_H2 {
            let d = _mm_sub_ps(
                _mm_max_ps(_mm_add_ps(a2_v[c], b2_v[c]), zero),
                _mm_max_ps(_mm_sub_ps(a2_v[c], b2_v[c]), zero),
            );
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(wo_ptr.add(c * 4)), d));
        }
        let tot = _mm_add_ps(z_lin_v, acc);
        let s2 = _mm_add_ps(tot, _mm_movehl_ps(tot, tot));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s1)
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline]
fn eval_cf_full_simd(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    eval_cf_full_scalar(x0, x1)
}

#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
#[allow(dead_code)]
#[inline]
fn eval_cf_full_scalar(x0: &[f32; CF_VALUE_SIDE_DIM], x1: &[f32; CF_VALUE_SIDE_DIM]) -> f32 {
    let mut z_lin = 0.0f32;
    let mut xs = [0.0f32; CF_VALUE_SIDE_DIM];
    let mut xd = [0.0f32; CF_VALUE_SIDE_DIM];
    let mut xs_mask = [0u64; 3];
    let mut xd_mask = [0u64; 3];
    for k in 0..CF_VALUE_SIDE_DIM {
        let s = x0[k] + x1[k];
        let d = x0[k] - x1[k];
        xs[k] = s;
        xd[k] = d;
        if s != 0.0 {
            xs_mask[k >> 6] |= 1u64 << (k & 63);
        }
        if d != 0.0 {
            z_lin += CF_V_W_LIN_PACK.0[k] * d;
            xd_mask[k >> 6] |= 1u64 << (k & 63);
        }
    }
    let mut a1 = CF_V_B1_PACK.0;
    for g in 0..3 {
        let base = g * 64;
        let mut m = xs_mask[g] & CF_V_W1_PLUS_MASK[g];
        while m != 0 {
            let k = base + m.trailing_zeros() as usize;
            m &= m - 1;
            let s = xs[k];
            let row = &CF_V_W1_PLUS_PACK.0[k];
            for h in 0..CF_V_LIVE_H1_PAD {
                a1[h] += s * row[h];
            }
        }
    }
    let mut b1 = [0.0f32; CF_V_LIVE_H1_PAD];
    for g in 0..3 {
        let base = g * 64;
        let mut m = xd_mask[g] & CF_V_W1_MINUS_MASK[g];
        while m != 0 {
            let k = base + m.trailing_zeros() as usize;
            m &= m - 1;
            let d = xd[k];
            let row = &CF_V_W1_MINUS_PACK.0[k];
            for h in 0..CF_V_LIVE_H1_PAD {
                b1[h] += d * row[h];
            }
        }
    }
    let mut a2 = CF_V_B2_PACK.0;
    let mut b2 = [0.0f32; CF_VALUE_H2];
    for h in 0..CF_V_LIVE_H1 {
        let h0 = (a1[h] + b1[h]).max(0.0);
        let h1 = (a1[h] - b1[h]).max(0.0);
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
        let d = (a2[j] + b2[j]).max(0.0) - (a2[j] - b2[j]).max(0.0);
        z_res += CF_V_W_OUT_PACK.0[j] * d;
    }
    z_lin + z_res
}

// =========================================================================
// 15-rule Perish/Trap/Protect/Encore logit patch (< 1ns fast path)
// =========================================================================

#[inline]
fn active_perish_extra_side(st: &BattleState, info: &BattleStatic, side: usize) -> [f32; 16] {
    let mut e = [0.0f32; 16];
    let opp = side ^ 1;
    let act = st.active_idx(side).min(2);
    if st.mons[side][act].hp() == 0 {
        return e;
    }
    let my_alive_cnt = st.alive_count(side);
    let opp_alive_cnt = st.alive_count(opp);
    let is_encored = st.encore_turns(side) > 0;
    let enc_slot = st.encore_slot(side);
    let spec = info.mon(side, act);
    let mut has_ml = false;
    let mut has_ps = false;
    let mut has_prot = false;
    let mut has_true_phaze = false;
    let mut has_bp = false;
    let mut has_rec = false;
    for m in 0..4 {
        let mid = spec.moves[m];
        if mid == MOVE_NONE || st.mons[side][act].pp[m] == 0 || (is_encored && m != enc_slot) {
            continue;
        }
        let md = &MOVE_TABLE[mid as usize];
        match md.effect {
            MoveEffect::Protect => has_prot = true,
            MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::Rest => has_rec = true,
            MoveEffect::MeanLook => has_ml = true,
            MoveEffect::PerishSong => has_ps = true,
            MoveEffect::Phaze => has_true_phaze = true,
            MoveEffect::BatonPass => has_bp = true,
            _ => {}
        }
    }
    let is_trapped = st.has_vol(side, vol_flag::TRAPPED);
    let p_turns = st.perish_turns(side);
    let sc = st.stall_counter(side).min(3);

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

#[inline]
pub fn eval_cf_v8_perish_patch(
    st: &BattleState,
    info: &BattleStatic,
    x0: &[f32; CF_VALUE_SIDE_DIM],
    x1: &[f32; CF_VALUE_SIDE_DIM],
) -> f32 {
    if st.perish_turns(0) == 0
        && st.perish_turns(1) == 0
        && st.encore_turns(0) == 0
        && st.encore_turns(1) == 0
        && !st.has_vol(0, vol_flag::TRAPPED)
        && !st.has_vol(1, vol_flag::TRAPPED)
    {
        return 0.0;
    }
    let e0 = active_perish_extra_side(st, info, 0);
    let e1 = active_perish_extra_side(st, info, 1);
    let r0 = perish_rules_side(x0, x1, &e0, &e1);
    let r1 = perish_rules_side(x1, x0, &e1, &e0);
    let mut z = 0.0f32;
    for k in 0..CF_V_PERISH_RULE_DIM {
        z += CF_V_W_PERISH[k] * (r0[k] - r1[k]);
    }
    z
}

#[inline]
fn solve_2x2_0ulp(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let max_min = a.min(b).max(c.min(d));
    let min_max = a.max(c).min(b.max(d));
    if max_min >= min_max {
        return if max_min == min_max {
            max_min
        } else {
            0.5 * (max_min + min_max)
        };
    }
    let x = a - 0.5;
    let y = b - 0.5;
    let z = c - 0.5;
    let w = d - 0.5;
    let den = (x + w) - (y + z);
    if den.abs() <= 1e-12 {
        return 0.5 * (max_min + min_max);
    }
    let delta = ((x * w - y * z) / den).clamp(-0.5, 0.5);
    if delta >= 0.0 {
        (0.5 + delta).clamp(0.0, 1.0)
    } else {
        (1.0 - (0.5 - delta)).clamp(0.0, 1.0)
    }
}

#[inline]
pub fn eval_cf_v8_static(
    st: &BattleState,
    info: &BattleStatic,
    lut: &CfV8WorldLut,
    phys_lut: Option<&PhysicsWorldLut>,
    vnet_w: Option<&VnetWeights>,
    vnet_lut: Option<&VnetWorldLut>,
) -> f64 {
    match st.winner() {
        Winner::P1 => return 1.0,
        Winner::P2 => return 0.0,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    let n0 = st.alive_count(0);
    let n1 = st.alive_count(1);
    if n0 + n1 <= 3 {
        if let Some(w) = vnet_w {
            let base = eval_vnet_with_weights_lut(st, info, [0b111; 2], w, vnet_lut);
            if w.use_a1_base {
                return base;
            }
            return crate::relay::apply_relay_leaf_lift(
                st,
                info,
                vnet_lut.map(|l| &l.phys_lut).or(phys_lut),
                base,
            );
        }
        return eval_physics_detailed_with_lut(st, info, [0b111; 2], false, phys_lut).value;
    }
    let mut x0 = [0.0f32; CF_VALUE_SIDE_DIM];
    let mut x1 = [0.0f32; CF_VALUE_SIDE_DIM];
    extract_cf_v8_features_into(st, info, lut, &mut x0, &mut x1);
    let z = eval_cf_v8_logit_from_features(&x0, &x1) + eval_cf_v8_perish_patch(st, info, &x0, &x1);
    let z64 = (z as f64).clamp(-20.0, 20.0);
    let v_base = 1.0 / (1.0 + (-z64).exp());
    crate::relay::apply_relay_leaf_lift(st, info, phys_lut, v_base).clamp(0.000_1, 0.999_9)
}

fn eval_cf_v8_resolving_depth(
    st: &BattleState,
    info: &BattleStatic,
    lut: &CfV8WorldLut,
    phys_lut: Option<&PhysicsWorldLut>,
    vnet_w: Option<&VnetWeights>,
    vnet_lut: Option<&VnetWorldLut>,
    depth: u8,
) -> f64 {
    match st.winner() {
        Winner::P1 => return 1.0,
        Winner::P2 => return 0.0,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    let ph = st.phase();
    if ph == Phase::Normal || depth >= 2 {
        return eval_cf_v8_static(st, info, lut, phys_lut, vnet_w, vnet_lut);
    }
    let r0 = matches!(ph, Phase::ForceSwitchP1 | Phase::ForceSwitchBoth);
    let r1 = matches!(ph, Phase::ForceSwitchP2 | Phase::ForceSwitchBoth);
    let m0 = if r0 { legal_actions(st, info, 0) } else { gen2_castle_engine::ActionMask::empty() };
    let m1 = if r1 { legal_actions(st, info, 1) } else { gen2_castle_engine::ActionMask::empty() };
    let mut a0 = [Action::PASS; 2];
    let mut n0 = 0usize;
    for sl in 0..3 {
        let a = Action::switch_slot(sl);
        if m0.contains(a) && n0 < 2 {
            a0[n0] = a;
            n0 += 1;
        }
    }
    let mut a1 = [Action::PASS; 2];
    let mut n1 = 0usize;
    for sl in 0..3 {
        let a = Action::switch_slot(sl);
        if m1.contains(a) && n1 < 2 {
            a1[n1] = a;
            n1 += 1;
        }
    }
    let mut rng = FastRng::new(0x5EED_CF08);
    let _ = &mut rng;
    if r0 && !r1 && n0 > 0 {
        let mut best = f64::NEG_INFINITY;
        for i in 0..n0 {
            let mut sim = *st;
            step_noop(&mut sim, info, [a0[i], Action::PASS], &mut rng);
            let v = eval_cf_v8_resolving_depth(&sim, info, lut, phys_lut, vnet_w, vnet_lut, depth + 1);
            if v > best {
                best = v;
            }
        }
        return best;
    }
    if r1 && !r0 && n1 > 0 {
        let mut best = f64::INFINITY;
        for j in 0..n1 {
            let mut sim = *st;
            step_noop(&mut sim, info, [Action::PASS, a1[j]], &mut rng);
            let v = eval_cf_v8_resolving_depth(&sim, info, lut, phys_lut, vnet_w, vnet_lut, depth + 1);
            if v < best {
                best = v;
            }
        }
        return best;
    }
    if r0 && r1 && n0 > 0 && n1 > 0 {
        let mut mat = [[0.5f64; 2]; 2];
        for i in 0..n0 {
            for j in 0..n1 {
                let mut sim = *st;
                step_noop(&mut sim, info, [a0[i], a1[j]], &mut rng);
                mat[i][j] = eval_cf_v8_resolving_depth(&sim, info, lut, phys_lut, vnet_w, vnet_lut, depth + 1);
            }
        }
        return match (n0, n1) {
            (1, 1) => mat[0][0],
            (2, 1) => mat[0][0].max(mat[1][0]),
            (1, 2) => mat[0][0].min(mat[0][1]),
            _ => solve_2x2_0ulp(mat[0][0], mat[0][1], mat[1][0], mat[1][1]),
        };
    }
    eval_cf_v8_static(st, info, lut, phys_lut, vnet_w, vnet_lut)
}

#[inline]
pub fn eval_cf_v8_with_lut(
    st: &BattleState,
    info: &BattleStatic,
    lut: &CfV8WorldLut,
    phys_lut: Option<&PhysicsWorldLut>,
    vnet_w: Option<&VnetWeights>,
    vnet_lut: Option<&VnetWorldLut>,
) -> f64 {
    if st.phase() == Phase::Normal {
        eval_cf_v8_static(st, info, lut, phys_lut, vnet_w, vnet_lut)
    } else {
        eval_cf_v8_resolving_depth(st, info, lut, phys_lut, vnet_w, vnet_lut, 0)
    }
}

#[cfg(test)]
mod cf_v8_simd_tests {
    use super::*;

    #[test]
    fn eval_cf_v8_simd_matches_scalar_and_preserves_0ulp_antisym() {
        let mut x0 = [0.0f32; CF_VALUE_SIDE_DIM];
        let mut x1 = [0.0f32; CF_VALUE_SIDE_DIM];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for k in 0..CF_VALUE_SIDE_DIM {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if (seed >> 62) != 0 {
                x0[k] = (((seed >> 32) as i32 as f32) / (i32::MAX as f32)) * 1.5;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if (seed >> 62) != 0 {
                x1[k] = (((seed >> 32) as i32 as f32) / (i32::MAX as f32)) * 1.5;
            }
        }
        let s01 = eval_cf_full_scalar(&x0, &x1);
        let s10 = eval_cf_full_scalar(&x1, &x0);
        assert_eq!(s01.to_bits(), (-s10).to_bits());

        let v01 = eval_cf_v8_logit_from_features(&x0, &x1);
        let v10 = eval_cf_v8_logit_from_features(&x1, &x0);
        assert_eq!(v01.to_bits(), (-v10).to_bits());
        assert!((v01 - s01).abs() < 1e-4, "simd={v01} scalar={s01}");

        #[cfg(target_arch = "x86_64")]
        unsafe {
            let sse01 = eval_cf_full_sse2(&x0, &x1);
            let sse10 = eval_cf_full_sse2(&x1, &x0);
            assert_eq!(sse01.to_bits(), (-sse10).to_bits());
            assert!((sse01 - s01).abs() < 1e-4, "sse2={sse01} scalar={s01}");
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let avx01 = eval_cf_full_avx2(&x0, &x1);
                let avx10 = eval_cf_full_avx2(&x1, &x0);
                assert_eq!(avx01.to_bits(), (-avx10).to_bits());
                assert!((avx01 - s01).abs() < 1e-4, "avx2={avx01} scalar={s01}");
                if std::arch::is_x86_feature_detected!("avx512f") {
                    let zmm01 = eval_cf_full_avx512(&x0, &x1);
                    let zmm10 = eval_cf_full_avx512(&x1, &x0);
                    assert_eq!(zmm01.to_bits(), (-zmm10).to_bits());
                    assert!((zmm01 - s01).abs() < 1e-4, "avx512={zmm01} scalar={s01}");
                }
            }
        }
    }
}
