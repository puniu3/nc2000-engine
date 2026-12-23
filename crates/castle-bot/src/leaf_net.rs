//! Unified L1d-resident Siamese Per-Mon DeepSets residual value leaf (`V_net`, `K11`) for
//! `gen2-castle` (`3v3` through `1v1`, `Normal` & `ForceSwitch`/`BatonPass`).
//!
//! Structural guarantees (enforced by construction & unit tests):
//! - **0-ULP side antisymmetry**: `eval(swap(s, info)) == 1.0 - eval(s, info)` bit-for-bit.
//! - **0-ULP bench-permutation invariance**: bit-identical under any bench slot swap.
//! - **0-ULP unrevealed-bench invariance**: hidden bench specs never enter features or pooling.
//! - **Zero species/move/item ID fingerprints**: pure continuous physics + pairwise combat kits.
//! - **Single canonical extractor**: `extract_vnet_features` powers both live Rust inference and
//!   offline Python training export (`0-ULP` feature parity, Link 1).

#![allow(clippy::needless_range_loop)]

use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use gen2_castle_engine::dex_data::{
    type_is_physical, ItemKind, MoveEffect, ITEM_TABLE, MF_ALWAYS_HIT, MF_IGNORE_IMMUNITY,
    MF_MULTIHIT_2, MF_MULTIHIT_2_5, MOVE_NONE, MOVE_STRUGGLE, MOVE_TABLE, STAT_ITEM_LIGHT_BALL,
    STAT_ITEM_METAL_POWDER, STAT_ITEM_THICK_CLUB, TYPE_FLYING, TYPE_NONE,
};
use gen2_castle_engine::state::{
    stat_idx, vol_flag, Phase, Status, Weather, Winner, NEUTRAL_BOOSTS_TC,
};
use gen2_castle_engine::step::{
    apply_boost_stage, apply_castle_roll, castle_damage_base, castle_speed_x3360,
    exact_single_hit_bounds, type_effectiveness,
};
use gen2_castle_engine::{legal_actions, step_noop, Action, BattleState, BattleStatic, FastRng};

use crate::physics::{
    antisym_sigmoid, eval_physics_a1_for_vnet_with_lut, eval_physics_detailed,
    eval_physics_for_vnet_with_lut, PhysicsWorldLut,
};

pub const WEIGHT_MAGIC_G2C: [u8; 8] = *b"G2CV0001";
pub const WEIGHT_MAGIC_G2C_V2: [u8; 8] = *b"G2CV0002";
pub const WEIGHT_MAGIC_G2C_V2_F16: [u8; 8] = *b"G2CH0002";
pub const WEIGHT_MAGIC_G2C_V4: [u8; 8] = *b"G2CV0004";
pub const WEIGHT_MAGIC_G2C_V4_F16: [u8; 8] = *b"G2CH0004";
pub const MON_FEATS: usize = 119;
pub const MON_SELF_FEATS: usize = 96;
pub const FIELD_FEATS: usize = 69;
pub const LEGACY_MON_FEATS_V1: usize = 28;
pub const LEGACY_MON_FEATS_V4: usize = 40;
pub const LEGACY_MON_FEATS_V6: usize = 56;
pub const LEGACY_FIELD_FEATS_V1: usize = 20;
pub const LEGACY_FIELD_FEATS_V2: usize = 24;
pub const LEGACY_FIELD_FEATS_V4: usize = 28;
pub const LEGACY_FIELD_FEATS_V6: usize = 44;

/// Exact partition of `0..MON_FEATS` (`119`) into:
/// - `MON_STATIC_IDX` (83): world-static when `item_unchanged && pp_full` (precomputed in `VnetWorldLut`)
/// - `MON_STATUS_IDX` (6): status flags (all `0.0` when `status == Status::None`)
/// - `MON_DYN_IDX` (30): dynamic HP / PP / effective speed / pairwise combat features
pub(crate) const MON_STATIC_IDX: [usize; 83] = [
    0, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 18, 34, 35, 36, 37, 38, 39, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 62, 63, 64, 65,
    66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
    85,
    86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106,
    107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
];
pub(crate) const MON_STATUS_IDX: [usize; 6] = [4, 5, 6, 7, 8, 9];
pub(crate) const MON_DYN_IDX: [usize; 30] = [
    1, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 61, 83, 84,
];
/// Strictly self-only subset of `MON_DYN_IDX` (7 cols) used by `V10.5` (`mon_f == 96`).
pub(crate) const MON_DYN_SELF_IDX: [usize; 7] = [1, 19, 33, 40, 61, 83, 84];

#[inline(always)]
fn vnet_item_bucket(kind: ItemKind) -> usize {
    match kind {
        ItemKind::None => 0,
        ItemKind::Leftovers => 1,
        ItemKind::GoldBerry | ItemKind::BerryJuice => 2,
        ItemKind::Berry => 3,
        ItemKind::MintBerry => 4,
        ItemKind::MiracleBerry => 5,
        ItemKind::PrzCureBerry
        | ItemKind::PsnCureBerry
        | ItemKind::BurntBerry
        | ItemKind::IceBerry
        | ItemKind::BitterBerry => 6,
        ItemKind::QuickClaw => 7,
        ItemKind::FocusBand => 8,
        ItemKind::BrightPowder => 9,
        ItemKind::KingsRock => 10,
        ItemKind::ScopeLens | ItemKind::Stick | ItemKind::LuckyPunch => 11,
        ItemKind::ThickClub => 12,
        ItemKind::LightBall => 13,
        ItemKind::MetalPowder => 14,
        ItemKind::BerserkGene => 15,
        ItemKind::TypeBoost | ItemKind::MysteryBerry => 16,
    }
}

#[inline(always)]
fn vnet_move_fine_bits(mid: u8) -> u64 {
    let md = &MOVE_TABLE[mid as usize];
    let mut b = 0u64;
    if md.priority > 0 && md.category != 0 {
        b |= 1u64 << 29;
    }
    match md.effect {
        MoveEffect::HalfHeal => b |= 1u64 << 0,
        MoveEffect::WeatherHeal => b |= 1u64 << 1,
        MoveEffect::PainSplit => b |= 1u64 << 2,
        MoveEffect::Rest => b |= 1u64 << 3,
        MoveEffect::SleepTalk => b |= 1u64 << 4,
        MoveEffect::Snore => b |= 1u64 << 5,
        MoveEffect::HealBell => b |= 1u64 << 6,
        MoveEffect::Curse => b |= 1u64 << 7,
        MoveEffect::BellyDrum => b |= 1u64 << 8,
        MoveEffect::BoostSelf => match md.effect_param {
            0 => b |= 1u64 << 9,
            2 => b |= 1u64 << 10,
            1 | 3 => b |= 1u64 << 11,
            4 => b |= 1u64 << 12,
            _ => b |= 1u64 << 13,
        },
        MoveEffect::Minimize | MoveEffect::DefenseCurl => b |= 1u64 << 13,
        MoveEffect::StatusMove => match md.effect_param {
            3 => b |= 1u64 << 14,
            2 => b |= 1u64 << 15,
            6 | 5 => b |= 1u64 << 16,
            1 => b |= 1u64 << 17,
            _ => b |= 1u64 << 18,
        },
        MoveEffect::ConfusionMove | MoveEffect::Swagger => b |= 1u64 << 18,
        MoveEffect::Phaze => b |= 1u64 << 19,
        MoveEffect::Haze => b |= 1u64 << 20,
        MoveEffect::Encore => b |= 1u64 << 21,
        MoveEffect::PerishSong => b |= 1u64 << 22,
        MoveEffect::MeanLook => b |= 1u64 << 23,
        MoveEffect::LeechSeed => b |= 1u64 << 24,
        MoveEffect::Protect => b |= 1u64 << 25,
        MoveEffect::Substitute => b |= 1u64 << 26,
        MoveEffect::Pursuit => b |= 1u64 << 27,
        MoveEffect::SuperFang => b |= 1u64 << 28,
        MoveEffect::SelfDestruct => b |= 1u64 << 30,
        MoveEffect::HyperBeam => b |= 1u64 << 31,
        MoveEffect::Thief
        | MoveEffect::Weather
        | MoveEffect::Reflect
        | MoveEffect::LightScreen
        | MoveEffect::Safeguard => b |= 1u64 << 32,
        _ => {}
    }
    b
}

/// Extracted POV-symmetric features for one `BattleState` (`0-ULP` canonical).
#[derive(Clone, Copy, Debug)]
pub struct VnetFeatures {
    /// Per-side, per-slot (`0..3`) continuous physics + pairwise combat features.
    pub mon: [[[f32; MON_FEATS]; 3]; 2],
    /// Per-side active volatile + field + team summary features.
    pub field: [[f32; FIELD_FEATS]; 2],
    /// Bit `slot` set iff `state.mons[side][slot].is_alive()`.
    pub alive_mask: [u8; 2],
    /// Bit `slot` set iff `(revealed_mask[side] & (1 << slot)) != 0`.
    pub rev_mask: [u8; 2],
    /// Active party slot index `0..3` per side.
    pub active_idx: [u8; 2],
    /// Physics rule-base `s0` logit (P1 POV, exact 0-ULP antisymmetric).
    pub s0_logit: f32,
}

impl VnetFeatures {
    pub(crate) const ZERO: Self = Self {
        s0_logit: 0.0,
        alive_mask: [0; 2],
        rev_mask: [0; 2],
        active_idx: [0; 2],
        mon: [[[0.0; MON_FEATS]; 3]; 2],
        field: [[0.0; FIELD_FEATS]; 2],
    };
}

#[inline]
fn ordered_pair_f64(a: f64, b: f64) -> (f64, f64) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn move_acc_prob(
    acc_idx: u8,
    always_hit: bool,
    acc_boost: i8,
    eva_boost: i8,
    def_brightpowder: bool,
) -> f64 {
    if always_hit || acc_idx == 0 {
        return 1.0;
    }
    let base: f64 = match acc_idx {
        1 => 128.0 / 256.0,
        2 => 140.0 / 256.0,
        3 => 153.0 / 256.0,
        4 => 178.0 / 256.0,
        5 => 191.0 / 256.0,
        6 => 204.0 / 256.0,
        7 => 216.0 / 256.0,
        8 => 229.0 / 256.0,
        9 => 242.0 / 256.0,
        _ => 1.0,
    };
    let mut p = if acc_boost == 0 && eva_boost == 0 {
        base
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

/// Exact single-hit non-crit max damage for multihit (`Bonemerang`, `Double Kick`, etc.) & `Pursuit`
/// where `exact_single_hit_bounds` intentionally returns `None`.
fn multihit_or_pursuit_max_nc(
    ps: &BattleState,
    info: &BattleStatic,
    att_side: usize,
    mid: u8,
) -> Option<u16> {
    let md = &MOVE_TABLE[mid as usize];
    if (md.flags & (MF_MULTIHIT_2 | MF_MULTIHIT_2_5)) == 0 && md.effect != MoveEffect::Pursuit {
        return None;
    }
    if md.power == 0 {
        return Some(0);
    }
    let def_side = att_side ^ 1;
    let att_slot = ps.active_idx(att_side);
    let def_slot = ps.active_idx(def_side);
    let att_spec = info.mon(att_side, att_slot);
    let def_spec = info.mon(def_side, def_slot);
    let def_sp = def_spec.species_data();
    let move_type = md.move_type;
    let (type_mod, is_immune) = if (md.flags & MF_IGNORE_IMMUNITY) != 0 {
        (0, false)
    } else {
        type_effectiveness(move_type, def_sp.type1, def_sp.type2, ps.has_foresight(def_side))
    };
    if is_immune {
        return Some(0);
    }
    let is_phys = type_is_physical(move_type);
    let att_item = ps.mon_item_data(info, att_side, att_slot);
    let def_item = ps.mon_item_data(info, def_side, def_slot);
    let att_sp = att_spec.species_data();

    let atk_i = if is_phys { stat_idx::ATK } else { stat_idx::SPA };
    let def_i = if is_phys { stat_idx::DEF } else { stat_idx::SPD };
    let mut atk = apply_boost_stage(att_spec.stat(atk_i), ps.boost(att_side, atk_i));
    if is_phys && ps.mons[att_side][att_slot].status() == Status::Brn {
        atk = (atk >> 1).max(1);
    }
    if is_phys && att_sp.stat_item_kind == STAT_ITEM_THICK_CLUB && att_item.kind == ItemKind::ThickClub {
        atk <<= 1;
    } else if !is_phys && att_sp.stat_item_kind == STAT_ITEM_LIGHT_BALL && att_item.kind == ItemKind::LightBall {
        atk <<= 1;
    }
    atk = atk.clamp(1, 999);

    let mut def = apply_boost_stage(def_spec.stat(def_i), ps.boost(def_side, def_i));
    if def_sp.stat_item_kind == STAT_ITEM_METAL_POWDER && def_item.kind == ItemKind::MetalPowder {
        def += def >> 1;
    }
    if is_phys && ps.reflect_turns(def_side) > 0 {
        def <<= 1;
    } else if !is_phys && ps.lightscreen_turns(def_side) > 0 {
        def <<= 1;
    }
    def = def.clamp(1, 999);

    let has_type_item = att_item.kind == ItemKind::TypeBoost && att_item.boost_type == move_type;
    let is_stab = move_type != TYPE_NONE && (att_sp.type1 == move_type || att_sp.type2 == move_type);
    let base_nc = castle_damage_base(
        att_spec.level() as i32,
        md.power as i32,
        atk,
        def,
        is_phys,
        false,
        false,
        has_type_item,
        ps.weather(),
        move_type,
        is_stab,
        type_mod,
        false,
        1,
        1,
    );
    Some(apply_castle_roll(base_nc, 255).clamp(0, 9999) as u16)
}

/// Exact IEEE-754 round-to-nearest-even `f32 -> binary16` (`u16` bits).
/// Preserves exact sign symmetry: `f32_to_f16_bits(-x) == f32_to_f16_bits(x) ^ 0x8000` for all `x != 0`.
#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Round the full significand once. Pre-shifting a subnormal
        // discards the bits that distinguish a tie from just above it.
        let m = mant | 0x0080_0000;
        let shift = 14 - e;
        let half = 1 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let round_bit = 0x0000_1000u32;
    let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        let e2 = e + 1;
        if e2 >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn silu_f32x4(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let neg_x = vnegq_f32(x);
    let xc = vminq_f32(vmaxq_f32(neg_x, vdupq_n_f32(-87.3)), vdupq_n_f32(88.7));
    let n = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(std::f32::consts::LOG2_E)));
    let r = vfmsq_f32(xc, n, vdupq_n_f32(std::f32::consts::LN_2));
    let mut p = vfmaq_f32(vdupq_n_f32(0.041666668), r, vdupq_n_f32(0.008333334));
    p = vfmaq_f32(vdupq_n_f32(0.16666667), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
    let ni = vcvtq_s32_f32(n);
    let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
    let exp_neg = vmulq_f32(p, pow2);
    let denom = vaddq_f32(vdupq_n_f32(1.0), exp_neg);
    let mut inv = vrecpeq_f32(denom);
    inv = vmulq_f32(inv, vrecpsq_f32(denom, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(denom, inv));
    vmulq_f32(x, inv)
}

/// Accumulate one static feature across the padded 28-channel encoder.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_mon_accum_1(acc: *mut u16, w_row: *const u16, x_f32: f32) {
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        "ldp q2, q3, [{acc}, #32]",
        "fcvt h4, {x:s}",
        "ldp q16, q17, [{w}]",
        "ldp q18, q19, [{w}, #32]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v2.8h, v18.8h, v4.h[0]",
        "fmla v3.8h, v19.8h, v4.h[0]",
        "stp q0, q1, [{acc}]",
        "stp q2, q3, [{acc}, #32]",
        acc = in(reg) acc,
        w = in(reg) w_row,
        x = in(vreg) x_f32,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_mon_finish_dyn(
    acc_in: *const u16,
    xp: *const f32,
    w_reord_h: *const u16,
    out_f32: *mut f32,
) {
    // Runs `STATUS_6` (`xp[4..10]`, single-check skip for healthy mons) + `DYNAMIC_30`
    // (`xp[1]`, `xp[19..34]`, `xp[40..51]`, `[xp[61], xp[83], xp[84]]`) register-resident across
    // 2 independent FP16 accumulator banks (`v0..v3` + `v24..v27`, all caller-saved) with 4-wide
    // `fcvtn`, then converts `28` lanes `f16 -> f32` into `out_f32`.
    let w_st = w_reord_h.add(MON_STATIC_IDX.len() * 32);
    let w_d1 = w_reord_h.add((MON_STATIC_IDX.len() + 6) * 32);
    let w_d19 = w_reord_h.add((MON_STATIC_IDX.len() + 7) * 32);
    let w_d40 = w_reord_h.add((MON_STATIC_IDX.len() + 22) * 32);
    let p_st = xp.add(4);
    let p_19 = xp.add(19);
    let p_40 = xp.add(40);
    let tail3: [f32; 4] = [*xp.add(61), *xp.add(83), *xp.add(84), 0.0];
    let p_t3 = tail3.as_ptr();
    let cnt_st: usize = 6;
    let cnt_19_4: usize = 3; // 3 * 4 = 12 of 15 (`19..31`), tail 3 (`31..34`)
    let cnt_40_4: usize = 2; // 2 * 4 = 8 of 11 (`40..48`), tail 3 (`48..51`)
    let x1 = *xp.add(1);
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        "ldp q2, q3, [{acc}, #32]",
        "movi v24.2d, #0",
        "movi v25.2d, #0",
        "movi v26.2d, #0",
        "movi v27.2d, #0",
        // Fast check: healthy mons have all 6 status floats (`xp[4..10]`, non-negative) == 0.
        "ldp x9, x10, [{p_st}]",
        "ldr x11, [{p_st}, #16]",
        "orr x9, x9, x10",
        "orr x9, x9, x11",
        "cbz x9, 1f",
        "2:",
        "ldr s4, [{p_st}], #4",
        "fcmp s4, #0.0",
        "b.eq 3f",
        "fcvt h4, s4",
        "ldp q16, q17, [{w_st}]",
        "ldp q18, q19, [{w_st}, #32]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v2.8h, v18.8h, v4.h[0]",
        "fmla v3.8h, v19.8h, v4.h[0]",
        "3:",
        "add {w_st}, {w_st}, #64",
        "subs {cnt_st}, {cnt_st}, #1",
        "b.ne 2b",
        "1:",
        // k = 1 (`hp_frac`) -> bank 1 (`v24..v27`)
        "fcvt h4, {x1:s}",
        "ldp q16, q17, [{w_d1}]",
        "ldp q18, q19, [{w_d1}, #32]",
        "fmla v24.8h, v16.8h, v4.h[0]",
        "fmla v25.8h, v17.8h, v4.h[0]",
        "fmla v26.8h, v18.8h, v4.h[0]",
        "fmla v27.8h, v19.8h, v4.h[0]",
        // k = 19..=30 (`3 × 4` features, 2-bank interleaved!)
        "4:",
        "ldr q4, [{p_19}], #16",
        "fcvtn v4.4h, v4.4s",
        "ldp q16, q17, [{w_d19}]",
        "ldp q18, q19, [{w_d19}, #32]",
        "ldp q20, q21, [{w_d19}, #64]",
        "ldp q22, q23, [{w_d19}, #96]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v2.8h, v18.8h, v4.h[0]",
        "fmla v3.8h, v19.8h, v4.h[0]",
        "fmla v24.8h, v20.8h, v4.h[1]",
        "fmla v25.8h, v21.8h, v4.h[1]",
        "fmla v26.8h, v22.8h, v4.h[1]",
        "fmla v27.8h, v23.8h, v4.h[1]",
        "ldp q16, q17, [{w_d19}, #128]",
        "ldp q18, q19, [{w_d19}, #160]",
        "ldp q20, q21, [{w_d19}, #192]",
        "ldp q22, q23, [{w_d19}, #224]",
        "add {w_d19}, {w_d19}, #256",
        "fmla v0.8h, v16.8h, v4.h[2]",
        "fmla v1.8h, v17.8h, v4.h[2]",
        "fmla v2.8h, v18.8h, v4.h[2]",
        "fmla v3.8h, v19.8h, v4.h[2]",
        "fmla v24.8h, v20.8h, v4.h[3]",
        "fmla v25.8h, v21.8h, v4.h[3]",
        "fmla v26.8h, v22.8h, v4.h[3]",
        "fmla v27.8h, v23.8h, v4.h[3]",
        "subs {cnt_19}, {cnt_19}, #1",
        "b.ne 4b",
        // Tail k = 31..=33 (3 features; safe to load 16B since `xp` has 119 f32s)
        "ldr q4, [{p_19}]",
        "fcvtn v4.4h, v4.4s",
        "ldp q16, q17, [{w_d19}]",
        "ldp q18, q19, [{w_d19}, #32]",
        "ldp q20, q21, [{w_d19}, #64]",
        "ldp q22, q23, [{w_d19}, #96]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v2.8h, v18.8h, v4.h[0]",
        "fmla v3.8h, v19.8h, v4.h[0]",
        "fmla v24.8h, v20.8h, v4.h[1]",
        "fmla v25.8h, v21.8h, v4.h[1]",
        "fmla v26.8h, v22.8h, v4.h[1]",
        "fmla v27.8h, v23.8h, v4.h[1]",
        "ldp q16, q17, [{w_d19}, #128]",
        "ldp q18, q19, [{w_d19}, #160]",
        "fmla v0.8h, v16.8h, v4.h[2]",
        "fmla v1.8h, v17.8h, v4.h[2]",
        "fmla v2.8h, v18.8h, v4.h[2]",
        "fmla v3.8h, v19.8h, v4.h[2]",
        // k = 40..=47 (`2 × 4` features, 2-bank interleaved!)
        "5:",
        "ldr q4, [{p_40}], #16",
        "fcvtn v4.4h, v4.4s",
        "ldp q16, q17, [{w_d40}]",
        "ldp q18, q19, [{w_d40}, #32]",
        "ldp q20, q21, [{w_d40}, #64]",
        "ldp q22, q23, [{w_d40}, #96]",
        "fmla v24.8h, v16.8h, v4.h[0]",
        "fmla v25.8h, v17.8h, v4.h[0]",
        "fmla v26.8h, v18.8h, v4.h[0]",
        "fmla v27.8h, v19.8h, v4.h[0]",
        "fmla v0.8h, v20.8h, v4.h[1]",
        "fmla v1.8h, v21.8h, v4.h[1]",
        "fmla v2.8h, v22.8h, v4.h[1]",
        "fmla v3.8h, v23.8h, v4.h[1]",
        "ldp q16, q17, [{w_d40}, #128]",
        "ldp q18, q19, [{w_d40}, #160]",
        "ldp q20, q21, [{w_d40}, #192]",
        "ldp q22, q23, [{w_d40}, #224]",
        "add {w_d40}, {w_d40}, #256",
        "fmla v24.8h, v16.8h, v4.h[2]",
        "fmla v25.8h, v17.8h, v4.h[2]",
        "fmla v26.8h, v18.8h, v4.h[2]",
        "fmla v27.8h, v19.8h, v4.h[2]",
        "fmla v0.8h, v20.8h, v4.h[3]",
        "fmla v1.8h, v21.8h, v4.h[3]",
        "fmla v2.8h, v22.8h, v4.h[3]",
        "fmla v3.8h, v23.8h, v4.h[3]",
        "subs {cnt_40}, {cnt_40}, #1",
        "b.ne 5b",
        // Tail k = 48..=50 (3 features; safe to load 16B since `xp` has 119 f32s)
        "ldr q4, [{p_40}]",
        "fcvtn v4.4h, v4.4s",
        "ldp q16, q17, [{w_d40}]",
        "ldp q18, q19, [{w_d40}, #32]",
        "ldp q20, q21, [{w_d40}, #64]",
        "ldp q22, q23, [{w_d40}, #96]",
        "fmla v24.8h, v16.8h, v4.h[0]",
        "fmla v25.8h, v17.8h, v4.h[0]",
        "fmla v26.8h, v18.8h, v4.h[0]",
        "fmla v27.8h, v19.8h, v4.h[0]",
        "fmla v0.8h, v20.8h, v4.h[1]",
        "fmla v1.8h, v21.8h, v4.h[1]",
        "fmla v2.8h, v22.8h, v4.h[1]",
        "fmla v3.8h, v23.8h, v4.h[1]",
        "ldp q16, q17, [{w_d40}, #128]",
        "ldp q18, q19, [{w_d40}, #160]",
        "add {w_d40}, {w_d40}, #192",
        "fmla v24.8h, v16.8h, v4.h[2]",
        "fmla v25.8h, v17.8h, v4.h[2]",
        "fmla v26.8h, v18.8h, v4.h[2]",
        "fmla v27.8h, v19.8h, v4.h[2]",
        // V9 dynamic tail: k = 61 (`eff_spe`), 83 (`tot_pp`), 84 (`min_nz_pp`)
        "ldr q4, [{p_t3}]",
        "fcvtn v4.4h, v4.4s",
        "ldp q16, q17, [{w_d40}]",
        "ldp q18, q19, [{w_d40}, #32]",
        "ldp q20, q21, [{w_d40}, #64]",
        "ldp q22, q23, [{w_d40}, #96]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v2.8h, v18.8h, v4.h[0]",
        "fmla v3.8h, v19.8h, v4.h[0]",
        "fmla v24.8h, v20.8h, v4.h[1]",
        "fmla v25.8h, v21.8h, v4.h[1]",
        "fmla v26.8h, v22.8h, v4.h[1]",
        "fmla v27.8h, v23.8h, v4.h[1]",
        "ldp q16, q17, [{w_d40}, #128]",
        "ldp q18, q19, [{w_d40}, #160]",
        "fmla v0.8h, v16.8h, v4.h[2]",
        "fmla v1.8h, v17.8h, v4.h[2]",
        "fmla v2.8h, v18.8h, v4.h[2]",
        "fmla v3.8h, v19.8h, v4.h[2]",
        // Combine banks & convert 28 lanes `f16 -> f32` into `out_f32[0..28]`
        "fadd v0.8h, v0.8h, v24.8h",
        "fadd v1.8h, v1.8h, v25.8h",
        "fadd v2.8h, v2.8h, v26.8h",
        "fadd v3.8h, v3.8h, v27.8h",
        "fcvtl v16.4s, v0.4h",
        "fcvtl2 v17.4s, v0.8h",
        "fcvtl v18.4s, v1.4h",
        "fcvtl2 v19.4s, v1.8h",
        "fcvtl v20.4s, v2.4h",
        "fcvtl2 v21.4s, v2.8h",
        "fcvtl v22.4s, v3.4h",
        "stp q16, q17, [{out}]",
        "stp q18, q19, [{out}, #32]",
        "stp q20, q21, [{out}, #64]",
        "str q22, [{out}, #96]",
        acc = in(reg) acc_in,
        x1 = in(vreg) x1,
        w_d1 = in(reg) w_d1,
        w_st = inout(reg) w_st => _,
        w_d19 = inout(reg) w_d19 => _,
        w_d40 = inout(reg) w_d40 => _,
        p_st = inout(reg) p_st => _,
        p_19 = inout(reg) p_19 => _,
        p_40 = inout(reg) p_40 => _,
        p_t3 = in(reg) p_t3,
        cnt_st = inout(reg) cnt_st => _,
        cnt_19 = inout(reg) cnt_19_4 => _,
        cnt_40 = inout(reg) cnt_40_4 => _,
        out = in(reg) out_f32,
        out("x9") _, out("x10") _, out("x11") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_layer1_pass(
    b_init: Option<*const u16>,
    x_buf: *const f32,
    w_main: *const u16,
    w_bench1: *const u16,
    max_nb: usize,
    out_f32: *mut f32,
) {
    // Accumulates 48 outputs across 2 independent caller-saved banks (`v0..v5` + `v24..v29`)
    // using 4-wide `fcvtn` and branchless dense loops over `0..cnt_dense`, optional `w_bench1`
    // (`28` rows when `max_nb == 1`), and `84..156` (`FIELD_FEATS_PAD = 72 = 18 × 4`, padded with
    // zero rows for `153..156`), eliminating unpredictable sparse-field branches with 0-ULP parity!
    let px = x_buf;
    let pw = w_main;
    let cnt_dense4: usize = if max_nb >= 2 { 21 } else { 7 }; // 84/4 or 28/4
    let px_b = x_buf.add(28);
    let pw_b = w_bench1;
    let cnt_b4: usize = if max_nb == 1 { 7 } else { 0 }; // 28/4
    let px_f = x_buf.add(84);
    let pw_f = w_main.add(84 * 48);
    let cnt_f4: usize = (FIELD_FEATS + 3) / 4; // (69 + 3)/4 = 18 (lanes 69..72 are 0.0!)
    let has_b: usize = if b_init.is_some() { 1 } else { 0 };
    let b_ptr: *const u16 = b_init.unwrap_or(w_main);

    core::arch::asm!(
        "movi v24.2d, #0",
        "movi v25.2d, #0",
        "movi v26.2d, #0",
        "movi v27.2d, #0",
        "movi v28.2d, #0",
        "movi v29.2d, #0",
        "cbz {has_b}, 1f",
        "ldp q0, q1, [{bp}]",
        "ldp q2, q3, [{bp}, #32]",
        "ldp q4, q5, [{bp}, #64]",
        "b 2f",
        "1:",
        "movi v0.2d, #0",
        "movi v1.2d, #0",
        "movi v2.2d, #0",
        "movi v3.2d, #0",
        "movi v4.2d, #0",
        "movi v5.2d, #0",
        // Dense `0..cnt_dense` (`4` features per iter, 2 banks)
        "2:",
        "ldr q6, [{px}], #16",
        "fcvtn v6.4h, v6.4s",
        "ldp q16, q17, [{pw}]",
        "ldp q18, q19, [{pw}, #32]",
        "ldp q20, q21, [{pw}, #64]",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v3.8h, v19.8h, v6.h[0]",
        "fmla v4.8h, v20.8h, v6.h[0]",
        "fmla v5.8h, v21.8h, v6.h[0]",
        "ldp q16, q17, [{pw}, #96]",
        "ldp q18, q19, [{pw}, #128]",
        "ldp q20, q21, [{pw}, #160]",
        "fmla v24.8h, v16.8h, v6.h[1]",
        "fmla v25.8h, v17.8h, v6.h[1]",
        "fmla v26.8h, v18.8h, v6.h[1]",
        "fmla v27.8h, v19.8h, v6.h[1]",
        "fmla v28.8h, v20.8h, v6.h[1]",
        "fmla v29.8h, v21.8h, v6.h[1]",
        "ldp q16, q17, [{pw}, #192]",
        "ldp q18, q19, [{pw}, #224]",
        "ldp q20, q21, [{pw}, #256]",
        "fmla v0.8h, v16.8h, v6.h[2]",
        "fmla v1.8h, v17.8h, v6.h[2]",
        "fmla v2.8h, v18.8h, v6.h[2]",
        "fmla v3.8h, v19.8h, v6.h[2]",
        "fmla v4.8h, v20.8h, v6.h[2]",
        "fmla v5.8h, v21.8h, v6.h[2]",
        "ldp q16, q17, [{pw}, #288]",
        "ldp q18, q19, [{pw}, #320]",
        "ldp q20, q21, [{pw}, #352]",
        "add {pw}, {pw}, #384",
        "fmla v24.8h, v16.8h, v6.h[3]",
        "fmla v25.8h, v17.8h, v6.h[3]",
        "fmla v26.8h, v18.8h, v6.h[3]",
        "fmla v27.8h, v19.8h, v6.h[3]",
        "fmla v28.8h, v20.8h, v6.h[3]",
        "fmla v29.8h, v21.8h, v6.h[3]",
        "subs {cnt_dense}, {cnt_dense}, #1",
        "b.ne 2b",
        // Optional fused bench1 (`28 = 7 × 4` rows when `max_nb == 1`)
        "cbz {cnt_b}, 4f",
        "3:",
        "ldr q6, [{px_b}], #16",
        "fcvtn v6.4h, v6.4s",
        "ldp q16, q17, [{pw_b}]",
        "ldp q18, q19, [{pw_b}, #32]",
        "ldp q20, q21, [{pw_b}, #64]",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v3.8h, v19.8h, v6.h[0]",
        "fmla v4.8h, v20.8h, v6.h[0]",
        "fmla v5.8h, v21.8h, v6.h[0]",
        "ldp q16, q17, [{pw_b}, #96]",
        "ldp q18, q19, [{pw_b}, #128]",
        "ldp q20, q21, [{pw_b}, #160]",
        "fmla v24.8h, v16.8h, v6.h[1]",
        "fmla v25.8h, v17.8h, v6.h[1]",
        "fmla v26.8h, v18.8h, v6.h[1]",
        "fmla v27.8h, v19.8h, v6.h[1]",
        "fmla v28.8h, v20.8h, v6.h[1]",
        "fmla v29.8h, v21.8h, v6.h[1]",
        "ldp q16, q17, [{pw_b}, #192]",
        "ldp q18, q19, [{pw_b}, #224]",
        "ldp q20, q21, [{pw_b}, #256]",
        "fmla v0.8h, v16.8h, v6.h[2]",
        "fmla v1.8h, v17.8h, v6.h[2]",
        "fmla v2.8h, v18.8h, v6.h[2]",
        "fmla v3.8h, v19.8h, v6.h[2]",
        "fmla v4.8h, v20.8h, v6.h[2]",
        "fmla v5.8h, v21.8h, v6.h[2]",
        "ldp q16, q17, [{pw_b}, #288]",
        "ldp q18, q19, [{pw_b}, #320]",
        "ldp q20, q21, [{pw_b}, #352]",
        "add {pw_b}, {pw_b}, #384",
        "fmla v24.8h, v16.8h, v6.h[3]",
        "fmla v25.8h, v17.8h, v6.h[3]",
        "fmla v26.8h, v18.8h, v6.h[3]",
        "fmla v27.8h, v19.8h, v6.h[3]",
        "fmla v28.8h, v20.8h, v6.h[3]",
        "fmla v29.8h, v21.8h, v6.h[3]",
        "subs {cnt_b}, {cnt_b}, #1",
        "b.ne 3b",
        // Dense branchless field `84..128` (`44 = 11 × 4` features, zero branch mispredictions!)
        "4:",
        "ldr q6, [{px_f}], #16",
        "fcvtn v6.4h, v6.4s",
        "ldp q16, q17, [{pw_f}]",
        "ldp q18, q19, [{pw_f}, #32]",
        "ldp q20, q21, [{pw_f}, #64]",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v3.8h, v19.8h, v6.h[0]",
        "fmla v4.8h, v20.8h, v6.h[0]",
        "fmla v5.8h, v21.8h, v6.h[0]",
        "ldp q16, q17, [{pw_f}, #96]",
        "ldp q18, q19, [{pw_f}, #128]",
        "ldp q20, q21, [{pw_f}, #160]",
        "fmla v24.8h, v16.8h, v6.h[1]",
        "fmla v25.8h, v17.8h, v6.h[1]",
        "fmla v26.8h, v18.8h, v6.h[1]",
        "fmla v27.8h, v19.8h, v6.h[1]",
        "fmla v28.8h, v20.8h, v6.h[1]",
        "fmla v29.8h, v21.8h, v6.h[1]",
        "ldp q16, q17, [{pw_f}, #192]",
        "ldp q18, q19, [{pw_f}, #224]",
        "ldp q20, q21, [{pw_f}, #256]",
        "fmla v0.8h, v16.8h, v6.h[2]",
        "fmla v1.8h, v17.8h, v6.h[2]",
        "fmla v2.8h, v18.8h, v6.h[2]",
        "fmla v3.8h, v19.8h, v6.h[2]",
        "fmla v4.8h, v20.8h, v6.h[2]",
        "fmla v5.8h, v21.8h, v6.h[2]",
        "ldp q16, q17, [{pw_f}, #288]",
        "ldp q18, q19, [{pw_f}, #320]",
        "ldp q20, q21, [{pw_f}, #352]",
        "add {pw_f}, {pw_f}, #384",
        "fmla v24.8h, v16.8h, v6.h[3]",
        "fmla v25.8h, v17.8h, v6.h[3]",
        "fmla v26.8h, v18.8h, v6.h[3]",
        "fmla v27.8h, v19.8h, v6.h[3]",
        "fmla v28.8h, v20.8h, v6.h[3]",
        "fmla v29.8h, v21.8h, v6.h[3]",
        "subs {cnt_f}, {cnt_f}, #1",
        "b.ne 4b",
        // Combine banks & convert 48 lanes `f16 -> f32` into `out_f32[0..48]`
        "fadd v0.8h, v0.8h, v24.8h",
        "fadd v1.8h, v1.8h, v25.8h",
        "fadd v2.8h, v2.8h, v26.8h",
        "fadd v3.8h, v3.8h, v27.8h",
        "fadd v4.8h, v4.8h, v28.8h",
        "fadd v5.8h, v5.8h, v29.8h",
        "fcvtl v16.4s, v0.4h",
        "fcvtl2 v17.4s, v0.8h",
        "fcvtl v18.4s, v1.4h",
        "fcvtl2 v19.4s, v1.8h",
        "stp q16, q17, [{out}]",
        "stp q18, q19, [{out}, #32]",
        "fcvtl v16.4s, v2.4h",
        "fcvtl2 v17.4s, v2.8h",
        "fcvtl v18.4s, v3.4h",
        "fcvtl2 v19.4s, v3.8h",
        "stp q16, q17, [{out}, #64]",
        "stp q18, q19, [{out}, #96]",
        "fcvtl v16.4s, v4.4h",
        "fcvtl2 v17.4s, v4.8h",
        "fcvtl v18.4s, v5.4h",
        "fcvtl2 v19.4s, v5.8h",
        "stp q16, q17, [{out}, #128]",
        "stp q18, q19, [{out}, #160]",
        has_b = in(reg) has_b,
        bp = in(reg) b_ptr,
        px = inout(reg) px => _,
        pw = inout(reg) pw => _,
        cnt_dense = inout(reg) cnt_dense4 => _,
        px_b = inout(reg) px_b => _,
        pw_b = inout(reg) pw_b => _,
        cnt_b = inout(reg) cnt_b4 => _,
        px_f = inout(reg) px_f => _,
        pw_f = inout(reg) pw_f => _,
        cnt_f = inout(reg) cnt_f4 => _,
        out = in(reg) out_f32,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_layer2_pair(
    b2_h: *const u16,
    h01: *const f32,
    h10: *const f32,
    w2_h: *const u16,
    out01_f32: *mut f32,
    out10_f32: *mut f32,
) {
    // Accumulates both `u01` (`v0..v2` + `v24..v26`) and `u10` (`v3..v5` + `v27..v29`)
    // across 2 banks with 4-wide `fcvtn` (`48 = 12 × 4` iterations).
    let p0 = h01;
    let p1 = h10;
    let pw = w2_h;
    let cnt4: usize = 12;
    core::arch::asm!(
        "ldp q0, q1, [{b2}]",
        "ldr q2, [{b2}, #32]",
        "mov v3.16b, v0.16b",
        "mov v4.16b, v1.16b",
        "mov v5.16b, v2.16b",
        "movi v24.2d, #0",
        "movi v25.2d, #0",
        "movi v26.2d, #0",
        "movi v27.2d, #0",
        "movi v28.2d, #0",
        "movi v29.2d, #0",
        "2:",
        "ldr q6, [{p0}], #16",
        "ldr q7, [{p1}], #16",
        "fcvtn v6.4h, v6.4s",
        "fcvtn v7.4h, v7.4s",
        "ldp q16, q17, [{pw}]",
        "ldr q18, [{pw}, #32]",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v3.8h, v16.8h, v7.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v4.8h, v17.8h, v7.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v5.8h, v18.8h, v7.h[0]",
        "ldp q16, q17, [{pw}, #48]",
        "ldr q18, [{pw}, #80]",
        "fmla v24.8h, v16.8h, v6.h[1]",
        "fmla v27.8h, v16.8h, v7.h[1]",
        "fmla v25.8h, v17.8h, v6.h[1]",
        "fmla v28.8h, v17.8h, v7.h[1]",
        "fmla v26.8h, v18.8h, v6.h[1]",
        "fmla v29.8h, v18.8h, v7.h[1]",
        "ldp q16, q17, [{pw}, #96]",
        "ldr q18, [{pw}, #128]",
        "fmla v0.8h, v16.8h, v6.h[2]",
        "fmla v3.8h, v16.8h, v7.h[2]",
        "fmla v1.8h, v17.8h, v6.h[2]",
        "fmla v4.8h, v17.8h, v7.h[2]",
        "fmla v2.8h, v18.8h, v6.h[2]",
        "fmla v5.8h, v18.8h, v7.h[2]",
        "ldp q16, q17, [{pw}, #144]",
        "ldr q18, [{pw}, #176]",
        "add {pw}, {pw}, #192",
        "fmla v24.8h, v16.8h, v6.h[3]",
        "fmla v27.8h, v16.8h, v7.h[3]",
        "fmla v25.8h, v17.8h, v6.h[3]",
        "fmla v28.8h, v17.8h, v7.h[3]",
        "fmla v26.8h, v18.8h, v6.h[3]",
        "fmla v29.8h, v18.8h, v7.h[3]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        "fadd v0.8h, v0.8h, v24.8h",
        "fadd v1.8h, v1.8h, v25.8h",
        "fadd v2.8h, v2.8h, v26.8h",
        "fadd v3.8h, v3.8h, v27.8h",
        "fadd v4.8h, v4.8h, v28.8h",
        "fadd v5.8h, v5.8h, v29.8h",
        // Convert `u01` and `u10` `f16 -> f32`
        "fcvtl v16.4s, v0.4h",
        "fcvtl2 v17.4s, v0.8h",
        "fcvtl v18.4s, v1.4h",
        "fcvtl2 v19.4s, v1.8h",
        "fcvtl v20.4s, v2.4h",
        "fcvtl2 v21.4s, v2.8h",
        "stp q16, q17, [{o0}]",
        "stp q18, q19, [{o0}, #32]",
        "stp q20, q21, [{o0}, #64]",
        "fcvtl v16.4s, v3.4h",
        "fcvtl2 v17.4s, v3.8h",
        "fcvtl v18.4s, v4.4h",
        "fcvtl2 v19.4s, v4.8h",
        "fcvtl v20.4s, v5.4h",
        "fcvtl2 v21.4s, v5.8h",
        "stp q16, q17, [{o1}]",
        "stp q18, q19, [{o1}, #32]",
        "stp q20, q21, [{o1}, #64]",
        b2 = in(reg) b2_h,
        p0 = inout(reg) p0 => _,
        p1 = inout(reg) p1 => _,
        pw = inout(reg) pw => _,
        cnt = inout(reg) cnt4 => _,
        o0 = in(reg) out01_f32,
        o1 = in(reg) out10_f32,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v6") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _,
        out("v19") _, out("v20") _, out("v21") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_mon16_accum_1(acc: *mut u16, w_row: *const u16, x_f32: f32) {
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        "fcvt h4, {x:s}",
        "ldp q16, q17, [{w}]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "stp q0, q1, [{acc}]",
        acc = in(reg) acc,
        w = in(reg) w_row,
        x = in(vreg) x_f32,
        out("v0") _, out("v1") _, out("v4") _, out("v16") _, out("v17") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_mon16_finish_dyn(
    acc_in: *const u16,
    xp: *const f32,
    w_reord_h16: *const u16,
    out_f32: *mut f32,
) {
    // Runs `STATUS_6` (zero-skip) + `DYNAMIC_30` (`xp[1]`, `xp[19..34]` 2x-unrolled,
    // `xp[40..51]` 2x-unrolled, `xp[61]`, `xp[83]`, `xp[84]`) completely register-resident
    // in `v0, v1.8h` (`16` lanes = 2 regs!), then converts `f16 -> f32`!
    let w_st = w_reord_h16.add(MON_STATIC_IDX.len() * 16);
    let w_d1 = w_reord_h16.add((MON_STATIC_IDX.len() + 6) * 16);
    let w_d19 = w_reord_h16.add((MON_STATIC_IDX.len() + 7) * 16);
    let w_d40 = w_reord_h16.add((MON_STATIC_IDX.len() + 22) * 16);
    let p_st = xp.add(4);
    let p_19 = xp.add(19);
    let p_40 = xp.add(40);
    let x61 = *xp.add(61);
    let p_83 = xp.add(83);
    let cnt_st: usize = 6;
    let cnt_19_pairs: usize = 7; // 14 + 1 tail = 15
    let cnt_40_pairs: usize = 5; // 10 + 1 tail = 11
    let x1 = *xp.add(1);
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        // STATUS_6 (`xp[4..10]`): zero-skip healthy mons!
        "2:",
        "ldr s4, [{p_st}], #4",
        "fcmp s4, #0.0",
        "b.eq 3f",
        "fcvt h4, s4",
        "ldp q16, q17, [{w_st}]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "3:",
        "add {w_st}, {w_st}, #32",
        "subs {cnt_st}, {cnt_st}, #1",
        "b.ne 2b",
        // k = 1 (`hp_frac`)
        "fcvt h4, {x1:s}",
        "ldp q16, q17, [{w_d1}]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        // k = 19..=32 (7 pairs = 14 rows, 64B cache line / iter!)
        "4:",
        "ldp s4, s5, [{p_19}], #8",
        "fcvt h4, s4",
        "fcvt h5, s5",
        "ldp q16, q17, [{w_d19}]",
        "ldp q18, q19, [{w_d19}, #32]",
        "add {w_d19}, {w_d19}, #64",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v0.8h, v18.8h, v5.h[0]",
        "fmla v1.8h, v19.8h, v5.h[0]",
        "subs {cnt_19}, {cnt_19}, #1",
        "b.ne 4b",
        // k = 33 (tail)
        "ldr s4, [{p_19}]",
        "fcvt h4, s4",
        "ldp q16, q17, [{w_d19}]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        // k = 40..=49 (5 pairs = 10 rows, 64B cache line / iter!)
        "5:",
        "ldp s4, s5, [{p_40}], #8",
        "fcvt h4, s4",
        "fcvt h5, s5",
        "ldp q16, q17, [{w_d40}]",
        "ldp q18, q19, [{w_d40}, #32]",
        "add {w_d40}, {w_d40}, #64",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v0.8h, v18.8h, v5.h[0]",
        "fmla v1.8h, v19.8h, v5.h[0]",
        "subs {cnt_40}, {cnt_40}, #1",
        "b.ne 5b",
        // k = 50 (tail) + k = 61 (`eff_spe`)
        "ldr s4, [{p_40}]",
        "fcvt h4, s4",
        "fcvt h5, {x61:s}",
        "ldp q16, q17, [{w_d40}]",
        "ldp q18, q19, [{w_d40}, #32]",
        "add {w_d40}, {w_d40}, #64",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v0.8h, v18.8h, v5.h[0]",
        "fmla v1.8h, v19.8h, v5.h[0]",
        // k = 83, 84 (`tot_pp`, `min_nz_pp`)
        "ldp s4, s5, [{p_83}]",
        "fcvt h4, s4",
        "fcvt h5, s5",
        "ldp q16, q17, [{w_d40}]",
        "ldp q18, q19, [{w_d40}, #32]",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v0.8h, v18.8h, v5.h[0]",
        "fmla v1.8h, v19.8h, v5.h[0]",
        // Convert 16 lanes `f16 -> f32` into `out_f32[0..16]`
        "fcvtl v16.4s, v0.4h",
        "fcvtl2 v17.4s, v0.8h",
        "fcvtl v18.4s, v1.4h",
        "fcvtl2 v19.4s, v1.8h",
        "stp q16, q17, [{out}]",
        "stp q18, q19, [{out}, #32]",
        acc = in(reg) acc_in,
        x1 = in(vreg) x1,
        x61 = in(vreg) x61,
        w_d1 = in(reg) w_d1,
        w_st = inout(reg) w_st => _,
        w_d19 = inout(reg) w_d19 => _,
        w_d40 = inout(reg) w_d40 => _,
        p_st = inout(reg) p_st => _,
        p_19 = inout(reg) p_19 => _,
        p_40 = inout(reg) p_40 => _,
        p_83 = in(reg) p_83,
        cnt_st = inout(reg) cnt_st => _,
        cnt_19 = inout(reg) cnt_19_pairs => _,
        cnt_40 = inout(reg) cnt_40_pairs => _,
        out = in(reg) out_f32,
        out("v0") _, out("v1") _, out("v4") _, out("v5") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_layer1_32_pass(
    b_init: Option<*const u16>,
    x_buf: *const f32,
    w_main: *const u16,
    w_bench1: *const u16,
    max_nb: usize,
    out_f32: *mut f32,
) {
    // Accumulates 32 outputs in `v0..v3.8h` (`64 B` = 1 exact cache line per row, 2x-unrolled dense!).
    let px = x_buf;
    let pw = w_main;
    let cnt_dense_pairs: usize = if max_nb >= 2 { 24 } else { 8 }; // 48/2 or 16/2
    let px_b = x_buf.add(16);
    let pw_b = w_bench1;
    let cnt_b_pairs: usize = if max_nb == 1 { 8 } else { 0 }; // 16/2
    let px_f = x_buf.add(48);
    let pw_f = w_main.add(48 * 32);
    let cnt_f: usize = FIELD_FEATS;
    let has_b: usize = if b_init.is_some() { 1 } else { 0 };
    let b_ptr: *const u16 = b_init.unwrap_or(w_main);

    core::arch::asm!(
        "cbz {has_b}, 1f",
        "ldp q0, q1, [{bp}]",
        "ldp q2, q3, [{bp}, #32]",
        "b 2f",
        "1:",
        "movi v0.2d, #0",
        "movi v1.2d, #0",
        "movi v2.2d, #0",
        "movi v3.2d, #0",
        "2:",
        // Dense 2x-unrolled (`0..16` or `0..48`, 2 exact 64B cache lines / iter!)
        "ldp s6, s7, [{px}], #8",
        "fcvt h6, s6",
        "fcvt h7, s7",
        "ldp q16, q17, [{pw}]",
        "ldp q18, q19, [{pw}, #32]",
        "ldp q20, q21, [{pw}, #64]",
        "ldp q22, q23, [{pw}, #96]",
        "add {pw}, {pw}, #128",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v3.8h, v19.8h, v6.h[0]",
        "fmla v0.8h, v20.8h, v7.h[0]",
        "fmla v1.8h, v21.8h, v7.h[0]",
        "fmla v2.8h, v22.8h, v7.h[0]",
        "fmla v3.8h, v23.8h, v7.h[0]",
        "subs {cnt_dense}, {cnt_dense}, #1",
        "b.ne 2b",
        // Optional fused bench1 (`16` rows = 8 pairs when `max_nb == 1`)
        "cbz {cnt_b}, 4f",
        "3:",
        "ldp s6, s7, [{px_b}], #8",
        "fcvt h6, s6",
        "fcvt h7, s7",
        "ldp q16, q17, [{pw_b}]",
        "ldp q18, q19, [{pw_b}, #32]",
        "ldp q20, q21, [{pw_b}, #64]",
        "ldp q22, q23, [{pw_b}, #96]",
        "add {pw_b}, {pw_b}, #128",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v3.8h, v19.8h, v6.h[0]",
        "fmla v0.8h, v20.8h, v7.h[0]",
        "fmla v1.8h, v21.8h, v7.h[0]",
        "fmla v2.8h, v22.8h, v7.h[0]",
        "fmla v3.8h, v23.8h, v7.h[0]",
        "subs {cnt_b}, {cnt_b}, #1",
        "b.ne 3b",
        // Sparse field `48..92` (`44` features, zero-skipped!)
        "4:",
        "ldr s6, [{px_f}], #4",
        "fcmp s6, #0.0",
        "b.eq 5f",
        "fcvt h6, s6",
        "ldp q16, q17, [{pw_f}]",
        "ldp q18, q19, [{pw_f}, #32]",
        "fmla v0.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v6.h[0]",
        "fmla v2.8h, v18.8h, v6.h[0]",
        "fmla v3.8h, v19.8h, v6.h[0]",
        "5:",
        "add {pw_f}, {pw_f}, #64",
        "subs {cnt_f}, {cnt_f}, #1",
        "b.ne 4b",
        // Convert 32 lanes `f16 -> f32` into `out_f32[0..32]`
        "fcvtl v16.4s, v0.4h",
        "fcvtl2 v17.4s, v0.8h",
        "fcvtl v18.4s, v1.4h",
        "fcvtl2 v19.4s, v1.8h",
        "stp q16, q17, [{out}]",
        "stp q18, q19, [{out}, #32]",
        "fcvtl v16.4s, v2.4h",
        "fcvtl2 v17.4s, v2.8h",
        "fcvtl v18.4s, v3.4h",
        "fcvtl2 v19.4s, v3.8h",
        "stp q16, q17, [{out}, #64]",
        "stp q18, q19, [{out}, #96]",
        has_b = in(reg) has_b,
        bp = in(reg) b_ptr,
        px = inout(reg) px => _,
        pw = inout(reg) pw => _,
        cnt_dense = inout(reg) cnt_dense_pairs => _,
        px_b = inout(reg) px_b => _,
        pw_b = inout(reg) pw_b => _,
        cnt_b = inout(reg) cnt_b_pairs => _,
        px_f = inout(reg) px_f => _,
        pw_f = inout(reg) pw_f => _,
        cnt_f = inout(reg) cnt_f => _,
        out = in(reg) out_f32,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v6") _, out("v7") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        options(nostack),
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_layer2_32_16_pair(
    b2_h: *const u16,
    h01: *const f32,
    h10: *const f32,
    w2_h: *const u16,
    out01_f32: *mut f32,
    out10_f32: *mut f32,
) {
    // Accumulates both `u01` (`v0, v1.8h`) and `u10` (`v2, v3.8h`) simultaneously (`16` outputs each),
    // 2x-unrolled across `32` inputs = 16 loop iterations (1 exact 64B cache line / iter!).
    let p0 = h01;
    let p1 = h10;
    let pw = w2_h;
    let cnt_pairs: usize = 16;
    core::arch::asm!(
        "ldp q0, q1, [{b2}]",
        "mov v2.16b, v0.16b",
        "mov v3.16b, v1.16b",
        "2:",
        "ldp s4, s5, [{p0}], #8",
        "ldp s6, s7, [{p1}], #8",
        "fcvt h4, s4",
        "fcvt h5, s5",
        "fcvt h6, s6",
        "fcvt h7, s7",
        "ldp q16, q17, [{pw}]",
        "ldp q18, q19, [{pw}, #32]",
        "add {pw}, {pw}, #64",
        "fmla v0.8h, v16.8h, v4.h[0]",
        "fmla v2.8h, v16.8h, v6.h[0]",
        "fmla v1.8h, v17.8h, v4.h[0]",
        "fmla v3.8h, v17.8h, v6.h[0]",
        "fmla v0.8h, v18.8h, v5.h[0]",
        "fmla v2.8h, v18.8h, v7.h[0]",
        "fmla v1.8h, v19.8h, v5.h[0]",
        "fmla v3.8h, v19.8h, v7.h[0]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        "fcvtl v16.4s, v0.4h",
        "fcvtl2 v17.4s, v0.8h",
        "fcvtl v18.4s, v1.4h",
        "fcvtl2 v19.4s, v1.8h",
        "stp q16, q17, [{o0}]",
        "stp q18, q19, [{o0}, #32]",
        "fcvtl v16.4s, v2.4h",
        "fcvtl2 v17.4s, v2.8h",
        "fcvtl v18.4s, v3.4h",
        "fcvtl2 v19.4s, v3.8h",
        "stp q16, q17, [{o1}]",
        "stp q18, q19, [{o1}, #32]",
        b2 = in(reg) b2_h,
        p0 = inout(reg) p0 => _,
        p1 = inout(reg) p1 => _,
        pw = inout(reg) pw => _,
        cnt = inout(reg) cnt_pairs => _,
        o0 = in(reg) out01_f32,
        o1 = in(reg) out10_f32,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        options(nostack),
    );
}

#[inline(always)]
fn item_affects_vnet_att(item_id: u8) -> bool {
    matches!(
        ITEM_TABLE[item_id as usize].kind,
        ItemKind::ThickClub | ItemKind::LightBall | ItemKind::TypeBoost
    )
}

#[inline(always)]
fn item_affects_vnet_def(item_id: u8) -> bool {
    matches!(
        ITEM_TABLE[item_id as usize].kind,
        ItemKind::MetalPowder | ItemKind::BrightPowder
    )
}

/// Per-world damage and move features reused across leaf evaluations.
#[derive(Clone, Debug)]
pub struct VnetWorldLut {
    /// Neutral expected damage fraction (`before .min(1.5)/1.5`) for `[att_side][att_slot][def_slot][move_idx]`.
    pub base_dmg: [[[[f64; 4]; 3]; 3]; 2],
    /// Precomputed normalized `(dmg_norm, dmg_boom)` when all present moves have `pp > 0` (`O(1)` fast path).
    pub full_dmg_norm: [[[f64; 3]; 3]; 2],
    pub full_dmg_boom: [[[f64; 3]; 3]; 2],
    /// Precomputed `wall_mat[s][a][e]` when attacker/defender are neutral + full PP + original items.
    pub full_wall_mat: [[[f64; 3]; 3]; 2],
    /// Precomputed `beat_mat[s][a][e]` when both mons are full HP + neutral + clean speed + full PP + orig items.
    pub full_beat_mat: [[[f64; 3]; 3]; 2],
    /// Neutral Struggle damage fraction (`before .min(1.5)/1.5`) for `[att_side][att_slot][def_slot]`.
    pub struggle_dmg: [[[f64; 3]; 3]; 2],
    /// Bit `mi` set iff `info.mon(side, slot).moves[mi]` is `SelfDestruct/Explosion`.
    pub is_boom_mask: [[u8; 3]; 2],
    /// True iff `info.mon(side, slot)` carries `SuperFang` (depends on live defender HP).
    pub has_super_fang: [[bool; 3]; 2],
    /// True iff `info.mon(side, slot)` carries any damaging physical / special move.
    pub has_phys_dmg: [[bool; 3]; 2],
    pub has_spec_dmg: [[bool; 3]; 2],
    /// Original held item IDs `[side][slot]` for `O(1)` unchanged-item check.
    pub orig_item: [[u8; 3]; 2],
    pub orig_item_affects_att: [[bool; 3]; 2],
    pub orig_item_affects_def: [[bool; 3]; 2],
    pub orig_has_lefties: [[bool; 3]; 2],
    pub orig_berry_heal: [[f64; 3]; 2],
    pub orig_has_status_berry: [[f64; 3]; 2],
    pub orig_has_survive_item: [[f64; 3]; 2],
    /// Static per-mon metadata (`0-ULP` exact caches avoiding repeated `MOVE_TABLE`/`SPECIES_DATA` lookups).
    pub max_hp_u16: [[u16; 3]; 2],
    pub max_hp_f: [[f64; 3]; 2],
    pub max_hp_norm: [[f32; 3]; 2],
    pub level_norm: [[f32; 3]; 2],
    pub base_spe_x3360: [[u32; 3]; 2],
    pub grounded: [[bool; 3]; 2],
    pub move_present_mask: [[u8; 3]; 2],
    pub move_max_pp_u8: [[[u8; 4]; 3]; 2],
    pub move_max_pp_u32: [[u32; 3]; 2],
    pub move_max_pp: [[[f64; 4]; 3]; 2],
    pub move_cnt: [[f64; 3]; 2],
    pub heal_move_cnt: [[f64; 3]; 2],
    pub pp_max_sum: [[f64; 3]; 2],
    pub full_rec_pp_sum: [[f64; 3]; 2],
    pub full_pp_frac: [[f64; 3]; 2],
    pub full_heal_pp_frac: [[f64; 3]; 2],
    // 4-bit role bitmasks (`bit mi` set iff move slot `mi` has that role):
    pub m_half_or_w_heal: [[u8; 3]; 2],
    pub m_recover: [[u8; 3]; 2],
    pub m_rest: [[u8; 3]; 2],
    pub m_heal_pp: [[u8; 3]; 2],
    pub m_sleep_talk: [[u8; 3]; 2],
    pub m_heal_bell: [[u8; 3]; 2],
    pub m_setup: [[u8; 3]; 2],
    pub m_disrupt: [[u8; 3]; 2],
    pub m_priority: [[u8; 3]; 2],
    pub m_slp_mv: [[u8; 3]; 2],
    pub m_para_mv: [[u8; 3]; 2],
    pub m_phaze_haze: [[u8; 3]; 2],
    pub m_trap: [[u8; 3]; 2],
    pub m_counter: [[u8; 3]; 2],
    pub m_baton_pass: [[u8; 3]; 2],
    pub m_spikes: [[u8; 3]; 2],
    pub m_rapid_spin: [[u8; 3]; 2],
    pub m_dbond: [[u8; 3]; 2],
    // V9 world-static caches (`0-ULP` exact, `0 ns/leaf` when `static_valid`):
    pub static_stats: [[[f32; 8]; 3]; 2],
    pub orig_item_bucket: [[u8; 3]; 2],
    pub full_fine_move_mask: [[u64; 3]; 2],
    pub full_tot_pp_norm: [[f32; 3]; 2],
    pub full_min_nz_pp_norm: [[f32; 3]; 2],
    /// Optional `0-ULP` precomputed Mon Encoder static accumulator (`b_mon + sum_{MON_STATIC_IDX}`),
    /// valid when `mon_static_tag != 0 && mon_static_tag == weights.weights_tag`.
    pub mon_static_tag: u64,
    pub mon_static_acc: [[[f32; 28]; 3]; 2],
    pub mon_static_acc_h: [[[u16; 32]; 3]; 2],
    pub mon_static_acc_h16: [[[u16; 16]; 3]; 2],
    /// Exact `0-ULP` active damage-bounds cache for `eval_physics_detailed_with_lut`.
    pub phys_lut: PhysicsWorldLut,
    pub v10_lut: Option<Box<crate::leaf_v10::V10WorldLut>>,
}

impl VnetWorldLut {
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
        let mut orig_has_lefties = [[false; 3]; 2];
        let mut orig_berry_heal = [[0.0f64; 3]; 2];
        let mut orig_has_status_berry = [[0.0f64; 3]; 2];
        let mut orig_has_survive_item = [[0.0f64; 3]; 2];
        let mut is_boom_mask = [[0u8; 3]; 2];
        let mut has_super_fang = [[false; 3]; 2];
        let mut has_phys_dmg = [[false; 3]; 2];
        let mut has_spec_dmg = [[false; 3]; 2];
        let mut max_hp_u16 = [[1u16; 3]; 2];
        let mut max_hp_f = [[1.0f64; 3]; 2];
        let mut max_hp_norm = [[0.0f32; 3]; 2];
        let mut level_norm = [[0.0f32; 3]; 2];
        let mut base_spe_x3360 = [[0u32; 3]; 2];
        let mut grounded = [[true; 3]; 2];
        let mut move_present_mask = [[0u8; 3]; 2];
        let mut move_max_pp_u8 = [[[1u8; 4]; 3]; 2];
        let mut move_max_pp_u32 = [[0u32; 3]; 2];
        let mut move_max_pp = [[[1.0f64; 4]; 3]; 2];
        let mut move_cnt = [[0.0f64; 3]; 2];
        let mut heal_move_cnt = [[0.0f64; 3]; 2];
        let mut pp_max_sum = [[0.0f64; 3]; 2];
        let mut full_rec_pp_sum = [[0.0f64; 3]; 2];
        let mut full_pp_frac = [[0.0f64; 3]; 2];
        let mut full_heal_pp_frac = [[0.0f64; 3]; 2];
        let mut m_half_or_w_heal = [[0u8; 3]; 2];
        let mut m_recover = [[0u8; 3]; 2];
        let mut m_rest = [[0u8; 3]; 2];
        let mut m_heal_pp = [[0u8; 3]; 2];
        let mut m_sleep_talk = [[0u8; 3]; 2];
        let mut m_heal_bell = [[0u8; 3]; 2];
        let mut m_setup = [[0u8; 3]; 2];
        let mut m_disrupt = [[0u8; 3]; 2];
        let mut m_priority = [[0u8; 3]; 2];
        let mut m_slp_mv = [[0u8; 3]; 2];
        let mut m_para_mv = [[0u8; 3]; 2];
        let mut m_phaze_haze = [[0u8; 3]; 2];
        let mut m_trap = [[0u8; 3]; 2];
        let mut m_counter = [[0u8; 3]; 2];
        let mut m_baton_pass = [[0u8; 3]; 2];
        let mut m_spikes = [[0u8; 3]; 2];
        let mut m_rapid_spin = [[0u8; 3]; 2];
        let mut m_dbond = [[0u8; 3]; 2];
        let mut static_stats = [[[0.0f32; 8]; 3]; 2];
        let mut orig_item_bucket = [[0u8; 3]; 2];
        let mut full_fine_move_mask = [[0u64; 3]; 2];
        let mut full_tot_pp_norm = [[0.0f32; 3]; 2];
        let mut full_min_nz_pp_norm = [[0.0f32; 3]; 2];

        for s in 0..2 {
            for sl in 0..3 {
                let spec = info.mon(s, sl);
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
                orig_item_affects_att[s][sl] = item_affects_vnet_att(spec.item);
                orig_item_affects_def[s][sl] = item_affects_vnet_def(spec.item);
                let mhp_u = spec.max_hp().max(1);
                let mhp = mhp_u as f64;
                max_hp_u16[s][sl] = mhp_u;
                max_hp_f[s][sl] = mhp;
                max_hp_norm[s][sl] = (mhp / 400.0).clamp(0.0, 1.5) as f32;
                level_norm[s][sl] = ((spec.level() as f64 - 50.0) / 5.0).clamp(0.0, 1.0) as f32;
                base_spe_x3360[s][sl] = castle_speed_x3360(spec.stat(stat_idx::SPE), 0, false);
                let ik = ITEM_TABLE[spec.item as usize].kind;
                orig_item_bucket[s][sl] = vnet_item_bucket(ik) as u8;
                static_stats[s][sl] = [
                    (spec.stat(stat_idx::ATK) as f32 / 300.0).clamp(0.0, 2.0),
                    (spec.stat(stat_idx::DEF) as f32 / 300.0).clamp(0.0, 2.0),
                    (spec.stat(stat_idx::SPA) as f32 / 300.0).clamp(0.0, 2.0),
                    (spec.stat(stat_idx::SPD) as f32 / 300.0).clamp(0.0, 2.0),
                    (spec.stat(stat_idx::SPE) as f32 / 300.0).clamp(0.0, 2.0),
                    if spec.gender() == 1 { 1.0 } else { 0.0 },
                    if spec.gender() == 2 { 1.0 } else { 0.0 },
                    spec.happiness as f32 / 255.0,
                ];
                orig_has_lefties[s][sl] = ik == ItemKind::Leftovers;
                orig_berry_heal[s][sl] = match ik {
                    ItemKind::Berry => (10.0 / mhp).min(0.5),
                    ItemKind::BerryJuice => (20.0 / mhp).min(0.5),
                    ItemKind::GoldBerry => (30.0 / mhp).min(0.5),
                    _ => 0.0,
                };
                orig_has_status_berry[s][sl] = if matches!(
                    ik,
                    ItemKind::MintBerry
                        | ItemKind::MiracleBerry
                        | ItemKind::PrzCureBerry
                        | ItemKind::IceBerry
                        | ItemKind::PsnCureBerry
                        | ItemKind::BurntBerry
                        | ItemKind::BitterBerry
                ) {
                    1.0
                } else {
                    0.0
                };
                orig_has_survive_item[s][sl] = match ik {
                    ItemKind::FocusBand | ItemKind::BrightPowder => 1.0,
                    ItemKind::QuickClaw | ItemKind::ScopeLens => 0.5,
                    _ => 0.0,
                };
                let sp = spec.species_data();
                grounded[s][sl] = sp.type1 != TYPE_FLYING && sp.type2 != TYPE_FLYING;

                let mut max_pp_bytes = [0u8; 4];
                let mut tot_pp_full = 0u32;
                let mut min_nz_pp_full = 99u32;
                let mut fine_bits_full = 0u64;
                for mi in 0..4 {
                    let mid = spec.moves[mi];
                    if mid == MOVE_NONE {
                        continue;
                    }
                    let bit = 1u8 << mi;
                    move_present_mask[s][sl] |= bit;
                    let md = &MOVE_TABLE[mid as usize];
                    let mpp_u = md.max_pp.max(1);
                    let mpp = mpp_u as f64;
                    move_max_pp_u8[s][sl][mi] = mpp_u;
                    max_pp_bytes[mi] = mpp_u;
                    tot_pp_full += mpp_u as u32;
                    if (mpp_u as u32) < min_nz_pp_full {
                        min_nz_pp_full = mpp_u as u32;
                    }
                    fine_bits_full |= vnet_move_fine_bits(mid);
                    move_max_pp[s][sl][mi] = mpp;
                    move_cnt[s][sl] += 1.0;
                    pp_max_sum[s][sl] += mpp;
                    if md.priority > 0 && md.category != 0 {
                        m_priority[s][sl] |= bit;
                    }
                    if md.category != 0 {
                        if type_is_physical(spec.move_type(md)) {
                            has_phys_dmg[s][sl] = true;
                        } else {
                            has_spec_dmg[s][sl] = true;
                        }
                    }
                    match md.effect {
                        MoveEffect::HalfHeal | MoveEffect::WeatherHeal => {
                            m_half_or_w_heal[s][sl] |= bit;
                            m_recover[s][sl] |= bit;
                            m_heal_pp[s][sl] |= bit;
                            heal_move_cnt[s][sl] += 1.0;
                            full_rec_pp_sum[s][sl] += mpp;
                        }
                        MoveEffect::PainSplit => {
                            m_recover[s][sl] |= bit;
                            m_heal_pp[s][sl] |= bit;
                            heal_move_cnt[s][sl] += 1.0;
                        }
                        MoveEffect::Rest => {
                            m_rest[s][sl] |= bit;
                            m_heal_pp[s][sl] |= bit;
                            heal_move_cnt[s][sl] += 1.0;
                            full_rec_pp_sum[s][sl] += 2.0 * mpp;
                        }
                        MoveEffect::SleepTalk => m_sleep_talk[s][sl] |= bit,
                        MoveEffect::SelfDestruct => is_boom_mask[s][sl] |= bit,
                        MoveEffect::SuperFang => has_super_fang[s][sl] = true,
                        MoveEffect::HealBell => m_heal_bell[s][sl] |= bit,
                        MoveEffect::Curse
                        | MoveEffect::BellyDrum
                        | MoveEffect::BoostSelf
                        | MoveEffect::Minimize => m_setup[s][sl] |= bit,
                        MoveEffect::StatusMove => {
                            m_disrupt[s][sl] |= bit;
                            if md.effect_param == 3 {
                                m_slp_mv[s][sl] |= bit;
                            } else if md.effect_param == 2 {
                                m_para_mv[s][sl] |= bit;
                            }
                        }
                        MoveEffect::Phaze | MoveEffect::Haze => {
                            m_disrupt[s][sl] |= bit;
                            m_phaze_haze[s][sl] |= bit;
                        }
                        MoveEffect::Spikes => {
                            m_disrupt[s][sl] |= bit;
                            m_trap[s][sl] |= bit;
                            m_spikes[s][sl] |= bit;
                        }
                        MoveEffect::RapidSpin => m_rapid_spin[s][sl] |= bit,
                        MoveEffect::DestinyBond => {
                            m_disrupt[s][sl] |= bit;
                            m_trap[s][sl] |= bit;
                            m_dbond[s][sl] |= bit;
                        }
                        MoveEffect::Endure | MoveEffect::ReversalFlail => {
                            m_disrupt[s][sl] |= bit;
                            m_dbond[s][sl] |= bit;
                        }
                        MoveEffect::Encore
                        | MoveEffect::PerishSong
                        | MoveEffect::MeanLook
                        | MoveEffect::LeechSeed => {
                            m_disrupt[s][sl] |= bit;
                            m_trap[s][sl] |= bit;
                        }
                        MoveEffect::Counter | MoveEffect::MirrorCoat => {
                            m_disrupt[s][sl] |= bit;
                            m_counter[s][sl] |= bit;
                        }
                        MoveEffect::BatonPass => {
                            m_disrupt[s][sl] |= bit;
                            m_baton_pass[s][sl] |= bit;
                        }
                        _ => {}
                    }
                }
                move_max_pp_u32[s][sl] = u32::from_ne_bytes(max_pp_bytes);
                full_pp_frac[s][sl] = if move_cnt[s][sl] > 0.0 { 1.0 } else { 0.0 };
                full_heal_pp_frac[s][sl] = if heal_move_cnt[s][sl] > 0.0 { 1.0 } else { 0.0 };
                full_fine_move_mask[s][sl] = fine_bits_full;
                full_tot_pp_norm[s][sl] = (tot_pp_full as f32 / 80.0).clamp(0.0, 1.5);
                full_min_nz_pp_norm[s][sl] = if min_nz_pp_full < 99 {
                    (min_nz_pp_full as f32 / 10.0).clamp(0.0, 1.5)
                } else {
                    0.0
                };
            }
        }

        let mut base_dmg = [[[[0.0f64; 4]; 3]; 3]; 2];
        let mut full_dmg_norm = [[[0.0f64; 3]; 3]; 2];
        let mut full_dmg_boom = [[[0.0f64; 3]; 3]; 2];
        let mut full_wall_mat = [[[0.0f64; 3]; 3]; 2];
        let mut full_beat_mat = [[[0.5f64; 3]; 3]; 2];
        let mut struggle_dmg = [[[0.0f64; 3]; 3]; 2];

        for s in 0..2 {
            let opp = s ^ 1;
            for a_sl in 0..3 {
                let att_spec = info.mon(s, a_sl);
                if att_spec.species == 0 {
                    continue;
                }
                st.set_active_idx(s, a_sl);
                let bmask = is_boom_mask[s][a_sl];
                for d_sl in 0..3 {
                    let def_spec = info.mon(opp, d_sl);
                    if def_spec.species == 0 {
                        continue;
                    }
                    st.set_active_idx(opp, d_sl);
                    let def_max_hp = def_spec.max_hp().max(1) as f64;
                    let def_bp =
                        ITEM_TABLE[def_spec.item as usize].kind == ItemKind::BrightPowder;
                    let mut best_n = 0.0f64;
                    let mut best_b = 0.0f64;
                    let mut has_mv = false;
                    for mi in 0..4 {
                        let mid = att_spec.moves[mi];
                        if mid == MOVE_NONE {
                            continue;
                        }
                        has_mv = true;
                        let md = &MOVE_TABLE[mid as usize];
                        if md.category == 0 || md.effect == MoveEffect::SuperFang {
                            continue;
                        }
                        let mult = if (md.flags & MF_MULTIHIT_2) != 0 {
                            2.0
                        } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
                            3.0
                        } else {
                            1.0
                        };
                        let acc = move_acc_prob(
                            md.acc_idx,
                            (md.flags & MF_ALWAYS_HIT) != 0,
                            0,
                            0,
                            def_bp,
                        );
                        let raw_d = exact_single_hit_bounds(&st, info, s, mid, false, None)
                            .map(|(_, max_nc, _)| max_nc)
                            .or_else(|| multihit_or_pursuit_max_nc(&st, info, s, mid));
                        if let Some(mid_d) = raw_d {
                            let v = (mid_d as f64 * mult / def_max_hp) * acc;
                            base_dmg[s][a_sl][d_sl][mi] = v;
                            if (bmask & (1u8 << mi)) != 0 {
                                if v > best_b {
                                    best_b = v;
                                }
                            } else if v > best_n {
                                best_n = v;
                            }
                        }
                    }
                    if let Some((_, mid_d, _)) =
                        exact_single_hit_bounds(&st, info, s, MOVE_STRUGGLE, false, None)
                    {
                        struggle_dmg[s][a_sl][d_sl] = mid_d as f64 / def_max_hp;
                    }
                    if !has_mv {
                        best_n = struggle_dmg[s][a_sl][d_sl];
                    }
                    let dn = best_n.min(1.5) / 1.5;
                    full_dmg_norm[s][a_sl][d_sl] = dn;
                    full_dmg_boom[s][a_sl][d_sl] = best_b.min(1.5) / 1.5;

                    let d_scaled = dn * 1.5;
                    let wr = if m_half_or_w_heal[opp][d_sl] != 0 {
                        ((0.50 - d_scaled) * (1.0 / 0.12)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let ws = if m_rest[opp][d_sl] != 0 {
                        0.75 * ((0.42 - d_scaled) * (1.0 / 0.12)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let wl = if orig_has_lefties[opp][d_sl] {
                        0.45 * ((0.24 - d_scaled) * 10.0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    full_wall_mat[s][a_sl][d_sl] = wr.max(ws).max(wl);
                }
            }
        }

        // Precompute O(1) `full_beat_mat` for full-HP clean pairs (`0-ULP` identical to dynamic formula!)
        for a in 0..3 {
            let sa = base_spe_x3360[0][a];
            let a_left = if orig_has_lefties[0][a] { 0.0625f32 } else { 0.0f32 };
            for e in 0..3 {
                let se = base_spe_x3360[1][e];
                let sp01 = if sa > se { 1.0 } else if sa < se { 0.0 } else { 0.5 };
                let sp10 = 1.0 - sp01;
                let e_left = if orig_has_lefties[1][e] { 0.0625f32 } else { 0.0f32 };
                let d01 = full_dmg_norm[0][a][e] * 1.5;
                let d10 = full_dmg_norm[1][e][a] * 1.5;
                let my_net = (d01 as f32 - e_left).max(0.02);
                let opp_net = (d10 as f32 - a_left).max(0.02);
                let my_htk = (1.0f32 / my_net).min(12.0);
                let opp_htk = (1.0f32 / opp_net).min(12.0);
                let w01 = full_wall_mat[0][a][e];
                let w10 = full_wall_mat[1][e][a];
                let margin = (opp_htk - my_htk)
                    + 0.4 * (sp01 - sp10) as f32
                    + 2.0 * (w10 - w01) as f32;
                let b01 = fast_antisym_sigmoid_f32_as_f64((margin * 0.55) as f64);
                full_beat_mat[0][a][e] = b01;
                full_beat_mat[1][e][a] = 1.0 - b01;
            }
        }

        Self {
            base_dmg,
            full_dmg_norm,
            full_dmg_boom,
            full_wall_mat,
            full_beat_mat,
            struggle_dmg,
            is_boom_mask,
            has_super_fang,
            has_phys_dmg,
            has_spec_dmg,
            orig_item,
            orig_item_affects_att,
            orig_item_affects_def,
            orig_has_lefties,
            orig_berry_heal,
            orig_has_status_berry,
            orig_has_survive_item,
            max_hp_u16,
            max_hp_f,
            max_hp_norm,
            level_norm,
            base_spe_x3360,
            grounded,
            move_present_mask,
            move_max_pp_u8,
            move_max_pp_u32,
            move_max_pp,
            move_cnt,
            heal_move_cnt,
            pp_max_sum,
            full_rec_pp_sum,
            full_pp_frac,
            full_heal_pp_frac,
            m_half_or_w_heal,
            m_recover,
            m_rest,
            m_heal_pp,
            m_sleep_talk,
            m_heal_bell,
            m_setup,
            m_disrupt,
            m_priority,
            m_slp_mv,
            m_para_mv,
            m_phaze_haze,
            m_trap,
            m_counter,
            m_baton_pass,
            m_spikes,
            m_rapid_spin,
            m_dbond,
            static_stats,
            orig_item_bucket,
            full_fine_move_mask,
            full_tot_pp_norm,
            full_min_nz_pp_norm,
            mon_static_tag: 0,
            mon_static_acc: [[[0.0; 28]; 3]; 2],
            mon_static_acc_h: [[[0u16; 32]; 3]; 2],
            mon_static_acc_h16: [[[0u16; 16]; 3]; 2],
            phys_lut: PhysicsWorldLut::new(info),
            v10_lut: None,
        }
    }

    /// Build a world LUT and bind `0-ULP` precomputed Mon Encoder static accumulators for `weights`
    /// (skips 23/56 = 41% of Mon Encoder FMAs on every leaf where items are unchanged and moves have PP!).
    pub fn new_with_weights(info: &BattleStatic, weights: &VnetWeights) -> Self {
        let mut lut = Self::new(info);
        if let Some(ref v10) = weights.v10 {
            lut.v10_lut = Some(Box::new(crate::leaf_v10::V10WorldLut::build(info, &lut, v10)));
        } else {
            lut.bind_weights(weights);
        }
        lut
    }

    /// Populate `0-ULP` NNUE-lite `V10RootBenchCache` for damaged/statused bench mons unchanged
    /// from `root_state` (`V10.5` self-only `mon_enc` only; no-op for legacy `V10`/`V9`).
    pub fn prime_v10_root_bench_cache(
        &mut self,
        root_state: &BattleState,
        info: &BattleStatic,
        weights: &VnetWeights,
    ) {
        if let Some(ref v10) = weights.v10 {
            if v10.self_only_mon && self.v10_lut.is_some() {
                let cache = crate::leaf_v10::V10RootBenchCache::build(root_state, info, self, v10);
                if let Some(ref mut vl) = self.v10_lut {
                    vl.root_bench_cache = Some(Box::new(cache));
                }
            }
        }
    }

    // The scalar and generic NEON paths read every feature directly.
    #[cfg(not(target_arch = "aarch64"))]
    pub fn bind_weights(&mut self, weights: &VnetWeights) {
        self.mon_static_tag = 0;
        let d_mon = weights.d_mon;
        if weights.w_mon_reord_t.is_empty() || (d_mon != 28 && d_mon != 16) {
            return;
        }
        let fbit = |m: u8| if m != 0 { 1.0f32 } else { 0.0f32 };
        for s in 0..2 {
            for sl in 0..3 {
                let spikes_v = if self.m_spikes[s][sl] != 0 {
                    1.0f32
                } else if self.m_rapid_spin[s][sl] != 0 {
                    0.5f32
                } else {
                    0.0f32
                };
                let mut sv = [0.0f32; MON_STATIC_IDX.len()];
                sv[0] = 1.0f32;
                sv[1] = self.max_hp_norm[s][sl];
                sv[2] = self.level_norm[s][sl];
                sv[3] = if self.orig_has_lefties[s][sl] { 1.0 } else { 0.0 };
                sv[4] = self.orig_berry_heal[s][sl] as f32;
                sv[5] = self.orig_has_status_berry[s][sl] as f32;
                sv[6] = fbit(self.m_recover[s][sl]);
                sv[7] = fbit(self.m_rest[s][sl]);
                sv[8] = fbit(self.m_sleep_talk[s][sl]);
                sv[9] = fbit(self.is_boom_mask[s][sl]);
                sv[10] = fbit(self.m_setup[s][sl]);
                sv[11] = fbit(self.m_disrupt[s][sl]);
                sv[12] = fbit(self.m_priority[s][sl]);
                sv[13] = fbit(self.m_slp_mv[s][sl]);
                sv[14] = fbit(self.m_para_mv[s][sl]);
                sv[15] = fbit(self.m_phaze_haze[s][sl]);
                sv[16] = fbit(self.m_trap[s][sl]);
                sv[17] = self.orig_has_survive_item[s][sl] as f32;
                sv[18] = fbit(self.m_heal_bell[s][sl]);
                sv[19] = fbit(self.m_counter[s][sl]);
                sv[20] = fbit(self.m_baton_pass[s][sl]);
                sv[21] = spikes_v;
                sv[22] = fbit(self.m_dbond[s][sl]);
                let st_f = self.static_stats[s][sl];
                sv[23] = st_f[0];
                sv[24] = st_f[1];
                sv[25] = st_f[2];
                sv[26] = st_f[3];
                sv[27] = st_f[4];
                sv[28] = st_f[5];
                sv[29] = st_f[6];
                sv[30] = st_f[7];
                sv[31] = 0.0;
                sv[32 + (self.orig_item_bucket[s][sl] as usize).min(16)] = 1.0;
                sv[49] = 0.0;
                let fbits = self.full_fine_move_mask[s][sl];
                for bi in 0..33 {
                    if (fbits & (1u64 << bi)) != 0 {
                        sv[50 + bi] = 1.0;
                    }
                }
                let acc = &mut self.mon_static_acc[s][sl];
                acc.fill(0.0);
                acc[..d_mon].copy_from_slice(&weights.b_mon_pad[..d_mon]);
                for (i, x) in sv.into_iter().enumerate() {
                    if x != 0.0 {
                        let row = &weights.w_mon_reord_t[i * d_mon..(i + 1) * d_mon];
                        for (a, &w) in acc[..d_mon].iter_mut().zip(row) {
                            *a += w * x;
                        }
                    }
                }
            }
        }
        self.mon_static_tag = weights.weights_tag;
    }

    #[cfg(target_arch = "aarch64")]
    pub fn bind_weights(&mut self, weights: &VnetWeights) {
        self.mon_static_tag = 0;
        let fp16 = cfg!(target_feature = "fp16")
            || std::arch::is_aarch64_feature_detected!("fp16");
        // Packed half-precision slabs exist only for the two specialized
        // shapes. Only the 28-channel encoder also has a static FP32 path.
        if weights.w_mon_reord_h.is_empty() && (!fp16 || weights.w_mon_reord_h16.is_empty()) {
            return;
        }
        let fbit = |m: u8| if m != 0 { 1.0f32 } else { 0.0f32 };
        for s in 0..2 {
            for sl in 0..3 {
                let spikes_v = if self.m_spikes[s][sl] != 0 {
                    1.0f32
                } else if self.m_rapid_spin[s][sl] != 0 {
                    0.5f32
                } else {
                    0.0f32
                };
                // Exact same values & exact same order as `MON_STATIC_IDX` (83 entries)!
                let mut sv = [0.0f32; MON_STATIC_IDX.len()];
                sv[0] = 1.0f32;
                sv[1] = self.max_hp_norm[s][sl];
                sv[2] = self.level_norm[s][sl];
                sv[3] = if self.orig_has_lefties[s][sl] { 1.0 } else { 0.0 };
                sv[4] = self.orig_berry_heal[s][sl] as f32;
                sv[5] = self.orig_has_status_berry[s][sl] as f32;
                sv[6] = fbit(self.m_recover[s][sl]);
                sv[7] = fbit(self.m_rest[s][sl]);
                sv[8] = fbit(self.m_sleep_talk[s][sl]);
                sv[9] = fbit(self.is_boom_mask[s][sl]);
                sv[10] = fbit(self.m_setup[s][sl]);
                sv[11] = fbit(self.m_disrupt[s][sl]);
                sv[12] = fbit(self.m_priority[s][sl]);
                sv[13] = fbit(self.m_slp_mv[s][sl]);
                sv[14] = fbit(self.m_para_mv[s][sl]);
                sv[15] = fbit(self.m_phaze_haze[s][sl]);
                sv[16] = fbit(self.m_trap[s][sl]);
                sv[17] = self.orig_has_survive_item[s][sl] as f32;
                sv[18] = fbit(self.m_heal_bell[s][sl]);
                sv[19] = fbit(self.m_counter[s][sl]);
                sv[20] = fbit(self.m_baton_pass[s][sl]);
                sv[21] = spikes_v;
                sv[22] = fbit(self.m_dbond[s][sl]);
                // G_STATS static (`56..61`, `62..65`, `65=0.0` when item_unchanged):
                let st_f = self.static_stats[s][sl];
                sv[23] = st_f[0];
                sv[24] = st_f[1];
                sv[25] = st_f[2];
                sv[26] = st_f[3];
                sv[27] = st_f[4];
                sv[28] = st_f[5];
                sv[29] = st_f[6];
                sv[30] = st_f[7];
                sv[31] = 0.0;
                // G_ITEMS (`66..83`): 17 one-hots at `sv[32..49]`
                sv[32 + (self.orig_item_bucket[s][sl] as usize).min(16)] = 1.0;
                // `85` (`zero_pp_cnt`): always `0.0` when `pp_full`
                sv[49] = 0.0;
                // G_MOVES_FINE (`86..119`): 33 mechanical move flags at `sv[50..83]`
                let fbits = self.full_fine_move_mask[s][sl];
                for bi in 0..33 {
                    if (fbits & (1u64 << bi)) != 0 {
                        sv[50 + bi] = 1.0;
                    }
                }
                if fp16 {
                    // SAFETY: CPU support is checked above. Both packed slabs
                    // store one full padded row for every static feature.
                    unsafe {
                        if !weights.w_mon_reord_h16.is_empty() {
                            let acc = &mut self.mon_static_acc_h16[s][sl];
                            acc.copy_from_slice(&weights.b_mon_h16);
                            for (i, x) in sv.into_iter().enumerate() {
                                if x != 0.0 {
                                    let row = &weights.w_mon_reord_h16[i * 16..];
                                    fp16_mon16_accum_1(acc.as_mut_ptr(), row.as_ptr(), x);
                                }
                            }
                        } else {
                            let acc = &mut self.mon_static_acc_h[s][sl];
                            acc.copy_from_slice(&weights.b_mon_h);
                            for (i, x) in sv.into_iter().enumerate() {
                                if x != 0.0 {
                                    let row = &weights.w_mon_reord_h[i * 32..];
                                    fp16_mon_accum_1(acc.as_mut_ptr(), row.as_ptr(), x);
                                }
                            }
                        }
                    }
                } else {
                    let acc = &mut self.mon_static_acc[s][sl];
                    acc.copy_from_slice(&weights.b_mon_pad);
                    #[cfg(target_arch = "x86_64")]
                    {
                        if VnetWeights::x86_use_avx2_fma() {
                            unsafe {
                                VnetWeights::accum_mon_static_x86_avx2(
                                    acc,
                                    &weights.w_mon_reord_t,
                                    &sv,
                                );
                            }
                        } else {
                            unsafe {
                                VnetWeights::accum_mon_static_x86_sse2(
                                    acc,
                                    &weights.w_mon_reord_t,
                                    &sv,
                                );
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let (rows, _) = weights.w_mon_reord_t.as_chunks::<28>();
                        for (row, x) in rows.iter().zip(sv) {
                            if x != 0.0 {
                                for (a, &w) in acc.iter_mut().zip(row) {
                                    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
                                    {
                                        *a = w.mul_add(x, *a);
                                    }
                                    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
                                    {
                                        *a += w * x;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        self.mon_static_tag = weights.weights_tag;
    }
}

/// Build a stack-local 64B `BattleState` with `(s, slot_a)` vs `(opp, slot_d)` active
/// (neutralizing boosts/volatiles/sub for bench mons, preserving live active state for active mons).
#[inline]
fn make_pair_state(
    state: &BattleState,
    s: usize,
    slot_a: usize,
    opp: usize,
    slot_d: usize,
) -> BattleState {
    let mut ps = *state;
    if slot_a != state.active_idx(s) {
        ps.set_active_idx(s, slot_a);
        ps.boosts_tc[s] = NEUTRAL_BOOSTS_TC;
        ps.active_vol[s] = 0;
        ps.sub_hp[s] = 0;
    }
    if slot_d != state.active_idx(opp) {
        ps.set_active_idx(opp, slot_d);
        ps.boosts_tc[opp] = NEUTRAL_BOOSTS_TC;
        ps.active_vol[opp] = 0;
        ps.sub_hp[opp] = 0;
    }
    ps
}

/// Fast `0-ULP` LUT-assisted `(best_non_boom_dmg_frac, best_boom_dmg_frac)` when one or more
/// dynamic modifiers (boosts, Burn, Reflect/LightScreen, Super Fang, items, weather) prevent
/// full-pair LUT lookup:
/// - Reuses `lut.base_dmg[att_side][att_slot][def_slot][mi]` verbatim for any move whose category
///   is unaffected (`phys_ok` / `spec_ok`) when universal/accuracy/item conditions are clean.
/// - Skips `0.0` base-damage moves (immune / 0-power) whenever `!has_foresight`.
/// - Builds `make_pair_state` lazily only if at least one move requires `exact_single_hit_bounds`.
fn best_pair_damage_fracs_with_lut(
    state: &BattleState,
    info: &BattleStatic,
    att_side: usize,
    att_slot: usize,
    def_slot: usize,
    lut: &VnetWorldLut,
    base_clean: bool,
    phys_ok: bool,
    spec_ok: bool,
    has_foresight_def: bool,
) -> (f64, f64) {
    let def_side = att_side ^ 1;
    let att_spec = info.mon(att_side, att_slot);
    let def_max_hp = lut.max_hp_f[def_side][def_slot];
    let att_dyn = state.mons[att_side][att_slot];
    let def_bp = ITEM_TABLE[state.mon_item(info, def_side, def_slot) as usize].kind
        == ItemKind::BrightPowder;
    let is_act_a = att_slot == state.active_idx(att_side);
    let is_act_d = def_slot == state.active_idx(def_side);
    let acc_b = if is_act_a {
        state.boost(att_side, stat_idx::ACC)
    } else {
        0
    };
    let eva_b = if is_act_d {
        state.boost(def_side, stat_idx::EVA)
    } else {
        0
    };

    let row = &lut.base_dmg[att_side][att_slot][def_slot];
    let mut ps_opt: Option<BattleState> = None;
    let mut best_normal = 0.0f64;
    let mut best_boom = 0.0f64;
    let mut has_any_pp = false;

    for mi in 0..4 {
        let mid = att_spec.moves[mi];
        if mid == MOVE_NONE || att_dyn.pp[mi] == 0 {
            continue;
        }
        has_any_pp = true;
        let md = &MOVE_TABLE[mid as usize];
        if md.category == 0 {
            continue;
        }
        let dmg_frac = if md.effect == MoveEffect::SuperFang {
            let acc = move_acc_prob(
                md.acc_idx,
                (md.flags & MF_ALWAYS_HIT) != 0,
                acc_b,
                eva_b,
                def_bp,
            );
            0.5 * (state.mons[def_side][def_slot].hp() as f64 / def_max_hp) * acc
        } else {
            let base_v = row[mi];
            if !has_foresight_def && base_v == 0.0 {
                0.0
            } else {
                let is_phys = type_is_physical(if mid == gen2_castle_engine::dex_data::MOVE_HIDDENPOWER {
                    att_spec.hp_type()
                } else {
                    md.move_type
                });
                if base_clean && ((is_phys && phys_ok) || (!is_phys && spec_ok)) {
                    base_v
                } else {
                    let ps = ps_opt.get_or_insert_with(|| {
                        make_pair_state(state, att_side, att_slot, def_side, def_slot)
                    });
                    let mult = if (md.flags & MF_MULTIHIT_2) != 0 {
                        2.0
                    } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
                        3.0
                    } else {
                        1.0
                    };
                    let acc = move_acc_prob(
                        md.acc_idx,
                        (md.flags & MF_ALWAYS_HIT) != 0,
                        acc_b,
                        eva_b,
                        def_bp,
                    );
                    if let Some(mid_d) = exact_single_hit_bounds(ps, info, att_side, mid, false, None)
                        .map(|(_, max_nc, _)| max_nc)
                        .or_else(|| multihit_or_pursuit_max_nc(ps, info, att_side, mid))
                    {
                        (mid_d as f64 * mult / def_max_hp) * acc
                    } else {
                        0.0
                    }
                }
            }
        };
        if md.effect == MoveEffect::SelfDestruct {
            if dmg_frac > best_boom {
                best_boom = dmg_frac;
            }
        } else if dmg_frac > best_normal {
            best_normal = dmg_frac;
        }
    }

    if !has_any_pp {
        if base_clean && phys_ok {
            best_normal = lut.struggle_dmg[att_side][att_slot][def_slot];
        } else {
            let ps = ps_opt.get_or_insert_with(|| {
                make_pair_state(state, att_side, att_slot, def_side, def_slot)
            });
            if let Some((_lo, mid_d, _hi)) =
                exact_single_hit_bounds(ps, info, att_side, MOVE_STRUGGLE, false, None)
            {
                best_normal = mid_d as f64 / def_max_hp;
            }
        }
    }

    ((best_normal.min(1.5) / 1.5), (best_boom.min(1.5) / 1.5))
}

/// Compute `(best_non_boom_dmg_frac, best_boom_dmg_frac)` from `(att_side, att_slot)` against
/// `(def_side, def_slot)` using the exact Castle damage core `exact_single_hit_bounds`.
fn best_pair_damage_fracs(
    state: &BattleState,
    info: &BattleStatic,
    att_side: usize,
    att_slot: usize,
    def_slot: usize,
) -> (f64, f64) {
    let def_side = att_side ^ 1;
    let ps = make_pair_state(state, att_side, att_slot, def_side, def_slot);
    let att_spec = info.mon(att_side, att_slot);
    let def_spec = info.mon(def_side, def_slot);
    let def_max_hp = def_spec.max_hp().max(1) as f64;
    let att_dyn = state.mons[att_side][att_slot];
    let def_bp = ITEM_TABLE[state.mon_item(info, def_side, def_slot) as usize].kind
        == ItemKind::BrightPowder;
    let is_act_a = att_slot == state.active_idx(att_side);
    let is_act_d = def_slot == state.active_idx(def_side);
    let acc_b = if is_act_a {
        state.boost(att_side, stat_idx::ACC)
    } else {
        0
    };
    let eva_b = if is_act_d {
        state.boost(def_side, stat_idx::EVA)
    } else {
        0
    };

    let mut best_normal = 0.0f64;
    let mut best_boom = 0.0f64;
    let mut has_any_pp = false;

    for mi in 0..4 {
        let mid = att_spec.moves[mi];
        if mid == MOVE_NONE || att_dyn.pp[mi] == 0 {
            continue;
        }
        has_any_pp = true;
        let md = &MOVE_TABLE[mid as usize];
        if md.category == 0 {
            continue;
        }
        let mult = if (md.flags & MF_MULTIHIT_2) != 0 {
            2.0
        } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
            3.0
        } else {
            1.0
        };
        let acc = move_acc_prob(md.acc_idx, (md.flags & MF_ALWAYS_HIT) != 0, acc_b, eva_b, def_bp);
        let dmg_frac = if md.effect == MoveEffect::SuperFang {
            0.5 * (state.mons[def_side][def_slot].hp() as f64 / def_max_hp) * acc
        } else if let Some(mid_d) = exact_single_hit_bounds(&ps, info, att_side, mid, false, None)
            .map(|(_, max_nc, _)| max_nc)
            .or_else(|| multihit_or_pursuit_max_nc(&ps, info, att_side, mid))
        {
            (mid_d as f64 * mult / def_max_hp) * acc
        } else {
            0.0
        };
        if md.effect == MoveEffect::SelfDestruct {
            if dmg_frac > best_boom {
                best_boom = dmg_frac;
            }
        } else if dmg_frac > best_normal {
            best_normal = dmg_frac;
        }
    }

    if !has_any_pp {
        if let Some((_lo, mid_d, _hi)) =
            exact_single_hit_bounds(&ps, info, att_side, MOVE_STRUGGLE, false, None)
        {
            best_normal = mid_d as f64 / def_max_hp;
        }
    }

    ((best_normal.min(1.5) / 1.5), (best_boom.min(1.5) / 1.5))
}

/// Fast `0-ULP` antisymmetric degree-5 minimax sigmoid for `beat_mat` (`< 3e-7` error, 4× faster than `libm exp`).
#[inline(always)]
fn fast_antisym_sigmoid_f32_as_f64(z: f64) -> f64 {
    if z == 0.0 {
        return 0.5;
    }
    let zf = z as f32;
    if zf > 0.0 {
        (1.0f32 / (1.0f32 + fast_exp_f32(-zf))) as f64
    } else {
        1.0f64 - (1.0f32 / (1.0f32 + fast_exp_f32(zf))) as f64
    }
}

/// Extract canonical `0-ULP` side-symmetric, bench-permutation-invariant, unrevealed-invariant
/// features from `(state, info, revealed_mask)`, optionally accelerated by a root `VnetWorldLut`.
pub fn extract_vnet_features_with_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    lut: Option<&VnetWorldLut>,
) -> VnetFeatures {
    let mut out = VnetFeatures::ZERO;
    extract_vnet_features_into(state, info, revealed_mask, lut, &mut out);
    out
}

#[inline]
pub fn extract_vnet_features_into(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    lut: Option<&VnetWorldLut>,
    out: &mut VnetFeatures,
) {
    let _ = extract_vnet_features_into_fast(state, info, revealed_mask, lut, false, out);
}

/// A bound encoder can reuse the static features of a revealed living mon
/// while its item is unchanged and each learned move still has PP.
/// Compact per-leaf extracted per-mon state shared with `leaf_v10` (zero duplicate speed/HP/item/PP work!).
#[derive(Clone, Copy)]
pub(crate) struct VnetExtractShared {
    pub static_valid: [[bool; 3]; 2],
    pub eff_spe: [[u32; 3]; 2],
    pub spe_is_base: [[bool; 3]; 2],
    pub mon_hp_f: [[f64; 3]; 2],
    pub mon_item_id: [[u8; 3]; 2],
    pub mon_item_unchanged: [[bool; 3]; 2],
    pub mon_has_lefties: [[bool; 3]; 2],
    pub mon_pp_full_nz: [[bool; 3]; 2],
    pub mon_pp_exact_max: [[bool; 3]; 2],
    pub mon_has_half_heal: [[bool; 3]; 2],
    pub mon_has_rest: [[bool; 3]; 2],
}

impl VnetExtractShared {
    pub const ZERO: Self = Self {
        static_valid: [[false; 3]; 2],
        eff_spe: [[1; 3]; 2],
        spe_is_base: [[false; 3]; 2],
        mon_hp_f: [[0.0; 3]; 2],
        mon_item_id: [[0; 3]; 2],
        mon_item_unchanged: [[false; 3]; 2],
        mon_has_lefties: [[false; 3]; 2],
        mon_pp_full_nz: [[false; 3]; 2],
        mon_pp_exact_max: [[false; 3]; 2],
        mon_has_half_heal: [[false; 3]; 2],
        mon_has_rest: [[false; 3]; 2],
    };
}

#[inline]
pub(crate) fn extract_vnet_features_into_fast(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    lut: Option<&VnetWorldLut>,
    skip_static_mon: bool,
    out: &mut VnetFeatures,
) -> [[bool; 3]; 2] {
    extract_vnet_features_into_shared(state, info, revealed_mask, lut, skip_static_mon, None, out, None)
}

/// Fast `0-ULP` clean Turn-0 field-only extractor for `V10.5` `Preview Stage 1`
/// (skips all `mon[2][3][119]` extraction, speed/item/PP loops, and `VnetExtractShared`!).
#[inline]
pub(crate) fn extract_vnet_field_clean_t0(
    turn: u16,
    lut: &VnetWorldLut,
    precomp_phys: (f64, f64, f64),
    out: &mut VnetFeatures,
) {
    let (s0_logit, phys_race_margin, phys_eot_diff) = precomp_phys;
    let turn_f = (turn as f32 / 80.0).clamp(0.0, 1.5);
    out.alive_mask = [0b111, 0b111];
    out.rev_mask = [0b111, 0b111];
    out.active_idx = [0, 0];
    out.s0_logit = s0_logit as f32;

    for s in 0..2 {
        let opp = s ^ 1;
        let mut best_unwalled = 0.0f64;
        let mut max_wall_hard = 0.0f64;
        let mut best_sweeper_min_beat = 0.0f64;
        let mut mean_beat = [0.0f64; 3];

        for sl in 0..3 {
            let d0 = lut.full_dmg_norm[s][sl][0];
            let d1 = lut.full_dmg_norm[s][sl][1];
            let d2 = lut.full_dmg_norm[s][sl][2];
            let min_to = d0.min(d1).min(d2);
            best_unwalled = best_unwalled.max(min_to);

            let f0 = lut.full_dmg_norm[opp][0][sl];
            let f1 = lut.full_dmg_norm[opp][1][sl];
            let f2 = lut.full_dmg_norm[opp][2][sl];
            let max_from = f0.max(f1).max(f2);
            let hard = (1.0 / (max_from * 1.5 + 0.12)).min(8.0) / 8.0;
            max_wall_hard = max_wall_hard.max(hard);

            let b0 = lut.full_beat_mat[s][sl][0];
            let b1 = lut.full_beat_mat[s][sl][1];
            let b2 = lut.full_beat_mat[s][sl][2];
            let min_beat = b0.min(b1).min(b2);
            best_sweeper_min_beat = best_sweeper_min_beat.max(min_beat);
            mean_beat[sl] = (b0 + (b1 + b2)) / 3.0;
        }

        let sgn = if s == 0 { 1.0 } else { -1.0 };
        let race_pov = 0.5 + 0.5 * (sgn * phys_race_margin);
        let eot_pov = (sgn * phys_eot_diff).clamp(-0.5, 0.5);

        let act_has_heal_move = (lut.move_present_mask[s][0]
            & (lut.m_recover[s][0] | lut.m_rest[s][0]))
            != 0;
        let act_has_lefties = lut.orig_has_lefties[s][0];
        let heal_rate = (if act_has_heal_move { 0.5 } else { 0.0 })
            + (if act_has_lefties { 0.0625 } else { 0.0 });
        let act_sustain_margin =
            (heal_rate - lut.full_dmg_norm[opp][0][0] * 1.5).clamp(-1.0, 1.0) as f32;

        let mut best_bench_matchup = f64::NEG_INFINITY;
        let mut safe_sw_cnt = 0.0f64;
        let mut min_sw_ratio = 1.0f64;
        for sl in 1..3 {
            let sc = lut.full_dmg_norm[s][sl][0] - lut.full_dmg_norm[opp][0][sl];
            if sc > best_bench_matchup {
                best_bench_matchup = sc;
            }
            let ratio = (lut.full_dmg_norm[opp][0][sl] * 1.5).clamp(0.0, 1.5);
            if ratio < 0.45 {
                safe_sw_cnt += 1.0;
            }
            if ratio < min_sw_ratio {
                min_sw_ratio = ratio;
            }
        }
        let (hpp_lo, hpp_hi) =
            ordered_pair_f64(lut.full_heal_pp_frac[s][1], lut.full_heal_pp_frac[s][2]);
        let team_heal_pp_sum =
            ((lut.full_heal_pp_frac[s][0] + (hpp_lo + hpp_hi)) / 3.0) as f32;
        let team_mean_beat = (mean_beat[0] + (mean_beat[1] + mean_beat[2])) / 3.0;

        let mut team_has_hb = 0.0f64;
        let mut team_has_slp = 0.0f64;
        let mut max_boom_vs_act = 0.0f64;
        for a in 0..3 {
            let pm = lut.move_present_mask[s][a];
            if (pm & lut.m_heal_bell[s][a]) != 0 {
                team_has_hb = 1.0;
            }
            if (pm & lut.m_slp_mv[s][a]) != 0 {
                team_has_slp = 1.0;
            }
            if lut.full_dmg_boom[s][a][0] > max_boom_vs_act {
                max_boom_vs_act = lut.full_dmg_boom[s][a][0];
            }
        }
        let (rp_lo, rp_hi) =
            ordered_pair_f64(lut.full_rec_pp_sum[s][1], lut.full_rec_pp_sum[s][2]);
        let team_rec_sum = lut.full_rec_pp_sum[s][0] + (rp_lo + rp_hi);
        let team_rec_log = if team_rec_sum > 0.0 {
            ((1.0 + team_rec_sum * 0.125).ln() * 0.25).clamp(0.0, 1.5)
        } else {
            0.0
        };
        let (pm_lo, pm_hi) = ordered_pair_f64(lut.pp_max_sum[s][1], lut.pp_max_sum[s][2]);
        let tot_pm = lut.pp_max_sum[s][0] + (pm_lo + pm_hi);
        let team_pp_frac = if tot_pm > 0.0 { 1.0f32 } else { 0.0f32 };
        let act_walls_opp_act = lut.full_wall_mat[opp][0][0] as f32;

        let mut fld = [0.0f32; FIELD_FEATS];
        fld[0] = 1.0;
        fld[15] = 1.0;
        fld[16] = 1.0;
        fld[17] = race_pov as f32;
        fld[18] = eot_pov as f32;
        fld[24] = act_sustain_margin;
        fld[25] = best_bench_matchup as f32;
        fld[26] = team_heal_pp_sum;
        fld[28] = best_unwalled as f32;
        fld[29] = max_wall_hard as f32;
        fld[30] = best_sweeper_min_beat as f32;
        fld[31] = team_mean_beat as f32;
        fld[32] = (safe_sw_cnt * 0.5).clamp(0.0, 1.0) as f32;
        fld[33] = (1.0 - min_sw_ratio.min(1.0)) as f32;
        fld[35] = team_has_hb as f32;
        fld[36] = team_has_slp as f32;
        fld[37] = max_boom_vs_act as f32;
        fld[39] = team_rec_log as f32;
        fld[40] = team_pp_frac;
        fld[41] = turn_f;
        fld[42] = act_walls_opp_act;
        out.field[s] = fld;
    }
}

#[inline]
pub(crate) fn extract_vnet_features_into_shared(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    lut: Option<&VnetWorldLut>,
    skip_static_mon: bool,
    precomp_phys: Option<(f64, f64, f64)>,
    out: &mut VnetFeatures,
    shared_out: Option<&mut VnetExtractShared>,
) -> [[bool; 3]; 2] {
    let (phys_logit, phys_race_margin, phys_eot_diff) = match precomp_phys {
        Some(t) => t,
        None => eval_physics_for_vnet_with_lut(state, info, revealed_mask, lut.map(|l| &l.phys_lut)),
    };
    let s0_logit = if phys_logit.is_finite() {
        phys_logit as f32
    } else if phys_logit.is_sign_positive() {
        20.0
    } else {
        -20.0
    };

    let mut alive_mask = [0u8; 2];
    let mut active_idx = [0u8; 2];
    let mut mon_item_id = [[0u8; 3]; 2];
    let mut mon_item_unchanged = [[false; 3]; 2];
    let mut mon_pp_nz = [[0u8; 3]; 2];
    let mut mon_pp_full = [[false; 3]; 2];
    let mut static_valid = [[false; 3]; 2];

    for s in 0..2 {
        active_idx[s] = state.active_idx(s) as u8;
        for sl in 0..3 {
            let mdyn = state.mons[s][sl];
            if mdyn.is_alive() {
                alive_mask[s] |= 1u8 << sl;
                if (revealed_mask[s] & (1u8 << sl)) != 0 {
                    let it_id = state.mon_item(info, s, sl);
                    mon_item_id[s][sl] = it_id;
                    let pp_nz: u8 = ((mdyn.pp[0] != 0) as u8)
                        | (((mdyn.pp[1] != 0) as u8) << 1)
                        | (((mdyn.pp[2] != 0) as u8) << 2)
                        | (((mdyn.pp[3] != 0) as u8) << 3);
                    mon_pp_nz[s][sl] = pp_nz;
                    if let Some(l) = lut {
                        let i_unc = it_id == l.orig_item[s][sl];
                        let p_full = (pp_nz & l.move_present_mask[s][sl])
                            == l.move_present_mask[s][sl];
                        mon_item_unchanged[s][sl] = i_unc;
                        mon_pp_full[s][sl] = p_full;
                        static_valid[s][sl] = i_unc && p_full;
                    }
                }
            }
        }
    }

    // Precompute `3×3` pairwise normal/boom damage fractions strictly over revealed alive slots.
    // Uses `O(1)` `VnetWorldLut` whenever the pair has zero dynamic modifiers (0-ULP exact!).
    let mut dmg_norm = [[[0.0f64; 3]; 3]; 2];
    let mut dmg_boom = [[[0.0f64; 3]; 3]; 2];
    let mut dmg_is_full = [[[false; 3]; 3]; 2];
    let weather_dmg_clean = !matches!(state.weather(), Weather::Rain | Weather::Sun);
    let has_reflect = [state.reflect_turns(0) > 0, state.reflect_turns(1) > 0];
    let has_lightscreen = [state.lightscreen_turns(0) > 0, state.lightscreen_turns(1) > 0];
    let has_foresight = [state.has_foresight(0), state.has_foresight(1)];
    let has_minimize = [
        state.has_vol(0, vol_flag::MINIMIZE),
        state.has_vol(1, vol_flag::MINIMIZE),
    ];
    let act_atk_clean = [
        state.boost(0, stat_idx::ATK) == 0,
        state.boost(1, stat_idx::ATK) == 0,
    ];
    let act_spa_clean = [
        state.boost(0, stat_idx::SPA) == 0,
        state.boost(1, stat_idx::SPA) == 0,
    ];
    let act_acc_clean = [
        state.boost(0, stat_idx::ACC) == 0,
        state.boost(1, stat_idx::ACC) == 0,
    ];
    let act_def_clean_phys = [
        state.boost(0, stat_idx::DEF) == 0,
        state.boost(1, stat_idx::DEF) == 0,
    ];
    let act_def_clean_spec = [
        state.boost(0, stat_idx::SPD) == 0,
        state.boost(1, stat_idx::SPD) == 0,
    ];
    let act_eva_clean = [
        state.boost(0, stat_idx::EVA) == 0 && !has_minimize[0],
        state.boost(1, stat_idx::EVA) == 0 && !has_minimize[1],
    ];

    for s in 0..2 {
        let opp = s ^ 1;
        let act_s = active_idx[s] as usize;
        let act_opp = active_idx[opp] as usize;
        let opp_univ_clean = weather_dmg_clean && !has_foresight[opp];
        let rev_s = alive_mask[s] & revealed_mask[s];
        let rev_opp = alive_mask[opp] & revealed_mask[opp];
        for a_sl in 0..3 {
            if (rev_s & (1u8 << a_sl)) == 0 {
                continue;
            }
            let att_dyn = state.mons[s][a_sl];
            let att_pp_nz = mon_pp_nz[s][a_sl];
            let att_item_unchanged = mon_item_unchanged[s][a_sl];
            let att_pp_full = mon_pp_full[s][a_sl];
            let att_is_act = a_sl == act_s;
            let att_univ_clean = opp_univ_clean && (!att_is_act || act_acc_clean[s]);
            let att_phys_self_clean =
                att_dyn.status() != Status::Brn && (!att_is_act || act_atk_clean[s]);
            let att_spec_self_clean = !att_is_act || act_spa_clean[s];
            for d_sl in 0..3 {
                if (rev_opp & (1u8 << d_sl)) == 0 {
                    continue;
                }
                let def_is_act = d_sl == act_opp;
                let (dn, db, is_full) = if let Some(l) = lut {
                    let att_item_ok = att_item_unchanged
                        || (!l.orig_item_affects_att[s][a_sl]
                            && !item_affects_vnet_att(mon_item_id[s][a_sl]));
                    let def_item_ok = mon_item_unchanged[opp][d_sl]
                        || (!l.orig_item_affects_def[opp][d_sl]
                            && !item_affects_vnet_def(mon_item_id[opp][d_sl]));
                    let has_phys = l.has_phys_dmg[s][a_sl]
                        || (att_pp_nz & l.move_present_mask[s][a_sl]) == 0;
                    let has_spec = l.has_spec_dmg[s][a_sl];
                    let phys_ok = !has_phys
                        || (att_phys_self_clean
                            && !has_reflect[opp]
                            && (!def_is_act || act_def_clean_phys[opp]));
                    let spec_ok = !has_spec
                        || (att_spec_self_clean
                            && !has_lightscreen[opp]
                            && (!def_is_act || act_def_clean_spec[opp]));
                    if att_univ_clean
                        && (!def_is_act || act_eva_clean[opp])
                        && att_item_ok
                        && def_item_ok
                        && !l.has_super_fang[s][a_sl]
                        && phys_ok
                        && spec_ok
                    {
                        if att_pp_full {
                            (
                                l.full_dmg_norm[s][a_sl][d_sl],
                                l.full_dmg_boom[s][a_sl][d_sl],
                                true,
                            )
                        } else {
                            let active_m = att_pp_nz & l.move_present_mask[s][a_sl];
                            let bmask = l.is_boom_mask[s][a_sl];
                            let row = &l.base_dmg[s][a_sl][d_sl];
                            let mut best_n = 0.0f64;
                            let mut best_b = 0.0f64;
                            if active_m == 0 {
                                best_n = l.struggle_dmg[s][a_sl][d_sl];
                            } else {
                                for mi in 0..4 {
                                    if (active_m & (1u8 << mi)) == 0 {
                                        continue;
                                    }
                                    let v = row[mi];
                                    if (bmask & (1u8 << mi)) != 0 {
                                        if v > best_b {
                                            best_b = v;
                                        }
                                    } else if v > best_n {
                                        best_n = v;
                                    }
                                }
                            }
                            ((best_n.min(1.5) / 1.5), (best_b.min(1.5) / 1.5), false)
                        }
                    } else {
                        let base_clean = att_univ_clean
                            && (!def_is_act || act_eva_clean[opp])
                            && att_item_ok
                            && def_item_ok;
                        let (dn, db) = best_pair_damage_fracs_with_lut(
                            state,
                            info,
                            s,
                            a_sl,
                            d_sl,
                            l,
                            base_clean,
                            phys_ok,
                            spec_ok,
                            has_foresight[opp],
                        );
                        (dn, db, false)
                    }
                } else {
                    let (dn, db) = best_pair_damage_fracs(state, info, s, a_sl, d_sl);
                    (dn, db, false)
                };
                dmg_norm[s][a_sl][d_sl] = dn;
                dmg_boom[s][a_sl][d_sl] = db;
                dmg_is_full[s][a_sl][d_sl] = is_full;
            }
        }
    }

    // Precompute per-mon sustain/HP/grounded flags strictly over revealed alive slots,
    // plus smooth `3×3` pairwise `wall_mat`, `beat_mat`, `speed_mat`, and `cur_ratio` (`0-ULP` exact).
    let mut mon_hp_f = [[0.0f64; 3]; 2];
    let mut mon_ehp_f = [[0.0f64; 3]; 2];
    let mut mon_has_half_heal = [[false; 3]; 2];
    let mut mon_has_rest = [[false; 3]; 2];
    let mut mon_has_lefties = [[false; 3]; 2];
    let mut mon_grounded = [[false; 3]; 2];
    let mut mon_rec_pp_sum = [[0.0f64; 3]; 2];
    let mut mon_pp_cur_sum = [[0.0f64; 3]; 2];
    let mut mon_pp_max_sum = [[0.0f64; 3]; 2];
    let mut mon_has_hb = [[false; 3]; 2];
    let mut mon_has_slp_mv = [[false; 3]; 2];
    let mut mon_pp_frac = [[0.0f64; 3]; 2];
    let mut mon_heal_pp_frac = [[0.0f64; 3]; 2];
    let mut mon_pp_exact_max = [[false; 3]; 2];
    let mut mon_tot_pp_norm = [[0.0f32; 3]; 2];
    let mut mon_min_nz_pp_norm = [[0.0f32; 3]; 2];

    for s in 0..2 {
        let act_s = active_idx[s] as usize;
        let has_sp = state.has_spikes(s);
        let rev_s = alive_mask[s] & revealed_mask[s];
        for sl in 0..3 {
            if (rev_s & (1u8 << sl)) == 0 {
                continue;
            }
            let mdyn = state.mons[s][sl];
            if let Some(l) = lut {
                let hf = if mdyn.hp() >= l.max_hp_u16[s][sl] {
                    1.0
                } else {
                    (mdyn.hp() as f64 / l.max_hp_f[s][sl]).clamp(0.0, 1.0)
                };
                let grounded = l.grounded[s][sl];
                mon_hp_f[s][sl] = hf;
                mon_ehp_f[s][sl] = if sl != act_s && has_sp && grounded {
                    (hf - 0.125).max(0.0)
                } else {
                    hf
                };
                mon_grounded[s][sl] = grounded;
                mon_has_lefties[s][sl] = if mon_item_unchanged[s][sl] {
                    l.orig_has_lefties[s][sl]
                } else {
                    ITEM_TABLE[mon_item_id[s][sl] as usize].kind == ItemKind::Leftovers
                };
                let pmask = l.move_present_mask[s][sl];
                let active_m = mon_pp_nz[s][sl] & pmask;
                mon_pp_max_sum[s][sl] = l.pp_max_sum[s][sl];
                let mhh = l.m_half_or_w_heal[s][sl];
                let mr = l.m_rest[s][sl];
                if u32::from_ne_bytes(mdyn.pp) == l.move_max_pp_u32[s][sl] {
                    mon_pp_exact_max[s][sl] = true;
                    mon_pp_cur_sum[s][sl] = l.pp_max_sum[s][sl];
                    mon_rec_pp_sum[s][sl] = l.full_rec_pp_sum[s][sl];
                    mon_pp_frac[s][sl] = l.full_pp_frac[s][sl];
                    mon_heal_pp_frac[s][sl] = l.full_heal_pp_frac[s][sl];
                    mon_tot_pp_norm[s][sl] = l.full_tot_pp_norm[s][sl];
                    mon_min_nz_pp_norm[s][sl] = l.full_min_nz_pp_norm[s][sl];
                } else {
                    let mut cur_s = 0.0f64;
                    let mut rec_s = 0.0f64;
                    let mut pp_r_sum = 0.0f64;
                    let mut heal_pp_r_sum = 0.0f64;
                    let mut tot_pp_u = 0u32;
                    let mut min_nz_pp_u = 99u32;
                    let mhp_mask = l.m_heal_pp[s][sl];
                    for mi in 0..4 {
                        if (pmask & (1u8 << mi)) == 0 {
                            continue;
                        }
                        let pp_u = mdyn.pp[mi];
                        tot_pp_u += pp_u as u32;
                        if pp_u > 0 && (pp_u as u32) < min_nz_pp_u {
                            min_nz_pp_u = pp_u as u32;
                        }
                        let mpp_u = l.move_max_pp_u8[s][sl][mi];
                        let pp = pp_u as f64;
                        let mpp = l.move_max_pp[s][sl][mi];
                        let (pp_min, pp_r) = if pp_u >= mpp_u {
                            (mpp, 1.0)
                        } else {
                            (pp, (pp / mpp).clamp(0.0, 1.0))
                        };
                        cur_s += pp_min;
                        pp_r_sum += pp_r;
                        if (mhp_mask & (1u8 << mi)) != 0 {
                            heal_pp_r_sum += pp_r;
                        }
                        if (mhh & (1u8 << mi)) != 0 {
                            rec_s += pp;
                        } else if (mr & (1u8 << mi)) != 0 {
                            rec_s += 2.0 * pp;
                        }
                    }
                    mon_pp_cur_sum[s][sl] = cur_s;
                    mon_rec_pp_sum[s][sl] = rec_s;
                    let mc = l.move_cnt[s][sl];
                    let hmc = l.heal_move_cnt[s][sl];
                    mon_pp_frac[s][sl] = if mc > 0.0 { pp_r_sum / mc } else { 0.0 };
                    mon_heal_pp_frac[s][sl] = if hmc > 0.0 { heal_pp_r_sum / hmc } else { 0.0 };
                    mon_tot_pp_norm[s][sl] = (tot_pp_u as f32 / 80.0).clamp(0.0, 1.5);
                    mon_min_nz_pp_norm[s][sl] = if min_nz_pp_u < 99 {
                        (min_nz_pp_u as f32 / 10.0).clamp(0.0, 1.5)
                    } else {
                        0.0
                    };
                }
                mon_has_half_heal[s][sl] = (active_m & mhh) != 0;
                mon_has_rest[s][sl] = (active_m & mr) != 0;
                mon_has_hb[s][sl] = (active_m & l.m_heal_bell[s][sl]) != 0;
                mon_has_slp_mv[s][sl] = (active_m & l.m_slp_mv[s][sl]) != 0;
            } else {
                let mspec = info.mon(s, sl);
                let max_hp = mspec.max_hp().max(1) as f64;
                let hf = (mdyn.hp() as f64 / max_hp).clamp(0.0, 1.0);
                let sp = mspec.species_data();
                let grounded = sp.type1 != TYPE_FLYING && sp.type2 != TYPE_FLYING;
                mon_hp_f[s][sl] = hf;
                mon_ehp_f[s][sl] = if sl != act_s && has_sp && grounded {
                    (hf - 0.125).max(0.0)
                } else {
                    hf
                };
                mon_grounded[s][sl] = grounded;
                mon_has_lefties[s][sl] =
                    ITEM_TABLE[mon_item_id[s][sl] as usize].kind == ItemKind::Leftovers;
                let mut pp_r_sum = 0.0f64;
                let mut heal_pp_r_sum = 0.0f64;
                let mut mc = 0.0f64;
                let mut hmc = 0.0f64;
                let mut tot_pp_u = 0u32;
                let mut min_nz_pp_u = 99u32;
                for mi in 0..4 {
                    let mid = mspec.moves[mi];
                    if mid == MOVE_NONE {
                        continue;
                    }
                    let md = &MOVE_TABLE[mid as usize];
                    let pp_u = mdyn.pp[mi];
                    tot_pp_u += pp_u as u32;
                    if pp_u > 0 && (pp_u as u32) < min_nz_pp_u {
                        min_nz_pp_u = pp_u as u32;
                    }
                    let pp = pp_u as f64;
                    let mpp = md.max_pp.max(1) as f64;
                    let pp_r = (pp / mpp).clamp(0.0, 1.0);
                    pp_r_sum += pp_r;
                    mc += 1.0;
                    if matches!(
                        md.effect,
                        MoveEffect::HalfHeal
                            | MoveEffect::WeatherHeal
                            | MoveEffect::PainSplit
                            | MoveEffect::Rest
                    ) {
                        heal_pp_r_sum += pp_r;
                        hmc += 1.0;
                    }
                    mon_pp_cur_sum[s][sl] += pp.min(mpp);
                    mon_pp_max_sum[s][sl] += mpp;
                    if mdyn.pp[mi] == 0 {
                        continue;
                    }
                    match md.effect {
                        MoveEffect::HalfHeal | MoveEffect::WeatherHeal => {
                            mon_has_half_heal[s][sl] = true;
                            mon_rec_pp_sum[s][sl] += pp;
                        }
                        MoveEffect::Rest => {
                            mon_has_rest[s][sl] = true;
                            mon_rec_pp_sum[s][sl] += 2.0 * pp;
                        }
                        MoveEffect::HealBell => {
                            mon_has_hb[s][sl] = true;
                        }
                        MoveEffect::StatusMove if md.effect_param == 3 => {
                            mon_has_slp_mv[s][sl] = true;
                        }
                        _ => {}
                    }
                }
                mon_pp_frac[s][sl] = if mc > 0.0 { pp_r_sum / mc } else { 0.0 };
                mon_heal_pp_frac[s][sl] = if hmc > 0.0 { heal_pp_r_sum / hmc } else { 0.0 };
                mon_tot_pp_norm[s][sl] = (tot_pp_u as f32 / 80.0).clamp(0.0, 1.5);
                mon_min_nz_pp_norm[s][sl] = if min_nz_pp_u < 99 {
                    (min_nz_pp_u as f32 / 10.0).clamp(0.0, 1.5)
                } else {
                    0.0
                };
            }
        }
    }

    // Precompute effective speed once per revealed alive mon (6 calls instead of 36!),
    // then `wall_mat`, `speed_mat`, `beat_mat`, and `cur_ratio` (`0-ULP` exact!).
    let mut eff_spe = [[0u32; 3]; 2];
    let mut spe_is_base = [[false; 3]; 2];
    for s in 0..2 {
        let act_s = active_idx[s] as usize;
        let rev_s = alive_mask[s] & revealed_mask[s];
        for a in 0..3 {
            if (rev_s & (1u8 << a)) == 0 {
                continue;
            }
            let b = if a == act_s {
                state.boost(s, stat_idx::SPE)
            } else {
                0
            };
            let is_par = state.mons[s][a].status() == Status::Par;
            eff_spe[s][a] = if b == 0 && !is_par {
                spe_is_base[s][a] = true;
                if let Some(l) = lut {
                    l.base_spe_x3360[s][a]
                } else {
                    castle_speed_x3360(info.mon(s, a).stat(stat_idx::SPE), 0, false)
                }
            } else {
                castle_speed_x3360(info.mon(s, a).stat(stat_idx::SPE), b, is_par)
            };
        }
    }

    // `wall_mat[s][a][e]` = how strongly defender `(s^1, e)` walls attacker `(s, a)`.
    let mut inv_hp_den = [[1.0f64; 3]; 2];
    for s in 0..2 {
        let rev_s = alive_mask[s] & revealed_mask[s];
        for sl in 0..3 {
            if (rev_s & (1u8 << sl)) != 0 {
                let d = mon_hp_f[s][sl].max(0.05);
                inv_hp_den[s][sl] = if d == 1.0 { 1.0 } else { 1.0 / d };
            }
        }
    }
    let mut wall_mat = [[[0.0f64; 3]; 3]; 2];
    let mut speed_mat = [[[0.5f64; 3]; 3]; 2];
    let mut beat_mat = [[[0.5f64; 3]; 3]; 2];
    let mut cur_ratio = [[[0.0f64; 3]; 3]; 2];
    let rev0 = alive_mask[0] & revealed_mask[0];
    let rev1 = alive_mask[1] & revealed_mask[1];
    for a in 0..3 {
        if (rev0 & (1u8 << a)) == 0 {
            continue;
        }
        let sa = eff_spe[0][a];
        let a_left = if mon_has_lefties[0][a] { 0.0625f32 } else { 0.0f32 };
        let inv0 = inv_hp_den[0][a];
        let hp0_f32 = mon_hp_f[0][a] as f32;
        for e in 0..3 {
            if (rev1 & (1u8 << e)) == 0 {
                continue;
            }
            let d01 = dmg_norm[0][a][e] * 1.5;
            let d10 = dmg_norm[1][e][a] * 1.5;
            cur_ratio[0][a][e] = (d01 * inv_hp_den[1][e]).min(2.0) * 0.5;
            cur_ratio[1][e][a] = (d10 * inv0).min(2.0) * 0.5;

            let w01 = if dmg_is_full[0][a][e] && static_valid[1][e] {
                lut.unwrap().full_wall_mat[0][a][e]
            } else {
                let wr = if mon_has_half_heal[1][e] {
                    ((0.50 - d01) * (1.0 / 0.12)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let ws = if mon_has_rest[1][e] {
                    0.75 * ((0.42 - d01) * (1.0 / 0.12)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let wl = if mon_has_lefties[1][e] {
                    0.45 * ((0.24 - d01) * 10.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                wr.max(ws).max(wl)
            };
            let w10 = if dmg_is_full[1][e][a] && static_valid[0][a] {
                lut.unwrap().full_wall_mat[1][e][a]
            } else {
                let wr = if mon_has_half_heal[0][a] {
                    ((0.50 - d10) * (1.0 / 0.12)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let ws = if mon_has_rest[0][a] {
                    0.75 * ((0.42 - d10) * (1.0 / 0.12)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let wl = if mon_has_lefties[0][a] {
                    0.45 * ((0.24 - d10) * 10.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                wr.max(ws).max(wl)
            };
            wall_mat[0][a][e] = w01;
            wall_mat[1][e][a] = w10;

            let se = eff_spe[1][e];
            let sp01 = if sa > se {
                1.0
            } else if sa < se {
                0.0
            } else {
                0.5
            };
            let sp10 = 1.0 - sp01;
            speed_mat[0][a][e] = sp01;
            speed_mat[1][e][a] = sp10;

            let pair_static = dmg_is_full[0][a][e]
                && dmg_is_full[1][e][a]
                && static_valid[0][a]
                && static_valid[1][e]
                && hp0_f32 == 1.0
                && mon_hp_f[1][e] == 1.0
                && sa == lut.unwrap().base_spe_x3360[0][a]
                && se == lut.unwrap().base_spe_x3360[1][e];
            let b01 = if pair_static {
                lut.unwrap().full_beat_mat[0][a][e]
            } else {
                let e_left = if mon_has_lefties[1][e] { 0.0625f32 } else { 0.0f32 };
                let my_net = (d01 as f32 - e_left).max(0.02);
                let opp_net = (d10 as f32 - a_left).max(0.02);
                let my_htk = (mon_hp_f[1][e] as f32 / my_net).min(12.0);
                let opp_htk = (hp0_f32 / opp_net).min(12.0);
                let margin = (opp_htk - my_htk)
                    + 0.4 * (sp01 - sp10) as f32
                    + 2.0 * (w10 - w01) as f32;
                fast_antisym_sigmoid_f32_as_f64((margin * 0.55) as f64)
            };
            beat_mat[0][a][e] = b01;
            beat_mat[1][e][a] = 1.0 - b01;
        }
    }

    for s in 0..2 {
        let opp = s ^ 1;
        let opp_act = active_idx[opp] as usize;
        let opp_act_alive =
            ((alive_mask[opp] & revealed_mask[opp]) & (1u8 << opp_act)) != 0;

        // Keep the active first and add the two bench terms together so a
        // bench permutation cannot change rounding in any team feature.
        let mut slots = [opp_act; 3];
        let mut n_slots = usize::from(opp_act_alive);
        for d in 0..3 {
            if d != opp_act && (alive_mask[opp] & revealed_mask[opp] & (1 << d)) != 0 {
                slots[n_slots] = d;
                n_slots += 1;
            }
        }
        let inv_n = 1.0 / n_slots.max(1) as f64;
        let mut best_unwalled = 0.0f64;
        let mut max_wall_hard = 0.0f64;
        let mut best_sweeper_min_beat = 0.0f64;
        let mut mean_beat = [0.0; 3];

        let opp_act_inv_hp_den = if opp_act_alive {
            inv_hp_den[opp][opp_act]
        } else {
            1.0
        };
        let mut act_has_heal_move = false;
        let mut act_has_lefties = false;
        let act = active_idx[s] as usize;

        // Per-mon features for revealed alive mons on side `s`
        for sl in 0..3 {
            let is_alive = (alive_mask[s] & (1u8 << sl)) != 0;
            let is_rev = (revealed_mask[s] & (1u8 << sl)) != 0;
            if !is_alive || !is_rev {
                continue;
            }
            let mdyn = state.mons[s][sl];
            let hp_frac = mon_hp_f[s][sl];
            let pp_frac = mon_pp_frac[s][sl];
            let heal_pp_frac = mon_heal_pp_frac[s][sl];

            if sl == act {
                act_has_lefties = mon_has_lefties[s][sl];
                if let Some(l) = lut {
                    let active_m = mon_pp_nz[s][sl] & l.move_present_mask[s][sl];
                    act_has_heal_move = (active_m & (l.m_recover[s][sl] | l.m_rest[s][sl])) != 0;
                } else {
                    act_has_heal_move = mon_has_half_heal[s][sl]
                        || mon_has_rest[s][sl]
                        || info.mon(s, sl).moves.iter().enumerate().any(|(mi, &mid)| {
                            mid != MOVE_NONE
                                && mdyn.pp[mi] > 0
                                && MOVE_TABLE[mid as usize].effect == MoveEffect::PainSplit
                        });
                }
            }

            let st_kind = mdyn.status();
            let (is_slp, slp_t, is_frz, is_par, is_brn, is_psn) = match st_kind {
                Status::None | Status::Fnt => (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32),
                Status::Slp => (
                    1.0,
                    (mdyn.sleep_turns().min(6) as f64 / 6.0) as f32,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
                Status::Frz => (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                Status::Par => (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                Status::Brn => (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                Status::Psn => (0.0, 0.0, 0.0, 0.0, 0.0, 0.67),
                Status::Tox => (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            };

            // Combat vs opp active (reuses precomputed `cur_ratio`, 0-ULP exact!)
            let (
                d_to_act,
                d_from_act,
                faster_act,
                boom_act,
                d_to_act_cur,
                d_from_act_cur,
                boom_act_cur,
                walls_act,
                walled_by_act,
                beats_act,
            ) = if opp_act_alive {
                let dt = dmg_norm[s][sl][opp_act];
                let df = dmg_norm[opp][opp_act][sl];
                let db = dmg_boom[s][sl][opp_act];
                let db_cur = if db == 0.0 {
                    0.0
                } else {
                    (db * 1.5 * opp_act_inv_hp_den).min(2.0) * 0.5
                };
                (
                    dt,
                    df,
                    speed_mat[s][sl][opp_act],
                    db,
                    cur_ratio[s][sl][opp_act],
                    cur_ratio[opp][opp_act][sl],
                    db_cur,
                    wall_mat[opp][opp_act][sl],
                    wall_mat[s][sl][opp_act],
                    beat_mat[s][sl][opp_act],
                )
            } else {
                (0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5)
            };

            // Fused single-pass `0-ULP` bench-permutation-invariant aggregation over all 1..=3 opp slots
            // (reuses precomputed `cur_ratio`, zero divisions inside loop!)
            let (
                mean_to,
                min_to,
                mean_from,
                max_from,
                min_to_cur,
                max_to_cur,
                walls_team_mean,
                walled_by_team_max,
                beats_team_mean,
                beats_team_min,
                faster_team_mean,
                ohko_opp_frac,
                ohko_by_opp_frac,
            ) = {
                if n_slots == 0 {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    let mut v_to = [0.0f64; 3];
                    let mut v_from = [0.0f64; 3];
                    let mut v_to_cur = [0.0f64; 3];
                    let mut v_walls = [0.0f64; 3];
                    let mut v_walled = [0.0f64; 3];
                    let mut v_beats = [0.0f64; 3];
                    let mut v_fast = [0.0f64; 3];
                    let mut v_ohko = [0.0f64; 3];
                    let mut v_ohko_by = [0.0f64; 3];
                    for idx in 0..n_slots {
                        let d = slots[idx];
                        let r_to = cur_ratio[s][sl][d];
                        let r_fr = cur_ratio[opp][d][sl];
                        v_to[idx] = dmg_norm[s][sl][d];
                        v_from[idx] = dmg_norm[opp][d][sl];
                        v_to_cur[idx] = r_to;
                        v_walls[idx] = wall_mat[opp][d][sl];
                        v_walled[idx] = wall_mat[s][sl][d];
                        v_beats[idx] = beat_mat[s][sl][d];
                        v_fast[idx] = speed_mat[s][sl][d];
                        v_ohko[idx] = ((r_to * 2.0 - 0.85) * 4.0).clamp(0.0, 1.0);
                        v_ohko_by[idx] = ((r_fr * 2.0 - 0.85) * 4.0).clamp(0.0, 1.0);
                    }
                    // Unused entries are zero. The two bench terms commute.
                    let sum = |v: &[f64; 3]| v[0] + (v[1] + v[2]);
                    #[inline(always)]
                    fn min_n(arr: &[f64; 3], n: usize) -> f64 {
                        let mut m = arr[0];
                        if n >= 2 && arr[1] < m {
                            m = arr[1];
                        }
                        if n >= 3 && arr[2] < m {
                            m = arr[2];
                        }
                        m
                    }
                    #[inline(always)]
                    fn max_n(arr: &[f64; 3], n: usize) -> f64 {
                        let mut m = arr[0];
                        if n >= 2 && arr[1] > m {
                            m = arr[1];
                        }
                        if n >= 3 && arr[2] > m {
                            m = arr[2];
                        }
                        m
                    }
                    let min_to = min_n(&v_to, n_slots);
                    let max_from = max_n(&v_from, n_slots);
                    let min_beat = min_n(&v_beats, n_slots);
                    let sum_beat = sum(&v_beats);
                    best_unwalled = best_unwalled.max(min_to);
                    let hard = (1.0 / (max_from * 1.5 + 0.12)).min(8.0) / 8.0;
                    max_wall_hard = max_wall_hard.max(hard);
                    best_sweeper_min_beat = best_sweeper_min_beat.max(min_beat);
                    // Preserve the field's division and the mon's reciprocal
                    // multiply separately for bit-exact feature extraction.
                    mean_beat[sl] = sum_beat / n_slots as f64;
                    (
                        sum(&v_to) * inv_n,
                        min_to,
                        sum(&v_from) * inv_n,
                        max_from,
                        min_n(&v_to_cur, n_slots),
                        max_n(&v_to_cur, n_slots),
                        sum(&v_walls) * inv_n,
                        max_n(&v_walled, n_slots),
                        sum_beat * inv_n,
                        min_beat,
                        sum(&v_fast) * inv_n,
                        sum(&v_ohko) * inv_n,
                        sum(&v_ohko_by) * inv_n,
                    )
                }
            };

            let dst_m: &mut [f32] = &mut out.mon[s][sl];
            // Dynamic + status features (always written!)
            dst_m[1] = hp_frac as f32;
            dst_m[4] = is_slp;
            dst_m[5] = slp_t;
            dst_m[6] = is_frz;
            dst_m[7] = is_par;
            dst_m[8] = is_brn;
            dst_m[9] = is_psn;
            dst_m[19] = pp_frac as f32;
            dst_m[20] = d_to_act as f32;
            dst_m[21] = d_from_act as f32;
            dst_m[22] = faster_act as f32;
            dst_m[23] = boom_act as f32;
            dst_m[24] = mean_to as f32;
            dst_m[25] = min_to as f32;
            dst_m[26] = mean_from as f32;
            dst_m[27] = max_from as f32;
            dst_m[28] = d_to_act_cur as f32;
            dst_m[29] = d_from_act_cur as f32;
            dst_m[30] = boom_act_cur as f32;
            dst_m[31] = max_to_cur as f32;
            dst_m[32] = min_to_cur as f32;
            dst_m[33] = heal_pp_frac as f32;
            dst_m[40] = mon_ehp_f[s][sl] as f32;
            dst_m[41] = walls_act as f32;
            dst_m[42] = walled_by_act as f32;
            dst_m[43] = beats_act as f32;
            dst_m[44] = walls_team_mean as f32;
            dst_m[45] = walled_by_team_max as f32;
            dst_m[46] = beats_team_mean as f32;
            dst_m[47] = beats_team_min as f32;
            dst_m[48] = faster_team_mean as f32;
            dst_m[49] = ohko_opp_frac as f32;
            dst_m[50] = ohko_by_opp_frac as f32;
            // V9 dynamic features (`eff_spe`, `tot_pp`, `min_nz_pp`)
            dst_m[61] = ((eff_spe[s][sl].max(1) as f64 / 3360.0) / 300.0).clamp(0.0, 3.0) as f32;
            dst_m[83] = mon_tot_pp_norm[s][sl];
            dst_m[84] = mon_min_nz_pp_norm[s][sl];

            if !(skip_static_mon && static_valid[s][sl]) {
                let mspec = info.mon(s, sl);
                let max_hp = lut.map_or_else(|| mspec.max_hp().max(1) as f64, |l| l.max_hp_f[s][sl]);
                let (max_hp_n, lvl_n) = if let Some(l) = lut {
                    (l.max_hp_norm[s][sl], l.level_norm[s][sl])
                } else {
                    (
                        (max_hp / 400.0).clamp(0.0, 1.5) as f32,
                        ((mspec.level() as f64 - 50.0) / 5.0).clamp(0.0, 1.0) as f32,
                    )
                };
                let (has_lefties, berry_heal, has_status_berry, has_survive_item) =
                    if mon_item_unchanged[s][sl] {
                        let l = lut.unwrap();
                        (
                            if l.orig_has_lefties[s][sl] { 1.0f32 } else { 0.0f32 },
                            l.orig_berry_heal[s][sl] as f32,
                            l.orig_has_status_berry[s][sl] as f32,
                            l.orig_has_survive_item[s][sl] as f32,
                        )
                    } else {
                        let item_kind = ITEM_TABLE[mon_item_id[s][sl] as usize].kind;
                        let hl = if item_kind == ItemKind::Leftovers { 1.0 } else { 0.0 };
                        let bh = match item_kind {
                            ItemKind::Berry => (10.0 / max_hp).min(0.5),
                            ItemKind::BerryJuice => (20.0 / max_hp).min(0.5),
                            ItemKind::GoldBerry => (30.0 / max_hp).min(0.5),
                            _ => 0.0,
                        };
                        let hsb = if matches!(
                            item_kind,
                            ItemKind::MintBerry
                                | ItemKind::MiracleBerry
                                | ItemKind::PrzCureBerry
                                | ItemKind::IceBerry
                                | ItemKind::PsnCureBerry
                                | ItemKind::BurntBerry
                                | ItemKind::BitterBerry
                        ) {
                            1.0
                        } else {
                            0.0
                        };
                        let hsi = match item_kind {
                            ItemKind::FocusBand | ItemKind::BrightPowder => 1.0,
                            ItemKind::QuickClaw | ItemKind::ScopeLens => 0.5,
                            _ => 0.0,
                        };
                        (hl, bh as f32, hsb, hsi)
                    };

                let (
                    has_recover,
                    has_rest,
                    has_sleep_talk,
                    has_boom,
                    has_setup,
                    has_disrupt,
                    has_priority,
                    has_sleep_move,
                    has_para_move,
                    has_phaze_haze,
                    has_trap_encore_perish,
                    has_heal_bell,
                    has_counter_mcoat,
                    has_baton_pass,
                    has_spikes_mv,
                    has_dbond_endure,
                ) = if let Some(l) = lut {
                    let active_m = mon_pp_nz[s][sl] & l.move_present_mask[s][sl];
                    let fbit = |m: u8| if (active_m & m) != 0 { 1.0f32 } else { 0.0f32 };
                    let spikes_v = if (active_m & l.m_spikes[s][sl]) != 0 {
                        1.0f32
                    } else if (active_m & l.m_rapid_spin[s][sl]) != 0 {
                        0.5f32
                    } else {
                        0.0f32
                    };
                    (
                        fbit(l.m_recover[s][sl]),
                        fbit(l.m_rest[s][sl]),
                        fbit(l.m_sleep_talk[s][sl]),
                        fbit(l.is_boom_mask[s][sl]),
                        fbit(l.m_setup[s][sl]),
                        fbit(l.m_disrupt[s][sl]),
                        fbit(l.m_priority[s][sl]),
                        fbit(l.m_slp_mv[s][sl]),
                        fbit(l.m_para_mv[s][sl]),
                        fbit(l.m_phaze_haze[s][sl]),
                        fbit(l.m_trap[s][sl]),
                        fbit(l.m_heal_bell[s][sl]),
                        fbit(l.m_counter[s][sl]),
                        fbit(l.m_baton_pass[s][sl]),
                        spikes_v,
                        fbit(l.m_dbond[s][sl]),
                    )
                } else {
                    let mut has_recover = 0.0f32;
                    let mut has_rest = 0.0f32;
                    let mut has_sleep_talk = 0.0f32;
                    let mut has_boom = 0.0f32;
                    let mut has_setup = 0.0f32;
                    let mut has_disrupt = 0.0f32;
                    let mut has_priority = 0.0f32;
                    let mut has_sleep_move = 0.0f32;
                    let mut has_para_move = 0.0f32;
                    let mut has_phaze_haze = 0.0f32;
                    let mut has_trap_encore_perish = 0.0f32;
                    let mut has_heal_bell = 0.0f32;
                    let mut has_counter_mcoat = 0.0f32;
                    let mut has_baton_pass = 0.0f32;
                    let mut has_spikes_mv = 0.0f32;
                    let mut has_dbond_endure = 0.0f32;

                    for mi in 0..4 {
                        let mid = mspec.moves[mi];
                        if mid == MOVE_NONE || mdyn.pp[mi] == 0 {
                            continue;
                        }
                        let md = &MOVE_TABLE[mid as usize];
                        if md.priority > 0 && md.category != 0 {
                            has_priority = 1.0;
                        }
                        match md.effect {
                            MoveEffect::HalfHeal | MoveEffect::WeatherHeal | MoveEffect::PainSplit => {
                                has_recover = 1.0;
                            }
                            MoveEffect::Rest => has_rest = 1.0,
                            MoveEffect::SleepTalk => has_sleep_talk = 1.0,
                            MoveEffect::SelfDestruct => has_boom = 1.0,
                            MoveEffect::HealBell => has_heal_bell = 1.0,
                            MoveEffect::Curse
                            | MoveEffect::BellyDrum
                            | MoveEffect::BoostSelf
                            | MoveEffect::Minimize => has_setup = 1.0,
                            MoveEffect::StatusMove => {
                                has_disrupt = 1.0;
                                if md.effect_param == 3 {
                                    has_sleep_move = 1.0;
                                } else if md.effect_param == 2 {
                                    has_para_move = 1.0;
                                }
                            }
                            MoveEffect::Phaze | MoveEffect::Haze => {
                                has_disrupt = 1.0;
                                has_phaze_haze = 1.0;
                            }
                            MoveEffect::Spikes => {
                                has_disrupt = 1.0;
                                has_trap_encore_perish = 1.0;
                                has_spikes_mv = 1.0;
                            }
                            MoveEffect::RapidSpin => {
                                has_spikes_mv = has_spikes_mv.max(0.5);
                            }
                            MoveEffect::DestinyBond | MoveEffect::Endure | MoveEffect::ReversalFlail => {
                                has_disrupt = 1.0;
                                if md.effect == MoveEffect::DestinyBond {
                                    has_trap_encore_perish = 1.0;
                                }
                                has_dbond_endure = 1.0;
                            }
                            MoveEffect::Encore
                            | MoveEffect::PerishSong
                            | MoveEffect::MeanLook
                            | MoveEffect::LeechSeed => {
                                has_disrupt = 1.0;
                                has_trap_encore_perish = 1.0;
                            }
                            MoveEffect::Counter | MoveEffect::MirrorCoat => {
                                has_disrupt = 1.0;
                                has_counter_mcoat = 1.0;
                            }
                            MoveEffect::BatonPass => {
                                has_disrupt = 1.0;
                                has_baton_pass = 1.0;
                            }
                            _ => {}
                        }
                    }
                    (
                        has_recover,
                        has_rest,
                        has_sleep_talk,
                        has_boom,
                        has_setup,
                        has_disrupt,
                        has_priority,
                        has_sleep_move,
                        has_para_move,
                        has_phaze_haze,
                        has_trap_encore_perish,
                        has_heal_bell,
                        has_counter_mcoat,
                        has_baton_pass,
                        has_spikes_mv,
                        has_dbond_endure,
                    )
                };

                dst_m[0] = 1.0;
                dst_m[2] = max_hp_n;
                dst_m[3] = lvl_n;
                dst_m[10] = has_lefties;
                dst_m[11] = berry_heal;
                dst_m[12] = has_status_berry;
                dst_m[13] = has_recover;
                dst_m[14] = has_rest;
                dst_m[15] = has_sleep_talk;
                dst_m[16] = has_boom;
                dst_m[17] = has_setup;
                dst_m[18] = has_disrupt;
                dst_m[34] = has_priority;
                dst_m[35] = has_sleep_move;
                dst_m[36] = has_para_move;
                dst_m[37] = has_phaze_haze;
                dst_m[38] = has_trap_encore_perish;
                dst_m[39] = has_survive_item;
                dst_m[51] = has_heal_bell;
                dst_m[52] = has_counter_mcoat;
                dst_m[53] = has_baton_pass;
                dst_m[54] = has_spikes_mv;
                dst_m[55] = has_dbond_endure;

                // V9 static features (`56..61`, `62..66`, `66..83`, `85`, `86..119`)
                if let Some(l) = lut {
                    let st_f = l.static_stats[s][sl];
                    dst_m[56] = st_f[0];
                    dst_m[57] = st_f[1];
                    dst_m[58] = st_f[2];
                    dst_m[59] = st_f[3];
                    dst_m[60] = st_f[4];
                    dst_m[62] = st_f[5];
                    dst_m[63] = st_f[6];
                    dst_m[64] = st_f[7];
                    dst_m[65] = if mon_item_unchanged[s][sl] { 0.0 } else { 1.0 };
                    dst_m[66..83].fill(0.0);
                    let ib = if mon_item_unchanged[s][sl] {
                        l.orig_item_bucket[s][sl] as usize
                    } else {
                        vnet_item_bucket(ITEM_TABLE[mon_item_id[s][sl] as usize].kind)
                    };
                    dst_m[66 + ib] = 1.0;
                    dst_m[85] = (l.move_present_mask[s][sl] & !mon_pp_nz[s][sl]).count_ones() as f32 * 0.25;
                    let fbits = if mon_pp_full[s][sl] {
                        l.full_fine_move_mask[s][sl]
                    } else {
                        let mut b = 0u64;
                        for mi in 0..4 {
                            let mid = mspec.moves[mi];
                            if mid != MOVE_NONE && mdyn.pp[mi] > 0 {
                                b |= vnet_move_fine_bits(mid);
                            }
                        }
                        b
                    };
                    for bi in 0..33 {
                        dst_m[86 + bi] = if (fbits & (1u64 << bi)) != 0 { 1.0 } else { 0.0 };
                    }
                } else {
                    dst_m[56] = (mspec.stat(stat_idx::ATK) as f32 / 300.0).clamp(0.0, 2.0);
                    dst_m[57] = (mspec.stat(stat_idx::DEF) as f32 / 300.0).clamp(0.0, 2.0);
                    dst_m[58] = (mspec.stat(stat_idx::SPA) as f32 / 300.0).clamp(0.0, 2.0);
                    dst_m[59] = (mspec.stat(stat_idx::SPD) as f32 / 300.0).clamp(0.0, 2.0);
                    dst_m[60] = (mspec.stat(stat_idx::SPE) as f32 / 300.0).clamp(0.0, 2.0);
                    dst_m[62] = if mspec.gender() == 1 { 1.0 } else { 0.0 };
                    dst_m[63] = if mspec.gender() == 2 { 1.0 } else { 0.0 };
                    dst_m[64] = mspec.happiness as f32 / 255.0;
                    dst_m[65] = if mon_item_id[s][sl] != mspec.item { 1.0 } else { 0.0 };
                    dst_m[66..83].fill(0.0);
                    let ib = vnet_item_bucket(ITEM_TABLE[mon_item_id[s][sl] as usize].kind);
                    dst_m[66 + ib] = 1.0;
                    let mut zero_pp_cnt = 0u32;
                    let mut fbits = 0u64;
                    for mi in 0..4 {
                        let mid = mspec.moves[mi];
                        if mid == MOVE_NONE {
                            continue;
                        }
                        if mdyn.pp[mi] == 0 {
                            zero_pp_cnt += 1;
                        } else {
                            fbits |= vnet_move_fine_bits(mid);
                        }
                    }
                    dst_m[85] = zero_pp_cnt as f32 * 0.25;
                    for bi in 0..33 {
                        dst_m[86 + bi] = if (fbits & (1u64 << bi)) != 0 { 1.0 } else { 0.0 };
                    }
                }
            }
        }

        // Per-side field & active volatile context (0-ULP bench-perm & unrevealed invariant!)
        let act_alive = (alive_mask[s] & (1u8 << act)) != 0;
        let act_max_hp = lut.map_or_else(
            || info.mon(s, act).max_hp().max(1) as f64,
            |l| l.max_hp_f[s][act],
        );
        let (atk_b, def_b, spa_b, spd_b, spe_b, sub_f, is_cursed, is_seeded, conf_enc, perish_u) =
            if act_alive {
                let perish = state.perish_turns(s);
                let pu = if perish > 0 {
                    ((4u8.saturating_sub(perish)) as f64) / 3.0
                } else {
                    0.0
                };
                let ce = if state.confusion_turns(s) > 0 { 0.5 } else { 0.0 }
                    + if state.encore_turns(s) > 0 { 0.5 } else { 0.0 };
                (
                    state.boost(s, stat_idx::ATK) as f64 / 6.0,
                    state.boost(s, stat_idx::DEF) as f64 / 6.0,
                    state.boost(s, stat_idx::SPA) as f64 / 6.0,
                    state.boost(s, stat_idx::SPD) as f64 / 6.0,
                    state.boost(s, stat_idx::SPE) as f64 / 6.0,
                    ((state.sub_hp[s] as f64 / act_max_hp).clamp(0.0, 0.3)) * 4.0,
                    if state.has_vol(s, vol_flag::CURSE) { 1.0 } else { 0.0 },
                    if state.has_vol(s, vol_flag::LEECH_SEED) { 1.0 } else { 0.0 },
                    ce,
                    pu,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        // 0-ULP unrevealed-invariant & bench-perm-invariant team HP sum
        let mut bench_hps = [0.0f64; 2];
        let mut n_bh = 0usize;
        let mut act_hp_f = 0.0f64;
        for sl in 0..3 {
            let alive = (alive_mask[s] & (1u8 << sl)) != 0;
            let rev = (revealed_mask[s] & (1u8 << sl)) != 0;
            let hf = if !alive {
                0.0
            } else if !rev {
                1.0
            } else {
                mon_hp_f[s][sl]
            };
            if sl == act {
                act_hp_f = hf;
            } else {
                bench_hps[n_bh] = hf;
                n_bh += 1;
            }
        }
        let (bh_lo, bh_hi) = ordered_pair_f64(bench_hps[0], bench_hps[1]);
        let team_hp_sum = (act_hp_f + (bh_lo + bh_hi)) / 3.0;

        let sgn = if s == 0 { 1.0 } else { -1.0 };
        let race_pov = 0.5 + 0.5 * (sgn * phys_race_margin);
        let eot_pov = (sgn * phys_eot_diff).clamp(-0.5, 0.5);
        let fs_own = match (s, state.phase()) {
            (0, Phase::ForceSwitchP1 | Phase::ForceSwitchBoth | Phase::BatonPassP1) => 1.0,
            (1, Phase::ForceSwitchP2 | Phase::ForceSwitchBoth | Phase::BatonPassP2) => 1.0,
            _ => 0.0,
        };

        let (eva_b, acc_b, is_trapped, toxic_u) = if act_alive {
            (
                state.boost(s, stat_idx::EVA) as f32 / 6.0,
                state.boost(s, stat_idx::ACC) as f32 / 6.0,
                if state.has_vol(s, vol_flag::TRAPPED) { 1.0f32 } else { 0.0f32 },
                if state.mons[s][act].status() == Status::Tox {
                    (state.toxic_counter(s).min(15) as f32) / 6.0
                } else {
                    0.0f32
                },
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let act_sustain_margin = if act_alive && opp_act_alive {
            let heal_rate = (if act_has_heal_move { 0.5 } else { 0.0 })
                + (if act_has_lefties { 0.0625 } else { 0.0 });
            (heal_rate - dmg_norm[opp][opp_act][act] * 1.5).clamp(-1.0, 1.0) as f32
        } else {
            0.0f32
        };
        let mut best_bench_matchup = f64::NEG_INFINITY;
        let mut bench_hpp = [0.0f64; 2];
        let mut n_bhpp = 0usize;
        let mut safe_sw_cnt = 0.0f64;
        let mut min_sw_ratio = 1.0f64;
        for sl in 0..3 {
            if sl == act {
                continue;
            }
            let alive = (alive_mask[s] & (1u8 << sl)) != 0;
            let rev = (revealed_mask[s] & (1u8 << sl)) != 0;
            if alive && rev {
                if opp_act_alive {
                    let sc = dmg_norm[s][sl][opp_act] - dmg_norm[opp][opp_act][sl];
                    if sc > best_bench_matchup {
                        best_bench_matchup = sc;
                    }
                    let ehp = mon_ehp_f[s][sl];
                    if ehp > 0.05 {
                        let ratio = ((dmg_norm[opp][opp_act][sl] * 1.5) / ehp).clamp(0.0, 1.5);
                        if ratio < 0.45 {
                            safe_sw_cnt += 1.0;
                        }
                        if ratio < min_sw_ratio {
                            min_sw_ratio = ratio;
                        }
                    }
                }
                bench_hpp[n_bhpp] = mon_heal_pp_frac[s][sl];
                n_bhpp += 1;
            }
        }
        let best_bench_matchup_f = if best_bench_matchup.is_finite() {
            best_bench_matchup as f32
        } else {
            0.0f32
        };
        let (hpp_lo, hpp_hi) = ordered_pair_f64(bench_hpp[0], bench_hpp[1]);
        let team_heal_pp_sum = ((mon_heal_pp_frac[s][act] + (hpp_lo + hpp_hi)) / 3.0) as f32;
        let a0_cnt = alive_mask[0].count_ones();
        let a1_cnt = alive_mask[1].count_ones();
        let min_a = a0_cnt.min(a1_cnt);
        let max_a = a0_cnt.max(a1_cnt);
        let is_endgame_1vn = if min_a == 1 {
            if a0_cnt + a1_cnt <= 2 {
                1.0f32
            } else {
                0.5f32
            }
        } else {
            0.0f32
        };
        let is_2v2_phase = if min_a == 2 && max_a == 2 {
            1.0f32
        } else if min_a == 2 && max_a == 3 {
            0.5f32
        } else {
            0.0f32
        };

        let own_rev_alive_cnt = (alive_mask[s] & revealed_mask[s]).count_ones();
        let mut team_beat_bench = [0.0; 2];
        let mut max_boom_vs_act = 0.0f64;
        let mut team_has_hb = 0.0f64;
        let mut team_has_slp = 0.0f64;
        let mut rec_pp_bench = [0.0f64; 2];
        let mut pp_cur_bench = [0.0f64; 2];
        let mut pp_max_bench = [0.0f64; 2];
        let mut n_pp_bench = 0usize;

        let own_alive_cnt = alive_mask[s].count_ones();
        let opp_alive_cnt = alive_mask[opp].count_ones();
        for a in 0..3 {
            if ((alive_mask[s] & revealed_mask[s]) & (1u8 << a)) == 0 {
                continue;
            }
            if mon_has_hb[s][a] {
                team_has_hb = 1.0;
            }
            if mon_has_slp_mv[s][a] {
                team_has_slp = 1.0;
            }
            if own_alive_cnt >= 2 && opp_act_alive && dmg_boom[s][a][opp_act] > max_boom_vs_act {
                max_boom_vs_act = dmg_boom[s][a][opp_act];
            }
            if a != act {
                team_beat_bench[n_pp_bench] = mean_beat[a];
                rec_pp_bench[n_pp_bench] = mon_rec_pp_sum[s][a];
                pp_cur_bench[n_pp_bench] = mon_pp_cur_sum[s][a];
                pp_max_bench[n_pp_bench] = mon_pp_max_sum[s][a];
                n_pp_bench += 1;
            }
        }
        let team_mean_beat = if own_rev_alive_cnt > 0 {
            (mean_beat[act] + (team_beat_bench[0] + team_beat_bench[1])) / own_rev_alive_cnt as f64
        } else {
            0.5
        };

        let mut opp_has_asleep = 0.0f64;
        let mut opp_grounded_cnt = 0.0f64;
        for e in 0..3 {
            let e_alive = (alive_mask[opp] & (1u8 << e)) != 0;
            if !e_alive {
                continue;
            }
            let e_rev = (revealed_mask[opp] & (1u8 << e)) != 0;
            if e_rev {
                if state.mons[opp][e].status() == Status::Slp {
                    opp_has_asleep = 1.0;
                }
                if mon_grounded[opp][e] {
                    opp_grounded_cnt += 1.0;
                }
            } else {
                // Unrevealed bench: constant grounded assumption (0-ULP unrevealed invariant!)
                opp_grounded_cnt += 1.0;
            }
        }
        let spikes_x_opp_grounded = if opp_alive_cnt >= 2 && state.has_spikes(opp) {
            opp_grounded_cnt / 3.0
        } else {
            0.0
        };
        let (rp_lo, rp_hi) = ordered_pair_f64(rec_pp_bench[0], rec_pp_bench[1]);
        let act_rp = if ((alive_mask[s] & revealed_mask[s]) & (1u8 << act)) != 0 {
            mon_rec_pp_sum[s][act]
        } else {
            0.0
        };
        let team_rec_sum = act_rp + (rp_lo + rp_hi);
        let team_rec_log = if team_rec_sum > 0.0 {
            ((1.0 + team_rec_sum * 0.125).ln() * 0.25).clamp(0.0, 1.5)
        } else {
            0.0
        };
        let (pc_lo, pc_hi) = ordered_pair_f64(pp_cur_bench[0], pp_cur_bench[1]);
        let (pm_lo, pm_hi) = ordered_pair_f64(pp_max_bench[0], pp_max_bench[1]);
        let (act_pc, act_pm) = if ((alive_mask[s] & revealed_mask[s]) & (1u8 << act)) != 0 {
            (mon_pp_cur_sum[s][act], mon_pp_max_sum[s][act])
        } else {
            (0.0, 0.0)
        };
        let tot_pc = act_pc + (pc_lo + pc_hi);
        let tot_pm = act_pm + (pm_lo + pm_hi);
        let team_pp_frac = if tot_pm > 0.0 {
            (tot_pc / tot_pm).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let act_walls_opp_act = if act_alive
            && ((revealed_mask[s] & (1u8 << act)) != 0)
            && opp_act_alive
        {
            wall_mat[opp][opp_act][act]
        } else {
            0.0
        };

        // V9 (`44..69`): 24 G_STATE_BITS + `active_sleep_wakes_now` (0-ULP antisym/bench/unrev invariant!)
        let act_rev = (revealed_mask[s] & (1u8 << act)) != 0;
        let act_dyn = state.mons[s][act];
        let w_rain = if state.weather() == Weather::Rain { 1.0f32 } else { 0.0 };
        let w_sun = if state.weather() == Weather::Sun { 1.0f32 } else { 0.0 };
        let w_sand = if state.weather() == Weather::Sandstorm { 1.0f32 } else { 0.0 };
        let w_turns = (state.weather_turns().min(5) as f32) / 5.0;
        let enc_t = state.encore_turns(s);
        let (enc_stat, enc_heal, enc_setup) = if act_alive && act_rev && enc_t > 0 {
            let esl = state.encore_slot(s).min(3);
            let mid = info.mon(s, act).moves[esl];
            if mid != MOVE_NONE {
                let md = &MOVE_TABLE[mid as usize];
                (
                    if md.category == 0 { 1.0f32 } else { 0.0 },
                    if matches!(
                        md.effect,
                        MoveEffect::HalfHeal
                            | MoveEffect::WeatherHeal
                            | MoveEffect::Rest
                            | MoveEffect::PainSplit
                    ) {
                        1.0f32
                    } else {
                        0.0
                    },
                    if matches!(
                        md.effect,
                        MoveEffect::Curse
                            | MoveEffect::BellyDrum
                            | MoveEffect::BoostSelf
                            | MoveEffect::Minimize
                    ) {
                        1.0f32
                    } else {
                        0.0
                    },
                )
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        let pt = state.perish_turns(s);
        let ptrap = if act_alive && pt > 0 && (state.has_vol(s, vol_flag::TRAPPED) || own_alive_cnt <= 1) {
            1.0f32
        } else {
            0.0
        };
        let bp_own = match (s, state.phase()) {
            (0, Phase::BatonPassP1) | (1, Phase::BatonPassP2) => 1.0f32,
            _ => 0.0,
        };
        let wakes_now = if act_alive && act_rev && act_dyn.status() == Status::Slp && act_dyn.sleep_turns() == 1 {
            1.0f32
        } else {
            0.0
        };

        let fld_arr: [f32; FIELD_FEATS] = [
            if act_alive { 1.0 } else { 0.0 },
            atk_b as f32,
            def_b as f32,
            spa_b as f32,
            spd_b as f32,
            spe_b as f32,
            sub_f as f32,
            is_cursed as f32,
            is_seeded as f32,
            conf_enc as f32,
            perish_u as f32,
            if state.has_spikes(s) { 1.0 } else { 0.0 },
            (state.reflect_turns(s).min(5) as f32) / 5.0,
            (state.lightscreen_turns(s).min(5) as f32) / 5.0,
            (state.safeguard_turns(s).min(5) as f32) / 5.0,
            (alive_mask[s].count_ones() as f32) / 3.0,
            team_hp_sum as f32,
            race_pov as f32,
            eot_pov as f32,
            fs_own as f32,
            eva_b,
            acc_b,
            is_trapped,
            toxic_u,
            // V4 (`24..28`): sustain margin, bench switch-in matchup, team healing PP, phase
            act_sustain_margin,
            best_bench_matchup_f,
            team_heal_pp_sum,
            is_endgame_1vn,
            // V6 (`28..44`): 3×3 wall/unwalled/sweeper, safe switch-in, Sleep Clause, Spikes×grounded
            best_unwalled as f32,
            max_wall_hard as f32,
            best_sweeper_min_beat as f32,
            team_mean_beat as f32,
            (safe_sw_cnt * 0.5).clamp(0.0, 1.0) as f32,
            (1.0 - min_sw_ratio.min(1.0)) as f32,
            opp_has_asleep as f32,
            team_has_hb as f32,
            if opp_has_asleep < 0.5 { team_has_slp as f32 } else { 0.0 },
            max_boom_vs_act as f32,
            spikes_x_opp_grounded as f32,
            team_rec_log as f32,
            team_pp_frac as f32,
            (state.turn() as f32 / 80.0).clamp(0.0, 1.5),
            act_walls_opp_act as f32,
            is_2v2_phase,
            // V9 (`44..69`): 24 G_STATE_BITS + `active_sleep_wakes_now`
            w_rain,
            w_sun,
            w_sand,
            w_turns,
            if act_alive { (state.confusion_turns(s).min(5) as f32) / 5.0 } else { 0.0 },
            if act_alive { (enc_t.min(6) as f32) / 6.0 } else { 0.0 },
            enc_stat,
            enc_heal,
            enc_setup,
            if act_alive && pt > 0 { (4u8.saturating_sub(pt.min(3)) as f32) / 3.0 } else { 0.0 },
            ptrap,
            if state.perish_caster(s) { 1.0 } else { 0.0 },
            if act_alive && state.has_vol(s, vol_flag::DESTINY_BOND) { 1.0 } else { 0.0 },
            if act_alive && state.must_recharge(s) { 1.0 } else { 0.0 },
            if act_alive && state.has_vol(s, vol_flag::ATTRACT) { 1.0 } else { 0.0 },
            if act_alive && (state.has_vol(s, vol_flag::NIGHTMARE) || state.has_vol(s, vol_flag::MIRACLE_NIGHTMARE)) { 1.0 } else { 0.0 },
            if act_alive && state.has_vol(s, vol_flag::FOCUS_ENERGY) { 1.0 } else { 0.0 },
            if act_alive && state.has_vol(s, vol_flag::DEFENSE_CURL) { 1.0 } else { 0.0 },
            if act_alive && state.has_vol(s, vol_flag::MINIMIZE) { 1.0 } else { 0.0 },
            if act_alive && state.has_foresight(s) { 1.0 } else { 0.0 },
            if state.has_mist(s) { 1.0 } else { 0.0 },
            if act_alive { (state.stall_counter(s).min(3) as f32) / 3.0 } else { 0.0 },
            if act_alive && state.rollout_cnt(s) > 0 { 1.0 } else { 0.0 },
            bp_own,
            wakes_now,
        ];
        out.field[s] = fld_arr;
    }

    out.alive_mask = alive_mask;
    out.rev_mask = revealed_mask;
    out.active_idx = active_idx;
    out.s0_logit = s0_logit;
    if let Some(sh) = shared_out {
        sh.static_valid = static_valid;
        sh.eff_spe = eff_spe;
        sh.spe_is_base = spe_is_base;
        sh.mon_hp_f = mon_hp_f;
        sh.mon_item_id = mon_item_id;
        sh.mon_item_unchanged = mon_item_unchanged;
        sh.mon_has_lefties = mon_has_lefties;
        sh.mon_pp_full_nz = mon_pp_full;
        sh.mon_pp_exact_max = mon_pp_exact_max;
        sh.mon_has_half_heal = mon_has_half_heal;
        sh.mon_has_rest = mon_has_rest;
    }
    static_valid
}

/// Extract canonical `0-ULP` features without a precomputed world LUT.
#[inline]
/// Extract canonical `VnetFeatures` using the A1 physics base (`16×16` cached Schur-Bellman +
/// `perish_trap_margin` + `relay.rs` Baton Pass lift).
#[inline]
pub fn extract_vnet_features_a1(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
) -> VnetFeatures {
    let mut out = VnetFeatures::ZERO;
    let phys = eval_physics_a1_for_vnet_with_lut(state, info, revealed_mask, None);
    let _ = extract_vnet_features_into_shared(
        state,
        info,
        revealed_mask,
        None,
        false,
        Some(phys),
        &mut out,
        None,
    );
    out
}

pub fn extract_vnet_features(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
) -> VnetFeatures {
    extract_vnet_features_with_lut(state, info, revealed_mask, None)
}

// =========================================================================
// L1d Siamese Per-Mon DeepSets Weights & Fast Inference
// =========================================================================

/// Exact-precision (`< 3e-7` rel err) branchless range-reduced degree-5 minimax `expf`,
/// eliminating scalar `libm::expf` call overhead in hot L1d leaf evaluation.
#[inline(always)]
pub(crate) fn fast_exp_f32(x: f32) -> f32 {
    let xc = x.clamp(-87.3, 88.7);
    let n = (xc * std::f32::consts::LOG2_E).round();
    let r = xc - n * std::f32::consts::LN_2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let pow2 = f32::from_bits(((n as i32 + 127) as u32) << 23);
    p * pow2
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[allow(dead_code)]
#[inline(always)]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + fast_exp_f32(-x))
}

/// 4-lane auto-vectorizable (`fmla.4s` / AVX) dot product with exact sign-preservation:
/// `dot_f32(w, -x) == -dot_f32(w, x)` bit-for-bit in IEEE-754!
#[cfg(any(test, not(target_arch = "aarch64")))]
#[allow(dead_code)]
#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = [0.0f32; 4];
    let mut s1 = [0.0f32; 4];
    let mut a_it = a.chunks_exact(8);
    let mut b_it = b.chunks_exact(8);
    for (ac, bc) in (&mut a_it).zip(&mut b_it) {
        for k in 0..4 {
            s0[k] += ac[k] * bc[k];
            s1[k] += ac[k + 4] * bc[k + 4];
        }
    }
    let ar = a_it.remainder();
    let br = b_it.remainder();
    let mut a4 = ar.chunks_exact(4);
    let mut b4 = br.chunks_exact(4);
    for (ac, bc) in (&mut a4).zip(&mut b4) {
        for k in 0..4 {
            s0[k] += ac[k] * bc[k];
        }
    }
    let mut rem = 0.0f32;
    for (&x, &y) in a4.remainder().iter().zip(b4.remainder().iter()) {
        rem += x * y;
    }
    let t0 = (s0[0] + s1[0]) + (s0[1] + s1[1]);
    let t1 = (s0[2] + s1[2]) + (s0[3] + s1[3]);
    (t0 + t1) + rem
}

/// Loaded L1d Siamese Per-Mon DeepSets weights (`G2CV0001` / `G2CV0002`),
/// pre-packed in column-major 4-lane-padded layout for zero-overhead NEON/SIMD inference.
#[derive(Clone, Debug)]
pub struct VnetWeights {
    pub d_mon: usize,
    pub h1: usize,
    pub h2: usize,
    pub mon_f: usize,
    pub fld_f: usize,
    pub base_scale: f32,
    pub res_max: f32,
    pub use_a1_base: bool,
    pub w_mon: Vec<f32>,    // [d_mon * mon_f]
    pub b_mon: Vec<f32>,    // [d_mon]
    pub u_emb: Vec<f32>,    // [d_mon] (learned unrevealed-bench token)
    pub w1_plus: Vec<f32>,  // [h1 * side_dim], 0.5 * (w1_self + w1_opp)
    pub w1_minus: Vec<f32>, // [h1 * side_dim], 0.5 * (w1_self - w1_opp)
    pub b1: Vec<f32>,       // [h1]
    pub w2: Vec<f32>,       // [h2 * h1]
    pub b2: Vec<f32>,       // [h2]
    pub w_out: Vec<f32>,    // [h2]
    pub w_lin: Vec<f32>,    // [side_dim] (optional 0-ULP antisymmetric linear skip, `G2CV0002`)
    // Pre-transposed 4-lane-padded column-major slabs (`[in_dim, out_pad]`) for SIMD + zero-skip:
    packed_dims: [usize; 5],
    d_mon_pad: usize,
    h1_pad: usize,
    h2_pad: usize,
    weights_tag: u64,
    w_mon_t: Vec<f32>,         // [mon_f * d_mon_pad]
    w_mon_reord_t: Vec<f32>,   // [MON_FEATS * d_mon] in static, status, dynamic order
    b_mon_pad: Vec<f32>,       // [d_mon_pad]
    w1_plus_t: Vec<f32>,       // [side_dim * h1_pad]
    w1_minus_t: Vec<f32>,      // [side_dim * h1_pad]
    w1_plus_bench1_t: Vec<f32>,  // [d_mon * h1_pad], w1_plus_t[d_mon..2*d_mon] + w1_plus_t[2*d_mon..3*d_mon]
    w1_minus_bench1_t: Vec<f32>, // [d_mon * h1_pad], w1_minus_t[d_mon..2*d_mon] + w1_minus_t[2*d_mon..3*d_mon]
    b1_pad: Vec<f32>,          // [h1_pad]
    w2_t: Vec<f32>,            // [h1 * h2_pad]
    b2_pad: Vec<f32>,          // [h2_pad]
    // FP16 (`binary16`) packed slabs for `2×` wider ARMv8.2-A NEON GEMV (`~28 KB` v6 / `~14.5 KB` v7!):
    w_mon_reord_h: Vec<u16>,     // [56 * 32] (64 B / row, v6 d_mon=28)
    b_mon_h: Vec<u16>,           // [32]
    w1_plus_h: Vec<u16>,         // [128 * 48] (96 B / row)
    w1_minus_h: Vec<u16>,        // [128 * 48] (96 B / row)
    w1_plus_bench1_h: Vec<u16>,  // [28 * 48]
    w1_minus_bench1_h: Vec<u16>, // [28 * 48]
    b1_h: Vec<u16>,              // [48]
    w2_h: Vec<u16>,              // [48 * 24] (48 B / row)
    b2_h: Vec<u16>,              // [24]
    // Packed FP16 slabs for the 16/32/16 kernel.
    w_mon_reord_h16: Vec<u16>,     // [56 * 16] (32 B / row)
    b_mon_h16: Vec<u16>,           // [16]
    w1_plus_h32: Vec<u16>,         // [92 * 32] (64 B / row)
    w1_minus_h32: Vec<u16>,        // [92 * 32] (64 B / row)
    w1_plus_bench1_h32: Vec<u16>,  // [16 * 32]
    w1_minus_bench1_h32: Vec<u16>, // [16 * 32]
    b1_h32: Vec<u16>,              // [32]
    w2_h16: Vec<u16>,              // [32 * 16] (32 B / row)
    b2_h16: Vec<u16>,              // [16]
    pub v10: Option<Box<crate::leaf_v10::V10Weights>>,
}

impl VnetWeights {
    #[inline]
    pub fn side_dim(&self) -> usize {
        if let Some(ref v10) = self.v10 {
            return v10.side_dim;
        }
        3 * self.d_mon + self.fld_f
    }

    pub fn param_count(&self) -> usize {
        if let Some(ref v10) = self.v10 {
            return v10.param_count();
        }
        self.w_mon.len()
            + self.b_mon.len()
            + self.u_emb.len()
            + self.w1_plus.len() * 2
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.w_out.len()
            + self.w_lin.len()
            + 2
    }

    // The generic SIMD and scalar kernels use fixed-size stack buffers.
    fn validate_dims(
        d_mon: usize,
        h1: usize,
        h2: usize,
        mon_f: usize,
        fld_f: usize,
    ) -> Result<(), String> {
        if mon_f != MON_FEATS
            && mon_f != LEGACY_MON_FEATS_V6
            && mon_f != LEGACY_MON_FEATS_V4
            && mon_f != LEGACY_MON_FEATS_V1
        {
            return Err(format!("unsupported VnetWeights mon_f={mon_f}"));
        }
        if fld_f != FIELD_FEATS
            && fld_f != LEGACY_FIELD_FEATS_V6
            && fld_f != LEGACY_FIELD_FEATS_V4
            && fld_f != LEGACY_FIELD_FEATS_V2
            && fld_f != LEGACY_FIELD_FEATS_V1
        {
            return Err(format!("unsupported VnetWeights fld_f={fld_f}"));
        }
        if !(1..=64).contains(&d_mon)
            || !(1..=128).contains(&h1)
            || !(1..=64).contains(&h2)
            || 3 * d_mon + fld_f > 256
        {
            return Err(format!("unsupported VnetWeights dimensions ({d_mon}, {h1}, {h2}, {fld_f})"));
        }
        Ok(())
    }

    pub fn from_raw(
        d_mon: usize,
        h1: usize,
        h2: usize,
        base_scale: f32,
        res_max: f32,
        w_mon: Vec<f32>,
        b_mon: Vec<f32>,
        u_emb: Vec<f32>,
        w1_self: &[f32],
        w1_opp: &[f32],
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w_out: Vec<f32>,
    ) -> Result<Self, String> {
        Self::from_raw_with_dims(
            d_mon,
            h1,
            h2,
            MON_FEATS,
            FIELD_FEATS,
            base_scale,
            res_max,
            w_mon,
            b_mon,
            u_emb,
            w1_self,
            w1_opp,
            b1,
            w2,
            b2,
            w_out,
            Vec::new(),
        )
    }

    pub fn from_raw_with_dims(
        d_mon: usize,
        h1: usize,
        h2: usize,
        mon_f: usize,
        fld_f: usize,
        base_scale: f32,
        res_max: f32,
        w_mon: Vec<f32>,
        b_mon: Vec<f32>,
        u_emb: Vec<f32>,
        w1_self: &[f32],
        w1_opp: &[f32],
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w_out: Vec<f32>,
        w_lin: Vec<f32>,
    ) -> Result<Self, String> {
        Self::validate_dims(d_mon, h1, h2, mon_f, fld_f)?;
        let side_dim = 3 * d_mon + fld_f;
        if w_mon.len() != d_mon * mon_f
            || b_mon.len() != d_mon
            || u_emb.len() != d_mon
            || w1_self.len() != h1 * side_dim
            || w1_opp.len() != h1 * side_dim
            || b1.len() != h1
            || w2.len() != h2 * h1
            || b2.len() != h2
            || w_out.len() != h2
            || (!w_lin.is_empty() && w_lin.len() != side_dim)
        {
            return Err("VnetWeights shape mismatch".to_string());
        }
        let mut w1_plus = vec![0.0f32; h1 * side_dim];
        let mut w1_minus = vec![0.0f32; h1 * side_dim];
        for i in 0..(h1 * side_dim) {
            w1_plus[i] = 0.5 * (w1_self[i] + w1_opp[i]);
            w1_minus[i] = 0.5 * (w1_self[i] - w1_opp[i]);
        }
        let pad4 = |n: usize| (n + 3) & !3;
        let d_mon_pad = pad4(d_mon);
        let h1_pad = pad4(h1);
        let h2_pad = pad4(h2);
        let mut w_mon_t = vec![0.0f32; mon_f * d_mon_pad];
        for d in 0..d_mon {
            for k in 0..mon_f {
                w_mon_t[k * d_mon_pad + d] = w_mon[d * mon_f + k];
            }
        }
        let mut w_mon_reord_t = Vec::new();
        if (d_mon == 28 || d_mon == 16) && mon_f == MON_FEATS {
            w_mon_reord_t = vec![0.0f32; MON_FEATS * d_mon];
            let mut dst_row = 0usize;
            for &k in &MON_STATIC_IDX {
                w_mon_reord_t[dst_row * d_mon..(dst_row + 1) * d_mon]
                    .copy_from_slice(&w_mon_t[k * d_mon..(k + 1) * d_mon]);
                dst_row += 1;
            }
            for &k in &MON_STATUS_IDX {
                w_mon_reord_t[dst_row * d_mon..(dst_row + 1) * d_mon]
                    .copy_from_slice(&w_mon_t[k * d_mon..(k + 1) * d_mon]);
                dst_row += 1;
            }
            for &k in &MON_DYN_IDX {
                w_mon_reord_t[dst_row * d_mon..(dst_row + 1) * d_mon]
                    .copy_from_slice(&w_mon_t[k * d_mon..(k + 1) * d_mon]);
                dst_row += 1;
            }
        }
        let mut b_mon_pad = vec![0.0f32; d_mon_pad];
        b_mon_pad[..d_mon].copy_from_slice(&b_mon);

        let mut w1_plus_t = vec![0.0f32; side_dim * h1_pad];
        let mut w1_minus_t = vec![0.0f32; side_dim * h1_pad];
        for r in 0..h1 {
            for k in 0..side_dim {
                w1_plus_t[k * h1_pad + r] = w1_plus[r * side_dim + k];
                w1_minus_t[k * h1_pad + r] = w1_minus[r * side_dim + k];
            }
        }
        // Fused `e_sum + e_max` weight rows when `n_b0 <= 1 && n_b1 <= 1` (`2v2` & `2v1`!)
        let mut w1_plus_bench1_t = vec![0.0f32; d_mon * h1_pad];
        let mut w1_minus_bench1_t = vec![0.0f32; d_mon * h1_pad];
        for k in 0..d_mon {
            for r in 0..h1_pad {
                w1_plus_bench1_t[k * h1_pad + r] =
                    w1_plus_t[(d_mon + k) * h1_pad + r] + w1_plus_t[(2 * d_mon + k) * h1_pad + r];
                w1_minus_bench1_t[k * h1_pad + r] =
                    w1_minus_t[(d_mon + k) * h1_pad + r] + w1_minus_t[(2 * d_mon + k) * h1_pad + r];
            }
        }
        let mut b1_pad = vec![0.0f32; h1_pad];
        b1_pad[..h1].copy_from_slice(&b1);

        let mut w2_t = vec![0.0f32; h1 * h2_pad];
        for r in 0..h2 {
            for k in 0..h1 {
                w2_t[k * h2_pad + r] = w2[r * h1 + k];
            }
        }
        let mut b2_pad = vec![0.0f32; h2_pad];
        b2_pad[..h2].copy_from_slice(&b2);

        // Pre-pack FP16 slabs for `(28, 48, 24, 56, 44)` architecture (fits in ~28 KB L1d!)
        let mut w_mon_reord_h = Vec::new();
        let mut b_mon_h = Vec::new();
        let mut w1_plus_h = Vec::new();
        let mut w1_minus_h = Vec::new();
        let mut w1_plus_bench1_h = Vec::new();
        let mut w1_minus_bench1_h = Vec::new();
        let mut b1_h = Vec::new();
        let mut w2_h = Vec::new();
        let mut b2_h = Vec::new();
        let mut w_mon_reord_h16 = Vec::new();
        let mut b_mon_h16 = Vec::new();
        let mut w1_plus_h32 = Vec::new();
        let mut w1_minus_h32 = Vec::new();
        let mut w1_plus_bench1_h32 = Vec::new();
        let mut w1_minus_bench1_h32 = Vec::new();
        let mut b1_h32 = Vec::new();
        let mut w2_h16 = Vec::new();
        let mut b2_h16 = Vec::new();
        if d_mon == 28 && h1 == 48 && h2 == 24 && mon_f == MON_FEATS && fld_f == FIELD_FEATS {
            w_mon_reord_h = vec![0u16; MON_FEATS * 32];
            for row in 0..MON_FEATS {
                for d in 0..28 {
                    w_mon_reord_h[row * 32 + d] = f32_to_f16_bits(w_mon_reord_t[row * 28 + d]);
                }
            }
            b_mon_h = vec![0u16; 32];
            for d in 0..28 {
                b_mon_h[d] = f32_to_f16_bits(b_mon[d]);
            }
            // Pad `side_dim` (`153`) to 4-row multiple (`156`) with zero rows so 4-wide FP16 NEON
            // field loops stay branchless & aligned with zero tail code (`0-ULP` exact!).
            let side_dim_pad = (side_dim + 3) & !3;
            w1_plus_h = vec![0u16; side_dim_pad * h1];
            w1_minus_h = vec![0u16; side_dim_pad * h1];
            for i in 0..(side_dim * h1) {
                w1_plus_h[i] = f32_to_f16_bits(w1_plus_t[i]);
                w1_minus_h[i] = f32_to_f16_bits(w1_minus_t[i]);
            }
            w1_plus_bench1_h = w1_plus_bench1_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w1_minus_bench1_h = w1_minus_bench1_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            b1_h = b1_pad.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w2_h = w2_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            b2_h = b2_pad.iter().map(|&v| f32_to_f16_bits(v)).collect();
        } else if d_mon == 16 && h1 == 32 && h2 == 16 && mon_f == MON_FEATS && fld_f == FIELD_FEATS {
            w_mon_reord_h16 = w_mon_reord_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            b_mon_h16 = b_mon.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w1_plus_h32 = w1_plus_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w1_minus_h32 = w1_minus_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w1_plus_bench1_h32 = w1_plus_bench1_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w1_minus_bench1_h32 = w1_minus_bench1_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            b1_h32 = b1_pad.iter().map(|&v| f32_to_f16_bits(v)).collect();
            w2_h16 = w2_t.iter().map(|&v| f32_to_f16_bits(v)).collect();
            b2_h16 = b2_pad.iter().map(|&v| f32_to_f16_bits(v)).collect();
        }

        let mut tag: u64 = 0xCBF2_9CE4_8422_2325;
        let mut mix = |v: u64| {
            tag ^= v;
            tag = tag.wrapping_mul(0x100_0000_01B3);
        };
        mix(d_mon as u64);
        mix(h1 as u64);
        mix(h2 as u64);
        mix(mon_f as u64);
        mix(fld_f as u64);
        // A change to any encoder coefficient can invalidate a bound LUT.
        for &v in w_mon.iter().chain(&b_mon) {
            mix(v.to_bits() as u64);
        }
        if tag == 0 {
            tag = 1;
        }

        Ok(Self {
            d_mon,
            h1,
            h2,
            mon_f,
            fld_f,
            base_scale,
            res_max,
            use_a1_base: false,
            w_mon,
            b_mon,
            u_emb,
            w1_plus,
            w1_minus,
            b1,
            w2,
            b2,
            w_out,
            w_lin,
            packed_dims: [d_mon, h1, h2, mon_f, fld_f],
            d_mon_pad,
            h1_pad,
            h2_pad,
            weights_tag: tag,
            w_mon_t,
            w_mon_reord_t,
            b_mon_pad,
            w1_plus_t,
            w1_minus_t,
            w1_plus_bench1_t,
            w1_minus_bench1_t,
            b1_pad,
            w2_t,
            b2_pad,
            w_mon_reord_h,
            b_mon_h,
            w1_plus_h,
            w1_minus_h,
            w1_plus_bench1_h,
            w1_minus_bench1_h,
            b1_h,
            w2_h,
            b2_h,
            w_mon_reord_h16,
            b_mon_h16,
            w1_plus_h32,
            w1_minus_h32,
            w1_plus_bench1_h32,
            w1_minus_bench1_h32,
            b1_h32,
            w2_h16,
            b2_h16,
            v10: None,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 8
            && (&bytes[0..8] == &crate::leaf_v10::WEIGHT_MAGIC_G2C_V3
                || &bytes[0..8] == &crate::leaf_v10::WEIGHT_MAGIC_G2C_V3_F16)
        {
            let v10 = crate::leaf_v10::V10Weights::from_bytes(bytes)?;
            return Ok(Self {
                d_mon: v10.d_mon,
                h1: v10.h1,
                h2: v10.h2,
                mon_f: v10.mon_f,
                fld_f: v10.fld_f,
                base_scale: v10.base_scale,
                res_max: v10.res_max,
                use_a1_base: false,
                w_mon: Vec::new(),
                b_mon: Vec::new(),
                u_emb: Vec::new(),
                w1_plus: Vec::new(),
                w1_minus: Vec::new(),
                b1: Vec::new(),
                w2: Vec::new(),
                b2: Vec::new(),
                w_out: Vec::new(),
                w_lin: Vec::new(),
                packed_dims: [v10.d_mon, v10.h1, v10.h2, v10.mon_f, v10.fld_f],
                d_mon_pad: v10.d_mon_pad,
                h1_pad: v10.h1_pad,
                h2_pad: v10.h2_pad,
                weights_tag: v10.weights_tag,
                w_mon_t: Vec::new(),
                w_mon_reord_t: Vec::new(),
                b_mon_pad: Vec::new(),
                w1_plus_t: Vec::new(),
                w1_minus_t: Vec::new(),
                w1_plus_bench1_t: Vec::new(),
                w1_minus_bench1_t: Vec::new(),
                b1_pad: Vec::new(),
                w2_t: Vec::new(),
                b2_pad: Vec::new(),
                w_mon_reord_h: Vec::new(),
                b_mon_h: Vec::new(),
                w1_plus_h: Vec::new(),
                w1_minus_h: Vec::new(),
                w1_plus_bench1_h: Vec::new(),
                w1_minus_bench1_h: Vec::new(),
                b1_h: Vec::new(),
                w2_h: Vec::new(),
                b2_h: Vec::new(),
                w_mon_reord_h16: Vec::new(),
                b_mon_h16: Vec::new(),
                w1_plus_h32: Vec::new(),
                w1_minus_h32: Vec::new(),
                w1_plus_bench1_h32: Vec::new(),
                w1_minus_bench1_h32: Vec::new(),
                b1_h32: Vec::new(),
                w2_h16: Vec::new(),
                b2_h16: Vec::new(),
                v10: Some(Box::new(v10)),
            });
        }
        if bytes.len() < 36 {
            return Err("VnetWeights buffer too short".to_string());
        }
        let magic = &bytes[0..8];
        let (has_w_lin, is_f16, use_a1_base) = if magic == &WEIGHT_MAGIC_G2C {
            (false, false, false)
        } else if magic == &WEIGHT_MAGIC_G2C_V2 {
            (true, false, false)
        } else if magic == &WEIGHT_MAGIC_G2C_V2_F16 {
            (true, true, false)
        } else if magic == &WEIGHT_MAGIC_G2C_V4 {
            (true, false, true)
        } else if magic == &WEIGHT_MAGIC_G2C_V4_F16 {
            (true, true, true)
        } else {
            return Err("invalid VnetWeights magic".to_string());
        };
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let read_f32 = |off: usize| -> f32 {
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let d_mon = read_u32(8) as usize;
        let h1 = read_u32(12) as usize;
        let h2 = read_u32(16) as usize;
        let mon_f = read_u32(20) as usize;
        let fld_f = read_u32(24) as usize;
        Self::validate_dims(d_mon, h1, h2, mon_f, fld_f)?;
        let base_scale = read_f32(28);
        let res_max = read_f32(32);
        let side_dim = 3 * d_mon + fld_f;

        let mut off = 36usize;
        let elem_sz = if is_f16 { 2usize } else { 4usize };
        let mut take_vec = |n: usize| -> Result<Vec<f32>, String> {
            let need = n * elem_sz;
            if off + need > bytes.len() {
                return Err("VnetWeights truncated payload".to_string());
            }
            let mut v = Vec::with_capacity(n);
            if is_f16 {
                for _ in 0..n {
                    let h = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    v.push(crate::leaf_v10::f16_bits_to_f32(h));
                    off += 2;
                }
            } else {
                for _ in 0..n {
                    v.push(read_f32(off));
                    off += 4;
                }
            }
            Ok(v)
        };

        let w_mon = take_vec(d_mon * mon_f)?;
        let b_mon = take_vec(d_mon)?;
        let u_emb = take_vec(d_mon)?;
        let w1_self = take_vec(h1 * side_dim)?;
        let w1_opp = take_vec(h1 * side_dim)?;
        let b1 = take_vec(h1)?;
        let w2 = take_vec(h2 * h1)?;
        let b2 = take_vec(h2)?;
        let w_out = take_vec(h2)?;
        let w_lin = if has_w_lin {
            take_vec(side_dim)?
        } else {
            Vec::new()
        };

        let mut w = Self::from_raw_with_dims(
            d_mon,
            h1,
            h2,
            mon_f,
            fld_f,
            base_scale,
            res_max,
            w_mon,
            b_mon,
            u_emb,
            &w1_self,
            &w1_opp,
            b1,
            w2,
            b2,
            w_out,
            w_lin,
        )?;
        w.use_a1_base = use_a1_base;
        Ok(w)
    }

    /// Convert a `G2CV0002` or `G2CV0004` (FP32) blob into compact `G2CH0002`/`G2CH0004` (FP16, 2× smaller).
    pub fn pack_v9_f16(bytes: &[u8]) -> Result<Vec<u8>, String> {
        if bytes.len() < 36 || (bytes.len() - 36) % 4 != 0 {
            return Err("invalid V9 FP32 buffer length".to_string());
        }
        let out_magic = if &bytes[0..8] == &WEIGHT_MAGIC_G2C_V2 {
            WEIGHT_MAGIC_G2C_V2_F16
        } else if &bytes[0..8] == &WEIGHT_MAGIC_G2C_V4 {
            WEIGHT_MAGIC_G2C_V4_F16
        } else {
            return Err("pack_v9_f16 requires G2CV0002 or G2CV0004".to_string());
        };
        let n_f32 = (bytes.len() - 36) / 4;
        let mut out = Vec::with_capacity(36 + n_f32 * 2);
        out.extend_from_slice(&out_magic);
        out.extend_from_slice(&bytes[8..36]);
        for i in 0..n_f32 {
            let off = 36 + i * 4;
            let f = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
        }
        Ok(out)
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Evaluate exact `0-ULP` antisymmetric P1-POV probability from extracted features.
    pub fn eval_features(&self, f: &VnetFeatures) -> f64 {
        self.eval_features_with_static(f, None, None, None)
    }

    #[inline]
    fn eval_features_with_static(
        &self,
        f: &VnetFeatures,
        mon_static: Option<(&[[[f32; 28]; 3]; 2], [[bool; 3]; 2])>,
        mon_static_h: Option<(&[[[u16; 32]; 3]; 2], [[bool; 3]; 2])>,
        mon_static_h16: Option<(&[[[u16; 16]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        // Public model fields can change after packing. Guard the strides
        // and the two unpadded vectors read unchecked in the SIMD kernels.
        assert_eq!(self.packed_dims, [self.d_mon, self.h1, self.h2, self.mon_f, self.fld_f]);
        assert_eq!(self.w_out.len(), self.h2);
        assert!(self.w_lin.is_empty() || self.w_lin.len() == self.side_dim());
        #[cfg(target_arch = "aarch64")]
        {
            // Only the matching specialized shape has a packed FP16 slab.
            let fp16 = cfg!(target_feature = "fp16")
                || std::arch::is_aarch64_feature_detected!("fp16");
            if fp16 && !self.w_mon_reord_h16.is_empty() {
                return unsafe { self.eval_features_neon_fp16_16_32_16(f, mon_static_h16) };
            }
            if !self.w_mon_reord_h.is_empty() {
                if fp16 {
                    return unsafe { self.eval_features_neon_fp16_28_48_24(f, mon_static_h) };
                }
                return unsafe { self.eval_features_neon_28_48_24(f, mon_static) };
            }
            return unsafe { self.eval_features_neon(f) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            let _ = (mon_static_h, mon_static_h16);
            return self.eval_features_x86(f, mon_static);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let _ = (mon_static_h, mon_static_h16);
            return unsafe { self.eval_features_wasm_simd128(f, mon_static) };
        }
        #[cfg(all(
            not(target_arch = "aarch64"),
            not(target_arch = "x86_64"),
            not(all(target_arch = "wasm32", target_feature = "simd128"))
        ))]
        {
            let _ = (mon_static, mon_static_h, mon_static_h16);
            self.eval_features_scalar(f)
        }
    }

    /// Next-Gen Fast ARMv8.2-A FP16 (`fmla.8h`, 2x-unrolled) kernel for `(16, 32, 16, 56, 44)`
    /// (`~14.5 KB` L1d footprint, `0-ULP` antisymmetric / bench-perm / unrev / LUT parity!).
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "fp16")]
    #[inline]
    unsafe fn eval_features_neon_fp16_16_32_16(
        &self,
        f: &VnetFeatures,
        mon_static_h16: Option<(&[[[u16; 16]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        use core::arch::aarch64::*;

        const D_MON: usize = 16;
        const H1: usize = 32;
        const H2: usize = 16;
        const SIDE_DIM: usize = 3 * D_MON + FIELD_FEATS; // 117
        const SIDE_DIM_PAD: usize = (SIDE_DIM + 3) & !3; // 120

        let mut side_x = [[0.0f32; SIDE_DIM_PAD]; 2];
        let wp_h = self.w_mon_reord_h16.as_ptr();
        let mut n_b_side = [0usize; 2];

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; D_MON];
            let mut e_sum = [0.0f32; D_MON];
            let mut e_max = [0.0f32; D_MON];
            let mut b_enc = [[0.0f32; D_MON]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let mut enc = [0.0f32; D_MON];
                if (f.rev_mask[s] & (1u8 << sl)) == 0 {
                    enc.copy_from_slice(&self.u_emb[..D_MON]);
                } else {
                    let xp = f.mon[s][sl].as_ptr();
                    let mut acc_tmp = [0u16; 16];
                    let acc_ptr = if let Some((acc_lut, _)) =
                        mon_static_h16.filter(|(_, valid)| valid[s][sl])
                    {
                        acc_lut[s][sl].as_ptr()
                    } else {
                        acc_tmp.copy_from_slice(&self.b_mon_h16[..16]);
                        for idx in 0..MON_STATIC_IDX.len() {
                            let xk = *xp.add(*MON_STATIC_IDX.get_unchecked(idx));
                            if xk == 0.0 {
                                continue;
                            }
                            fp16_mon16_accum_1(acc_tmp.as_mut_ptr(), wp_h.add(idx * 16), xk);
                        }
                        acc_tmp.as_ptr()
                    };

                    let mut pre_f32 = [0.0f32; D_MON];
                    fp16_mon16_finish_dyn(acc_ptr, xp, wp_h, pre_f32.as_mut_ptr());
                    let pp = pre_f32.as_ptr();
                    let ep = enc.as_mut_ptr();
                    for c in 0..4 {
                        vst1q_f32(ep.add(c * 4), silu_f32x4(vld1q_f32(pp.add(c * 4))));
                    }
                }
                if sl == act {
                    e_act = enc;
                } else {
                    b_enc[n_b] = enc;
                    n_b += 1;
                }
            }
            n_b_side[s] = n_b;

            if n_b == 1 {
                e_sum = b_enc[0];
                e_max = b_enc[0];
            } else if n_b == 2 {
                let b0p = b_enc[0].as_ptr();
                let b1p = b_enc[1].as_ptr();
                let sp = e_sum.as_mut_ptr();
                let mp = e_max.as_mut_ptr();
                for c in 0..4 {
                    let v0 = vld1q_f32(b0p.add(c * 4));
                    let v1 = vld1q_f32(b1p.add(c * 4));
                    vst1q_f32(sp.add(c * 4), vaddq_f32(v0, v1));
                    vst1q_f32(mp.add(c * 4), vmaxq_f32(v0, v1));
                }
            }

            let dst = &mut side_x[s];
            dst[0..D_MON].copy_from_slice(&e_act);
            dst[D_MON..2 * D_MON].copy_from_slice(&e_sum);
            dst[2 * D_MON..3 * D_MON].copy_from_slice(&e_max);
            dst[3 * D_MON..SIDE_DIM].copy_from_slice(&f.field[s][..FIELD_FEATS]);
        }

        let max_nb = n_b_side[0].max(n_b_side[1]);
        let mut xs_buf = [0.0f32; SIDE_DIM_PAD];
        let mut xd_buf = [0.0f32; SIDE_DIM_PAD];
        let has_lin = !self.w_lin.is_empty();
        let mut lin0 = 0.0f64;
        let mut lin1 = 0.0f64;
        let mut lin2 = 0.0f64;
        let mut lin3 = 0.0f64;
        let s0p = side_x[0].as_ptr();
        let s1p = side_x[1].as_ptr();
        let xsp = xs_buf.as_mut_ptr();
        let xdp = xd_buf.as_mut_ptr();
        if has_lin {
            let wlp = self.w_lin.as_ptr();
            for c in 0..(SIDE_DIM / 4) {
                let k = c * 4;
                let v0 = vld1q_f32(s0p.add(k));
                let v1 = vld1q_f32(s1p.add(k));
                let vs = vaddq_f32(v0, v1);
                let vd = vsubq_f32(v0, v1);
                vst1q_f32(xsp.add(k), vs);
                vst1q_f32(xdp.add(k), vd);
                lin0 += (*wlp.add(k) as f64) * (*xdp.add(k) as f64);
                lin1 += (*wlp.add(k + 1) as f64) * (*xdp.add(k + 1) as f64);
                lin2 += (*wlp.add(k + 2) as f64) * (*xdp.add(k + 2) as f64);
                lin3 += (*wlp.add(k + 3) as f64) * (*xdp.add(k + 3) as f64);
            }
            for k in ((SIDE_DIM / 4) * 4)..SIDE_DIM {
                let s0 = *s0p.add(k);
                let s1 = *s1p.add(k);
                let d = s0 - s1;
                *xsp.add(k) = s0 + s1;
                *xdp.add(k) = d;
                lin0 += (*wlp.add(k) as f64) * (d as f64);
            }
        } else {
            for c in 0..(SIDE_DIM_PAD / 4) {
                let k = c * 4;
                let v0 = vld1q_f32(s0p.add(k));
                let v1 = vld1q_f32(s1p.add(k));
                vst1q_f32(xsp.add(k), vaddq_f32(v0, v1));
                vst1q_f32(xdp.add(k), vsubq_f32(v0, v1));
            }
        }
        let lin_acc = (lin0 + lin1) + (lin2 + lin3);

        let mut a_f32 = [0.0f32; H1];
        let mut d_f32 = [0.0f32; H1];
        fp16_layer1_32_pass(
            Some(self.b1_h32.as_ptr()),
            xs_buf.as_ptr(),
            self.w1_plus_h32.as_ptr(),
            self.w1_plus_bench1_h32.as_ptr(),
            max_nb,
            a_f32.as_mut_ptr(),
        );
        fp16_layer1_32_pass(
            None,
            xd_buf.as_ptr(),
            self.w1_minus_h32.as_ptr(),
            self.w1_minus_bench1_h32.as_ptr(),
            max_nb,
            d_f32.as_mut_ptr(),
        );

        let mut h01 = [0.0f32; H1];
        let mut h10 = [0.0f32; H1];
        let ap = a_f32.as_ptr();
        let dp = d_f32.as_ptr();
        let h01p = h01.as_mut_ptr();
        let h10p = h10.as_mut_ptr();
        for c in 0..8 {
            let va = vld1q_f32(ap.add(c * 4));
            let vd = vld1q_f32(dp.add(c * 4));
            vst1q_f32(h01p.add(c * 4), silu_f32x4(vaddq_f32(va, vd)));
            vst1q_f32(h10p.add(c * 4), silu_f32x4(vsubq_f32(va, vd)));
        }

        let mut u0_pre = [0.0f32; H2];
        let mut u1_pre = [0.0f32; H2];
        fp16_layer2_32_16_pair(
            self.b2_h16.as_ptr(),
            h01.as_ptr(),
            h10.as_ptr(),
            self.w2_h16.as_ptr(),
            u0_pre.as_mut_ptr(),
            u1_pre.as_mut_ptr(),
        );

        let mut u0_buf = [0.0f32; H2];
        let mut u1_buf = [0.0f32; H2];
        let u0pp = u0_pre.as_ptr();
        let u1pp = u1_pre.as_ptr();
        let u0p = u0_buf.as_mut_ptr();
        let u1p = u1_buf.as_mut_ptr();
        for c in 0..4 {
            vst1q_f32(u0p.add(c * 4), silu_f32x4(vld1q_f32(u0pp.add(c * 4))));
            vst1q_f32(u1p.add(c * 4), silu_f32x4(vld1q_f32(u1pp.add(c * 4))));
        }

        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..H2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (*u0_buf.get_unchecked(r) as f64);
            out10 += wo * (*u1_buf.get_unchecked(r) as f64);
        }

        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    /// ARMv8.2-A FP16 (`fmla.8h`) GEMV + exact FP32 `SiLU` + exact FP64 antisymmetric head
    /// (`2×` wider SIMD, `~28 KB` L1d footprint, `0-ULP` antisymmetric / bench-perm / unrev / LUT parity!).
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "fp16")]
    #[inline]
    unsafe fn eval_features_neon_fp16_28_48_24(
        &self,
        f: &VnetFeatures,
        mon_static_h: Option<(&[[[u16; 32]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        use core::arch::aarch64::*;

        const D_MON: usize = 28;
        const H1: usize = 48;
        const H2: usize = 24;
        const SIDE_DIM: usize = 3 * D_MON + FIELD_FEATS; // 153
        const SIDE_DIM_PAD: usize = (SIDE_DIM + 3) & !3; // 156

        let mut side_x = [[0.0f32; SIDE_DIM_PAD]; 2];
        let wp_h = self.w_mon_reord_h.as_ptr();
        let mut n_b_side = [0usize; 2];

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; D_MON];
            let mut e_sum = [0.0f32; D_MON];
            let mut e_max = [0.0f32; D_MON];
            let mut b_enc = [[0.0f32; D_MON]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let mut enc = [0.0f32; D_MON];
                if (f.rev_mask[s] & (1u8 << sl)) == 0 {
                    enc.copy_from_slice(&self.u_emb[..D_MON]);
                } else {
                    let xp = f.mon[s][sl].as_ptr();
                    let mut acc_tmp = [0u16; 32];
                    let acc_ptr = if let Some((acc_lut, _)) =
                        mon_static_h.filter(|(_, valid)| valid[s][sl])
                    {
                        acc_lut[s][sl].as_ptr()
                    } else {
                        acc_tmp.copy_from_slice(&self.b_mon_h[..32]);
                        for idx in 0..MON_STATIC_IDX.len() {
                            let xk = *xp.add(*MON_STATIC_IDX.get_unchecked(idx));
                            if xk == 0.0 {
                                continue;
                            }
                            fp16_mon_accum_1(acc_tmp.as_mut_ptr(), wp_h.add(idx * 32), xk);
                        }
                        acc_tmp.as_ptr()
                    };

                    let mut pre_f32 = [0.0f32; D_MON];
                    fp16_mon_finish_dyn(acc_ptr, xp, wp_h, pre_f32.as_mut_ptr());
                    let pp = pre_f32.as_ptr();
                    let ep = enc.as_mut_ptr();
                    for c in 0..7 {
                        vst1q_f32(ep.add(c * 4), silu_f32x4(vld1q_f32(pp.add(c * 4))));
                    }
                }
                if sl == act {
                    e_act = enc;
                } else {
                    b_enc[n_b] = enc;
                    n_b += 1;
                }
            }
            n_b_side[s] = n_b;

            if n_b == 1 {
                e_sum = b_enc[0];
                e_max = b_enc[0];
            } else if n_b == 2 {
                let b0p = b_enc[0].as_ptr();
                let b1p = b_enc[1].as_ptr();
                let sp = e_sum.as_mut_ptr();
                let mp = e_max.as_mut_ptr();
                for c in 0..7 {
                    let v0 = vld1q_f32(b0p.add(c * 4));
                    let v1 = vld1q_f32(b1p.add(c * 4));
                    vst1q_f32(sp.add(c * 4), vaddq_f32(v0, v1));
                    vst1q_f32(mp.add(c * 4), vmaxq_f32(v0, v1));
                }
            }

            let dst = &mut side_x[s];
            dst[0..D_MON].copy_from_slice(&e_act);
            dst[D_MON..2 * D_MON].copy_from_slice(&e_sum);
            dst[2 * D_MON..3 * D_MON].copy_from_slice(&e_max);
            dst[3 * D_MON..SIDE_DIM].copy_from_slice(&f.field[s][..FIELD_FEATS]);
        }

        let max_nb = n_b_side[0].max(n_b_side[1]);
        let mut xs_buf = [0.0f32; SIDE_DIM_PAD];
        let mut xd_buf = [0.0f32; SIDE_DIM_PAD];
        let has_lin = !self.w_lin.is_empty();
        let mut lin0 = 0.0f64;
        let mut lin1 = 0.0f64;
        let mut lin2 = 0.0f64;
        let mut lin3 = 0.0f64;
        let s0p = side_x[0].as_ptr();
        let s1p = side_x[1].as_ptr();
        let xsp = xs_buf.as_mut_ptr();
        let xdp = xd_buf.as_mut_ptr();
        if has_lin {
            let wlp = self.w_lin.as_ptr();
            for c in 0..(SIDE_DIM / 4) {
                let k = c * 4;
                let v0 = vld1q_f32(s0p.add(k));
                let v1 = vld1q_f32(s1p.add(k));
                let vs = vaddq_f32(v0, v1);
                let vd = vsubq_f32(v0, v1);
                vst1q_f32(xsp.add(k), vs);
                vst1q_f32(xdp.add(k), vd);
                lin0 += (*wlp.add(k) as f64) * (*xdp.add(k) as f64);
                lin1 += (*wlp.add(k + 1) as f64) * (*xdp.add(k + 1) as f64);
                lin2 += (*wlp.add(k + 2) as f64) * (*xdp.add(k + 2) as f64);
                lin3 += (*wlp.add(k + 3) as f64) * (*xdp.add(k + 3) as f64);
            }
            for k in ((SIDE_DIM / 4) * 4)..SIDE_DIM {
                let s0 = *s0p.add(k);
                let s1 = *s1p.add(k);
                let d = s0 - s1;
                *xsp.add(k) = s0 + s1;
                *xdp.add(k) = d;
                lin0 += (*wlp.add(k) as f64) * (d as f64);
            }
        } else {
            for c in 0..(SIDE_DIM_PAD / 4) {
                let k = c * 4;
                let v0 = vld1q_f32(s0p.add(k));
                let v1 = vld1q_f32(s1p.add(k));
                vst1q_f32(xsp.add(k), vaddq_f32(v0, v1));
                vst1q_f32(xdp.add(k), vsubq_f32(v0, v1));
            }
        }
        let lin_acc = (lin0 + lin1) + (lin2 + lin3);

        let mut a_f32 = [0.0f32; H1];
        let mut d_f32 = [0.0f32; H1];
        fp16_layer1_pass(
            Some(self.b1_h.as_ptr()),
            xs_buf.as_ptr(),
            self.w1_plus_h.as_ptr(),
            self.w1_plus_bench1_h.as_ptr(),
            max_nb,
            a_f32.as_mut_ptr(),
        );
        fp16_layer1_pass(
            None,
            xd_buf.as_ptr(),
            self.w1_minus_h.as_ptr(),
            self.w1_minus_bench1_h.as_ptr(),
            max_nb,
            d_f32.as_mut_ptr(),
        );

        let mut h01 = [0.0f32; H1];
        let mut h10 = [0.0f32; H1];
        let ap = a_f32.as_ptr();
        let dp = d_f32.as_ptr();
        let h01p = h01.as_mut_ptr();
        let h10p = h10.as_mut_ptr();
        for c in 0..12 {
            let va = vld1q_f32(ap.add(c * 4));
            let vd = vld1q_f32(dp.add(c * 4));
            vst1q_f32(h01p.add(c * 4), silu_f32x4(vaddq_f32(va, vd)));
            vst1q_f32(h10p.add(c * 4), silu_f32x4(vsubq_f32(va, vd)));
        }

        let mut u0_pre = [0.0f32; H2];
        let mut u1_pre = [0.0f32; H2];
        fp16_layer2_pair(
            self.b2_h.as_ptr(),
            h01.as_ptr(),
            h10.as_ptr(),
            self.w2_h.as_ptr(),
            u0_pre.as_mut_ptr(),
            u1_pre.as_mut_ptr(),
        );

        let mut u0_buf = [0.0f32; H2];
        let mut u1_buf = [0.0f32; H2];
        let u0pp = u0_pre.as_ptr();
        let u1pp = u1_pre.as_ptr();
        let u0p = u0_buf.as_mut_ptr();
        let u1p = u1_buf.as_mut_ptr();
        for c in 0..6 {
            vst1q_f32(u0p.add(c * 4), silu_f32x4(vld1q_f32(u0pp.add(c * 4))));
            vst1q_f32(u1p.add(c * 4), silu_f32x4(vld1q_f32(u1pp.add(c * 4))));
        }

        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..H2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (*u0_buf.get_unchecked(r) as f64);
            out10 += wo * (*u1_buf.get_unchecked(r) as f64);
        }

        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn eval_features_neon_28_48_24(
        &self,
        f: &VnetFeatures,
        mon_static: Option<(&[[[f32; 28]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        use core::arch::aarch64::*;

        const D_MON: usize = 28;
        const H1: usize = 48;
        const H2: usize = 24;
        const SIDE_DIM: usize = 3 * D_MON + FIELD_FEATS; // 153
        const SIDE_DIM_PAD: usize = (SIDE_DIM + 3) & !3; // 156

        let mut side_x = [[0.0f32; SIDE_DIM_PAD]; 2];
        let bp = self.b_mon_pad.as_ptr();
        let b_mon_0 = vld1q_f32(bp);
        let b_mon_1 = vld1q_f32(bp.add(4));
        let b_mon_2 = vld1q_f32(bp.add(8));
        let b_mon_3 = vld1q_f32(bp.add(12));
        let b_mon_4 = vld1q_f32(bp.add(16));
        let b_mon_5 = vld1q_f32(bp.add(20));
        let b_mon_6 = vld1q_f32(bp.add(24));
        let wp_reord = self.w_mon_reord_t.as_ptr();
        let mut n_b_side = [0usize; 2];

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; D_MON];
            let mut e_sum = [0.0f32; D_MON];
            let mut e_max = [0.0f32; D_MON];
            let mut b_enc = [[0.0f32; D_MON]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let mut enc = [0.0f32; D_MON];
                if (f.rev_mask[s] & (1u8 << sl)) == 0 {
                    enc.copy_from_slice(&self.u_emb[..D_MON]);
                } else {
                    let xp = f.mon[s][sl].as_ptr();
                    // 1. Static 83 features: load precomputed `mon_static_acc` when valid (`0-ULP` exact!),
                    //    otherwise execute the exact same `b_mon + MON_STATIC_IDX` loop.
                    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) =
                        if let Some((acc_lut, valid_lut)) = mon_static {
                            if valid_lut[s][sl] {
                                let sp = acc_lut[s][sl].as_ptr();
                                (
                                    vld1q_f32(sp),
                                    vld1q_f32(sp.add(4)),
                                    vld1q_f32(sp.add(8)),
                                    vld1q_f32(sp.add(12)),
                                    vld1q_f32(sp.add(16)),
                                    vld1q_f32(sp.add(20)),
                                    vld1q_f32(sp.add(24)),
                                )
                            } else {
                                let mut t0 = b_mon_0;
                                let mut t1 = b_mon_1;
                                let mut t2 = b_mon_2;
                                let mut t3 = b_mon_3;
                                let mut t4 = b_mon_4;
                                let mut t5 = b_mon_5;
                                let mut t6 = b_mon_6;
                                for idx in 0..MON_STATIC_IDX.len() {
                                    let xk = *xp.add(*MON_STATIC_IDX.get_unchecked(idx));
                                    if xk == 0.0 {
                                        continue;
                                    }
                                    let vx = vdupq_n_f32(xk);
                                    let row = wp_reord.add(idx * D_MON);
                                    t0 = vfmaq_f32(t0, vld1q_f32(row), vx);
                                    t1 = vfmaq_f32(t1, vld1q_f32(row.add(4)), vx);
                                    t2 = vfmaq_f32(t2, vld1q_f32(row.add(8)), vx);
                                    t3 = vfmaq_f32(t3, vld1q_f32(row.add(12)), vx);
                                    t4 = vfmaq_f32(t4, vld1q_f32(row.add(16)), vx);
                                    t5 = vfmaq_f32(t5, vld1q_f32(row.add(20)), vx);
                                    t6 = vfmaq_f32(t6, vld1q_f32(row.add(24)), vx);
                                }
                                (t0, t1, t2, t3, t4, t5, t6)
                            }
                        } else {
                            let mut t0 = b_mon_0;
                            let mut t1 = b_mon_1;
                            let mut t2 = b_mon_2;
                            let mut t3 = b_mon_3;
                            let mut t4 = b_mon_4;
                            let mut t5 = b_mon_5;
                            let mut t6 = b_mon_6;
                            for idx in 0..MON_STATIC_IDX.len() {
                                let xk = *xp.add(*MON_STATIC_IDX.get_unchecked(idx));
                                if xk == 0.0 {
                                    continue;
                                }
                                let vx = vdupq_n_f32(xk);
                                let row = wp_reord.add(idx * D_MON);
                                t0 = vfmaq_f32(t0, vld1q_f32(row), vx);
                                t1 = vfmaq_f32(t1, vld1q_f32(row.add(4)), vx);
                                t2 = vfmaq_f32(t2, vld1q_f32(row.add(8)), vx);
                                t3 = vfmaq_f32(t3, vld1q_f32(row.add(12)), vx);
                                t4 = vfmaq_f32(t4, vld1q_f32(row.add(16)), vx);
                                t5 = vfmaq_f32(t5, vld1q_f32(row.add(20)), vx);
                                t6 = vfmaq_f32(t6, vld1q_f32(row.add(24)), vx);
                            }
                            (t0, t1, t2, t3, t4, t5, t6)
                        };

                    // 2. Status 6 features (`4..=9`): all 0.0 for healthy mons!
                    for idx in 0..6 {
                        let xk = *xp.add(4 + idx);
                        if xk == 0.0 {
                            continue;
                        }
                        let vx = vdupq_n_f32(xk);
                        let row = wp_reord.add((MON_STATIC_IDX.len() + idx) * D_MON);
                        a0 = vfmaq_f32(a0, vld1q_f32(row), vx);
                        a1 = vfmaq_f32(a1, vld1q_f32(row.add(4)), vx);
                        a2 = vfmaq_f32(a2, vld1q_f32(row.add(8)), vx);
                        a3 = vfmaq_f32(a3, vld1q_f32(row.add(12)), vx);
                        a4 = vfmaq_f32(a4, vld1q_f32(row.add(16)), vx);
                        a5 = vfmaq_f32(a5, vld1q_f32(row.add(20)), vx);
                        a6 = vfmaq_f32(a6, vld1q_f32(row.add(24)), vx);
                    }

                    // 3. Dynamic 30 features (`[1, 19..=33, 40..=50, 61, 83, 84]`): direct NEON FMAs!
                    for (di, &k) in MON_DYN_IDX.iter().enumerate() {
                        let vx = vdupq_n_f32(*xp.add(k));
                        let row = wp_reord.add((MON_STATIC_IDX.len() + 6 + di) * D_MON);
                        a0 = vfmaq_f32(a0, vld1q_f32(row), vx);
                        a1 = vfmaq_f32(a1, vld1q_f32(row.add(4)), vx);
                        a2 = vfmaq_f32(a2, vld1q_f32(row.add(8)), vx);
                        a3 = vfmaq_f32(a3, vld1q_f32(row.add(12)), vx);
                        a4 = vfmaq_f32(a4, vld1q_f32(row.add(16)), vx);
                        a5 = vfmaq_f32(a5, vld1q_f32(row.add(20)), vx);
                        a6 = vfmaq_f32(a6, vld1q_f32(row.add(24)), vx);
                    }

                    let ep = enc.as_mut_ptr();
                    vst1q_f32(ep, silu_f32x4(a0));
                    vst1q_f32(ep.add(4), silu_f32x4(a1));
                    vst1q_f32(ep.add(8), silu_f32x4(a2));
                    vst1q_f32(ep.add(12), silu_f32x4(a3));
                    vst1q_f32(ep.add(16), silu_f32x4(a4));
                    vst1q_f32(ep.add(20), silu_f32x4(a5));
                    vst1q_f32(ep.add(24), silu_f32x4(a6));
                }
                if sl == act {
                    e_act = enc;
                } else {
                    b_enc[n_b] = enc;
                    n_b += 1;
                }
            }
            n_b_side[s] = n_b;

            if n_b == 1 {
                e_sum = b_enc[0];
                e_max = b_enc[0];
            } else if n_b == 2 {
                let b0p = b_enc[0].as_ptr();
                let b1p = b_enc[1].as_ptr();
                let sp = e_sum.as_mut_ptr();
                let mp = e_max.as_mut_ptr();
                for c in 0..7 {
                    let v0 = vld1q_f32(b0p.add(c * 4));
                    let v1 = vld1q_f32(b1p.add(c * 4));
                    vst1q_f32(sp.add(c * 4), vaddq_f32(v0, v1));
                    vst1q_f32(mp.add(c * 4), vmaxq_f32(v0, v1));
                }
            }

            let dst = &mut side_x[s];
            dst[0..D_MON].copy_from_slice(&e_act);
            dst[D_MON..2 * D_MON].copy_from_slice(&e_sum);
            dst[2 * D_MON..3 * D_MON].copy_from_slice(&e_max);
            dst[3 * D_MON..SIDE_DIM].copy_from_slice(&f.field[s][..FIELD_FEATS]);
        }

        // Precompute `xs = x0 + x1`, `xd = x0 - x1` and linear skip `w_lin · xd` (0-ULP antisymmetric!).
        let mut xs_buf = [0.0f32; SIDE_DIM_PAD];
        let mut xd_buf = [0.0f32; SIDE_DIM_PAD];
        let has_lin = !self.w_lin.is_empty();
        let mut lin0 = 0.0f64;
        let mut lin1 = 0.0f64;
        let mut lin2 = 0.0f64;
        let mut lin3 = 0.0f64;
        let s0p = side_x[0].as_ptr();
        let s1p = side_x[1].as_ptr();
        let xsp = xs_buf.as_mut_ptr();
        let xdp = xd_buf.as_mut_ptr();
        if has_lin {
            let wlp = self.w_lin.as_ptr();
            for c in 0..(SIDE_DIM / 4) {
                let k = c * 4;
                let v0 = vld1q_f32(s0p.add(k));
                let v1 = vld1q_f32(s1p.add(k));
                let vs = vaddq_f32(v0, v1);
                let vd = vsubq_f32(v0, v1);
                vst1q_f32(xsp.add(k), vs);
                vst1q_f32(xdp.add(k), vd);
                lin0 += (*wlp.add(k) as f64) * (*xdp.add(k) as f64);
                lin1 += (*wlp.add(k + 1) as f64) * (*xdp.add(k + 1) as f64);
                lin2 += (*wlp.add(k + 2) as f64) * (*xdp.add(k + 2) as f64);
                lin3 += (*wlp.add(k + 3) as f64) * (*xdp.add(k + 3) as f64);
            }
            for k in ((SIDE_DIM / 4) * 4)..SIDE_DIM {
                let s0 = *s0p.add(k);
                let s1 = *s1p.add(k);
                let d = s0 - s1;
                *xsp.add(k) = s0 + s1;
                *xdp.add(k) = d;
                lin0 += (*wlp.add(k) as f64) * (d as f64);
            }
        } else {
            for c in 0..(SIDE_DIM_PAD / 4) {
                let k = c * 4;
                let v0 = vld1q_f32(s0p.add(k));
                let v1 = vld1q_f32(s1p.add(k));
                vst1q_f32(xsp.add(k), vaddq_f32(v0, v1));
                vst1q_f32(xdp.add(k), vsubq_f32(v0, v1));
            }
        }
        let lin_acc = (lin0 + lin1) + (lin2 + lin3);

        // Layer 1 pass A (`a_acc`: 12 live NEON registers!)
        // When `n_b0 == 0 && n_b1 == 0` (`1v1`), `28..84` are all 0.0 -> skip 56 rows!
        // When `n_b0 <= 1 && n_b1 <= 1` (`2v2`/`2v1`), `e_sum == e_max` -> fused 28 rows (`w1_plus_bench1_t`)!
        let b1p = self.b1_pad.as_ptr();
        let mut a0 = vld1q_f32(b1p);
        let mut a1 = vld1q_f32(b1p.add(4));
        let mut a2 = vld1q_f32(b1p.add(8));
        let mut a3 = vld1q_f32(b1p.add(12));
        let mut a4 = vld1q_f32(b1p.add(16));
        let mut a5 = vld1q_f32(b1p.add(20));
        let mut a6 = vld1q_f32(b1p.add(24));
        let mut a7 = vld1q_f32(b1p.add(28));
        let mut a8 = vld1q_f32(b1p.add(32));
        let mut a9 = vld1q_f32(b1p.add(36));
        let mut a10 = vld1q_f32(b1p.add(40));
        let mut a11 = vld1q_f32(b1p.add(44));
        let w1p = self.w1_plus_t.as_ptr();
        let max_nb = n_b_side[0].max(n_b_side[1]);
        let dense_end = if max_nb >= 2 { 3 * D_MON } else { D_MON };
        for k in 0..dense_end {
            let vs = vdupq_n_f32(*xs_buf.get_unchecked(k));
            let row = w1p.add(k * H1);
            a0 = vfmaq_f32(a0, vld1q_f32(row), vs);
            a1 = vfmaq_f32(a1, vld1q_f32(row.add(4)), vs);
            a2 = vfmaq_f32(a2, vld1q_f32(row.add(8)), vs);
            a3 = vfmaq_f32(a3, vld1q_f32(row.add(12)), vs);
            a4 = vfmaq_f32(a4, vld1q_f32(row.add(16)), vs);
            a5 = vfmaq_f32(a5, vld1q_f32(row.add(20)), vs);
            a6 = vfmaq_f32(a6, vld1q_f32(row.add(24)), vs);
            a7 = vfmaq_f32(a7, vld1q_f32(row.add(28)), vs);
            a8 = vfmaq_f32(a8, vld1q_f32(row.add(32)), vs);
            a9 = vfmaq_f32(a9, vld1q_f32(row.add(36)), vs);
            a10 = vfmaq_f32(a10, vld1q_f32(row.add(40)), vs);
            a11 = vfmaq_f32(a11, vld1q_f32(row.add(44)), vs);
        }
        if max_nb == 1 {
            let w1pb = self.w1_plus_bench1_t.as_ptr();
            for k in 0..D_MON {
                let vs = vdupq_n_f32(*xs_buf.get_unchecked(D_MON + k));
                let row = w1pb.add(k * H1);
                a0 = vfmaq_f32(a0, vld1q_f32(row), vs);
                a1 = vfmaq_f32(a1, vld1q_f32(row.add(4)), vs);
                a2 = vfmaq_f32(a2, vld1q_f32(row.add(8)), vs);
                a3 = vfmaq_f32(a3, vld1q_f32(row.add(12)), vs);
                a4 = vfmaq_f32(a4, vld1q_f32(row.add(16)), vs);
                a5 = vfmaq_f32(a5, vld1q_f32(row.add(20)), vs);
                a6 = vfmaq_f32(a6, vld1q_f32(row.add(24)), vs);
                a7 = vfmaq_f32(a7, vld1q_f32(row.add(28)), vs);
                a8 = vfmaq_f32(a8, vld1q_f32(row.add(32)), vs);
                a9 = vfmaq_f32(a9, vld1q_f32(row.add(36)), vs);
                a10 = vfmaq_f32(a10, vld1q_f32(row.add(40)), vs);
                a11 = vfmaq_f32(a11, vld1q_f32(row.add(44)), vs);
            }
        }
        for k in (3 * D_MON)..SIDE_DIM {
            let xs = *xs_buf.get_unchecked(k);
            if xs == 0.0 {
                continue;
            }
            let vs = vdupq_n_f32(xs);
            let row = w1p.add(k * H1);
            a0 = vfmaq_f32(a0, vld1q_f32(row), vs);
            a1 = vfmaq_f32(a1, vld1q_f32(row.add(4)), vs);
            a2 = vfmaq_f32(a2, vld1q_f32(row.add(8)), vs);
            a3 = vfmaq_f32(a3, vld1q_f32(row.add(12)), vs);
            a4 = vfmaq_f32(a4, vld1q_f32(row.add(16)), vs);
            a5 = vfmaq_f32(a5, vld1q_f32(row.add(20)), vs);
            a6 = vfmaq_f32(a6, vld1q_f32(row.add(24)), vs);
            a7 = vfmaq_f32(a7, vld1q_f32(row.add(28)), vs);
            a8 = vfmaq_f32(a8, vld1q_f32(row.add(32)), vs);
            a9 = vfmaq_f32(a9, vld1q_f32(row.add(36)), vs);
            a10 = vfmaq_f32(a10, vld1q_f32(row.add(40)), vs);
            a11 = vfmaq_f32(a11, vld1q_f32(row.add(44)), vs);
        }

        // Layer 1 pass D (`d_acc`: 12 live NEON registers!)
        let zero = vdupq_n_f32(0.0);
        let mut d0 = zero;
        let mut d1 = zero;
        let mut d2 = zero;
        let mut d3 = zero;
        let mut d4 = zero;
        let mut d5 = zero;
        let mut d6 = zero;
        let mut d7 = zero;
        let mut d8 = zero;
        let mut d9 = zero;
        let mut d10 = zero;
        let mut d11 = zero;
        let w1m = self.w1_minus_t.as_ptr();
        for k in 0..dense_end {
            let vd = vdupq_n_f32(*xd_buf.get_unchecked(k));
            let row = w1m.add(k * H1);
            d0 = vfmaq_f32(d0, vld1q_f32(row), vd);
            d1 = vfmaq_f32(d1, vld1q_f32(row.add(4)), vd);
            d2 = vfmaq_f32(d2, vld1q_f32(row.add(8)), vd);
            d3 = vfmaq_f32(d3, vld1q_f32(row.add(12)), vd);
            d4 = vfmaq_f32(d4, vld1q_f32(row.add(16)), vd);
            d5 = vfmaq_f32(d5, vld1q_f32(row.add(20)), vd);
            d6 = vfmaq_f32(d6, vld1q_f32(row.add(24)), vd);
            d7 = vfmaq_f32(d7, vld1q_f32(row.add(28)), vd);
            d8 = vfmaq_f32(d8, vld1q_f32(row.add(32)), vd);
            d9 = vfmaq_f32(d9, vld1q_f32(row.add(36)), vd);
            d10 = vfmaq_f32(d10, vld1q_f32(row.add(40)), vd);
            d11 = vfmaq_f32(d11, vld1q_f32(row.add(44)), vd);
        }
        if max_nb == 1 {
            let w1mb = self.w1_minus_bench1_t.as_ptr();
            for k in 0..D_MON {
                let vd = vdupq_n_f32(*xd_buf.get_unchecked(D_MON + k));
                let row = w1mb.add(k * H1);
                d0 = vfmaq_f32(d0, vld1q_f32(row), vd);
                d1 = vfmaq_f32(d1, vld1q_f32(row.add(4)), vd);
                d2 = vfmaq_f32(d2, vld1q_f32(row.add(8)), vd);
                d3 = vfmaq_f32(d3, vld1q_f32(row.add(12)), vd);
                d4 = vfmaq_f32(d4, vld1q_f32(row.add(16)), vd);
                d5 = vfmaq_f32(d5, vld1q_f32(row.add(20)), vd);
                d6 = vfmaq_f32(d6, vld1q_f32(row.add(24)), vd);
                d7 = vfmaq_f32(d7, vld1q_f32(row.add(28)), vd);
                d8 = vfmaq_f32(d8, vld1q_f32(row.add(32)), vd);
                d9 = vfmaq_f32(d9, vld1q_f32(row.add(36)), vd);
                d10 = vfmaq_f32(d10, vld1q_f32(row.add(40)), vd);
                d11 = vfmaq_f32(d11, vld1q_f32(row.add(44)), vd);
            }
        }
        for k in (3 * D_MON)..SIDE_DIM {
            let xd = *xd_buf.get_unchecked(k);
            if xd == 0.0 {
                continue;
            }
            let vd = vdupq_n_f32(xd);
            let row = w1m.add(k * H1);
            d0 = vfmaq_f32(d0, vld1q_f32(row), vd);
            d1 = vfmaq_f32(d1, vld1q_f32(row.add(4)), vd);
            d2 = vfmaq_f32(d2, vld1q_f32(row.add(8)), vd);
            d3 = vfmaq_f32(d3, vld1q_f32(row.add(12)), vd);
            d4 = vfmaq_f32(d4, vld1q_f32(row.add(16)), vd);
            d5 = vfmaq_f32(d5, vld1q_f32(row.add(20)), vd);
            d6 = vfmaq_f32(d6, vld1q_f32(row.add(24)), vd);
            d7 = vfmaq_f32(d7, vld1q_f32(row.add(28)), vd);
            d8 = vfmaq_f32(d8, vld1q_f32(row.add(32)), vd);
            d9 = vfmaq_f32(d9, vld1q_f32(row.add(36)), vd);
            d10 = vfmaq_f32(d10, vld1q_f32(row.add(40)), vd);
            d11 = vfmaq_f32(d11, vld1q_f32(row.add(44)), vd);
        }

        let mut h01 = [0.0f32; H1];
        let mut h10 = [0.0f32; H1];
        let h01p = h01.as_mut_ptr();
        let h10p = h10.as_mut_ptr();
        macro_rules! store_h1 {
            ($off:expr, $a:expr, $d:expr) => {
                vst1q_f32(h01p.add($off), silu_f32x4(vaddq_f32($a, $d)));
                vst1q_f32(h10p.add($off), silu_f32x4(vsubq_f32($a, $d)));
            };
        }
        store_h1!(0, a0, d0);
        store_h1!(4, a1, d1);
        store_h1!(8, a2, d2);
        store_h1!(12, a3, d3);
        store_h1!(16, a4, d4);
        store_h1!(20, a5, d5);
        store_h1!(24, a6, d6);
        store_h1!(28, a7, d7);
        store_h1!(32, a8, d8);
        store_h1!(36, a9, d9);
        store_h1!(40, a10, d10);
        store_h1!(44, a11, d11);

        // Layer 2 (`h2 = 24 = 6 × f32x4`, 12 live NEON registers, zero stack spills!)
        let b2p = self.b2_pad.as_ptr();
        let mut u00 = vld1q_f32(b2p);
        let mut u01 = vld1q_f32(b2p.add(4));
        let mut u02 = vld1q_f32(b2p.add(8));
        let mut u03 = vld1q_f32(b2p.add(12));
        let mut u04 = vld1q_f32(b2p.add(16));
        let mut u05 = vld1q_f32(b2p.add(20));
        let mut u10 = u00;
        let mut u11 = u01;
        let mut u12 = u02;
        let mut u13 = u03;
        let mut u14 = u04;
        let mut u15 = u05;

        let w2p = self.w2_t.as_ptr();
        for k in 0..H1 {
            let v0 = vdupq_n_f32(*h01.get_unchecked(k));
            let v1 = vdupq_n_f32(*h10.get_unchecked(k));
            let row = w2p.add(k * H2);
            let w0 = vld1q_f32(row);
            let w1 = vld1q_f32(row.add(4));
            let w2 = vld1q_f32(row.add(8));
            let w3 = vld1q_f32(row.add(12));
            let w4 = vld1q_f32(row.add(16));
            let w5 = vld1q_f32(row.add(20));
            u00 = vfmaq_f32(u00, w0, v0);
            u10 = vfmaq_f32(u10, w0, v1);
            u01 = vfmaq_f32(u01, w1, v0);
            u11 = vfmaq_f32(u11, w1, v1);
            u02 = vfmaq_f32(u02, w2, v0);
            u12 = vfmaq_f32(u12, w2, v1);
            u03 = vfmaq_f32(u03, w3, v0);
            u13 = vfmaq_f32(u13, w3, v1);
            u04 = vfmaq_f32(u04, w4, v0);
            u14 = vfmaq_f32(u14, w4, v1);
            u05 = vfmaq_f32(u05, w5, v0);
            u15 = vfmaq_f32(u15, w5, v1);
        }

        let mut u0_buf = [0.0f32; H2];
        let mut u1_buf = [0.0f32; H2];
        let u0p = u0_buf.as_mut_ptr();
        let u1p = u1_buf.as_mut_ptr();
        vst1q_f32(u0p, silu_f32x4(u00));
        vst1q_f32(u0p.add(4), silu_f32x4(u01));
        vst1q_f32(u0p.add(8), silu_f32x4(u02));
        vst1q_f32(u0p.add(12), silu_f32x4(u03));
        vst1q_f32(u0p.add(16), silu_f32x4(u04));
        vst1q_f32(u0p.add(20), silu_f32x4(u05));
        vst1q_f32(u1p, silu_f32x4(u10));
        vst1q_f32(u1p.add(4), silu_f32x4(u11));
        vst1q_f32(u1p.add(8), silu_f32x4(u12));
        vst1q_f32(u1p.add(12), silu_f32x4(u13));
        vst1q_f32(u1p.add(16), silu_f32x4(u14));
        vst1q_f32(u1p.add(20), silu_f32x4(u15));

        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..H2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (*u0_buf.get_unchecked(r) as f64);
            out10 += wo * (*u1_buf.get_unchecked(r) as f64);
        }

        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn eval_features_neon(&self, f: &VnetFeatures) -> f64 {
        use core::arch::aarch64::*;

        let d_mon = self.d_mon;
        let h1 = self.h1;
        let h2 = self.h2;
        let side_dim = self.side_dim();
        let d_pad = self.d_mon_pad;
        let h1_pad = self.h1_pad;
        let h2_pad = self.h2_pad;
        let v_dmon = d_pad / 4;
        let v_h1 = h1_pad / 4;
        let v_h2 = h2_pad / 4;

        debug_assert!(v_dmon <= 16 && v_h1 <= 32 && v_h2 <= 16 && side_dim <= 256);
        let mut side_x = [[0.0f32; 256]; 2];
        let zero = vdupq_n_f32(0.0);

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; 64];
            let mut e_sum = [0.0f32; 64];
            let mut e_max = [0.0f32; 64];
            let mut b_enc = [[0.0f32; 64]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let is_rev = (f.rev_mask[s] & (1u8 << sl)) != 0;
                let mut enc = [0.0f32; 64];
                if !is_rev {
                    enc[..d_mon].copy_from_slice(&self.u_emb[..d_mon]);
                } else {
                    let mut acc = [zero; 16];
                    let bp = self.b_mon_pad.as_ptr();
                    for c in 0..v_dmon {
                        acc[c] = vld1q_f32(bp.add(c * 4));
                    }
                    let x = &f.mon[s][sl][..self.mon_f];
                    let wp = self.w_mon_t.as_ptr();
                    for k in 0..self.mon_f {
                        let xk = *x.get_unchecked(k);
                        if xk == 0.0 {
                            continue;
                        }
                        let vx = vdupq_n_f32(xk);
                        let row = wp.add(k * d_pad);
                        for c in 0..v_dmon {
                            acc[c] = vfmaq_f32(acc[c], vld1q_f32(row.add(c * 4)), vx);
                        }
                    }
                    let ep = enc.as_mut_ptr();
                    for c in 0..v_dmon {
                        vst1q_f32(ep.add(c * 4), silu_f32x4(acc[c]));
                    }
                }
                if sl == act {
                    e_act[..d_mon].copy_from_slice(&enc[..d_mon]);
                } else {
                    b_enc[n_b][..d_mon].copy_from_slice(&enc[..d_mon]);
                    n_b += 1;
                }
            }

            if n_b == 1 {
                e_sum[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
                e_max[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
            } else if n_b == 2 {
                for d in 0..d_mon {
                    e_sum[d] = b_enc[0][d] + b_enc[1][d];
                    e_max[d] = b_enc[0][d].max(b_enc[1][d]);
                }
            }

            let dst = &mut side_x[s];
            dst[0..d_mon].copy_from_slice(&e_act[..d_mon]);
            dst[d_mon..2 * d_mon].copy_from_slice(&e_sum[..d_mon]);
            dst[2 * d_mon..3 * d_mon].copy_from_slice(&e_max[..d_mon]);
            dst[3 * d_mon..side_dim].copy_from_slice(&f.field[s][..self.fld_f]);
        }

        // Exact 0-ULP Siamese decomposition in NEON column-major + zero-skip:
        // `vfmaq_f32(acc, w, -v) == -vfmaq_f32(-acc, w, v)` bit-for-bit in IEEE-754!
        let mut a_acc = [zero; 32];
        let mut d_acc = [zero; 32];
        let b1p = self.b1_pad.as_ptr();
        for c in 0..v_h1 {
            a_acc[c] = vld1q_f32(b1p.add(c * 4));
        }
        let w1p = self.w1_plus_t.as_ptr();
        let w1m = self.w1_minus_t.as_ptr();
        let has_lin = !self.w_lin.is_empty();
        let mut lin_acc = 0.0f64;

        for k in 0..side_dim {
            let x0 = *side_x[0].get_unchecked(k);
            let x1 = *side_x[1].get_unchecked(k);
            let xs = x0 + x1;
            let xd = x0 - x1;
            if xs != 0.0 {
                let vs = vdupq_n_f32(xs);
                let row = w1p.add(k * h1_pad);
                for c in 0..v_h1 {
                    a_acc[c] = vfmaq_f32(a_acc[c], vld1q_f32(row.add(c * 4)), vs);
                }
            }
            if xd != 0.0 {
                if has_lin {
                    lin_acc += (*self.w_lin.get_unchecked(k) as f64) * (xd as f64);
                }
                let vd = vdupq_n_f32(xd);
                let row = w1m.add(k * h1_pad);
                for c in 0..v_h1 {
                    d_acc[c] = vfmaq_f32(d_acc[c], vld1q_f32(row.add(c * 4)), vd);
                }
            }
        }

        let mut h01 = [0.0f32; 128];
        let mut h10 = [0.0f32; 128];
        let h01p = h01.as_mut_ptr();
        let h10p = h10.as_mut_ptr();
        for c in 0..v_h1 {
            vst1q_f32(h01p.add(c * 4), silu_f32x4(vaddq_f32(a_acc[c], d_acc[c])));
            vst1q_f32(h10p.add(c * 4), silu_f32x4(vsubq_f32(a_acc[c], d_acc[c])));
        }

        let mut u01_acc = [zero; 16];
        let mut u10_acc = [zero; 16];
        let b2p = self.b2_pad.as_ptr();
        for c in 0..v_h2 {
            let b = vld1q_f32(b2p.add(c * 4));
            u01_acc[c] = b;
            u10_acc[c] = b;
        }
        let w2p = self.w2_t.as_ptr();
        for k in 0..h1 {
            let v0 = vdupq_n_f32(*h01.get_unchecked(k));
            let v1 = vdupq_n_f32(*h10.get_unchecked(k));
            let row = w2p.add(k * h2_pad);
            for c in 0..v_h2 {
                let wv = vld1q_f32(row.add(c * 4));
                u01_acc[c] = vfmaq_f32(u01_acc[c], wv, v0);
                u10_acc[c] = vfmaq_f32(u10_acc[c], wv, v1);
            }
        }

        let mut u01_buf = [0.0f32; 64];
        let mut u10_buf = [0.0f32; 64];
        let u01p = u01_buf.as_mut_ptr();
        let u10p = u10_buf.as_mut_ptr();
        for c in 0..v_h2 {
            vst1q_f32(u01p.add(c * 4), silu_f32x4(u01_acc[c]));
            vst1q_f32(u10p.add(c * 4), silu_f32x4(u10_acc[c]));
        }

        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..h2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (*u01_buf.get_unchecked(r) as f64);
            out10 += wo * (*u10_buf.get_unchecked(r) as f64);
        }

        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe fn eval_features_wasm_simd128(
        &self,
        f: &VnetFeatures,
        mon_static: Option<(&[[[f32; 28]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        use core::arch::wasm32::*;

        let d_mon = self.d_mon;
        let h1 = self.h1;
        let h2 = self.h2;
        let side_dim = self.side_dim();
        let d_pad = self.d_mon_pad;
        let h1_pad = self.h1_pad;
        let h2_pad = self.h2_pad;
        let v_dmon = d_pad / 4;
        let v_h1 = h1_pad / 4;
        let v_h2 = h2_pad / 4;

        debug_assert!(v_dmon <= 16 && v_h1 <= 32 && v_h2 <= 16 && side_dim <= 256);
        let mut side_x = [[0.0f32; 256]; 2];
        let zero = f32x4_splat(0.0);
        let use_reord = !self.w_mon_reord_t.is_empty() && (d_mon == 28 || d_mon == 16);

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; 64];
            let mut e_sum = [0.0f32; 64];
            let mut e_max = [0.0f32; 64];
            let mut b_enc = [[0.0f32; 64]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let is_rev = (f.rev_mask[s] & (1u8 << sl)) != 0;
                let mut enc = [0.0f32; 64];
                if !is_rev {
                    enc[..d_mon].copy_from_slice(&self.u_emb[..d_mon]);
                } else {
                    let mut acc = [zero; 16];
                    let x = &f.mon[s][sl][..self.mon_f];
                    if use_reord {
                        let wp = self.w_mon_reord_t.as_ptr();
                        if let Some((acc_lut, _)) =
                            mon_static.filter(|(_, valid)| valid[s][sl])
                        {
                            let lp = acc_lut[s][sl].as_ptr();
                            for c in 0..v_dmon {
                                acc[c] = v128_load(lp.add(c * 4) as *const v128);
                            }
                        } else {
                            let bp = self.b_mon_pad.as_ptr();
                            for c in 0..v_dmon {
                                acc[c] = v128_load(bp.add(c * 4) as *const v128);
                            }
                            for (row_i, &k) in MON_STATIC_IDX.iter().enumerate() {
                                let xk = *x.get_unchecked(k);
                                if xk == 0.0 {
                                    continue;
                                }
                                let vx = f32x4_splat(xk);
                                let row = wp.add(row_i * d_mon);
                                for c in 0..v_dmon {
                                    acc[c] = f32x4_add(
                                        acc[c],
                                        f32x4_mul(v128_load(row.add(c * 4) as *const v128), vx),
                                    );
                                }
                            }
                        }
                        let st_off = MON_STATIC_IDX.len();
                        for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx = f32x4_splat(xk);
                            let row = wp.add((st_off + i) * d_mon);
                            for c in 0..v_dmon {
                                acc[c] = f32x4_add(
                                    acc[c],
                                    f32x4_mul(v128_load(row.add(c * 4) as *const v128), vx),
                                );
                            }
                        }
                        let dyn_off = st_off + MON_STATUS_IDX.len();
                        for (i, &k) in MON_DYN_IDX.iter().enumerate() {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx = f32x4_splat(xk);
                            let row = wp.add((dyn_off + i) * d_mon);
                            for c in 0..v_dmon {
                                acc[c] = f32x4_add(
                                    acc[c],
                                    f32x4_mul(v128_load(row.add(c * 4) as *const v128), vx),
                                );
                            }
                        }
                    } else {
                        let bp = self.b_mon_pad.as_ptr();
                        for c in 0..v_dmon {
                            acc[c] = v128_load(bp.add(c * 4) as *const v128);
                        }
                        let wp = self.w_mon_t.as_ptr();
                        for k in 0..self.mon_f {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx = f32x4_splat(xk);
                            let row = wp.add(k * d_pad);
                            for c in 0..v_dmon {
                                acc[c] = f32x4_add(
                                    acc[c],
                                    f32x4_mul(v128_load(row.add(c * 4) as *const v128), vx),
                                );
                            }
                        }
                    }
                    let mut pre = [0.0f32; 64];
                    let pp = pre.as_mut_ptr();
                    for c in 0..v_dmon {
                        v128_store(pp.add(c * 4) as *mut v128, acc[c]);
                    }
                    for d in 0..d_mon {
                        enc[d] = silu_f32(pre[d]);
                    }
                }
                if sl == act {
                    e_act[..d_mon].copy_from_slice(&enc[..d_mon]);
                } else {
                    b_enc[n_b][..d_mon].copy_from_slice(&enc[..d_mon]);
                    n_b += 1;
                }
            }

            if n_b == 1 {
                e_sum[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
                e_max[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
            } else if n_b == 2 {
                let b0p = b_enc[0].as_ptr();
                let b1p = b_enc[1].as_ptr();
                let sp = e_sum.as_mut_ptr();
                let mp = e_max.as_mut_ptr();
                for c in 0..v_dmon {
                    let v0 = v128_load(b0p.add(c * 4) as *const v128);
                    let v1 = v128_load(b1p.add(c * 4) as *const v128);
                    v128_store(sp.add(c * 4) as *mut v128, f32x4_add(v0, v1));
                    v128_store(mp.add(c * 4) as *mut v128, f32x4_max(v0, v1));
                }
            }

            let dst = &mut side_x[s];
            dst[0..d_mon].copy_from_slice(&e_act[..d_mon]);
            dst[d_mon..2 * d_mon].copy_from_slice(&e_sum[..d_mon]);
            dst[2 * d_mon..3 * d_mon].copy_from_slice(&e_max[..d_mon]);
            dst[3 * d_mon..side_dim].copy_from_slice(&f.field[s][..self.fld_f]);
        }

        let mut a_acc = [zero; 32];
        let mut d_acc = [zero; 32];
        let b1p = self.b1_pad.as_ptr();
        for c in 0..v_h1 {
            a_acc[c] = v128_load(b1p.add(c * 4) as *const v128);
        }
        let w1p = self.w1_plus_t.as_ptr();
        let w1m = self.w1_minus_t.as_ptr();
        let has_lin = !self.w_lin.is_empty();
        let mut lin_acc = 0.0f64;

        for k in 0..side_dim {
            let x0 = *side_x[0].get_unchecked(k);
            let x1 = *side_x[1].get_unchecked(k);
            let xs = x0 + x1;
            let xd = x0 - x1;
            if xs != 0.0 {
                let vs = f32x4_splat(xs);
                let row = w1p.add(k * h1_pad);
                for c in 0..v_h1 {
                    a_acc[c] = f32x4_add(
                        a_acc[c],
                        f32x4_mul(v128_load(row.add(c * 4) as *const v128), vs),
                    );
                }
            }
            if xd != 0.0 {
                if has_lin {
                    lin_acc += (*self.w_lin.get_unchecked(k) as f64) * (xd as f64);
                }
                let vd = f32x4_splat(xd);
                let row = w1m.add(k * h1_pad);
                for c in 0..v_h1 {
                    d_acc[c] = f32x4_add(
                        d_acc[c],
                        f32x4_mul(v128_load(row.add(c * 4) as *const v128), vd),
                    );
                }
            }
        }

        let mut h01 = [0.0f32; 128];
        let mut h10 = [0.0f32; 128];
        let mut a_buf = [0.0f32; 128];
        let mut d_buf = [0.0f32; 128];
        for c in 0..v_h1 {
            v128_store(a_buf.as_mut_ptr().add(c * 4) as *mut v128, a_acc[c]);
            v128_store(d_buf.as_mut_ptr().add(c * 4) as *mut v128, d_acc[c]);
        }
        for r in 0..h1 {
            h01[r] = silu_f32(a_buf[r] + d_buf[r]);
            h10[r] = silu_f32(a_buf[r] - d_buf[r]);
        }

        let mut u01_acc = [zero; 16];
        let mut u10_acc = [zero; 16];
        let b2p = self.b2_pad.as_ptr();
        for c in 0..v_h2 {
            let vb = v128_load(b2p.add(c * 4) as *const v128);
            u01_acc[c] = vb;
            u10_acc[c] = vb;
        }
        let w2p = self.w2_t.as_ptr();
        for k in 0..h1 {
            let v01 = f32x4_splat(*h01.get_unchecked(k));
            let v10 = f32x4_splat(*h10.get_unchecked(k));
            let row = w2p.add(k * h2_pad);
            for c in 0..v_h2 {
                let vw = v128_load(row.add(c * 4) as *const v128);
                u01_acc[c] = f32x4_add(u01_acc[c], f32x4_mul(vw, v01));
                u10_acc[c] = f32x4_add(u10_acc[c], f32x4_mul(vw, v10));
            }
        }
        let mut u01_buf = [0.0f32; 64];
        let mut u10_buf = [0.0f32; 64];
        for c in 0..v_h2 {
            v128_store(u01_buf.as_mut_ptr().add(c * 4) as *mut v128, u01_acc[c]);
            v128_store(u10_buf.as_mut_ptr().add(c * 4) as *mut v128, u10_acc[c]);
        }
        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..h2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (silu_f32(u01_buf[r]) as f64);
            out10 += wo * (silu_f32(u10_buf[r]) as f64);
        }
        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn x86_use_avx2_fma() -> bool {
        #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
        {
            true
        }
        #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
        {
            use core::sync::atomic::{AtomicU8, Ordering};
            static X86_VNET_DISPATCH: AtomicU8 = AtomicU8::new(0);
            let mut mode = X86_VNET_DISPATCH.load(Ordering::Relaxed);
            if mode == 0 {
                mode = if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    2
                } else {
                    1
                };
                X86_VNET_DISPATCH.store(mode, Ordering::Relaxed);
            }
            mode == 2
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accum_mon_static_x86_avx2(acc: &mut [f32; 28], w_mon_reord_t: &[f32], sv: &[f32]) {
        use core::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let mut a0 = _mm256_loadu_ps(ap);
        let mut a1 = _mm256_loadu_ps(ap.add(8));
        let mut a2 = _mm256_loadu_ps(ap.add(16));
        let mut a3 = _mm_loadu_ps(ap.add(24));
        let wp = w_mon_reord_t.as_ptr();
        for (row_i, &xk) in sv.iter().enumerate() {
            if xk == 0.0 {
                continue;
            }
            let vx8 = _mm256_set1_ps(xk);
            let vx4 = _mm_set1_ps(xk);
            let row = wp.add(row_i * 28);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row), vx8, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(8)), vx8, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(16)), vx8, a2);
            a3 = _mm_fmadd_ps(_mm_loadu_ps(row.add(24)), vx4, a3);
        }
        _mm256_storeu_ps(ap, a0);
        _mm256_storeu_ps(ap.add(8), a1);
        _mm256_storeu_ps(ap.add(16), a2);
        _mm_storeu_ps(ap.add(24), a3);
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    unsafe fn accum_mon_static_x86_sse2(acc: &mut [f32; 28], w_mon_reord_t: &[f32], sv: &[f32]) {
        use core::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let mut a = [_mm_setzero_ps(); 7];
        for c in 0..7 {
            a[c] = _mm_loadu_ps(ap.add(c * 4));
        }
        let wp = w_mon_reord_t.as_ptr();
        for (row_i, &xk) in sv.iter().enumerate() {
            if xk == 0.0 {
                continue;
            }
            let vx = _mm_set1_ps(xk);
            let row = wp.add(row_i * 28);
            for c in 0..7 {
                a[c] = _mm_add_ps(a[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vx));
            }
        }
        for c in 0..7 {
            _mm_storeu_ps(ap.add(c * 4), a[c]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn eval_features_x86(
        &self,
        f: &VnetFeatures,
        mon_static: Option<(&[[[f32; 28]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        if Self::x86_use_avx2_fma() {
            unsafe { self.eval_features_x86_avx2(f, mon_static) }
        } else {
            unsafe { self.eval_features_x86_sse2(f, mon_static) }
        }
    }

    /// Runtime-dispatched `x86_64` AVX2+FMA kernel (8-lane `ymm` + optional 4-lane `xmm` tail,
    /// `mon_static` reuse, fused `bench1` Layer-1 fast path, vectorized SiLU, 0-ULP antisymmetry).
    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_features_x86_avx2(
        &self,
        f: &VnetFeatures,
        mon_static: Option<(&[[[f32; 28]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        use core::arch::x86_64::*;

        #[inline(always)]
        unsafe fn silu_f32x8(x: __m256) -> __m256 {
            let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
            let xc = _mm256_min_ps(
                _mm256_max_ps(neg_x, _mm256_set1_ps(-87.3)),
                _mm256_set1_ps(88.7),
            );
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
            );
            let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(std::f32::consts::LN_2), xc);
            let mut p = _mm256_fmadd_ps(
                r,
                _mm256_set1_ps(0.008333334),
                _mm256_set1_ps(0.041666668),
            );
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.16666667));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0));
            p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0));
            let ni = _mm256_cvtps_epi32(n);
            let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                ni,
                _mm256_set1_epi32(127),
            )));
            let denom = _mm256_fmadd_ps(p, pow2, _mm256_set1_ps(1.0));
            _mm256_div_ps(x, denom)
        }

        #[inline(always)]
        unsafe fn silu_f32x4_fma(x: __m128) -> __m128 {
            let neg_x = _mm_sub_ps(_mm_setzero_ps(), x);
            let xc = _mm_min_ps(
                _mm_max_ps(neg_x, _mm_set1_ps(-87.3)),
                _mm_set1_ps(88.7),
            );
            let n = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm_mul_ps(xc, _mm_set1_ps(std::f32::consts::LOG2_E)),
            );
            let r = _mm_fnmadd_ps(n, _mm_set1_ps(std::f32::consts::LN_2), xc);
            let mut p = _mm_fmadd_ps(
                r,
                _mm_set1_ps(0.008333334),
                _mm_set1_ps(0.041666668),
            );
            p = _mm_fmadd_ps(r, p, _mm_set1_ps(0.16666667));
            p = _mm_fmadd_ps(r, p, _mm_set1_ps(0.5));
            p = _mm_fmadd_ps(r, p, _mm_set1_ps(1.0));
            p = _mm_fmadd_ps(r, p, _mm_set1_ps(1.0));
            let ni = _mm_cvtps_epi32(n);
            let pow2 = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(
                ni,
                _mm_set1_epi32(127),
            )));
            let denom = _mm_fmadd_ps(p, pow2, _mm_set1_ps(1.0));
            _mm_div_ps(x, denom)
        }

        let d_mon = self.d_mon;
        let h1 = self.h1;
        let h2 = self.h2;
        let side_dim = self.side_dim();
        let d_pad = self.d_mon_pad;
        let h1_pad = self.h1_pad;
        let h2_pad = self.h2_pad;
        let v8_d = d_pad / 8;
        let tail4_d = (d_pad & 4) != 0;
        let v8_h1 = h1_pad / 8;
        let tail4_h1 = (h1_pad & 4) != 0;
        let v8_h2 = h2_pad / 8;
        let tail4_h2 = (h2_pad & 4) != 0;

        debug_assert!(v8_d <= 8 && v8_h1 <= 16 && v8_h2 <= 8 && side_dim <= 256);
        let mut side_x = [[0.0f32; 256]; 2];
        let mut n_b_side = [0usize; 2];
        let zero8 = _mm256_setzero_ps();
        let zero4 = _mm_setzero_ps();
        let use_reord = !self.w_mon_reord_t.is_empty() && (d_mon == 28 || d_mon == 16);

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; 64];
            let mut e_sum = [0.0f32; 64];
            let mut e_max = [0.0f32; 64];
            let mut b_enc = [[0.0f32; 64]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let is_rev = (f.rev_mask[s] & (1u8 << sl)) != 0;
                let mut enc = [0.0f32; 64];
                if !is_rev {
                    enc[..d_mon].copy_from_slice(&self.u_emb[..d_mon]);
                } else {
                    let mut acc8 = [zero8; 8];
                    let mut acc4 = zero4;
                    let x = &f.mon[s][sl][..self.mon_f];
                    if use_reord {
                        let wp = self.w_mon_reord_t.as_ptr();
                        if d_mon == 28 {
                            if let Some((acc_lut, _)) =
                                mon_static.filter(|(_, valid)| valid[s][sl])
                            {
                                let lp = acc_lut[s][sl].as_ptr();
                                for c in 0..v8_d {
                                    acc8[c] = _mm256_loadu_ps(lp.add(c * 8));
                                }
                                if tail4_d {
                                    acc4 = _mm_loadu_ps(lp.add(v8_d * 8));
                                }
                            } else {
                                let bp = self.b_mon_pad.as_ptr();
                                for c in 0..v8_d {
                                    acc8[c] = _mm256_loadu_ps(bp.add(c * 8));
                                }
                                if tail4_d {
                                    acc4 = _mm_loadu_ps(bp.add(v8_d * 8));
                                }
                                for (row_i, &k) in MON_STATIC_IDX.iter().enumerate() {
                                    let xk = *x.get_unchecked(k);
                                    if xk == 0.0 {
                                        continue;
                                    }
                                    let vx8 = _mm256_set1_ps(xk);
                                    let row = wp.add(row_i * d_mon);
                                    for c in 0..v8_d {
                                        acc8[c] = _mm256_fmadd_ps(
                                            _mm256_loadu_ps(row.add(c * 8)),
                                            vx8,
                                            acc8[c],
                                        );
                                    }
                                    if tail4_d {
                                        acc4 = _mm_fmadd_ps(
                                            _mm_loadu_ps(row.add(v8_d * 8)),
                                            _mm_set1_ps(xk),
                                            acc4,
                                        );
                                    }
                                }
                            }
                        } else {
                            let bp = self.b_mon_pad.as_ptr();
                            for c in 0..v8_d {
                                acc8[c] = _mm256_loadu_ps(bp.add(c * 8));
                            }
                            if tail4_d {
                                acc4 = _mm_loadu_ps(bp.add(v8_d * 8));
                            }
                            for (row_i, &k) in MON_STATIC_IDX.iter().enumerate() {
                                let xk = *x.get_unchecked(k);
                                if xk == 0.0 {
                                    continue;
                                }
                                let vx8 = _mm256_set1_ps(xk);
                                let row = wp.add(row_i * d_mon);
                                for c in 0..v8_d {
                                    acc8[c] = _mm256_fmadd_ps(
                                        _mm256_loadu_ps(row.add(c * 8)),
                                        vx8,
                                        acc8[c],
                                    );
                                }
                                if tail4_d {
                                    acc4 = _mm_fmadd_ps(
                                        _mm_loadu_ps(row.add(v8_d * 8)),
                                        _mm_set1_ps(xk),
                                        acc4,
                                    );
                                }
                            }
                        }
                        let st_off = MON_STATIC_IDX.len();
                        for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx8 = _mm256_set1_ps(xk);
                            let row = wp.add((st_off + i) * d_mon);
                            for c in 0..v8_d {
                                acc8[c] = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(row.add(c * 8)),
                                    vx8,
                                    acc8[c],
                                );
                            }
                            if tail4_d {
                                acc4 = _mm_fmadd_ps(
                                    _mm_loadu_ps(row.add(v8_d * 8)),
                                    _mm_set1_ps(xk),
                                    acc4,
                                );
                            }
                        }
                        let dyn_off = st_off + MON_STATUS_IDX.len();
                        for (i, &k) in MON_DYN_IDX.iter().enumerate() {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx8 = _mm256_set1_ps(xk);
                            let row = wp.add((dyn_off + i) * d_mon);
                            for c in 0..v8_d {
                                acc8[c] = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(row.add(c * 8)),
                                    vx8,
                                    acc8[c],
                                );
                            }
                            if tail4_d {
                                acc4 = _mm_fmadd_ps(
                                    _mm_loadu_ps(row.add(v8_d * 8)),
                                    _mm_set1_ps(xk),
                                    acc4,
                                );
                            }
                        }
                    } else {
                        let bp = self.b_mon_pad.as_ptr();
                        for c in 0..v8_d {
                            acc8[c] = _mm256_loadu_ps(bp.add(c * 8));
                        }
                        if tail4_d {
                            acc4 = _mm_loadu_ps(bp.add(v8_d * 8));
                        }
                        let wp = self.w_mon_t.as_ptr();
                        for k in 0..self.mon_f {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx8 = _mm256_set1_ps(xk);
                            let row = wp.add(k * d_pad);
                            for c in 0..v8_d {
                                acc8[c] = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(row.add(c * 8)),
                                    vx8,
                                    acc8[c],
                                );
                            }
                            if tail4_d {
                                acc4 = _mm_fmadd_ps(
                                    _mm_loadu_ps(row.add(v8_d * 8)),
                                    _mm_set1_ps(xk),
                                    acc4,
                                );
                            }
                        }
                    }
                    let ep = enc.as_mut_ptr();
                    for c in 0..v8_d {
                        _mm256_storeu_ps(ep.add(c * 8), silu_f32x8(acc8[c]));
                    }
                    if tail4_d {
                        _mm_storeu_ps(ep.add(v8_d * 8), silu_f32x4_fma(acc4));
                    }
                }
                if sl == act {
                    e_act[..d_mon].copy_from_slice(&enc[..d_mon]);
                } else {
                    b_enc[n_b][..d_mon].copy_from_slice(&enc[..d_mon]);
                    n_b += 1;
                }
            }
            n_b_side[s] = n_b;

            if n_b == 1 {
                e_sum[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
                e_max[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
            } else if n_b == 2 {
                let b0p = b_enc[0].as_ptr();
                let b1p = b_enc[1].as_ptr();
                let sp = e_sum.as_mut_ptr();
                let mp = e_max.as_mut_ptr();
                for c in 0..v8_d {
                    let v0 = _mm256_loadu_ps(b0p.add(c * 8));
                    let v1 = _mm256_loadu_ps(b1p.add(c * 8));
                    _mm256_storeu_ps(sp.add(c * 8), _mm256_add_ps(v0, v1));
                    _mm256_storeu_ps(mp.add(c * 8), _mm256_max_ps(v0, v1));
                }
                if tail4_d {
                    let off = v8_d * 8;
                    let v0 = _mm_loadu_ps(b0p.add(off));
                    let v1 = _mm_loadu_ps(b1p.add(off));
                    _mm_storeu_ps(sp.add(off), _mm_add_ps(v0, v1));
                    _mm_storeu_ps(mp.add(off), _mm_max_ps(v0, v1));
                }
            }

            let dst = &mut side_x[s];
            dst[0..d_mon].copy_from_slice(&e_act[..d_mon]);
            dst[d_mon..2 * d_mon].copy_from_slice(&e_sum[..d_mon]);
            dst[2 * d_mon..3 * d_mon].copy_from_slice(&e_max[..d_mon]);
            dst[3 * d_mon..side_dim].copy_from_slice(&f.field[s][..self.fld_f]);
        }

        let mut xs_buf = [0.0f32; 256];
        let mut xd_buf = [0.0f32; 256];
        let mut lin_acc = 0.0f64;
        let has_lin = !self.w_lin.is_empty();
        for k in 0..side_dim {
            let x0 = *side_x[0].get_unchecked(k);
            let x1 = *side_x[1].get_unchecked(k);
            let xs = x0 + x1;
            let xd = x0 - x1;
            *xs_buf.get_unchecked_mut(k) = xs;
            *xd_buf.get_unchecked_mut(k) = xd;
            if has_lin && xd != 0.0 {
                lin_acc += (*self.w_lin.get_unchecked(k) as f64) * (xd as f64);
            }
        }

        // Layer 1 pass A (`a_acc`) and pass D (`d_acc`), using fused `bench1` rows when `max_nb <= 1`
        let mut a8 = [zero8; 16];
        let mut a4 = zero4;
        let b1p = self.b1_pad.as_ptr();
        for c in 0..v8_h1 {
            a8[c] = _mm256_loadu_ps(b1p.add(c * 8));
        }
        if tail4_h1 {
            a4 = _mm_loadu_ps(b1p.add(v8_h1 * 8));
        }
        let max_nb = n_b_side[0].max(n_b_side[1]);
        let dense_end = if max_nb >= 2 { 3 * d_mon } else { d_mon };
        let w1p = self.w1_plus_t.as_ptr();
        for k in 0..dense_end {
            let xs = *xs_buf.get_unchecked(k);
            if xs == 0.0 {
                continue;
            }
            let vs8 = _mm256_set1_ps(xs);
            let row = w1p.add(k * h1_pad);
            for c in 0..v8_h1 {
                a8[c] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c * 8)), vs8, a8[c]);
            }
            if tail4_h1 {
                a4 = _mm_fmadd_ps(_mm_loadu_ps(row.add(v8_h1 * 8)), _mm_set1_ps(xs), a4);
            }
        }
        if max_nb == 1 {
            let w1pb = self.w1_plus_bench1_t.as_ptr();
            for k in 0..d_mon {
                let xs = *xs_buf.get_unchecked(d_mon + k);
                if xs == 0.0 {
                    continue;
                }
                let vs8 = _mm256_set1_ps(xs);
                let row = w1pb.add(k * h1_pad);
                for c in 0..v8_h1 {
                    a8[c] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c * 8)), vs8, a8[c]);
                }
                if tail4_h1 {
                    a4 = _mm_fmadd_ps(_mm_loadu_ps(row.add(v8_h1 * 8)), _mm_set1_ps(xs), a4);
                }
            }
        }
        for k in (3 * d_mon)..side_dim {
            let xs = *xs_buf.get_unchecked(k);
            if xs == 0.0 {
                continue;
            }
            let vs8 = _mm256_set1_ps(xs);
            let row = w1p.add(k * h1_pad);
            for c in 0..v8_h1 {
                a8[c] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c * 8)), vs8, a8[c]);
            }
            if tail4_h1 {
                a4 = _mm_fmadd_ps(_mm_loadu_ps(row.add(v8_h1 * 8)), _mm_set1_ps(xs), a4);
            }
        }

        let mut d8 = [zero8; 16];
        let mut d4 = zero4;
        let w1m = self.w1_minus_t.as_ptr();
        for k in 0..dense_end {
            let xd = *xd_buf.get_unchecked(k);
            if xd == 0.0 {
                continue;
            }
            let vd8 = _mm256_set1_ps(xd);
            let row = w1m.add(k * h1_pad);
            for c in 0..v8_h1 {
                d8[c] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c * 8)), vd8, d8[c]);
            }
            if tail4_h1 {
                d4 = _mm_fmadd_ps(_mm_loadu_ps(row.add(v8_h1 * 8)), _mm_set1_ps(xd), d4);
            }
        }
        if max_nb == 1 {
            let w1mb = self.w1_minus_bench1_t.as_ptr();
            for k in 0..d_mon {
                let xd = *xd_buf.get_unchecked(d_mon + k);
                if xd == 0.0 {
                    continue;
                }
                let vd8 = _mm256_set1_ps(xd);
                let row = w1mb.add(k * h1_pad);
                for c in 0..v8_h1 {
                    d8[c] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c * 8)), vd8, d8[c]);
                }
                if tail4_h1 {
                    d4 = _mm_fmadd_ps(_mm_loadu_ps(row.add(v8_h1 * 8)), _mm_set1_ps(xd), d4);
                }
            }
        }
        for k in (3 * d_mon)..side_dim {
            let xd = *xd_buf.get_unchecked(k);
            if xd == 0.0 {
                continue;
            }
            let vd8 = _mm256_set1_ps(xd);
            let row = w1m.add(k * h1_pad);
            for c in 0..v8_h1 {
                d8[c] = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(c * 8)), vd8, d8[c]);
            }
            if tail4_h1 {
                d4 = _mm_fmadd_ps(_mm_loadu_ps(row.add(v8_h1 * 8)), _mm_set1_ps(xd), d4);
            }
        }

        let mut h01 = [0.0f32; 128];
        let mut h10 = [0.0f32; 128];
        let h01p = h01.as_mut_ptr();
        let h10p = h10.as_mut_ptr();
        for c in 0..v8_h1 {
            _mm256_storeu_ps(h01p.add(c * 8), silu_f32x8(_mm256_add_ps(a8[c], d8[c])));
            _mm256_storeu_ps(h10p.add(c * 8), silu_f32x8(_mm256_sub_ps(a8[c], d8[c])));
        }
        if tail4_h1 {
            let off = v8_h1 * 8;
            _mm_storeu_ps(h01p.add(off), silu_f32x4_fma(_mm_add_ps(a4, d4)));
            _mm_storeu_ps(h10p.add(off), silu_f32x4_fma(_mm_sub_ps(a4, d4)));
        }

        // Layer 2
        let mut u01_8 = [zero8; 8];
        let mut u10_8 = [zero8; 8];
        let mut u01_4 = zero4;
        let mut u10_4 = zero4;
        let b2p = self.b2_pad.as_ptr();
        for c in 0..v8_h2 {
            let vb = _mm256_loadu_ps(b2p.add(c * 8));
            u01_8[c] = vb;
            u10_8[c] = vb;
        }
        if tail4_h2 {
            let vb = _mm_loadu_ps(b2p.add(v8_h2 * 8));
            u01_4 = vb;
            u10_4 = vb;
        }
        let w2p = self.w2_t.as_ptr();
        for k in 0..h1 {
            let s01 = *h01.get_unchecked(k);
            let s10 = *h10.get_unchecked(k);
            let v01_8 = _mm256_set1_ps(s01);
            let v10_8 = _mm256_set1_ps(s10);
            let row = w2p.add(k * h2_pad);
            for c in 0..v8_h2 {
                let vw = _mm256_loadu_ps(row.add(c * 8));
                u01_8[c] = _mm256_fmadd_ps(vw, v01_8, u01_8[c]);
                u10_8[c] = _mm256_fmadd_ps(vw, v10_8, u10_8[c]);
            }
            if tail4_h2 {
                let vw = _mm_loadu_ps(row.add(v8_h2 * 8));
                u01_4 = _mm_fmadd_ps(vw, _mm_set1_ps(s01), u01_4);
                u10_4 = _mm_fmadd_ps(vw, _mm_set1_ps(s10), u10_4);
            }
        }
        let mut u01_buf = [0.0f32; 64];
        let mut u10_buf = [0.0f32; 64];
        let u01p = u01_buf.as_mut_ptr();
        let u10p = u10_buf.as_mut_ptr();
        for c in 0..v8_h2 {
            _mm256_storeu_ps(u01p.add(c * 8), silu_f32x8(u01_8[c]));
            _mm256_storeu_ps(u10p.add(c * 8), silu_f32x8(u10_8[c]));
        }
        if tail4_h2 {
            let off = v8_h2 * 8;
            _mm_storeu_ps(u01p.add(off), silu_f32x4_fma(u01_4));
            _mm_storeu_ps(u10p.add(off), silu_f32x4_fma(u10_4));
        }
        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..h2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (*u01_buf.get_unchecked(r) as f64);
            out10 += wo * (*u10_buf.get_unchecked(r) as f64);
        }
        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    /// Pure baseline SSE2 4-lane kernel (zero SSE4.1/AVX instructions; 100% SIGILL-safe on all x86-64,
    /// with `mon_static` reuse, fused `bench1` Layer-1 fast path, vectorized SiLU, 0-ULP antisymmetry).
    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    unsafe fn eval_features_x86_sse2(
        &self,
        f: &VnetFeatures,
        mon_static: Option<(&[[[f32; 28]; 3]; 2], [[bool; 3]; 2])>,
    ) -> f64 {
        use core::arch::x86_64::*;

        #[inline(always)]
        unsafe fn silu_f32x4_sse2(x: __m128) -> __m128 {
            let neg_x = _mm_sub_ps(_mm_setzero_ps(), x);
            let xc = _mm_min_ps(
                _mm_max_ps(neg_x, _mm_set1_ps(-87.3)),
                _mm_set1_ps(88.7),
            );
            // Pure SSE2 round-to-nearest-even (no SSE4.1 `_mm_round_ps`!).
            let ni = _mm_cvtps_epi32(_mm_mul_ps(xc, _mm_set1_ps(std::f32::consts::LOG2_E)));
            let n = _mm_cvtepi32_ps(ni);
            let r = _mm_sub_ps(xc, _mm_mul_ps(n, _mm_set1_ps(std::f32::consts::LN_2)));
            let mut p = _mm_add_ps(
                _mm_mul_ps(r, _mm_set1_ps(0.008333334)),
                _mm_set1_ps(0.041666668),
            );
            p = _mm_add_ps(_mm_mul_ps(r, p), _mm_set1_ps(0.16666667));
            p = _mm_add_ps(_mm_mul_ps(r, p), _mm_set1_ps(0.5));
            p = _mm_add_ps(_mm_mul_ps(r, p), _mm_set1_ps(1.0));
            p = _mm_add_ps(_mm_mul_ps(r, p), _mm_set1_ps(1.0));
            let pow2 = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(
                ni,
                _mm_set1_epi32(127),
            )));
            let denom = _mm_add_ps(_mm_set1_ps(1.0), _mm_mul_ps(p, pow2));
            _mm_div_ps(x, denom)
        }

        let d_mon = self.d_mon;
        let h1 = self.h1;
        let h2 = self.h2;
        let side_dim = self.side_dim();
        let d_pad = self.d_mon_pad;
        let h1_pad = self.h1_pad;
        let h2_pad = self.h2_pad;
        let v_dmon = d_pad / 4;
        let v_h1 = h1_pad / 4;
        let v_h2 = h2_pad / 4;

        debug_assert!(v_dmon <= 16 && v_h1 <= 32 && v_h2 <= 16 && side_dim <= 256);
        let mut side_x = [[0.0f32; 256]; 2];
        let mut n_b_side = [0usize; 2];
        let zero = _mm_setzero_ps();
        let use_reord = !self.w_mon_reord_t.is_empty() && (d_mon == 28 || d_mon == 16);

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; 64];
            let mut e_sum = [0.0f32; 64];
            let mut e_max = [0.0f32; 64];
            let mut b_enc = [[0.0f32; 64]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let is_rev = (f.rev_mask[s] & (1u8 << sl)) != 0;
                let mut enc = [0.0f32; 64];
                if !is_rev {
                    enc[..d_mon].copy_from_slice(&self.u_emb[..d_mon]);
                } else {
                    let mut acc = [zero; 16];
                    let x = &f.mon[s][sl][..self.mon_f];
                    if use_reord {
                        let wp = self.w_mon_reord_t.as_ptr();
                        if d_mon == 28 {
                            if let Some((acc_lut, _)) =
                                mon_static.filter(|(_, valid)| valid[s][sl])
                            {
                                let lp = acc_lut[s][sl].as_ptr();
                                for c in 0..v_dmon {
                                    acc[c] = _mm_loadu_ps(lp.add(c * 4));
                                }
                            } else {
                                let bp = self.b_mon_pad.as_ptr();
                                for c in 0..v_dmon {
                                    acc[c] = _mm_loadu_ps(bp.add(c * 4));
                                }
                                for (row_i, &k) in MON_STATIC_IDX.iter().enumerate() {
                                    let xk = *x.get_unchecked(k);
                                    if xk == 0.0 {
                                        continue;
                                    }
                                    let vx = _mm_set1_ps(xk);
                                    let row = wp.add(row_i * d_mon);
                                    for c in 0..v_dmon {
                                        acc[c] = _mm_add_ps(
                                            acc[c],
                                            _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vx),
                                        );
                                    }
                                }
                            }
                        } else {
                            let bp = self.b_mon_pad.as_ptr();
                            for c in 0..v_dmon {
                                acc[c] = _mm_loadu_ps(bp.add(c * 4));
                            }
                            for (row_i, &k) in MON_STATIC_IDX.iter().enumerate() {
                                let xk = *x.get_unchecked(k);
                                if xk == 0.0 {
                                    continue;
                                }
                                let vx = _mm_set1_ps(xk);
                                let row = wp.add(row_i * d_mon);
                                for c in 0..v_dmon {
                                    acc[c] = _mm_add_ps(
                                        acc[c],
                                        _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vx),
                                    );
                                }
                            }
                        }
                        let st_off = MON_STATIC_IDX.len();
                        for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx = _mm_set1_ps(xk);
                            let row = wp.add((st_off + i) * d_mon);
                            for c in 0..v_dmon {
                                acc[c] = _mm_add_ps(
                                    acc[c],
                                    _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vx),
                                );
                            }
                        }
                        let dyn_off = st_off + MON_STATUS_IDX.len();
                        for (i, &k) in MON_DYN_IDX.iter().enumerate() {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx = _mm_set1_ps(xk);
                            let row = wp.add((dyn_off + i) * d_mon);
                            for c in 0..v_dmon {
                                acc[c] = _mm_add_ps(
                                    acc[c],
                                    _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vx),
                                );
                            }
                        }
                    } else {
                        let bp = self.b_mon_pad.as_ptr();
                        for c in 0..v_dmon {
                            acc[c] = _mm_loadu_ps(bp.add(c * 4));
                        }
                        let wp = self.w_mon_t.as_ptr();
                        for k in 0..self.mon_f {
                            let xk = *x.get_unchecked(k);
                            if xk == 0.0 {
                                continue;
                            }
                            let vx = _mm_set1_ps(xk);
                            let row = wp.add(k * d_pad);
                            for c in 0..v_dmon {
                                acc[c] = _mm_add_ps(
                                    acc[c],
                                    _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vx),
                                );
                            }
                        }
                    }
                    let ep = enc.as_mut_ptr();
                    for c in 0..v_dmon {
                        _mm_storeu_ps(ep.add(c * 4), silu_f32x4_sse2(acc[c]));
                    }
                }
                if sl == act {
                    e_act[..d_mon].copy_from_slice(&enc[..d_mon]);
                } else {
                    b_enc[n_b][..d_mon].copy_from_slice(&enc[..d_mon]);
                    n_b += 1;
                }
            }
            n_b_side[s] = n_b;

            if n_b == 1 {
                e_sum[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
                e_max[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
            } else if n_b == 2 {
                let b0p = b_enc[0].as_ptr();
                let b1p = b_enc[1].as_ptr();
                let sp = e_sum.as_mut_ptr();
                let mp = e_max.as_mut_ptr();
                for c in 0..v_dmon {
                    let v0 = _mm_loadu_ps(b0p.add(c * 4));
                    let v1 = _mm_loadu_ps(b1p.add(c * 4));
                    _mm_storeu_ps(sp.add(c * 4), _mm_add_ps(v0, v1));
                    _mm_storeu_ps(mp.add(c * 4), _mm_max_ps(v0, v1));
                }
            }

            let dst = &mut side_x[s];
            dst[0..d_mon].copy_from_slice(&e_act[..d_mon]);
            dst[d_mon..2 * d_mon].copy_from_slice(&e_sum[..d_mon]);
            dst[2 * d_mon..3 * d_mon].copy_from_slice(&e_max[..d_mon]);
            dst[3 * d_mon..side_dim].copy_from_slice(&f.field[s][..self.fld_f]);
        }

        let mut xs_buf = [0.0f32; 256];
        let mut xd_buf = [0.0f32; 256];
        let mut lin_acc = 0.0f64;
        let has_lin = !self.w_lin.is_empty();
        for k in 0..side_dim {
            let x0 = *side_x[0].get_unchecked(k);
            let x1 = *side_x[1].get_unchecked(k);
            let xs = x0 + x1;
            let xd = x0 - x1;
            *xs_buf.get_unchecked_mut(k) = xs;
            *xd_buf.get_unchecked_mut(k) = xd;
            if has_lin && xd != 0.0 {
                lin_acc += (*self.w_lin.get_unchecked(k) as f64) * (xd as f64);
            }
        }

        let mut a_acc = [zero; 32];
        let b1p = self.b1_pad.as_ptr();
        for c in 0..v_h1 {
            a_acc[c] = _mm_loadu_ps(b1p.add(c * 4));
        }
        let max_nb = n_b_side[0].max(n_b_side[1]);
        let dense_end = if max_nb >= 2 { 3 * d_mon } else { d_mon };
        let w1p = self.w1_plus_t.as_ptr();
        for k in 0..dense_end {
            let xs = *xs_buf.get_unchecked(k);
            if xs == 0.0 {
                continue;
            }
            let vs = _mm_set1_ps(xs);
            let row = w1p.add(k * h1_pad);
            for c in 0..v_h1 {
                a_acc[c] = _mm_add_ps(a_acc[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vs));
            }
        }
        if max_nb == 1 {
            let w1pb = self.w1_plus_bench1_t.as_ptr();
            for k in 0..d_mon {
                let xs = *xs_buf.get_unchecked(d_mon + k);
                if xs == 0.0 {
                    continue;
                }
                let vs = _mm_set1_ps(xs);
                let row = w1pb.add(k * h1_pad);
                for c in 0..v_h1 {
                    a_acc[c] =
                        _mm_add_ps(a_acc[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vs));
                }
            }
        }
        for k in (3 * d_mon)..side_dim {
            let xs = *xs_buf.get_unchecked(k);
            if xs == 0.0 {
                continue;
            }
            let vs = _mm_set1_ps(xs);
            let row = w1p.add(k * h1_pad);
            for c in 0..v_h1 {
                a_acc[c] = _mm_add_ps(a_acc[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vs));
            }
        }

        let mut d_acc = [zero; 32];
        let w1m = self.w1_minus_t.as_ptr();
        for k in 0..dense_end {
            let xd = *xd_buf.get_unchecked(k);
            if xd == 0.0 {
                continue;
            }
            let vd = _mm_set1_ps(xd);
            let row = w1m.add(k * h1_pad);
            for c in 0..v_h1 {
                d_acc[c] = _mm_add_ps(d_acc[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vd));
            }
        }
        if max_nb == 1 {
            let w1mb = self.w1_minus_bench1_t.as_ptr();
            for k in 0..d_mon {
                let xd = *xd_buf.get_unchecked(d_mon + k);
                if xd == 0.0 {
                    continue;
                }
                let vd = _mm_set1_ps(xd);
                let row = w1mb.add(k * h1_pad);
                for c in 0..v_h1 {
                    d_acc[c] =
                        _mm_add_ps(d_acc[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vd));
                }
            }
        }
        for k in (3 * d_mon)..side_dim {
            let xd = *xd_buf.get_unchecked(k);
            if xd == 0.0 {
                continue;
            }
            let vd = _mm_set1_ps(xd);
            let row = w1m.add(k * h1_pad);
            for c in 0..v_h1 {
                d_acc[c] = _mm_add_ps(d_acc[c], _mm_mul_ps(_mm_loadu_ps(row.add(c * 4)), vd));
            }
        }

        let mut h01 = [0.0f32; 128];
        let mut h10 = [0.0f32; 128];
        let h01p = h01.as_mut_ptr();
        let h10p = h10.as_mut_ptr();
        for c in 0..v_h1 {
            _mm_storeu_ps(h01p.add(c * 4), silu_f32x4_sse2(_mm_add_ps(a_acc[c], d_acc[c])));
            _mm_storeu_ps(h10p.add(c * 4), silu_f32x4_sse2(_mm_sub_ps(a_acc[c], d_acc[c])));
        }

        let mut u01_acc = [zero; 16];
        let mut u10_acc = [zero; 16];
        let b2p = self.b2_pad.as_ptr();
        for c in 0..v_h2 {
            let vb = _mm_loadu_ps(b2p.add(c * 4));
            u01_acc[c] = vb;
            u10_acc[c] = vb;
        }
        let w2p = self.w2_t.as_ptr();
        for k in 0..h1 {
            let v01 = _mm_set1_ps(*h01.get_unchecked(k));
            let v10 = _mm_set1_ps(*h10.get_unchecked(k));
            let row = w2p.add(k * h2_pad);
            for c in 0..v_h2 {
                let vw = _mm_loadu_ps(row.add(c * 4));
                u01_acc[c] = _mm_add_ps(u01_acc[c], _mm_mul_ps(vw, v01));
                u10_acc[c] = _mm_add_ps(u10_acc[c], _mm_mul_ps(vw, v10));
            }
        }
        let mut u01_buf = [0.0f32; 64];
        let mut u10_buf = [0.0f32; 64];
        let u01p = u01_buf.as_mut_ptr();
        let u10p = u10_buf.as_mut_ptr();
        for c in 0..v_h2 {
            _mm_storeu_ps(u01p.add(c * 4), silu_f32x4_sse2(u01_acc[c]));
            _mm_storeu_ps(u10p.add(c * 4), silu_f32x4_sse2(u10_acc[c]));
        }
        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..h2 {
            let wo = *self.w_out.get_unchecked(r) as f64;
            out01 += wo * (*u01_buf.get_unchecked(r) as f64);
            out10 += wo * (*u10_buf.get_unchecked(r) as f64);
        }
        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_acc + res;
        antisym_sigmoid(z)
    }

    #[cfg(any(
        test,
        all(
            not(target_arch = "aarch64"),
            not(target_arch = "x86_64"),
            not(all(target_arch = "wasm32", target_feature = "simd128"))
        )
    ))]
    #[allow(dead_code)]
    fn eval_features_scalar(&self, f: &VnetFeatures) -> f64 {
        let d_mon = self.d_mon;
        let h1 = self.h1;
        let h2 = self.h2;
        let side_dim = self.side_dim();

        debug_assert!(d_mon <= 64 && h1 <= 128 && h2 <= 64 && side_dim <= 256);
        let mut side_x = [[0.0f32; 256]; 2];

        for s in 0..2 {
            let act = f.active_idx[s] as usize;
            let mut e_act = [0.0f32; 64];
            let mut e_sum = [0.0f32; 64];
            let mut e_max = [0.0f32; 64];

            // Collect up to 2 alive bench encodings first so `sum` & `max` are 0-ULP invariant
            let mut b_enc = [[0.0f32; 64]; 2];
            let mut n_b = 0usize;

            for sl in 0..3 {
                if (f.alive_mask[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let is_rev = (f.rev_mask[s] & (1u8 << sl)) != 0;
                let mut enc = [0.0f32; 64];
                if !is_rev {
                    enc[..d_mon].copy_from_slice(&self.u_emb[..d_mon]);
                } else {
                    let x = &f.mon[s][sl][..self.mon_f];
                    for d in 0..d_mon {
                        let row = &self.w_mon[d * self.mon_f..(d + 1) * self.mon_f];
                        enc[d] = silu_f32(self.b_mon[d] + dot_f32(row, x));
                    }
                }
                if sl == act {
                    e_act[..d_mon].copy_from_slice(&enc[..d_mon]);
                } else {
                    b_enc[n_b][..d_mon].copy_from_slice(&enc[..d_mon]);
                    n_b += 1;
                }
            }

            if n_b == 1 {
                e_sum[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
                e_max[..d_mon].copy_from_slice(&b_enc[0][..d_mon]);
            } else if n_b == 2 {
                for d in 0..d_mon {
                    // Both `+` and `max` are strictly commutative in IEEE-754!
                    e_sum[d] = b_enc[0][d] + b_enc[1][d];
                    e_max[d] = b_enc[0][d].max(b_enc[1][d]);
                }
            }

            let dst = &mut side_x[s];
            dst[0..d_mon].copy_from_slice(&e_act[..d_mon]);
            dst[d_mon..2 * d_mon].copy_from_slice(&e_sum[..d_mon]);
            dst[2 * d_mon..3 * d_mon].copy_from_slice(&e_max[..d_mon]);
            dst[3 * d_mon..side_dim].copy_from_slice(&f.field[s][..self.fld_f]);
        }

        // Exact 0-ULP Siamese decomposition:
        //   x_sum(swap) == x_sum (commutative `+`), x_diff(swap) == -x_diff
        //   => a(swap) == a, d(swap) == -d => h01(swap) == h10 bit-for-bit!
        let mut x_sum = [0.0f32; 256];
        let mut x_diff = [0.0f32; 256];
        for i in 0..side_dim {
            x_sum[i] = side_x[0][i] + side_x[1][i];
            x_diff[i] = side_x[0][i] - side_x[1][i];
        }

        let xs = &x_sum[..side_dim];
        let xd = &x_diff[..side_dim];
        let mut h01 = [0.0f32; 128];
        let mut h10 = [0.0f32; 128];
        for r in 0..h1 {
            let wp = &self.w1_plus[r * side_dim..(r + 1) * side_dim];
            let wm = &self.w1_minus[r * side_dim..(r + 1) * side_dim];
            let a = self.b1[r] + dot_f32(wp, xs);
            let d = dot_f32(wm, xd);
            h01[r] = silu_f32(a + d);
            h10[r] = silu_f32(a - d);
        }

        let h01s = &h01[..h1];
        let h10s = &h10[..h1];
        let mut out01 = 0.0f64;
        let mut out10 = 0.0f64;
        for r in 0..h2 {
            let row = &self.w2[r * h1..(r + 1) * h1];
            let u01 = silu_f32(self.b2[r] + dot_f32(row, h01s)) as f64;
            let u10 = silu_f32(self.b2[r] + dot_f32(row, h10s)) as f64;
            let wo = self.w_out[r] as f64;
            out01 += wo * u01;
            out10 += wo * u10;
        }

        let lin_z = if self.w_lin.is_empty() {
            0.0f64
        } else {
            dot_f32(&self.w_lin, xd) as f64
        };
        let raw_res = out01 - out10;
        let rm = (self.res_max as f64).max(1e-6);
        let res = rm * (raw_res / rm).tanh();
        let z = (self.base_scale as f64) * (f.s0_logit as f64) + lin_z + res;
        antisym_sigmoid(z)
    }
}

thread_local! {
    static VNET_FEAT_SCRATCH: std::cell::RefCell<VnetFeatures> =
        const { std::cell::RefCell::new(VnetFeatures::ZERO) };
}

/// Evaluate static `V_net` directly on `(state, info, revealed_mask)` without resolving pending switches.
#[inline]
pub fn eval_vnet_static_with_weights_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    weights: &VnetWeights,
    lut: Option<&VnetWorldLut>,
) -> f64 {
    eval_vnet_static_with_weights_lut_phys(state, info, revealed_mask, weights, lut, None)
}

#[inline]
pub(crate) fn eval_vnet_static_with_weights_lut_phys(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    weights: &VnetWeights,
    lut: Option<&VnetWorldLut>,
    precomp_phys: Option<(f64, f64, f64)>,
) -> f64 {
    match state.winner() {
        Winner::P1 => return 1.0,
        Winner::P2 => return 0.0,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    if let Some(ref v10) = weights.v10 {
        return crate::leaf_v10::eval_v10_with_lut_phys(
            state,
            info,
            revealed_mask,
            v10,
            lut,
            precomp_phys,
        );
    }
    let has_bound_static = lut.map_or(false, |l| {
        l.mon_static_tag != 0 && l.mon_static_tag == weights.weights_tag
    });
    let eff_phys = if precomp_phys.is_some() {
        precomp_phys
    } else if weights.use_a1_base {
        Some(eval_physics_a1_for_vnet_with_lut(
            state,
            info,
            revealed_mask,
            lut.map(|l| &l.phys_lut),
        ))
    } else {
        None
    };
    VNET_FEAT_SCRATCH.with(|cell| {
        let mut feats = cell.borrow_mut();
        let static_valid = extract_vnet_features_into_shared(
            state,
            info,
            revealed_mask,
            lut,
            has_bound_static,
            eff_phys,
            &mut feats,
            None,
        );
        if let Some(l) = lut.filter(|_| has_bound_static) {
            weights.eval_features_with_static(
                &feats,
                Some((&l.mon_static_acc, static_valid)),
                Some((&l.mon_static_acc_h, static_valid)),
                Some((&l.mon_static_acc_h16, static_valid)),
            )
        } else {
            weights.eval_features(&feats)
        }
    })
}

/// Exact `0-ULP` antisymmetric & row/col-permutation-invariant `2×2` zero-sum game value in `[0, 1]`.
#[inline]
fn solve_2x2_zero_sum_0ulp(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let r0_min = a.min(b);
    let r1_min = c.min(d);
    let max_min = r0_min.max(r1_min);
    let c0_max = a.max(c);
    let c1_max = b.max(d);
    let min_max = c0_max.min(c1_max);
    if max_min >= min_max {
        // Pure saddle point: exact 0-ULP antisymmetric (`1 - max_min` when swapped!).
        return if max_min == min_max {
            max_min
        } else {
            0.5 * (max_min + min_max)
        };
    }
    // Strictly mixed 2×2 Nash centered at 0.5 for exact 0-ULP side-antisymmetry & row/col invariance:
    // Swap sides: `(x,y,z,w) -> (-x,-z,-y,-w)` preserves numerator & negates denominator bit-for-bit!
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

fn eval_vnet_resolving_switches_depth(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    weights: &VnetWeights,
    lut: Option<&VnetWorldLut>,
    depth: u8,
) -> f64 {
    match state.winner() {
        Winner::P1 => return 1.0,
        Winner::P2 => return 0.0,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    let ph = state.phase();
    if ph == Phase::Normal || ph == Phase::Done || depth >= 2 {
        return eval_vnet_static_with_weights_lut(state, info, revealed_mask, weights, lut);
    }
    let sw0 = matches!(
        ph,
        Phase::ForceSwitchP1 | Phase::ForceSwitchBoth | Phase::BatonPassP1
    );
    let sw1 = matches!(
        ph,
        Phase::ForceSwitchP2 | Phase::ForceSwitchBoth | Phase::BatonPassP2
    );
    if !sw0 && !sw1 {
        return eval_vnet_static_with_weights_lut(state, info, revealed_mask, weights, lut);
    }

    let m0 = if sw0 {
        legal_actions(state, info, 0)
    } else {
        gen2_castle_engine::ActionMask(0)
    };
    let m1 = if sw1 {
        legal_actions(state, info, 1)
    } else {
        gen2_castle_engine::ActionMask(0)
    };
    let n0 = m0.count().min(2);
    let n1 = m1.count().min(2);

    // Guard unrevealed-bench invariance: only resolve switches if every legal target slot is revealed.
    for i in 0..n0 {
        let act = m0.nth(i);
        if act.is_switch() && (revealed_mask[0] & (1u8 << act.switch_target())) == 0 {
            return eval_vnet_static_with_weights_lut(state, info, revealed_mask, weights, lut);
        }
    }
    for j in 0..n1 {
        let act = m1.nth(j);
        if act.is_switch() && (revealed_mask[1] & (1u8 << act.switch_target())) == 0 {
            return eval_vnet_static_with_weights_lut(state, info, revealed_mask, weights, lut);
        }
    }

    let eval_next = |a0: Action, a1: Action| -> f64 {
        let mut sim = *state;
        let mut rng = FastRng::new(0);
        step_noop(&mut sim, info, [a0, a1], &mut rng);
        eval_vnet_resolving_switches_depth(&sim, info, revealed_mask, weights, lut, depth + 1)
    };

    if sw0 && !sw1 && n0 > 0 {
        let mut best = f64::NEG_INFINITY;
        for i in 0..n0 {
            let v = eval_next(m0.nth(i), Action::PASS);
            if v > best {
                best = v;
            }
        }
        return best;
    }
    if sw1 && !sw0 && n1 > 0 {
        let mut best = f64::INFINITY;
        for j in 0..n1 {
            let v = eval_next(Action::PASS, m1.nth(j));
            if v < best {
                best = v;
            }
        }
        return best;
    }
    if sw0 && sw1 && n0 > 0 && n1 > 0 {
        let mut mat = [[0.5f64; 2]; 2];
        for i in 0..n0 {
            for j in 0..n1 {
                mat[i][j] = eval_next(m0.nth(i), m1.nth(j));
            }
        }
        return match (n0, n1) {
            (1, 1) => mat[0][0],
            (1, _) => mat[0][0].min(mat[0][1]),
            (_, 1) => mat[0][0].max(mat[1][0]),
            _ => solve_2x2_zero_sum_0ulp(mat[0][0], mat[0][1], mat[1][0], mat[1][1]),
        };
    }
    eval_vnet_static_with_weights_lut(state, info, revealed_mask, weights, lut)
}

/// Evaluate `V_net` on `(state, info, revealed_mask)` with supplied weights & optional LUT,
/// resolving pending `ForceSwitch` / `BatonPass` phases via exact `0-ULP` `<= 2×2` minimax.
#[inline]
pub fn eval_vnet_with_weights_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    weights: &VnetWeights,
    lut: Option<&VnetWorldLut>,
) -> f64 {
    eval_vnet_resolving_switches_depth(state, info, revealed_mask, weights, lut, 0)
}

/// Evaluate `V_net` directly on `(state, info, revealed_mask)` with supplied weights.
pub fn eval_vnet_with_weights(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    weights: &VnetWeights,
) -> f64 {
    eval_vnet_with_weights_lut(state, info, revealed_mask, weights, None)
}

/// Embedded promoted default `V10.5` (`V105_M_rm30`, `G2CH0003` FP16, `84.5 KB`) weights.
pub const DEFAULT_VNET_BYTES: &[u8] = include_bytes!("weights/v9_g_rm30_lw05.g2ch");

static GLOBAL_VNET: OnceLock<RwLock<Option<Arc<VnetWeights>>>> = OnceLock::new();
static GLOBAL_VNET_ALT: OnceLock<RwLock<Option<Arc<VnetWeights>>>> = OnceLock::new();

fn global_vnet_cell() -> &'static RwLock<Option<Arc<VnetWeights>>> {
    GLOBAL_VNET.get_or_init(|| {
        if let Ok(path) = std::env::var("GEN2_CASTLE_VNET_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                if let Ok(w) = VnetWeights::from_file(Path::new(trimmed)) {
                    return RwLock::new(Some(Arc::new(w)));
                }
            }
        }
        let w = VnetWeights::from_bytes(DEFAULT_VNET_BYTES)
            .expect("embedded default V105_M_rm30 G2CH0003 weights must parse");
        RwLock::new(Some(Arc::new(w)))
    })
}

fn global_vnet_alt_cell() -> &'static RwLock<Option<Arc<VnetWeights>>> {
    GLOBAL_VNET_ALT.get_or_init(|| RwLock::new(None))
}

/// Install runtime `V_net` weights globally for `LeafKind::Vnet`.
pub fn set_global_vnet(weights: Option<VnetWeights>) {
    let mut guard = global_vnet_cell().write().expect("vnet lock");
    *guard = weights.map(Arc::new);
}

/// Install secondary runtime `V_net` weights globally for `LeafKind::VnetAlt` (in-process A/B H2H).
pub fn set_global_vnet_alt(weights: Option<VnetWeights>) {
    let mut guard = global_vnet_alt_cell().write().expect("vnet alt lock");
    *guard = weights.map(Arc::new);
}

/// Cheaply clone the currently installed global `Arc<VnetWeights>` (once per search root).
#[inline]
pub fn get_global_vnet_arc() -> Option<Arc<VnetWeights>> {
    global_vnet_cell().read().expect("vnet read").clone()
}

/// Cheaply clone the secondary `Arc<VnetWeights>` for `LeafKind::VnetAlt`.
#[inline]
pub fn get_global_vnet_alt_arc() -> Option<Arc<VnetWeights>> {
    global_vnet_alt_cell().read().expect("vnet alt read").clone()
}

/// Load runtime `V_net` weights from a `G2CV0001` or `G2CV0002` file into `LeafKind::Vnet`.
pub fn load_global_vnet_from_path(path: &Path) -> Result<(), String> {
    let w = VnetWeights::from_file(path)?;
    set_global_vnet(Some(w));
    Ok(())
}

/// Load secondary `V_net` weights from a `G2CV0001` or `G2CV0002` file into `LeafKind::VnetAlt`.
pub fn load_global_vnet_alt_from_path(path: &Path) -> Result<(), String> {
    let w = VnetWeights::from_file(path)?;
    set_global_vnet_alt(Some(w));
    Ok(())
}

/// Complete-info secondary `V_net` evaluation (`P1` POV).
#[inline]
pub fn eval_vnet_alt(state: &BattleState, info: &BattleStatic) -> f64 {
    match state.winner() {
        Winner::P1 => return 1.0,
        Winner::P2 => return 0.0,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    let guard = global_vnet_alt_cell().read().expect("vnet alt read");
    if let Some(ref w) = *guard {
        eval_vnet_with_weights(state, info, [0b111, 0b111], w)
    } else {
        eval_physics_detailed(state, info, [0b111, 0b111], false).value
    }
}

/// Evaluate global `V_net` (or fall back to `eval_s0_masked` if no weights loaded).
#[inline]
pub fn eval_vnet_masked(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
) -> f64 {
    match state.winner() {
        Winner::P1 => return 1.0,
        Winner::P2 => return 0.0,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    let guard = global_vnet_cell().read().expect("vnet read");
    if let Some(ref w) = *guard {
        eval_vnet_with_weights(state, info, revealed_mask, w)
    } else {
        eval_physics_detailed(state, info, revealed_mask, false).value
    }
}

/// Complete-info global `V_net` evaluation (`P1` POV).
#[inline]
pub fn eval_vnet(state: &BattleState, info: &BattleStatic) -> f64 {
    eval_vnet_masked(state, info, [0b111, 0b111])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{swap_battle_sides, swap_bench_slots};
    use gen2_castle_engine::dex_data::{
        item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK, TYPE_ICE,
    };
    use gen2_castle_engine::{init_battle, legal_actions, step_noop, BattleRng, Gen5Rng, MonStatic};

    fn mk(sp: &str, lv: u8, hp: u16, st: [u16; 5], mvs: &[&str], it: &str, hpt: u8) -> MonStatic {
        let mut mv = [0u8; 4];
        for (i, s) in mvs.iter().take(4).enumerate() {
            mv[i] = move_from_name(s).unwrap();
        }
        MonStatic::new(
            species_from_name(sp).unwrap(),
            lv,
            hp,
            st,
            mv,
            if it.is_empty() {
                ITEM_NONE
            } else {
                item_from_name(it).unwrap()
            },
            1,
            hpt,
            70,
            255,
        )
    }

    fn random_weights(seed: u64) -> VnetWeights {
        let mut rng = Gen5Rng::new(seed);
        let d_mon = 24;
        let h1 = 40;
        let h2 = 24;
        let side_dim = 3 * d_mon + FIELD_FEATS;
        let mut next_f = || -> f32 {
            let u = (rng.random(10_000) as f32 / 10_000.0) * 2.0 - 1.0;
            u * 0.15
        };
        let w_mon: Vec<f32> = (0..d_mon * MON_FEATS).map(|_| next_f()).collect();
        let b_mon: Vec<f32> = (0..d_mon).map(|_| next_f()).collect();
        let u_emb: Vec<f32> = (0..d_mon).map(|_| next_f()).collect();
        let w1_self: Vec<f32> = (0..h1 * side_dim).map(|_| next_f()).collect();
        let w1_opp: Vec<f32> = (0..h1 * side_dim).map(|_| next_f()).collect();
        let b1: Vec<f32> = (0..h1).map(|_| next_f()).collect();
        let w2: Vec<f32> = (0..h2 * h1).map(|_| next_f()).collect();
        let b2: Vec<f32> = (0..h2).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..h2).map(|_| next_f()).collect();
        VnetWeights::from_raw(
            d_mon, h1, h2, 1.0, 2.5, w_mon, b_mon, u_emb, &w1_self, &w1_opp, b1, w2, b2, w_out,
        )
        .unwrap()
    }

    #[test]
    fn vnet_0ulp_antisymmetry_bench_perm_and_unrevealed_invariance() {
        let t0 = [
            mk("Snorlax", 55, 292, [178, 128, 128, 178, 90], &["Double-Edge", "Earthquake", "Curse", "Rest"], "Leftovers", TYPE_DARK),
            mk("Zapdos", 50, 196, [136, 131, 171, 136, 146], &["Thunderbolt", "Hidden Power", "Rest", "Sleep Talk"], "Mint Berry", TYPE_ICE),
            mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf", "Ice Beam", "Spikes", "Explosion"], "Gold Berry", TYPE_DARK),
        ];
        let t1 = [
            mk("Raikou", 55, 215, [145, 139, 183, 166, 183], &["Thunderbolt", "Crunch", "Rest", "Sleep Talk"], "Leftovers", TYPE_ICE),
            mk("Skarmory", 50, 171, [131, 191, 91, 121, 121], &["Drill Peck", "Whirlwind", "Curse", "Rest"], "Miracle Berry", TYPE_DARK),
            mk("Gengar", 50, 166, [116, 111, 181, 126, 161], &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"], "Quick Claw", TYPE_DARK),
        ];
        let info = BattleStatic::new(t0, t1);
        let lut = VnetWorldLut::new(&info);
        let w = random_weights(42);
        let mut rng = Gen5Rng::new(999);
        let mut st = init_battle(&info, &mut rng);

        for _ply in 0..35 {
            let v = eval_vnet_with_weights(&st, &info, [0b111, 0b111], &w);
            let v_lut = eval_vnet_with_weights_lut(&st, &info, [0b111, 0b111], &w, Some(&lut));
            assert_eq!(
                v_lut.to_bits(),
                v.to_bits(),
                "0-ULP LUT parity failed: v={v} v_lut={v_lut}"
            );

            // 1. 0-ULP side antisymmetry
            let (sw_s, sw_i) = swap_battle_sides(&st, &info);
            let v_sw = eval_vnet_with_weights(&sw_s, &sw_i, [0b111, 0b111], &w);
            assert_eq!(
                v_sw.to_bits(),
                (1.0 - v).to_bits(),
                "0-ULP antisym failed: v={v} v_sw={v_sw}"
            );

            // 2. 0-ULP bench permutation invariance (side 0, side 1, both)
            let (b0_s, b0_i) = swap_bench_slots(&st, &info, 0);
            let (b1_s, b1_i) = swap_bench_slots(&st, &info, 1);
            let (bb_s, bb_i) = swap_bench_slots(&b0_s, &b0_i, 1);
            assert_eq!(eval_vnet_with_weights(&b0_s, &b0_i, [0b111, 0b111], &w).to_bits(), v.to_bits());
            assert_eq!(eval_vnet_with_weights(&b1_s, &b1_i, [0b111, 0b111], &w).to_bits(), v.to_bits());
            assert_eq!(eval_vnet_with_weights(&bb_s, &bb_i, [0b111, 0b111], &w).to_bits(), v.to_bits());

            // 3. 0-ULP unrevealed-bench invariance
            let mask = [1u8 << st.active_idx(0), 1u8 << st.active_idx(1)];
            let vm = eval_vnet_with_weights(&st, &info, mask, &w);
            let mut mut_s = st;
            let mut mut_teams = info.teams;
            let alt = mk("Magikarp", 50, 126, [61, 106, 66, 71, 131], &["Splash"], "", TYPE_DARK);
            for side in 0..2 {
                let act = st.active_idx(side);
                for sl in 0..3 {
                    if sl != act && mut_s.mons[side][sl].is_alive() {
                        mut_teams[side][sl] = alt;
                        mut_s.mons[side][sl].set_hp(5);
                        mut_s.mons[side][sl].set_status(Status::Frz);
                    }
                }
            }
            let mut_i = BattleStatic::new(mut_teams[0], mut_teams[1]);
            let vm2 = eval_vnet_with_weights(&mut_s, &mut_i, mask, &w);
            assert_eq!(vm.to_bits(), vm2.to_bits(), "0-ULP unrevealed failed");

            if st.winner() != Winner::Ongoing {
                break;
            }
            let m0 = legal_actions(&st, &info, 0);
            let m1 = legal_actions(&st, &info, 1);
            let a0 = if m0.is_empty() { gen2_castle_engine::Action::PASS } else { m0.nth(rng.random(m0.count() as u32) as usize) };
            let a1 = if m1.is_empty() { gen2_castle_engine::Action::PASS } else { m1.nth(rng.random(m1.count() as u32) as usize) };
            step_noop(&mut st, &info, [a0, a1], &mut rng);
        }
    }

    #[test]
    fn vnet_16_32_16_0ulp_antisym_bench_unrev_and_bound_lut() {
        let t0 = [
            mk("Snorlax", 55, 292, [178, 128, 128, 178, 90], &["Double-Edge", "Earthquake", "Curse", "Rest"], "Leftovers", TYPE_DARK),
            mk("Zapdos", 50, 196, [136, 131, 171, 136, 146], &["Thunderbolt", "Hidden Power", "Rest", "Sleep Talk"], "Mint Berry", TYPE_ICE),
            mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf", "Ice Beam", "Spikes", "Explosion"], "Gold Berry", TYPE_DARK),
        ];
        let t1 = [
            mk("Raikou", 55, 215, [145, 139, 183, 166, 183], &["Thunderbolt", "Crunch", "Rest", "Sleep Talk"], "Leftovers", TYPE_ICE),
            mk("Skarmory", 50, 171, [131, 191, 91, 121, 121], &["Drill Peck", "Whirlwind", "Curse", "Rest"], "Miracle Berry", TYPE_DARK),
            mk("Gengar", 50, 166, [116, 111, 181, 126, 161], &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"], "Quick Claw", TYPE_DARK),
        ];
        let info = BattleStatic::new(t0, t1);
        let mut rng = Gen5Rng::new(77);
        let d_mon = 16;
        let h1 = 32;
        let h2 = 16;
        let side_dim = 3 * d_mon + FIELD_FEATS;
        let mut next_f = || -> f32 {
            let u = (rng.random(10_000) as f32 / 10_000.0) * 2.0 - 1.0;
            u * 0.15
        };
        let w_mon: Vec<f32> = (0..d_mon * MON_FEATS).map(|_| next_f()).collect();
        let b_mon: Vec<f32> = (0..d_mon).map(|_| next_f()).collect();
        let u_emb: Vec<f32> = (0..d_mon).map(|_| next_f()).collect();
        let w1_self: Vec<f32> = (0..h1 * side_dim).map(|_| next_f()).collect();
        let w1_opp: Vec<f32> = (0..h1 * side_dim).map(|_| next_f()).collect();
        let b1: Vec<f32> = (0..h1).map(|_| next_f()).collect();
        let w2: Vec<f32> = (0..h2 * h1).map(|_| next_f()).collect();
        let b2: Vec<f32> = (0..h2).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..h2).map(|_| next_f()).collect();
        let w_lin: Vec<f32> = (0..side_dim).map(|_| next_f()).collect();
        let w = VnetWeights::from_raw_with_dims(
            d_mon, h1, h2, MON_FEATS, FIELD_FEATS, 0.85, 3.0,
            w_mon, b_mon, u_emb, &w1_self, &w1_opp, b1, w2, b2, w_out, w_lin,
        )
        .unwrap();
        let lut = VnetWorldLut::new_with_weights(&info, &w);
        let mut st = init_battle(&info, &mut rng);

        for _ply in 0..35 {
            let v = eval_vnet_with_weights(&st, &info, [0b111, 0b111], &w);
            let v_lut = eval_vnet_with_weights_lut(&st, &info, [0b111, 0b111], &w, Some(&lut));
            assert_eq!(v_lut.to_bits(), v.to_bits(), "16/32/16 0-ULP bound LUT parity failed");
            let (sw_s, sw_i) = swap_battle_sides(&st, &info);
            let v_sw = eval_vnet_with_weights(&sw_s, &sw_i, [0b111, 0b111], &w);
            assert_eq!(v_sw.to_bits(), (1.0 - v).to_bits(), "16/32/16 0-ULP antisym failed");
            let (b0_s, b0_i) = swap_bench_slots(&st, &info, 0);
            let (b1_s, b1_i) = swap_bench_slots(&st, &info, 1);
            assert_eq!(eval_vnet_with_weights(&b0_s, &b0_i, [0b111, 0b111], &w).to_bits(), v.to_bits());
            assert_eq!(eval_vnet_with_weights(&b1_s, &b1_i, [0b111, 0b111], &w).to_bits(), v.to_bits());
            if st.winner() != Winner::Ongoing {
                break;
            }
            let m0 = legal_actions(&st, &info, 0);
            let m1 = legal_actions(&st, &info, 1);
            let a0 = if m0.is_empty() { Action::PASS } else { m0.nth(rng.random(m0.count() as u32) as usize) };
            let a1 = if m1.is_empty() { Action::PASS } else { m1.nth(rng.random(m1.count() as u32) as usize) };
            step_noop(&mut st, &info, [a0, a1], &mut rng);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnet_x86_avx2_and_sse2_match_scalar_0ulp_antisym_and_mon_static() {
        let t0 = [
            mk("Snorlax", 55, 292, [178, 128, 128, 178, 90], &["Double-Edge", "Earthquake", "Curse", "Rest"], "Leftovers", TYPE_DARK),
            mk("Zapdos", 50, 196, [136, 131, 171, 136, 146], &["Thunderbolt", "Hidden Power", "Rest", "Sleep Talk"], "Mint Berry", TYPE_ICE),
            mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf", "Ice Beam", "Spikes", "Explosion"], "Gold Berry", TYPE_DARK),
        ];
        let t1 = [
            mk("Raikou", 55, 215, [145, 139, 183, 166, 183], &["Thunderbolt", "Crunch", "Rest", "Sleep Talk"], "Leftovers", TYPE_ICE),
            mk("Skarmory", 50, 171, [131, 191, 91, 121, 121], &["Drill Peck", "Whirlwind", "Curse", "Rest"], "Miracle Berry", TYPE_DARK),
            mk("Gengar", 50, 166, [116, 111, 181, 126, 161], &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"], "Quick Claw", TYPE_DARK),
        ];
        let info = BattleStatic::new(t0, t1);
        let w_arc = get_global_vnet_arc().expect("embedded default V9_G weights");
        let w = w_arc.as_ref();
        let lut = VnetWorldLut::new_with_weights(&info, w);
        let mut rng = Gen5Rng::new(2026);
        let st = init_battle(&info, &mut rng);

        // Exercise 3v3, 2v1, and 1v1 alive masks to hit dense, fused bench1, and 0-bench paths.
        let mut states = vec![st];
        let mut s21 = st;
        s21.mons[0][2].set_hp(0);
        s21.mons[1][1].set_hp(0);
        s21.mons[1][2].set_hp(0);
        states.push(s21);
        let mut s11 = s21;
        s11.mons[0][1].set_hp(0);
        states.push(s11);

        for s in states {
            let f = extract_vnet_features_with_lut(&s, &info, [0b111, 0b111], Some(&lut));
            let (sw_s, sw_i) = swap_battle_sides(&s, &info);
            let f_sw = extract_vnet_features(&sw_s, &sw_i, [0b111, 0b111]);
            let v_scalar = w.eval_features_scalar(&f);
            let v_disp = eval_vnet_with_weights(&s, &info, [0b111, 0b111], w);
            let v_lut = eval_vnet_with_weights_lut(&s, &info, [0b111, 0b111], w, Some(&lut));
            assert_eq!(v_lut.to_bits(), v_disp.to_bits(), "x86 0-ULP mon_static parity failed");
            assert!((v_disp - v_scalar).abs() < 1e-4, "disp={v_disp} scalar={v_scalar}");

            unsafe {
                let sse01: f64 = w.eval_features_x86_sse2(&f, None);
                let sse10: f64 = w.eval_features_x86_sse2(&f_sw, None);
                assert_eq!(sse10.to_bits(), (1.0f64 - sse01).to_bits(), "sse2 0-ULP antisym failed");
                assert!((sse01 - v_scalar).abs() < 1e-4, "sse2={sse01} scalar={v_scalar}");
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let avx01: f64 = w.eval_features_x86_avx2(&f, None);
                    let avx10: f64 = w.eval_features_x86_avx2(&f_sw, None);
                    assert_eq!(avx10.to_bits(), (1.0f64 - avx01).to_bits(), "avx2 0-ULP antisym failed");
                    assert!((avx01 - v_scalar).abs() < 1e-4, "avx2={avx01} scalar={v_scalar}");
                }
            }
        }
    }
}
