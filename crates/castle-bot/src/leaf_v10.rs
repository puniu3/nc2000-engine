//! Production `V10` (`G2CV0003`) Zero-ID Pair-Edge + Ally + Per-Move-Slot DeepSets leaf.
//!
//! Structural guarantees (enforced by construction & `leaf_audit` / unit tests):
//! - **0-ULP side antisymmetry**: `eval(swap(s, info)) == 1.0 - eval(s, info)` bit-for-bit.
//! - **0-ULP bench-permutation invariance**: bit-identical under any bench slot swap.
//! - **0-ULP unrevealed-bench invariance**: hidden bench specs never enter features or pooling.
//! - **0-ULP LUT parity**: `eval_with_lut == eval_without_lut` bit-for-bit.
//! - **Zero raw IDs**: no `species_id`, no `move_id`, no `item_id` (pure continuous mechanics).
//! - **Blazing ARMv8.2-A FP16 Batched GEMM (`6×24` / `6×16` `fmla.8h`) + vectorized `silu_f32x4`
//!   + fused projections + thread-local `V10Scratch` + `V10WorldLut` static caching**.

#![allow(clippy::needless_range_loop)]

use std::mem::MaybeUninit;

use gen2_castle_engine::dex_data::{
    type_is_physical, ItemKind, MoveEffect, ITEM_TABLE, MF_ALWAYS_HIT, MF_MULTIHIT_2,
    MF_MULTIHIT_2_5, MOVE_HIDDENPOWER, MOVE_NONE, MOVE_STRUGGLE, MOVE_TABLE, TYPE_ELECTRIC,
    TYPE_GRASS, TYPE_GROUND, TYPE_NONE, TYPE_POISON, TYPE_STEEL,
};
use gen2_castle_engine::state::{stat_idx, MonDyn, Status, NEUTRAL_BOOSTS_TC};
use gen2_castle_engine::step::exact_single_hit_bounds;
use gen2_castle_engine::{BattleState, BattleStatic};

use crate::leaf_net::{
    extract_vnet_features_into_shared, extract_vnet_field_clean_t0, f32_to_f16_bits,
    VnetExtractShared, VnetFeatures, VnetWorldLut, FIELD_FEATS, MON_DYN_IDX, MON_DYN_SELF_IDX,
    MON_FEATS, MON_SELF_FEATS, MON_STATIC_IDX, MON_STATUS_IDX,
};
use crate::physics::antisym_sigmoid;

pub const WEIGHT_MAGIC_G2C_V3: [u8; 8] = *b"G2CV0003";
/// Compact IEEE-754 FP16 payload variant of `G2CV0003` (identical 56-byte header, 2× smaller for WASM!).
pub const WEIGHT_MAGIC_G2C_V3_F16: [u8; 8] = *b"G2CH0003";
pub const V10_EDGE_FEATS: usize = 20;
pub const V10_MV_NUM: usize = 12;
pub const V10_MV_IN: usize = 30; // 12 num + 6 type + 8 eff + 4 sec
pub const V10_VOCAB_TYPE: usize = 18;
pub const V10_VOCAB_SLP: usize = 8;
pub const V10_VOCAB_EFF: usize = 68;
pub const V10_VOCAB_SEC: usize = 12;

pub const V10_MAX_D_MON: usize = 64;
pub const V10_MAX_D_EDGE: usize = 32;
pub const V10_MAX_D_ALLY: usize = 32;
pub const V10_MAX_D_EX: usize = 64;
pub const V10_MAX_D_MV: usize = 32;
pub const V10_MAX_H1: usize = 128;
pub const V10_MAX_H2: usize = 64;
pub const V10_MAX_PROJ: usize = 2 * V10_MAX_D_EDGE + 2 * V10_MAX_D_ALLY;
pub const V10_MAX_SIDE_DIM: usize = 3 * V10_MAX_D_MON + FIELD_FEATS;

/// Reordered `ex_mon` column layout (preserves exact `0-ULP` LUT parity across all fast paths!):
/// - `0..31`: `EX_STATIC_IDX` (31 world-static cols: `types[0..17]`, `emb_type[17..23]`, `hp_power[25]`, `max_hp[28]`, `hp_type_emb[31..37]`)
/// - `31..46`: `EX_DYN_META_IDX` (15 dynamic meta cols: `slp_t[23]`, `slp1[24]`, `has_hp_mv[26]`, `stolen[29]`, `bench_slp[30]`, `emb_slp[37..43]`, `item_src_oh[43..47]`)
/// - `46..46+2*d_mv`: `mv_sum` + `mv_max`
/// - `46+2*d_mv`: `raw_hp` (original col `27`)
const EX_STATIC_ORIG: [usize; 31] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22,
    25, 28,
    31, 32, 33, 34, 35, 36,
];
const EX_DYN_META_ORIG: [usize; 15] = [
    23, 24, 26, 29, 30,
    37, 38, 39, 40, 41, 42,
    43, 44, 45, 46,
];
const EX_RAW_HP_ORIG: usize = 27;

#[inline(always)]
fn sym_spe_log(sa: u32, se: u32) -> f32 {
    if sa > se {
        ((sa as f64 / se as f64).ln().min(1.5) / 1.5) as f32
    } else if se > sa {
        -((se as f64 / sa as f64).ln().min(1.5) / 1.5) as f32
    } else {
        0.0
    }
}

#[inline(always)]
#[allow(dead_code)]
fn silu_f32_scalar(x: f32) -> f32 {
    let xc = (-x).clamp(-87.3, 88.7);
    x / (1.0 + xc.exp())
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn silu_f32x4(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let neg_x = f32x4_neg(x);
    let xc = f32x4_min(f32x4_max(neg_x, f32x4_splat(-87.3)), f32x4_splat(88.7));
    let n = f32x4_nearest(f32x4_mul(xc, f32x4_splat(std::f32::consts::LOG2_E)));
    let r = f32x4_sub(xc, f32x4_mul(n, f32x4_splat(std::f32::consts::LN_2)));
    let mut p = f32x4_add(f32x4_splat(0.041666668), f32x4_mul(r, f32x4_splat(0.008333334)));
    p = f32x4_add(f32x4_splat(0.16666667), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(0.5), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, p));
    let ni = i32x4_trunc_sat_f32x4(n);
    let pow2 = i32x4_shl(i32x4_add(ni, i32x4_splat(127)), 23);
    let exp_neg = f32x4_mul(p, pow2);
    f32x4_div(x, f32x4_add(f32x4_splat(1.0), exp_neg))
}

#[inline(always)]
fn silu_slice_inplace(buf: &mut [f32], n_pad4: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let p = buf.as_mut_ptr();
        let mut i = 0usize;
        while i < n_pad4 {
            vst1q_f32(p.add(i), silu_f32x4(vld1q_f32(p.add(i))));
            i += 4;
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let p = buf.as_mut_ptr();
        let mut i = 0usize;
        while i < n_pad4 {
            v128_store(p.add(i) as *mut v128, silu_f32x4(v128_load(p.add(i) as *const v128)));
            i += 4;
        }
        return;
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for i in 0..n_pad4 {
            buf[i] = silu_f32_scalar(buf[i]);
        }
    }
}

#[inline(always)]
fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32], n: usize) {
    #[cfg(target_arch = "aarch64")]
    if (n & 3) == 0 {
        unsafe {
            use core::arch::aarch64::*;
            let xp = x.as_mut_ptr();
            let wp = w.as_ptr();
            let bp = b.as_ptr();
            let mut vsum = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < n {
                vsum = vaddq_f32(vsum, vld1q_f32(xp.add(i)));
                i += 4;
            }
            let mean = vaddvq_f32(vsum) / (n as f32);
            let vmean = vdupq_n_f32(mean);
            let mut vvar = vdupq_n_f32(0.0);
            i = 0;
            while i < n {
                let d = vsubq_f32(vld1q_f32(xp.add(i)), vmean);
                vst1q_f32(xp.add(i), d);
                vvar = vfmaq_f32(vvar, d, d);
                i += 4;
            }
            let inv_std = 1.0 / ((vaddvq_f32(vvar) / (n as f32)) + 1e-5).sqrt();
            let vinv = vdupq_n_f32(inv_std);
            i = 0;
            while i < n {
                let d = vld1q_f32(xp.add(i));
                let vw = vld1q_f32(wp.add(i));
                let vb = vld1q_f32(bp.add(i));
                vst1q_f32(xp.add(i), vfmaq_f32(vb, vmulq_f32(d, vinv), vw));
                i += 4;
            }
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if (n & 3) == 0 {
        unsafe {
            use core::arch::wasm32::*;
            let xp = x.as_mut_ptr();
            let wp = w.as_ptr();
            let bp = b.as_ptr();
            let mut vsum = f32x4_splat(0.0);
            let mut i = 0usize;
            while i < n {
                vsum = f32x4_add(vsum, v128_load(xp.add(i) as *const v128));
                i += 4;
            }
            let s0 = f32x4_extract_lane::<0>(vsum) + f32x4_extract_lane::<2>(vsum);
            let s1 = f32x4_extract_lane::<1>(vsum) + f32x4_extract_lane::<3>(vsum);
            let mean = (s0 + s1) / (n as f32);
            let vmean = f32x4_splat(mean);
            let mut vvar = f32x4_splat(0.0);
            i = 0;
            while i < n {
                let d = f32x4_sub(v128_load(xp.add(i) as *const v128), vmean);
                v128_store(xp.add(i) as *mut v128, d);
                vvar = f32x4_add(vvar, f32x4_mul(d, d));
                i += 4;
            }
            let v0 = f32x4_extract_lane::<0>(vvar) + f32x4_extract_lane::<2>(vvar);
            let v1 = f32x4_extract_lane::<1>(vvar) + f32x4_extract_lane::<3>(vvar);
            let inv_std = 1.0 / (((v0 + v1) / (n as f32)) + 1e-5).sqrt();
            let vinv = f32x4_splat(inv_std);
            i = 0;
            while i < n {
                let d = v128_load(xp.add(i) as *const v128);
                let vw = v128_load(wp.add(i) as *const v128);
                let vb = v128_load(bp.add(i) as *const v128);
                v128_store(
                    xp.add(i) as *mut v128,
                    f32x4_add(vb, f32x4_mul(f32x4_mul(d, vinv), vw)),
                );
                i += 4;
            }
            return;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += x[i];
    }
    let mean = sum / (n as f32);
    let mut var = 0.0f32;
    for i in 0..n {
        let d = x[i] - mean;
        x[i] = d;
        var += d * d;
    }
    let inv_std = 1.0 / ((var / (n as f32)) + 1e-5).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv_std * w[i] + b[i];
    }
}

#[inline(always)]
fn base_acc_prob(acc_idx: u8, always_hit: bool) -> f32 {
    if always_hit || acc_idx == 0 {
        return 1.0;
    }
    match acc_idx {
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
    }
}

#[inline]
fn move_acc_prob_f64(
    acc_idx: u8,
    always_hit: bool,
    acc_b: i8,
    eva_b: i8,
    def_bp: bool,
) -> f64 {
    if always_hit || acc_idx == 0 {
        return 1.0;
    }
    let base = base_acc_prob(acc_idx, false) as f64;
    let mut p = if acc_b == 0 && eva_b == 0 {
        base
    } else {
        let stage = (acc_b - eva_b).clamp(-6, 6);
        let mult = if stage >= 0 {
            (3.0 + stage as f64) / 3.0
        } else {
            3.0 / (3.0 - stage as f64)
        };
        (base * mult).clamp(0.1, 1.0)
    };
    if def_bp {
        p = (p - 20.0 / 256.0).max(1.0 / 256.0);
    }
    p
}

#[inline]
fn make_pair_state(state: &BattleState, s: usize, a: usize, opp: usize, e: usize) -> BattleState {
    let mut ps = *state;
    if a != state.active_idx(s) {
        ps.set_active_idx(s, a);
        ps.boosts_tc[s] = NEUTRAL_BOOSTS_TC;
        ps.active_vol[s] = 0;
        ps.sub_hp[s] = 0;
    }
    if e != state.active_idx(opp) {
        ps.set_active_idx(opp, e);
        ps.boosts_tc[opp] = NEUTRAL_BOOSTS_TC;
        ps.active_vol[opp] = 0;
        ps.sub_hp[opp] = 0;
    }
    ps
}

// =========================================================================
// ARMv8.2-A FP16 (`fmla.8h`) Batched GEMM & Single-Row GEMV Kernels
// =========================================================================
// All kernels use ONLY caller-saved NEON regs (`v0..v7`, `v16..v31`) with indexed
// element operands in `v0..v7` (zero callee-saved `d8..d15` spills!).
// Batched GEMM (`6×24`, `3×24`, `6×16`, `3×16`) reads each weight tile ONCE across
// up to 6 mons/pairs -> 6× lower L1d weight bandwidth and 100% peak FMA utilization!

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_accum_1(acc: *mut u16, w_row: *const u16, x_f32: f32, n_v8: usize) {
    let mut off = 0usize;
    while off + 2 <= n_v8 {
        core::arch::asm!(
            "fcvt h7, {x:s}",
            "ldp q0, q1, [{a}]",
            "ldp q16, q17, [{w}]",
            "fmla v0.8h, v16.8h, v7.h[0]",
            "fmla v1.8h, v17.8h, v7.h[0]",
            "stp q0, q1, [{a}]",
            a = in(reg) acc.add(off * 8),
            w = in(reg) w_row.add(off * 8),
            x = in(vreg) x_f32,
            out("v0") _, out("v1") _, out("v7") _, out("v16") _, out("v17") _,
            options(nostack),
        );
        off += 2;
    }
    if off < n_v8 {
        core::arch::asm!(
            "fcvt h7, {x:s}",
            "ldr q0, [{a}]",
            "ldr q16, [{w}]",
            "fmla v0.8h, v16.8h, v7.h[0]",
            "str q0, [{a}]",
            a = in(reg) acc.add(off * 8),
            w = in(reg) w_row.add(off * 8),
            x = in(vreg) x_f32,
            out("v0") _, out("v7") _, out("v16") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_vec_to_f32(src_h: *const u16, dst_f32: *mut f32, n_v8: usize) {
    let mut i = 0usize;
    while i + 2 <= n_v8 {
        core::arch::asm!(
            "ldp q0, q1, [{s}]",
            "fcvtl v16.4s, v0.4h",
            "fcvtl2 v17.4s, v0.8h",
            "fcvtl v18.4s, v1.4h",
            "fcvtl2 v19.4s, v1.8h",
            "stp q16, q17, [{d}]",
            "stp q18, q19, [{d}, #32]",
            s = in(reg) src_h.add(i * 8),
            d = in(reg) dst_f32.add(i * 8),
            out("v0") _, out("v1") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(nostack),
        );
        i += 2;
    }
    if i < n_v8 {
        core::arch::asm!(
            "ldr q0, [{s}]",
            "fcvtl v16.4s, v0.4h",
            "fcvtl2 v17.4s, v0.8h",
            "stp q16, q17, [{d}]",
            s = in(reg) src_h.add(i * 8),
            d = in(reg) dst_f32.add(i * 8),
            out("v0") _, out("v16") _, out("v17") _,
            options(nostack),
        );
    }
}

#[repr(align(16))]
struct Align16<T>(T);

/// Pack `n_rows` (`1..=6`) input rows `[f32; k_len]` into 16-byte aligned `[k_len][8]` FP16
/// column-interleaved layout using full 16-byte `stp q` stores (ZERO store-to-load forwarding stalls!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn pack_rows_f32_to_f16x8(
    rows: &[*const f32; 6],
    n_rows: usize,
    k_len: usize,
    dst: *mut u16,
) {
    let mut r0 = rows[0];
    let mut r1 = if n_rows > 1 { rows[1] } else { r0 };
    let mut r2 = if n_rows > 2 { rows[2] } else { r0 };
    let mut r3 = if n_rows > 3 { rows[3] } else { r0 };
    let mut r4 = if n_rows > 4 { rows[4] } else { r0 };
    let mut r5 = if n_rows > 5 { rows[5] } else { r0 };
    let mut pd = dst;
    let mut q4 = k_len / 4;
    if q4 > 0 {
        core::arch::asm!(
            "2:",
            "ldr q0, [{r0}], #16",
            "ldr q1, [{r1}], #16",
            "ldr q2, [{r2}], #16",
            "ldr q3, [{r3}], #16",
            "ldr q4, [{r4}], #16",
            "ldr q5, [{r5}], #16",
            "fcvtn v0.4h, v0.4s",
            "fcvtn v1.4h, v1.4s",
            "fcvtn v2.4h, v2.4s",
            "fcvtn v3.4h, v3.4s",
            "fcvtn v4.4h, v4.4s",
            "fcvtn v5.4h, v5.4s",
            "zip1 v16.4h, v0.4h, v1.4h",
            "zip2 v17.4h, v0.4h, v1.4h",
            "zip1 v18.4h, v2.4h, v3.4h",
            "zip2 v19.4h, v2.4h, v3.4h",
            "zip1 v20.4h, v4.4h, v5.4h",
            "zip2 v21.4h, v4.4h, v5.4h",
            "zip1 v22.2s, v16.2s, v18.2s",
            "zip2 v23.2s, v16.2s, v18.2s",
            "zip1 v24.2s, v17.2s, v19.2s",
            "zip2 v25.2s, v17.2s, v19.2s",
            "ins v22.s[2], v20.s[0]",
            "ins v23.s[2], v20.s[1]",
            "ins v24.s[2], v21.s[0]",
            "ins v25.s[2], v21.s[1]",
            "stp q22, q23, [{pd}]",
            "stp q24, q25, [{pd}, #32]",
            "add {pd}, {pd}, #64",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            r4 = inout(reg) r4,
            r5 = inout(reg) r5,
            pd = inout(reg) pd,
            cnt = inout(reg) q4 => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            out("v22") _, out("v23") _, out("v24") _, out("v25") _,
            options(nostack),
        );
    }
    let rem = k_len & 3;
    for j in 0..rem {
        let v0 = *r0.add(j);
        let v1 = *r1.add(j);
        let v2 = *r2.add(j);
        let v3 = *r3.add(j);
        let v4 = *r4.add(j);
        let v5 = *r5.add(j);
        core::arch::asm!(
            "fcvt h0, {v0:s}",
            "fcvt h1, {v1:s}",
            "fcvt h2, {v2:s}",
            "fcvt h3, {v3:s}",
            "fcvt h4, {v4:s}",
            "fcvt h5, {v5:s}",
            "ins v0.h[1], v1.h[0]",
            "ins v0.h[2], v2.h[0]",
            "ins v0.h[3], v3.h[0]",
            "ins v0.h[4], v4.h[0]",
            "ins v0.h[5], v5.h[0]",
            "str q0, [{pd}]",
            v0 = in(vreg) v0,
            v1 = in(vreg) v1,
            v2 = in(vreg) v2,
            v3 = in(vreg) v3,
            v4 = in(vreg) v4,
            v5 = in(vreg) v5,
            pd = in(reg) pd.add(j * 8),
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            options(nostack),
        );
    }
}

/// 6-row × 24-col (`3 × 8h`) register-resident FP16 GEMM (`18 fmla.8h` per `k`, sequential `k=0..k_len`!).
/// `acc` is contiguous `[6][24]` u16 (`stride = 48 B`), `x_h` is `[k_len][8]` u16, `w_h` is `[k_len][24]` u16.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_6x24(acc: *mut u16, x_h: *const u16, w_h: *const u16, k_len: usize) {
    let mut px = x_h;
    let mut pw = w_h;
    let mut cnt = k_len;
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        "ldp q2, q3, [{acc}, #32]",
        "ldp q4, q5, [{acc}, #64]",
        "ldp q16, q17, [{acc}, #96]",
        "ldp q18, q19, [{acc}, #128]",
        "ldp q20, q21, [{acc}, #160]",
        "ldp q22, q23, [{acc}, #192]",
        "ldp q24, q25, [{acc}, #224]",
        "ldp q26, q27, [{acc}, #256]",
        "2:",
        "ldr q6, [{px}], #16",
        "ldp q28, q29, [{pw}]",
        "ldr q30, [{pw}, #32]",
        "add {pw}, {pw}, #48",
        "fmla v0.8h, v28.8h, v6.h[0]",
        "fmla v1.8h, v29.8h, v6.h[0]",
        "fmla v2.8h, v30.8h, v6.h[0]",
        "fmla v3.8h, v28.8h, v6.h[1]",
        "fmla v4.8h, v29.8h, v6.h[1]",
        "fmla v5.8h, v30.8h, v6.h[1]",
        "fmla v16.8h, v28.8h, v6.h[2]",
        "fmla v17.8h, v29.8h, v6.h[2]",
        "fmla v18.8h, v30.8h, v6.h[2]",
        "fmla v19.8h, v28.8h, v6.h[3]",
        "fmla v20.8h, v29.8h, v6.h[3]",
        "fmla v21.8h, v30.8h, v6.h[3]",
        "fmla v22.8h, v28.8h, v6.h[4]",
        "fmla v23.8h, v29.8h, v6.h[4]",
        "fmla v24.8h, v30.8h, v6.h[4]",
        "fmla v25.8h, v28.8h, v6.h[5]",
        "fmla v26.8h, v29.8h, v6.h[5]",
        "fmla v27.8h, v30.8h, v6.h[5]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        "stp q0, q1, [{acc}]",
        "stp q2, q3, [{acc}, #32]",
        "stp q4, q5, [{acc}, #64]",
        "stp q16, q17, [{acc}, #96]",
        "stp q18, q19, [{acc}, #128]",
        "stp q20, q21, [{acc}, #160]",
        "stp q22, q23, [{acc}, #192]",
        "stp q24, q25, [{acc}, #224]",
        "stp q26, q27, [{acc}, #256]",
        acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
        out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _,
        out("v28") _, out("v29") _, out("v30") _,
        options(nostack),
    );
}

/// 3-row × 24-col (`3 × 8h`) register-resident FP16 GEMM (exact sequential `k` order, 0-ULP match with `6x24`!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_3x24(acc: *mut u16, x_h: *const u16, w_h: *const u16, k_len: usize) {
    let mut px = x_h;
    let mut pw = w_h;
    let mut cnt = k_len;
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        "ldp q2, q3, [{acc}, #32]",
        "ldp q4, q5, [{acc}, #64]",
        "ldp q16, q17, [{acc}, #96]",
        "ldr q18, [{acc}, #128]",
        "2:",
        "ldr q6, [{px}], #16",
        "ldp q28, q29, [{pw}]",
        "ldr q30, [{pw}, #32]",
        "add {pw}, {pw}, #48",
        "fmla v0.8h, v28.8h, v6.h[0]",
        "fmla v1.8h, v29.8h, v6.h[0]",
        "fmla v2.8h, v30.8h, v6.h[0]",
        "fmla v3.8h, v28.8h, v6.h[1]",
        "fmla v4.8h, v29.8h, v6.h[1]",
        "fmla v5.8h, v30.8h, v6.h[1]",
        "fmla v16.8h, v28.8h, v6.h[2]",
        "fmla v17.8h, v29.8h, v6.h[2]",
        "fmla v18.8h, v30.8h, v6.h[2]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        "stp q0, q1, [{acc}]",
        "stp q2, q3, [{acc}, #32]",
        "stp q4, q5, [{acc}, #64]",
        "stp q16, q17, [{acc}, #96]",
        "str q18, [{acc}, #128]",
        acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
        out("v16") _, out("v17") _, out("v18") _, out("v28") _, out("v29") _, out("v30") _,
        options(nostack),
    );
}

/// 6-row × 16-col (`2 × 8h`) register-resident FP16 GEMM (2× unrolled over `k`, sequential `k` order!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_6x16(acc: *mut u16, x_h: *const u16, w_h: *const u16, k_len: usize) {
    let mut px = x_h;
    let mut pw = w_h;
    let mut pairs = k_len / 2;
    if pairs > 0 {
        core::arch::asm!(
            "ldp q0, q1, [{acc}]",
            "ldp q2, q3, [{acc}, #32]",
            "ldp q4, q5, [{acc}, #64]",
            "ldp q16, q17, [{acc}, #96]",
            "ldp q18, q19, [{acc}, #128]",
            "ldp q20, q21, [{acc}, #160]",
            "2:",
            "ldp q6, q7, [{px}], #32",
            "ldp q28, q29, [{pw}]",
            "ldp q30, q31, [{pw}, #32]",
            "add {pw}, {pw}, #64",
            "fmla v0.8h, v28.8h, v6.h[0]",
            "fmla v1.8h, v29.8h, v6.h[0]",
            "fmla v2.8h, v28.8h, v6.h[1]",
            "fmla v3.8h, v29.8h, v6.h[1]",
            "fmla v4.8h, v28.8h, v6.h[2]",
            "fmla v5.8h, v29.8h, v6.h[2]",
            "fmla v16.8h, v28.8h, v6.h[3]",
            "fmla v17.8h, v29.8h, v6.h[3]",
            "fmla v18.8h, v28.8h, v6.h[4]",
            "fmla v19.8h, v29.8h, v6.h[4]",
            "fmla v20.8h, v28.8h, v6.h[5]",
            "fmla v21.8h, v29.8h, v6.h[5]",
            "fmla v0.8h, v30.8h, v7.h[0]",
            "fmla v1.8h, v31.8h, v7.h[0]",
            "fmla v2.8h, v30.8h, v7.h[1]",
            "fmla v3.8h, v31.8h, v7.h[1]",
            "fmla v4.8h, v30.8h, v7.h[2]",
            "fmla v5.8h, v31.8h, v7.h[2]",
            "fmla v16.8h, v30.8h, v7.h[3]",
            "fmla v17.8h, v31.8h, v7.h[3]",
            "fmla v18.8h, v30.8h, v7.h[4]",
            "fmla v19.8h, v31.8h, v7.h[4]",
            "fmla v20.8h, v30.8h, v7.h[5]",
            "fmla v21.8h, v31.8h, v7.h[5]",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            "stp q0, q1, [{acc}]",
            "stp q2, q3, [{acc}, #32]",
            "stp q4, q5, [{acc}, #64]",
            "stp q16, q17, [{acc}, #96]",
            "stp q18, q19, [{acc}, #128]",
            "stp q20, q21, [{acc}, #160]",
            acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) pairs => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
    if (k_len & 1) != 0 {
        core::arch::asm!(
            "ldp q0, q1, [{acc}]",
            "ldp q2, q3, [{acc}, #32]",
            "ldp q4, q5, [{acc}, #64]",
            "ldp q16, q17, [{acc}, #96]",
            "ldp q18, q19, [{acc}, #128]",
            "ldp q20, q21, [{acc}, #160]",
            "ldr q6, [{px}]",
            "ldp q28, q29, [{pw}]",
            "fmla v0.8h, v28.8h, v6.h[0]",
            "fmla v1.8h, v29.8h, v6.h[0]",
            "fmla v2.8h, v28.8h, v6.h[1]",
            "fmla v3.8h, v29.8h, v6.h[1]",
            "fmla v4.8h, v28.8h, v6.h[2]",
            "fmla v5.8h, v29.8h, v6.h[2]",
            "fmla v16.8h, v28.8h, v6.h[3]",
            "fmla v17.8h, v29.8h, v6.h[3]",
            "fmla v18.8h, v28.8h, v6.h[4]",
            "fmla v19.8h, v29.8h, v6.h[4]",
            "fmla v20.8h, v28.8h, v6.h[5]",
            "fmla v21.8h, v29.8h, v6.h[5]",
            "stp q0, q1, [{acc}]",
            "stp q2, q3, [{acc}, #32]",
            "stp q4, q5, [{acc}, #64]",
            "stp q16, q17, [{acc}, #96]",
            "stp q18, q19, [{acc}, #128]",
            "stp q20, q21, [{acc}, #160]",
            acc = in(reg) acc, px = in(reg) px, pw = in(reg) pw,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v28") _, out("v29") _,
            options(nostack),
        );
    }
}

/// 3-row × 16-col (`2 × 8h`) register-resident FP16 GEMM (exact sequential `k` order, 0-ULP match with `6x16`!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_3x16(acc: *mut u16, x_h: *const u16, w_h: *const u16, k_len: usize) {
    let mut px = x_h;
    let mut pw = w_h;
    let mut pairs = k_len / 2;
    if pairs > 0 {
        core::arch::asm!(
            "ldp q0, q1, [{acc}]",
            "ldp q2, q3, [{acc}, #32]",
            "ldp q4, q5, [{acc}, #64]",
            "2:",
            "ldp q6, q7, [{px}], #32",
            "ldp q28, q29, [{pw}]",
            "ldp q30, q31, [{pw}, #32]",
            "add {pw}, {pw}, #64",
            "fmla v0.8h, v28.8h, v6.h[0]",
            "fmla v1.8h, v29.8h, v6.h[0]",
            "fmla v2.8h, v28.8h, v6.h[1]",
            "fmla v3.8h, v29.8h, v6.h[1]",
            "fmla v4.8h, v28.8h, v6.h[2]",
            "fmla v5.8h, v29.8h, v6.h[2]",
            "fmla v0.8h, v30.8h, v7.h[0]",
            "fmla v1.8h, v31.8h, v7.h[0]",
            "fmla v2.8h, v30.8h, v7.h[1]",
            "fmla v3.8h, v31.8h, v7.h[1]",
            "fmla v4.8h, v30.8h, v7.h[2]",
            "fmla v5.8h, v31.8h, v7.h[2]",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            "stp q0, q1, [{acc}]",
            "stp q2, q3, [{acc}, #32]",
            "stp q4, q5, [{acc}, #64]",
            acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) pairs => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack),
        );
    }
    if (k_len & 1) != 0 {
        core::arch::asm!(
            "ldp q0, q1, [{acc}]",
            "ldp q2, q3, [{acc}, #32]",
            "ldp q4, q5, [{acc}, #64]",
            "ldr q6, [{px}]",
            "ldp q28, q29, [{pw}]",
            "fmla v0.8h, v28.8h, v6.h[0]",
            "fmla v1.8h, v29.8h, v6.h[0]",
            "fmla v2.8h, v28.8h, v6.h[1]",
            "fmla v3.8h, v29.8h, v6.h[1]",
            "fmla v4.8h, v28.8h, v6.h[2]",
            "fmla v5.8h, v29.8h, v6.h[2]",
            "stp q0, q1, [{acc}]",
            "stp q2, q3, [{acc}, #32]",
            "stp q4, q5, [{acc}, #64]",
            acc = in(reg) acc, px = in(reg) px, pw = in(reg) pw,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v28") _, out("v29") _,
            options(nostack),
        );
    }
}

/// 6-row × 8-col fallback FP16 GEMM (exact sequential `k` order).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_6x8(acc: *mut u16, x_h: *const u16, w_h: *const u16, k_len: usize) {
    let mut px = x_h;
    let mut pw = w_h;
    let mut cnt = k_len;
    core::arch::asm!(
        "ldp q0, q1, [{acc}]",
        "ldp q2, q3, [{acc}, #32]",
        "ldp q4, q5, [{acc}, #64]",
        "2:",
        "ldr q6, [{px}], #16",
        "ldr q28, [{pw}], #16",
        "fmla v0.8h, v28.8h, v6.h[0]",
        "fmla v1.8h, v28.8h, v6.h[1]",
        "fmla v2.8h, v28.8h, v6.h[2]",
        "fmla v3.8h, v28.8h, v6.h[3]",
        "fmla v4.8h, v28.8h, v6.h[4]",
        "fmla v5.8h, v28.8h, v6.h[5]",
        "subs {cnt}, {cnt}, #1",
        "b.ne 2b",
        "stp q0, q1, [{acc}]",
        "stp q2, q3, [{acc}, #32]",
        "stp q4, q5, [{acc}, #64]",
        acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
        out("v28") _,
        options(nostack),
    );
}

/// Tiled FP16 weight matrix partitioned into contiguous `24`-col and `16`-col tiles (plus `8` if needed).
#[derive(Clone, Debug, Default)]
pub struct TiledFp16Matrix {
    pub data: Vec<u16>,
    pub tiles: Vec<(usize, usize, usize)>, // (col_off, tile_w, data_off)
    pub k_dim: usize,
    pub n_pad: usize,
}

impl TiledFp16Matrix {
    fn from_row_major_h(w_h: &[u16], k_dim: usize, n_pad: usize) -> Self {
        let mut tiles = Vec::new();
        let mut rem = n_pad;
        let mut col = 0usize;
        let mut data = Vec::with_capacity(k_dim * n_pad);
        while rem > 0 {
            let tw = if rem >= 24 && rem != 32 {
                24
            } else if rem >= 16 {
                16
            } else {
                8
            };
            let data_off = data.len();
            for k in 0..k_dim {
                let row = &w_h[k * n_pad + col..k * n_pad + col + tw];
                data.extend_from_slice(row);
            }
            tiles.push((col, tw, data_off));
            col += tw;
            rem -= tw;
        }
        Self { data, tiles, k_dim, n_pad }
    }
}

/// Run tiled batched FP16 GEMM across `n_rows` (`1..=6`), writing converted `f32` outputs directly
/// to `out_ptrs[r][0..n_pad]` (or leaving in `acc_rows` if `out_ptrs` is None).
/// `init_rows[r]` points to the `n_pad` initial FP16 accumulator values for row `r`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_tiled_batch(
    mat: &TiledFp16Matrix,
    x_rows: &[*const f32; 6],
    init_rows: &[*const u16; 6],
    out_f32_rows: &[*mut f32; 6],
    n_rows: usize,
) {
    debug_assert!((1..=6).contains(&n_rows));
    let k_len = mat.k_dim;
    let mut x_h_buf = Align16([MaybeUninit::<u16>::uninit(); 160 * 8]);
    let x_h = x_h_buf.0.as_mut_ptr() as *mut u16;
    pack_rows_f32_to_f16x8(x_rows, n_rows, k_len, x_h);

    let mut tile_acc_buf = Align16([MaybeUninit::<u16>::uninit(); 6 * 24]);
    let tile_acc = tile_acc_buf.0.as_mut_ptr() as *mut u16;

    for &(col_off, tw, data_off) in &mat.tiles {
        let wp = mat.data.as_ptr().add(data_off);
        match tw {
            24 => {
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(init_rows[r].add(col_off), tile_acc.add(r * 24), 24);
                }
                if n_rows <= 3 {
                    fp16_gemm_3x24(tile_acc, x_h, wp, k_len);
                } else {
                    fp16_gemm_6x24(tile_acc, x_h, wp, k_len);
                }
                for r in 0..n_rows {
                    fp16_vec_to_f32(tile_acc.add(r * 24), out_f32_rows[r].add(col_off), 3);
                }
            }
            16 => {
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(init_rows[r].add(col_off), tile_acc.add(r * 16), 16);
                }
                if n_rows <= 3 {
                    fp16_gemm_3x16(tile_acc, x_h, wp, k_len);
                } else {
                    fp16_gemm_6x16(tile_acc, x_h, wp, k_len);
                }
                for r in 0..n_rows {
                    fp16_vec_to_f32(tile_acc.add(r * 16), out_f32_rows[r].add(col_off), 2);
                }
            }
            _ => {
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(init_rows[r].add(col_off), tile_acc.add(r * 8), 8);
                }
                fp16_gemm_6x8(tile_acc, x_h, wp, k_len);
                for r in 0..n_rows {
                    fp16_vec_to_f32(tile_acc.add(r * 8), out_f32_rows[r].add(col_off), 1);
                }
            }
        }
    }
}

/// Same as `fp16_gemm_tiled_batch`, but outputs raw FP16 (`[6][n_pad]` via `out_h_rows`) for further
/// accumulation (e.g., `edge_e` before adding `role`!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemm_tiled_batch_to_h(
    mat: &TiledFp16Matrix,
    x_rows: &[*const f32; 6],
    init_rows: &[*const u16; 6],
    out_h_rows: &[*mut u16; 6],
    n_rows: usize,
) {
    debug_assert!((1..=6).contains(&n_rows));
    let k_len = mat.k_dim;
    let mut x_h_buf = Align16([MaybeUninit::<u16>::uninit(); 160 * 8]);
    let x_h = x_h_buf.0.as_mut_ptr() as *mut u16;
    pack_rows_f32_to_f16x8(x_rows, n_rows, k_len, x_h);

    let mut tile_acc_buf = Align16([MaybeUninit::<u16>::uninit(); 6 * 24]);
    let tile_acc = tile_acc_buf.0.as_mut_ptr() as *mut u16;

    for &(col_off, tw, data_off) in &mat.tiles {
        let wp = mat.data.as_ptr().add(data_off);
        match tw {
            24 => {
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(init_rows[r].add(col_off), tile_acc.add(r * 24), 24);
                }
                if n_rows <= 3 {
                    fp16_gemm_3x24(tile_acc, x_h, wp, k_len);
                } else {
                    fp16_gemm_6x24(tile_acc, x_h, wp, k_len);
                }
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(tile_acc.add(r * 24), out_h_rows[r].add(col_off), 24);
                }
            }
            16 => {
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(init_rows[r].add(col_off), tile_acc.add(r * 16), 16);
                }
                if n_rows <= 3 {
                    fp16_gemm_3x16(tile_acc, x_h, wp, k_len);
                } else {
                    fp16_gemm_6x16(tile_acc, x_h, wp, k_len);
                }
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(tile_acc.add(r * 16), out_h_rows[r].add(col_off), 16);
                }
            }
            _ => {
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(init_rows[r].add(col_off), tile_acc.add(r * 8), 8);
                }
                fp16_gemm_6x8(tile_acc, x_h, wp, k_len);
                for r in 0..n_rows {
                    std::ptr::copy_nonoverlapping(tile_acc.add(r * 8), out_h_rows[r].add(col_off), 8);
                }
            }
        }
    }
}

/// 4-wide fused dual-input GEMV (`u01` and `u10` sharing one single scan over `w2_h`!).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemv_pair_add(
    acc0: *mut u16,
    acc1: *mut u16,
    x0: &[f32],
    x1: &[f32],
    w_h: *const u16,
    out_pad8: usize,
) {
    let n_in = x0.len();
    let mut p0 = x0.as_ptr();
    let mut p1 = x1.as_ptr();
    let mut pw = w_h;
    match out_pad8 / 8 {
        4 => {
            let mut q4 = n_in / 4;
            if q4 > 0 {
                core::arch::asm!(
                    "ldp q0, q1, [{a0}]",
                    "ldp q2, q3, [{a0}, #32]",
                    "ldp q24, q25, [{a1}]",
                    "ldp q26, q27, [{a1}, #32]",
                    "2:",
                    "ldr q6, [{p0}], #16",
                    "ldr q7, [{p1}], #16",
                    "fcvtn v6.4h, v6.4s",
                    "fcvtn v7.4h, v7.4s",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "fmla v0.8h, v16.8h, v6.h[0]",
                    "fmla v24.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v6.h[0]",
                    "fmla v25.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v6.h[0]",
                    "fmla v26.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v6.h[0]",
                    "fmla v27.8h, v19.8h, v7.h[0]",
                    "ldp q16, q17, [{pw}, #64]",
                    "ldp q18, q19, [{pw}, #96]",
                    "fmla v0.8h, v16.8h, v6.h[1]",
                    "fmla v24.8h, v16.8h, v7.h[1]",
                    "fmla v1.8h, v17.8h, v6.h[1]",
                    "fmla v25.8h, v17.8h, v7.h[1]",
                    "fmla v2.8h, v18.8h, v6.h[1]",
                    "fmla v26.8h, v18.8h, v7.h[1]",
                    "fmla v3.8h, v19.8h, v6.h[1]",
                    "fmla v27.8h, v19.8h, v7.h[1]",
                    "ldp q16, q17, [{pw}, #128]",
                    "ldp q18, q19, [{pw}, #160]",
                    "fmla v0.8h, v16.8h, v6.h[2]",
                    "fmla v24.8h, v16.8h, v7.h[2]",
                    "fmla v1.8h, v17.8h, v6.h[2]",
                    "fmla v25.8h, v17.8h, v7.h[2]",
                    "fmla v2.8h, v18.8h, v6.h[2]",
                    "fmla v26.8h, v18.8h, v7.h[2]",
                    "fmla v3.8h, v19.8h, v6.h[2]",
                    "fmla v27.8h, v19.8h, v7.h[2]",
                    "ldp q16, q17, [{pw}, #192]",
                    "ldp q18, q19, [{pw}, #224]",
                    "add {pw}, {pw}, #256",
                    "fmla v0.8h, v16.8h, v6.h[3]",
                    "fmla v24.8h, v16.8h, v7.h[3]",
                    "fmla v1.8h, v17.8h, v6.h[3]",
                    "fmla v25.8h, v17.8h, v7.h[3]",
                    "fmla v2.8h, v18.8h, v6.h[3]",
                    "fmla v26.8h, v18.8h, v7.h[3]",
                    "fmla v3.8h, v19.8h, v6.h[3]",
                    "fmla v27.8h, v19.8h, v7.h[3]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{a0}]",
                    "stp q2, q3, [{a0}, #32]",
                    "stp q24, q25, [{a1}]",
                    "stp q26, q27, [{a1}, #32]",
                    a0 = in(reg) acc0, a1 = in(reg) acc1,
                    p0 = inout(reg) p0, p1 = inout(reg) p1, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    options(nostack),
                );
            }
            for rem in 0..(n_in & 3) {
                fp16_accum_1(acc0, pw.add(rem * 32), *p0.add(rem), 4);
                fp16_accum_1(acc1, pw.add(rem * 32), *p1.add(rem), 4);
            }
        }
        5 => {
            let mut q4 = n_in / 4;
            if q4 > 0 {
                core::arch::asm!(
                    "ldp q0, q1, [{a0}]",
                    "ldp q2, q3, [{a0}, #32]",
                    "ldr q4, [{a0}, #64]",
                    "ldp q24, q25, [{a1}]",
                    "ldp q26, q27, [{a1}, #32]",
                    "ldr q28, [{a1}, #64]",
                    "2:",
                    "ldr q6, [{p0}], #16",
                    "ldr q7, [{p1}], #16",
                    "fcvtn v6.4h, v6.4s",
                    "fcvtn v7.4h, v7.4s",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldr q20, [{pw}, #64]",
                    "fmla v0.8h, v16.8h, v6.h[0]",
                    "fmla v24.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v6.h[0]",
                    "fmla v25.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v6.h[0]",
                    "fmla v26.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v6.h[0]",
                    "fmla v27.8h, v19.8h, v7.h[0]",
                    "fmla v4.8h, v20.8h, v6.h[0]",
                    "fmla v28.8h, v20.8h, v7.h[0]",
                    "ldp q16, q17, [{pw}, #80]",
                    "ldp q18, q19, [{pw}, #112]",
                    "ldr q20, [{pw}, #144]",
                    "fmla v0.8h, v16.8h, v6.h[1]",
                    "fmla v24.8h, v16.8h, v7.h[1]",
                    "fmla v1.8h, v17.8h, v6.h[1]",
                    "fmla v25.8h, v17.8h, v7.h[1]",
                    "fmla v2.8h, v18.8h, v6.h[1]",
                    "fmla v26.8h, v18.8h, v7.h[1]",
                    "fmla v3.8h, v19.8h, v6.h[1]",
                    "fmla v27.8h, v19.8h, v7.h[1]",
                    "fmla v4.8h, v20.8h, v6.h[1]",
                    "fmla v28.8h, v20.8h, v7.h[1]",
                    "add {pw}, {pw}, #160",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldr q20, [{pw}, #64]",
                    "fmla v0.8h, v16.8h, v6.h[2]",
                    "fmla v24.8h, v16.8h, v7.h[2]",
                    "fmla v1.8h, v17.8h, v6.h[2]",
                    "fmla v25.8h, v17.8h, v7.h[2]",
                    "fmla v2.8h, v18.8h, v6.h[2]",
                    "fmla v26.8h, v18.8h, v7.h[2]",
                    "fmla v3.8h, v19.8h, v6.h[2]",
                    "fmla v27.8h, v19.8h, v7.h[2]",
                    "fmla v4.8h, v20.8h, v6.h[2]",
                    "fmla v28.8h, v20.8h, v7.h[2]",
                    "ldp q16, q17, [{pw}, #80]",
                    "ldp q18, q19, [{pw}, #112]",
                    "ldr q20, [{pw}, #144]",
                    "add {pw}, {pw}, #160",
                    "fmla v0.8h, v16.8h, v6.h[3]",
                    "fmla v24.8h, v16.8h, v7.h[3]",
                    "fmla v1.8h, v17.8h, v6.h[3]",
                    "fmla v25.8h, v17.8h, v7.h[3]",
                    "fmla v2.8h, v18.8h, v6.h[3]",
                    "fmla v26.8h, v18.8h, v7.h[3]",
                    "fmla v3.8h, v19.8h, v6.h[3]",
                    "fmla v27.8h, v19.8h, v7.h[3]",
                    "fmla v4.8h, v20.8h, v6.h[3]",
                    "fmla v28.8h, v20.8h, v7.h[3]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{a0}]",
                    "stp q2, q3, [{a0}, #32]",
                    "str q4, [{a0}, #64]",
                    "stp q24, q25, [{a1}]",
                    "stp q26, q27, [{a1}, #32]",
                    "str q28, [{a1}, #64]",
                    a0 = in(reg) acc0, a1 = in(reg) acc1,
                    p0 = inout(reg) p0, p1 = inout(reg) p1, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _,
                    options(nostack),
                );
            }
            for rem in 0..(n_in & 3) {
                fp16_accum_1(acc0, pw.add(rem * 40), *p0.add(rem), 5);
                fp16_accum_1(acc1, pw.add(rem * 40), *p1.add(rem), 5);
            }
        }
        _ => {
            fp16_gemv_add::<false>(acc0, x0, w_h, out_pad8);
            fp16_gemv_add::<false>(acc1, x1, w_h, out_pad8);
        }
    }
}

/// Sequential-order single-row FP16 GEMV for exact `0-ULP` parity with `fp16_gemm_*` (used for
/// `ex_mon`, `mv_proj`, `w1_plus`/`w1_minus`, and sparse static/status rows).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fp16_gemv_add<const SKIP_ZERO: bool>(
    acc: *mut u16,
    x: &[f32],
    w_h: *const u16,
    out_pad8: usize,
) {
    let n_in = x.len();
    if n_in == 0 {
        return;
    }
    let xp = x.as_ptr();
    macro_rules! run_nv {
        (3) => {{
            let mut px = xp;
            let mut pw = w_h;
            let mut cnt = n_in;
            if SKIP_ZERO {
                core::arch::asm!(
                    "ldp q0, q1, [{acc}]",
                    "ldr q2, [{acc}, #32]",
                    "2:",
                    "ldr s7, [{px}], #4",
                    "fcmp s7, #0.0",
                    "b.eq 3f",
                    "fcvt h7, s7",
                    "ldp q16, q17, [{pw}]",
                    "ldr q18, [{pw}, #32]",
                    "fmla v0.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v7.h[0]",
                    "3:",
                    "add {pw}, {pw}, #48",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{acc}]",
                    "str q2, [{acc}, #32]",
                    acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _,
                    options(nostack),
                );
            } else {
                let mut q4 = n_in / 4;
                if q4 > 0 {
                    core::arch::asm!(
                        "ldp q0, q1, [{acc}]",
                        "ldr q2, [{acc}, #32]",
                        "2:",
                        "ldr q7, [{px}], #16",
                        "fcvtn v7.4h, v7.4s",
                        "ldp q16, q17, [{pw}]",
                        "ldp q18, q19, [{pw}, #32]",
                        "ldp q20, q21, [{pw}, #64]",
                        "fmla v0.8h, v16.8h, v7.h[0]",
                        "fmla v1.8h, v17.8h, v7.h[0]",
                        "fmla v2.8h, v18.8h, v7.h[0]",
                        "fmla v0.8h, v19.8h, v7.h[1]",
                        "fmla v1.8h, v20.8h, v7.h[1]",
                        "fmla v2.8h, v21.8h, v7.h[1]",
                        "ldp q16, q17, [{pw}, #96]",
                        "ldp q18, q19, [{pw}, #128]",
                        "ldp q20, q21, [{pw}, #160]",
                        "add {pw}, {pw}, #192",
                        "fmla v0.8h, v16.8h, v7.h[2]",
                        "fmla v1.8h, v17.8h, v7.h[2]",
                        "fmla v2.8h, v18.8h, v7.h[2]",
                        "fmla v0.8h, v19.8h, v7.h[3]",
                        "fmla v1.8h, v20.8h, v7.h[3]",
                        "fmla v2.8h, v21.8h, v7.h[3]",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        "stp q0, q1, [{acc}]",
                        "str q2, [{acc}, #32]",
                        acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                        out("v0") _, out("v1") _, out("v2") _, out("v7") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                        options(nostack),
                    );
                }
                for rem in 0..(n_in & 3) {
                    fp16_accum_1(acc, pw.add(rem * 24), *px.add(rem), 3);
                }
            }
        }};
        (4) => {{
            let mut px = xp;
            let mut pw = w_h;
            let mut cnt = n_in;
            if SKIP_ZERO {
                core::arch::asm!(
                    "ldp q0, q1, [{acc}]",
                    "ldp q2, q3, [{acc}, #32]",
                    "2:",
                    "ldr s7, [{px}], #4",
                    "fcmp s7, #0.0",
                    "b.eq 3f",
                    "fcvt h7, s7",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "fmla v0.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v7.h[0]",
                    "3:",
                    "add {pw}, {pw}, #64",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{acc}]",
                    "stp q2, q3, [{acc}, #32]",
                    acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack),
                );
            } else {
                let mut q4 = n_in / 4;
                if q4 > 0 {
                    core::arch::asm!(
                        "ldp q0, q1, [{acc}]",
                        "ldp q2, q3, [{acc}, #32]",
                        "2:",
                        "ldr q7, [{px}], #16",
                        "fcvtn v7.4h, v7.4s",
                        "ldp q16, q17, [{pw}]",
                        "ldp q18, q19, [{pw}, #32]",
                        "ldp q20, q21, [{pw}, #64]",
                        "ldp q22, q23, [{pw}, #96]",
                        "fmla v0.8h, v16.8h, v7.h[0]",
                        "fmla v1.8h, v17.8h, v7.h[0]",
                        "fmla v2.8h, v18.8h, v7.h[0]",
                        "fmla v3.8h, v19.8h, v7.h[0]",
                        "fmla v0.8h, v20.8h, v7.h[1]",
                        "fmla v1.8h, v21.8h, v7.h[1]",
                        "fmla v2.8h, v22.8h, v7.h[1]",
                        "fmla v3.8h, v23.8h, v7.h[1]",
                        "ldp q16, q17, [{pw}, #128]",
                        "ldp q18, q19, [{pw}, #160]",
                        "ldp q20, q21, [{pw}, #192]",
                        "ldp q22, q23, [{pw}, #224]",
                        "add {pw}, {pw}, #256",
                        "fmla v0.8h, v16.8h, v7.h[2]",
                        "fmla v1.8h, v17.8h, v7.h[2]",
                        "fmla v2.8h, v18.8h, v7.h[2]",
                        "fmla v3.8h, v19.8h, v7.h[2]",
                        "fmla v0.8h, v20.8h, v7.h[3]",
                        "fmla v1.8h, v21.8h, v7.h[3]",
                        "fmla v2.8h, v22.8h, v7.h[3]",
                        "fmla v3.8h, v23.8h, v7.h[3]",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        "stp q0, q1, [{acc}]",
                        "stp q2, q3, [{acc}, #32]",
                        acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v7") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        options(nostack),
                    );
                }
                for rem in 0..(n_in & 3) {
                    fp16_accum_1(acc, pw.add(rem * 32), *px.add(rem), 4);
                }
            }
        }};
        (5) => {{
            let mut px = xp;
            let mut pw = w_h;
            let mut cnt = n_in;
            if SKIP_ZERO {
                core::arch::asm!(
                    "ldp q0, q1, [{acc}]",
                    "ldp q2, q3, [{acc}, #32]",
                    "ldr q4, [{acc}, #64]",
                    "2:",
                    "ldr s7, [{px}], #4",
                    "fcmp s7, #0.0",
                    "b.eq 3f",
                    "fcvt h7, s7",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldr q20, [{pw}, #64]",
                    "fmla v0.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v7.h[0]",
                    "fmla v4.8h, v20.8h, v7.h[0]",
                    "3:",
                    "add {pw}, {pw}, #80",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{acc}]",
                    "stp q2, q3, [{acc}, #32]",
                    "str q4, [{acc}, #64]",
                    acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _,
                    options(nostack),
                );
            } else {
                let mut q4 = n_in / 4;
                if q4 > 0 {
                    core::arch::asm!(
                        "ldp q0, q1, [{acc}]",
                        "ldp q2, q3, [{acc}, #32]",
                        "ldr q4, [{acc}, #64]",
                        "2:",
                        "ldr q7, [{px}], #16",
                        "fcvtn v7.4h, v7.4s",
                        "ldp q16, q17, [{pw}]",
                        "ldp q18, q19, [{pw}, #32]",
                        "ldr q20, [{pw}, #64]",
                        "fmla v0.8h, v16.8h, v7.h[0]",
                        "fmla v1.8h, v17.8h, v7.h[0]",
                        "fmla v2.8h, v18.8h, v7.h[0]",
                        "fmla v3.8h, v19.8h, v7.h[0]",
                        "fmla v4.8h, v20.8h, v7.h[0]",
                        "ldp q16, q17, [{pw}, #80]",
                        "ldp q18, q19, [{pw}, #112]",
                        "ldr q20, [{pw}, #144]",
                        "add {pw}, {pw}, #160",
                        "fmla v0.8h, v16.8h, v7.h[1]",
                        "fmla v1.8h, v17.8h, v7.h[1]",
                        "fmla v2.8h, v18.8h, v7.h[1]",
                        "fmla v3.8h, v19.8h, v7.h[1]",
                        "fmla v4.8h, v20.8h, v7.h[1]",
                        "ldp q16, q17, [{pw}]",
                        "ldp q18, q19, [{pw}, #32]",
                        "ldr q20, [{pw}, #64]",
                        "fmla v0.8h, v16.8h, v7.h[2]",
                        "fmla v1.8h, v17.8h, v7.h[2]",
                        "fmla v2.8h, v18.8h, v7.h[2]",
                        "fmla v3.8h, v19.8h, v7.h[2]",
                        "fmla v4.8h, v20.8h, v7.h[2]",
                        "ldp q16, q17, [{pw}, #80]",
                        "ldp q18, q19, [{pw}, #112]",
                        "ldr q20, [{pw}, #144]",
                        "add {pw}, {pw}, #160",
                        "fmla v0.8h, v16.8h, v7.h[3]",
                        "fmla v1.8h, v17.8h, v7.h[3]",
                        "fmla v2.8h, v18.8h, v7.h[3]",
                        "fmla v3.8h, v19.8h, v7.h[3]",
                        "fmla v4.8h, v20.8h, v7.h[3]",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        "stp q0, q1, [{acc}]",
                        "stp q2, q3, [{acc}, #32]",
                        "str q4, [{acc}, #64]",
                        acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v7") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _,
                        options(nostack),
                    );
                }
                for rem in 0..(n_in & 3) {
                    fp16_accum_1(acc, pw.add(rem * 40), *px.add(rem), 5);
                }
            }
        }};
        (6) => {{
            let mut px = xp;
            let mut pw = w_h;
            let mut cnt = n_in;
            if SKIP_ZERO {
                core::arch::asm!(
                    "ldp q0, q1, [{acc}]",
                    "ldp q2, q3, [{acc}, #32]",
                    "ldp q4, q5, [{acc}, #64]",
                    "2:",
                    "ldr s7, [{px}], #4",
                    "fcmp s7, #0.0",
                    "b.eq 3f",
                    "fcvt h7, s7",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldp q20, q21, [{pw}, #64]",
                    "fmla v0.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v7.h[0]",
                    "fmla v4.8h, v20.8h, v7.h[0]",
                    "fmla v5.8h, v21.8h, v7.h[0]",
                    "3:",
                    "add {pw}, {pw}, #96",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{acc}]",
                    "stp q2, q3, [{acc}, #32]",
                    "stp q4, q5, [{acc}, #64]",
                    acc = in(reg) acc, px = inout(reg) px => _, pw = inout(reg) pw => _, cnt = inout(reg) cnt => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                    options(nostack),
                );
            } else {
                let mut q4 = n_in / 4;
                if q4 > 0 {
                    core::arch::asm!(
                        "ldp q0, q1, [{acc}]",
                        "ldp q2, q3, [{acc}, #32]",
                        "ldp q4, q5, [{acc}, #64]",
                        "2:",
                        "ldr q7, [{px}], #16",
                        "fcvtn v7.4h, v7.4s",
                        "ldp q16, q17, [{pw}]",
                        "ldp q18, q19, [{pw}, #32]",
                        "ldp q20, q21, [{pw}, #64]",
                        "fmla v0.8h, v16.8h, v7.h[0]",
                        "fmla v1.8h, v17.8h, v7.h[0]",
                        "fmla v2.8h, v18.8h, v7.h[0]",
                        "fmla v3.8h, v19.8h, v7.h[0]",
                        "fmla v4.8h, v20.8h, v7.h[0]",
                        "fmla v5.8h, v21.8h, v7.h[0]",
                        "ldp q16, q17, [{pw}, #96]",
                        "ldp q18, q19, [{pw}, #128]",
                        "ldp q20, q21, [{pw}, #160]",
                        "add {pw}, {pw}, #192",
                        "fmla v0.8h, v16.8h, v7.h[1]",
                        "fmla v1.8h, v17.8h, v7.h[1]",
                        "fmla v2.8h, v18.8h, v7.h[1]",
                        "fmla v3.8h, v19.8h, v7.h[1]",
                        "fmla v4.8h, v20.8h, v7.h[1]",
                        "fmla v5.8h, v21.8h, v7.h[1]",
                        "ldp q16, q17, [{pw}]",
                        "ldp q18, q19, [{pw}, #32]",
                        "ldp q20, q21, [{pw}, #64]",
                        "fmla v0.8h, v16.8h, v7.h[2]",
                        "fmla v1.8h, v17.8h, v7.h[2]",
                        "fmla v2.8h, v18.8h, v7.h[2]",
                        "fmla v3.8h, v19.8h, v7.h[2]",
                        "fmla v4.8h, v20.8h, v7.h[2]",
                        "fmla v5.8h, v21.8h, v7.h[2]",
                        "ldp q16, q17, [{pw}, #96]",
                        "ldp q18, q19, [{pw}, #128]",
                        "ldp q20, q21, [{pw}, #160]",
                        "add {pw}, {pw}, #192",
                        "fmla v0.8h, v16.8h, v7.h[3]",
                        "fmla v1.8h, v17.8h, v7.h[3]",
                        "fmla v2.8h, v18.8h, v7.h[3]",
                        "fmla v3.8h, v19.8h, v7.h[3]",
                        "fmla v4.8h, v20.8h, v7.h[3]",
                        "fmla v5.8h, v21.8h, v7.h[3]",
                        "subs {cnt}, {cnt}, #1",
                        "b.ne 2b",
                        "stp q0, q1, [{acc}]",
                        "stp q2, q3, [{acc}, #32]",
                        "stp q4, q5, [{acc}, #64]",
                        acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v7") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
                        options(nostack),
                    );
                }
                for rem in 0..(n_in & 3) {
                    fp16_accum_1(acc, pw.add(rem * 48), *px.add(rem), 6);
                }
            }
        }};
        (8) => {{
            let mut px = xp;
            let mut pw = w_h;
            let mut q4 = n_in / 4;
            if q4 > 0 {
                core::arch::asm!(
                    "ldp q0, q1, [{acc}]",
                    "ldp q2, q3, [{acc}, #32]",
                    "ldp q4, q5, [{acc}, #64]",
                    "ldp q26, q27, [{acc}, #96]",
                    "2:",
                    "ldr q7, [{px}], #16",
                    "fcvtn v7.4h, v7.4s",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldp q20, q21, [{pw}, #64]",
                    "ldp q22, q23, [{pw}, #96]",
                    "fmla v0.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v7.h[0]",
                    "fmla v4.8h, v20.8h, v7.h[0]",
                    "fmla v5.8h, v21.8h, v7.h[0]",
                    "fmla v26.8h, v22.8h, v7.h[0]",
                    "fmla v27.8h, v23.8h, v7.h[0]",
                    "ldp q16, q17, [{pw}, #128]",
                    "ldp q18, q19, [{pw}, #160]",
                    "ldp q20, q21, [{pw}, #192]",
                    "ldp q22, q23, [{pw}, #224]",
                    "fmla v0.8h, v16.8h, v7.h[1]",
                    "fmla v1.8h, v17.8h, v7.h[1]",
                    "fmla v2.8h, v18.8h, v7.h[1]",
                    "fmla v3.8h, v19.8h, v7.h[1]",
                    "fmla v4.8h, v20.8h, v7.h[1]",
                    "fmla v5.8h, v21.8h, v7.h[1]",
                    "fmla v26.8h, v22.8h, v7.h[1]",
                    "fmla v27.8h, v23.8h, v7.h[1]",
                    "add {pw}, {pw}, #256",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldp q20, q21, [{pw}, #64]",
                    "ldp q22, q23, [{pw}, #96]",
                    "fmla v0.8h, v16.8h, v7.h[2]",
                    "fmla v1.8h, v17.8h, v7.h[2]",
                    "fmla v2.8h, v18.8h, v7.h[2]",
                    "fmla v3.8h, v19.8h, v7.h[2]",
                    "fmla v4.8h, v20.8h, v7.h[2]",
                    "fmla v5.8h, v21.8h, v7.h[2]",
                    "fmla v26.8h, v22.8h, v7.h[2]",
                    "fmla v27.8h, v23.8h, v7.h[2]",
                    "ldp q16, q17, [{pw}, #128]",
                    "ldp q18, q19, [{pw}, #160]",
                    "ldp q20, q21, [{pw}, #192]",
                    "ldp q22, q23, [{pw}, #224]",
                    "add {pw}, {pw}, #256",
                    "fmla v0.8h, v16.8h, v7.h[3]",
                    "fmla v1.8h, v17.8h, v7.h[3]",
                    "fmla v2.8h, v18.8h, v7.h[3]",
                    "fmla v3.8h, v19.8h, v7.h[3]",
                    "fmla v4.8h, v20.8h, v7.h[3]",
                    "fmla v5.8h, v21.8h, v7.h[3]",
                    "fmla v26.8h, v22.8h, v7.h[3]",
                    "fmla v27.8h, v23.8h, v7.h[3]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{acc}]",
                    "stp q2, q3, [{acc}, #32]",
                    "stp q4, q5, [{acc}, #64]",
                    "stp q26, q27, [{acc}, #96]",
                    acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v26") _, out("v27") _,
                    options(nostack),
                );
            }
            for rem in 0..(n_in & 3) {
                fp16_accum_1(acc, pw.add(rem * 64), *px.add(rem), 8);
            }
        }};
        (10) => {{
            let mut px = xp;
            let mut pw = w_h;
            let mut q4 = n_in / 4;
            if q4 > 0 {
                core::arch::asm!(
                    "ldp q0, q1, [{acc}]",
                    "ldp q2, q3, [{acc}, #32]",
                    "ldp q4, q5, [{acc}, #64]",
                    "ldp q26, q27, [{acc}, #96]",
                    "ldp q28, q29, [{acc}, #128]",
                    "2:",
                    "ldr q7, [{px}], #16",
                    "fcvtn v7.4h, v7.4s",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldp q20, q21, [{pw}, #64]",
                    "ldp q22, q23, [{pw}, #96]",
                    "ldp q24, q25, [{pw}, #128]",
                    "fmla v0.8h, v16.8h, v7.h[0]",
                    "fmla v1.8h, v17.8h, v7.h[0]",
                    "fmla v2.8h, v18.8h, v7.h[0]",
                    "fmla v3.8h, v19.8h, v7.h[0]",
                    "fmla v4.8h, v20.8h, v7.h[0]",
                    "fmla v5.8h, v21.8h, v7.h[0]",
                    "fmla v26.8h, v22.8h, v7.h[0]",
                    "fmla v27.8h, v23.8h, v7.h[0]",
                    "fmla v28.8h, v24.8h, v7.h[0]",
                    "fmla v29.8h, v25.8h, v7.h[0]",
                    "ldp q16, q17, [{pw}, #160]",
                    "ldp q18, q19, [{pw}, #192]",
                    "ldp q20, q21, [{pw}, #224]",
                    "ldp q22, q23, [{pw}, #256]",
                    "ldp q24, q25, [{pw}, #288]",
                    "fmla v0.8h, v16.8h, v7.h[1]",
                    "fmla v1.8h, v17.8h, v7.h[1]",
                    "fmla v2.8h, v18.8h, v7.h[1]",
                    "fmla v3.8h, v19.8h, v7.h[1]",
                    "fmla v4.8h, v20.8h, v7.h[1]",
                    "fmla v5.8h, v21.8h, v7.h[1]",
                    "fmla v26.8h, v22.8h, v7.h[1]",
                    "fmla v27.8h, v23.8h, v7.h[1]",
                    "fmla v28.8h, v24.8h, v7.h[1]",
                    "fmla v29.8h, v25.8h, v7.h[1]",
                    "add {pw}, {pw}, #320",
                    "ldp q16, q17, [{pw}]",
                    "ldp q18, q19, [{pw}, #32]",
                    "ldp q20, q21, [{pw}, #64]",
                    "ldp q22, q23, [{pw}, #96]",
                    "ldp q24, q25, [{pw}, #128]",
                    "fmla v0.8h, v16.8h, v7.h[2]",
                    "fmla v1.8h, v17.8h, v7.h[2]",
                    "fmla v2.8h, v18.8h, v7.h[2]",
                    "fmla v3.8h, v19.8h, v7.h[2]",
                    "fmla v4.8h, v20.8h, v7.h[2]",
                    "fmla v5.8h, v21.8h, v7.h[2]",
                    "fmla v26.8h, v22.8h, v7.h[2]",
                    "fmla v27.8h, v23.8h, v7.h[2]",
                    "fmla v28.8h, v24.8h, v7.h[2]",
                    "fmla v29.8h, v25.8h, v7.h[2]",
                    "ldp q16, q17, [{pw}, #160]",
                    "ldp q18, q19, [{pw}, #192]",
                    "ldp q20, q21, [{pw}, #224]",
                    "ldp q22, q23, [{pw}, #256]",
                    "ldp q24, q25, [{pw}, #288]",
                    "add {pw}, {pw}, #320",
                    "fmla v0.8h, v16.8h, v7.h[3]",
                    "fmla v1.8h, v17.8h, v7.h[3]",
                    "fmla v2.8h, v18.8h, v7.h[3]",
                    "fmla v3.8h, v19.8h, v7.h[3]",
                    "fmla v4.8h, v20.8h, v7.h[3]",
                    "fmla v5.8h, v21.8h, v7.h[3]",
                    "fmla v26.8h, v22.8h, v7.h[3]",
                    "fmla v27.8h, v23.8h, v7.h[3]",
                    "fmla v28.8h, v24.8h, v7.h[3]",
                    "fmla v29.8h, v25.8h, v7.h[3]",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "stp q0, q1, [{acc}]",
                    "stp q2, q3, [{acc}, #32]",
                    "stp q4, q5, [{acc}, #64]",
                    "stp q26, q27, [{acc}, #96]",
                    "stp q28, q29, [{acc}, #128]",
                    acc = in(reg) acc, px = inout(reg) px, pw = inout(reg) pw, cnt = inout(reg) q4 => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _,
                    out("v26") _, out("v27") _, out("v28") _, out("v29") _,
                    options(nostack),
                );
            }
            for rem in 0..(n_in & 3) {
                fp16_accum_1(acc, pw.add(rem * 80), *px.add(rem), 10);
            }
        }};
    }
    match out_pad8 / 8 {
        3 => run_nv!(3),
        4 => run_nv!(4),
        5 => run_nv!(5),
        6 => run_nv!(6),
        8 if !SKIP_ZERO => run_nv!(8),
        10 if !SKIP_ZERO => run_nv!(10),
        nv => {
            for (k, &xk) in x.iter().enumerate() {
                if SKIP_ZERO && xk == 0.0 {
                    continue;
                }
                fp16_accum_1(acc, w_h.add(k * out_pad8), xk, nv);
            }
        }
    }
}

/// Fast column-major FP32 fallback `out += W_t[k] * x[k]`.
#[inline(always)]
fn matvec_f32_add<const SKIP_ZERO: bool>(out: &mut [f32], x: &[f32], w_t: &[f32], out_pad: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let v_out = out_pad / 4;
        let op = out.as_mut_ptr();
        let wp = w_t.as_ptr();
        for (k, &xk) in x.iter().enumerate() {
            if SKIP_ZERO && xk == 0.0 {
                continue;
            }
            let vx = vdupq_n_f32(xk);
            let row = wp.add(k * out_pad);
            for c in 0..v_out {
                let off = c * 4;
                let a = vld1q_f32(op.add(off));
                let w = vld1q_f32(row.add(off));
                vst1q_f32(op.add(off), vfmaq_f32(a, w, vx));
            }
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let op = out.as_mut_ptr();
        let wp = w_t.as_ptr();
        for (k, &xk) in x.iter().enumerate() {
            if SKIP_ZERO && xk == 0.0 {
                continue;
            }
            let vx = f32x4_splat(xk);
            let row = wp.add(k * out_pad);
            let mut off = 0usize;
            while off + 8 <= out_pad {
                let a0 = v128_load(op.add(off) as *const v128);
                let a1 = v128_load(op.add(off + 4) as *const v128);
                let w0 = v128_load(row.add(off) as *const v128);
                let w1 = v128_load(row.add(off + 4) as *const v128);
                v128_store(op.add(off) as *mut v128, f32x4_add(a0, f32x4_mul(w0, vx)));
                v128_store(op.add(off + 4) as *mut v128, f32x4_add(a1, f32x4_mul(w1, vx)));
                off += 8;
            }
            while off + 4 <= out_pad {
                let a0 = v128_load(op.add(off) as *const v128);
                let w0 = v128_load(row.add(off) as *const v128);
                v128_store(op.add(off) as *mut v128, f32x4_add(a0, f32x4_mul(w0, vx)));
                off += 4;
            }
        }
        return;
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for (k, &xk) in x.iter().enumerate() {
            if SKIP_ZERO && xk == 0.0 {
                continue;
            }
            let row = &w_t[k * out_pad..(k + 1) * out_pad];
            for r in 0..out_pad {
                out[r] += row[r] * xk;
            }
        }
    }
}

/// Tiled FP32 matrix packed in 8-column blocks `[n_tiles][k_len][8]` for contiguous WASM `simd128` GEMM.
#[derive(Clone, Debug, Default)]
pub struct TiledF32Matrix {
    pub k_len: usize,
    pub n_pad: usize,
    pub n_tiles: usize,
    pub data: Vec<f32>,
}

impl TiledF32Matrix {
    pub fn from_row_major(w_t: &[f32], k_len: usize, n_pad: usize) -> Self {
        debug_assert_eq!(n_pad % 8, 0);
        let n_tiles = n_pad / 8;
        let mut data = vec![0.0f32; n_tiles * k_len * 8];
        for t in 0..n_tiles {
            let col0 = t * 8;
            let dst_base = t * k_len * 8;
            for k in 0..k_len {
                let src = k * n_pad + col0;
                let dst = dst_base + k * 8;
                data[dst..dst + 8].copy_from_slice(&w_t[src..src + 8]);
            }
        }
        Self { k_len, n_pad, n_tiles, data }
    }
}

/// Split-QMat INT8 weight matrix packed in Layout-2 `[n_tiles][k_pairs][16]` (`i8`) for
/// standard WASM `simd128` `i32x4_dot_i16x8` (`i16x8_extend_{low,high}_i8x16`, zero horizontal sum!).
#[derive(Clone, Debug, Default)]
pub struct WasmQMat {
    pub k_in: usize,
    pub k_pairs: usize,
    pub n_pad: usize,
    pub n_tiles: usize,
    pub blocks: Vec<[i8; 16]>,
    pub scales: Vec<f32>,
}

impl WasmQMat {
    pub fn from_row_major(w_t: &[f32], k_in: usize, n_pad: usize) -> Self {
        debug_assert_eq!(n_pad % 8, 0);
        let n_tiles = n_pad / 8;
        let k_pairs = (k_in + 1) >> 1;
        let mut scales = vec![1.0f32 / 127.0; n_pad];
        for o in 0..n_pad {
            let mut amax = 0.0f32;
            for k in 0..k_in {
                let a = w_t[k * n_pad + o].abs();
                if a > amax {
                    amax = a;
                }
            }
            scales[o] = amax.max(1e-8) / 127.0;
        }
        let mut blocks = vec![[0i8; 16]; n_tiles * k_pairs];
        for t in 0..n_tiles {
            let o0 = t * 8;
            for kp in 0..k_pairs {
                let k0 = kp * 2;
                let k1 = k0 + 1;
                let mut blk = [0i8; 16];
                for c in 0..8 {
                    let o = o0 + c;
                    let inv = 1.0 / scales[o];
                    let q0 = (w_t[k0 * n_pad + o] * inv).round().clamp(-127.0, 127.0) as i8;
                    let q1 = if k1 < k_in {
                        (w_t[k1 * n_pad + o] * inv).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0i8
                    };
                    blk[c * 2] = q0;
                    blk[c * 2 + 1] = q1;
                }
                blocks[t * k_pairs + kp] = blk;
            }
        }
        Self { k_in, k_pairs, n_pad, n_tiles, blocks, scales }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn wasm_f32_gemm_batch(
    mat: &TiledF32Matrix,
    x_rows: &[*const f32; 6],
    init_rows: &[*const f32; 6],
    out_rows: &[*mut f32; 6],
    n_rows: usize,
) {
    use core::arch::wasm32::*;
    if n_rows == 0 {
        return;
    }
    let k_len = mat.k_len;
    let mut row_base = 0usize;
    while row_base < n_rows {
        let rem = n_rows - row_base;
        if rem >= 6 {
            let x0 = x_rows[row_base];
            let x1 = x_rows[row_base + 1];
            let x2 = x_rows[row_base + 2];
            let x3 = x_rows[row_base + 3];
            let x4 = x_rows[row_base + 4];
            let x5 = x_rows[row_base + 5];
            let i0 = init_rows[row_base];
            let i1 = init_rows[row_base + 1];
            let i2 = init_rows[row_base + 2];
            let i3 = init_rows[row_base + 3];
            let i4 = init_rows[row_base + 4];
            let i5 = init_rows[row_base + 5];
            let o0 = out_rows[row_base];
            let o1 = out_rows[row_base + 1];
            let o2 = out_rows[row_base + 2];
            let o3 = out_rows[row_base + 3];
            let o4 = out_rows[row_base + 4];
            let o5 = out_rows[row_base + 5];
            for t in 0..mat.n_tiles {
                let col = t * 8;
                let mut a0l = v128_load(i0.add(col) as *const v128);
                let mut a0h = v128_load(i0.add(col + 4) as *const v128);
                let mut a1l = v128_load(i1.add(col) as *const v128);
                let mut a1h = v128_load(i1.add(col + 4) as *const v128);
                let mut a2l = v128_load(i2.add(col) as *const v128);
                let mut a2h = v128_load(i2.add(col + 4) as *const v128);
                let mut a3l = v128_load(i3.add(col) as *const v128);
                let mut a3h = v128_load(i3.add(col + 4) as *const v128);
                let mut a4l = v128_load(i4.add(col) as *const v128);
                let mut a4h = v128_load(i4.add(col + 4) as *const v128);
                let mut a5l = v128_load(i5.add(col) as *const v128);
                let mut a5h = v128_load(i5.add(col + 4) as *const v128);
                let mut wp = mat.data.as_ptr().add(t * k_len * 8);
                for k in 0..k_len {
                    let wl = v128_load(wp as *const v128);
                    let wh = v128_load(wp.add(4) as *const v128);
                    wp = wp.add(8);
                    let v0 = v128_load32_splat(x0.add(k) as *const u32);
                    a0l = f32x4_add(a0l, f32x4_mul(wl, v0));
                    a0h = f32x4_add(a0h, f32x4_mul(wh, v0));
                    let v1 = v128_load32_splat(x1.add(k) as *const u32);
                    a1l = f32x4_add(a1l, f32x4_mul(wl, v1));
                    a1h = f32x4_add(a1h, f32x4_mul(wh, v1));
                    let v2 = v128_load32_splat(x2.add(k) as *const u32);
                    a2l = f32x4_add(a2l, f32x4_mul(wl, v2));
                    a2h = f32x4_add(a2h, f32x4_mul(wh, v2));
                    let v3 = v128_load32_splat(x3.add(k) as *const u32);
                    a3l = f32x4_add(a3l, f32x4_mul(wl, v3));
                    a3h = f32x4_add(a3h, f32x4_mul(wh, v3));
                    let v4 = v128_load32_splat(x4.add(k) as *const u32);
                    a4l = f32x4_add(a4l, f32x4_mul(wl, v4));
                    a4h = f32x4_add(a4h, f32x4_mul(wh, v4));
                    let v5 = v128_load32_splat(x5.add(k) as *const u32);
                    a5l = f32x4_add(a5l, f32x4_mul(wl, v5));
                    a5h = f32x4_add(a5h, f32x4_mul(wh, v5));
                }
                v128_store(o0.add(col) as *mut v128, a0l);
                v128_store(o0.add(col + 4) as *mut v128, a0h);
                v128_store(o1.add(col) as *mut v128, a1l);
                v128_store(o1.add(col + 4) as *mut v128, a1h);
                v128_store(o2.add(col) as *mut v128, a2l);
                v128_store(o2.add(col + 4) as *mut v128, a2h);
                v128_store(o3.add(col) as *mut v128, a3l);
                v128_store(o3.add(col + 4) as *mut v128, a3h);
                v128_store(o4.add(col) as *mut v128, a4l);
                v128_store(o4.add(col + 4) as *mut v128, a4h);
                v128_store(o5.add(col) as *mut v128, a5l);
                v128_store(o5.add(col + 4) as *mut v128, a5h);
            }
            row_base += 6;
        } else if rem >= 3 {
            let x0 = x_rows[row_base];
            let x1 = x_rows[row_base + 1];
            let x2 = x_rows[row_base + 2];
            let i0 = init_rows[row_base];
            let i1 = init_rows[row_base + 1];
            let i2 = init_rows[row_base + 2];
            let o0 = out_rows[row_base];
            let o1 = out_rows[row_base + 1];
            let o2 = out_rows[row_base + 2];
            for t in 0..mat.n_tiles {
                let col = t * 8;
                let mut a0l = v128_load(i0.add(col) as *const v128);
                let mut a0h = v128_load(i0.add(col + 4) as *const v128);
                let mut a1l = v128_load(i1.add(col) as *const v128);
                let mut a1h = v128_load(i1.add(col + 4) as *const v128);
                let mut a2l = v128_load(i2.add(col) as *const v128);
                let mut a2h = v128_load(i2.add(col + 4) as *const v128);
                let mut wp = mat.data.as_ptr().add(t * k_len * 8);
                for k in 0..k_len {
                    let wl = v128_load(wp as *const v128);
                    let wh = v128_load(wp.add(4) as *const v128);
                    wp = wp.add(8);
                    let v0 = f32x4_splat(*x0.add(k));
                    a0l = f32x4_add(a0l, f32x4_mul(wl, v0));
                    a0h = f32x4_add(a0h, f32x4_mul(wh, v0));
                    let v1 = f32x4_splat(*x1.add(k));
                    a1l = f32x4_add(a1l, f32x4_mul(wl, v1));
                    a1h = f32x4_add(a1h, f32x4_mul(wh, v1));
                    let v2 = f32x4_splat(*x2.add(k));
                    a2l = f32x4_add(a2l, f32x4_mul(wl, v2));
                    a2h = f32x4_add(a2h, f32x4_mul(wh, v2));
                }
                v128_store(o0.add(col) as *mut v128, a0l);
                v128_store(o0.add(col + 4) as *mut v128, a0h);
                v128_store(o1.add(col) as *mut v128, a1l);
                v128_store(o1.add(col + 4) as *mut v128, a1h);
                v128_store(o2.add(col) as *mut v128, a2l);
                v128_store(o2.add(col + 4) as *mut v128, a2h);
            }
            row_base += 3;
        } else if rem == 2 {
            let x0 = x_rows[row_base];
            let x1 = x_rows[row_base + 1];
            let i0 = init_rows[row_base];
            let i1 = init_rows[row_base + 1];
            let o0 = out_rows[row_base];
            let o1 = out_rows[row_base + 1];
            for t in 0..mat.n_tiles {
                let col = t * 8;
                let mut a0l = v128_load(i0.add(col) as *const v128);
                let mut a0h = v128_load(i0.add(col + 4) as *const v128);
                let mut a1l = v128_load(i1.add(col) as *const v128);
                let mut a1h = v128_load(i1.add(col + 4) as *const v128);
                let mut wp = mat.data.as_ptr().add(t * k_len * 8);
                for k in 0..k_len {
                    let wl = v128_load(wp as *const v128);
                    let wh = v128_load(wp.add(4) as *const v128);
                    wp = wp.add(8);
                    let v0 = f32x4_splat(*x0.add(k));
                    a0l = f32x4_add(a0l, f32x4_mul(wl, v0));
                    a0h = f32x4_add(a0h, f32x4_mul(wh, v0));
                    let v1 = f32x4_splat(*x1.add(k));
                    a1l = f32x4_add(a1l, f32x4_mul(wl, v1));
                    a1h = f32x4_add(a1h, f32x4_mul(wh, v1));
                }
                v128_store(o0.add(col) as *mut v128, a0l);
                v128_store(o0.add(col + 4) as *mut v128, a0h);
                v128_store(o1.add(col) as *mut v128, a1l);
                v128_store(o1.add(col + 4) as *mut v128, a1h);
            }
            row_base += 2;
        } else {
            let x0 = x_rows[row_base];
            let i0 = init_rows[row_base];
            let o0 = out_rows[row_base];
            for t in 0..mat.n_tiles {
                let col = t * 8;
                let mut a0l = v128_load(i0.add(col) as *const v128);
                let mut a0h = v128_load(i0.add(col + 4) as *const v128);
                let mut wp = mat.data.as_ptr().add(t * k_len * 8);
                for k in 0..k_len {
                    let wl = v128_load(wp as *const v128);
                    let wh = v128_load(wp.add(4) as *const v128);
                    wp = wp.add(8);
                    let v0 = f32x4_splat(*x0.add(k));
                    a0l = f32x4_add(a0l, f32x4_mul(wl, v0));
                    a0h = f32x4_add(a0h, f32x4_mul(wh, v0));
                }
                v128_store(o0.add(col) as *mut v128, a0l);
                v128_store(o0.add(col + 4) as *mut v128, a0h);
            }
            row_base += 1;
        }
    }
}

/// Quantize a float row `x[0..k_in]` into 12-bit signed `i16` pairs (`[-4095, 4095]`) packed as `u32`.
/// Strictly odd-symmetric (`quant(-x) == -quant(x)` bit-for-bit via IEEE `f32x4_nearest`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn quantize_row_i16_pairs(x: *const f32, k_in: usize, out_pairs: *mut u32) -> f32 {
    use core::arch::wasm32::*;
    let mut vmax = f32x4_splat(0.0);
    let mut k = 0usize;
    while k + 4 <= k_in {
        vmax = f32x4_max(vmax, f32x4_abs(v128_load(x.add(k) as *const v128)));
        k += 4;
    }
    let mut amax = f32x4_extract_lane::<0>(vmax)
        .max(f32x4_extract_lane::<1>(vmax))
        .max(f32x4_extract_lane::<2>(vmax))
        .max(f32x4_extract_lane::<3>(vmax));
    while k < k_in {
        amax = amax.max((*x.add(k)).abs());
        k += 1;
    }
    if amax == 0.0 || !amax.is_finite() {
        let kp = (k_in + 1) >> 1;
        std::ptr::write_bytes(out_pairs, 0, kp);
        return 0.0;
    }
    const QMAX: f32 = 4095.0;
    let scale = amax * (1.0 / QMAX);
    let inv = QMAX / amax;
    let vinv = f32x4_splat(inv);
    let vlo = f32x4_splat(-QMAX);
    let vhi = f32x4_splat(QMAX);
    let mut i = 0usize;
    while i + 8 <= k_in {
        let a = f32x4_min(
            f32x4_max(f32x4_nearest(f32x4_mul(v128_load(x.add(i) as *const v128), vinv)), vlo),
            vhi,
        );
        let b = f32x4_min(
            f32x4_max(f32x4_nearest(f32x4_mul(v128_load(x.add(i + 4) as *const v128), vinv)), vlo),
            vhi,
        );
        let packed = i16x8_narrow_i32x4(i32x4_trunc_sat_f32x4(a), i32x4_trunc_sat_f32x4(b));
        v128_store(out_pairs.add(i >> 1) as *mut v128, packed);
        i += 8;
    }
    while i < k_in {
        let q0 = ((*x.add(i) * inv).round_ties_even().clamp(-QMAX, QMAX)) as i16;
        let q1 = if i + 1 < k_in {
            ((*x.add(i + 1) * inv).round_ties_even().clamp(-QMAX, QMAX)) as i16
        } else {
            0i16
        };
        *out_pairs.add(i >> 1) = ((q0 as u16) as u32) | (((q1 as u16) as u32) << 16);
        i += 2;
    }
    scale
}

/// Batched WASM `simd128` Split-QMat INT8 (`i32x4_dot_i16x8`, Layout-2, zero horizontal sum) GEMM.
/// Supports `k_limit <= qm.k_in` (e.g. `d_mon` vs `3*d_mon` for `w1`).
/// Uses `6×8`, `5×8`, `4×8`, `3×8`, `2×16`, `1×16` microkernels + `MaybeUninit` scratch + 2× `kp` unroll.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn wasm_q8_gemm_batch_k(
    qm: &WasmQMat,
    k_limit: usize,
    x_rows: &[*const f32; 6],
    init_rows: &[*const f32; 6],
    out_rows: &[*mut f32; 6],
    n_rows: usize,
) {
    use core::arch::wasm32::*;
    if n_rows == 0 || k_limit == 0 {
        return;
    }
    let kp_lim = (k_limit + 1) >> 1;
    let kp_even = kp_lim & !1;
    let mut xq_u = MaybeUninit::<[[u32; 96]; 6]>::uninit();
    let xq = xq_u.as_mut_ptr() as *mut [u32; 96];
    let mut xsc = [0.0f32; 6];
    for r in 0..n_rows {
        xsc[r] = quantize_row_i16_pairs(x_rows[r], k_limit, (*xq.add(r)).as_mut_ptr());
    }
    let sc_ptr = qm.scales.as_ptr();
    let blk_ptr = qm.blocks.as_ptr();
    let k_stride = qm.k_pairs;
    let z = i32x4_splat(0);

    macro_rules! finish_row_tile {
        ($r:expr, $col:expr, $al:expr, $ah:expr, $sx:expr, $cl:expr, $ch:expr) => {{
            let mut fl = f32x4_mul(f32x4_convert_i32x4($al), f32x4_mul($sx, $cl));
            let mut fh = f32x4_mul(f32x4_convert_i32x4($ah), f32x4_mul($sx, $ch));
            let ip = init_rows[$r];
            if !ip.is_null() {
                fl = f32x4_add(v128_load(ip.add($col) as *const v128), fl);
                fh = f32x4_add(v128_load(ip.add($col + 4) as *const v128), fh);
            }
            let op = out_rows[$r];
            v128_store(op.add($col) as *mut v128, fl);
            v128_store(op.add($col + 4) as *mut v128, fh);
        }};
    }

    match n_rows {
        6 => {
            let p0 = (*xq.add(0)).as_ptr();
            let p1 = (*xq.add(1)).as_ptr();
            let p2 = (*xq.add(2)).as_ptr();
            let p3 = (*xq.add(3)).as_ptr();
            let p4 = (*xq.add(4)).as_ptr();
            let p5 = (*xq.add(5)).as_ptr();
            let s0 = f32x4_splat(xsc[0]);
            let s1 = f32x4_splat(xsc[1]);
            let s2 = f32x4_splat(xsc[2]);
            let s3 = f32x4_splat(xsc[3]);
            let s4 = f32x4_splat(xsc[4]);
            let s5 = f32x4_splat(xsc[5]);
            for t in 0..qm.n_tiles {
                let col = t * 8;
                let mut a0l = z; let mut a0h = z;
                let mut a1l = z; let mut a1h = z;
                let mut a2l = z; let mut a2h = z;
                let mut a3l = z; let mut a3h = z;
                let mut a4l = z; let mut a4h = z;
                let mut a5l = z; let mut a5h = z;
                let mut bp = blk_ptr.add(t * k_stride);
                let mut kp = 0usize;
                while kp < kp_even {
                    let wb0 = v128_load(bp as *const v128);
                    let wb1 = v128_load(bp.add(1) as *const v128);
                    bp = bp.add(2);
                    let wl0 = i16x8_extend_low_i8x16(wb0);
                    let wh0 = i16x8_extend_high_i8x16(wb0);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl0));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh0));
                    let v1 = v128_load32_splat(p1.add(kp));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl0));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh0));
                    let v2 = v128_load32_splat(p2.add(kp));
                    a2l = i32x4_add(a2l, i32x4_dot_i16x8(v2, wl0));
                    a2h = i32x4_add(a2h, i32x4_dot_i16x8(v2, wh0));
                    let v3 = v128_load32_splat(p3.add(kp));
                    a3l = i32x4_add(a3l, i32x4_dot_i16x8(v3, wl0));
                    a3h = i32x4_add(a3h, i32x4_dot_i16x8(v3, wh0));
                    let v4 = v128_load32_splat(p4.add(kp));
                    a4l = i32x4_add(a4l, i32x4_dot_i16x8(v4, wl0));
                    a4h = i32x4_add(a4h, i32x4_dot_i16x8(v4, wh0));
                    let v5 = v128_load32_splat(p5.add(kp));
                    a5l = i32x4_add(a5l, i32x4_dot_i16x8(v5, wl0));
                    a5h = i32x4_add(a5h, i32x4_dot_i16x8(v5, wh0));

                    let wl1 = i16x8_extend_low_i8x16(wb1);
                    let wh1 = i16x8_extend_high_i8x16(wb1);
                    let k1 = kp + 1;
                    let v0 = v128_load32_splat(p0.add(k1));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl1));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh1));
                    let v1 = v128_load32_splat(p1.add(k1));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl1));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh1));
                    let v2 = v128_load32_splat(p2.add(k1));
                    a2l = i32x4_add(a2l, i32x4_dot_i16x8(v2, wl1));
                    a2h = i32x4_add(a2h, i32x4_dot_i16x8(v2, wh1));
                    let v3 = v128_load32_splat(p3.add(k1));
                    a3l = i32x4_add(a3l, i32x4_dot_i16x8(v3, wl1));
                    a3h = i32x4_add(a3h, i32x4_dot_i16x8(v3, wh1));
                    let v4 = v128_load32_splat(p4.add(k1));
                    a4l = i32x4_add(a4l, i32x4_dot_i16x8(v4, wl1));
                    a4h = i32x4_add(a4h, i32x4_dot_i16x8(v4, wh1));
                    let v5 = v128_load32_splat(p5.add(k1));
                    a5l = i32x4_add(a5l, i32x4_dot_i16x8(v5, wl1));
                    a5h = i32x4_add(a5h, i32x4_dot_i16x8(v5, wh1));
                    kp += 2;
                }
                if kp < kp_lim {
                    let wb = v128_load(bp as *const v128);
                    let wl = i16x8_extend_low_i8x16(wb);
                    let wh = i16x8_extend_high_i8x16(wb);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh));
                    let v1 = v128_load32_splat(p1.add(kp));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh));
                    let v2 = v128_load32_splat(p2.add(kp));
                    a2l = i32x4_add(a2l, i32x4_dot_i16x8(v2, wl));
                    a2h = i32x4_add(a2h, i32x4_dot_i16x8(v2, wh));
                    let v3 = v128_load32_splat(p3.add(kp));
                    a3l = i32x4_add(a3l, i32x4_dot_i16x8(v3, wl));
                    a3h = i32x4_add(a3h, i32x4_dot_i16x8(v3, wh));
                    let v4 = v128_load32_splat(p4.add(kp));
                    a4l = i32x4_add(a4l, i32x4_dot_i16x8(v4, wl));
                    a4h = i32x4_add(a4h, i32x4_dot_i16x8(v4, wh));
                    let v5 = v128_load32_splat(p5.add(kp));
                    a5l = i32x4_add(a5l, i32x4_dot_i16x8(v5, wl));
                    a5h = i32x4_add(a5h, i32x4_dot_i16x8(v5, wh));
                }
                let cl = v128_load(sc_ptr.add(col) as *const v128);
                let ch = v128_load(sc_ptr.add(col + 4) as *const v128);
                finish_row_tile!(0, col, a0l, a0h, s0, cl, ch);
                finish_row_tile!(1, col, a1l, a1h, s1, cl, ch);
                finish_row_tile!(2, col, a2l, a2h, s2, cl, ch);
                finish_row_tile!(3, col, a3l, a3h, s3, cl, ch);
                finish_row_tile!(4, col, a4l, a4h, s4, cl, ch);
                finish_row_tile!(5, col, a5l, a5h, s5, cl, ch);
            }
        }
        5 => {
            let p0 = (*xq.add(0)).as_ptr();
            let p1 = (*xq.add(1)).as_ptr();
            let p2 = (*xq.add(2)).as_ptr();
            let p3 = (*xq.add(3)).as_ptr();
            let p4 = (*xq.add(4)).as_ptr();
            let s0 = f32x4_splat(xsc[0]);
            let s1 = f32x4_splat(xsc[1]);
            let s2 = f32x4_splat(xsc[2]);
            let s3 = f32x4_splat(xsc[3]);
            let s4 = f32x4_splat(xsc[4]);
            for t in 0..qm.n_tiles {
                let col = t * 8;
                let mut a0l = z; let mut a0h = z;
                let mut a1l = z; let mut a1h = z;
                let mut a2l = z; let mut a2h = z;
                let mut a3l = z; let mut a3h = z;
                let mut a4l = z; let mut a4h = z;
                let mut bp = blk_ptr.add(t * k_stride);
                for kp in 0..kp_lim {
                    let wb = v128_load(bp as *const v128);
                    bp = bp.add(1);
                    let wl = i16x8_extend_low_i8x16(wb);
                    let wh = i16x8_extend_high_i8x16(wb);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh));
                    let v1 = v128_load32_splat(p1.add(kp));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh));
                    let v2 = v128_load32_splat(p2.add(kp));
                    a2l = i32x4_add(a2l, i32x4_dot_i16x8(v2, wl));
                    a2h = i32x4_add(a2h, i32x4_dot_i16x8(v2, wh));
                    let v3 = v128_load32_splat(p3.add(kp));
                    a3l = i32x4_add(a3l, i32x4_dot_i16x8(v3, wl));
                    a3h = i32x4_add(a3h, i32x4_dot_i16x8(v3, wh));
                    let v4 = v128_load32_splat(p4.add(kp));
                    a4l = i32x4_add(a4l, i32x4_dot_i16x8(v4, wl));
                    a4h = i32x4_add(a4h, i32x4_dot_i16x8(v4, wh));
                }
                let cl = v128_load(sc_ptr.add(col) as *const v128);
                let ch = v128_load(sc_ptr.add(col + 4) as *const v128);
                finish_row_tile!(0, col, a0l, a0h, s0, cl, ch);
                finish_row_tile!(1, col, a1l, a1h, s1, cl, ch);
                finish_row_tile!(2, col, a2l, a2h, s2, cl, ch);
                finish_row_tile!(3, col, a3l, a3h, s3, cl, ch);
                finish_row_tile!(4, col, a4l, a4h, s4, cl, ch);
            }
        }
        4 => {
            let p0 = (*xq.add(0)).as_ptr();
            let p1 = (*xq.add(1)).as_ptr();
            let p2 = (*xq.add(2)).as_ptr();
            let p3 = (*xq.add(3)).as_ptr();
            let s0 = f32x4_splat(xsc[0]);
            let s1 = f32x4_splat(xsc[1]);
            let s2 = f32x4_splat(xsc[2]);
            let s3 = f32x4_splat(xsc[3]);
            for t in 0..qm.n_tiles {
                let col = t * 8;
                let mut a0l = z; let mut a0h = z;
                let mut a1l = z; let mut a1h = z;
                let mut a2l = z; let mut a2h = z;
                let mut a3l = z; let mut a3h = z;
                let mut bp = blk_ptr.add(t * k_stride);
                for kp in 0..kp_lim {
                    let wb = v128_load(bp as *const v128);
                    bp = bp.add(1);
                    let wl = i16x8_extend_low_i8x16(wb);
                    let wh = i16x8_extend_high_i8x16(wb);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh));
                    let v1 = v128_load32_splat(p1.add(kp));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh));
                    let v2 = v128_load32_splat(p2.add(kp));
                    a2l = i32x4_add(a2l, i32x4_dot_i16x8(v2, wl));
                    a2h = i32x4_add(a2h, i32x4_dot_i16x8(v2, wh));
                    let v3 = v128_load32_splat(p3.add(kp));
                    a3l = i32x4_add(a3l, i32x4_dot_i16x8(v3, wl));
                    a3h = i32x4_add(a3h, i32x4_dot_i16x8(v3, wh));
                }
                let cl = v128_load(sc_ptr.add(col) as *const v128);
                let ch = v128_load(sc_ptr.add(col + 4) as *const v128);
                finish_row_tile!(0, col, a0l, a0h, s0, cl, ch);
                finish_row_tile!(1, col, a1l, a1h, s1, cl, ch);
                finish_row_tile!(2, col, a2l, a2h, s2, cl, ch);
                finish_row_tile!(3, col, a3l, a3h, s3, cl, ch);
            }
        }
        3 => {
            let p0 = (*xq.add(0)).as_ptr();
            let p1 = (*xq.add(1)).as_ptr();
            let p2 = (*xq.add(2)).as_ptr();
            let s0 = f32x4_splat(xsc[0]);
            let s1 = f32x4_splat(xsc[1]);
            let s2 = f32x4_splat(xsc[2]);
            for t in 0..qm.n_tiles {
                let col = t * 8;
                let mut a0l = z; let mut a0h = z;
                let mut a1l = z; let mut a1h = z;
                let mut a2l = z; let mut a2h = z;
                let mut bp = blk_ptr.add(t * k_stride);
                for kp in 0..kp_lim {
                    let wb = v128_load(bp as *const v128);
                    bp = bp.add(1);
                    let wl = i16x8_extend_low_i8x16(wb);
                    let wh = i16x8_extend_high_i8x16(wb);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh));
                    let v1 = v128_load32_splat(p1.add(kp));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh));
                    let v2 = v128_load32_splat(p2.add(kp));
                    a2l = i32x4_add(a2l, i32x4_dot_i16x8(v2, wl));
                    a2h = i32x4_add(a2h, i32x4_dot_i16x8(v2, wh));
                }
                let cl = v128_load(sc_ptr.add(col) as *const v128);
                let ch = v128_load(sc_ptr.add(col + 4) as *const v128);
                finish_row_tile!(0, col, a0l, a0h, s0, cl, ch);
                finish_row_tile!(1, col, a1l, a1h, s1, cl, ch);
                finish_row_tile!(2, col, a2l, a2h, s2, cl, ch);
            }
        }
        2 => {
            let p0 = (*xq.add(0)).as_ptr();
            let p1 = (*xq.add(1)).as_ptr();
            let s0 = f32x4_splat(xsc[0]);
            let s1 = f32x4_splat(xsc[1]);
            let mut t = 0usize;
            while t + 2 <= qm.n_tiles {
                let col0 = t * 8;
                let col1 = col0 + 8;
                let mut a00 = z; let mut a01 = z; let mut a02 = z; let mut a03 = z;
                let mut a10 = z; let mut a11 = z; let mut a12 = z; let mut a13 = z;
                let mut bp0 = blk_ptr.add(t * k_stride);
                let mut bp1 = blk_ptr.add((t + 1) * k_stride);
                for kp in 0..kp_lim {
                    let v0 = v128_load32_splat(p0.add(kp));
                    let v1 = v128_load32_splat(p1.add(kp));
                    let wb0 = v128_load(bp0 as *const v128);
                    bp0 = bp0.add(1);
                    let wl0 = i16x8_extend_low_i8x16(wb0);
                    let wh0 = i16x8_extend_high_i8x16(wb0);
                    a00 = i32x4_add(a00, i32x4_dot_i16x8(v0, wl0));
                    a01 = i32x4_add(a01, i32x4_dot_i16x8(v0, wh0));
                    a10 = i32x4_add(a10, i32x4_dot_i16x8(v1, wl0));
                    a11 = i32x4_add(a11, i32x4_dot_i16x8(v1, wh0));
                    let wb1 = v128_load(bp1 as *const v128);
                    bp1 = bp1.add(1);
                    let wl1 = i16x8_extend_low_i8x16(wb1);
                    let wh1 = i16x8_extend_high_i8x16(wb1);
                    a02 = i32x4_add(a02, i32x4_dot_i16x8(v0, wl1));
                    a03 = i32x4_add(a03, i32x4_dot_i16x8(v0, wh1));
                    a12 = i32x4_add(a12, i32x4_dot_i16x8(v1, wl1));
                    a13 = i32x4_add(a13, i32x4_dot_i16x8(v1, wh1));
                }
                let cl0 = v128_load(sc_ptr.add(col0) as *const v128);
                let ch0 = v128_load(sc_ptr.add(col0 + 4) as *const v128);
                let cl1 = v128_load(sc_ptr.add(col1) as *const v128);
                let ch1 = v128_load(sc_ptr.add(col1 + 4) as *const v128);
                finish_row_tile!(0, col0, a00, a01, s0, cl0, ch0);
                finish_row_tile!(0, col1, a02, a03, s0, cl1, ch1);
                finish_row_tile!(1, col0, a10, a11, s1, cl0, ch0);
                finish_row_tile!(1, col1, a12, a13, s1, cl1, ch1);
                t += 2;
            }
            if t < qm.n_tiles {
                let col = t * 8;
                let mut a0l = z; let mut a0h = z;
                let mut a1l = z; let mut a1h = z;
                let mut bp = blk_ptr.add(t * k_stride);
                for kp in 0..kp_lim {
                    let wb = v128_load(bp as *const v128);
                    bp = bp.add(1);
                    let wl = i16x8_extend_low_i8x16(wb);
                    let wh = i16x8_extend_high_i8x16(wb);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, wl));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, wh));
                    let v1 = v128_load32_splat(p1.add(kp));
                    a1l = i32x4_add(a1l, i32x4_dot_i16x8(v1, wl));
                    a1h = i32x4_add(a1h, i32x4_dot_i16x8(v1, wh));
                }
                let cl = v128_load(sc_ptr.add(col) as *const v128);
                let ch = v128_load(sc_ptr.add(col + 4) as *const v128);
                finish_row_tile!(0, col, a0l, a0h, s0, cl, ch);
                finish_row_tile!(1, col, a1l, a1h, s1, cl, ch);
            }
        }
        _ => {
            let p0 = (*xq.add(0)).as_ptr();
            let s0 = f32x4_splat(xsc[0]);
            let mut t = 0usize;
            while t + 4 <= qm.n_tiles {
                let col0 = t * 8;
                let col1 = col0 + 8;
                let col2 = col0 + 16;
                let col3 = col0 + 24;
                let mut a0 = z; let mut a1 = z; let mut a2 = z; let mut a3 = z;
                let mut a4 = z; let mut a5 = z; let mut a6 = z; let mut a7 = z;
                let mut bp0 = blk_ptr.add(t * k_stride);
                let mut bp1 = blk_ptr.add((t + 1) * k_stride);
                let mut bp2 = blk_ptr.add((t + 2) * k_stride);
                let mut bp3 = blk_ptr.add((t + 3) * k_stride);
                let mut kp = 0usize;
                while kp < kp_even {
                    let v0 = v128_load32_splat(p0.add(kp));
                    let w0a = v128_load(bp0 as *const v128);
                    let w1a = v128_load(bp1 as *const v128);
                    let w2a = v128_load(bp2 as *const v128);
                    let w3a = v128_load(bp3 as *const v128);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w0a)));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w0a)));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w1a)));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w1a)));
                    a4 = i32x4_add(a4, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w2a)));
                    a5 = i32x4_add(a5, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w2a)));
                    a6 = i32x4_add(a6, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w3a)));
                    a7 = i32x4_add(a7, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w3a)));
                    let v1 = v128_load32_splat(p0.add(kp + 1));
                    let w0b = v128_load(bp0.add(1) as *const v128);
                    let w1b = v128_load(bp1.add(1) as *const v128);
                    let w2b = v128_load(bp2.add(1) as *const v128);
                    let w3b = v128_load(bp3.add(1) as *const v128);
                    bp0 = bp0.add(2);
                    bp1 = bp1.add(2);
                    bp2 = bp2.add(2);
                    bp3 = bp3.add(2);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(v1, i16x8_extend_low_i8x16(w0b)));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(v1, i16x8_extend_high_i8x16(w0b)));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(v1, i16x8_extend_low_i8x16(w1b)));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(v1, i16x8_extend_high_i8x16(w1b)));
                    a4 = i32x4_add(a4, i32x4_dot_i16x8(v1, i16x8_extend_low_i8x16(w2b)));
                    a5 = i32x4_add(a5, i32x4_dot_i16x8(v1, i16x8_extend_high_i8x16(w2b)));
                    a6 = i32x4_add(a6, i32x4_dot_i16x8(v1, i16x8_extend_low_i8x16(w3b)));
                    a7 = i32x4_add(a7, i32x4_dot_i16x8(v1, i16x8_extend_high_i8x16(w3b)));
                    kp += 2;
                }
                if kp < kp_lim {
                    let v0 = v128_load32_splat(p0.add(kp));
                    let w0a = v128_load(bp0 as *const v128);
                    let w1a = v128_load(bp1 as *const v128);
                    let w2a = v128_load(bp2 as *const v128);
                    let w3a = v128_load(bp3 as *const v128);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w0a)));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w0a)));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w1a)));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w1a)));
                    a4 = i32x4_add(a4, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w2a)));
                    a5 = i32x4_add(a5, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w2a)));
                    a6 = i32x4_add(a6, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w3a)));
                    a7 = i32x4_add(a7, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w3a)));
                }
                finish_row_tile!(0, col0, a0, a1, s0, v128_load(sc_ptr.add(col0) as *const v128), v128_load(sc_ptr.add(col0 + 4) as *const v128));
                finish_row_tile!(0, col1, a2, a3, s0, v128_load(sc_ptr.add(col1) as *const v128), v128_load(sc_ptr.add(col1 + 4) as *const v128));
                finish_row_tile!(0, col2, a4, a5, s0, v128_load(sc_ptr.add(col2) as *const v128), v128_load(sc_ptr.add(col2 + 4) as *const v128));
                finish_row_tile!(0, col3, a6, a7, s0, v128_load(sc_ptr.add(col3) as *const v128), v128_load(sc_ptr.add(col3 + 4) as *const v128));
                t += 4;
            }
            while t + 2 <= qm.n_tiles {
                let col0 = t * 8;
                let col1 = col0 + 8;
                let mut a0 = z; let mut a1 = z; let mut a2 = z; let mut a3 = z;
                let mut bp0 = blk_ptr.add(t * k_stride);
                let mut bp1 = blk_ptr.add((t + 1) * k_stride);
                let mut kp = 0usize;
                while kp < kp_even {
                    let v0 = v128_load32_splat(p0.add(kp));
                    let w0a = v128_load(bp0 as *const v128);
                    let w1a = v128_load(bp1 as *const v128);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w0a)));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w0a)));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w1a)));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w1a)));
                    let v1 = v128_load32_splat(p0.add(kp + 1));
                    let w0b = v128_load(bp0.add(1) as *const v128);
                    let w1b = v128_load(bp1.add(1) as *const v128);
                    bp0 = bp0.add(2);
                    bp1 = bp1.add(2);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(v1, i16x8_extend_low_i8x16(w0b)));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(v1, i16x8_extend_high_i8x16(w0b)));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(v1, i16x8_extend_low_i8x16(w1b)));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(v1, i16x8_extend_high_i8x16(w1b)));
                    kp += 2;
                }
                if kp < kp_lim {
                    let v0 = v128_load32_splat(p0.add(kp));
                    let w0a = v128_load(bp0 as *const v128);
                    let w1a = v128_load(bp1 as *const v128);
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w0a)));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w0a)));
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(w1a)));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(w1a)));
                }
                let cl0 = v128_load(sc_ptr.add(col0) as *const v128);
                let ch0 = v128_load(sc_ptr.add(col0 + 4) as *const v128);
                let cl1 = v128_load(sc_ptr.add(col1) as *const v128);
                let ch1 = v128_load(sc_ptr.add(col1 + 4) as *const v128);
                finish_row_tile!(0, col0, a0, a1, s0, cl0, ch0);
                finish_row_tile!(0, col1, a2, a3, s0, cl1, ch1);
                t += 2;
            }
            if t < qm.n_tiles {
                let col = t * 8;
                let mut a0l = z; let mut a0h = z;
                let mut bp = blk_ptr.add(t * k_stride);
                for kp in 0..kp_lim {
                    let wb = v128_load(bp as *const v128);
                    bp = bp.add(1);
                    let v0 = v128_load32_splat(p0.add(kp));
                    a0l = i32x4_add(a0l, i32x4_dot_i16x8(v0, i16x8_extend_low_i8x16(wb)));
                    a0h = i32x4_add(a0h, i32x4_dot_i16x8(v0, i16x8_extend_high_i8x16(wb)));
                }
                let cl = v128_load(sc_ptr.add(col) as *const v128);
                let ch = v128_load(sc_ptr.add(col + 4) as *const v128);
                finish_row_tile!(0, col, a0l, a0h, s0, cl, ch);
            }
        }
    }
}

#[inline]
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let frac = (h as u32) & 0x03FF;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Convert a `G2CV0003` (FP32) weight blob into compact `G2CH0003` (FP16, 2× smaller for WASM!).
pub fn pack_v10_f16(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() < 56 || &bytes[0..8] != &WEIGHT_MAGIC_G2C_V3 || (bytes.len() - 56) % 4 != 0 {
        return Err("pack_v10_f16 expects a valid G2CV0003 (FP32) buffer".to_string());
    }
    let n_floats = (bytes.len() - 56) / 4;
    let mut out = Vec::with_capacity(56 + n_floats * 2);
    out.extend_from_slice(&WEIGHT_MAGIC_G2C_V3_F16);
    out.extend_from_slice(&bytes[8..56]);
    for i in 0..n_floats {
        let off = 56 + i * 4;
        let f = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
    }
    Ok(out)
}

fn transpose_pad(w_row_major: &[f32], out_dim: usize, in_dim: usize, out_pad: usize) -> Vec<f32> {
    let mut w_t = vec![0.0f32; in_dim * out_pad];
    for o in 0..out_dim {
        for i in 0..in_dim {
            w_t[i * out_pad + o] = w_row_major[o * in_dim + i];
        }
    }
    w_t
}

fn to_f16_vec(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16_bits(x)).collect()
}

/// Loaded `V10` (`G2CV0003`) weights, pre-transposed & pre-tiled in FP32 and FP16 (`fmla.8h`).
#[derive(Clone, Debug)]
pub struct V10Weights {
    pub d_mon: usize,
    pub d_edge: usize,
    pub d_ally: usize,
    pub d_ex: usize,
    pub d_mv: usize,
    pub h1: usize,
    pub h2: usize,
    pub mon_f: usize,
    pub self_only_mon: bool,
    pub dyn_len: usize,
    pub fld_f: usize,
    pub edge_f: usize,
    pub base_scale: f32,
    pub res_max: f32,
    pub weights_tag: u64,
    pub use_fp16: bool,

    // 8-lane padded strides
    pub d_mon_pad: usize,
    pub d_edge_pad: usize,
    pub d_ally_pad: usize,
    pub d_ex_pad: usize,
    pub d_mv_pad: usize,
    pub h1_pad: usize,
    pub h2_pad: usize,
    pub proj_pad: usize,

    // Embeddings
    pub emb_type: [[f32; 6]; V10_VOCAB_TYPE],
    pub emb_slp: [[f32; 6]; V10_VOCAB_SLP],
    pub emb_eff: [[f32; 8]; V10_VOCAB_EFF],
    pub emb_sec: [[f32; 4]; V10_VOCAB_SEC],

    // Per-move 4-slot encoder
    pub mv_proj_t: Vec<f32>,
    pub mv_proj_b: Vec<f32>,
    pub mv_proj_h: Vec<u16>,
    pub mv_proj_b_h: Vec<u16>,

    // Ex-mon compressor + LayerNorm (reordered: `[static(31) | dyn_meta(15) | moves(2*d_mv) | raw_hp(1)]`)
    pub ex_mon_in: usize,
    pub ex_mon_t: Vec<f32>,
    pub ex_mon_b: Vec<f32>,
    pub ex_mon_h: Vec<u16>,
    pub ex_mon_b_h: Vec<u16>,
    pub ex_mon_ln_w: Vec<f32>,
    pub ex_mon_ln_b: Vec<f32>,

    // Mon encoder (reordered: STATIC_83, STATUS_6, DYN_30 + split DYN_30 & EX)
    pub mon_v9_reord_t: Vec<f32>,
    pub mon_v9_reord_h: Vec<u16>,
    pub mon_dyn_t: Vec<f32>,
    pub mon_ex_t: Vec<f32>,
    pub mon_dyn_tiled: TiledFp16Matrix,
    pub mon_ex_tiled: TiledFp16Matrix,
    pub mon_enc_b: Vec<f32>,
    pub mon_enc_b_h: Vec<u16>,
    pub u_emb: Vec<f32>,

    // Factored 3x3 enemy edge input projection (0..19 tiled + col 19 role row)
    pub edge_e_t: Vec<f32>,
    pub edge_e_b: Vec<f32>,
    pub edge_e_h: Vec<u16>,
    pub edge_e_b_h: Vec<u16>,
    pub edge_e_19_tiled: TiledFp16Matrix,

    // Fused `d_mon -> [ua(d_edge_pad) | ud(d_edge_pad) | aa(d_ally_pad) | ab(d_ally_pad)]` projection!
    pub proj_t: Vec<f32>,
    pub proj_tiled: TiledFp16Matrix,
    pub proj_b_bench_f: Vec<f32>,
    pub proj_b_bench_h: Vec<u16>,
    pub proj_b_act_f: Vec<f32>,
    pub proj_b_act_h: Vec<u16>,
    pub u_proj_bench: [f32; V10_MAX_PROJ],
    pub u_proj_act: [f32; V10_MAX_PROJ],

    // Residual mon fuse + LayerNorm
    pub mon_fuse_in: usize,
    pub mon_fuse_t: Vec<f32>,
    pub mon_fuse_b: Vec<f32>,
    pub mon_fuse_tiled: TiledFp16Matrix,
    pub mon_fuse_b_h: Vec<u16>,
    pub mon_norm_w: Vec<f32>,
    pub mon_norm_b: Vec<f32>,

    // Siamese trunk (`0-ULP` w1_plus / w1_minus + fused bench1)
    pub side_dim: usize,
    pub w1_plus_t: Vec<f32>,
    pub w1_minus_t: Vec<f32>,
    pub w1_plus_b1_t: Vec<f32>,
    pub w1_minus_b1_t: Vec<f32>,
    pub b1_pad: Vec<f32>,
    pub w1_plus_h: Vec<u16>,
    pub w1_minus_h: Vec<u16>,
    pub w1_plus_b1_h: Vec<u16>,
    pub w1_minus_b1_h: Vec<u16>,
    pub b1_h: Vec<u16>,
    pub w2_t: Vec<f32>,
    pub b2_pad: Vec<f32>,
    pub w2_h: Vec<u16>,
    pub b2_h: Vec<u16>,
    pub w_out: Vec<f32>,
    pub w_lin: Vec<f32>,

    // WASM `simd128` tiled edge matrix (`edge_e_19_f32t`) + Split-QMat INT8 (`i32x4_dot_i16x8`) matrices
    pub edge_e_19_f32t: TiledF32Matrix,
    pub q_mon_dyn: WasmQMat,
    pub q_mon_ex: WasmQMat,
    pub q_proj: WasmQMat,
    pub q_mon_fuse: WasmQMat,
    pub q_w1_plus_mon: WasmQMat,
    pub q_w1_minus_mon: WasmQMat,
    pub q_w1_plus_b1: WasmQMat,
    pub q_w1_minus_b1: WasmQMat,
    pub q_w2: WasmQMat,
}

impl V10Weights {
    pub fn param_count(&self) -> usize {
        V10_VOCAB_TYPE * 6
            + V10_VOCAB_SLP * 6
            + V10_VOCAB_EFF * 8
            + V10_VOCAB_SEC * 4
            + self.d_mv * V10_MV_IN
            + self.d_mv
            + self.d_ex * self.ex_mon_in
            + self.d_ex * 3
            + self.d_mon * (self.mon_f + self.d_ex)
            + self.d_mon * 2
            + self.d_edge * (self.edge_f + 2 * self.d_mon)
            + self.d_edge
            + self.d_ally * (2 * self.d_mon)
            + self.d_ally * 2
            + self.d_mon * self.mon_fuse_in
            + self.d_mon * 3
            + 2 * self.h1 * self.side_dim
            + self.h1
            + self.h2 * self.h1
            + self.h2 * 2
            + self.side_dim
            + 2
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let is_f32 = bytes.len() >= 56 && &bytes[0..8] == &WEIGHT_MAGIC_G2C_V3;
        let is_f16 = bytes.len() >= 56 && &bytes[0..8] == &WEIGHT_MAGIC_G2C_V3_F16;
        if !is_f32 && !is_f16 {
            return Err("invalid G2CV0003/G2CH0003 header".to_string());
        }
        let ru32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let rf32 = |off: usize| -> f32 {
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        let d_mon = ru32(8) as usize;
        let d_edge = ru32(12) as usize;
        let d_ally = ru32(16) as usize;
        let d_ex = ru32(20) as usize;
        let d_mv = ru32(24) as usize;
        let h1 = ru32(28) as usize;
        let h2 = ru32(32) as usize;
        let mon_f = ru32(36) as usize;
        let fld_f = ru32(40) as usize;
        let edge_f = ru32(44) as usize;
        let base_scale = rf32(48);
        let res_max = rf32(52);

        if !(1..=V10_MAX_D_MON).contains(&d_mon)
            || !(1..=V10_MAX_D_EDGE).contains(&d_edge)
            || !(1..=V10_MAX_D_ALLY).contains(&d_ally)
            || !(1..=V10_MAX_D_EX).contains(&d_ex)
            || !(1..=V10_MAX_D_MV).contains(&d_mv)
            || !(1..=V10_MAX_H1).contains(&h1)
            || !(1..=V10_MAX_H2).contains(&h2)
            || (mon_f != MON_FEATS && mon_f != MON_SELF_FEATS)
            || fld_f != FIELD_FEATS
            || edge_f != V10_EDGE_FEATS
        {
            return Err(format!(
                "unsupported G2CV0003 dims ({d_mon},{d_edge},{d_ally},{d_ex},{d_mv},{h1},{h2},{mon_f},{fld_f},{edge_f})"
            ));
        }
        let self_only_mon = mon_f == MON_SELF_FEATS;
        let dyn_idx: &[usize] = if self_only_mon {
            &MON_DYN_SELF_IDX
        } else {
            &MON_DYN_IDX
        };
        let dyn_len = dyn_idx.len();

        let elem_bytes = if is_f16 { 2usize } else { 4usize };
        let mut off = 56usize;
        let mut take = |n: usize| -> Result<Vec<f32>, String> {
            let need = n * elem_bytes;
            if off + need > bytes.len() {
                return Err(format!(
                    "G2CV0003/G2CH0003 truncated at off={off}, need={need}, len={}",
                    bytes.len()
                ));
            }
            let mut v = Vec::with_capacity(n);
            if is_f16 {
                for _ in 0..n {
                    let h = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    v.push(f16_bits_to_f32(h));
                    off += 2;
                }
            } else {
                for _ in 0..n {
                    v.push(rf32(off));
                    off += 4;
                }
            }
            Ok(v)
        };

        let emb_type_v = take(V10_VOCAB_TYPE * 6)?;
        let emb_slp_v = take(V10_VOCAB_SLP * 6)?;
        let emb_eff_v = take(V10_VOCAB_EFF * 8)?;
        let emb_sec_v = take(V10_VOCAB_SEC * 4)?;

        let mut emb_type = [[0.0f32; 6]; V10_VOCAB_TYPE];
        for i in 0..V10_VOCAB_TYPE {
            emb_type[i].copy_from_slice(&emb_type_v[i * 6..(i + 1) * 6]);
        }
        let mut emb_slp = [[0.0f32; 6]; V10_VOCAB_SLP];
        for i in 0..V10_VOCAB_SLP {
            emb_slp[i].copy_from_slice(&emb_slp_v[i * 6..(i + 1) * 6]);
        }
        let mut emb_eff = [[0.0f32; 8]; V10_VOCAB_EFF];
        for i in 0..V10_VOCAB_EFF {
            emb_eff[i].copy_from_slice(&emb_eff_v[i * 8..(i + 1) * 8]);
        }
        let mut emb_sec = [[0.0f32; 4]; V10_VOCAB_SEC];
        for i in 0..V10_VOCAB_SEC {
            emb_sec[i].copy_from_slice(&emb_sec_v[i * 4..(i + 1) * 4]);
        }

        let pad8 = |n: usize| (n + 7) & !7;
        let d_mon_pad = pad8(d_mon);
        let d_edge_pad = pad8(d_edge);
        let d_ally_pad = pad8(d_ally);
        let d_ex_pad = pad8(d_ex);
        let d_mv_pad = pad8(d_mv);
        let h1_pad = pad8(h1);
        let h2_pad = pad8(h2);
        let proj_pad = 2 * d_edge_pad + 2 * d_ally_pad;

        let mv_proj_w = take(d_mv * V10_MV_IN)?;
        let mut mv_proj_b = vec![0.0f32; d_mv_pad];
        mv_proj_b[..d_mv].copy_from_slice(&take(d_mv)?);

        let ex_mon_in = 47 + 2 * d_mv;
        let ex_mon_w = take(d_ex * ex_mon_in)?;
        let mut ex_mon_b = vec![0.0f32; d_ex_pad];
        ex_mon_b[..d_ex].copy_from_slice(&take(d_ex)?);
        let ex_mon_ln_w = take(d_ex)?;
        let ex_mon_ln_b = take(d_ex)?;

        let mon_enc_in = mon_f + d_ex;
        let mon_enc_w = take(d_mon * mon_enc_in)?;
        let mut mon_enc_b = vec![0.0f32; d_mon_pad];
        mon_enc_b[..d_mon].copy_from_slice(&take(d_mon)?);
        let mut u_emb = vec![0.0f32; d_mon_pad];
        u_emb[..d_mon].copy_from_slice(&take(d_mon)?);

        let mut mon_v9_raw_t = vec![0.0f32; mon_f * d_mon_pad];
        let mut mon_enc_ex_t = vec![0.0f32; d_ex * d_mon_pad];
        for o in 0..d_mon {
            let row = &mon_enc_w[o * mon_enc_in..(o + 1) * mon_enc_in];
            for k in 0..mon_f {
                mon_v9_raw_t[k * d_mon_pad + o] = row[k];
            }
            for k in 0..d_ex {
                mon_enc_ex_t[k * d_mon_pad + o] = row[mon_f + k];
            }
        }
        let mut orig_to_col = [usize::MAX; MON_FEATS];
        if self_only_mon {
            let mut col = 0usize;
            for k in 0..MON_FEATS {
                if (20..=32).contains(&k) || (41..=50).contains(&k) {
                    continue;
                }
                orig_to_col[k] = col;
                col += 1;
            }
            debug_assert_eq!(col, MON_SELF_FEATS);
        } else {
            for k in 0..MON_FEATS {
                orig_to_col[k] = k;
            }
        }
        let mut mon_v9_reord_t = vec![0.0f32; mon_f * d_mon_pad];
        let mut dst_r = 0usize;
        for &k in MON_STATIC_IDX.iter().chain(&MON_STATUS_IDX).chain(dyn_idx) {
            let src_k = orig_to_col[k];
            debug_assert!(src_k < mon_f);
            mon_v9_reord_t[dst_r * d_mon_pad..(dst_r + 1) * d_mon_pad]
                .copy_from_slice(&mon_v9_raw_t[src_k * d_mon_pad..(src_k + 1) * d_mon_pad]);
            dst_r += 1;
        }
        let dyn_off = (MON_STATIC_IDX.len() + MON_STATUS_IDX.len()) * d_mon_pad;
        let mon_dyn_t = mon_v9_reord_t[dyn_off..].to_vec();
        let mon_ex_t = mon_enc_ex_t;
        #[cfg(target_arch = "aarch64")]
        let (mon_dyn_tiled, mon_ex_tiled) = {
            let mon_dyn_h = to_f16_vec(&mon_dyn_t);
            let mon_ex_h = to_f16_vec(&mon_ex_t);
            (
                TiledFp16Matrix::from_row_major_h(&mon_dyn_h, dyn_len, d_mon_pad),
                TiledFp16Matrix::from_row_major_h(&mon_ex_h, d_ex, d_mon_pad),
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (mon_dyn_tiled, mon_ex_tiled) = (TiledFp16Matrix::default(), TiledFp16Matrix::default());

        let edge_e_w = take(d_edge * edge_f)?;
        let mut edge_e_b = vec![0.0f32; d_edge_pad];
        edge_e_b[..d_edge].copy_from_slice(&take(d_edge)?);
        let edge_a_w = take(d_edge * d_mon)?;
        let edge_d_w = take(d_edge * d_mon)?;

        let ally_a_w = take(d_ally * d_mon)?;
        let mut ally_a_b = vec![0.0f32; d_ally_pad];
        ally_a_b[..d_ally].copy_from_slice(&take(d_ally)?);
        let ally_b_w = take(d_ally * d_mon)?;
        let mut ally_act = vec![0.0f32; d_ally_pad];
        ally_act[..d_ally].copy_from_slice(&take(d_ally)?);

        // Fuse `edge_a | edge_d | ally_a | ally_b` into one `d_mon -> proj_pad` matrix!
        let mut proj_t = vec![0.0f32; d_mon * proj_pad];
        let o_ud = d_edge_pad;
        let o_aa = 2 * d_edge_pad;
        let o_ab = 2 * d_edge_pad + d_ally_pad;
        for i in 0..d_mon {
            let row = &mut proj_t[i * proj_pad..(i + 1) * proj_pad];
            for o in 0..d_edge {
                row[o] = edge_a_w[o * d_mon + i];
                row[o_ud + o] = edge_d_w[o * d_mon + i];
            }
            for o in 0..d_ally {
                row[o_aa + o] = ally_a_w[o * d_mon + i];
                row[o_ab + o] = ally_b_w[o * d_mon + i];
            }
        }
        let mut proj_b_bench_f = vec![0.0f32; proj_pad];
        proj_b_bench_f[o_aa..o_aa + d_ally].copy_from_slice(&ally_a_b[..d_ally]);
        let mut proj_b_act_f = proj_b_bench_f.clone();
        proj_b_act_f[o_ab..o_ab + d_ally].copy_from_slice(&ally_act[..d_ally]);

        let mon_fuse_in = d_mon + 2 * d_edge + 2 * d_ally;
        let mon_fuse_w = take(d_mon * mon_fuse_in)?;
        let mut mon_fuse_b = vec![0.0f32; d_mon_pad];
        mon_fuse_b[..d_mon].copy_from_slice(&take(d_mon)?);
        let mon_norm_w = take(d_mon)?;
        let mon_norm_b = take(d_mon)?;

        let side_dim = 3 * d_mon + fld_f;
        let w1_self = take(h1 * side_dim)?;
        let w1_opp = take(h1 * side_dim)?;
        let mut b1_pad = vec![0.0f32; h1_pad];
        b1_pad[..h1].copy_from_slice(&take(h1)?);
        let w2 = take(h2 * h1)?;
        let mut b2_pad = vec![0.0f32; h2_pad];
        b2_pad[..h2].copy_from_slice(&take(h2)?);
        let w_out = take(h2)?;
        let w_lin = take(side_dim)?;

        let mut w1_plus_t = vec![0.0f32; side_dim * h1_pad];
        let mut w1_minus_t = vec![0.0f32; side_dim * h1_pad];
        for r in 0..h1 {
            for k in 0..side_dim {
                let ws = w1_self[r * side_dim + k];
                let wo = w1_opp[r * side_dim + k];
                w1_plus_t[k * h1_pad + r] = 0.5 * (ws + wo);
                w1_minus_t[k * h1_pad + r] = 0.5 * (ws - wo);
            }
        }
        let mut w1_plus_b1_t = vec![0.0f32; d_mon * h1_pad];
        let mut w1_minus_b1_t = vec![0.0f32; d_mon * h1_pad];
        for k in 0..d_mon {
            for r in 0..h1_pad {
                w1_plus_b1_t[k * h1_pad + r] =
                    w1_plus_t[(d_mon + k) * h1_pad + r] + w1_plus_t[(2 * d_mon + k) * h1_pad + r];
                w1_minus_b1_t[k * h1_pad + r] =
                    w1_minus_t[(d_mon + k) * h1_pad + r] + w1_minus_t[(2 * d_mon + k) * h1_pad + r];
            }
        }

        let mv_proj_t = transpose_pad(&mv_proj_w, d_mv, V10_MV_IN, d_mv_pad);

        // Reorder `ex_mon` rows to `[EX_STATIC_ORIG(31) | EX_DYN_META_ORIG(15) | moves(2*d_mv) | raw_hp(1)]`
        let ex_mon_raw_t = transpose_pad(&ex_mon_w, d_ex, ex_mon_in, d_ex_pad);
        let mut ex_mon_t = vec![0.0f32; ex_mon_in * d_ex_pad];
        let mut er = 0usize;
        for &orig_k in &EX_STATIC_ORIG {
            ex_mon_t[er * d_ex_pad..(er + 1) * d_ex_pad]
                .copy_from_slice(&ex_mon_raw_t[orig_k * d_ex_pad..(orig_k + 1) * d_ex_pad]);
            er += 1;
        }
        for &orig_k in &EX_DYN_META_ORIG {
            ex_mon_t[er * d_ex_pad..(er + 1) * d_ex_pad]
                .copy_from_slice(&ex_mon_raw_t[orig_k * d_ex_pad..(orig_k + 1) * d_ex_pad]);
            er += 1;
        }
        for mk in 0..(2 * d_mv) {
            let orig_k = 47 + mk;
            ex_mon_t[er * d_ex_pad..(er + 1) * d_ex_pad]
                .copy_from_slice(&ex_mon_raw_t[orig_k * d_ex_pad..(orig_k + 1) * d_ex_pad]);
            er += 1;
        }
        ex_mon_t[er * d_ex_pad..(er + 1) * d_ex_pad]
            .copy_from_slice(&ex_mon_raw_t[EX_RAW_HP_ORIG * d_ex_pad..(EX_RAW_HP_ORIG + 1) * d_ex_pad]);
        debug_assert_eq!(er + 1, ex_mon_in);

        let edge_e_t = transpose_pad(&edge_e_w, d_edge, edge_f, d_edge_pad);
        let mon_fuse_t = transpose_pad(&mon_fuse_w, d_mon, mon_fuse_in, d_mon_pad);
        let w2_t = transpose_pad(&w2, h2, h1, h2_pad);

        #[cfg(target_arch = "aarch64")]
        let (
            mv_proj_h,
            mv_proj_b_h,
            ex_mon_h,
            ex_mon_b_h,
            mon_v9_reord_h,
            mon_enc_b_h,
            edge_e_h,
            edge_e_b_h,
            edge_e_19_tiled,
            proj_tiled,
            proj_b_bench_h,
            proj_b_act_h,
            mon_fuse_tiled,
            mon_fuse_b_h,
            w1_plus_h,
            w1_minus_h,
            w1_plus_b1_h,
            w1_minus_b1_h,
            b1_h,
            w2_h,
            b2_h,
        ) = {
            let edge_e_h = to_f16_vec(&edge_e_t);
            let edge_e_19_tiled =
                TiledFp16Matrix::from_row_major_h(&edge_e_h[..19 * d_edge_pad], 19, d_edge_pad);
            let mon_fuse_h = to_f16_vec(&mon_fuse_t);
            let mon_fuse_tiled =
                TiledFp16Matrix::from_row_major_h(&mon_fuse_h, mon_fuse_in, d_mon_pad);
            let proj_h = to_f16_vec(&proj_t);
            let proj_tiled = TiledFp16Matrix::from_row_major_h(&proj_h, d_mon, proj_pad);
            (
                to_f16_vec(&mv_proj_t),
                to_f16_vec(&mv_proj_b),
                to_f16_vec(&ex_mon_t),
                to_f16_vec(&ex_mon_b),
                to_f16_vec(&mon_v9_reord_t),
                to_f16_vec(&mon_enc_b),
                edge_e_h,
                to_f16_vec(&edge_e_b),
                edge_e_19_tiled,
                proj_tiled,
                to_f16_vec(&proj_b_bench_f),
                to_f16_vec(&proj_b_act_f),
                mon_fuse_tiled,
                to_f16_vec(&mon_fuse_b),
                to_f16_vec(&w1_plus_t),
                to_f16_vec(&w1_minus_t),
                to_f16_vec(&w1_plus_b1_t),
                to_f16_vec(&w1_minus_b1_t),
                to_f16_vec(&b1_pad),
                to_f16_vec(&w2_t),
                to_f16_vec(&b2_pad),
            )
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (
            mv_proj_h,
            mv_proj_b_h,
            ex_mon_h,
            ex_mon_b_h,
            mon_v9_reord_h,
            mon_enc_b_h,
            edge_e_h,
            edge_e_b_h,
            edge_e_19_tiled,
            proj_tiled,
            proj_b_bench_h,
            proj_b_act_h,
            mon_fuse_tiled,
            mon_fuse_b_h,
            w1_plus_h,
            w1_minus_h,
            w1_plus_b1_h,
            w1_minus_b1_h,
            b1_h,
            w2_h,
            b2_h,
        ) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            TiledFp16Matrix::default(),
            TiledFp16Matrix::default(),
            Vec::new(),
            Vec::new(),
            TiledFp16Matrix::default(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (
            edge_e_19_f32t,
            q_mon_dyn,
            q_mon_ex,
            q_proj,
            q_mon_fuse,
            q_w1_plus_mon,
            q_w1_minus_mon,
            q_w1_plus_b1,
            q_w1_minus_b1,
            q_w2,
        ) = (
            TiledF32Matrix::from_row_major(&edge_e_t[..19 * d_edge_pad], 19, d_edge_pad),
            WasmQMat::from_row_major(&mon_dyn_t, dyn_len, d_mon_pad),
            WasmQMat::from_row_major(&mon_ex_t, d_ex, d_mon_pad),
            WasmQMat::from_row_major(&proj_t, d_mon, proj_pad),
            WasmQMat::from_row_major(&mon_fuse_t, mon_fuse_in, d_mon_pad),
            WasmQMat::from_row_major(&w1_plus_t, 3 * d_mon, h1_pad),
            WasmQMat::from_row_major(&w1_minus_t, 3 * d_mon, h1_pad),
            WasmQMat::from_row_major(&w1_plus_b1_t, d_mon, h1_pad),
            WasmQMat::from_row_major(&w1_minus_b1_t, d_mon, h1_pad),
            WasmQMat::from_row_major(&w2_t, h1, h2_pad),
        );
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let (
            edge_e_19_f32t,
            q_mon_dyn,
            q_mon_ex,
            q_proj,
            q_mon_fuse,
            q_w1_plus_mon,
            q_w1_minus_mon,
            q_w1_plus_b1,
            q_w1_minus_b1,
            q_w2,
        ) = (
            TiledF32Matrix::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
            WasmQMat::default(),
        );

        #[cfg(target_arch = "aarch64")]
        let use_fp16 = std::arch::is_aarch64_feature_detected!("fp16");
        #[cfg(not(target_arch = "aarch64"))]
        let use_fp16 = false;

        // Precompute `proj(u_emb)` for unrevealed mons using exact same tiled GEMM!
        let mut u_proj_bench = [0.0f32; V10_MAX_PROJ];
        let mut u_proj_act = [0.0f32; V10_MAX_PROJ];
        #[cfg(target_arch = "aarch64")]
        if use_fp16 {
            unsafe {
                let x_rows = [
                    u_emb.as_ptr(),
                    u_emb.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                ];
                let init_rows = [
                    proj_b_bench_h.as_ptr(),
                    proj_b_act_h.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                ];
                let out_rows = [
                    u_proj_bench.as_mut_ptr(),
                    u_proj_act.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ];
                fp16_gemm_tiled_batch(&proj_tiled, &x_rows, &init_rows, &out_rows, 2);
            }
        } else {
            u_proj_bench[..proj_pad].copy_from_slice(&proj_b_bench_f[..proj_pad]);
            u_proj_act[..proj_pad].copy_from_slice(&proj_b_act_f[..proj_pad]);
            matvec_f32_add::<false>(&mut u_proj_bench[..proj_pad], &u_emb[..d_mon], &proj_t, proj_pad);
            matvec_f32_add::<false>(&mut u_proj_act[..proj_pad], &u_emb[..d_mon], &proj_t, proj_pad);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            let x_rows = [
                u_emb.as_ptr(),
                u_emb.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ];
            let init_rows = [
                proj_b_bench_f.as_ptr(),
                proj_b_act_f.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ];
            let out_rows = [
                u_proj_bench.as_mut_ptr(),
                u_proj_act.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ];
            wasm_q8_gemm_batch_k(&q_proj, d_mon, &x_rows, &init_rows, &out_rows, 2);
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            u_proj_bench[..proj_pad].copy_from_slice(&proj_b_bench_f[..proj_pad]);
            u_proj_act[..proj_pad].copy_from_slice(&proj_b_act_f[..proj_pad]);
            matvec_f32_add::<false>(&mut u_proj_bench[..proj_pad], &u_emb[..d_mon], &proj_t, proj_pad);
            matvec_f32_add::<false>(&mut u_proj_act[..proj_pad], &u_emb[..d_mon], &proj_t, proj_pad);
        }

        let mut tag: u64 = 0xCBF2_9CE4_8422_2325;
        for &b in bytes.iter().step_by((bytes.len() / 256).max(1)) {
            tag ^= b as u64;
            tag = tag.wrapping_mul(0x100_0000_01B3);
        }
        if tag == 0 {
            tag = 1;
        }

        Ok(Self {
            d_mon,
            d_edge,
            d_ally,
            d_ex,
            d_mv,
            h1,
            h2,
            mon_f,
            self_only_mon,
            dyn_len,
            fld_f,
            edge_f,
            base_scale,
            res_max,
            weights_tag: tag,
            use_fp16,
            d_mon_pad,
            d_edge_pad,
            d_ally_pad,
            d_ex_pad,
            d_mv_pad,
            h1_pad,
            h2_pad,
            proj_pad,
            emb_type,
            emb_slp,
            emb_eff,
            emb_sec,
            mv_proj_h,
            mv_proj_b_h,
            mv_proj_t,
            mv_proj_b,
            ex_mon_in,
            ex_mon_h,
            ex_mon_b_h,
            ex_mon_t,
            ex_mon_b,
            ex_mon_ln_w,
            ex_mon_ln_b,
            mon_v9_reord_h,
            mon_v9_reord_t,
            mon_dyn_t,
            mon_ex_t,
            mon_dyn_tiled,
            mon_ex_tiled,
            mon_enc_b_h,
            mon_enc_b,
            u_emb,
            edge_e_h,
            edge_e_b_h,
            edge_e_t,
            edge_e_b,
            edge_e_19_tiled,
            proj_t,
            proj_tiled,
            proj_b_bench_f,
            proj_b_bench_h,
            proj_b_act_f,
            proj_b_act_h,
            u_proj_bench,
            u_proj_act,
            mon_fuse_in,
            mon_fuse_tiled,
            mon_fuse_b_h,
            mon_fuse_t,
            mon_fuse_b,
            mon_norm_w,
            mon_norm_b,
            side_dim,
            w1_plus_h,
            w1_minus_h,
            w1_plus_b1_h,
            w1_minus_b1_h,
            b1_h,
            w1_plus_t,
            w1_minus_t,
            w1_plus_b1_t,
            w1_minus_b1_t,
            b1_pad,
            w2_h,
            b2_h,
            w2_t,
            b2_pad,
            w_out,
            w_lin,
            edge_e_19_f32t,
            q_mon_dyn,
            q_mon_ex,
            q_proj,
            q_mon_fuse,
            q_w1_plus_mon,
            q_w1_minus_mon,
            q_w1_plus_b1,
            q_w1_minus_b1,
            q_w2,
        })
    }
}

/// Precomputed per-move damage tuple for neutral pairwise `edge[20]` fast path (`0-ULP` exact).
#[derive(Clone, Copy, Debug, Default)]
pub struct V10PairMoveBase {
    pub min_d: f64,
    pub exp_d: f64,
    pub cr_d: f64,
    pub acc: f64,
    pub is_phys: bool,
    pub is_boom: bool,
    pub is_prio: bool,
    pub is_dmg: bool,
    pub is_super_fang: bool,
    pub can_slp_par: bool,
    pub can_tox_seed: bool,
}

/// Precomputed neutral pair summary when `dmg_lut_ok && phys_clean && spec_clean && pp_full`.
#[derive(Clone, Copy, Debug, Default)]
pub struct V10PairCleanSum {
    pub best_phys: f64,
    pub best_spec: f64,
    pub best1: f64,
    pub best2: f64,
    pub best_min_roll: f64,
    pub best_max_cr: f64,
    pub best_acc: f64,
    pub best_boom: f64,
    pub best_prio: f64,
    pub can_slp_par: bool,
    pub can_tox_status: bool,
    pub can_leech_seed: bool,
    pub has_super_fang: bool,
}

/// NNUE-lite root bench cache for `V10.5` (`self_only_mon == true`) in `IS-DUCT`.
/// Precomputes `enc0` & `proj_bench` ONCE per world at root for damaged/statused/PP-spent mons,
/// achieving `0-ULP` bit-exact cache hits whenever a bench mon is unchanged from root!
#[derive(Clone, Debug)]
pub struct V10RootBenchCache {
    pub valid: [[bool; 3]; 2],
    pub mdyn: [[MonDyn; 3]; 2],
    pub item_src: [[u8; 3]; 2],
    pub spikes: [bool; 2],
    pub grounded: [[bool; 3]; 2],
    pub enc0: [[[f32; V10_MAX_D_MON]; 3]; 2],
    pub proj_bench: [[[f32; V10_MAX_PROJ]; 3]; 2],
}

/// Exact `0-ULP` `6×6` clean Turn-0 cache for `V10.5` in `Preview Stage 1`.
/// Precomputes all `6+6` roster `enc0`, all `2×6×6×3` directed edge activations `silu(ua+ud+ue)`,
/// and all `2×6×6×2` ally activations `silu(aa+ab)` ONCE per world (~0.1 ms), skipping `ex_mon`,
/// `mon_enc`, `proj`, `edge_e`, and all 30 `SiLU`s on every one of the 3,600 Stage-1 cells!
#[derive(Clone, Debug)]
pub struct V105PreviewCache {
    pub weights_tag: u64,
    pub enc0: [[[f32; V10_MAX_D_MON]; 6]; 2],
    pub eh: [[[[[f32; V10_MAX_D_EDGE]; 3]; 6]; 6]; 2],
    pub ah: [[[[[f32; V10_MAX_D_ALLY]; 2]; 6]; 6]; 2],
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn precompute_v105_clean_mon_fp16(
    w: &V10Weights,
    mon_v9_static_h: &[u16; V10_MAX_D_MON],
    ex_clean_contrib: &[f32; V10_MAX_D_MON],
    dyn_clean_0: &[f32; 7],
    dyn_clean_1: &[f32; 7],
    enc0_out: &mut [[f32; V10_MAX_D_MON]; 2],
    proj_bench_out: &mut [[f32; V10_MAX_PROJ]; 2],
    proj_act_out: &mut [f32; V10_MAX_PROJ],
) {
    use core::arch::aarch64::*;
    let d_mon_pad = w.d_mon_pad;
    for sp_idx in 0..2 {
        let dyn_x = if sp_idx == 0 { dyn_clean_0 } else { dyn_clean_1 };
        let x_rows = [dyn_x.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let init_rows = [mon_v9_static_h.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let out_rows = [enc0_out[sp_idx].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
        fp16_gemm_tiled_batch(&w.mon_dyn_tiled, &x_rows, &init_rows, &out_rows, 1);
        let dst = enc0_out[sp_idx].as_mut_ptr();
        let src = ex_clean_contrib.as_ptr();
        let mut c = 0usize;
        while c < d_mon_pad {
            vst1q_f32(dst.add(c), vaddq_f32(vld1q_f32(dst.add(c)), vld1q_f32(src.add(c))));
            c += 4;
        }
        silu_slice_inplace(&mut enc0_out[sp_idx], d_mon_pad);
        let px_rows = [enc0_out[sp_idx].as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let pb_init = [w.proj_b_bench_h.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let pb_out = [proj_bench_out[sp_idx].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
        fp16_gemm_tiled_batch(&w.proj_tiled, &px_rows, &pb_init, &pb_out, 1);
    }
    let px_rows = [enc0_out[0].as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let pa_init = [w.proj_b_act_h.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let pa_out = [proj_act_out.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
    fp16_gemm_tiled_batch(&w.proj_tiled, &px_rows, &pa_init, &pa_out, 1);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn compute_single_bench_mon_fp16(
    state: &BattleState,
    info: &BattleStatic,
    s: usize,
    sl: usize,
    xm: &[f32; MON_FEATS],
    shared: &VnetExtractShared,
    w: &V10Weights,
    base_lut: &VnetWorldLut,
    vl: &V10WorldLut,
    enc0_out: &mut [f32; V10_MAX_D_MON],
    proj_bench_out: &mut [f32; V10_MAX_PROJ],
) {
    use core::arch::aarch64::*;
    let d_mon_pad = w.d_mon_pad;
    let is_clean_ex = mon_is_clean_ex(state, info, s, sl, (sl + 1) % 3, shared, Some(vl));
    let mut ex_contrib = [0.0f32; V10_MAX_D_MON];
    if is_clean_ex {
        ex_contrib[..d_mon_pad].copy_from_slice(&vl.ex_clean_mon_contrib_f[s][sl][..d_mon_pad]);
    } else {
        let mut ex_buf = [0.0f32; V10_MAX_D_EX];
        compute_ex_emb_fp16(state, info, s, sl, w, Some(base_lut), Some(vl), ex_buf.as_mut_ptr());
        let zero_h = [0u16; V10_MAX_D_MON];
        let x_rows = [ex_buf.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let init_rows = [zero_h.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let out_rows = [ex_contrib.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
        fp16_gemm_tiled_batch(&w.mon_ex_tiled, &x_rows, &init_rows, &out_rows, 1);
    }
    let mut dyn_x = [0.0f32; 7];
    for (i, &k) in MON_DYN_SELF_IDX.iter().enumerate() {
        dyn_x[i] = xm[k];
    }
    let mut init_h = [0u16; V10_MAX_D_MON];
    if shared.static_valid[s][sl] {
        init_h[..d_mon_pad].copy_from_slice(&vl.mon_v9_static_h[s][sl][..d_mon_pad]);
    } else {
        init_h[..d_mon_pad].copy_from_slice(&w.mon_enc_b_h[..d_mon_pad]);
        let mut st_x = [0.0f32; MON_STATIC_IDX.len()];
        for (i, &k) in MON_STATIC_IDX.iter().enumerate() {
            st_x[i] = xm[k];
        }
        fp16_gemv_add::<true>(init_h.as_mut_ptr(), &st_x, w.mon_v9_reord_h.as_ptr(), d_mon_pad);
    }
    if state.mons[s][sl].status() != Status::None {
        let mut status_x = [0.0f32; 6];
        for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
            status_x[i] = xm[k];
        }
        fp16_gemv_add::<true>(
            init_h.as_mut_ptr(),
            &status_x,
            w.mon_v9_reord_h.as_ptr().add(MON_STATIC_IDX.len() * d_mon_pad),
            d_mon_pad,
        );
    }
    let x_rows = [dyn_x.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let init_rows = [init_h.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let out_rows = [enc0_out.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
    fp16_gemm_tiled_batch(&w.mon_dyn_tiled, &x_rows, &init_rows, &out_rows, 1);
    let dst = enc0_out.as_mut_ptr();
    let src = ex_contrib.as_ptr();
    let mut c = 0usize;
    while c < d_mon_pad {
        vst1q_f32(dst.add(c), vaddq_f32(vld1q_f32(dst.add(c)), vld1q_f32(src.add(c))));
        c += 4;
    }
    silu_slice_inplace(enc0_out, d_mon_pad);
    let px_rows = [enc0_out.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let pb_init = [w.proj_b_bench_h.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let pb_out = [proj_bench_out.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
    fp16_gemm_tiled_batch(&w.proj_tiled, &px_rows, &pb_init, &pb_out, 1);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn build_v105_preview_eh_fp16(
    w: &V10Weights,
    ua: &[f32; V10_MAX_PROJ],
    ud: &[f32; V10_MAX_PROJ],
    ue_clean_f: &[f32; V10_MAX_D_EDGE],
    ue_clean_h: &[u16; V10_MAX_D_EDGE],
    out: &mut [[f32; V10_MAX_D_EDGE]; 3],
) {
    use core::arch::aarch64::*;
    let d_edge = w.d_edge;
    let d_edge_pad = w.d_edge_pad;
    let o_ud = d_edge_pad;
    let nv = d_edge_pad / 8;
    let roles = [0.0f32, 0.5f32, 1.0f32];
    for ri in 0..3 {
        let mut ue = [0.0f32; V10_MAX_D_EDGE];
        if ri == 0 {
            ue[..d_edge_pad].copy_from_slice(&ue_clean_f[..d_edge_pad]);
        } else {
            let mut acc_h = [0u16; V10_MAX_D_EDGE];
            acc_h[..d_edge_pad].copy_from_slice(&ue_clean_h[..d_edge_pad]);
            fp16_accum_1(acc_h.as_mut_ptr(), w.edge_e_h.as_ptr().add(19 * d_edge_pad), roles[ri], nv);
            fp16_vec_to_f32(acc_h.as_ptr(), ue.as_mut_ptr(), nv);
        }
        if (d_edge & 3) == 0 {
            let p_ua = ua.as_ptr();
            let p_ud = ud.as_ptr().add(o_ud);
            let p_ue = ue.as_ptr();
            let p_out = out[ri].as_mut_ptr();
            let mut d = 0usize;
            while d < d_edge {
                let v = silu_f32x4(vaddq_f32(
                    vaddq_f32(vld1q_f32(p_ua.add(d)), vld1q_f32(p_ud.add(d))),
                    vld1q_f32(p_ue.add(d)),
                ));
                vst1q_f32(p_out.add(d), v);
                d += 4;
            }
        } else {
            for d in 0..d_edge {
                out[ri][d] = ua[d] + ud[o_ud + d] + ue[d];
            }
            silu_slice_inplace(&mut out[ri], d_edge_pad);
        }
    }
}

impl V10RootBenchCache {
    pub fn build(
        root_state: &BattleState,
        info: &BattleStatic,
        base_lut: &VnetWorldLut,
        w: &V10Weights,
    ) -> Self {
        let mut cache = Self {
            valid: [[false; 3]; 2],
            mdyn: [[MonDyn::default(); 3]; 2],
            item_src: [[0u8; 3]; 2],
            spikes: [root_state.has_spikes(0), root_state.has_spikes(1)],
            grounded: base_lut.grounded,
            enc0: [[[0.0f32; V10_MAX_D_MON]; 3]; 2],
            proj_bench: [[[0.0f32; V10_MAX_PROJ]; 3]; 2],
        };
        if !w.self_only_mon {
            return cache;
        }
        let vl = match base_lut.v10_lut.as_deref() {
            Some(v) if v.weights_tag == w.weights_tag => v,
            _ => return cache,
        };
        let _d_mon = w.d_mon;
        let _d_mon_pad = w.d_mon_pad;
        let _proj_pad = w.proj_pad;

        let mut need = [[false; 3]; 2];
        let mut any_need = false;
        for s in 0..2 {
            for sl in 0..3 {
                let mdyn = root_state.mons[s][sl];
                let spec = info.mon(s, sl);
                if !mdyn.is_alive() || !spec.is_present() {
                    continue;
                }
                let own_src = (s * 3 + sl + 1) as u8;
                let item_ok = if spec.item == 0 {
                    root_state.item_src(s, sl) == 0
                } else {
                    root_state.item_src(s, sl) == own_src
                };
                let clean = mdyn.hp() == spec.max_hp()
                    && mdyn.status() == Status::None
                    && u32::from_ne_bytes(mdyn.pp) == base_lut.move_max_pp_u32[s][sl]
                    && item_ok;
                if !clean {
                    need[s][sl] = true;
                    any_need = true;
                }
            }
        }
        if !any_need {
            return cache;
        }

        let mut f_buf = VnetFeatures::ZERO;
        let mut sh_buf = VnetExtractShared::ZERO;
        for pass in 0..2 {
            let mut has_pass = false;
            let mut st = *root_state;
            for s in 0..2 {
                let root_act = root_state.active_idx(s);
                if pass == 0 {
                    for sl in 0..3 {
                        if sl != root_act && need[s][sl] {
                            has_pass = true;
                        }
                    }
                } else if need[s][root_act] {
                    has_pass = true;
                    st.set_active_idx(s, (root_act + 1) % 3);
                }
            }
            if !has_pass {
                continue;
            }
            extract_vnet_features_into_shared(
                &st,
                info,
                [0b111, 0b111],
                Some(base_lut),
                true,
                None,
                &mut f_buf,
                Some(&mut sh_buf),
            );
            for s in 0..2 {
                let root_act = root_state.active_idx(s);
                for sl in 0..3 {
                    let take_this = if pass == 0 {
                        sl != root_act && need[s][sl]
                    } else {
                        sl == root_act && need[s][sl]
                    };
                    if !take_this {
                        continue;
                    }
                    let xm = &f_buf.mon[s][sl];
                    #[cfg(target_arch = "aarch64")]
                    if w.use_fp16 {
                        unsafe {
                            compute_single_bench_mon_fp16(
                                &st, info, s, sl, xm, &sh_buf, w, base_lut, vl,
                                &mut cache.enc0[s][sl], &mut cache.proj_bench[s][sl],
                            );
                        }
                    } else {
                        compute_single_bench_mon_f32(
                            &st, info, s, sl, xm, &sh_buf, w, base_lut, vl,
                            &mut cache.enc0[s][sl], &mut cache.proj_bench[s][sl],
                        );
                    }
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    unsafe {
                        use core::arch::wasm32::*;
                        let d_mon = w.d_mon;
                        let d_mon_pad = w.d_mon_pad;
                        let is_clean_ex = mon_is_clean_ex(&st, info, s, sl, st.active_idx(s), &sh_buf, Some(vl));
                        let mut ex_contrib = [0.0f32; V10_MAX_D_MON];
                        if is_clean_ex {
                            ex_contrib[..d_mon_pad].copy_from_slice(&vl.ex_clean_mon_contrib_f[s][sl][..d_mon_pad]);
                        } else {
                            let mut ex_buf = [0.0f32; V10_MAX_D_EX];
                            compute_ex_emb_f32(&st, info, s, sl, w, Some(base_lut), Some(vl), &mut ex_buf);
                            let x_rows = [ex_buf.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                            let null_init = [std::ptr::null::<f32>(); 6];
                            let out_rows = [ex_contrib.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
                            wasm_q8_gemm_batch_k(&w.q_mon_ex, w.d_ex, &x_rows, &null_init, &out_rows, 1);
                        }
                        let mut dyn_x = [0.0f32; 7];
                        for (i, &k) in MON_DYN_SELF_IDX.iter().enumerate() {
                            dyn_x[i] = xm[k];
                        }
                        let mut init_f = [0.0f32; V10_MAX_D_MON];
                        if sh_buf.static_valid[s][sl] {
                            init_f[..d_mon_pad].copy_from_slice(&vl.mon_v9_static_f[s][sl][..d_mon_pad]);
                        } else {
                            init_f[..d_mon_pad].copy_from_slice(&w.mon_enc_b[..d_mon_pad]);
                            let mut st_x = [0.0f32; MON_STATIC_IDX.len()];
                            for (i, &k) in MON_STATIC_IDX.iter().enumerate() {
                                st_x[i] = xm[k];
                            }
                            matvec_f32_add::<true>(&mut init_f[..d_mon_pad], &st_x, &w.mon_v9_reord_t, d_mon_pad);
                        }
                        if st.mons[s][sl].status() != Status::None {
                            let mut status_x = [0.0f32; 6];
                            for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                                status_x[i] = xm[k];
                            }
                            matvec_f32_add::<true>(
                                &mut init_f[..d_mon_pad],
                                &status_x,
                                &w.mon_v9_reord_t[MON_STATIC_IDX.len() * d_mon_pad..],
                                d_mon_pad,
                            );
                        }
                        let dx_rows = [dyn_x.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                        let init_rows = [init_f.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                        let enc_out = [cache.enc0[s][sl].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
                        wasm_q8_gemm_batch_k(&w.q_mon_dyn, 7, &dx_rows, &init_rows, &enc_out, 1);
                        let dst = cache.enc0[s][sl].as_mut_ptr();
                        let src = ex_contrib.as_ptr();
                        let mut c = 0usize;
                        while c < d_mon_pad {
                            let a = v128_load(dst.add(c) as *const v128);
                            let b = v128_load(src.add(c) as *const v128);
                            v128_store(dst.add(c) as *mut v128, f32x4_add(a, b));
                            c += 4;
                        }
                        silu_slice_inplace(&mut cache.enc0[s][sl], d_mon_pad);
                        let px_rows = [cache.enc0[s][sl].as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                        let pb_init = [w.proj_b_bench_f.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                        let pb_out = [cache.proj_bench[s][sl].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
                        wasm_q8_gemm_batch_k(&w.q_proj, d_mon, &px_rows, &pb_init, &pb_out, 1);
                    }
                    #[cfg(not(any(
                        target_arch = "aarch64",
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )))]
                    {
                        compute_single_bench_mon_f32(
                            &st, info, s, sl, xm, &sh_buf, w, base_lut, vl,
                            &mut cache.enc0[s][sl], &mut cache.proj_bench[s][sl],
                        );
                    }
                    cache.valid[s][sl] = true;
                    cache.mdyn[s][sl] = root_state.mons[s][sl];
                    cache.item_src[s][sl] = root_state.item_src(s, sl);
                }
            }
        }
        cache
    }
}

#[allow(dead_code)]
fn compute_single_bench_mon_f32(
    state: &BattleState,
    info: &BattleStatic,
    s: usize,
    sl: usize,
    xm: &[f32; MON_FEATS],
    shared: &VnetExtractShared,
    w: &V10Weights,
    base_lut: &VnetWorldLut,
    vl: &V10WorldLut,
    enc0_out: &mut [f32; V10_MAX_D_MON],
    proj_bench_out: &mut [f32; V10_MAX_PROJ],
) {
    let d_mon = w.d_mon;
    let d_mon_pad = w.d_mon_pad;
    let proj_pad = w.proj_pad;
    let is_clean_ex = mon_is_clean_ex(state, info, s, sl, state.active_idx(s), shared, Some(vl));
    let mut ex_contrib = [0.0f32; V10_MAX_D_MON];
    if is_clean_ex {
        ex_contrib[..d_mon_pad].copy_from_slice(&vl.ex_clean_mon_contrib_f[s][sl][..d_mon_pad]);
    } else {
        let mut ex_emb = [0.0f32; V10_MAX_D_EX];
        compute_ex_emb_f32(state, info, s, sl, w, Some(base_lut), Some(vl), &mut ex_emb);
        matvec_f32_add::<false>(&mut ex_contrib[..d_mon_pad], &ex_emb[..w.d_ex], &w.mon_ex_t, d_mon_pad);
    }
    let mut dyn_x = [0.0f32; 7];
    for (i, &k) in MON_DYN_SELF_IDX.iter().enumerate() {
        dyn_x[i] = xm[k];
    }
    if shared.static_valid[s][sl] {
        enc0_out[..d_mon_pad].copy_from_slice(&vl.mon_v9_static_f[s][sl][..d_mon_pad]);
    } else {
        enc0_out[..d_mon_pad].copy_from_slice(&w.mon_enc_b[..d_mon_pad]);
        let mut st_x = [0.0f32; MON_STATIC_IDX.len()];
        for (i, &k) in MON_STATIC_IDX.iter().enumerate() {
            st_x[i] = xm[k];
        }
        matvec_f32_add::<true>(&mut enc0_out[..d_mon_pad], &st_x, &w.mon_v9_reord_t, d_mon_pad);
    }
    if state.mons[s][sl].status() != Status::None {
        let mut status_x = [0.0f32; 6];
        for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
            status_x[i] = xm[k];
        }
        matvec_f32_add::<true>(
            &mut enc0_out[..d_mon_pad],
            &status_x,
            &w.mon_v9_reord_t[MON_STATIC_IDX.len() * d_mon_pad..],
            d_mon_pad,
        );
    }
    matvec_f32_add::<false>(&mut enc0_out[..d_mon_pad], &dyn_x, &w.mon_dyn_t, d_mon_pad);
    for d in 0..d_mon_pad {
        enc0_out[d] += ex_contrib[d];
    }
    silu_slice_inplace(enc0_out, d_mon_pad);
    proj_bench_out[..proj_pad].copy_from_slice(&w.proj_b_bench_f[..proj_pad]);
    matvec_f32_add::<false>(&mut proj_bench_out[..proj_pad], &enc0_out[..d_mon], &w.proj_t, proj_pad);
}

impl V105PreviewCache {
    pub fn build(blocks: &[[VnetWorldLut; 2]; 2], w: &V10Weights) -> Self {
        let mut enc0 = [[[0.0f32; V10_MAX_D_MON]; 6]; 2];
        let mut proj_b = [[[0.0f32; V10_MAX_PROJ]; 6]; 2];
        let mut proj_a = [[[0.0f32; V10_MAX_PROJ]; 6]; 2];
        let mut eh = [[[[[0.0f32; V10_MAX_D_EDGE]; 3]; 6]; 6]; 2];
        let mut ah = [[[[[0.0f32; V10_MAX_D_ALLY]; 2]; 6]; 6]; 2];

        for r in 0..6 {
            let b = r / 3;
            let s = r % 3;
            let vl0 = blocks[b][0].v10_lut.as_deref().unwrap();
            let vl1 = blocks[0][b].v10_lut.as_deref().unwrap();
            enc0[0][r] = vl0.enc0_clean[0][s][0];
            enc0[1][r] = vl1.enc0_clean[1][s][0];
            proj_b[0][r] = vl0.proj_clean_bench[0][s][0];
            proj_b[1][r] = vl1.proj_clean_bench[1][s][0];
            proj_a[0][r] = vl0.proj_clean_act[0][s];
            proj_a[1][r] = vl1.proj_clean_act[1][s];
        }

        let d_edge = w.d_edge;
        let d_edge_pad = w.d_edge_pad;
        let d_ally = w.d_ally;
        let d_ally_pad = w.d_ally_pad;
        let o_ud = d_edge_pad;
        let o_aa = 2 * d_edge_pad;
        let o_ab = 2 * d_edge_pad + d_ally_pad;
        let roles = [0.0f32, 0.5f32, 1.0f32];

        for r0 in 0..6 {
            let b0 = r0 / 3;
            let s0 = r0 % 3;
            for r1 in 0..6 {
                let b1 = r1 / 3;
                let s1 = r1 % 3;
                let vl = blocks[b0][b1].v10_lut.as_deref().unwrap();
                for &(side, ra, re, i, j) in &[(0usize, r0, r1, s0, s1), (1usize, r1, r0, s1, s0)] {
                    let opp = side ^ 1;
                    #[cfg(target_arch = "aarch64")]
                    if w.use_fp16 {
                        unsafe {
                            build_v105_preview_eh_fp16(
                                w, &proj_b[side][ra], &proj_b[opp][re],
                                &vl.edge_ue_clean_f[side][i][j], &vl.edge_ue_clean_h[side][i][j],
                                &mut eh[side][ra][re],
                            );
                        }
                        continue;
                    }
                    for ri in 0..3 {
                        let mut ue = [0.0f32; V10_MAX_D_EDGE];
                        ue[..d_edge_pad].copy_from_slice(&vl.edge_ue_clean_f[side][i][j][..d_edge_pad]);
                        if ri > 0 {
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            unsafe {
                                use core::arch::wasm32::*;
                                let vr = f32x4_splat(roles[ri]);
                                let rw = w.edge_e_t.as_ptr().add(19 * d_edge_pad);
                                let dst = ue.as_mut_ptr();
                                let mut c = 0usize;
                                while c < d_edge_pad {
                                    let base = v128_load(dst.add(c) as *const v128);
                                    let rv = v128_load(rw.add(c) as *const v128);
                                    v128_store(dst.add(c) as *mut v128, f32x4_add(base, f32x4_mul(rv, vr)));
                                    c += 4;
                                }
                            }
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            {
                                matvec_f32_add::<false>(
                                    &mut ue[..d_edge_pad],
                                    &[roles[ri]],
                                    &w.edge_e_t[19 * d_edge_pad..20 * d_edge_pad],
                                    d_edge_pad,
                                );
                            }
                        }
                        for d in 0..d_edge {
                            eh[side][ra][re][ri][d] = proj_b[side][ra][d] + proj_b[opp][re][o_ud + d] + ue[d];
                        }
                        silu_slice_inplace(&mut eh[side][ra][re][ri], d_edge_pad);
                    }
                }
            }
        }

        for side in 0..2 {
            for ra in 0..6 {
                for rb in 0..6 {
                    if ra == rb {
                        continue;
                    }
                    for b_act in 0..2 {
                        let pb = if b_act == 1 { &proj_a[side][rb] } else { &proj_b[side][rb] };
                        for d in 0..d_ally {
                            ah[side][ra][rb][b_act][d] = proj_b[side][ra][o_aa + d] + pb[o_ab + d];
                        }
                        silu_slice_inplace(&mut ah[side][ra][rb][b_act], d_ally_pad);
                    }
                }
            }
        }

        Self { weights_tag: w.weights_tag, enc0, eh, ah }
    }
}

/// Per-world precomputed tables for `V10` (`0-ULP` identical to un-cached path!).
#[derive(Clone, Debug)]
pub struct V10WorldLut {
    pub weights_tag: u64,
    pub pair_mv: [[[[V10PairMoveBase; 4]; 3]; 3]; 2],
    pub pair_sum: [[[V10PairCleanSum; 3]; 3]; 2],
    pub struggle_pair: [[[(f64, f64, f64); 3]; 3]; 2],
    pub spe_log_clean: [[[f32; 3]; 3]; 2],
    pub mv_h_full: [[[[f32; V10_MAX_D_MV]; 4]; 3]; 2],
    pub mv_sum_full: [[[f32; V10_MAX_D_MV]; 3]; 2],
    pub mv_max_full: [[[f32; V10_MAX_D_MV]; 3]; 2],
    pub has_hp_mv_orig: [[bool; 3]; 2],
    pub ex_emb_clean: [[[f32; V10_MAX_D_EX]; 3]; 2],
    pub ex_pre_static_f: [[[f32; V10_MAX_D_EX]; 3]; 2],
    pub ex_pre_static_h: [[[u16; V10_MAX_D_EX]; 3]; 2],
    pub ex_pre_meta_clean_f: [[[f32; V10_MAX_D_EX]; 3]; 2],
    pub ex_pre_meta_clean_h: [[[u16; V10_MAX_D_EX]; 3]; 2],
    pub ex_pre_no_hp_f: [[[f32; V10_MAX_D_EX]; 3]; 2],
    pub ex_pre_no_hp_h: [[[u16; V10_MAX_D_EX]; 3]; 2],
    pub mon_v9_static_f: [[[f32; V10_MAX_D_MON]; 3]; 2],
    pub mon_v9_static_h: [[[u16; V10_MAX_D_MON]; 3]; 2],
    pub ex_clean_mon_contrib_f: [[[f32; V10_MAX_D_MON]; 3]; 2],
    pub enc0_clean: [[[[f32; V10_MAX_D_MON]; 2]; 3]; 2],
    pub proj_clean_bench: [[[[f32; V10_MAX_PROJ]; 2]; 3]; 2],
    pub proj_clean_act: [[[f32; V10_MAX_PROJ]; 3]; 2],
    pub root_bench_cache: Option<Box<V10RootBenchCache>>,
    pub edge_ue_clean_f: [[[[f32; V10_MAX_D_EDGE]; 3]; 3]; 2],
    pub edge_ue_clean_h: [[[[u16; V10_MAX_D_EDGE]; 3]; 3]; 2],
}

impl V10WorldLut {
    pub fn build(info: &BattleStatic, base_lut: &VnetWorldLut, w: &V10Weights) -> Self {
        let mut pair_mv = [[[[V10PairMoveBase::default(); 4]; 3]; 3]; 2];
        let mut pair_sum = [[[V10PairCleanSum::default(); 3]; 3]; 2];
        let mut struggle_pair = [[[(0.0f64, 0.0f64, 0.0f64); 3]; 3]; 2];
        let mut spe_log_clean = [[[0.0f32; 3]; 3]; 2];
        let mut mv_h_full = [[[[0.0f32; V10_MAX_D_MV]; 4]; 3]; 2];
        let mut mv_sum_full = [[[0.0f32; V10_MAX_D_MV]; 3]; 2];
        let mut mv_max_full = [[[0.0f32; V10_MAX_D_MV]; 3]; 2];
        let mut has_hp_mv_orig = [[false; 3]; 2];
        let mut ex_emb_clean = [[[0.0f32; V10_MAX_D_EX]; 3]; 2];
        let mut ex_pre_static_f = [[[0.0f32; V10_MAX_D_EX]; 3]; 2];
        let mut ex_pre_static_h = [[[0u16; V10_MAX_D_EX]; 3]; 2];
        let mut ex_pre_meta_clean_f = [[[0.0f32; V10_MAX_D_EX]; 3]; 2];
        let mut ex_pre_meta_clean_h = [[[0u16; V10_MAX_D_EX]; 3]; 2];
        let mut ex_pre_no_hp_f = [[[0.0f32; V10_MAX_D_EX]; 3]; 2];
        let mut ex_pre_no_hp_h = [[[0u16; V10_MAX_D_EX]; 3]; 2];
        let mut mon_v9_static_f = [[[0.0f32; V10_MAX_D_MON]; 3]; 2];
        let mut mon_v9_static_h = [[[0u16; V10_MAX_D_MON]; 3]; 2];
        let mut ex_clean_mon_contrib_f = [[[0.0f32; V10_MAX_D_MON]; 3]; 2];
        let mut enc0_clean = [[[[0.0f32; V10_MAX_D_MON]; 2]; 3]; 2];
        let mut proj_clean_bench = [[[[0.0f32; V10_MAX_PROJ]; 2]; 3]; 2];
        let mut proj_clean_act = [[[0.0f32; V10_MAX_PROJ]; 3]; 2];
        let mut edge_ue_clean_f = [[[[0.0f32; V10_MAX_D_EDGE]; 3]; 3]; 2];
        let mut edge_ue_clean_h = [[[[0u16; V10_MAX_D_EDGE]; 3]; 3]; 2];

        // 1. Per-mon static `v9_mon` accumulator (83 rows), static moves & clean `ex_emb`
        let fbit = |m: u8| if m != 0 { 1.0f32 } else { 0.0f32 };
        for s in 0..2 {
            for sl in 0..3 {
                let spec = info.mon(s, sl);
                if !spec.is_present() {
                    continue;
                }
                let spikes_v = if base_lut.m_spikes[s][sl] != 0 {
                    1.0f32
                } else if base_lut.m_rapid_spin[s][sl] != 0 {
                    0.5f32
                } else {
                    0.0f32
                };
                let mut sv = [0.0f32; MON_STATIC_IDX.len()];
                sv[0] = 1.0f32;
                sv[1] = base_lut.max_hp_norm[s][sl];
                sv[2] = base_lut.level_norm[s][sl];
                sv[3] = if base_lut.orig_has_lefties[s][sl] { 1.0 } else { 0.0 };
                sv[4] = base_lut.orig_berry_heal[s][sl] as f32;
                sv[5] = base_lut.orig_has_status_berry[s][sl] as f32;
                sv[6] = fbit(base_lut.m_recover[s][sl]);
                sv[7] = fbit(base_lut.m_rest[s][sl]);
                sv[8] = fbit(base_lut.m_sleep_talk[s][sl]);
                sv[9] = fbit(base_lut.is_boom_mask[s][sl]);
                sv[10] = fbit(base_lut.m_setup[s][sl]);
                sv[11] = fbit(base_lut.m_disrupt[s][sl]);
                sv[12] = fbit(base_lut.m_priority[s][sl]);
                sv[13] = fbit(base_lut.m_slp_mv[s][sl]);
                sv[14] = fbit(base_lut.m_para_mv[s][sl]);
                sv[15] = fbit(base_lut.m_phaze_haze[s][sl]);
                sv[16] = fbit(base_lut.m_trap[s][sl]);
                sv[17] = base_lut.orig_has_survive_item[s][sl] as f32;
                sv[18] = fbit(base_lut.m_heal_bell[s][sl]);
                sv[19] = fbit(base_lut.m_counter[s][sl]);
                sv[20] = fbit(base_lut.m_baton_pass[s][sl]);
                sv[21] = spikes_v;
                sv[22] = fbit(base_lut.m_dbond[s][sl]);
                let st_f = base_lut.static_stats[s][sl];
                sv[23..31].copy_from_slice(&st_f);
                sv[32 + (base_lut.orig_item_bucket[s][sl] as usize).min(16)] = 1.0;
                let fbits = base_lut.full_fine_move_mask[s][sl];
                for bi in 0..33 {
                    if (fbits & (1u64 << bi)) != 0 {
                        sv[50 + bi] = 1.0;
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if w.use_fp16 {
                    unsafe {
                        mon_v9_static_h[s][sl][..w.d_mon_pad]
                            .copy_from_slice(&w.mon_enc_b_h[..w.d_mon_pad]);
                        fp16_gemv_add::<true>(
                            mon_v9_static_h[s][sl].as_mut_ptr(),
                            &sv,
                            w.mon_v9_reord_h.as_ptr(),
                            w.d_mon_pad,
                        );
                    }
                } else {
                    mon_v9_static_f[s][sl][..w.d_mon_pad]
                        .copy_from_slice(&w.mon_enc_b[..w.d_mon_pad]);
                    matvec_f32_add::<true>(
                        &mut mon_v9_static_f[s][sl][..w.d_mon_pad],
                        &sv,
                        &w.mon_v9_reord_t,
                        w.d_mon_pad,
                    );
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    mon_v9_static_f[s][sl][..w.d_mon_pad]
                        .copy_from_slice(&w.mon_enc_b[..w.d_mon_pad]);
                    matvec_f32_add::<true>(
                        &mut mon_v9_static_f[s][sl][..w.d_mon_pad],
                        &sv,
                        &w.mon_v9_reord_t,
                        w.d_mon_pad,
                    );
                }

                let sp = spec.species_data();
                let mut has_mv = false;
                let mut has_hp_mv = 0.0f32;
                let mut msum = [0.0f32; V10_MAX_D_MV];
                let mut mmax = [-1e9f32; V10_MAX_D_MV];

                for mi in 0..4 {
                    let mid = spec.moves[mi];
                    if mid == MOVE_NONE {
                        continue;
                    }
                    has_mv = true;
                    if mid == MOVE_HIDDENPOWER {
                        has_hp_mv = 1.0;
                        has_hp_mv_orig[s][sl] = true;
                    }
                    let md = &MOVE_TABLE[mid as usize];
                    let eff_type = spec.move_type(md).min(17);
                    let eff_pow = if md.effect == MoveEffect::HiddenPower {
                        spec.hp_power as f32
                    } else {
                        md.power as f32
                    };
                    let is_dmg = md.category != 0;
                    let pp = md.max_pp as f32;
                    let mut mv_in = [0.0f32; V10_MV_IN];
                    mv_in[0] = 1.0;
                    mv_in[1] = if md.max_pp > 0 { 1.0 } else { 0.0 };
                    mv_in[2] = 1.0;
                    mv_in[3] = (pp / 32.0).clamp(0.0, 1.5);
                    mv_in[4] = if md.max_pp == 1 || md.max_pp == 2 { 1.0 } else { 0.0 };
                    mv_in[5] = (eff_pow / 150.0).clamp(0.0, 2.0);
                    mv_in[6] = base_acc_prob(md.acc_idx, (md.flags & MF_ALWAYS_HIT) != 0);
                    mv_in[7] = if is_dmg && eff_type != TYPE_NONE && (sp.type1 == eff_type || sp.type2 == eff_type) {
                        1.0
                    } else {
                        0.0
                    };
                    mv_in[8] = if is_dmg && type_is_physical(eff_type) { 1.0 } else { 0.0 };
                    mv_in[9] = if is_dmg && !type_is_physical(eff_type) { 1.0 } else { 0.0 };
                    mv_in[12..18].copy_from_slice(&w.emb_type[eff_type as usize]);
                    mv_in[18..26]
                        .copy_from_slice(&w.emb_eff[(md.effect as usize).min(V10_VOCAB_EFF - 1)]);
                    mv_in[26..30]
                        .copy_from_slice(&w.emb_sec[(md.sec_kind as usize).min(V10_VOCAB_SEC - 1)]);

                    let mut acc = [0.0f32; V10_MAX_D_MV];
                    #[cfg(target_arch = "aarch64")]
                    if w.use_fp16 {
                        unsafe {
                            let mut acc_h = [0u16; V10_MAX_D_MV];
                            acc_h[..w.d_mv_pad].copy_from_slice(&w.mv_proj_b_h[..w.d_mv_pad]);
                            fp16_gemv_add::<false>(
                                acc_h.as_mut_ptr(),
                                &mv_in,
                                w.mv_proj_h.as_ptr(),
                                w.d_mv_pad,
                            );
                            fp16_vec_to_f32(acc_h.as_ptr(), acc.as_mut_ptr(), w.d_mv_pad / 8);
                        }
                    } else {
                        acc[..w.d_mv_pad].copy_from_slice(&w.mv_proj_b[..w.d_mv_pad]);
                        matvec_f32_add::<false>(&mut acc, &mv_in, &w.mv_proj_t, w.d_mv_pad);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        acc[..w.d_mv_pad].copy_from_slice(&w.mv_proj_b[..w.d_mv_pad]);
                        matvec_f32_add::<false>(&mut acc, &mv_in, &w.mv_proj_t, w.d_mv_pad);
                    }
                    silu_slice_inplace(&mut acc, w.d_mv_pad);
                    for d in 0..w.d_mv {
                        let v = acc[d];
                        mv_h_full[s][sl][mi][d] = v;
                        msum[d] += v;
                        if v > mmax[d] {
                            mmax[d] = v;
                        }
                    }
                }
                if has_mv {
                    mv_sum_full[s][sl][..w.d_mv].copy_from_slice(&msum[..w.d_mv]);
                    mv_max_full[s][sl][..w.d_mv].copy_from_slice(&mmax[..w.d_mv]);
                }

                // Reordered `ex_in`: `[static_meta(31) | dyn_meta(15) | moves(2*d_mv) | raw_hp(1)]`
                let mut ex_st = [0.0f32; 31];
                if (sp.type1 as usize) < 17 {
                    ex_st[sp.type1 as usize] = 1.0;
                }
                if (sp.type2 as usize) < 17 {
                    ex_st[sp.type2 as usize] = 1.0;
                }
                let t1 = (sp.type1 as usize).min(17);
                let t2 = (sp.type2 as usize).min(17);
                for k in 0..6 {
                    ex_st[17 + k] = w.emb_type[t1][k] + w.emb_type[t2][k];
                }
                ex_st[23] = (spec.hp_power as f32) / 70.0;
                let max_hp_n = (spec.max_hp() as f32) / 511.0;
                ex_st[24] = max_hp_n;
                ex_st[25..31].copy_from_slice(&w.emb_type[(spec.hp_type() as usize).min(17)]);

                let mut ex_dm = [0.0f32; 15];
                ex_dm[2] = has_hp_mv;
                ex_dm[5..11].copy_from_slice(&w.emb_slp[0]);
                ex_dm[11 + if spec.item != 0 { 1 } else { 0 }] = 1.0;

                let mut mv_cat = [0.0f32; 2 * V10_MAX_D_MV];
                mv_cat[..w.d_mv].copy_from_slice(&mv_sum_full[s][sl][..w.d_mv]);
                mv_cat[w.d_mv..2 * w.d_mv].copy_from_slice(&mv_max_full[s][sl][..w.d_mv]);
                let last_idx = w.ex_mon_in - 1;

                let mut eacc = [0.0f32; V10_MAX_D_EX];
                #[cfg(target_arch = "aarch64")]
                if w.use_fp16 {
                    unsafe {
                        let d_ex_pad = w.d_ex_pad;
                        ex_pre_static_h[s][sl][..d_ex_pad].copy_from_slice(&w.ex_mon_b_h[..d_ex_pad]);
                        fp16_gemv_add::<true>(
                            ex_pre_static_h[s][sl].as_mut_ptr(),
                            &ex_st,
                            w.ex_mon_h.as_ptr(),
                            d_ex_pad,
                        );
                        ex_pre_meta_clean_h[s][sl][..d_ex_pad]
                            .copy_from_slice(&ex_pre_static_h[s][sl][..d_ex_pad]);
                        fp16_gemv_add::<true>(
                            ex_pre_meta_clean_h[s][sl].as_mut_ptr(),
                            &ex_dm,
                            w.ex_mon_h.as_ptr().add(31 * d_ex_pad),
                            d_ex_pad,
                        );
                        ex_pre_no_hp_h[s][sl][..d_ex_pad]
                            .copy_from_slice(&ex_pre_meta_clean_h[s][sl][..d_ex_pad]);
                        fp16_gemv_add::<false>(
                            ex_pre_no_hp_h[s][sl].as_mut_ptr(),
                            &mv_cat[..2 * w.d_mv],
                            w.ex_mon_h.as_ptr().add(46 * d_ex_pad),
                            d_ex_pad,
                        );
                        let mut acc_h = ex_pre_no_hp_h[s][sl];
                        if max_hp_n != 0.0 {
                            fp16_accum_1(
                                acc_h.as_mut_ptr(),
                                w.ex_mon_h.as_ptr().add(last_idx * d_ex_pad),
                                max_hp_n,
                                d_ex_pad / 8,
                            );
                        }
                        fp16_vec_to_f32(acc_h.as_ptr(), eacc.as_mut_ptr(), d_ex_pad / 8);
                    }
                } else {
                    let d_ex_pad = w.d_ex_pad;
                    ex_pre_static_f[s][sl][..d_ex_pad].copy_from_slice(&w.ex_mon_b[..d_ex_pad]);
                    matvec_f32_add::<true>(
                        &mut ex_pre_static_f[s][sl][..d_ex_pad],
                        &ex_st,
                        &w.ex_mon_t,
                        d_ex_pad,
                    );
                    ex_pre_meta_clean_f[s][sl][..d_ex_pad]
                        .copy_from_slice(&ex_pre_static_f[s][sl][..d_ex_pad]);
                    matvec_f32_add::<true>(
                        &mut ex_pre_meta_clean_f[s][sl][..d_ex_pad],
                        &ex_dm,
                        &w.ex_mon_t[31 * d_ex_pad..],
                        d_ex_pad,
                    );
                    ex_pre_no_hp_f[s][sl][..d_ex_pad]
                        .copy_from_slice(&ex_pre_meta_clean_f[s][sl][..d_ex_pad]);
                    matvec_f32_add::<false>(
                        &mut ex_pre_no_hp_f[s][sl][..d_ex_pad],
                        &mv_cat[..2 * w.d_mv],
                        &w.ex_mon_t[46 * d_ex_pad..],
                        d_ex_pad,
                    );
                    eacc[..d_ex_pad].copy_from_slice(&ex_pre_no_hp_f[s][sl][..d_ex_pad]);
                    if max_hp_n != 0.0 {
                        matvec_f32_add::<false>(
                            &mut eacc[..d_ex_pad],
                            &[max_hp_n],
                            &w.ex_mon_t[last_idx * d_ex_pad..(last_idx + 1) * d_ex_pad],
                            d_ex_pad,
                        );
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let d_ex_pad = w.d_ex_pad;
                    ex_pre_static_f[s][sl][..d_ex_pad].copy_from_slice(&w.ex_mon_b[..d_ex_pad]);
                    matvec_f32_add::<true>(
                        &mut ex_pre_static_f[s][sl][..d_ex_pad],
                        &ex_st,
                        &w.ex_mon_t,
                        d_ex_pad,
                    );
                    ex_pre_meta_clean_f[s][sl][..d_ex_pad]
                        .copy_from_slice(&ex_pre_static_f[s][sl][..d_ex_pad]);
                    matvec_f32_add::<true>(
                        &mut ex_pre_meta_clean_f[s][sl][..d_ex_pad],
                        &ex_dm,
                        &w.ex_mon_t[31 * d_ex_pad..],
                        d_ex_pad,
                    );
                    ex_pre_no_hp_f[s][sl][..d_ex_pad]
                        .copy_from_slice(&ex_pre_meta_clean_f[s][sl][..d_ex_pad]);
                    matvec_f32_add::<false>(
                        &mut ex_pre_no_hp_f[s][sl][..d_ex_pad],
                        &mv_cat[..2 * w.d_mv],
                        &w.ex_mon_t[46 * d_ex_pad..],
                        d_ex_pad,
                    );
                    eacc[..d_ex_pad].copy_from_slice(&ex_pre_no_hp_f[s][sl][..d_ex_pad]);
                    if max_hp_n != 0.0 {
                        matvec_f32_add::<false>(
                            &mut eacc[..d_ex_pad],
                            &[max_hp_n],
                            &w.ex_mon_t[last_idx * d_ex_pad..(last_idx + 1) * d_ex_pad],
                            d_ex_pad,
                        );
                    }
                }
                layer_norm_inplace(&mut eacc, &w.ex_mon_ln_w, &w.ex_mon_ln_b, w.d_ex);
                silu_slice_inplace(&mut eacc, w.d_ex_pad);
                ex_emb_clean[s][sl][..w.d_ex].copy_from_slice(&eacc[..w.d_ex]);

                // Precompute `ex_emb_clean @ W_mon_ex` (0-ULP exact with runtime `mon_ex` kernel!)
                #[cfg(target_arch = "aarch64")]
                if w.use_fp16 {
                    unsafe {
                        let zero_h = [0u16; V10_MAX_D_MON];
                        let x_rows = [
                            ex_emb_clean[s][sl].as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        ];
                        let init_rows = [
                            zero_h.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        ];
                        let out_rows = [
                            ex_clean_mon_contrib_f[s][sl].as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        ];
                        fp16_gemm_tiled_batch(&w.mon_ex_tiled, &x_rows, &init_rows, &out_rows, 1);
                    }
                } else {
                    matvec_f32_add::<false>(
                        &mut ex_clean_mon_contrib_f[s][sl][..w.d_mon_pad],
                        &ex_emb_clean[s][sl][..w.d_ex],
                        &w.mon_ex_t,
                        w.d_mon_pad,
                    );
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                unsafe {
                    let x_rows = [
                        ex_emb_clean[s][sl].as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                    ];
                    let init_null = [std::ptr::null::<f32>(); 6];
                    let out_f = [
                        ex_clean_mon_contrib_f[s][sl].as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    ];
                    wasm_q8_gemm_batch_k(&w.q_mon_ex, w.d_ex, &x_rows, &init_null, &out_f, 1);
                }
                #[cfg(not(any(
                    target_arch = "aarch64",
                    all(target_arch = "wasm32", target_feature = "simd128")
                )))]
                {
                    matvec_f32_add::<false>(
                        &mut ex_clean_mon_contrib_f[s][sl][..w.d_mon_pad],
                        &ex_emb_clean[s][sl][..w.d_ex],
                        &w.mon_ex_t,
                        w.d_mon_pad,
                    );
                }

                if w.self_only_mon {
                    let spe_f = ((base_lut.base_spe_x3360[s][sl].max(1) as f64 / 3360.0) / 300.0)
                        .clamp(0.0, 3.0) as f32;
                    let dyn_clean_0: [f32; 7] = [
                        1.0f32,
                        base_lut.full_pp_frac[s][sl] as f32,
                        base_lut.full_heal_pp_frac[s][sl] as f32,
                        1.0f32,
                        spe_f,
                        base_lut.full_tot_pp_norm[s][sl],
                        base_lut.full_min_nz_pp_norm[s][sl],
                    ];
                    let mut dyn_clean_1 = dyn_clean_0;
                    if base_lut.grounded[s][sl] {
                        dyn_clean_1[3] = 0.875f32;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if w.use_fp16 {
                        unsafe {
                            precompute_v105_clean_mon_fp16(
                                w, &mon_v9_static_h[s][sl], &ex_clean_mon_contrib_f[s][sl],
                                &dyn_clean_0, &dyn_clean_1,
                                &mut enc0_clean[s][sl], &mut proj_clean_bench[s][sl], &mut proj_clean_act[s][sl],
                            );
                        }
                    } else {
                        for sp_idx in 0..2 {
                            let dx = if sp_idx == 0 { &dyn_clean_0 } else { &dyn_clean_1 };
                            let dst = &mut enc0_clean[s][sl][sp_idx];
                            dst[..w.d_mon_pad].copy_from_slice(&mon_v9_static_f[s][sl][..w.d_mon_pad]);
                            matvec_f32_add::<false>(&mut dst[..w.d_mon_pad], dx, &w.mon_dyn_t, w.d_mon_pad);
                            for d in 0..w.d_mon_pad { dst[d] += ex_clean_mon_contrib_f[s][sl][d]; }
                            silu_slice_inplace(dst, w.d_mon_pad);
                            let pb = &mut proj_clean_bench[s][sl][sp_idx];
                            pb[..w.proj_pad].copy_from_slice(&w.proj_b_bench_f[..w.proj_pad]);
                            matvec_f32_add::<false>(&mut pb[..w.proj_pad], &dst[..w.d_mon], &w.proj_t, w.proj_pad);
                        }
                        let pa = &mut proj_clean_act[s][sl];
                        pa[..w.proj_pad].copy_from_slice(&w.proj_b_act_f[..w.proj_pad]);
                        matvec_f32_add::<false>(&mut pa[..w.proj_pad], &enc0_clean[s][sl][0][..w.d_mon], &w.proj_t, w.proj_pad);
                    }
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    unsafe {
                        use core::arch::wasm32::*;
                        for sp_idx in 0..2 {
                            let dx = if sp_idx == 0 { &dyn_clean_0 } else { &dyn_clean_1 };
                            let dx_rows = [dx.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                            let init_rows = [mon_v9_static_f[s][sl].as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                            let out_rows = [enc0_clean[s][sl][sp_idx].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
                            wasm_q8_gemm_batch_k(&w.q_mon_dyn, 7, &dx_rows, &init_rows, &out_rows, 1);
                            let dst = enc0_clean[s][sl][sp_idx].as_mut_ptr();
                            let src = ex_clean_mon_contrib_f[s][sl].as_ptr();
                            let mut c = 0usize;
                            while c < w.d_mon_pad {
                                let a = v128_load(dst.add(c) as *const v128);
                                let b = v128_load(src.add(c) as *const v128);
                                v128_store(dst.add(c) as *mut v128, f32x4_add(a, b));
                                c += 4;
                            }
                            silu_slice_inplace(&mut enc0_clean[s][sl][sp_idx], w.d_mon_pad);
                            let px_rows = [enc0_clean[s][sl][sp_idx].as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                            let pb_init = [w.proj_b_bench_f.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                            let pb_out = [proj_clean_bench[s][sl][sp_idx].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
                            wasm_q8_gemm_batch_k(&w.q_proj, w.d_mon, &px_rows, &pb_init, &pb_out, 1);
                        }
                        let px_rows = [enc0_clean[s][sl][0].as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                        let pa_init = [w.proj_b_act_f.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
                        let pa_out = [proj_clean_act[s][sl].as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
                        wasm_q8_gemm_batch_k(&w.q_proj, w.d_mon, &px_rows, &pa_init, &pa_out, 1);
                    }
                    #[cfg(not(any(
                        target_arch = "aarch64",
                        all(target_arch = "wasm32", target_feature = "simd128")
                    )))]
                    {
                        for sp_idx in 0..2 {
                            let dx = if sp_idx == 0 { &dyn_clean_0 } else { &dyn_clean_1 };
                            let dst = &mut enc0_clean[s][sl][sp_idx];
                            dst[..w.d_mon_pad].copy_from_slice(&mon_v9_static_f[s][sl][..w.d_mon_pad]);
                            matvec_f32_add::<false>(&mut dst[..w.d_mon_pad], dx, &w.mon_dyn_t, w.d_mon_pad);
                            for d in 0..w.d_mon_pad { dst[d] += ex_clean_mon_contrib_f[s][sl][d]; }
                            silu_slice_inplace(dst, w.d_mon_pad);
                            let pb = &mut proj_clean_bench[s][sl][sp_idx];
                            pb[..w.proj_pad].copy_from_slice(&w.proj_b_bench_f[..w.proj_pad]);
                            matvec_f32_add::<false>(&mut pb[..w.proj_pad], &dst[..w.d_mon], &w.proj_t, w.proj_pad);
                        }
                        let pa = &mut proj_clean_act[s][sl];
                        pa[..w.proj_pad].copy_from_slice(&w.proj_b_act_f[..w.proj_pad]);
                        matvec_f32_add::<false>(&mut pa[..w.proj_pad], &enc0_clean[s][sl][0][..w.d_mon], &w.proj_t, w.proj_pad);
                    }
                }
            }
        }

        // 2. Pairwise 3x3 neutral move bounds & clean edge features (`role = 0.0`)
        let base_st = BattleState::new(info);
        let mut dmg_best_clean = [[[0.0f64; 3]; 3]; 2];
        let mut wall_clean = [[[0.0f64; 3]; 3]; 2];
        let mut spe_clean = [[[0.5f64; 3]; 3]; 2];
        let mut edge_clean = [[[[0.0f32; V10_EDGE_FEATS]; 3]; 3]; 2];

        for s in 0..2 {
            let opp = s ^ 1;
            for a in 0..3 {
                let att_spec = info.mon(s, a);
                if !att_spec.is_present() {
                    continue;
                }
                for e in 0..3 {
                    let def_spec = info.mon(opp, e);
                    if !def_spec.is_present() {
                        continue;
                    }
                    let def_sp = def_spec.species_data();
                    let def_max_hp = def_spec.max_hp().max(1) as f64;
                    let def_bp = ITEM_TABLE[def_spec.item as usize].kind == ItemKind::BrightPowder;
                    let def_is_ground = def_sp.type1 == TYPE_GROUND || def_sp.type2 == TYPE_GROUND;
                    let def_is_steel_psn = matches!(def_sp.type1, TYPE_STEEL | TYPE_POISON)
                        || matches!(def_sp.type2, TYPE_STEEL | TYPE_POISON);
                    let def_is_grass = def_sp.type1 == TYPE_GRASS || def_sp.type2 == TYPE_GRASS;

                    let mut ps = base_st;
                    ps.set_active_idx(s, a);
                    ps.set_active_idx(opp, e);

                    if let Some((lo, hi, cr)) =
                        exact_single_hit_bounds(&ps, info, s, MOVE_STRUGGLE, false, None)
                    {
                        struggle_pair[s][a][e] = (
                            lo as f64 / def_max_hp,
                            0.5 * (lo as f64 + hi as f64) / def_max_hp,
                            cr as f64 / def_max_hp,
                        );
                    }

                    let mut best_phys = 0.0f64;
                    let mut best_spec = 0.0f64;
                    let mut best1 = 0.0f64;
                    let mut best2 = 0.0f64;
                    let mut best_min_roll = 0.0f64;
                    let mut best_max_cr = 0.0f64;
                    let mut best_acc = 1.0f64;
                    let mut best_boom = 0.0f64;
                    let mut best_prio = 0.0f64;
                    let mut can_slp_par = 0.0f32;
                    let mut can_tox_seed = 0.0f32;
                    let mut can_tox_st = false;
                    let mut can_ls_mv = false;
                    let mut has_sf = false;
                    let mut any_pp = false;

                    for mi in 0..4 {
                        let mid = att_spec.moves[mi];
                        if mid == MOVE_NONE {
                            continue;
                        }
                        any_pp = true;
                        let md = &MOVE_TABLE[mid as usize];
                        let mut pm = V10PairMoveBase::default();
                        if md.effect == MoveEffect::StatusMove {
                            if md.effect_param == 3
                                || (md.effect_param == 2
                                    && !(md.move_type == TYPE_ELECTRIC && def_is_ground))
                            {
                                pm.can_slp_par = true;
                                can_slp_par = 1.0;
                            } else if (md.effect_param == 6 || md.effect_param == 5)
                                && !def_is_steel_psn
                            {
                                pm.can_tox_seed = true;
                                can_tox_seed = 1.0;
                                can_tox_st = true;
                            }
                            pair_mv[s][a][e][mi] = pm;
                            continue;
                        }
                        if md.effect == MoveEffect::LeechSeed {
                            if !def_is_grass {
                                pm.can_tox_seed = true;
                                can_tox_seed = 1.0;
                                can_ls_mv = true;
                            }
                            pair_mv[s][a][e][mi] = pm;
                            continue;
                        }
                        if md.category == 0 {
                            pair_mv[s][a][e][mi] = pm;
                            continue;
                        }
                        pm.is_dmg = true;
                        pm.is_boom = md.effect == MoveEffect::SelfDestruct;
                        pm.is_prio = md.priority > 0;
                        pm.is_phys = type_is_physical(att_spec.move_type(md));
                        pm.is_super_fang = md.effect == MoveEffect::SuperFang;
                        if pm.is_super_fang {
                            has_sf = true;
                        }
                        let mult = if (md.flags & MF_MULTIHIT_2) != 0 {
                            2.0
                        } else if (md.flags & MF_MULTIHIT_2_5) != 0 {
                            3.0
                        } else {
                            1.0
                        };
                        let acc = move_acc_prob_f64(
                            md.acc_idx,
                            (md.flags & MF_ALWAYS_HIT) != 0,
                            0,
                            0,
                            def_bp,
                        );
                        pm.acc = acc;
                        let (min_d, exp_d, cr_d) = if pm.is_super_fang {
                            let d = 0.5 * acc;
                            (d, d, d)
                        } else if let Some((lo, hi, cr)) =
                            exact_single_hit_bounds(&ps, info, s, mid, false, None)
                        {
                            let mid_v = 0.5 * (lo as f64 + hi as f64);
                            (
                                (lo as f64 * mult / def_max_hp) * acc,
                                (mid_v * mult / def_max_hp) * acc,
                                (cr as f64 * mult / def_max_hp) * acc,
                            )
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        pm.min_d = min_d;
                        pm.exp_d = exp_d;
                        pm.cr_d = cr_d;
                        pair_mv[s][a][e][mi] = pm;

                        if pm.is_boom {
                            if exp_d > best_boom { best_boom = exp_d; }
                        } else {
                            if pm.is_phys {
                                if exp_d > best_phys { best_phys = exp_d; }
                            } else if exp_d > best_spec { best_spec = exp_d; }
                            if pm.is_prio && exp_d > best_prio { best_prio = exp_d; }
                            if exp_d > best1 {
                                best2 = best1;
                                best1 = exp_d;
                                best_min_roll = min_d;
                                best_max_cr = cr_d;
                                best_acc = acc;
                            } else if exp_d > best2 {
                                best2 = exp_d;
                            }
                        }
                    }
                    if !any_pp {
                        let (lo_d, mid_d, cr_d) = struggle_pair[s][a][e];
                        best1 = mid_d;
                        best_phys = mid_d;
                        best_min_roll = lo_d;
                        best_max_cr = cr_d;
                    }
                    pair_sum[s][a][e] = V10PairCleanSum {
                        best_phys,
                        best_spec,
                        best1,
                        best2,
                        best_min_roll,
                        best_max_cr,
                        best_acc,
                        best_boom,
                        best_prio,
                        can_slp_par: can_slp_par > 0.5,
                        can_tox_status: can_tox_st,
                        can_leech_seed: can_ls_mv,
                        has_super_fang: has_sf,
                    };

                    dmg_best_clean[s][a][e] = best1;
                    let has_half = base_lut.m_half_or_w_heal[opp][e] != 0;
                    let has_rest = base_lut.m_rest[opp][e] != 0;
                    let def_left = base_lut.orig_has_lefties[opp][e];
                    let wr = if has_half { ((0.50 - best1) / 0.12).clamp(0.0, 1.0) } else { 0.0 };
                    let ws = if has_rest { 0.75 * ((0.42 - best1) / 0.12).clamp(0.0, 1.0) } else { 0.0 };
                    let wl = if def_left { 0.45 * ((0.24 - best1) * 10.0).clamp(0.0, 1.0) } else { 0.0 };
                    wall_clean[s][a][e] = wr.max(ws).max(wl);

                    let sa = base_lut.base_spe_x3360[s][a].max(1);
                    let se = base_lut.base_spe_x3360[opp][e].max(1);
                    let sp_v = if sa > se { 1.0 } else if sa < se { 0.0 } else { 0.5 };
                    spe_clean[s][a][e] = sp_v;
                    let spe_log = sym_spe_log(sa, se);
                    spe_log_clean[s][a][e] = spe_log;
                    let def_left_v = if def_left { 0.0625 } else { 0.0 };

                    edge_clean[s][a][e] = [
                        (best_phys.min(1.5) / 1.5) as f32,
                        (best_spec.min(1.5) / 1.5) as f32,
                        (best1.min(1.5) / 1.5) as f32,
                        (best2.min(1.5) / 1.5) as f32,
                        (best_min_roll.min(1.5) / 1.5) as f32,
                        (best_max_cr.min(1.5) / 1.5) as f32,
                        best_acc as f32,
                        (best_boom.min(1.5) / 1.5) as f32,
                        (best1.clamp(0.0, 2.0) * 0.5) as f32,
                        ((best_min_roll - 0.85) * 4.0).clamp(0.0, 1.0) as f32,
                        (((best1 / (1.0 + def_left_v)) - 0.42) * 5.0).clamp(0.0, 1.0) as f32,
                        (((best1 / (1.0 + 2.0 * def_left_v)) - 0.28) * 6.0).clamp(0.0, 1.0) as f32,
                        (best_prio.clamp(0.0, 1.5) / 1.5) as f32,
                        sp_v as f32,
                        spe_log,
                        wall_clean[s][a][e] as f32,
                        0.5,
                        can_slp_par,
                        can_tox_seed,
                        0.0,
                    ];
                }
            }
        }

        for a in 0..3 {
            if !info.mon(0, a).is_present() {
                continue;
            }
            let a_left = if base_lut.orig_has_lefties[0][a] { 0.0625 } else { 0.0 };
            for e in 0..3 {
                if !info.mon(1, e).is_present() {
                    continue;
                }
                let e_left = if base_lut.orig_has_lefties[1][e] { 0.0625 } else { 0.0 };
                let my_htk = (1.0 / (dmg_best_clean[0][a][e] - e_left).max(0.02)).min(12.0);
                let opp_htk = (1.0 / (dmg_best_clean[1][e][a] - a_left).max(0.02)).min(12.0);
                let margin = (opp_htk - my_htk)
                    + 0.4 * (spe_clean[0][a][e] - spe_clean[1][e][a])
                    + 2.0 * (wall_clean[1][e][a] - wall_clean[0][a][e]);
                let b01 = 1.0 / (1.0 + (-margin * 0.55).exp());
                edge_clean[0][a][e][16] = b01 as f32;
                edge_clean[1][e][a][16] = (1.0 - b01) as f32;

                #[cfg(target_arch = "aarch64")]
                if w.use_fp16 {
                    unsafe {
                        let x_rows = [
                            edge_clean[0][a][e].as_ptr(),
                            edge_clean[1][e][a].as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        ];
                        let init_rows = [
                            w.edge_e_b_h.as_ptr(),
                            w.edge_e_b_h.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        ];
                        let out_h_rows = [
                            edge_ue_clean_h[0][a][e].as_mut_ptr(),
                            edge_ue_clean_h[1][e][a].as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        ];
                        fp16_gemm_tiled_batch_to_h(
                            &w.edge_e_19_tiled,
                            &x_rows,
                            &init_rows,
                            &out_h_rows,
                            2,
                        );
                        fp16_vec_to_f32(
                            edge_ue_clean_h[0][a][e].as_ptr(),
                            edge_ue_clean_f[0][a][e].as_mut_ptr(),
                            w.d_edge_pad / 8,
                        );
                        fp16_vec_to_f32(
                            edge_ue_clean_h[1][e][a].as_ptr(),
                            edge_ue_clean_f[1][e][a].as_mut_ptr(),
                            w.d_edge_pad / 8,
                        );
                    }
                    continue;
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    unsafe {
                        let x_rows = [
                            edge_clean[0][a][e].as_ptr(),
                            edge_clean[1][e][a].as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        ];
                        let init_rows = [
                            w.edge_e_b.as_ptr(),
                            w.edge_e_b.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        ];
                        let out_rows = [
                            edge_ue_clean_f[0][a][e].as_mut_ptr(),
                            edge_ue_clean_f[1][e][a].as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                        ];
                        wasm_f32_gemm_batch(&w.edge_e_19_f32t, &x_rows, &init_rows, &out_rows, 2);
                    }
                    continue;
                }
                for &(s, i, j) in &[(0usize, a, e), (1usize, e, a)] {
                    edge_ue_clean_f[s][i][j][..w.d_edge_pad]
                        .copy_from_slice(&w.edge_e_b[..w.d_edge_pad]);
                    matvec_f32_add::<true>(
                        &mut edge_ue_clean_f[s][i][j][..w.d_edge_pad],
                        &edge_clean[s][i][j][..19],
                        &w.edge_e_t,
                        w.d_edge_pad,
                    );
                }
            }
        }

        Self {
            weights_tag: w.weights_tag,
            pair_mv,
            pair_sum,
            struggle_pair,
            spe_log_clean,
            mv_h_full,
            mv_sum_full,
            mv_max_full,
            has_hp_mv_orig,
            ex_emb_clean,
            ex_pre_static_f,
            ex_pre_static_h,
            ex_pre_meta_clean_f,
            ex_pre_meta_clean_h,
            ex_pre_no_hp_f,
            ex_pre_no_hp_h,
            mon_v9_static_f,
            mon_v9_static_h,
            ex_clean_mon_contrib_f,
            enc0_clean,
            proj_clean_bench,
            proj_clean_act,
            root_bench_cache: None,
            edge_ue_clean_f,
            edge_ue_clean_h,
        }
    }
}

#[inline]
pub fn copy_mon_v10_fields(
    dst: &mut V10WorldLut,
    src: &V10WorldLut,
    side: usize,
    dsl: usize,
    ssl: usize,
) {
    dst.mv_h_full[side][dsl] = src.mv_h_full[side][ssl];
    dst.mv_sum_full[side][dsl] = src.mv_sum_full[side][ssl];
    dst.mv_max_full[side][dsl] = src.mv_max_full[side][ssl];
    dst.has_hp_mv_orig[side][dsl] = src.has_hp_mv_orig[side][ssl];
    dst.ex_emb_clean[side][dsl] = src.ex_emb_clean[side][ssl];
    dst.ex_pre_static_f[side][dsl] = src.ex_pre_static_f[side][ssl];
    dst.ex_pre_static_h[side][dsl] = src.ex_pre_static_h[side][ssl];
    dst.ex_pre_meta_clean_f[side][dsl] = src.ex_pre_meta_clean_f[side][ssl];
    dst.ex_pre_meta_clean_h[side][dsl] = src.ex_pre_meta_clean_h[side][ssl];
    dst.ex_pre_no_hp_f[side][dsl] = src.ex_pre_no_hp_f[side][ssl];
    dst.ex_pre_no_hp_h[side][dsl] = src.ex_pre_no_hp_h[side][ssl];
    dst.mon_v9_static_f[side][dsl] = src.mon_v9_static_f[side][ssl];
    dst.mon_v9_static_h[side][dsl] = src.mon_v9_static_h[side][ssl];
    dst.ex_clean_mon_contrib_f[side][dsl] = src.ex_clean_mon_contrib_f[side][ssl];
    dst.enc0_clean[side][dsl] = src.enc0_clean[side][ssl];
    dst.proj_clean_bench[side][dsl] = src.proj_clean_bench[side][ssl];
    dst.proj_clean_act[side][dsl] = src.proj_clean_act[side][ssl];
}

#[inline]
pub fn copy_mon_v10_clean_fields(
    dst: &mut V10WorldLut,
    src: &V10WorldLut,
    side: usize,
    dsl: usize,
    ssl: usize,
) {
    dst.mon_v9_static_f[side][dsl] = src.mon_v9_static_f[side][ssl];
    #[cfg(target_arch = "aarch64")]
    {
        dst.mon_v9_static_h[side][dsl] = src.mon_v9_static_h[side][ssl];
    }
    dst.ex_clean_mon_contrib_f[side][dsl] = src.ex_clean_mon_contrib_f[side][ssl];
    dst.enc0_clean[side][dsl][0] = src.enc0_clean[side][ssl][0];
    dst.proj_clean_bench[side][dsl][0] = src.proj_clean_bench[side][ssl][0];
    dst.proj_clean_act[side][dsl] = src.proj_clean_act[side][ssl];
}

/// Minimal clean-Turn-0 pairwise copy for `Preview Stage 1` (skips > 20 KB of `pair_mv`/`pair_sum`!).
#[inline]
pub fn copy_pair_v10_clean_fields(
    dst: &mut V10WorldLut,
    src: &V10WorldLut,
    i: usize,
    j: usize,
    s0: usize,
    s1: usize,
) {
    dst.edge_ue_clean_f[0][i][j] = src.edge_ue_clean_f[0][s0][s1];
    dst.edge_ue_clean_f[1][j][i] = src.edge_ue_clean_f[1][s1][s0];
    #[cfg(target_arch = "aarch64")]
    {
        dst.edge_ue_clean_h[0][i][j] = src.edge_ue_clean_h[0][s0][s1];
        dst.edge_ue_clean_h[1][j][i] = src.edge_ue_clean_h[1][s1][s0];
    }
}

#[inline]
pub fn copy_pair_v10_fields(
    dst: &mut V10WorldLut,
    src: &V10WorldLut,
    i: usize,
    j: usize,
    s0: usize,
    s1: usize,
) {
    dst.pair_mv[0][i][j] = src.pair_mv[0][s0][s1];
    dst.pair_mv[1][j][i] = src.pair_mv[1][s1][s0];
    dst.pair_sum[0][i][j] = src.pair_sum[0][s0][s1];
    dst.pair_sum[1][j][i] = src.pair_sum[1][s1][s0];
    dst.struggle_pair[0][i][j] = src.struggle_pair[0][s0][s1];
    dst.struggle_pair[1][j][i] = src.struggle_pair[1][s1][s0];
    dst.spe_log_clean[0][i][j] = src.spe_log_clean[0][s0][s1];
    dst.spe_log_clean[1][j][i] = src.spe_log_clean[1][s1][s0];
    dst.edge_ue_clean_f[0][i][j] = src.edge_ue_clean_f[0][s0][s1];
    dst.edge_ue_clean_f[1][j][i] = src.edge_ue_clean_f[1][s1][s0];
    dst.edge_ue_clean_h[0][i][j] = src.edge_ue_clean_h[0][s0][s1];
    dst.edge_ue_clean_h[1][j][i] = src.edge_ue_clean_h[1][s1][s0];
}

/// Reusable per-thread scratch space (zero stack `memset`s per leaf!).
struct V10Scratch {
    f: VnetFeatures,
    shared: VnetExtractShared,
    dyn_x: [[f32; 30]; 6],
    ex_buf: [[f32; V10_MAX_D_EX]; 6],
    ex_out: [[f32; V10_MAX_D_MON]; 6],
    mon_init_h: [[u16; V10_MAX_D_MON]; 6],
    #[allow(dead_code)]
    mon_init_f: [[f32; V10_MAX_D_MON]; 6],
    enc0: [[[f32; V10_MAX_D_MON]; 3]; 2],
    proj: [[[f32; V10_MAX_PROJ]; 3]; 2],
    ue: [[[[f32; V10_MAX_D_EDGE]; 3]; 3]; 2],
    edge_f: [[[[f32; V10_EDGE_FEATS]; 3]; 3]; 2],
    fuse_in: [[f32; V10_MAX_D_MON + 2 * V10_MAX_D_EDGE + 2 * V10_MAX_D_ALLY]; 6],
    delta: [[f32; V10_MAX_D_MON]; 6],
    side_x: [[f32; V10_MAX_SIDE_DIM]; 2],
    xs: [f32; V10_MAX_SIDE_DIM],
    xd: [f32; V10_MAX_SIDE_DIM],
}

impl V10Scratch {
    const ZERO: Self = Self {
        f: VnetFeatures::ZERO,
        shared: VnetExtractShared::ZERO,
        dyn_x: [[0.0; 30]; 6],
        ex_buf: [[0.0; V10_MAX_D_EX]; 6],
        ex_out: [[0.0; V10_MAX_D_MON]; 6],
        mon_init_h: [[0; V10_MAX_D_MON]; 6],
        mon_init_f: [[0.0; V10_MAX_D_MON]; 6],
        enc0: [[[0.0; V10_MAX_D_MON]; 3]; 2],
        proj: [[[0.0; V10_MAX_PROJ]; 3]; 2],
        ue: [[[[0.0; V10_MAX_D_EDGE]; 3]; 3]; 2],
        edge_f: [[[[0.0; V10_EDGE_FEATS]; 3]; 3]; 2],
        fuse_in: [[0.0; V10_MAX_D_MON + 2 * V10_MAX_D_EDGE + 2 * V10_MAX_D_ALLY]; 6],
        delta: [[0.0; V10_MAX_D_MON]; 6],
        side_x: [[0.0; V10_MAX_SIDE_DIM]; 2],
        xs: [0.0; V10_MAX_SIDE_DIM],
        xd: [0.0; V10_MAX_SIDE_DIM],
    };
}

/// Returns true iff mon `(s, sl)` matches the precomputed `V10WorldLut::ex_clean_mon_contrib_f` entry.
#[inline(always)]
fn mon_is_clean_ex(
    state: &BattleState,
    info: &BattleStatic,
    s: usize,
    sl: usize,
    act: usize,
    shared: &VnetExtractShared,
    v10_lut: Option<&V10WorldLut>,
) -> bool {
    if v10_lut.is_none() || !shared.mon_pp_exact_max[s][sl] {
        return false;
    }
    let mdyn = state.mons[s][sl];
    let spec = info.mon(s, sl);
    if mdyn.hp() != spec.max_hp() || mdyn.status() == Status::Slp {
        return false;
    }
    let is_act = sl == act;
    if is_act && (state.encore_turns(s) != 0 || state.last_move_slot(s) < 4) {
        return false;
    }
    let item_src = state.item_src(s, sl);
    let own_src = (s * 3 + sl + 1) as u8;
    if spec.item == 0 {
        item_src == 0
    } else {
        item_src == own_src
    }
}

/// Returns true iff mon `(s, sl)` matches the precomputed `V10WorldLut::enc0_clean` / `proj_clean` entry (`V10.5`).
#[inline(always)]
fn mon_is_clean_v105(
    state: &BattleState,
    info: &BattleStatic,
    s: usize,
    sl: usize,
    act: usize,
    shared: &VnetExtractShared,
    v10_lut: Option<&V10WorldLut>,
) -> bool {
    if !shared.static_valid[s][sl] || state.mons[s][sl].status() != Status::None {
        return false;
    }
    if sl == act && state.boost(s, stat_idx::SPE) != 0 {
        return false;
    }
    mon_is_clean_ex(state, info, s, sl, act, shared, v10_lut)
}

thread_local! {
    static V10_SCRATCH: std::cell::RefCell<V10Scratch> =
        const { std::cell::RefCell::new(V10Scratch::ZERO) };
}

/// Shared pair-edge feature preparation (reuses `VnetExtractShared` for zero duplicate speed/HP/item/PP work!).
#[inline(always)]
fn prepare_dirty_pair_edges(
    state: &BattleState,
    info: &BattleStatic,
    rev_alive: [u8; 2],
    shared: &VnetExtractShared,
    v10_lut: Option<&V10WorldLut>,
    edge_f: &mut [[[[f32; V10_EDGE_FEATS]; 3]; 3]; 2],
    clean_mask: &mut [[bool; 3]; 3],
) {
    let mut mon_full_hp_clean = [[false; 3]; 2];
    let no_weather = state.weather_turns() == 0;
    let act_idx = [state.active_idx(0), state.active_idx(1)];

    if v10_lut.is_some() {
        for s in 0..2 {
            let act = act_idx[s];
            let has_screen = state.reflect_turns(s) > 0 || state.lightscreen_turns(s) > 0;
            let side_clean = no_weather
                && !has_screen
                && state.safeguard_turns(s) == 0
                && !state.has_foresight(s);
            if !side_clean {
                continue;
            }
            let act_clean = state.boosts_tc[s] == NEUTRAL_BOOSTS_TC && state.sub_hp[s] == 0;
            for sl in 0..3 {
                if (rev_alive[s] & (1u8 << sl)) == 0 {
                    continue;
                }
                let mdyn = state.mons[s][sl];
                mon_full_hp_clean[s][sl] = shared.mon_pp_exact_max[s][sl]
                    && shared.mon_item_unchanged[s][sl]
                    && mdyn.status() == Status::None
                    && mdyn.hp() == info.mon(s, sl).max_hp()
                    && (sl != act || act_clean);
            }
        }
    }

    let mut any_dirty = false;
    for a in 0..3 {
        if (rev_alive[0] & (1u8 << a)) == 0 {
            continue;
        }
        for e in 0..3 {
            if (rev_alive[1] & (1u8 << e)) == 0 {
                continue;
            }
            if mon_full_hp_clean[0][a] && mon_full_hp_clean[1][e] {
                clean_mask[a][e] = true;
            } else {
                clean_mask[a][e] = false;
                any_dirty = true;
            }
        }
    }
    if !any_dirty {
        return;
    }

    let mut dmg_best = [[[0.0f64; 3]; 3]; 2];
    let mut wall_m = [[[0.0f64; 3]; 3]; 2];

    for s in 0..2 {
        let opp = s ^ 1;
        let act_s = act_idx[s];
        let act_opp = act_idx[opp];
        let opp_refl = state.reflect_turns(opp) > 0;
        let opp_ls = state.lightscreen_turns(opp) > 0;
        let opp_fs = state.has_foresight(opp);
        let opp_sg = state.safeguard_turns(opp) > 0;

        for a in 0..3 {
            if (rev_alive[s] & (1u8 << a)) == 0 {
                continue;
            }
            let att_spec = info.mon(s, a);
            let att_dyn = state.mons[s][a];
            let is_act_a = a == act_s;
            let acc_b = if is_act_a { state.boost(s, stat_idx::ACC) } else { 0 };
            let atk_b = if is_act_a { state.boost(s, stat_idx::ATK) } else { 0 };
            let spa_b = if is_act_a { state.boost(s, stat_idx::SPA) } else { 0 };
            let att_brn = att_dyn.status() == Status::Brn;
            let att_all_pp_nz = shared.mon_pp_full_nz[s][a];

            for e in 0..3 {
                if (rev_alive[opp] & (1u8 << e)) == 0 {
                    continue;
                }
                let is_cl = if s == 0 { clean_mask[a][e] } else { clean_mask[e][a] };
                if is_cl {
                    continue;
                }
                let def_spec = info.mon(opp, e);
                let def_sp = def_spec.species_data();
                let def_dyn = state.mons[opp][e];
                let def_max_hp = def_spec.max_hp().max(1) as f64;
                let def_hp_f = shared.mon_hp_f[opp][e].max(0.05);
                let is_act_d = e == act_opp;
                let eva_b = if is_act_d { state.boost(opp, stat_idx::EVA) } else { 0 };
                let def_b = if is_act_d { state.boost(opp, stat_idx::DEF) } else { 0 };
                let spd_b = if is_act_d { state.boost(opp, stat_idx::SPD) } else { 0 };
                let def_bp =
                    ITEM_TABLE[shared.mon_item_id[opp][e] as usize].kind == ItemKind::BrightPowder;

                let phys_clean = atk_b == 0 && def_b == 0 && !att_brn && !opp_refl;
                let spec_clean = spa_b == 0 && spd_b == 0 && !opp_ls;
                let dmg_lut_ok = v10_lut.is_some()
                    && no_weather
                    && acc_b == 0
                    && eva_b == 0
                    && !opp_fs
                    && shared.mon_item_unchanged[s][a]
                    && shared.mon_item_unchanged[opp][e];

                let mut ps_opt: Option<BattleState> = None;
                let mut best_phys = 0.0f64;
                let mut best_spec = 0.0f64;
                let mut best1 = 0.0f64;
                let mut best2 = 0.0f64;
                let mut best_min_roll = 0.0f64;
                let mut best_max_cr = 0.0f64;
                let mut best_acc = 1.0f64;
                let mut best_boom = 0.0f64;
                let mut best_prio = 0.0f64;
                let mut can_slp_par = 0.0f32;
                let mut can_tox_seed = 0.0f32;
                let mut any_pp = false;

                let def_statused = def_dyn.status() != Status::None;
                let def_has_sub = is_act_d && state.sub_hp[opp] > 0;

                if dmg_lut_ok && phys_clean && spec_clean && att_all_pp_nz {
                    let ps = v10_lut.unwrap().pair_sum[s][a][e];
                    if !ps.has_super_fang {
                        best_phys = ps.best_phys;
                        best_spec = ps.best_spec;
                        best1 = ps.best1;
                        best2 = ps.best2;
                        best_min_roll = ps.best_min_roll;
                        best_max_cr = ps.best_max_cr;
                        best_acc = ps.best_acc;
                        best_boom = ps.best_boom;
                        best_prio = ps.best_prio;
                        if ps.can_slp_par && !def_statused && !def_has_sub && !opp_sg {
                            can_slp_par = 1.0;
                        }
                        if !def_has_sub
                            && (ps.can_leech_seed
                                || (ps.can_tox_status && !def_statused && !opp_sg))
                        {
                            can_tox_seed = 1.0;
                        }
                        any_pp = true;
                    }
                }

                if !any_pp {
                    let def_is_ground = def_sp.type1 == TYPE_GROUND || def_sp.type2 == TYPE_GROUND;
                    let def_is_steel_psn = matches!(def_sp.type1, TYPE_STEEL | TYPE_POISON)
                        || matches!(def_sp.type2, TYPE_STEEL | TYPE_POISON);
                    let def_is_grass = def_sp.type1 == TYPE_GRASS || def_sp.type2 == TYPE_GRASS;

                    for mi in 0..4 {
                        let mid = att_spec.moves[mi];
                        if mid == MOVE_NONE || att_dyn.pp[mi] == 0 {
                            continue;
                        }
                        any_pp = true;
                        if let Some(vl) = v10_lut {
                            let pm = vl.pair_mv[s][a][e][mi];
                            if !pm.is_dmg {
                                if pm.can_slp_par && !def_statused && !def_has_sub && !opp_sg {
                                    can_slp_par = 1.0;
                                }
                                if pm.can_tox_seed
                                    && !def_has_sub
                                    && (!def_statused
                                        || MOVE_TABLE[mid as usize].effect == MoveEffect::LeechSeed)
                                    && (!opp_sg
                                        || MOVE_TABLE[mid as usize].effect == MoveEffect::LeechSeed)
                                {
                                    can_tox_seed = 1.0;
                                }
                                continue;
                            }
                            if pm.is_super_fang {
                                let acc = if dmg_lut_ok {
                                    pm.acc
                                } else {
                                    let md = &MOVE_TABLE[mid as usize];
                                    move_acc_prob_f64(
                                        md.acc_idx,
                                        (md.flags & MF_ALWAYS_HIT) != 0,
                                        acc_b,
                                        eva_b,
                                        def_bp,
                                    )
                                };
                                let d = 0.5 * def_hp_f * acc;
                                if pm.is_phys {
                                    if d > best_phys { best_phys = d; }
                                } else if d > best_spec { best_spec = d; }
                                if d > best1 {
                                    best2 = best1; best1 = d; best_min_roll = d; best_max_cr = d; best_acc = acc;
                                } else if d > best2 { best2 = d; }
                                continue;
                            }
                            if dmg_lut_ok
                                && ((pm.is_phys && phys_clean) || (!pm.is_phys && spec_clean))
                            {
                                let (min_d, exp_d, cr_d, acc) =
                                    (pm.min_d, pm.exp_d, pm.cr_d, pm.acc);
                                if pm.is_boom {
                                    if exp_d > best_boom { best_boom = exp_d; }
                                } else {
                                    if pm.is_phys {
                                        if exp_d > best_phys { best_phys = exp_d; }
                                    } else if exp_d > best_spec { best_spec = exp_d; }
                                    if pm.is_prio && exp_d > best_prio { best_prio = exp_d; }
                                    if exp_d > best1 {
                                        best2 = best1; best1 = exp_d; best_min_roll = min_d; best_max_cr = cr_d; best_acc = acc;
                                    } else if exp_d > best2 { best2 = exp_d; }
                                }
                                continue;
                            }
                        }

                        let md = &MOVE_TABLE[mid as usize];
                        if md.effect == MoveEffect::StatusMove {
                            if !def_statused && !def_has_sub && !opp_sg {
                                if md.effect_param == 3
                                    || (md.effect_param == 2
                                        && !(md.move_type == TYPE_ELECTRIC && def_is_ground))
                                {
                                    can_slp_par = 1.0;
                                } else if (md.effect_param == 6 || md.effect_param == 5)
                                    && !def_is_steel_psn
                                {
                                    can_tox_seed = 1.0;
                                }
                            }
                            continue;
                        }
                        if md.effect == MoveEffect::LeechSeed {
                            if !def_is_grass && !def_has_sub {
                                can_tox_seed = 1.0;
                            }
                            continue;
                        }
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
                        let acc = move_acc_prob_f64(
                            md.acc_idx,
                            (md.flags & MF_ALWAYS_HIT) != 0,
                            acc_b,
                            eva_b,
                            def_bp,
                        );
                        let ps =
                            ps_opt.get_or_insert_with(|| make_pair_state(state, s, a, opp, e));
                        let (min_d, exp_d, cr_d) = if md.effect == MoveEffect::SuperFang {
                            let d = 0.5 * def_hp_f * acc;
                            (d, d, d)
                        } else if let Some((lo, hi, cr)) =
                            exact_single_hit_bounds(ps, info, s, mid, false, None)
                        {
                            let mid_v = 0.5 * (lo as f64 + hi as f64);
                            (
                                (lo as f64 * mult / def_max_hp) * acc,
                                (mid_v * mult / def_max_hp) * acc,
                                (cr as f64 * mult / def_max_hp) * acc,
                            )
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        if md.effect == MoveEffect::SelfDestruct {
                            if exp_d > best_boom { best_boom = exp_d; }
                        } else {
                            if type_is_physical(att_spec.move_type(md)) {
                                if exp_d > best_phys { best_phys = exp_d; }
                            } else if exp_d > best_spec { best_spec = exp_d; }
                            if md.priority > 0 && exp_d > best_prio { best_prio = exp_d; }
                            if exp_d > best1 {
                                best2 = best1; best1 = exp_d; best_min_roll = min_d; best_max_cr = cr_d; best_acc = acc;
                            } else if exp_d > best2 { best2 = exp_d; }
                        }
                    }
                    if !any_pp {
                        let (lo_d, mid_d, cr_d) = if dmg_lut_ok && phys_clean {
                            v10_lut.unwrap().struggle_pair[s][a][e]
                        } else {
                            let ps =
                                ps_opt.get_or_insert_with(|| make_pair_state(state, s, a, opp, e));
                            if let Some((lo, hi, cr)) =
                                exact_single_hit_bounds(ps, info, s, MOVE_STRUGGLE, false, None)
                            {
                                (
                                    lo as f64 / def_max_hp,
                                    0.5 * (lo as f64 + hi as f64) / def_max_hp,
                                    cr as f64 / def_max_hp,
                                )
                            } else {
                                (0.0, 0.0, 0.0)
                            }
                        };
                        best1 = mid_d;
                        best_phys = mid_d;
                        best_min_roll = lo_d;
                        best_max_cr = cr_d;
                    }
                }

                dmg_best[s][a][e] = best1;
                let has_half = shared.mon_has_half_heal[opp][e];
                let has_rest = shared.mon_has_rest[opp][e];
                let wr = if has_half { ((0.50 - best1) / 0.12).clamp(0.0, 1.0) } else { 0.0 };
                let ws = if has_rest { 0.75 * ((0.42 - best1) / 0.12).clamp(0.0, 1.0) } else { 0.0 };
                let wl = if shared.mon_has_lefties[opp][e] {
                    0.45 * ((0.24 - best1) * 10.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                wall_m[s][a][e] = wr.max(ws).max(wl);

                let sa = shared.eff_spe[s][a].max(1);
                let se = shared.eff_spe[opp][e].max(1);
                let sp_v = if sa > se { 1.0 } else if sa < se { 0.0 } else { 0.5 };
                let spe_log = if shared.spe_is_base[s][a] && shared.spe_is_base[opp][e] {
                    if let Some(vl) = v10_lut {
                        vl.spe_log_clean[s][a][e]
                    } else {
                        sym_spe_log(sa, se)
                    }
                } else {
                    sym_spe_log(sa, se)
                };

                let def_left_v = if shared.mon_has_lefties[opp][e] { 0.0625 } else { 0.0 };
                let role = if a == act_s && e == act_opp {
                    1.0f32
                } else if a == act_s || e == act_opp {
                    0.5f32
                } else {
                    0.0f32
                };
                let inv_hp = 1.0 / def_hp_f;
                let (r2h, r3h) = if def_left_v == 0.0 {
                    let b_over = best1 * inv_hp;
                    (
                        ((b_over - 0.42) * 5.0).clamp(0.0, 1.0) as f32,
                        ((b_over - 0.28) * 6.0).clamp(0.0, 1.0) as f32,
                    )
                } else {
                    (
                        (((best1 / (def_hp_f + def_left_v)) - 0.42) * 5.0).clamp(0.0, 1.0) as f32,
                        (((best1 / (def_hp_f + 2.0 * def_left_v)) - 0.28) * 6.0).clamp(0.0, 1.0)
                            as f32,
                    )
                };

                edge_f[s][a][e] = [
                    (best_phys.min(1.5) / 1.5) as f32,
                    (best_spec.min(1.5) / 1.5) as f32,
                    (best1.min(1.5) / 1.5) as f32,
                    (best2.min(1.5) / 1.5) as f32,
                    (best_min_roll.min(1.5) / 1.5) as f32,
                    (best_max_cr.min(1.5) / 1.5) as f32,
                    best_acc as f32,
                    (best_boom.min(1.5) / 1.5) as f32,
                    ((best1 * inv_hp).clamp(0.0, 2.0) * 0.5) as f32,
                    (((best_min_roll * inv_hp) - 0.85) * 4.0).clamp(0.0, 1.0) as f32,
                    r2h,
                    r3h,
                    ((best_prio * inv_hp).clamp(0.0, 1.5) / 1.5) as f32,
                    sp_v as f32,
                    spe_log,
                    wall_m[s][a][e] as f32,
                    0.5,
                    can_slp_par,
                    can_tox_seed,
                    role,
                ];
            }
        }
    }

    for a in 0..3 {
        if (rev_alive[0] & (1u8 << a)) == 0 {
            continue;
        }
        for e in 0..3 {
            if (rev_alive[1] & (1u8 << e)) == 0 || clean_mask[a][e] {
                continue;
            }
            let a_left = if shared.mon_has_lefties[0][a] { 0.0625 } else { 0.0 };
            let e_left = if shared.mon_has_lefties[1][e] { 0.0625 } else { 0.0 };
            let my_htk = (shared.mon_hp_f[1][e] / (dmg_best[0][a][e] - e_left).max(0.02)).min(12.0);
            let opp_htk = (shared.mon_hp_f[0][a] / (dmg_best[1][e][a] - a_left).max(0.02)).min(12.0);
            let sa = shared.eff_spe[0][a].max(1);
            let se = shared.eff_spe[1][e].max(1);
            let sp01 = if sa > se { 1.0 } else if sa < se { 0.0 } else { 0.5 };
            let margin = (opp_htk - my_htk)
                + 0.4 * (sp01 - (1.0 - sp01))
                + 2.0 * (wall_m[1][e][a] - wall_m[0][a][e]);
            let b01 = 1.0 / (1.0 + (-margin * 0.55).exp());
            edge_f[0][a][e][16] = b01 as f32;
            edge_f[1][e][a][16] = (1.0 - b01) as f32;
        }
    }
}

// =========================================================================
// ARMv8.2-A FP16 Hot Path (Batched GEMM + 3-tier `ex_emb` LUT + Zero Memset)
// =========================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn compute_ex_emb_fp16(
    state: &BattleState,
    info: &BattleStatic,
    s: usize,
    sl: usize,
    w: &V10Weights,
    base_lut: Option<&VnetWorldLut>,
    v10_lut: Option<&V10WorldLut>,
    out: *mut f32,
) {
    let mdyn = state.mons[s][sl];
    let spec = info.mon(s, sl);
    let act = state.active_idx(s);
    let is_act = sl == act;
    let enc_t = if is_act { state.encore_turns(s) } else { 0 };
    let enc_sl = state.encore_slot(s);
    let last_sl = if is_act { state.last_move_slot(s) } else { 4 };
    let item_src = state.item_src(s, sl);
    let own_src = (s * 3 + sl + 1) as u8;
    let item_unchanged = if spec.item == 0 {
        item_src == 0
    } else {
        item_src == own_src
    };
    let pp_full = if let Some(bl) = base_lut {
        u32::from_ne_bytes(mdyn.pp) == bl.move_max_pp_u32[s][sl]
    } else {
        (0..4).all(|mi| {
            let mid = spec.moves[mi];
            mid == MOVE_NONE || mdyn.pp[mi] == MOVE_TABLE[mid as usize].max_pp
        })
    };
    let clean_moves = pp_full && enc_t == 0 && last_sl >= 4;
    let not_slp = mdyn.status() != Status::Slp;
    let d_ex_pad = w.d_ex_pad;
    let d_mv = w.d_mv;
    let last_idx = w.ex_mon_in - 1;

    // Tier 1 & Tier 2: clean moves + not asleep + item unchanged (`0` FMAs if full HP, `1` FMA if damaged!)
    if let Some(vl) = v10_lut {
        if clean_moves && not_slp && item_unchanged {
            if mdyn.hp() == spec.max_hp() {
                std::ptr::copy_nonoverlapping(vl.ex_emb_clean[s][sl].as_ptr(), out, w.d_ex);
                return;
            }
            let raw_hp_n = (mdyn.hp() as f32) / 511.0;
            let mut acc_h = [MaybeUninit::<u16>::uninit(); V10_MAX_D_EX];
            let acc_p = acc_h.as_mut_ptr() as *mut u16;
            std::ptr::copy_nonoverlapping(vl.ex_pre_no_hp_h[s][sl].as_ptr(), acc_p, d_ex_pad);
            if raw_hp_n != 0.0 {
                fp16_accum_1(
                    acc_p,
                    w.ex_mon_h.as_ptr().add(last_idx * d_ex_pad),
                    raw_hp_n,
                    d_ex_pad / 8,
                );
            }
            fp16_vec_to_f32(acc_p, out, d_ex_pad / 8);
            let out_sl = std::slice::from_raw_parts_mut(out, d_ex_pad);
            layer_norm_inplace(out_sl, &w.ex_mon_ln_w, &w.ex_mon_ln_b, w.d_ex);
            silu_slice_inplace(out_sl, d_ex_pad);
            return;
        }
    }

    let sp = spec.species_data();
    let mut mv_cat = [0.0f32; 2 * V10_MAX_D_MV];
    let mut has_hp_mv = false;

    if clean_moves && v10_lut.is_some() {
        let vl = v10_lut.unwrap();
        std::ptr::copy_nonoverlapping(vl.mv_sum_full[s][sl].as_ptr(), mv_cat.as_mut_ptr(), d_mv);
        std::ptr::copy_nonoverlapping(
            vl.mv_max_full[s][sl].as_ptr(),
            mv_cat.as_mut_ptr().add(d_mv),
            d_mv,
        );
        has_hp_mv = vl.has_hp_mv_orig[s][sl];
    } else {
        let mut has_mv = false;
        let mut mmax = [-1e9f32; V10_MAX_D_MV];
        for mi in 0..4 {
            let mid = spec.moves[mi];
            if mid == MOVE_NONE {
                continue;
            }
            has_mv = true;
            let pp = mdyn.pp[mi];
            if mid == MOVE_HIDDENPOWER && pp > 0 {
                has_hp_mv = true;
            }
            let is_enc = is_act && enc_t > 0 && enc_sl == mi;
            let is_last = is_act && (last_sl as usize) == mi;
            let md = &MOVE_TABLE[mid as usize];

            if let Some(vl) = v10_lut {
                if pp == md.max_pp && !is_enc && !is_last {
                    let src = &vl.mv_h_full[s][sl][mi];
                    for d in 0..d_mv {
                        let v = src[d];
                        mv_cat[d] += v;
                        if v > mmax[d] {
                            mmax[d] = v;
                        }
                    }
                    continue;
                }
            }

            let eff_type = spec.move_type(md).min(17);
            let eff_pow = if md.effect == MoveEffect::HiddenPower {
                spec.hp_power as f32
            } else {
                md.power as f32
            };
            let is_dmg = md.category != 0;
            let mut mv_in = [0.0f32; V10_MV_IN];
            mv_in[0] = 1.0;
            mv_in[1] = if pp > 0 { 1.0 } else { 0.0 };
            mv_in[2] = (pp as f32 / md.max_pp.max(1) as f32).clamp(0.0, 1.0);
            mv_in[3] = (pp as f32 / 32.0).clamp(0.0, 1.5);
            mv_in[4] = if pp == 1 || pp == 2 { 1.0 } else { 0.0 };
            mv_in[5] = (eff_pow / 150.0).clamp(0.0, 2.0);
            mv_in[6] = base_acc_prob(md.acc_idx, (md.flags & MF_ALWAYS_HIT) != 0);
            mv_in[7] = if is_dmg && eff_type != TYPE_NONE && (sp.type1 == eff_type || sp.type2 == eff_type) {
                1.0
            } else {
                0.0
            };
            mv_in[8] = if is_dmg && type_is_physical(eff_type) { 1.0 } else { 0.0 };
            mv_in[9] = if is_dmg && !type_is_physical(eff_type) { 1.0 } else { 0.0 };
            mv_in[10] = if is_enc { 1.0 } else { 0.0 };
            mv_in[11] = if is_last { 1.0 } else { 0.0 };
            mv_in[12..18].copy_from_slice(&w.emb_type[eff_type as usize]);
            mv_in[18..26].copy_from_slice(&w.emb_eff[(md.effect as usize).min(V10_VOCAB_EFF - 1)]);
            mv_in[26..30].copy_from_slice(&w.emb_sec[(md.sec_kind as usize).min(V10_VOCAB_SEC - 1)]);

            let mut macc_h = [MaybeUninit::<u16>::uninit(); V10_MAX_D_MV];
            let macc_p = macc_h.as_mut_ptr() as *mut u16;
            std::ptr::copy_nonoverlapping(w.mv_proj_b_h.as_ptr(), macc_p, w.d_mv_pad);
            fp16_gemv_add::<false>(macc_p, &mv_in, w.mv_proj_h.as_ptr(), w.d_mv_pad);
            let mut acc = [0.0f32; V10_MAX_D_MV];
            fp16_vec_to_f32(macc_p, acc.as_mut_ptr(), w.d_mv_pad / 8);
            silu_slice_inplace(&mut acc, w.d_mv_pad);
            for d in 0..d_mv {
                let v = acc[d];
                mv_cat[d] += v;
                if v > mmax[d] {
                    mmax[d] = v;
                }
            }
        }
        if has_mv {
            std::ptr::copy_nonoverlapping(mmax.as_ptr(), mv_cat.as_mut_ptr().add(d_mv), d_mv);
        }
    }

    let mut acc_h = [MaybeUninit::<u16>::uninit(); V10_MAX_D_EX];
    let acc_p = acc_h.as_mut_ptr() as *mut u16;

    // Tier 3 (90% of active/dirty mons!): skips ALL 46 meta cols via `ex_pre_meta_clean_h`!
    if let Some(vl) = v10_lut {
        if not_slp && item_unchanged && has_hp_mv == vl.has_hp_mv_orig[s][sl] {
            std::ptr::copy_nonoverlapping(vl.ex_pre_meta_clean_h[s][sl].as_ptr(), acc_p, d_ex_pad);
        } else {
            // Tier 4: skips 31 static meta cols via `ex_pre_static_h`, only runs 15 dynamic meta cols!
            std::ptr::copy_nonoverlapping(vl.ex_pre_static_h[s][sl].as_ptr(), acc_p, d_ex_pad);
            let item_src_rel: usize = if item_src == 0 {
                0
            } else if item_src == own_src {
                1
            } else {
                let src_side = ((item_src - 1) / 3) as usize;
                if src_side == s { 2 } else { 3 }
            };
            let slp_t = if !not_slp { mdyn.sleep_turns().min(7) } else { 0 };
            let mut ex_dm = [0.0f32; 15];
            ex_dm[0] = (slp_t as f32) / 6.0;
            ex_dm[1] = if !not_slp && slp_t == 1 { 1.0 } else { 0.0 };
            ex_dm[2] = if has_hp_mv { 1.0 } else { 0.0 };
            ex_dm[3] = if item_src_rel == 3 { 1.0 } else { 0.0 };
            ex_dm[4] = if !is_act && !not_slp { 1.0 } else { 0.0 };
            ex_dm[5..11].copy_from_slice(&w.emb_slp[slp_t as usize]);
            ex_dm[11 + item_src_rel] = 1.0;
            fp16_gemv_add::<true>(
                acc_p,
                &ex_dm,
                w.ex_mon_h.as_ptr().add(31 * d_ex_pad),
                d_ex_pad,
            );
        }
    } else {
        std::ptr::copy_nonoverlapping(w.ex_mon_b_h.as_ptr(), acc_p, d_ex_pad);
        let mut ex_st = [0.0f32; 31];
        if (sp.type1 as usize) < 17 { ex_st[sp.type1 as usize] = 1.0; }
        if (sp.type2 as usize) < 17 { ex_st[sp.type2 as usize] = 1.0; }
        let t1 = (sp.type1 as usize).min(17);
        let t2 = (sp.type2 as usize).min(17);
        for k in 0..6 {
            ex_st[17 + k] = w.emb_type[t1][k] + w.emb_type[t2][k];
        }
        ex_st[23] = (spec.hp_power as f32) / 70.0;
        ex_st[24] = (spec.max_hp() as f32) / 511.0;
        ex_st[25..31].copy_from_slice(&w.emb_type[(spec.hp_type() as usize).min(17)]);
        fp16_gemv_add::<true>(acc_p, &ex_st, w.ex_mon_h.as_ptr(), d_ex_pad);

        let item_src_rel: usize = if item_src == 0 {
            0
        } else if item_src == own_src {
            1
        } else {
            let src_side = ((item_src - 1) / 3) as usize;
            if src_side == s { 2 } else { 3 }
        };
        let slp_t = if !not_slp { mdyn.sleep_turns().min(7) } else { 0 };
        let mut ex_dm = [0.0f32; 15];
        ex_dm[0] = (slp_t as f32) / 6.0;
        ex_dm[1] = if !not_slp && slp_t == 1 { 1.0 } else { 0.0 };
        ex_dm[2] = if has_hp_mv { 1.0 } else { 0.0 };
        ex_dm[3] = if item_src_rel == 3 { 1.0 } else { 0.0 };
        ex_dm[4] = if !is_act && !not_slp { 1.0 } else { 0.0 };
        ex_dm[5..11].copy_from_slice(&w.emb_slp[slp_t as usize]);
        ex_dm[11 + item_src_rel] = 1.0;
        fp16_gemv_add::<true>(acc_p, &ex_dm, w.ex_mon_h.as_ptr().add(31 * d_ex_pad), d_ex_pad);
    }

    fp16_gemv_add::<false>(
        acc_p,
        &mv_cat[..2 * d_mv],
        w.ex_mon_h.as_ptr().add(46 * d_ex_pad),
        d_ex_pad,
    );
    let raw_hp_n = (mdyn.hp() as f32) / 511.0;
    if raw_hp_n != 0.0 {
        fp16_accum_1(
            acc_p,
            w.ex_mon_h.as_ptr().add(last_idx * d_ex_pad),
            raw_hp_n,
            d_ex_pad / 8,
        );
    }
    fp16_vec_to_f32(acc_p, out, d_ex_pad / 8);
    let out_sl = std::slice::from_raw_parts_mut(out, d_ex_pad);
    layer_norm_inplace(out_sl, &w.ex_mon_ln_w, &w.ex_mon_ln_b, w.d_ex);
    silu_slice_inplace(out_sl, d_ex_pad);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn compute_pair_edge_ue_fp16(
    state: &BattleState,
    info: &BattleStatic,
    rev_alive: [u8; 2],
    w: &V10Weights,
    shared: &VnetExtractShared,
    v10_lut: Option<&V10WorldLut>,
    edge_f: &mut [[[[f32; V10_EDGE_FEATS]; 3]; 3]; 2],
    ue_out: &mut [[[[f32; V10_MAX_D_EDGE]; 3]; 3]; 2],
) {
    let mut clean_mask = [[false; 3]; 3];
    prepare_dirty_pair_edges(state, info, rev_alive, shared, v10_lut, edge_f, &mut clean_mask);
    let act_idx = [state.active_idx(0), state.active_idx(1)];
    let d_edge_pad = w.d_edge_pad;
    let nv = d_edge_pad / 8;

    let mut dirty_dirs = [(0usize, 0usize, 0usize); 18];
    let mut n_dirty = 0usize;

    for a in 0..3 {
        if (rev_alive[0] & (1u8 << a)) == 0 {
            continue;
        }
        for e in 0..3 {
            if (rev_alive[1] & (1u8 << e)) == 0 {
                continue;
            }
            if clean_mask[a][e] {
                let vl = v10_lut.unwrap();
                let role = if a == act_idx[0] && e == act_idx[1] {
                    1.0f32
                } else if a == act_idx[0] || e == act_idx[1] {
                    0.5f32
                } else {
                    0.0f32
                };
                if role == 0.0 {
                    std::ptr::copy_nonoverlapping(
                        vl.edge_ue_clean_f[0][a][e].as_ptr(),
                        ue_out[0][a][e].as_mut_ptr(),
                        d_edge_pad,
                    );
                    std::ptr::copy_nonoverlapping(
                        vl.edge_ue_clean_f[1][e][a].as_ptr(),
                        ue_out[1][e][a].as_mut_ptr(),
                        d_edge_pad,
                    );
                } else {
                    for &(s, i, j) in &[(0usize, a, e), (1usize, e, a)] {
                        let mut acc_h = [MaybeUninit::<u16>::uninit(); V10_MAX_D_EDGE];
                        let acc_p = acc_h.as_mut_ptr() as *mut u16;
                        std::ptr::copy_nonoverlapping(
                            vl.edge_ue_clean_h[s][i][j].as_ptr(),
                            acc_p,
                            d_edge_pad,
                        );
                        fp16_accum_1(
                            acc_p,
                            w.edge_e_h.as_ptr().add(19 * d_edge_pad),
                            role,
                            nv,
                        );
                        fp16_vec_to_f32(acc_p, ue_out[s][i][j].as_mut_ptr(), nv);
                    }
                }
            } else {
                dirty_dirs[n_dirty] = (0, a, e);
                dirty_dirs[n_dirty + 1] = (1, e, a);
                n_dirty += 2;
            }
        }
    }

    // Batch ALL dirty pair directions (up to 18) in chunks of 6 using `edge_e_19_tiled`!
    let mut off = 0usize;
    let init_b = [w.edge_e_b_h.as_ptr(); 6];
    let mut acc_buf = [[MaybeUninit::<u16>::uninit(); V10_MAX_D_EDGE]; 6];
    while off < n_dirty {
        let cnt = (n_dirty - off).min(6);
        let mut x_rows = [std::ptr::null::<f32>(); 6];
        let mut out_h_rows = [std::ptr::null_mut::<u16>(); 6];
        for r in 0..cnt {
            let (s, i, j) = dirty_dirs[off + r];
            x_rows[r] = edge_f[s][i][j].as_ptr();
            out_h_rows[r] = acc_buf[r].as_mut_ptr() as *mut u16;
        }
        fp16_gemm_tiled_batch_to_h(&w.edge_e_19_tiled, &x_rows, &init_b, &out_h_rows, cnt);
        let role_w = w.edge_e_h.as_ptr().add(19 * d_edge_pad);
        for r in 0..cnt {
            let (s, i, j) = dirty_dirs[off + r];
            let acc_p = out_h_rows[r];
            let role = edge_f[s][i][j][19];
            if role != 0.0 {
                fp16_accum_1(acc_p, role_w, role, nv);
            }
            fp16_vec_to_f32(acc_p, ue_out[s][i][j].as_mut_ptr(), nv);
        }
        off += cnt;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn eval_v10_inner_fp16(
    state: &BattleState,
    info: &BattleStatic,
    sc: &mut V10Scratch,
    shared: &VnetExtractShared,
    w: &V10Weights,
    lut: Option<&VnetWorldLut>,
    v10_lut: Option<&V10WorldLut>,
) -> f64 {
    use core::arch::aarch64::*;

    let d_mon = w.d_mon;
    let d_edge = w.d_edge;
    let d_ally = w.d_ally;
    let d_mon_pad = w.d_mon_pad;
    let d_edge_pad = w.d_edge_pad;
    let d_ally_pad = w.d_ally_pad;
    let proj_pad = w.proj_pad;
    let o_ud = d_edge_pad;
    let o_aa = 2 * d_edge_pad;
    let o_ab = 2 * d_edge_pad + d_ally_pad;

    let rev_alive = [
        sc.f.alive_mask[0] & sc.f.rev_mask[0],
        sc.f.alive_mask[1] & sc.f.rev_mask[1],
    ];

    // 1. Batched `mon_enc` (split `mon_dyn` + dirty-only `mon_ex` via `ex_clean_mon_contrib_f`!) + Batched fused `proj`
    let mut rev_list = [(0usize, 0usize); 6];
    let mut rev_clean_ex = [false; 6];
    let mut n_rev = 0usize;
    let mut dirty_ex_list = [(0usize, 0usize); 6];
    let mut n_dirty_ex = 0usize;
    let mut dyn_x_rows = [std::ptr::null::<f32>(); 6];
    let mut enc_init_rows = [std::ptr::null::<u16>(); 6];
    let mut enc_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let mut ex_x_rows = [std::ptr::null::<f32>(); 6];
    let mut ex_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let mut proj_x_rows = [std::ptr::null::<f32>(); 6];
    let mut proj_init_rows = [std::ptr::null::<u16>(); 6];
    let mut proj_out_rows = [std::ptr::null_mut::<f32>(); 6];

    let dyn_idx: &[usize] = if w.self_only_mon {
        &MON_DYN_SELF_IDX
    } else {
        &MON_DYN_IDX
    };

    for s in 0..2 {
        let act = sc.f.active_idx[s] as usize;
        let has_sp = state.has_spikes(s);
        for sl in 0..3 {
            if (sc.f.alive_mask[s] & (1u8 << sl)) == 0 {
                continue;
            }
            if (sc.f.rev_mask[s] & (1u8 << sl)) == 0 {
                std::ptr::copy_nonoverlapping(w.u_emb.as_ptr(), sc.enc0[s][sl].as_mut_ptr(), d_mon);
                let src_p = if sl == act {
                    w.u_proj_act.as_ptr()
                } else {
                    w.u_proj_bench.as_ptr()
                };
                std::ptr::copy_nonoverlapping(src_p, sc.proj[s][sl].as_mut_ptr(), proj_pad);
                continue;
            }
            if w.self_only_mon {
                if let Some(vl) = v10_lut {
                    if mon_is_clean_v105(state, info, s, sl, act, shared, Some(vl)) {
                        let sp_idx = usize::from(sl != act && has_sp);
                        std::ptr::copy_nonoverlapping(
                            vl.enc0_clean[s][sl][sp_idx].as_ptr(),
                            sc.enc0[s][sl].as_mut_ptr(),
                            d_mon,
                        );
                        let src_p = if sl == act {
                            vl.proj_clean_act[s][sl].as_ptr()
                        } else {
                            vl.proj_clean_bench[s][sl][sp_idx].as_ptr()
                        };
                        std::ptr::copy_nonoverlapping(src_p, sc.proj[s][sl].as_mut_ptr(), proj_pad);
                        continue;
                    }
                    if sl != act {
                        if let Some(rc) = vl.root_bench_cache.as_deref() {
                            if rc.valid[s][sl]
                                && state.mons[s][sl] == rc.mdyn[s][sl]
                                && state.item_src(s, sl) == rc.item_src[s][sl]
                                && (has_sp == rc.spikes[s] || !rc.grounded[s][sl])
                            {
                                std::ptr::copy_nonoverlapping(
                                    rc.enc0[s][sl].as_ptr(),
                                    sc.enc0[s][sl].as_mut_ptr(),
                                    d_mon,
                                );
                                std::ptr::copy_nonoverlapping(
                                    rc.proj_bench[s][sl].as_ptr(),
                                    sc.proj[s][sl].as_mut_ptr(),
                                    proj_pad,
                                );
                                continue;
                            }
                        }
                    }
                }
            }
            let r = n_rev;
            rev_list[r] = (s, sl);
            n_rev += 1;

            let is_clean_ex = mon_is_clean_ex(state, info, s, sl, act, shared, v10_lut);
            rev_clean_ex[r] = is_clean_ex;
            if !is_clean_ex {
                let d = n_dirty_ex;
                dirty_ex_list[d] = (s, sl);
                compute_ex_emb_fp16(state, info, s, sl, w, lut, v10_lut, sc.ex_buf[d].as_mut_ptr());
                ex_x_rows[d] = sc.ex_buf[d].as_ptr();
                ex_out_rows[d] = sc.ex_out[d].as_mut_ptr();
                n_dirty_ex += 1;
            }

            let dx_ptr = sc.dyn_x[r].as_mut_ptr();
            let xm = &sc.f.mon[s][sl];
            for (i, &k) in dyn_idx.iter().enumerate() {
                *dx_ptr.add(i) = xm[k];
            }

            let init_p = sc.mon_init_h[r].as_mut_ptr();
            if let Some(vl) = v10_lut.filter(|_| shared.static_valid[s][sl]) {
                std::ptr::copy_nonoverlapping(
                    vl.mon_v9_static_h[s][sl].as_ptr(),
                    init_p,
                    d_mon_pad,
                );
            } else {
                std::ptr::copy_nonoverlapping(w.mon_enc_b_h.as_ptr(), init_p, d_mon_pad);
                let mut st_x = [0.0f32; MON_STATIC_IDX.len()];
                for (i, &k) in MON_STATIC_IDX.iter().enumerate() {
                    st_x[i] = xm[k];
                }
                fp16_gemv_add::<true>(init_p, &st_x, w.mon_v9_reord_h.as_ptr(), d_mon_pad);
            }
            if state.mons[s][sl].status() != Status::None {
                let mut status_x = [0.0f32; 6];
                for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                    status_x[i] = xm[k];
                }
                fp16_gemv_add::<true>(
                    init_p,
                    &status_x,
                    w.mon_v9_reord_h.as_ptr().add(MON_STATIC_IDX.len() * d_mon_pad),
                    d_mon_pad,
                );
            }

            dyn_x_rows[r] = dx_ptr;
            enc_init_rows[r] = init_p;
            enc_out_rows[r] = sc.enc0[s][sl].as_mut_ptr();
            proj_x_rows[r] = sc.enc0[s][sl].as_ptr();
            proj_init_rows[r] = if sl == act {
                w.proj_b_act_h.as_ptr()
            } else {
                w.proj_b_bench_h.as_ptr()
            };
            proj_out_rows[r] = sc.proj[s][sl].as_mut_ptr();
        }
    }

    if n_rev > 0 {
        fp16_gemm_tiled_batch(
            &w.mon_dyn_tiled,
            &dyn_x_rows,
            &enc_init_rows,
            &enc_out_rows,
            n_rev,
        );
        if n_dirty_ex > 0 {
            let zero_h = [0u16; V10_MAX_D_MON];
            let zero_init = [zero_h.as_ptr(); 6];
            fp16_gemm_tiled_batch(
                &w.mon_ex_tiled,
                &ex_x_rows,
                &zero_init,
                &ex_out_rows,
                n_dirty_ex,
            );
            for d in 0..n_dirty_ex {
                let (s, sl) = dirty_ex_list[d];
                let dst = sc.enc0[s][sl].as_mut_ptr();
                let src = sc.ex_out[d].as_ptr();
                let mut c = 0usize;
                while c < d_mon_pad {
                    vst1q_f32(dst.add(c), vaddq_f32(vld1q_f32(dst.add(c)), vld1q_f32(src.add(c))));
                    c += 4;
                }
            }
        }
        if let Some(vl) = v10_lut {
            for r in 0..n_rev {
                if rev_clean_ex[r] {
                    let (s, sl) = rev_list[r];
                    let dst = sc.enc0[s][sl].as_mut_ptr();
                    let src = vl.ex_clean_mon_contrib_f[s][sl].as_ptr();
                    let mut c = 0usize;
                    while c < d_mon_pad {
                        vst1q_f32(dst.add(c), vaddq_f32(vld1q_f32(dst.add(c)), vld1q_f32(src.add(c))));
                        c += 4;
                    }
                }
            }
        }
        for r in 0..n_rev {
            let (s, sl) = rev_list[r];
            silu_slice_inplace(&mut sc.enc0[s][sl], d_mon_pad);
        }
        fp16_gemm_tiled_batch(
            &w.proj_tiled,
            &proj_x_rows,
            &proj_init_rows,
            &proj_out_rows,
            n_rev,
        );
    }

    // 2. Pairwise 3x3 edge embeddings `ue` (batched `edge_e_19_tiled`!)
    compute_pair_edge_ue_fp16(
        state,
        info,
        rev_alive,
        w,
        shared,
        v10_lut,
        &mut sc.edge_f,
        &mut sc.ue,
    );

    // 3. Build `fuse_in` for all alive mons (`<= 6`), run ONE batched `mon_fuse_tiled` GEMM, then LN + side pool!
    let o1 = d_mon;
    let o2 = o1 + d_edge;
    let o3 = o2 + d_edge;
    let o4 = o3 + d_ally;

    let mut alive_list = [(0usize, 0usize); 6];
    let mut n_alive = 0usize;
    let mut fuse_x_rows = [std::ptr::null::<f32>(); 6];
    let mut fuse_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let fuse_init_rows = [w.mon_fuse_b_h.as_ptr(); 6];

    for s in 0..2 {
        let opp = s ^ 1;
        let opp_rev_cnt = rev_alive[opp].count_ones().max(1) as f32;
        let inv_opp_cnt = 1.0 / opp_rev_cnt;
        let v_inv_opp = vdupq_n_f32(inv_opp_cnt);

        let opp_act = sc.f.active_idx[opp] as usize;
        let mut opp_order = [0usize; 3];
        let mut n_ord = 0usize;
        if (rev_alive[opp] & (1u8 << opp_act)) != 0 {
            opp_order[n_ord] = opp_act;
            n_ord += 1;
        }
        for sl in 0..3 {
            if sl != opp_act && (rev_alive[opp] & (1u8 << sl)) != 0 {
                opp_order[n_ord] = sl;
                n_ord += 1;
            }
        }

        for a in 0..3 {
            if (sc.f.alive_mask[s] & (1u8 << a)) == 0 {
                continue;
            }
            let r = n_alive;
            alive_list[r] = (s, a);
            n_alive += 1;

            let fp = sc.fuse_in[r].as_mut_ptr();
            std::ptr::copy_nonoverlapping(sc.enc0[s][a].as_ptr(), fp, d_mon);

            if (rev_alive[s] & (1u8 << a)) != 0 && n_ord > 0 {
                let p_ua = sc.proj[s][a].as_ptr();
                let p_em = fp.add(o1);
                let p_ex = fp.add(o2);
                if (d_edge & 3) == 0 {
                    match n_ord {
                        1 => {
                            let e0 = opp_order[0];
                            let p_ud0 = sc.proj[opp][e0].as_ptr().add(o_ud);
                            let p_ue0 = sc.ue[s][a][e0].as_ptr();
                            let mut d = 0usize;
                            while d < d_edge {
                                let v0 = silu_f32x4(vaddq_f32(
                                    vaddq_f32(vld1q_f32(p_ua.add(d)), vld1q_f32(p_ud0.add(d))),
                                    vld1q_f32(p_ue0.add(d)),
                                ));
                                vst1q_f32(p_em.add(d), vmulq_f32(v0, v_inv_opp));
                                vst1q_f32(p_ex.add(d), v0);
                                d += 4;
                            }
                        }
                        2 => {
                            let e0 = opp_order[0];
                            let e1 = opp_order[1];
                            let p_ud0 = sc.proj[opp][e0].as_ptr().add(o_ud);
                            let p_ue0 = sc.ue[s][a][e0].as_ptr();
                            let p_ud1 = sc.proj[opp][e1].as_ptr().add(o_ud);
                            let p_ue1 = sc.ue[s][a][e1].as_ptr();
                            let mut d = 0usize;
                            while d < d_edge {
                                let ua_v = vld1q_f32(p_ua.add(d));
                                let v0 = silu_f32x4(vaddq_f32(
                                    vaddq_f32(ua_v, vld1q_f32(p_ud0.add(d))),
                                    vld1q_f32(p_ue0.add(d)),
                                ));
                                let v1 = silu_f32x4(vaddq_f32(
                                    vaddq_f32(ua_v, vld1q_f32(p_ud1.add(d))),
                                    vld1q_f32(p_ue1.add(d)),
                                ));
                                vst1q_f32(p_em.add(d), vmulq_f32(vaddq_f32(v0, v1), v_inv_opp));
                                vst1q_f32(p_ex.add(d), vmaxq_f32(v0, v1));
                                d += 4;
                            }
                        }
                        _ => {
                            let e0 = opp_order[0];
                            let e1 = opp_order[1];
                            let e2 = opp_order[2];
                            let p_ud0 = sc.proj[opp][e0].as_ptr().add(o_ud);
                            let p_ue0 = sc.ue[s][a][e0].as_ptr();
                            let p_ud1 = sc.proj[opp][e1].as_ptr().add(o_ud);
                            let p_ue1 = sc.ue[s][a][e1].as_ptr();
                            let p_ud2 = sc.proj[opp][e2].as_ptr().add(o_ud);
                            let p_ue2 = sc.ue[s][a][e2].as_ptr();
                            let mut d = 0usize;
                            while d < d_edge {
                                let ua_v = vld1q_f32(p_ua.add(d));
                                let va = silu_f32x4(vaddq_f32(
                                    vaddq_f32(ua_v, vld1q_f32(p_ud0.add(d))),
                                    vld1q_f32(p_ue0.add(d)),
                                ));
                                let vb0 = silu_f32x4(vaddq_f32(
                                    vaddq_f32(ua_v, vld1q_f32(p_ud1.add(d))),
                                    vld1q_f32(p_ue1.add(d)),
                                ));
                                let vb1 = silu_f32x4(vaddq_f32(
                                    vaddq_f32(ua_v, vld1q_f32(p_ud2.add(d))),
                                    vld1q_f32(p_ue2.add(d)),
                                ));
                                let sum = vaddq_f32(vaddq_f32(vb0, vb1), va);
                                let mx = vmaxq_f32(va, vmaxq_f32(vb0, vb1));
                                vst1q_f32(p_em.add(d), vmulq_f32(sum, v_inv_opp));
                                vst1q_f32(p_ex.add(d), mx);
                                d += 4;
                            }
                        }
                    }
                } else {
                    let mut e_vecs = [[0.0f32; V10_MAX_D_EDGE]; 3];
                    for oi in 0..n_ord {
                        let e = opp_order[oi];
                        for d in 0..d_edge {
                            e_vecs[oi][d] =
                                sc.proj[s][a][d] + sc.proj[opp][e][o_ud + d] + sc.ue[s][a][e][d];
                        }
                        silu_slice_inplace(&mut e_vecs[oi], d_edge_pad);
                    }
                    if n_ord == 1 {
                        for d in 0..d_edge {
                            *p_em.add(d) = e_vecs[0][d] * inv_opp_cnt;
                            *p_ex.add(d) = e_vecs[0][d];
                        }
                    } else if n_ord == 2 {
                        for d in 0..d_edge {
                            *p_em.add(d) = (e_vecs[0][d] + e_vecs[1][d]) * inv_opp_cnt;
                            *p_ex.add(d) = e_vecs[0][d].max(e_vecs[1][d]);
                        }
                    } else {
                        for d in 0..d_edge {
                            *p_em.add(d) =
                                ((e_vecs[1][d] + e_vecs[2][d]) + e_vecs[0][d]) * inv_opp_cnt;
                            *p_ex.add(d) = e_vecs[0][d].max(e_vecs[1][d].max(e_vecs[2][d]));
                        }
                    }
                }
            } else {
                std::ptr::write_bytes(fp.add(o1), 0, 2 * d_edge);
            }

            let mut ally_sl = [0usize; 2];
            let mut n_a = 0usize;
            for b in 0..3 {
                if b != a && (sc.f.alive_mask[s] & (1u8 << b)) != 0 {
                    ally_sl[n_a] = b;
                    n_a += 1;
                }
            }
            if n_a > 0 {
                let p_aa = sc.proj[s][a].as_ptr().add(o_aa);
                let p_as = fp.add(o3);
                let p_ax = fp.add(o4);
                if (d_ally & 3) == 0 {
                    if n_a == 1 {
                        let p_ab0 = sc.proj[s][ally_sl[0]].as_ptr().add(o_ab);
                        let mut d = 0usize;
                        while d < d_ally {
                            let v0 = silu_f32x4(vaddq_f32(
                                vld1q_f32(p_aa.add(d)),
                                vld1q_f32(p_ab0.add(d)),
                            ));
                            vst1q_f32(p_as.add(d), v0);
                            vst1q_f32(p_ax.add(d), v0);
                            d += 4;
                        }
                    } else {
                        let p_ab0 = sc.proj[s][ally_sl[0]].as_ptr().add(o_ab);
                        let p_ab1 = sc.proj[s][ally_sl[1]].as_ptr().add(o_ab);
                        let mut d = 0usize;
                        while d < d_ally {
                            let aa_v = vld1q_f32(p_aa.add(d));
                            let v0 = silu_f32x4(vaddq_f32(aa_v, vld1q_f32(p_ab0.add(d))));
                            let v1 = silu_f32x4(vaddq_f32(aa_v, vld1q_f32(p_ab1.add(d))));
                            vst1q_f32(p_as.add(d), vaddq_f32(v0, v1));
                            vst1q_f32(p_ax.add(d), vmaxq_f32(v0, v1));
                            d += 4;
                        }
                    }
                } else {
                    let mut a_vecs = [[0.0f32; V10_MAX_D_ALLY]; 2];
                    for ai in 0..n_a {
                        let b = ally_sl[ai];
                        for d in 0..d_ally {
                            a_vecs[ai][d] = sc.proj[s][a][o_aa + d] + sc.proj[s][b][o_ab + d];
                        }
                        silu_slice_inplace(&mut a_vecs[ai], d_ally_pad);
                    }
                    if n_a == 1 {
                        std::ptr::copy_nonoverlapping(a_vecs[0].as_ptr(), p_as, d_ally);
                        std::ptr::copy_nonoverlapping(a_vecs[0].as_ptr(), p_ax, d_ally);
                    } else {
                        for d in 0..d_ally {
                            *p_as.add(d) = a_vecs[0][d] + a_vecs[1][d];
                            *p_ax.add(d) = a_vecs[0][d].max(a_vecs[1][d]);
                        }
                    }
                }
            } else {
                std::ptr::write_bytes(fp.add(o3), 0, 2 * d_ally);
            }

            fuse_x_rows[r] = fp;
            fuse_out_rows[r] = sc.delta[r].as_mut_ptr();
        }
    }

    if n_alive > 0 {
        fp16_gemm_tiled_batch(
            &w.mon_fuse_tiled,
            &fuse_x_rows,
            &fuse_init_rows,
            &fuse_out_rows,
            n_alive,
        );
    }

    let mut act_alive = [false; 2];
    let mut n_b_side = [0usize; 2];
    let mut b_enc = [[[0.0f32; V10_MAX_D_MON]; 2]; 2];

    for r in 0..n_alive {
        let (s, a) = alive_list[r];
        let act = sc.f.active_idx[s] as usize;
        silu_slice_inplace(&mut sc.delta[r], d_mon_pad);
        let p_e0 = sc.enc0[s][a].as_ptr();
        let p_dl = sc.delta[r].as_ptr();
        if a == act {
            act_alive[s] = true;
            let dst = &mut sc.side_x[s][0..d_mon];
            let pd = dst.as_mut_ptr();
            let mut d = 0usize;
            while d + 4 <= d_mon {
                vst1q_f32(pd.add(d), vaddq_f32(vld1q_f32(p_e0.add(d)), vld1q_f32(p_dl.add(d))));
                d += 4;
            }
            while d < d_mon {
                dst[d] = sc.enc0[s][a][d] + sc.delta[r][d];
                d += 1;
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
        } else {
            let nb = n_b_side[s];
            let dst = &mut b_enc[s][nb][0..d_mon];
            let pd = dst.as_mut_ptr();
            let mut d = 0usize;
            while d + 4 <= d_mon {
                vst1q_f32(pd.add(d), vaddq_f32(vld1q_f32(p_e0.add(d)), vld1q_f32(p_dl.add(d))));
                d += 4;
            }
            while d < d_mon {
                dst[d] = sc.enc0[s][a][d] + sc.delta[r][d];
                d += 1;
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
            n_b_side[s] = nb + 1;
        }
    }

    for s in 0..2 {
        let dst = &mut sc.side_x[s];
        if !act_alive[s] {
            std::ptr::write_bytes(dst.as_mut_ptr(), 0, d_mon);
        }
        let n_b = n_b_side[s];
        if n_b == 0 {
            std::ptr::write_bytes(dst.as_mut_ptr().add(d_mon), 0, 2 * d_mon);
        } else if n_b == 1 {
            std::ptr::copy_nonoverlapping(b_enc[s][0].as_ptr(), dst.as_mut_ptr().add(d_mon), d_mon);
            std::ptr::copy_nonoverlapping(
                b_enc[s][0].as_ptr(),
                dst.as_mut_ptr().add(2 * d_mon),
                d_mon,
            );
        } else {
            let p0 = b_enc[s][0].as_ptr();
            let p1 = b_enc[s][1].as_ptr();
            let ps = dst.as_mut_ptr().add(d_mon);
            let pm = dst.as_mut_ptr().add(2 * d_mon);
            let mut d = 0usize;
            while d + 4 <= d_mon {
                let v0 = vld1q_f32(p0.add(d));
                let v1 = vld1q_f32(p1.add(d));
                vst1q_f32(ps.add(d), vaddq_f32(v0, v1));
                vst1q_f32(pm.add(d), vmaxq_f32(v0, v1));
                d += 4;
            }
            while d < d_mon {
                dst[d_mon + d] = b_enc[s][0][d] + b_enc[s][1][d];
                dst[2 * d_mon + d] = b_enc[s][0][d].max(b_enc[s][1][d]);
                d += 1;
            }
        }
        std::ptr::copy_nonoverlapping(
            sc.f.field[s].as_ptr(),
            dst.as_mut_ptr().add(3 * d_mon),
            w.fld_f,
        );
    }

    // 4. Exact 0-ULP Siamese trunk (`w1_plus / w1_minus` + bench1/0 + sparse field scan!)
    let side_dim = w.side_dim;
    let h1 = w.h1;
    let h2 = w.h2;
    let h1_pad = w.h1_pad;
    let h2_pad = w.h2_pad;
    let max_nb = n_b_side[0].max(n_b_side[1]);

    let mut lin_acc = 0.0f64;
    let mon_end = 3 * d_mon;
    for k in 0..mon_end {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        let d = s0 - s1;
        sc.xs[k] = s0 + s1;
        sc.xd[k] = d;
        lin_acc += (w.w_lin[k] as f64) * (d as f64);
    }

    let dense_end = if max_nb >= 2 { mon_end } else { d_mon };
    let mut ah = [MaybeUninit::<u16>::uninit(); V10_MAX_H1];
    let mut dh = [0u16; V10_MAX_H1];
    let ah_p = ah.as_mut_ptr() as *mut u16;
    let dh_p = dh.as_mut_ptr();
    std::ptr::copy_nonoverlapping(w.b1_h.as_ptr(), ah_p, h1_pad);
    fp16_gemv_add::<false>(ah_p, &sc.xs[..dense_end], w.w1_plus_h.as_ptr(), h1_pad);
    fp16_gemv_add::<false>(dh_p, &sc.xd[..dense_end], w.w1_minus_h.as_ptr(), h1_pad);
    if max_nb == 1 {
        fp16_gemv_add::<false>(ah_p, &sc.xs[d_mon..2 * d_mon], w.w1_plus_b1_h.as_ptr(), h1_pad);
        fp16_gemv_add::<false>(dh_p, &sc.xd[d_mon..2 * d_mon], w.w1_minus_b1_h.as_ptr(), h1_pad);
    }

    // Sparse field scan (`69` features, ~55 are 0.0 on BOTH sides -> skip both in one check!)
    let nv_h1 = h1_pad / 8;
    let wp_base = w.w1_plus_h.as_ptr();
    let wm_base = w.w1_minus_h.as_ptr();
    for k in mon_end..side_dim {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        if (s0.to_bits() | s1.to_bits()) == 0 {
            continue;
        }
        let sum = s0 + s1;
        let diff = s0 - s1;
        lin_acc += (w.w_lin[k] as f64) * (diff as f64);
        if sum != 0.0 {
            fp16_accum_1(ah_p, wp_base.add(k * h1_pad), sum, nv_h1);
        }
        if diff != 0.0 {
            fp16_accum_1(dh_p, wm_base.add(k * h1_pad), diff, nv_h1);
        }
    }

    let mut a_acc = [0.0f32; V10_MAX_H1];
    let mut d_acc = [0.0f32; V10_MAX_H1];
    fp16_vec_to_f32(ah_p, a_acc.as_mut_ptr(), nv_h1);
    fp16_vec_to_f32(dh_p, d_acc.as_mut_ptr(), nv_h1);

    let mut h01 = [0.0f32; V10_MAX_H1];
    let mut h10 = [0.0f32; V10_MAX_H1];
    let mut r = 0usize;
    while r < h1_pad {
        let va = vld1q_f32(a_acc.as_ptr().add(r));
        let vd = vld1q_f32(d_acc.as_ptr().add(r));
        vst1q_f32(h01.as_mut_ptr().add(r), silu_f32x4(vaddq_f32(va, vd)));
        vst1q_f32(h10.as_mut_ptr().add(r), silu_f32x4(vsubq_f32(va, vd)));
        r += 4;
    }

    let mut a0 = [MaybeUninit::<u16>::uninit(); V10_MAX_H2];
    let mut a1 = [MaybeUninit::<u16>::uninit(); V10_MAX_H2];
    let a0_p = a0.as_mut_ptr() as *mut u16;
    let a1_p = a1.as_mut_ptr() as *mut u16;
    std::ptr::copy_nonoverlapping(w.b2_h.as_ptr(), a0_p, h2_pad);
    std::ptr::copy_nonoverlapping(w.b2_h.as_ptr(), a1_p, h2_pad);
    fp16_gemv_pair_add(a0_p, a1_p, &h01[..h1], &h10[..h1], w.w2_h.as_ptr(), h2_pad);
    let mut u01 = [0.0f32; V10_MAX_H2];
    let mut u10 = [0.0f32; V10_MAX_H2];
    fp16_vec_to_f32(a0_p, u01.as_mut_ptr(), h2_pad / 8);
    fp16_vec_to_f32(a1_p, u10.as_mut_ptr(), h2_pad / 8);
    silu_slice_inplace(&mut u01, h2_pad);
    silu_slice_inplace(&mut u10, h2_pad);

    let mut out01 = 0.0f64;
    let mut out10 = 0.0f64;
    for r in 0..h2 {
        let wo = w.w_out[r] as f64;
        out01 += wo * (u01[r] as f64);
        out10 += wo * (u10[r] as f64);
    }

    let raw_res = out01 - out10;
    let rm = (w.res_max as f64).max(1e-6);
    let res = rm * (raw_res / rm).tanh();
    let z = (w.base_scale as f64) * (sc.f.s0_logit as f64) + lin_acc + res;
    antisym_sigmoid(z)
}

// =========================================================================
// WebAssembly SIMD128 Batched Kernel (`USE_Q8=true`: Split-QMat INT8 `i32x4_dot_i16x8`,
// `USE_Q8=false`: exact tiled `f32x4`; both 0-ULP antisym/bench-perm/unrev/LUT!)
// =========================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn compute_pair_edge_ue_wasm(
    state: &BattleState,
    info: &BattleStatic,
    rev_alive: [u8; 2],
    w: &V10Weights,
    shared: &VnetExtractShared,
    v10_lut: Option<&V10WorldLut>,
    edge_f: &mut [[[[f32; V10_EDGE_FEATS]; 3]; 3]; 2],
    ue_out: &mut [[[[f32; V10_MAX_D_EDGE]; 3]; 3]; 2],
) {
    use core::arch::wasm32::*;
    let mut clean_mask = [[false; 3]; 3];
    prepare_dirty_pair_edges(state, info, rev_alive, shared, v10_lut, edge_f, &mut clean_mask);
    let act_idx = [state.active_idx(0), state.active_idx(1)];
    let d_edge_pad = w.d_edge_pad;
    let role_w = w.edge_e_t.as_ptr().add(19 * d_edge_pad);

    let mut dirty_dirs = [(0usize, 0usize, 0usize); 18];
    let mut n_dirty = 0usize;

    for a in 0..3 {
        if (rev_alive[0] & (1u8 << a)) == 0 {
            continue;
        }
        for e in 0..3 {
            if (rev_alive[1] & (1u8 << e)) == 0 {
                continue;
            }
            if clean_mask[a][e] {
                let vl = v10_lut.unwrap();
                let role = if a == act_idx[0] && e == act_idx[1] {
                    1.0f32
                } else if a == act_idx[0] || e == act_idx[1] {
                    0.5f32
                } else {
                    0.0f32
                };
                if role == 0.0 {
                    std::ptr::copy_nonoverlapping(
                        vl.edge_ue_clean_f[0][a][e].as_ptr(),
                        ue_out[0][a][e].as_mut_ptr(),
                        d_edge_pad,
                    );
                    std::ptr::copy_nonoverlapping(
                        vl.edge_ue_clean_f[1][e][a].as_ptr(),
                        ue_out[1][e][a].as_mut_ptr(),
                        d_edge_pad,
                    );
                } else {
                    let vr = f32x4_splat(role);
                    for &(s, i, j) in &[(0usize, a, e), (1usize, e, a)] {
                        let src = vl.edge_ue_clean_f[s][i][j].as_ptr();
                        let dst = ue_out[s][i][j].as_mut_ptr();
                        let mut c = 0usize;
                        while c < d_edge_pad {
                            let base = v128_load(src.add(c) as *const v128);
                            let rw = v128_load(role_w.add(c) as *const v128);
                            v128_store(dst.add(c) as *mut v128, f32x4_add(base, f32x4_mul(rw, vr)));
                            c += 4;
                        }
                    }
                }
            } else {
                dirty_dirs[n_dirty] = (0, a, e);
                dirty_dirs[n_dirty + 1] = (1, e, a);
                n_dirty += 2;
            }
        }
    }

    let mut off = 0usize;
    let init_b = [w.edge_e_b.as_ptr(); 6];
    while off < n_dirty {
        let cnt = (n_dirty - off).min(6);
        let mut x_rows = [std::ptr::null::<f32>(); 6];
        let mut out_rows = [std::ptr::null_mut::<f32>(); 6];
        for r in 0..cnt {
            let (s, i, j) = dirty_dirs[off + r];
            x_rows[r] = edge_f[s][i][j].as_ptr();
            out_rows[r] = ue_out[s][i][j].as_mut_ptr();
        }
        wasm_f32_gemm_batch(&w.edge_e_19_f32t, &x_rows, &init_b, &out_rows, cnt);
        for r in 0..cnt {
            let (s, i, j) = dirty_dirs[off + r];
            let role = edge_f[s][i][j][19];
            if role != 0.0 {
                let vr = f32x4_splat(role);
                let dst = out_rows[r];
                let mut c = 0usize;
                while c < d_edge_pad {
                    let base = v128_load(dst.add(c) as *const v128);
                    let rw = v128_load(role_w.add(c) as *const v128);
                    v128_store(dst.add(c) as *mut v128, f32x4_add(base, f32x4_mul(rw, vr)));
                    c += 4;
                }
            }
        }
        off += cnt;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn eval_v10_inner_wasm(
    state: &BattleState,
    info: &BattleStatic,
    sc: &mut V10Scratch,
    shared: &VnetExtractShared,
    w: &V10Weights,
    lut: Option<&VnetWorldLut>,
    v10_lut: Option<&V10WorldLut>,
) -> f64 {
    use core::arch::wasm32::*;

    let d_mon = w.d_mon;
    let d_edge = w.d_edge;
    let d_ally = w.d_ally;
    let d_mon_pad = w.d_mon_pad;
    let d_edge_pad = w.d_edge_pad;
    let d_ally_pad = w.d_ally_pad;
    let proj_pad = w.proj_pad;
    let o_ud = d_edge_pad;
    let o_aa = 2 * d_edge_pad;
    let o_ab = 2 * d_edge_pad + d_ally_pad;

    let rev_alive = [
        sc.f.alive_mask[0] & sc.f.rev_mask[0],
        sc.f.alive_mask[1] & sc.f.rev_mask[1],
    ];

    // 1. Batched `mon_enc` (`mon_dyn` FP32 + dirty-only `mon_ex` Q8/FP32) + Batched fused `proj`
    let mut rev_list = [(0usize, 0usize); 6];
    let mut rev_clean_ex = [false; 6];
    let mut n_rev = 0usize;
    let mut dirty_ex_list = [(0usize, 0usize); 6];
    let mut n_dirty_ex = 0usize;
    let mut dyn_x_rows = [std::ptr::null::<f32>(); 6];
    let mut enc_init_rows = [std::ptr::null::<f32>(); 6];
    let mut enc_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let mut ex_x_rows = [std::ptr::null::<f32>(); 6];
    let mut ex_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let mut proj_x_rows = [std::ptr::null::<f32>(); 6];
    let mut proj_init_rows = [std::ptr::null::<f32>(); 6];
    let mut proj_out_rows = [std::ptr::null_mut::<f32>(); 6];

    let dyn_idx: &[usize] = if w.self_only_mon {
        &MON_DYN_SELF_IDX
    } else {
        &MON_DYN_IDX
    };

    for s in 0..2 {
        let act = sc.f.active_idx[s] as usize;
        let has_sp = state.has_spikes(s);
        for sl in 0..3 {
            if (sc.f.alive_mask[s] & (1u8 << sl)) == 0 {
                continue;
            }
            if (sc.f.rev_mask[s] & (1u8 << sl)) == 0 {
                std::ptr::copy_nonoverlapping(w.u_emb.as_ptr(), sc.enc0[s][sl].as_mut_ptr(), d_mon);
                let src_p = if sl == act {
                    w.u_proj_act.as_ptr()
                } else {
                    w.u_proj_bench.as_ptr()
                };
                std::ptr::copy_nonoverlapping(src_p, sc.proj[s][sl].as_mut_ptr(), proj_pad);
                continue;
            }
            if w.self_only_mon {
                if let Some(vl) = v10_lut {
                    if mon_is_clean_v105(state, info, s, sl, act, shared, Some(vl)) {
                        let sp_idx = usize::from(sl != act && has_sp);
                        std::ptr::copy_nonoverlapping(
                            vl.enc0_clean[s][sl][sp_idx].as_ptr(),
                            sc.enc0[s][sl].as_mut_ptr(),
                            d_mon,
                        );
                        let src_p = if sl == act {
                            vl.proj_clean_act[s][sl].as_ptr()
                        } else {
                            vl.proj_clean_bench[s][sl][sp_idx].as_ptr()
                        };
                        std::ptr::copy_nonoverlapping(src_p, sc.proj[s][sl].as_mut_ptr(), proj_pad);
                        continue;
                    }
                    if sl != act {
                        if let Some(rc) = vl.root_bench_cache.as_deref() {
                            if rc.valid[s][sl]
                                && state.mons[s][sl] == rc.mdyn[s][sl]
                                && state.item_src(s, sl) == rc.item_src[s][sl]
                                && (has_sp == rc.spikes[s] || !rc.grounded[s][sl])
                            {
                                std::ptr::copy_nonoverlapping(
                                    rc.enc0[s][sl].as_ptr(),
                                    sc.enc0[s][sl].as_mut_ptr(),
                                    d_mon,
                                );
                                std::ptr::copy_nonoverlapping(
                                    rc.proj_bench[s][sl].as_ptr(),
                                    sc.proj[s][sl].as_mut_ptr(),
                                    proj_pad,
                                );
                                continue;
                            }
                        }
                    }
                }
            }
            let r = n_rev;
            rev_list[r] = (s, sl);
            n_rev += 1;

            let is_clean_ex = mon_is_clean_ex(state, info, s, sl, act, shared, v10_lut);
            rev_clean_ex[r] = is_clean_ex;
            if !is_clean_ex {
                let d = n_dirty_ex;
                dirty_ex_list[d] = (s, sl);
                compute_ex_emb_f32(state, info, s, sl, w, lut, v10_lut, &mut sc.ex_buf[d]);
                ex_x_rows[d] = sc.ex_buf[d].as_ptr();
                ex_out_rows[d] = sc.ex_out[d].as_mut_ptr();
                n_dirty_ex += 1;
            }

            let dx_ptr = sc.dyn_x[r].as_mut_ptr();
            let xm = &sc.f.mon[s][sl];
            for (i, &k) in dyn_idx.iter().enumerate() {
                *dx_ptr.add(i) = xm[k];
            }

            let init_sl = &mut sc.mon_init_f[r][..d_mon_pad];
            if let Some(vl) = v10_lut.filter(|_| shared.static_valid[s][sl]) {
                init_sl.copy_from_slice(&vl.mon_v9_static_f[s][sl][..d_mon_pad]);
            } else {
                init_sl.copy_from_slice(&w.mon_enc_b[..d_mon_pad]);
                let mut st_x = [0.0f32; MON_STATIC_IDX.len()];
                for (i, &k) in MON_STATIC_IDX.iter().enumerate() {
                    st_x[i] = xm[k];
                }
                matvec_f32_add::<true>(init_sl, &st_x, &w.mon_v9_reord_t, d_mon_pad);
            }
            if state.mons[s][sl].status() != Status::None {
                let mut status_x = [0.0f32; 6];
                for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                    status_x[i] = xm[k];
                }
                matvec_f32_add::<true>(
                    init_sl,
                    &status_x,
                    &w.mon_v9_reord_t[MON_STATIC_IDX.len() * d_mon_pad..],
                    d_mon_pad,
                );
            }

            dyn_x_rows[r] = dx_ptr;
            enc_init_rows[r] = sc.mon_init_f[r].as_ptr();
            enc_out_rows[r] = sc.enc0[s][sl].as_mut_ptr();
            proj_x_rows[r] = sc.enc0[s][sl].as_ptr();
            proj_init_rows[r] = if sl == act {
                w.proj_b_act_f.as_ptr()
            } else {
                w.proj_b_bench_f.as_ptr()
            };
            proj_out_rows[r] = sc.proj[s][sl].as_mut_ptr();
        }
    }

    if n_rev > 0 {
        wasm_q8_gemm_batch_k(
            &w.q_mon_dyn,
            w.dyn_len,
            &dyn_x_rows,
            &enc_init_rows,
            &enc_out_rows,
            n_rev,
        );
        if n_dirty_ex > 0 {
            let null_init = [std::ptr::null::<f32>(); 6];
            wasm_q8_gemm_batch_k(
                &w.q_mon_ex,
                w.d_ex,
                &ex_x_rows,
                &null_init,
                &ex_out_rows,
                n_dirty_ex,
            );
            for d in 0..n_dirty_ex {
                let (s, sl) = dirty_ex_list[d];
                let dst = sc.enc0[s][sl].as_mut_ptr();
                let src = sc.ex_out[d].as_ptr();
                let mut c = 0usize;
                while c < d_mon_pad {
                    let a = v128_load(dst.add(c) as *const v128);
                    let b = v128_load(src.add(c) as *const v128);
                    v128_store(dst.add(c) as *mut v128, f32x4_add(a, b));
                    c += 4;
                }
            }
        }
        if let Some(vl) = v10_lut {
            for r in 0..n_rev {
                if rev_clean_ex[r] {
                    let (s, sl) = rev_list[r];
                    let dst = sc.enc0[s][sl].as_mut_ptr();
                    let src = vl.ex_clean_mon_contrib_f[s][sl].as_ptr();
                    let mut c = 0usize;
                    while c < d_mon_pad {
                        let a = v128_load(dst.add(c) as *const v128);
                        let b = v128_load(src.add(c) as *const v128);
                        v128_store(dst.add(c) as *mut v128, f32x4_add(a, b));
                        c += 4;
                    }
                }
            }
        }
        for r in 0..n_rev {
            let (s, sl) = rev_list[r];
            silu_slice_inplace(&mut sc.enc0[s][sl], d_mon_pad);
        }
        wasm_q8_gemm_batch_k(
            &w.q_proj,
            d_mon,
            &proj_x_rows,
            &proj_init_rows,
            &proj_out_rows,
            n_rev,
        );
    }

    // 2. Pairwise 3x3 edge embeddings `ue` (batched `edge_e_19_f32t`)
    compute_pair_edge_ue_wasm(
        state,
        info,
        rev_alive,
        w,
        shared,
        v10_lut,
        &mut sc.edge_f,
        &mut sc.ue,
    );

    // 3. Vectorized edge & ally pooling -> ONE batched `mon_fuse` GEMM -> LN + side pool
    let o1 = d_mon;
    let o2 = o1 + d_edge;
    let o3 = o2 + d_edge;
    let o4 = o3 + d_ally;

    let mut alive_list = [(0usize, 0usize); 6];
    let mut n_alive = 0usize;
    let mut fuse_x_rows = [std::ptr::null::<f32>(); 6];
    let mut fuse_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let fuse_init_rows = [w.mon_fuse_b.as_ptr(); 6];

    for s in 0..2 {
        let opp = s ^ 1;
        let opp_rev_cnt = rev_alive[opp].count_ones().max(1) as f32;
        let inv_opp_cnt = 1.0 / opp_rev_cnt;
        let v_inv_opp = f32x4_splat(inv_opp_cnt);

        let opp_act = sc.f.active_idx[opp] as usize;
        let mut opp_order = [0usize; 3];
        let mut n_ord = 0usize;
        if (rev_alive[opp] & (1u8 << opp_act)) != 0 {
            opp_order[n_ord] = opp_act;
            n_ord += 1;
        }
        for sl in 0..3 {
            if sl != opp_act && (rev_alive[opp] & (1u8 << sl)) != 0 {
                opp_order[n_ord] = sl;
                n_ord += 1;
            }
        }

        for a in 0..3 {
            if (sc.f.alive_mask[s] & (1u8 << a)) == 0 {
                continue;
            }
            let r = n_alive;
            alive_list[r] = (s, a);
            n_alive += 1;

            let fp = sc.fuse_in[r].as_mut_ptr();
            std::ptr::copy_nonoverlapping(sc.enc0[s][a].as_ptr(), fp, d_mon);

            if (rev_alive[s] & (1u8 << a)) != 0 && n_ord > 0 {
                let p_ua = sc.proj[s][a].as_ptr();
                let p_em = fp.add(o1);
                let p_ex = fp.add(o2);
                if (d_edge & 3) == 0 {
                    match n_ord {
                        1 => {
                            let e0 = opp_order[0];
                            let p_ud0 = sc.proj[opp][e0].as_ptr().add(o_ud);
                            let p_ue0 = sc.ue[s][a][e0].as_ptr();
                            let mut d = 0usize;
                            while d < d_edge {
                                let v0 = silu_f32x4(f32x4_add(
                                    f32x4_add(
                                        v128_load(p_ua.add(d) as *const v128),
                                        v128_load(p_ud0.add(d) as *const v128),
                                    ),
                                    v128_load(p_ue0.add(d) as *const v128),
                                ));
                                v128_store(p_em.add(d) as *mut v128, f32x4_mul(v0, v_inv_opp));
                                v128_store(p_ex.add(d) as *mut v128, v0);
                                d += 4;
                            }
                        }
                        2 => {
                            let e0 = opp_order[0];
                            let e1 = opp_order[1];
                            let p_ud0 = sc.proj[opp][e0].as_ptr().add(o_ud);
                            let p_ue0 = sc.ue[s][a][e0].as_ptr();
                            let p_ud1 = sc.proj[opp][e1].as_ptr().add(o_ud);
                            let p_ue1 = sc.ue[s][a][e1].as_ptr();
                            let mut d = 0usize;
                            while d < d_edge {
                                let ua_v = v128_load(p_ua.add(d) as *const v128);
                                let v0 = silu_f32x4(f32x4_add(
                                    f32x4_add(ua_v, v128_load(p_ud0.add(d) as *const v128)),
                                    v128_load(p_ue0.add(d) as *const v128),
                                ));
                                let v1 = silu_f32x4(f32x4_add(
                                    f32x4_add(ua_v, v128_load(p_ud1.add(d) as *const v128)),
                                    v128_load(p_ue1.add(d) as *const v128),
                                ));
                                v128_store(
                                    p_em.add(d) as *mut v128,
                                    f32x4_mul(f32x4_add(v0, v1), v_inv_opp),
                                );
                                v128_store(p_ex.add(d) as *mut v128, f32x4_max(v0, v1));
                                d += 4;
                            }
                        }
                        _ => {
                            let e0 = opp_order[0];
                            let e1 = opp_order[1];
                            let e2 = opp_order[2];
                            let p_ud0 = sc.proj[opp][e0].as_ptr().add(o_ud);
                            let p_ue0 = sc.ue[s][a][e0].as_ptr();
                            let p_ud1 = sc.proj[opp][e1].as_ptr().add(o_ud);
                            let p_ue1 = sc.ue[s][a][e1].as_ptr();
                            let p_ud2 = sc.proj[opp][e2].as_ptr().add(o_ud);
                            let p_ue2 = sc.ue[s][a][e2].as_ptr();
                            let mut d = 0usize;
                            while d < d_edge {
                                let ua_v = v128_load(p_ua.add(d) as *const v128);
                                let va = silu_f32x4(f32x4_add(
                                    f32x4_add(ua_v, v128_load(p_ud0.add(d) as *const v128)),
                                    v128_load(p_ue0.add(d) as *const v128),
                                ));
                                let vb0 = silu_f32x4(f32x4_add(
                                    f32x4_add(ua_v, v128_load(p_ud1.add(d) as *const v128)),
                                    v128_load(p_ue1.add(d) as *const v128),
                                ));
                                let vb1 = silu_f32x4(f32x4_add(
                                    f32x4_add(ua_v, v128_load(p_ud2.add(d) as *const v128)),
                                    v128_load(p_ue2.add(d) as *const v128),
                                ));
                                let sum = f32x4_add(f32x4_add(vb0, vb1), va);
                                let mx = f32x4_max(va, f32x4_max(vb0, vb1));
                                v128_store(p_em.add(d) as *mut v128, f32x4_mul(sum, v_inv_opp));
                                v128_store(p_ex.add(d) as *mut v128, mx);
                                d += 4;
                            }
                        }
                    }
                } else {
                    let mut e_vecs = [[0.0f32; V10_MAX_D_EDGE]; 3];
                    for oi in 0..n_ord {
                        let e = opp_order[oi];
                        for d in 0..d_edge {
                            e_vecs[oi][d] =
                                sc.proj[s][a][d] + sc.proj[opp][e][o_ud + d] + sc.ue[s][a][e][d];
                        }
                        silu_slice_inplace(&mut e_vecs[oi], d_edge_pad);
                    }
                    if n_ord == 1 {
                        for d in 0..d_edge {
                            *p_em.add(d) = e_vecs[0][d] * inv_opp_cnt;
                            *p_ex.add(d) = e_vecs[0][d];
                        }
                    } else if n_ord == 2 {
                        for d in 0..d_edge {
                            *p_em.add(d) = (e_vecs[0][d] + e_vecs[1][d]) * inv_opp_cnt;
                            *p_ex.add(d) = e_vecs[0][d].max(e_vecs[1][d]);
                        }
                    } else {
                        for d in 0..d_edge {
                            *p_em.add(d) =
                                ((e_vecs[1][d] + e_vecs[2][d]) + e_vecs[0][d]) * inv_opp_cnt;
                            *p_ex.add(d) = e_vecs[0][d].max(e_vecs[1][d].max(e_vecs[2][d]));
                        }
                    }
                }
            } else {
                std::ptr::write_bytes(fp.add(o1), 0, 2 * d_edge);
            }

            let mut ally_sl = [0usize; 2];
            let mut n_a = 0usize;
            for b in 0..3 {
                if b != a && (sc.f.alive_mask[s] & (1u8 << b)) != 0 {
                    ally_sl[n_a] = b;
                    n_a += 1;
                }
            }
            if n_a > 0 {
                let p_aa = sc.proj[s][a].as_ptr().add(o_aa);
                let p_as = fp.add(o3);
                let p_ax = fp.add(o4);
                if (d_ally & 3) == 0 {
                    if n_a == 1 {
                        let p_ab0 = sc.proj[s][ally_sl[0]].as_ptr().add(o_ab);
                        let mut d = 0usize;
                        while d < d_ally {
                            let v0 = silu_f32x4(f32x4_add(
                                v128_load(p_aa.add(d) as *const v128),
                                v128_load(p_ab0.add(d) as *const v128),
                            ));
                            v128_store(p_as.add(d) as *mut v128, v0);
                            v128_store(p_ax.add(d) as *mut v128, v0);
                            d += 4;
                        }
                    } else {
                        let p_ab0 = sc.proj[s][ally_sl[0]].as_ptr().add(o_ab);
                        let p_ab1 = sc.proj[s][ally_sl[1]].as_ptr().add(o_ab);
                        let mut d = 0usize;
                        while d < d_ally {
                            let aa_v = v128_load(p_aa.add(d) as *const v128);
                            let v0 = silu_f32x4(f32x4_add(
                                aa_v,
                                v128_load(p_ab0.add(d) as *const v128),
                            ));
                            let v1 = silu_f32x4(f32x4_add(
                                aa_v,
                                v128_load(p_ab1.add(d) as *const v128),
                            ));
                            v128_store(p_as.add(d) as *mut v128, f32x4_add(v0, v1));
                            v128_store(p_ax.add(d) as *mut v128, f32x4_max(v0, v1));
                            d += 4;
                        }
                    }
                } else {
                    let mut a_vecs = [[0.0f32; V10_MAX_D_ALLY]; 2];
                    for ai in 0..n_a {
                        let b = ally_sl[ai];
                        for d in 0..d_ally {
                            a_vecs[ai][d] = sc.proj[s][a][o_aa + d] + sc.proj[s][b][o_ab + d];
                        }
                        silu_slice_inplace(&mut a_vecs[ai], d_ally_pad);
                    }
                    if n_a == 1 {
                        std::ptr::copy_nonoverlapping(a_vecs[0].as_ptr(), p_as, d_ally);
                        std::ptr::copy_nonoverlapping(a_vecs[0].as_ptr(), p_ax, d_ally);
                    } else {
                        for d in 0..d_ally {
                            *p_as.add(d) = a_vecs[0][d] + a_vecs[1][d];
                            *p_ax.add(d) = a_vecs[0][d].max(a_vecs[1][d]);
                        }
                    }
                }
            } else {
                std::ptr::write_bytes(fp.add(o3), 0, 2 * d_ally);
            }

            fuse_x_rows[r] = fp;
            fuse_out_rows[r] = sc.delta[r].as_mut_ptr();
        }
    }

    if n_alive > 0 {
        wasm_q8_gemm_batch_k(
            &w.q_mon_fuse,
            w.mon_fuse_in,
            &fuse_x_rows,
            &fuse_init_rows,
            &fuse_out_rows,
            n_alive,
        );
    }

    let mut act_alive = [false; 2];
    let mut n_b_side = [0usize; 2];
    let mut b_enc = [[[0.0f32; V10_MAX_D_MON]; 2]; 2];

    for r in 0..n_alive {
        let (s, a) = alive_list[r];
        let act = sc.f.active_idx[s] as usize;
        silu_slice_inplace(&mut sc.delta[r], d_mon_pad);
        let p_e0 = sc.enc0[s][a].as_ptr();
        let p_dl = sc.delta[r].as_ptr();
        if a == act {
            act_alive[s] = true;
            let dst = &mut sc.side_x[s][0..d_mon];
            let pd = dst.as_mut_ptr();
            let mut d = 0usize;
            while d + 4 <= d_mon {
                v128_store(
                    pd.add(d) as *mut v128,
                    f32x4_add(
                        v128_load(p_e0.add(d) as *const v128),
                        v128_load(p_dl.add(d) as *const v128),
                    ),
                );
                d += 4;
            }
            while d < d_mon {
                dst[d] = sc.enc0[s][a][d] + sc.delta[r][d];
                d += 1;
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
        } else {
            let nb = n_b_side[s];
            let dst = &mut b_enc[s][nb][0..d_mon];
            let pd = dst.as_mut_ptr();
            let mut d = 0usize;
            while d + 4 <= d_mon {
                v128_store(
                    pd.add(d) as *mut v128,
                    f32x4_add(
                        v128_load(p_e0.add(d) as *const v128),
                        v128_load(p_dl.add(d) as *const v128),
                    ),
                );
                d += 4;
            }
            while d < d_mon {
                dst[d] = sc.enc0[s][a][d] + sc.delta[r][d];
                d += 1;
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
            n_b_side[s] = nb + 1;
        }
    }

    for s in 0..2 {
        let dst = &mut sc.side_x[s];
        if !act_alive[s] {
            std::ptr::write_bytes(dst.as_mut_ptr(), 0, d_mon);
        }
        let n_b = n_b_side[s];
        if n_b == 0 {
            std::ptr::write_bytes(dst.as_mut_ptr().add(d_mon), 0, 2 * d_mon);
        } else if n_b == 1 {
            std::ptr::copy_nonoverlapping(b_enc[s][0].as_ptr(), dst.as_mut_ptr().add(d_mon), d_mon);
            std::ptr::copy_nonoverlapping(
                b_enc[s][0].as_ptr(),
                dst.as_mut_ptr().add(2 * d_mon),
                d_mon,
            );
        } else {
            let p0 = b_enc[s][0].as_ptr();
            let p1 = b_enc[s][1].as_ptr();
            let ps = dst.as_mut_ptr().add(d_mon);
            let pm = dst.as_mut_ptr().add(2 * d_mon);
            let mut d = 0usize;
            while d + 4 <= d_mon {
                let v0 = v128_load(p0.add(d) as *const v128);
                let v1 = v128_load(p1.add(d) as *const v128);
                v128_store(ps.add(d) as *mut v128, f32x4_add(v0, v1));
                v128_store(pm.add(d) as *mut v128, f32x4_max(v0, v1));
                d += 4;
            }
            while d < d_mon {
                dst[d_mon + d] = b_enc[s][0][d] + b_enc[s][1][d];
                dst[2 * d_mon + d] = b_enc[s][0][d].max(b_enc[s][1][d]);
                d += 1;
            }
        }
        std::ptr::copy_nonoverlapping(
            sc.f.field[s].as_ptr(),
            dst.as_mut_ptr().add(3 * d_mon),
            w.fld_f,
        );
    }

    // 4. Exact 0-ULP Siamese trunk (`w1_plus / w1_minus` + bench1/0 + sparse field scan!)
    let side_dim = w.side_dim;
    let h1 = w.h1;
    let h2 = w.h2;
    let h1_pad = w.h1_pad;
    let h2_pad = w.h2_pad;
    let max_nb = n_b_side[0].max(n_b_side[1]);

    let mut lin_acc = 0.0f64;
    let mon_end = 3 * d_mon;
    {
        let p0 = sc.side_x[0].as_ptr();
        let p1 = sc.side_x[1].as_ptr();
        let pxs = sc.xs.as_mut_ptr();
        let pxd = sc.xd.as_mut_ptr();
        let pwl = w.w_lin.as_ptr();
        let mut vlin = f64x2_splat(0.0);
        let mut k = 0usize;
        while k + 4 <= mon_end {
            let v0 = v128_load(p0.add(k) as *const v128);
            let v1 = v128_load(p1.add(k) as *const v128);
            let vs = f32x4_add(v0, v1);
            let vd = f32x4_sub(v0, v1);
            v128_store(pxs.add(k) as *mut v128, vs);
            v128_store(pxd.add(k) as *mut v128, vd);
            let wl = v128_load(pwl.add(k) as *const v128);
            let dl = f64x2_promote_low_f32x4(vd);
            let wll = f64x2_promote_low_f32x4(wl);
            let dh = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(vd, vd));
            let wlh = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(wl, wl));
            vlin = f64x2_add(vlin, f64x2_mul(wll, dl));
            vlin = f64x2_add(vlin, f64x2_mul(wlh, dh));
            k += 4;
        }
        lin_acc = f64x2_extract_lane::<0>(vlin) + f64x2_extract_lane::<1>(vlin);
        while k < mon_end {
            let s0 = sc.side_x[0][k];
            let s1 = sc.side_x[1][k];
            let d = s0 - s1;
            sc.xs[k] = s0 + s1;
            sc.xd[k] = d;
            lin_acc += (w.w_lin[k] as f64) * (d as f64);
            k += 1;
        }
    }

    let dense_end = if max_nb >= 2 { mon_end } else { d_mon };
    let mut a_acc_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let mut d_acc_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let a_acc = &mut *a_acc_u.as_mut_ptr();
    let d_acc = &mut *d_acc_u.as_mut_ptr();
    {
        let x1_p = [
            sc.xs.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        ];
        let x1_m = [
            sc.xd.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        ];
        let init_b1 = [
            w.b1_pad.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        ];
        let null_init = [std::ptr::null::<f32>(); 6];
        let out_a = [
            a_acc.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ];
        let out_d = [
            d_acc.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ];
        wasm_q8_gemm_batch_k(&w.q_w1_plus_mon, dense_end, &x1_p, &init_b1, &out_a, 1);
        wasm_q8_gemm_batch_k(&w.q_w1_minus_mon, dense_end, &x1_m, &null_init, &out_d, 1);
        if max_nb == 1 {
            let xb_p = [
                sc.xs.as_ptr().add(d_mon),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ];
            let xb_m = [
                sc.xd.as_ptr().add(d_mon),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ];
            let init_a = [
                a_acc.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ];
            let init_d = [
                d_acc.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            ];
            wasm_q8_gemm_batch_k(&w.q_w1_plus_b1, d_mon, &xb_p, &init_a, &out_a, 1);
            wasm_q8_gemm_batch_k(&w.q_w1_minus_b1, d_mon, &xb_m, &init_d, &out_d, 1);
        }
    }

    // Sparse field scan (`69` features, ~55 are 0.0 on BOTH sides -> exact f32x4!)
    let ap = a_acc.as_mut_ptr();
    let dp = d_acc.as_mut_ptr();
    let wp_base = w.w1_plus_t.as_ptr();
    let wm_base = w.w1_minus_t.as_ptr();
    for k in mon_end..side_dim {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        if (s0.to_bits() | s1.to_bits()) == 0 {
            continue;
        }
        let sum = s0 + s1;
        let diff = s0 - s1;
        lin_acc += (w.w_lin[k] as f64) * (diff as f64);
        if sum != 0.0 {
            let vs = f32x4_splat(sum);
            let row = wp_base.add(k * h1_pad);
            let mut off = 0usize;
            while off < h1_pad {
                let a = v128_load(ap.add(off) as *const v128);
                let wv = v128_load(row.add(off) as *const v128);
                v128_store(ap.add(off) as *mut v128, f32x4_add(a, f32x4_mul(wv, vs)));
                off += 4;
            }
        }
        if diff != 0.0 {
            let vd = f32x4_splat(diff);
            let row = wm_base.add(k * h1_pad);
            let mut off = 0usize;
            while off < h1_pad {
                let a = v128_load(dp.add(off) as *const v128);
                let wv = v128_load(row.add(off) as *const v128);
                v128_store(dp.add(off) as *mut v128, f32x4_add(a, f32x4_mul(wv, vd)));
                off += 4;
            }
        }
    }

    let mut h01_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let mut h10_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let h01 = &mut *h01_u.as_mut_ptr();
    let h10 = &mut *h10_u.as_mut_ptr();
    let mut r = 0usize;
    while r < h1_pad {
        let va = v128_load(a_acc.as_ptr().add(r) as *const v128);
        let vd = v128_load(d_acc.as_ptr().add(r) as *const v128);
        v128_store(h01.as_mut_ptr().add(r) as *mut v128, silu_f32x4(f32x4_add(va, vd)));
        v128_store(h10.as_mut_ptr().add(r) as *mut v128, silu_f32x4(f32x4_sub(va, vd)));
        r += 4;
    }

    let mut u01_u = MaybeUninit::<[f32; V10_MAX_H2]>::uninit();
    let mut u10_u = MaybeUninit::<[f32; V10_MAX_H2]>::uninit();
    let u01 = &mut *u01_u.as_mut_ptr();
    let u10 = &mut *u10_u.as_mut_ptr();
    let w2_x = [
        h01.as_ptr(),
        h10.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
    ];
    let w2_init = [
        w.b2_pad.as_ptr(),
        w.b2_pad.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
    ];
    let w2_out = [
        u01.as_mut_ptr(),
        u10.as_mut_ptr(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    ];
    wasm_q8_gemm_batch_k(&w.q_w2, h1, &w2_x, &w2_init, &w2_out, 2);
    silu_slice_inplace(u01, h2_pad);
    silu_slice_inplace(u10, h2_pad);

    let mut out01 = 0.0f64;
    let mut out10 = 0.0f64;
    for r in 0..h2 {
        let wo = w.w_out[r] as f64;
        out01 += wo * (u01[r] as f64);
        out10 += wo * (u10[r] as f64);
    }

    let raw_res = out01 - out10;
    let rm = (w.res_max as f64).max(1e-6);
    let res = rm * (raw_res / rm).tanh();
    let z = (w.base_scale as f64) * (sc.f.s0_logit as f64) + lin_acc + res;
    antisym_sigmoid(z)
}

// =========================================================================
// Portable FP32 Fallback Path (identical structure, 0-ULP antisym/perm/LUT!)
// =========================================================================

#[inline]
fn compute_ex_emb_f32(
    state: &BattleState,
    info: &BattleStatic,
    s: usize,
    sl: usize,
    w: &V10Weights,
    base_lut: Option<&VnetWorldLut>,
    v10_lut: Option<&V10WorldLut>,
    out: &mut [f32],
) {
    let mdyn = state.mons[s][sl];
    let spec = info.mon(s, sl);
    let act = state.active_idx(s);
    let is_act = sl == act;
    let enc_t = if is_act { state.encore_turns(s) } else { 0 };
    let enc_sl = state.encore_slot(s);
    let last_sl = if is_act { state.last_move_slot(s) } else { 4 };
    let item_src = state.item_src(s, sl);
    let own_src = (s * 3 + sl + 1) as u8;
    let item_unchanged = if spec.item == 0 {
        item_src == 0
    } else {
        item_src == own_src
    };
    let pp_full = if let Some(bl) = base_lut {
        u32::from_ne_bytes(mdyn.pp) == bl.move_max_pp_u32[s][sl]
    } else {
        (0..4).all(|mi| {
            let mid = spec.moves[mi];
            mid == MOVE_NONE || mdyn.pp[mi] == MOVE_TABLE[mid as usize].max_pp
        })
    };
    let clean_moves = pp_full && enc_t == 0 && last_sl >= 4;
    let not_slp = mdyn.status() != Status::Slp;
    let d_ex_pad = w.d_ex_pad;
    let d_mv = w.d_mv;
    let last_idx = w.ex_mon_in - 1;

    if let Some(vl) = v10_lut {
        if clean_moves && not_slp && item_unchanged {
            if mdyn.hp() == spec.max_hp() {
                out[..w.d_ex].copy_from_slice(&vl.ex_emb_clean[s][sl][..w.d_ex]);
                return;
            }
            let raw_hp_n = (mdyn.hp() as f32) / 511.0;
            out[..d_ex_pad].copy_from_slice(&vl.ex_pre_no_hp_f[s][sl][..d_ex_pad]);
            if raw_hp_n != 0.0 {
                matvec_f32_add::<false>(
                    &mut out[..d_ex_pad],
                    &[raw_hp_n],
                    &w.ex_mon_t[last_idx * d_ex_pad..(last_idx + 1) * d_ex_pad],
                    d_ex_pad,
                );
            }
            layer_norm_inplace(out, &w.ex_mon_ln_w, &w.ex_mon_ln_b, w.d_ex);
            silu_slice_inplace(out, d_ex_pad);
            return;
        }
    }

    let sp = spec.species_data();
    let mut mv_cat = [0.0f32; 2 * V10_MAX_D_MV];
    let mut has_hp_mv = false;

    if clean_moves && v10_lut.is_some() {
        let vl = v10_lut.unwrap();
        mv_cat[..d_mv].copy_from_slice(&vl.mv_sum_full[s][sl][..d_mv]);
        mv_cat[d_mv..2 * d_mv].copy_from_slice(&vl.mv_max_full[s][sl][..d_mv]);
        has_hp_mv = vl.has_hp_mv_orig[s][sl];
    } else {
        let mut has_mv = false;
        let mut mmax = [-1e9f32; V10_MAX_D_MV];
        for mi in 0..4 {
            let mid = spec.moves[mi];
            if mid == MOVE_NONE {
                continue;
            }
            has_mv = true;
            let pp = mdyn.pp[mi];
            if mid == MOVE_HIDDENPOWER && pp > 0 {
                has_hp_mv = true;
            }
            let is_enc = is_act && enc_t > 0 && enc_sl == mi;
            let is_last = is_act && (last_sl as usize) == mi;
            let md = &MOVE_TABLE[mid as usize];

            if let Some(vl) = v10_lut {
                if pp == md.max_pp && !is_enc && !is_last {
                    for d in 0..d_mv {
                        let v = vl.mv_h_full[s][sl][mi][d];
                        mv_cat[d] += v;
                        if v > mmax[d] {
                            mmax[d] = v;
                        }
                    }
                    continue;
                }
            }

            let eff_type = spec.move_type(md).min(17);
            let eff_pow = if md.effect == MoveEffect::HiddenPower {
                spec.hp_power as f32
            } else {
                md.power as f32
            };
            let is_dmg = md.category != 0;
            let mut mv_in = [0.0f32; V10_MV_IN];
            mv_in[0] = 1.0;
            mv_in[1] = if pp > 0 { 1.0 } else { 0.0 };
            mv_in[2] = (pp as f32 / md.max_pp.max(1) as f32).clamp(0.0, 1.0);
            mv_in[3] = (pp as f32 / 32.0).clamp(0.0, 1.5);
            mv_in[4] = if pp == 1 || pp == 2 { 1.0 } else { 0.0 };
            mv_in[5] = (eff_pow / 150.0).clamp(0.0, 2.0);
            mv_in[6] = base_acc_prob(md.acc_idx, (md.flags & MF_ALWAYS_HIT) != 0);
            mv_in[7] = if is_dmg && eff_type != TYPE_NONE && (sp.type1 == eff_type || sp.type2 == eff_type) {
                1.0
            } else {
                0.0
            };
            mv_in[8] = if is_dmg && type_is_physical(eff_type) { 1.0 } else { 0.0 };
            mv_in[9] = if is_dmg && !type_is_physical(eff_type) { 1.0 } else { 0.0 };
            mv_in[10] = if is_enc { 1.0 } else { 0.0 };
            mv_in[11] = if is_last { 1.0 } else { 0.0 };
            mv_in[12..18].copy_from_slice(&w.emb_type[eff_type as usize]);
            mv_in[18..26].copy_from_slice(&w.emb_eff[(md.effect as usize).min(V10_VOCAB_EFF - 1)]);
            mv_in[26..30].copy_from_slice(&w.emb_sec[(md.sec_kind as usize).min(V10_VOCAB_SEC - 1)]);

            let mut acc = [0.0f32; V10_MAX_D_MV];
            acc[..w.d_mv_pad].copy_from_slice(&w.mv_proj_b[..w.d_mv_pad]);
            matvec_f32_add::<false>(&mut acc[..w.d_mv_pad], &mv_in, &w.mv_proj_t, w.d_mv_pad);
            silu_slice_inplace(&mut acc, w.d_mv_pad);
            for d in 0..d_mv {
                let v = acc[d];
                mv_cat[d] += v;
                if v > mmax[d] {
                    mmax[d] = v;
                }
            }
        }
        if has_mv {
            mv_cat[d_mv..2 * d_mv].copy_from_slice(&mmax[..d_mv]);
        }
    }

    if let Some(vl) = v10_lut {
        if not_slp && item_unchanged && has_hp_mv == vl.has_hp_mv_orig[s][sl] {
            out[..d_ex_pad].copy_from_slice(&vl.ex_pre_meta_clean_f[s][sl][..d_ex_pad]);
        } else {
            out[..d_ex_pad].copy_from_slice(&vl.ex_pre_static_f[s][sl][..d_ex_pad]);
            let item_src_rel: usize = if item_src == 0 {
                0
            } else if item_src == own_src {
                1
            } else {
                let src_side = ((item_src - 1) / 3) as usize;
                if src_side == s { 2 } else { 3 }
            };
            let slp_t = if !not_slp { mdyn.sleep_turns().min(7) } else { 0 };
            let mut ex_dm = [0.0f32; 15];
            ex_dm[0] = (slp_t as f32) / 6.0;
            ex_dm[1] = if !not_slp && slp_t == 1 { 1.0 } else { 0.0 };
            ex_dm[2] = if has_hp_mv { 1.0 } else { 0.0 };
            ex_dm[3] = if item_src_rel == 3 { 1.0 } else { 0.0 };
            ex_dm[4] = if !is_act && !not_slp { 1.0 } else { 0.0 };
            ex_dm[5..11].copy_from_slice(&w.emb_slp[slp_t as usize]);
            ex_dm[11 + item_src_rel] = 1.0;
            matvec_f32_add::<true>(&mut out[..d_ex_pad], &ex_dm, &w.ex_mon_t[31 * d_ex_pad..], d_ex_pad);
        }
    } else {
        out[..d_ex_pad].copy_from_slice(&w.ex_mon_b[..d_ex_pad]);
        let mut ex_st = [0.0f32; 31];
        if (sp.type1 as usize) < 17 { ex_st[sp.type1 as usize] = 1.0; }
        if (sp.type2 as usize) < 17 { ex_st[sp.type2 as usize] = 1.0; }
        let t1 = (sp.type1 as usize).min(17);
        let t2 = (sp.type2 as usize).min(17);
        for k in 0..6 {
            ex_st[17 + k] = w.emb_type[t1][k] + w.emb_type[t2][k];
        }
        ex_st[23] = (spec.hp_power as f32) / 70.0;
        ex_st[24] = (spec.max_hp() as f32) / 511.0;
        ex_st[25..31].copy_from_slice(&w.emb_type[(spec.hp_type() as usize).min(17)]);
        matvec_f32_add::<true>(&mut out[..d_ex_pad], &ex_st, &w.ex_mon_t, d_ex_pad);

        let item_src_rel: usize = if item_src == 0 {
            0
        } else if item_src == own_src {
            1
        } else {
            let src_side = ((item_src - 1) / 3) as usize;
            if src_side == s { 2 } else { 3 }
        };
        let slp_t = if !not_slp { mdyn.sleep_turns().min(7) } else { 0 };
        let mut ex_dm = [0.0f32; 15];
        ex_dm[0] = (slp_t as f32) / 6.0;
        ex_dm[1] = if !not_slp && slp_t == 1 { 1.0 } else { 0.0 };
        ex_dm[2] = if has_hp_mv { 1.0 } else { 0.0 };
        ex_dm[3] = if item_src_rel == 3 { 1.0 } else { 0.0 };
        ex_dm[4] = if !is_act && !not_slp { 1.0 } else { 0.0 };
        ex_dm[5..11].copy_from_slice(&w.emb_slp[slp_t as usize]);
        ex_dm[11 + item_src_rel] = 1.0;
        matvec_f32_add::<true>(&mut out[..d_ex_pad], &ex_dm, &w.ex_mon_t[31 * d_ex_pad..], d_ex_pad);
    }

    matvec_f32_add::<false>(
        &mut out[..d_ex_pad],
        &mv_cat[..2 * d_mv],
        &w.ex_mon_t[46 * d_ex_pad..],
        d_ex_pad,
    );
    let raw_hp_n = (mdyn.hp() as f32) / 511.0;
    if raw_hp_n != 0.0 {
        matvec_f32_add::<false>(
            &mut out[..d_ex_pad],
            &[raw_hp_n],
            &w.ex_mon_t[last_idx * d_ex_pad..(last_idx + 1) * d_ex_pad],
            d_ex_pad,
        );
    }
    layer_norm_inplace(out, &w.ex_mon_ln_w, &w.ex_mon_ln_b, w.d_ex);
    silu_slice_inplace(out, d_ex_pad);
}

fn eval_v10_inner_f32(
    state: &BattleState,
    info: &BattleStatic,
    sc: &mut V10Scratch,
    shared: &VnetExtractShared,
    w: &V10Weights,
    lut: Option<&VnetWorldLut>,
    v10_lut: Option<&V10WorldLut>,
) -> f64 {
    let d_mon = w.d_mon;
    let d_edge = w.d_edge;
    let d_ally = w.d_ally;
    let d_mon_pad = w.d_mon_pad;
    let d_edge_pad = w.d_edge_pad;
    let d_ally_pad = w.d_ally_pad;
    let proj_pad = w.proj_pad;
    let o_ud = d_edge_pad;
    let o_aa = 2 * d_edge_pad;
    let o_ab = 2 * d_edge_pad + d_ally_pad;

    let rev_alive = [
        sc.f.alive_mask[0] & sc.f.rev_mask[0],
        sc.f.alive_mask[1] & sc.f.rev_mask[1],
    ];

    let dyn_idx: &[usize] = if w.self_only_mon {
        &MON_DYN_SELF_IDX
    } else {
        &MON_DYN_IDX
    };

    for s in 0..2 {
        let act = sc.f.active_idx[s] as usize;
        let has_sp = state.has_spikes(s);
        for sl in 0..3 {
            if (sc.f.alive_mask[s] & (1u8 << sl)) == 0 {
                continue;
            }
            if (sc.f.rev_mask[s] & (1u8 << sl)) == 0 {
                sc.enc0[s][sl][..d_mon].copy_from_slice(&w.u_emb[..d_mon]);
                if sl == act {
                    sc.proj[s][sl][..proj_pad].copy_from_slice(&w.u_proj_act[..proj_pad]);
                } else {
                    sc.proj[s][sl][..proj_pad].copy_from_slice(&w.u_proj_bench[..proj_pad]);
                }
                continue;
            }
            if w.self_only_mon {
                if let Some(vl) = v10_lut {
                    if mon_is_clean_v105(state, info, s, sl, act, shared, Some(vl)) {
                        let sp_idx = usize::from(sl != act && has_sp);
                        sc.enc0[s][sl][..d_mon]
                            .copy_from_slice(&vl.enc0_clean[s][sl][sp_idx][..d_mon]);
                        if sl == act {
                            sc.proj[s][sl][..proj_pad]
                                .copy_from_slice(&vl.proj_clean_act[s][sl][..proj_pad]);
                        } else {
                            sc.proj[s][sl][..proj_pad]
                                .copy_from_slice(&vl.proj_clean_bench[s][sl][sp_idx][..proj_pad]);
                        }
                        continue;
                    }
                    if sl != act {
                        if let Some(rc) = vl.root_bench_cache.as_deref() {
                            if rc.valid[s][sl]
                                && state.mons[s][sl] == rc.mdyn[s][sl]
                                && state.item_src(s, sl) == rc.item_src[s][sl]
                                && (has_sp == rc.spikes[s] || !rc.grounded[s][sl])
                            {
                                sc.enc0[s][sl][..d_mon].copy_from_slice(&rc.enc0[s][sl][..d_mon]);
                                sc.proj[s][sl][..proj_pad]
                                    .copy_from_slice(&rc.proj_bench[s][sl][..proj_pad]);
                                continue;
                            }
                        }
                    }
                }
            }
            let is_clean_ex = mon_is_clean_ex(state, info, s, sl, act, shared, v10_lut);
            let mut ex_contrib = [0.0f32; V10_MAX_D_MON];
            if is_clean_ex {
                let vl = v10_lut.unwrap();
                ex_contrib[..d_mon_pad].copy_from_slice(&vl.ex_clean_mon_contrib_f[s][sl][..d_mon_pad]);
            } else {
                let mut ex_emb = [0.0f32; V10_MAX_D_EX];
                compute_ex_emb_f32(state, info, s, sl, w, lut, v10_lut, &mut ex_emb);
                matvec_f32_add::<false>(
                    &mut ex_contrib[..d_mon_pad],
                    &ex_emb[..w.d_ex],
                    &w.mon_ex_t,
                    d_mon_pad,
                );
            }
            let xm = &sc.f.mon[s][sl];
            let mut dyn_x = [0.0f32; 30];
            for (i, &k) in dyn_idx.iter().enumerate() {
                dyn_x[i] = xm[k];
            }

            let acc = &mut sc.enc0[s][sl];
            if let Some(vl) = v10_lut.filter(|_| shared.static_valid[s][sl]) {
                acc[..d_mon_pad].copy_from_slice(&vl.mon_v9_static_f[s][sl][..d_mon_pad]);
            } else {
                acc[..d_mon_pad].copy_from_slice(&w.mon_enc_b[..d_mon_pad]);
                let mut st_x = [0.0f32; MON_STATIC_IDX.len()];
                for (i, &k) in MON_STATIC_IDX.iter().enumerate() {
                    st_x[i] = xm[k];
                }
                matvec_f32_add::<true>(&mut acc[..d_mon_pad], &st_x, &w.mon_v9_reord_t, d_mon_pad);
            }
            if state.mons[s][sl].status() != Status::None {
                let mut status_x = [0.0f32; 6];
                for (i, &k) in MON_STATUS_IDX.iter().enumerate() {
                    status_x[i] = xm[k];
                }
                matvec_f32_add::<true>(
                    &mut acc[..d_mon_pad],
                    &status_x,
                    &w.mon_v9_reord_t[MON_STATIC_IDX.len() * d_mon_pad..],
                    d_mon_pad,
                );
            }
            matvec_f32_add::<false>(&mut acc[..d_mon_pad], &dyn_x[..w.dyn_len], &w.mon_dyn_t, d_mon_pad);
            for d in 0..d_mon_pad {
                acc[d] += ex_contrib[d];
            }
            silu_slice_inplace(acc, d_mon_pad);

            let dst_p = &mut sc.proj[s][sl][..proj_pad];
            if sl == act {
                dst_p.copy_from_slice(&w.proj_b_act_f[..proj_pad]);
            } else {
                dst_p.copy_from_slice(&w.proj_b_bench_f[..proj_pad]);
            }
            matvec_f32_add::<false>(dst_p, &sc.enc0[s][sl][..d_mon], &w.proj_t, proj_pad);
        }
    }

    let mut clean_mask = [[false; 3]; 3];
    prepare_dirty_pair_edges(state, info, rev_alive, shared, v10_lut, &mut sc.edge_f, &mut clean_mask);
    let act_idx = [state.active_idx(0), state.active_idx(1)];
    for a in 0..3 {
        if (rev_alive[0] & (1u8 << a)) == 0 {
            continue;
        }
        for e in 0..3 {
            if (rev_alive[1] & (1u8 << e)) == 0 {
                continue;
            }
            if clean_mask[a][e] {
                let vl = v10_lut.unwrap();
                let role = if a == act_idx[0] && e == act_idx[1] {
                    1.0f32
                } else if a == act_idx[0] || e == act_idx[1] {
                    0.5f32
                } else {
                    0.0f32
                };
                for &(s, i, j) in &[(0usize, a, e), (1usize, e, a)] {
                    sc.ue[s][i][j][..d_edge_pad]
                        .copy_from_slice(&vl.edge_ue_clean_f[s][i][j][..d_edge_pad]);
                    if role != 0.0 {
                        matvec_f32_add::<false>(
                            &mut sc.ue[s][i][j][..d_edge_pad],
                            &[role],
                            &w.edge_e_t[19 * d_edge_pad..20 * d_edge_pad],
                            d_edge_pad,
                        );
                    }
                }
            } else {
                for &(s, i, j) in &[(0usize, a, e), (1usize, e, a)] {
                    sc.ue[s][i][j][..d_edge_pad].copy_from_slice(&w.edge_e_b[..d_edge_pad]);
                    matvec_f32_add::<true>(
                        &mut sc.ue[s][i][j][..d_edge_pad],
                        &sc.edge_f[s][i][j],
                        &w.edge_e_t,
                        d_edge_pad,
                    );
                }
            }
        }
    }

    let mut n_b_side = [0usize; 2];
    let o1 = d_mon;
    let o2 = o1 + d_edge;
    let o3 = o2 + d_edge;
    let o4 = o3 + d_ally;

    for s in 0..2 {
        let opp = s ^ 1;
        let act = sc.f.active_idx[s] as usize;
        let opp_rev_cnt = rev_alive[opp].count_ones().max(1) as f32;
        let inv_opp_cnt = 1.0 / opp_rev_cnt;

        let mut act_alive = false;
        let mut b_enc = [[0.0f32; V10_MAX_D_MON]; 2];
        let mut n_b = 0usize;

        let opp_act = sc.f.active_idx[opp] as usize;
        let mut opp_order = [0usize; 3];
        let mut n_ord = 0usize;
        if (rev_alive[opp] & (1u8 << opp_act)) != 0 {
            opp_order[n_ord] = opp_act;
            n_ord += 1;
        }
        for sl in 0..3 {
            if sl != opp_act && (rev_alive[opp] & (1u8 << sl)) != 0 {
                opp_order[n_ord] = sl;
                n_ord += 1;
            }
        }

        for a in 0..3 {
            if (sc.f.alive_mask[s] & (1u8 << a)) == 0 {
                continue;
            }
            let mut fuse_in = [0.0f32; V10_MAX_D_MON + 2 * V10_MAX_D_EDGE + 2 * V10_MAX_D_ALLY];
            fuse_in[0..d_mon].copy_from_slice(&sc.enc0[s][a][..d_mon]);

            if (rev_alive[s] & (1u8 << a)) != 0 && n_ord > 0 {
                let mut e_vecs = [[0.0f32; V10_MAX_D_EDGE]; 3];
                for oi in 0..n_ord {
                    let e = opp_order[oi];
                    for d in 0..d_edge {
                        e_vecs[oi][d] =
                            sc.proj[s][a][d] + sc.proj[opp][e][o_ud + d] + sc.ue[s][a][e][d];
                    }
                    silu_slice_inplace(&mut e_vecs[oi], d_edge_pad);
                }
                if n_ord == 1 {
                    for d in 0..d_edge {
                        fuse_in[o1 + d] = e_vecs[0][d] * inv_opp_cnt;
                        fuse_in[o2 + d] = e_vecs[0][d];
                    }
                } else if n_ord == 2 {
                    for d in 0..d_edge {
                        fuse_in[o1 + d] = (e_vecs[0][d] + e_vecs[1][d]) * inv_opp_cnt;
                        fuse_in[o2 + d] = e_vecs[0][d].max(e_vecs[1][d]);
                    }
                } else {
                    for d in 0..d_edge {
                        fuse_in[o1 + d] =
                            ((e_vecs[1][d] + e_vecs[2][d]) + e_vecs[0][d]) * inv_opp_cnt;
                        fuse_in[o2 + d] = e_vecs[0][d].max(e_vecs[1][d].max(e_vecs[2][d]));
                    }
                }
            }

            let mut a_vecs = [[0.0f32; V10_MAX_D_ALLY]; 2];
            let mut n_a = 0usize;
            for b in 0..3 {
                if b == a || (sc.f.alive_mask[s] & (1u8 << b)) == 0 {
                    continue;
                }
                for d in 0..d_ally {
                    a_vecs[n_a][d] = sc.proj[s][a][o_aa + d] + sc.proj[s][b][o_ab + d];
                }
                silu_slice_inplace(&mut a_vecs[n_a], d_ally_pad);
                n_a += 1;
            }
            if n_a == 1 {
                fuse_in[o3..o3 + d_ally].copy_from_slice(&a_vecs[0][..d_ally]);
                fuse_in[o4..o4 + d_ally].copy_from_slice(&a_vecs[0][..d_ally]);
            } else if n_a == 2 {
                for d in 0..d_ally {
                    fuse_in[o3 + d] = a_vecs[0][d] + a_vecs[1][d];
                    fuse_in[o4 + d] = a_vecs[0][d].max(a_vecs[1][d]);
                }
            }

            let mut delta = [0.0f32; V10_MAX_D_MON];
            delta[..d_mon_pad].copy_from_slice(&w.mon_fuse_b[..d_mon_pad]);
            matvec_f32_add::<false>(
                &mut delta[..d_mon_pad],
                &fuse_in[..w.mon_fuse_in],
                &w.mon_fuse_t,
                d_mon_pad,
            );
            silu_slice_inplace(&mut delta, d_mon_pad);

            if a == act {
                act_alive = true;
                let dst = &mut sc.side_x[s][0..d_mon];
                for d in 0..d_mon {
                    dst[d] = sc.enc0[s][a][d] + delta[d];
                }
                layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
            } else {
                let dst = &mut b_enc[n_b][0..d_mon];
                for d in 0..d_mon {
                    dst[d] = sc.enc0[s][a][d] + delta[d];
                }
                layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
                n_b += 1;
            }
        }
        n_b_side[s] = n_b;

        let dst = &mut sc.side_x[s];
        if !act_alive {
            dst[0..d_mon].fill(0.0);
        }
        if n_b == 0 {
            dst[d_mon..3 * d_mon].fill(0.0);
        } else if n_b == 1 {
            dst[d_mon..2 * d_mon].copy_from_slice(&b_enc[0][..d_mon]);
            dst[2 * d_mon..3 * d_mon].copy_from_slice(&b_enc[0][..d_mon]);
        } else {
            for d in 0..d_mon {
                dst[d_mon + d] = b_enc[0][d] + b_enc[1][d];
                dst[2 * d_mon + d] = b_enc[0][d].max(b_enc[1][d]);
            }
        }
        dst[3 * d_mon..w.side_dim].copy_from_slice(&sc.f.field[s][..w.fld_f]);
    }

    let side_dim = w.side_dim;
    let h1 = w.h1;
    let h2 = w.h2;
    let h1_pad = w.h1_pad;
    let h2_pad = w.h2_pad;
    let max_nb = n_b_side[0].max(n_b_side[1]);

    let mut lin_acc = 0.0f64;
    for k in 0..side_dim {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        let d = s0 - s1;
        sc.xs[k] = s0 + s1;
        sc.xd[k] = d;
        lin_acc += (w.w_lin[k] as f64) * (d as f64);
    }

    let mut a_acc = [0.0f32; V10_MAX_H1];
    let mut d_acc = [0.0f32; V10_MAX_H1];
    let dense_end = if max_nb >= 2 { 3 * d_mon } else { d_mon };
    a_acc[..h1_pad].copy_from_slice(&w.b1_pad[..h1_pad]);
    matvec_f32_add::<false>(&mut a_acc[..h1_pad], &sc.xs[..dense_end], &w.w1_plus_t, h1_pad);
    matvec_f32_add::<false>(&mut d_acc[..h1_pad], &sc.xd[..dense_end], &w.w1_minus_t, h1_pad);
    if max_nb == 1 {
        matvec_f32_add::<false>(&mut a_acc[..h1_pad], &sc.xs[d_mon..2 * d_mon], &w.w1_plus_b1_t, h1_pad);
        matvec_f32_add::<false>(&mut d_acc[..h1_pad], &sc.xd[d_mon..2 * d_mon], &w.w1_minus_b1_t, h1_pad);
    }
    matvec_f32_add::<true>(
        &mut a_acc[..h1_pad],
        &sc.xs[3 * d_mon..side_dim],
        &w.w1_plus_t[3 * d_mon * h1_pad..],
        h1_pad,
    );
    matvec_f32_add::<true>(
        &mut d_acc[..h1_pad],
        &sc.xd[3 * d_mon..side_dim],
        &w.w1_minus_t[3 * d_mon * h1_pad..],
        h1_pad,
    );

    let mut h01 = [0.0f32; V10_MAX_H1];
    let mut h10 = [0.0f32; V10_MAX_H1];
    for r in 0..h1 {
        h01[r] = a_acc[r] + d_acc[r];
        h10[r] = a_acc[r] - d_acc[r];
    }
    silu_slice_inplace(&mut h01, h1_pad);
    silu_slice_inplace(&mut h10, h1_pad);

    let mut u01 = [0.0f32; V10_MAX_H2];
    let mut u10 = [0.0f32; V10_MAX_H2];
    u01[..h2_pad].copy_from_slice(&w.b2_pad[..h2_pad]);
    u10[..h2_pad].copy_from_slice(&w.b2_pad[..h2_pad]);
    matvec_f32_add::<false>(&mut u01[..h2_pad], &h01[..h1], &w.w2_t, h2_pad);
    matvec_f32_add::<false>(&mut u10[..h2_pad], &h10[..h1], &w.w2_t, h2_pad);
    silu_slice_inplace(&mut u01, h2_pad);
    silu_slice_inplace(&mut u10, h2_pad);

    let mut out01 = 0.0f64;
    let mut out10 = 0.0f64;
    for r in 0..h2 {
        let wo = w.w_out[r] as f64;
        out01 += wo * (u01[r] as f64);
        out10 += wo * (u10[r] as f64);
    }

    let raw_res = out01 - out10;
    let rm = (w.res_max as f64).max(1e-6);
    let res = rm * (raw_res / rm).tanh();
    let z = (w.base_scale as f64) * (sc.f.s0_logit as f64) + lin_acc + res;
    antisym_sigmoid(z)
}

/// Evaluate `V10` (`G2CV0003`) with optional `VnetWorldLut` (`0-ULP` antisym / bench-perm / unrev / LUT invariant).
pub fn eval_v10_with_lut(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    w: &V10Weights,
    lut: Option<&VnetWorldLut>,
) -> f64 {
    eval_v10_with_lut_phys(state, info, revealed_mask, w, lut, None)
}

#[inline]
pub(crate) fn eval_v10_with_lut_phys(
    state: &BattleState,
    info: &BattleStatic,
    revealed_mask: [u8; 2],
    w: &V10Weights,
    lut: Option<&VnetWorldLut>,
    precomp_phys: Option<(f64, f64, f64)>,
) -> f64 {
    let v10_lut = lut.and_then(|l| l.v10_lut.as_deref().filter(|vl| vl.weights_tag == w.weights_tag));
    V10_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        extract_vnet_features_into_shared(
            state,
            info,
            revealed_mask,
            lut,
            v10_lut.is_some(),
            precomp_phys,
            &mut sc.f,
            Some(&mut sc.shared),
        );
        let shared = sc.shared;
        #[cfg(target_arch = "aarch64")]
        if w.use_fp16 {
            return unsafe { eval_v10_inner_fp16(state, info, sc, &shared, w, lut, v10_lut) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return unsafe { eval_v10_inner_wasm(state, info, sc, &shared, w, lut, v10_lut) };
        }
        #[allow(unreachable_code)]
        eval_v10_inner_f32(state, info, sc, &shared, w, lut, v10_lut)
    })
}

/// Dedicated `0-ULP` clean Turn-0 `Preview Stage 1` kernel for `V10.5` on `aarch64` FP16.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn eval_v105_preview_clean_fp16(
    sc: &mut V10Scratch,
    w: &V10Weights,
    pc: &V105PreviewCache,
    p0: [usize; 3],
    p1: [usize; 3],
) -> f64 {
    use core::arch::aarch64::*;
    let d_mon = w.d_mon;
    let d_edge = w.d_edge;
    let d_ally = w.d_ally;
    let d_mon_pad = w.d_mon_pad;
    let o1 = d_mon;
    let o2 = o1 + d_edge;
    let o3 = o2 + d_edge;
    let o4 = o3 + d_ally;

    let picks = [p0, p1];
    let v_inv_3 = vdupq_n_f32(1.0f32 / 3.0f32);
    let mut fuse_x_rows = [std::ptr::null::<f32>(); 6];
    let mut fuse_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let fuse_init_rows = [w.mon_fuse_b_h.as_ptr(); 6];
    for s in 0..2 {
        let opp = s ^ 1;
        let re0 = picks[opp][0];
        let re1 = picks[opp][1];
        let re2 = picks[opp][2];
        for a in 0..3 {
            let r = s * 3 + a;
            let ra = picks[s][a];
            let fp = sc.fuse_in[r].as_mut_ptr();
            std::ptr::copy_nonoverlapping(pc.enc0[s][ra].as_ptr(), fp, d_mon);
            let (role0, role1) = if a == 0 { (2usize, 1usize) } else { (1usize, 0usize) };
            let p_va = pc.eh[s][ra][re0][role0].as_ptr();
            let p_vb0 = pc.eh[s][ra][re1][role1].as_ptr();
            let p_vb1 = pc.eh[s][ra][re2][role1].as_ptr();
            let p_em = fp.add(o1);
            let p_ex = fp.add(o2);
            let mut d = 0usize;
            while d + 4 <= d_edge {
                let va = vld1q_f32(p_va.add(d));
                let vb0 = vld1q_f32(p_vb0.add(d));
                let vb1 = vld1q_f32(p_vb1.add(d));
                vst1q_f32(p_em.add(d), vmulq_f32(vaddq_f32(vaddq_f32(vb0, vb1), va), v_inv_3));
                vst1q_f32(p_ex.add(d), vmaxq_f32(va, vmaxq_f32(vb0, vb1)));
                d += 4;
            }
            while d < d_edge {
                let va = *p_va.add(d);
                let vb0 = *p_vb0.add(d);
                let vb1 = *p_vb1.add(d);
                *p_em.add(d) = ((vb0 + vb1) + va) * (1.0f32 / 3.0f32);
                *p_ex.add(d) = va.max(vb0.max(vb1));
                d += 1;
            }
            let (b0, b0_act, b1, b1_act) = match a {
                0 => (1usize, 0usize, 2usize, 0usize),
                1 => (0usize, 1usize, 2usize, 0usize),
                _ => (0usize, 1usize, 1usize, 0usize),
            };
            let p_a0 = pc.ah[s][ra][picks[s][b0]][b0_act].as_ptr();
            let p_a1 = pc.ah[s][ra][picks[s][b1]][b1_act].as_ptr();
            let p_as = fp.add(o3);
            let p_ax = fp.add(o4);
            let mut d = 0usize;
            while d + 4 <= d_ally {
                let v0 = vld1q_f32(p_a0.add(d));
                let v1 = vld1q_f32(p_a1.add(d));
                vst1q_f32(p_as.add(d), vaddq_f32(v0, v1));
                vst1q_f32(p_ax.add(d), vmaxq_f32(v0, v1));
                d += 4;
            }
            while d < d_ally {
                let v0 = *p_a0.add(d);
                let v1 = *p_a1.add(d);
                *p_as.add(d) = v0 + v1;
                *p_ax.add(d) = v0.max(v1);
                d += 1;
            }
            fuse_x_rows[r] = fp;
            fuse_out_rows[r] = sc.delta[r].as_mut_ptr();
        }
    }
    fp16_gemm_tiled_batch(&w.mon_fuse_tiled, &fuse_x_rows, &fuse_init_rows, &fuse_out_rows, 6);

    let mut b_enc = [[[0.0f32; V10_MAX_D_MON]; 2]; 2];
    for s in 0..2 {
        for a in 0..3 {
            let r = s * 3 + a;
            let ra = picks[s][a];
            silu_slice_inplace(&mut sc.delta[r], d_mon_pad);
            let p_e0 = pc.enc0[s][ra].as_ptr();
            let p_dl = sc.delta[r].as_ptr();
            let dst = if a == 0 {
                &mut sc.side_x[s][0..d_mon]
            } else {
                &mut b_enc[s][a - 1][0..d_mon]
            };
            let pd = dst.as_mut_ptr();
            let mut d = 0usize;
            while d + 4 <= d_mon {
                vst1q_f32(pd.add(d), vaddq_f32(vld1q_f32(p_e0.add(d)), vld1q_f32(p_dl.add(d))));
                d += 4;
            }
            while d < d_mon {
                dst[d] = pc.enc0[s][ra][d] + sc.delta[r][d];
                d += 1;
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
        }
        let dst = &mut sc.side_x[s];
        let p0 = b_enc[s][0].as_ptr();
        let p1 = b_enc[s][1].as_ptr();
        let ps = dst.as_mut_ptr().add(d_mon);
        let pm = dst.as_mut_ptr().add(2 * d_mon);
        let mut d = 0usize;
        while d + 4 <= d_mon {
            let v0 = vld1q_f32(p0.add(d));
            let v1 = vld1q_f32(p1.add(d));
            vst1q_f32(ps.add(d), vaddq_f32(v0, v1));
            vst1q_f32(pm.add(d), vmaxq_f32(v0, v1));
            d += 4;
        }
        while d < d_mon {
            dst[d_mon + d] = b_enc[s][0][d] + b_enc[s][1][d];
            dst[2 * d_mon + d] = b_enc[s][0][d].max(b_enc[s][1][d]);
            d += 1;
        }
        std::ptr::copy_nonoverlapping(sc.f.field[s].as_ptr(), dst.as_mut_ptr().add(3 * d_mon), w.fld_f);
    }

    let side_dim = w.side_dim;
    let h1 = w.h1;
    let h2 = w.h2;
    let h1_pad = w.h1_pad;
    let h2_pad = w.h2_pad;
    let mon_end = 3 * d_mon;
    let mut lin_acc;
    {
        let p0 = sc.side_x[0].as_ptr();
        let p1 = sc.side_x[1].as_ptr();
        let pxs = sc.xs.as_mut_ptr();
        let pxd = sc.xd.as_mut_ptr();
        let pwl = w.w_lin.as_ptr();
        let mut vlin = vdupq_n_f64(0.0);
        let mut k = 0usize;
        while k + 4 <= mon_end {
            let v0 = vld1q_f32(p0.add(k));
            let v1 = vld1q_f32(p1.add(k));
            let vs = vaddq_f32(v0, v1);
            let vd = vsubq_f32(v0, v1);
            vst1q_f32(pxs.add(k), vs);
            vst1q_f32(pxd.add(k), vd);
            let wl = vld1q_f32(pwl.add(k));
            vlin = vfmaq_f64(vlin, vcvt_f64_f32(vget_low_f32(wl)), vcvt_f64_f32(vget_low_f32(vd)));
            vlin = vfmaq_f64(vlin, vcvt_f64_f32(vget_high_f32(wl)), vcvt_f64_f32(vget_high_f32(vd)));
            k += 4;
        }
        lin_acc = vaddvq_f64(vlin);
        while k < mon_end {
            let s0 = sc.side_x[0][k];
            let s1 = sc.side_x[1][k];
            let d = s0 - s1;
            sc.xs[k] = s0 + s1;
            sc.xd[k] = d;
            lin_acc += (w.w_lin[k] as f64) * (d as f64);
            k += 1;
        }
    }
    let mut a_h = [0u16; V10_MAX_H1];
    let mut d_h = [0u16; V10_MAX_H1];
    std::ptr::copy_nonoverlapping(w.b1_h.as_ptr(), a_h.as_mut_ptr(), h1_pad);
    fp16_gemv_add::<false>(a_h.as_mut_ptr(), &sc.xs[..mon_end], w.w1_plus_h.as_ptr(), h1_pad);
    fp16_gemv_add::<false>(d_h.as_mut_ptr(), &sc.xd[..mon_end], w.w1_minus_h.as_ptr(), h1_pad);
    let nv_h1 = h1_pad / 8;
    for k in mon_end..side_dim {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        if (s0.to_bits() | s1.to_bits()) == 0 {
            continue;
        }
        let sum = s0 + s1;
        let diff = s0 - s1;
        lin_acc += (w.w_lin[k] as f64) * (diff as f64);
        if sum != 0.0 {
            fp16_accum_1(a_h.as_mut_ptr(), w.w1_plus_h.as_ptr().add(k * h1_pad), sum, nv_h1);
        }
        if diff != 0.0 {
            fp16_accum_1(d_h.as_mut_ptr(), w.w1_minus_h.as_ptr().add(k * h1_pad), diff, nv_h1);
        }
    }
    let mut a_f = [0.0f32; V10_MAX_H1];
    let mut d_f = [0.0f32; V10_MAX_H1];
    fp16_vec_to_f32(a_h.as_ptr(), a_f.as_mut_ptr(), nv_h1);
    fp16_vec_to_f32(d_h.as_ptr(), d_f.as_mut_ptr(), nv_h1);
    let mut h01 = [0.0f32; V10_MAX_H1];
    let mut h10 = [0.0f32; V10_MAX_H1];
    let mut r = 0usize;
    while r < h1_pad {
        let va = vld1q_f32(a_f.as_ptr().add(r));
        let vd = vld1q_f32(d_f.as_ptr().add(r));
        vst1q_f32(h01.as_mut_ptr().add(r), silu_f32x4(vaddq_f32(va, vd)));
        vst1q_f32(h10.as_mut_ptr().add(r), silu_f32x4(vsubq_f32(va, vd)));
        r += 4;
    }
    let mut u01_h = [0u16; V10_MAX_H2];
    let mut u10_h = [0u16; V10_MAX_H2];
    std::ptr::copy_nonoverlapping(w.b2_h.as_ptr(), u01_h.as_mut_ptr(), h2_pad);
    std::ptr::copy_nonoverlapping(w.b2_h.as_ptr(), u10_h.as_mut_ptr(), h2_pad);
    fp16_gemv_add::<false>(u01_h.as_mut_ptr(), &h01[..h1], w.w2_h.as_ptr(), h2_pad);
    fp16_gemv_add::<false>(u10_h.as_mut_ptr(), &h10[..h1], w.w2_h.as_ptr(), h2_pad);
    let mut u01 = [0.0f32; V10_MAX_H2];
    let mut u10 = [0.0f32; V10_MAX_H2];
    fp16_vec_to_f32(u01_h.as_ptr(), u01.as_mut_ptr(), h2_pad / 8);
    fp16_vec_to_f32(u10_h.as_ptr(), u10.as_mut_ptr(), h2_pad / 8);
    silu_slice_inplace(&mut u01, h2_pad);
    silu_slice_inplace(&mut u10, h2_pad);
    let mut out01 = 0.0f64;
    let mut out10 = 0.0f64;
    for i in 0..h2 {
        let wo = w.w_out[i] as f64;
        out01 += wo * (u01[i] as f64);
        out10 += wo * (u10[i] as f64);
    }
    let raw_res = out01 - out10;
    let rm = (w.res_max as f64).max(1e-6);
    let res = rm * (raw_res / rm).tanh();
    let z = (w.base_scale as f64) * (sc.f.s0_logit as f64) + lin_acc + res;
    antisym_sigmoid(z)
}

/// Dedicated `0-ULP` clean Turn-0 `Preview Stage 1` kernel for `V10.5` on WASM `+simd128`
/// (kept separate from `eval_v10_inner_wasm` so V8 TurboFan compiles both with zero register spills!).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
unsafe fn eval_v105_preview_clean_wasm(
    sc: &mut V10Scratch,
    w: &V10Weights,
    pc: &V105PreviewCache,
    p0: [usize; 3],
    p1: [usize; 3],
) -> f64 {
    use core::arch::wasm32::*;
    let d_mon = w.d_mon;
    let d_edge = w.d_edge;
    let d_ally = w.d_ally;
    let d_mon_pad = w.d_mon_pad;
    let o1 = d_mon;
    let o2 = o1 + d_edge;
    let o3 = o2 + d_edge;
    let o4 = o3 + d_ally;

    let picks = [p0, p1];
    let v_inv_3 = f32x4_splat(1.0f32 / 3.0f32);
    let mut fuse_x_rows = [std::ptr::null::<f32>(); 6];
    let mut fuse_out_rows = [std::ptr::null_mut::<f32>(); 6];
    let fuse_init_rows = [w.mon_fuse_b.as_ptr(); 6];
    for s in 0..2 {
        let opp = s ^ 1;
        let re0 = picks[opp][0];
        let re1 = picks[opp][1];
        let re2 = picks[opp][2];
        for a in 0..3 {
            let r = s * 3 + a;
            let ra = picks[s][a];
            let fp = sc.fuse_in[r].as_mut_ptr();
            std::ptr::copy_nonoverlapping(pc.enc0[s][ra].as_ptr(), fp, d_mon);
            let (role0, role1) = if a == 0 { (2usize, 1usize) } else { (1usize, 0usize) };
            let p_va = pc.eh[s][ra][re0][role0].as_ptr();
            let p_vb0 = pc.eh[s][ra][re1][role1].as_ptr();
            let p_vb1 = pc.eh[s][ra][re2][role1].as_ptr();
            let p_em = fp.add(o1);
            let p_ex = fp.add(o2);
            let mut d = 0usize;
            while d + 4 <= d_edge {
                let va = v128_load(p_va.add(d) as *const v128);
                let vb0 = v128_load(p_vb0.add(d) as *const v128);
                let vb1 = v128_load(p_vb1.add(d) as *const v128);
                v128_store(p_em.add(d) as *mut v128, f32x4_mul(f32x4_add(f32x4_add(vb0, vb1), va), v_inv_3));
                v128_store(p_ex.add(d) as *mut v128, f32x4_max(va, f32x4_max(vb0, vb1)));
                d += 4;
            }
            while d < d_edge {
                let va = *p_va.add(d);
                let vb0 = *p_vb0.add(d);
                let vb1 = *p_vb1.add(d);
                *p_em.add(d) = ((vb0 + vb1) + va) * (1.0f32 / 3.0f32);
                *p_ex.add(d) = va.max(vb0.max(vb1));
                d += 1;
            }
            let (b0, b0_act, b1, b1_act) = match a {
                0 => (1usize, 0usize, 2usize, 0usize),
                1 => (0usize, 1usize, 2usize, 0usize),
                _ => (0usize, 1usize, 1usize, 0usize),
            };
            let p_a0 = pc.ah[s][ra][picks[s][b0]][b0_act].as_ptr();
            let p_a1 = pc.ah[s][ra][picks[s][b1]][b1_act].as_ptr();
            let p_as = fp.add(o3);
            let p_ax = fp.add(o4);
            let mut d = 0usize;
            while d + 4 <= d_ally {
                let v0 = v128_load(p_a0.add(d) as *const v128);
                let v1 = v128_load(p_a1.add(d) as *const v128);
                v128_store(p_as.add(d) as *mut v128, f32x4_add(v0, v1));
                v128_store(p_ax.add(d) as *mut v128, f32x4_max(v0, v1));
                d += 4;
            }
            while d < d_ally {
                let v0 = *p_a0.add(d);
                let v1 = *p_a1.add(d);
                *p_as.add(d) = v0 + v1;
                *p_ax.add(d) = v0.max(v1);
                d += 1;
            }
            fuse_x_rows[r] = fp;
            fuse_out_rows[r] = sc.delta[r].as_mut_ptr();
        }
    }
    wasm_q8_gemm_batch_k(&w.q_mon_fuse, w.mon_fuse_in, &fuse_x_rows, &fuse_init_rows, &fuse_out_rows, 6);

    let mut b_enc = [[[0.0f32; V10_MAX_D_MON]; 2]; 2];
    for s in 0..2 {
        for a in 0..3 {
            let r = s * 3 + a;
            let ra = picks[s][a];
            silu_slice_inplace(&mut sc.delta[r], d_mon_pad);
            let p_e0 = pc.enc0[s][ra].as_ptr();
            let p_dl = sc.delta[r].as_ptr();
            let dst = if a == 0 {
                &mut sc.side_x[s][0..d_mon]
            } else {
                &mut b_enc[s][a - 1][0..d_mon]
            };
            let pd = dst.as_mut_ptr();
            let mut d = 0usize;
            while d + 4 <= d_mon {
                v128_store(
                    pd.add(d) as *mut v128,
                    f32x4_add(v128_load(p_e0.add(d) as *const v128), v128_load(p_dl.add(d) as *const v128)),
                );
                d += 4;
            }
            while d < d_mon {
                dst[d] = pc.enc0[s][ra][d] + sc.delta[r][d];
                d += 1;
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
        }
        let dst = &mut sc.side_x[s];
        let p0 = b_enc[s][0].as_ptr();
        let p1 = b_enc[s][1].as_ptr();
        let ps = dst.as_mut_ptr().add(d_mon);
        let pm = dst.as_mut_ptr().add(2 * d_mon);
        let mut d = 0usize;
        while d + 4 <= d_mon {
            let v0 = v128_load(p0.add(d) as *const v128);
            let v1 = v128_load(p1.add(d) as *const v128);
            v128_store(ps.add(d) as *mut v128, f32x4_add(v0, v1));
            v128_store(pm.add(d) as *mut v128, f32x4_max(v0, v1));
            d += 4;
        }
        while d < d_mon {
            dst[d_mon + d] = b_enc[s][0][d] + b_enc[s][1][d];
            dst[2 * d_mon + d] = b_enc[s][0][d].max(b_enc[s][1][d]);
            d += 1;
        }
        std::ptr::copy_nonoverlapping(sc.f.field[s].as_ptr(), dst.as_mut_ptr().add(3 * d_mon), w.fld_f);
    }

    let side_dim = w.side_dim;
    let h1 = w.h1;
    let h2 = w.h2;
    let h1_pad = w.h1_pad;
    let h2_pad = w.h2_pad;
    let mon_end = 3 * d_mon;
    let mut lin_acc;
    {
        let p0 = sc.side_x[0].as_ptr();
        let p1 = sc.side_x[1].as_ptr();
        let pxs = sc.xs.as_mut_ptr();
        let pxd = sc.xd.as_mut_ptr();
        let pwl = w.w_lin.as_ptr();
        let mut vlin = f64x2_splat(0.0);
        let mut k = 0usize;
        while k + 4 <= mon_end {
            let v0 = v128_load(p0.add(k) as *const v128);
            let v1 = v128_load(p1.add(k) as *const v128);
            let vs = f32x4_add(v0, v1);
            let vd = f32x4_sub(v0, v1);
            v128_store(pxs.add(k) as *mut v128, vs);
            v128_store(pxd.add(k) as *mut v128, vd);
            let wl = v128_load(pwl.add(k) as *const v128);
            let dl = f64x2_promote_low_f32x4(vd);
            let wll = f64x2_promote_low_f32x4(wl);
            let dh = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(vd, vd));
            let wlh = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(wl, wl));
            vlin = f64x2_add(vlin, f64x2_mul(wll, dl));
            vlin = f64x2_add(vlin, f64x2_mul(wlh, dh));
            k += 4;
        }
        lin_acc = f64x2_extract_lane::<0>(vlin) + f64x2_extract_lane::<1>(vlin);
        while k < mon_end {
            let s0 = sc.side_x[0][k];
            let s1 = sc.side_x[1][k];
            let d = s0 - s1;
            sc.xs[k] = s0 + s1;
            sc.xd[k] = d;
            lin_acc += (w.w_lin[k] as f64) * (d as f64);
            k += 1;
        }
    }

    let mut a_acc_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let mut d_acc_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let a_acc = &mut *a_acc_u.as_mut_ptr();
    let d_acc = &mut *d_acc_u.as_mut_ptr();
    {
        let x1_p = [sc.xs.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let x1_m = [sc.xd.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let init_b1 = [w.b1_pad.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
        let null_init = [std::ptr::null::<f32>(); 6];
        let out_a = [a_acc.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
        let out_d = [d_acc.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
        wasm_q8_gemm_batch_k(&w.q_w1_plus_mon, mon_end, &x1_p, &init_b1, &out_a, 1);
        wasm_q8_gemm_batch_k(&w.q_w1_minus_mon, mon_end, &x1_m, &null_init, &out_d, 1);
    }

    let ap = a_acc.as_mut_ptr();
    let dp = d_acc.as_mut_ptr();
    let wp_base = w.w1_plus_t.as_ptr();
    let wm_base = w.w1_minus_t.as_ptr();
    for k in mon_end..side_dim {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        if (s0.to_bits() | s1.to_bits()) == 0 {
            continue;
        }
        let sum = s0 + s1;
        let diff = s0 - s1;
        lin_acc += (w.w_lin[k] as f64) * (diff as f64);
        if sum != 0.0 {
            let vs = f32x4_splat(sum);
            let row = wp_base.add(k * h1_pad);
            let mut off = 0usize;
            while off < h1_pad {
                let a = v128_load(ap.add(off) as *const v128);
                let wv = v128_load(row.add(off) as *const v128);
                v128_store(ap.add(off) as *mut v128, f32x4_add(a, f32x4_mul(wv, vs)));
                off += 4;
            }
        }
        if diff != 0.0 {
            let vd = f32x4_splat(diff);
            let row = wm_base.add(k * h1_pad);
            let mut off = 0usize;
            while off < h1_pad {
                let a = v128_load(dp.add(off) as *const v128);
                let wv = v128_load(row.add(off) as *const v128);
                v128_store(dp.add(off) as *mut v128, f32x4_add(a, f32x4_mul(wv, vd)));
                off += 4;
            }
        }
    }

    let mut h01_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let mut h10_u = MaybeUninit::<[f32; V10_MAX_H1]>::uninit();
    let h01 = &mut *h01_u.as_mut_ptr();
    let h10 = &mut *h10_u.as_mut_ptr();
    let mut r = 0usize;
    while r < h1_pad {
        let va = v128_load(a_acc.as_ptr().add(r) as *const v128);
        let vd = v128_load(d_acc.as_ptr().add(r) as *const v128);
        v128_store(h01.as_mut_ptr().add(r) as *mut v128, silu_f32x4(f32x4_add(va, vd)));
        v128_store(h10.as_mut_ptr().add(r) as *mut v128, silu_f32x4(f32x4_sub(va, vd)));
        r += 4;
    }

    let mut u01_u = MaybeUninit::<[f32; V10_MAX_H2]>::uninit();
    let mut u10_u = MaybeUninit::<[f32; V10_MAX_H2]>::uninit();
    let u01 = &mut *u01_u.as_mut_ptr();
    let u10 = &mut *u10_u.as_mut_ptr();
    let w2_x = [h01.as_ptr(), h10.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let w2_init = [w.b2_pad.as_ptr(), w.b2_pad.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()];
    let w2_out = [u01.as_mut_ptr(), u10.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()];
    wasm_q8_gemm_batch_k(&w.q_w2, h1, &w2_x, &w2_init, &w2_out, 2);
    silu_slice_inplace(u01, h2_pad);
    silu_slice_inplace(u10, h2_pad);

    let mut out01 = 0.0f64;
    let mut out10 = 0.0f64;
    for i in 0..h2 {
        let wo = w.w_out[i] as f64;
        out01 += wo * (u01[i] as f64);
        out10 += wo * (u10[i] as f64);
    }
    let raw_res = out01 - out10;
    let rm = (w.res_max as f64).max(1e-6);
    let res = rm * (raw_res / rm).tanh();
    let z = (w.base_scale as f64) * (sc.f.s0_logit as f64) + lin_acc + res;
    antisym_sigmoid(z)
}

#[allow(dead_code)]
fn eval_v105_preview_clean_f32(
    sc: &mut V10Scratch,
    w: &V10Weights,
    pc: &V105PreviewCache,
    p0: [usize; 3],
    p1: [usize; 3],
) -> f64 {
    let d_mon = w.d_mon;
    let d_edge = w.d_edge;
    let d_ally = w.d_ally;
    let d_mon_pad = w.d_mon_pad;
    let o1 = d_mon;
    let o2 = o1 + d_edge;
    let o3 = o2 + d_edge;
    let o4 = o3 + d_ally;
    let picks = [p0, p1];

    for s in 0..2 {
        let opp = s ^ 1;
        let mut b_enc = [[0.0f32; V10_MAX_D_MON]; 2];
        for a in 0..3 {
            let ra = picks[s][a];
            let mut fuse_in = [0.0f32; V10_MAX_D_MON + 2 * V10_MAX_D_EDGE + 2 * V10_MAX_D_ALLY];
            fuse_in[0..d_mon].copy_from_slice(&pc.enc0[s][ra][..d_mon]);
            let (role0, role1) = if a == 0 { (2usize, 1usize) } else { (1usize, 0usize) };
            let eh0 = &pc.eh[s][ra][picks[opp][0]][role0];
            let eh1 = &pc.eh[s][ra][picks[opp][1]][role1];
            let eh2 = &pc.eh[s][ra][picks[opp][2]][role1];
            for d in 0..d_edge {
                fuse_in[o1 + d] = ((eh1[d] + eh2[d]) + eh0[d]) * (1.0f32 / 3.0f32);
                fuse_in[o2 + d] = eh0[d].max(eh1[d].max(eh2[d]));
            }
            let (b0, b0_act, b1, b1_act) = match a {
                0 => (1usize, 0usize, 2usize, 0usize),
                1 => (0usize, 1usize, 2usize, 0usize),
                _ => (0usize, 1usize, 1usize, 0usize),
            };
            let ah0 = &pc.ah[s][ra][picks[s][b0]][b0_act];
            let ah1 = &pc.ah[s][ra][picks[s][b1]][b1_act];
            for d in 0..d_ally {
                fuse_in[o3 + d] = ah0[d] + ah1[d];
                fuse_in[o4 + d] = ah0[d].max(ah1[d]);
            }
            let mut delta = [0.0f32; V10_MAX_D_MON];
            delta[..d_mon_pad].copy_from_slice(&w.mon_fuse_b[..d_mon_pad]);
            matvec_f32_add::<false>(&mut delta[..d_mon_pad], &fuse_in[..w.mon_fuse_in], &w.mon_fuse_t, d_mon_pad);
            silu_slice_inplace(&mut delta, d_mon_pad);
            let dst = if a == 0 {
                &mut sc.side_x[s][0..d_mon]
            } else {
                &mut b_enc[a - 1][0..d_mon]
            };
            for d in 0..d_mon {
                dst[d] = pc.enc0[s][ra][d] + delta[d];
            }
            layer_norm_inplace(dst, &w.mon_norm_w, &w.mon_norm_b, d_mon);
        }
        let dst = &mut sc.side_x[s];
        for d in 0..d_mon {
            dst[d_mon + d] = b_enc[0][d] + b_enc[1][d];
            dst[2 * d_mon + d] = b_enc[0][d].max(b_enc[1][d]);
        }
        dst[3 * d_mon..w.side_dim].copy_from_slice(&sc.f.field[s][..w.fld_f]);
    }

    let side_dim = w.side_dim;
    let h1 = w.h1;
    let h2 = w.h2;
    let h1_pad = w.h1_pad;
    let h2_pad = w.h2_pad;
    let mut lin_acc = 0.0f64;
    for k in 0..side_dim {
        let s0 = sc.side_x[0][k];
        let s1 = sc.side_x[1][k];
        let d = s0 - s1;
        sc.xs[k] = s0 + s1;
        sc.xd[k] = d;
        lin_acc += (w.w_lin[k] as f64) * (d as f64);
    }
    let mut a_acc = [0.0f32; V10_MAX_H1];
    let mut d_acc = [0.0f32; V10_MAX_H1];
    a_acc[..h1_pad].copy_from_slice(&w.b1_pad[..h1_pad]);
    matvec_f32_add::<false>(&mut a_acc[..h1_pad], &sc.xs[..3 * d_mon], &w.w1_plus_t, h1_pad);
    matvec_f32_add::<false>(&mut d_acc[..h1_pad], &sc.xd[..3 * d_mon], &w.w1_minus_t, h1_pad);
    matvec_f32_add::<true>(&mut a_acc[..h1_pad], &sc.xs[3 * d_mon..side_dim], &w.w1_plus_t[3 * d_mon * h1_pad..], h1_pad);
    matvec_f32_add::<true>(&mut d_acc[..h1_pad], &sc.xd[3 * d_mon..side_dim], &w.w1_minus_t[3 * d_mon * h1_pad..], h1_pad);
    let mut h01 = [0.0f32; V10_MAX_H1];
    let mut h10 = [0.0f32; V10_MAX_H1];
    for r in 0..h1 {
        h01[r] = a_acc[r] + d_acc[r];
        h10[r] = a_acc[r] - d_acc[r];
    }
    silu_slice_inplace(&mut h01, h1_pad);
    silu_slice_inplace(&mut h10, h1_pad);
    let mut u01 = [0.0f32; V10_MAX_H2];
    let mut u10 = [0.0f32; V10_MAX_H2];
    u01[..h2_pad].copy_from_slice(&w.b2_pad[..h2_pad]);
    u10[..h2_pad].copy_from_slice(&w.b2_pad[..h2_pad]);
    matvec_f32_add::<false>(&mut u01[..h2_pad], &h01[..h1], &w.w2_t, h2_pad);
    matvec_f32_add::<false>(&mut u10[..h2_pad], &h10[..h1], &w.w2_t, h2_pad);
    silu_slice_inplace(&mut u01, h2_pad);
    silu_slice_inplace(&mut u10, h2_pad);
    let mut out01 = 0.0f64;
    let mut out10 = 0.0f64;
    for r in 0..h2 {
        let wo = w.w_out[r] as f64;
        out01 += wo * (u01[r] as f64);
        out10 += wo * (u10[r] as f64);
    }
    let raw_res = out01 - out10;
    let rm = (w.res_max as f64).max(1e-6);
    let res = rm * (raw_res / rm).tanh();
    let z = (w.base_scale as f64) * (sc.f.s0_logit as f64) + lin_acc + res;
    antisym_sigmoid(z)
}

/// Exact `0-ULP` clean Turn-0 `Preview Stage 1` evaluator for `V10.5` (`V105PreviewCache`).
#[inline]
pub(crate) fn eval_v105_preview_clean(
    state: &BattleState,
    _info: &BattleStatic,
    w: &V10Weights,
    lut: &VnetWorldLut,
    precomp_phys: (f64, f64, f64),
    pc: &V105PreviewCache,
    p0: [usize; 3],
    p1: [usize; 3],
) -> f64 {
    V10_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        extract_vnet_field_clean_t0(state.turn(), lut, precomp_phys, &mut sc.f);
        #[cfg(target_arch = "aarch64")]
        if w.use_fp16 {
            return unsafe { eval_v105_preview_clean_fp16(sc, w, pc, p0, p1) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return unsafe { eval_v105_preview_clean_wasm(sc, w, pc, p0, p1) };
        }
        #[allow(unreachable_code)]
        eval_v105_preview_clean_f32(sc, w, pc, p0, p1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leaf_net::{eval_vnet_with_weights, eval_vnet_with_weights_lut, VnetWeights};
    use crate::physics::{swap_battle_sides, swap_bench_slots};
    use crate::preview::PreviewLut6x6;
    use gen2_castle_engine::dex_data::{
        move_from_name, species_from_name, ITEM_LEFTOVERS, ITEM_NONE, TYPE_DARK,
    };
    use gen2_castle_engine::{BattleState, BattleStatic, MonStatic};

    fn make_dummy_v10_bytes() -> Vec<u8> {
        let (d_mon, d_edge, d_ally, d_ex, d_mv, h1, h2) =
            (40u32, 16u32, 16u32, 32u32, 20u32, 64u32, 32u32);
        let mut buf = Vec::new();
        buf.extend_from_slice(&WEIGHT_MAGIC_G2C_V3);
        for v in [
            d_mon,
            d_edge,
            d_ally,
            d_ex,
            d_mv,
            h1,
            h2,
            MON_FEATS as u32,
            FIELD_FEATS as u32,
            V10_EDGE_FEATS as u32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        buf.extend_from_slice(&3.5f32.to_le_bytes());

        let ex_mon_in = 47 + 2 * d_mv as usize;
        let mon_fuse_in = d_mon as usize + 2 * d_edge as usize + 2 * d_ally as usize;
        let side_dim = 3 * d_mon as usize + FIELD_FEATS;
        let n_floats = V10_VOCAB_TYPE * 6
            + V10_VOCAB_SLP * 6
            + V10_VOCAB_EFF * 8
            + V10_VOCAB_SEC * 4
            + (d_mv as usize) * V10_MV_IN
            + (d_mv as usize)
            + (d_ex as usize) * ex_mon_in
            + (d_ex as usize) * 3
            + (d_mon as usize) * (MON_FEATS + d_ex as usize)
            + (d_mon as usize) * 2
            + (d_edge as usize) * (V10_EDGE_FEATS + 2 * d_mon as usize)
            + (d_edge as usize)
            + (d_ally as usize) * (2 * d_mon as usize)
            + (d_ally as usize) * 2
            + (d_mon as usize) * mon_fuse_in
            + (d_mon as usize) * 3
            + 2 * (h1 as usize) * side_dim
            + (h1 as usize)
            + (h2 as usize) * (h1 as usize)
            + (h2 as usize) * 2
            + side_dim;

        let mut x: u64 = 0x1234_5678_9ABC_DEF0;
        for _ in 0..n_floats {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((x >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.25;
            buf.extend_from_slice(&f.to_le_bytes());
        }
        buf
    }

    fn mk_mon(sp: &str, mvs: [&str; 4], item: u8) -> MonStatic {
        MonStatic::new(
            species_from_name(sp).unwrap(),
            50,
            200,
            [140, 120, 130, 125, 110],
            [
                move_from_name(mvs[0]).unwrap(),
                move_from_name(mvs[1]).unwrap(),
                move_from_name(mvs[2]).unwrap(),
                move_from_name(mvs[3]).unwrap(),
            ],
            item,
            1,
            TYPE_DARK,
            70,
            255,
        )
    }

    #[test]
    fn v10_0ulp_antisym_bench_perm_unrev_lut_and_preview_slice() {
        let w = VnetWeights::from_bytes(&make_dummy_v10_bytes()).expect("parse G2CV0003");
        assert!(w.v10.is_some());
        let r0 = [
            mk_mon("Snorlax", ["Body Slam", "Earthquake", "Rest", "Curse"], ITEM_LEFTOVERS),
            mk_mon("Zapdos", ["Thunderbolt", "Hidden Power", "Rest", "Sleep Talk"], ITEM_LEFTOVERS),
            mk_mon("Starmie", ["Surf", "Ice Beam", "Recover", "Thunder Wave"], ITEM_NONE),
            mk_mon("Marowak", ["Earthquake", "Rock Slide", "Swords Dance", "Hidden Power"], ITEM_NONE),
            mk_mon("Gengar", ["Thunderbolt", "Ice Punch", "Explosion", "Hypnosis"], ITEM_NONE),
            mk_mon("Raikou", ["Thunderbolt", "Crunch", "Rest", "Sleep Talk"], ITEM_LEFTOVERS),
        ];
        let r1 = [
            mk_mon("Suicune", ["Surf", "Ice Beam", "Rest", "Sleep Talk"], ITEM_LEFTOVERS),
            mk_mon("Jolteon", ["Thunderbolt", "Hidden Power", "Baton Pass", "Agility"], ITEM_NONE),
            mk_mon("Exeggutor", ["Psychic", "Giga Drain", "Sleep Powder", "Explosion"], ITEM_NONE),
            mk_mon("Skarmory", ["Drill Peck", "Whirlwind", "Rest", "Curse"], ITEM_LEFTOVERS),
            mk_mon("Blissey", ["Seismic Toss", "Soft-Boiled", "Heal Bell", "Toxic"], ITEM_LEFTOVERS),
            mk_mon("Tyranitar", ["Rock Slide", "Crunch", "Earthquake", "Pursuit"], ITEM_LEFTOVERS),
        ];
        let info = BattleStatic::from_rosters(&r0, [0, 2, 4], &r1, [1, 3, 5]);
        let mut st = BattleState::new(&info);
        st.mons[0][0].set_hp(143);
        st.mons[1][1].set_hp(97);
        st.mons[0][2].set_status(Status::Slp);
        st.mons[0][2].set_sleep_turns(2);
        st.mons[1][0].pp[0] = 2;
        st.set_last_move_slot(0, 1);

        let lut = VnetWorldLut::new_with_weights(&info, &w);
        let v = eval_vnet_with_weights(&st, &info, [0b111, 0b111], &w);
        let vl = eval_vnet_with_weights_lut(&st, &info, [0b111, 0b111], &w, Some(&lut));
        assert_eq!(v.to_bits(), vl.to_bits(), "V10 LUT parity mismatch");

        let (sw_s, sw_i) = swap_battle_sides(&st, &info);
        assert_eq!(
            eval_vnet_with_weights(&sw_s, &sw_i, [0b111, 0b111], &w).to_bits(),
            (1.0 - v).to_bits(),
            "V10 0-ULP antisymmetry mismatch"
        );

        let (b0_s, b0_i) = swap_bench_slots(&st, &info, 0);
        let (b1_s, b1_i) = swap_bench_slots(&st, &info, 1);
        assert_eq!(eval_vnet_with_weights(&b0_s, &b0_i, [0b111, 0b111], &w).to_bits(), v.to_bits());
        assert_eq!(eval_vnet_with_weights(&b1_s, &b1_i, [0b111, 0b111], &w).to_bits(), v.to_bits());

        // Unrevealed bench invariance
        let mask = [0b001, 0b001];
        let vm = eval_vnet_with_weights(&st, &info, mask, &w);
        let mut ms = st;
        let mut mt = info.teams;
        mt[0][1] = r0[3];
        mt[1][2] = r1[4];
        ms.mons[0][1].set_hp(10);
        ms.mons[1][2].set_status(Status::Frz);
        let mi = BattleStatic::new(mt[0], mt[1]);
        assert_eq!(eval_vnet_with_weights(&ms, &mi, mask, &w).to_bits(), vm.to_bits());

        // PreviewLut6x6 slice 0-ULP parity
        let plut = PreviewLut6x6::build(&r0, &r1, Some(&w));
        let sl_lut = plut.slice([0, 2, 4], [1, 3, 5]);
        assert_eq!(
            eval_vnet_with_weights_lut(&st, &info, [0b111, 0b111], &w, Some(&sl_lut)).to_bits(),
            v.to_bits(),
            "V10 PreviewLut6x6 slice mismatch"
        );

        // Compact G2CH0003 (FP16 payload) round-trip + 0-ULP invariants + close parity
        let raw_f32 = make_dummy_v10_bytes();
        let raw_f16 = pack_v10_f16(&raw_f32).expect("pack G2CH0003");
        assert_eq!(raw_f16.len(), 56 + (raw_f32.len() - 56) / 2);
        let w16 = VnetWeights::from_bytes(&raw_f16).expect("parse G2CH0003");
        let lut16 = VnetWorldLut::new_with_weights(&info, &w16);
        let v16 = eval_vnet_with_weights(&st, &info, [0b111, 0b111], &w16);
        let v16_l = eval_vnet_with_weights_lut(&st, &info, [0b111, 0b111], &w16, Some(&lut16));
        assert_eq!(v16.to_bits(), v16_l.to_bits(), "G2CH0003 LUT parity mismatch");
        assert_eq!(
            eval_vnet_with_weights(&sw_s, &sw_i, [0b111, 0b111], &w16).to_bits(),
            (1.0 - v16).to_bits(),
            "G2CH0003 0-ULP antisymmetry mismatch"
        );
        assert!((v16 - v).abs() < 1e-3, "G2CH0003 parity drift too large: {} vs {}", v16, v);
    }

    fn make_dummy_v105_bytes() -> Vec<u8> {
        let (d_mon, d_edge, d_ally, d_ex, d_mv, h1, h2) =
            (32u32, 16u32, 16u32, 24u32, 16u32, 56u32, 24u32);
        let mut buf = Vec::new();
        buf.extend_from_slice(&WEIGHT_MAGIC_G2C_V3);
        for v in [d_mon, d_edge, d_ally, d_ex, d_mv, h1, h2, MON_SELF_FEATS as u32, FIELD_FEATS as u32, V10_EDGE_FEATS as u32] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        buf.extend_from_slice(&3.0f32.to_le_bytes());
        let ex_mon_in = 47 + 2 * d_mv as usize;
        let mon_fuse_in = d_mon as usize + 2 * d_edge as usize + 2 * d_ally as usize;
        let side_dim = 3 * d_mon as usize + FIELD_FEATS;
        let n_floats = V10_VOCAB_TYPE * 6 + V10_VOCAB_SLP * 6 + V10_VOCAB_EFF * 8 + V10_VOCAB_SEC * 4
            + (d_mv as usize) * V10_MV_IN + (d_mv as usize)
            + (d_ex as usize) * ex_mon_in + (d_ex as usize) * 3
            + (d_mon as usize) * (MON_SELF_FEATS + d_ex as usize) + (d_mon as usize) * 2
            + (d_edge as usize) * (V10_EDGE_FEATS + 2 * d_mon as usize) + (d_edge as usize)
            + (d_ally as usize) * (2 * d_mon as usize) + (d_ally as usize) * 2
            + (d_mon as usize) * mon_fuse_in + (d_mon as usize) * 3
            + 2 * (h1 as usize) * side_dim + (h1 as usize)
            + (h2 as usize) * (h1 as usize) + (h2 as usize) * 2 + side_dim;
        let mut x: u64 = 0x55AA_1234_9ABC_DEF0;
        for _ in 0..n_floats {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((x >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.25;
            buf.extend_from_slice(&f.to_le_bytes());
        }
        buf
    }

    #[test]
    fn v105_0ulp_all_invariants_root_bench_cache_and_preview_fast() {
        let w = VnetWeights::from_bytes(&make_dummy_v105_bytes()).expect("parse V10.5");
        let v10 = w.v10.as_deref().expect("v10 present");
        assert!(v10.self_only_mon);
        assert_eq!(v10.dyn_len, 7);

        let r0 = [
            mk_mon("Snorlax", ["Body Slam", "Earthquake", "Rest", "Curse"], ITEM_LEFTOVERS),
            mk_mon("Zapdos", ["Thunderbolt", "Hidden Power", "Rest", "Sleep Talk"], ITEM_LEFTOVERS),
            mk_mon("Starmie", ["Surf", "Ice Beam", "Recover", "Thunder Wave"], ITEM_NONE),
            mk_mon("Marowak", ["Earthquake", "Rock Slide", "Swords Dance", "Hidden Power"], ITEM_NONE),
            mk_mon("Gengar", ["Thunderbolt", "Ice Punch", "Explosion", "Hypnosis"], ITEM_NONE),
            mk_mon("Raikou", ["Thunderbolt", "Crunch", "Rest", "Sleep Talk"], ITEM_LEFTOVERS),
        ];
        let r1 = [
            mk_mon("Suicune", ["Surf", "Ice Beam", "Rest", "Sleep Talk"], ITEM_LEFTOVERS),
            mk_mon("Jolteon", ["Thunderbolt", "Hidden Power", "Baton Pass", "Agility"], ITEM_NONE),
            mk_mon("Exeggutor", ["Psychic", "Giga Drain", "Sleep Powder", "Explosion"], ITEM_NONE),
            mk_mon("Skarmory", ["Drill Peck", "Whirlwind", "Rest", "Curse"], ITEM_LEFTOVERS),
            mk_mon("Blissey", ["Seismic Toss", "Soft-Boiled", "Heal Bell", "Toxic"], ITEM_LEFTOVERS),
            mk_mon("Tyranitar", ["Rock Slide", "Crunch", "Earthquake", "Pursuit"], ITEM_LEFTOVERS),
        ];
        let info = BattleStatic::from_rosters(&r0, [0, 2, 4], &r1, [1, 3, 5]);

        let st_clean = BattleState::new(&info);
        let lut_clean = VnetWorldLut::new_with_weights(&info, &w);
        let v_clean = eval_vnet_with_weights(&st_clean, &info, [0b111, 0b111], &w);
        let v_clean_l = eval_vnet_with_weights_lut(&st_clean, &info, [0b111, 0b111], &w, Some(&lut_clean));
        assert_eq!(v_clean.to_bits(), v_clean_l.to_bits(), "V10.5 clean Turn-0 LUT mismatch");

        let mut root_st = BattleState::new(&info);
        root_st.mons[0][0].set_hp(143);
        root_st.mons[0][2].set_status(Status::Slp);
        root_st.mons[0][2].set_sleep_turns(2);
        root_st.mons[1][1].set_hp(97);
        root_st.mons[1][1].set_status(Status::Par);
        root_st.mons[1][1].pp[0] = 2;
        root_st.set_spikes(0, true);
        root_st.set_spikes(1, true);
        root_st.set_last_move_slot(0, 1);

        let mut lut_cached = VnetWorldLut::new_with_weights(&info, &w);
        lut_cached.prime_v10_root_bench_cache(&root_st, &info, &w);

        let mut child_st = root_st;
        child_st.mons[0][0].set_hp(88);
        child_st.mons[1][0].set_hp(120);
        child_st.set_boost(0, stat_idx::SPE, 2);
        let mut switched_st = child_st;
        switched_st.set_active_idx(0, 1);
        let mut switched_root_st = root_st;
        switched_root_st.set_active_idx(0, 1);
        let mut despiked_st = root_st;
        despiked_st.set_spikes(0, false);

        for (tag, s_ref) in [
            ("root", &root_st),
            ("child", &child_st),
            ("switched", &switched_st),
            ("switched_root", &switched_root_st),
            ("despiked", &despiked_st),
        ] {
            let v_ref = eval_vnet_with_weights(s_ref, &info, [0b111, 0b111], &w);
            let v_lut = eval_vnet_with_weights_lut(s_ref, &info, [0b111, 0b111], &w, Some(&lut_cached));
            assert_eq!(v_ref.to_bits(), v_lut.to_bits(), "V10.5 RootBenchCache mismatch at {tag}");
            let mask = [0b011, 0b101];
            let vm_ref = eval_vnet_with_weights(s_ref, &info, mask, &w);
            let vm_lut = eval_vnet_with_weights_lut(s_ref, &info, mask, &w, Some(&lut_cached));
            assert_eq!(vm_ref.to_bits(), vm_lut.to_bits(), "V10.5 masked cache mismatch at {tag}");
        }

        let (sw_s, sw_i) = swap_battle_sides(&root_st, &info);
        let v_root = eval_vnet_with_weights(&root_st, &info, [0b111, 0b111], &w);
        assert_eq!(
            eval_vnet_with_weights(&sw_s, &sw_i, [0b111, 0b111], &w).to_bits(),
            (1.0 - v_root).to_bits(),
            "V10.5 0-ULP antisymmetry mismatch"
        );
        let (b0_s, b0_i) = swap_bench_slots(&root_st, &info, 0);
        let (b1_s, b1_i) = swap_bench_slots(&root_st, &info, 1);
        assert_eq!(eval_vnet_with_weights(&b0_s, &b0_i, [0b111, 0b111], &w).to_bits(), v_root.to_bits());
        assert_eq!(eval_vnet_with_weights(&b1_s, &b1_i, [0b111, 0b111], &w).to_bits(), v_root.to_bits());

        let plut = PreviewLut6x6::build(&r0, &r1, Some(&w));
        let pc = V105PreviewCache::build(
            &[
                [
                    VnetWorldLut::new_with_weights(&BattleStatic::new([r0[0], r0[1], r0[2]], [r1[0], r1[1], r1[2]]), &w),
                    VnetWorldLut::new_with_weights(&BattleStatic::new([r0[0], r0[1], r0[2]], [r1[3], r1[4], r1[5]]), &w),
                ],
                [
                    VnetWorldLut::new_with_weights(&BattleStatic::new([r0[3], r0[4], r0[5]], [r1[0], r1[1], r1[2]]), &w),
                    VnetWorldLut::new_with_weights(&BattleStatic::new([r0[3], r0[4], r0[5]], [r1[3], r1[4], r1[5]]), &w),
                ],
            ],
            v10,
        );
        let mut lut_buf = plut.alloc_scratch_lut();
        for &(p0, p1) in &[
            ([0, 2, 4], [1, 3, 5]),
            ([3, 1, 5], [0, 2, 4]),
            ([5, 0, 2], [4, 1, 3]),
        ] {
            let inf = BattleStatic::from_rosters(&r0, p0, &r1, p1);
            let st0 = BattleState::new(&inf);
            let v_dir = eval_vnet_with_weights(&st0, &inf, [0b111, 0b111], &w);
            plut.slice_side0_into(p0, true, &mut lut_buf);
            plut.slice_col1_and_pairs_clean_into(p0, p1, &mut lut_buf);
            let phys = plut.clean_t0_phys_terms(p0, p1);
            let v_fast = eval_v105_preview_clean(&st0, &inf, v10, &lut_buf, phys, &pc, p0, p1);
            assert_eq!(v_dir.to_bits(), v_fast.to_bits(), "V105PreviewCache 0-ULP mismatch");
        }
    }
}
