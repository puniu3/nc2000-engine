//! Two-Stage Persistent-Tree Double-Oracle Team Preview Engine (`CfPreviewSearch`).
//!
//! Replaces decoupled UCB1 + `LegacyRollout` (`8r`, `rollout_switch = false`) pure-argmax
//! preview with:
//! 1. **Stage 1 (Full-Width Dense `CF-V_net` Screening)**: Across all Turn-0 belief worlds
//!    (exact normalized weights over `belief.alive()` or `FallbackCandPool`, zero hidden-info
//!    leakage), precomputes one `6×6` `PreviewTempoCache` per world (~8 μs) and evaluates the
//!    entire legal `L_me × L_opp` (<= `60×60`, or up to `120×120` when `party_order_matters`)
//!    Turn-1 matrix via 0-ULP `evaluate_cf_value` (~8–12 ms/world). Solves Stage-1 Multi-World
//!    Bayesian RM+ (`O(sum_w K_me * K_opp)` per sweep, zero simplex pivot cap).
//! 2. **Anti-Pruning Support Selection**: Selects `S_me` and per-world `S_opp(w)` combining
//!    Stage-1 Nash support, top pure maximin guarantees, a mandatory **every-legal-lead
//!    diversity quota** (with 0-ply blind-spot archetype priority: Sleep, Spikes, Baton Pass,
//!    Explosion, Pursuit/Counter/MirrorCoat, PerishTrap/Encore, BellyDrum), and a same-core cap
//!    (`<= 2`) so critical bench pieces cannot be crowded out.
//! 3. **Stage 2 (Persistent-Tree Iterative Double-Oracle + Active-Support Deep Polish)**:
//!    Refines `S_me × S_opp(w)` using persistent Turn-1 `cfv-0r@puct@lam0` trees (matching the
//!    certified in-battle Champion: `R5_pure` PUCT + sound no-op mask + `evaluate_cf_value_resolving_switches`
//!    + `n0+n1 <= 3` `8r EvalBlindspot + linear.rs` Hybrid Endgame Guard + pure MC `lam = 0.0`),
//!    verifies outside best-responses (`j' ∉ S_opp` vs `supp(p*)`, `i' ∉ S_me` vs `supp(q*)`),
//!    polishes near-binding cells to low SE, and outputs an exact Bayesian Minimax / LCB-gated
//!    Mixed Nash strategy.

use nc2000_engine::battle::SearchChoice;
use nc2000_engine::compact::{
    is_compact_preview_supported, timer_idx, vol_bit, CompactBattle, CompactPreviewRoster,
    MatchTable, SpecialMoveKind, VarBpKind,
};
use nc2000_engine::dex::Dex;
use nc2000_engine::fxhash::FxHashMap;
use nc2000_engine::state::{Battle, RequestState};

use crate::belief::Belief;
use crate::blind::party_order_matters;
#[cfg(test)]
use crate::blind::BlindSearch;
use crate::compact_az::{
    evaluate_cf_value, evaluate_cf_value_resolving_switches, policy_priors_both,
};
use crate::eval::{compact_eval_leaf_blindspot, compact_turn_limit_outcome, EvalWeights};
use crate::mcts::Playout;
use crate::rng::SplitMix64;
use crate::smmcts::RmConfig;
use crate::tempo::{PreviewTempoCache, TempoMatchCache};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PreviewPolicyMode {
    /// Use Stage-1 0-ply `CF-V_net` Bayesian RM+ equilibrium directly (no Stage-2 search).
    Stage1Only,
    /// Pure maximin on the Stage-2 refined matrix: `argmax_i sum_w w_k min_j V[w][i, j]`.
    PureMaximin,
    /// Mixed Bayesian RM+ equilibrium with dust shedding (`dust_ratio * max_p`).
    MixedNash { dust_ratio: f64 },
    /// Mix iff polished mixed guarantee beats best pure guarantee by `>= min_mix_margin`
    /// and conservative LCB mixed guarantee does not trail best pure by more than `0.005`.
    LcbGatedMixed {
        min_mix_margin: f64,
        dust_ratio: f64,
        lcb_z: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewCellReadout {
    /// Raw running mean `total_w / total_n` across all visits to the Turn-1 cell.
    RawMean,
    /// Late-window mean (exponentially halving at powers of 2 `>= 64`) to drop early exploration drag.
    LateWindowMean,
    /// Exact RM+ value of the Turn-1 root `<= 6×6` joint action matrix (shrunk lightly toward `LateWindowMean`).
    Turn1Minimax,
}

#[derive(Clone, Debug)]
pub struct PreviewSearchConfig {
    /// Total Stage-2 `cfv-0r@puct@lam0` iteration budget across all worlds/cells/rounds.
    pub total_iters: u32,
    /// Target candidate support size per side (`K`).
    pub support_k: usize,
    /// Coarse Stage-2a iterations per `(i ∈ S_me, j ∈ S_opp(w))` cell (upper cap; scaled down if budget tight).
    pub coarse_iters: u32,
    /// Number of Double-Oracle outside best-response verification rounds (`0` = off).
    pub do_rounds: usize,
    /// Outside candidates screened per side per Double-Oracle round.
    pub do_candidates: usize,
    /// Iterations per `(supp, outside)` probe cell in Double-Oracle verification.
    pub do_iters: u32,
    /// Minimum violation gain required to admit an outside candidate in Double-Oracle.
    pub do_margin: f64,
    /// Iterations added per persistent-tree polish step in Stage 2c.
    pub polish_chunk: u32,
    /// Near-binding gap around `v*` eligible for Stage-2c active-support polish.
    pub polish_gap: f64,
    /// Maximum Turn-0 belief worlds screened in Stage 1.
    pub max_stage1_worlds: usize,
    /// Maximum highest-weight belief worlds refined in Stage 2.
    pub max_stage2_worlds: usize,
    /// Stage-1 & Stage-2 Bayesian RM+ sweep counts.
    pub rm_sweeps_stage1: u32,
    pub rm_sweeps_final: u32,
    /// Policy extraction mode (`PureMaximin` / `MixedNash` / `LcbGatedMixed` / `Stage1Only`).
    pub policy_mode: PreviewPolicyMode,
    /// Turn-1 cell valuation readout (`Turn1Minimax` / `LateWindowMean` / `RawMean`).
    pub cell_readout: PreviewCellReadout,
    /// Interior Turn-1+ PUCT parameters (matching certified in-battle Champion).
    pub use_cf_policy: bool,
    pub c_puct: f64,
    pub fpu_red: f64,
    pub puct_eps: f32,
    pub leaf_temp: f64,
    /// Fallback `BlindSearch` iterations if ALL belief worlds are unsupported by `CompactPreviewRoster`.
    pub fallback_iters: u32,
}

impl Default for PreviewSearchConfig {
    fn default() -> Self {
        Self {
            total_iters: 720_000,
            support_k: 12,
            coarse_iters: 128,
            do_rounds: 1,
            do_candidates: 8,
            do_iters: 96,
            do_margin: 0.015,
            polish_chunk: 128,
            polish_gap: 0.03,
            max_stage1_worlds: 24,
            max_stage2_worlds: 8,
            rm_sweeps_stage1: 400,
            rm_sweeps_final: 1500,
            policy_mode: PreviewPolicyMode::LcbGatedMixed {
                min_mix_margin: 0.015,
                dust_ratio: 0.08,
                lcb_z: 1.0,
            },
            cell_readout: PreviewCellReadout::LateWindowMean,
            use_cf_policy: false,
            c_puct: 1.0,
            fpu_red: 0.09,
            puct_eps: 0.02,
            leaf_temp: 1.0,
            fallback_iters: 27_000,
        }
    }
}

// =========================================================================
// 1. Multi-World Bayesian RM+ Solver (O(sum_w K_me * K_opp) per sweep)
// =========================================================================

#[derive(Clone, Debug)]
pub struct BayesianRmSolution {
    pub own_policy: Vec<f64>,
    pub opp_policies: Vec<Vec<f64>>,
    pub value: f64,
    pub duality_gap: f64,
    pub row_guarantees: Vec<f64>,
    pub row_vs_q: Vec<f64>,
    pub col_vs_p: Vec<Vec<f64>>,
    pub world_values: Vec<f64>,
}

#[inline(always)]
fn fmadd_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

#[inline(always)]
fn fmadd_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Zero-allocation stack-only single-world RM+ value solver for tiny `nr × nc` (`<= 6 × 6`)
/// Turn-1 cell payoff matrices. Exact mathematical match to `solve_bayesian_rm_plus(nr, &[(1.0, nc, mat)], sweeps).value`
/// with zero heap allocations.
#[inline]
fn solve_small_rm_plus_value(nr: usize, nc: usize, mat: &[f64], sweeps: u32) -> f64 {
    debug_assert!(nr > 0 && nr <= 6 && nc > 0 && nc <= 6);
    let mut r_own = [0.0f64; 6];
    let mut avg_own = [0.0f64; 6];
    let inv_nr = 1.0 / (nr as f64);
    let inv_nc = 1.0 / (nc as f64);
    let mut p_cur = [inv_nr; 6];
    let mut r_opp = [0.0f64; 6];
    let mut avg_opp = [0.0f64; 6];
    let mut q_cur = [inv_nc; 6];
    let mut row_ev = [0.0f64; 6];
    let mut col_ev = [0.0f64; 6];
    let mut weight_sum = 0.0f64;

    let steps = sweeps.max(1);
    for t in 1..=steps {
        let tw = f64::from(t);
        weight_sum += tw;

        let mut r_sum = 0.0f64;
        for i in 0..nr {
            r_sum += r_own[i];
        }
        if r_sum > 1e-15 {
            let inv = 1.0 / r_sum;
            for i in 0..nr {
                p_cur[i] = r_own[i] * inv;
            }
        } else {
            for i in 0..nr {
                p_cur[i] = inv_nr;
            }
        }
        for i in 0..nr {
            avg_own[i] = fmadd_f64(tw, p_cur[i], avg_own[i]);
        }

        for j in 0..nc {
            col_ev[j] = 0.0;
        }
        for i in 0..nr {
            let pi = p_cur[i];
            if pi > 0.0 {
                let row = &mat[i * nc..(i + 1) * nc];
                for j in 0..nc {
                    col_ev[j] = fmadd_f64(pi, row[j], col_ev[j]);
                }
            }
        }
        let mut val_w = 0.0;
        for j in 0..nc {
            val_w = fmadd_f64(q_cur[j], col_ev[j], val_w);
        }
        let mut ro_sum = 0.0;
        for j in 0..nc {
            let nr_j = (r_opp[j] + (val_w - col_ev[j])).max(0.0);
            r_opp[j] = nr_j;
            ro_sum += nr_j;
        }
        if ro_sum > 1e-15 {
            let inv = 1.0 / ro_sum;
            for j in 0..nc {
                q_cur[j] = r_opp[j] * inv;
            }
        } else {
            for j in 0..nc {
                q_cur[j] = inv_nc;
            }
        }
        for j in 0..nc {
            avg_opp[j] = fmadd_f64(tw, q_cur[j], avg_opp[j]);
        }

        let mut val_cur = 0.0;
        for i in 0..nr {
            let row = &mat[i * nc..(i + 1) * nc];
            let mut acc = 0.0;
            for j in 0..nc {
                acc = fmadd_f64(row[j], q_cur[j], acc);
            }
            row_ev[i] = acc;
            val_cur = fmadd_f64(p_cur[i], acc, val_cur);
        }
        for i in 0..nr {
            r_own[i] = (r_own[i] + (row_ev[i] - val_cur)).max(0.0);
        }
    }

    let inv_w = 1.0 / weight_sum.max(1.0);
    let mut own_p = [0.0f64; 6];
    let mut p_sum = 0.0;
    for i in 0..nr {
        let v = avg_own[i] * inv_w;
        own_p[i] = v;
        p_sum += v;
    }
    if p_sum > 0.0 {
        let inv_p = 1.0 / p_sum;
        for i in 0..nr {
            own_p[i] *= inv_p;
        }
    }
    let mut opp_q = [0.0f64; 6];
    let mut q_sum = 0.0;
    for j in 0..nc {
        let v = avg_opp[j] * inv_w;
        opp_q[j] = v;
        q_sum += v;
    }
    if q_sum > 0.0 {
        let inv_q = 1.0 / q_sum;
        for j in 0..nc {
            opp_q[j] *= inv_q;
        }
    }
    let mut cp = [0.0f64; 6];
    for i in 0..nr {
        let pi = own_p[i];
        if pi > 0.0 {
            let row = &mat[i * nc..(i + 1) * nc];
            for j in 0..nc {
                cp[j] = fmadd_f64(pi, row[j], cp[j]);
            }
        }
    }
    let mut vw = 0.0;
    for j in 0..nc {
        vw = fmadd_f64(cp[j], opp_q[j], vw);
    }
    vw
}

/// Linear-weighted alternating Multi-World Bayesian RM+ solver:
/// `\max_{p \in \Delta(n_{own})} \sum_w \pi_w \min_{q_w \in \Delta(m_w)} p^T V_w q_w`.
/// Supports heterogeneous opponent column counts (`60` vs `120` when `party_order_matters`
/// differs across worlds), zero simplex pivot limits, and exact duality-gap certification.
pub fn solve_bayesian_rm_plus(
    n_own: usize,
    worlds: &[(f64, usize, &[f64])],
    sweeps: u32,
) -> BayesianRmSolution {
    assert!(n_own > 0 && !worlds.is_empty());
    let n_w = worlds.len();
    let mut r_own = vec![0.0f64; n_own];
    let mut avg_own = vec![0.0f64; n_own];
    let inv_n_own = 1.0 / (n_own as f64);
    let mut p_cur = vec![inv_n_own; n_own];

    // Pack all worlds' opponent arrays into contiguous linear buffers (eliminates 4*n_w Vec allocs & double indirection).
    let mut offsets = Vec::with_capacity(n_w);
    let mut total_m = 0usize;
    let mut max_m = 0usize;
    for &(_, m, _) in worlds {
        offsets.push(total_m);
        total_m += m;
        if m > max_m {
            max_m = m;
        }
    }
    let mut r_opp = vec![0.0f64; total_m];
    let mut avg_opp = vec![0.0f64; total_m];
    let mut q_cur = vec![0.0f64; total_m];
    for w in 0..n_w {
        let m = worlds[w].1;
        if m > 0 {
            let off = offsets[w];
            let u = 1.0 / (m as f64);
            q_cur[off..off + m].fill(u);
        }
    }

    let mut row_ev = vec![0.0f64; n_own];
    let mut col_ev = vec![0.0f64; max_m];
    let mut weight_sum = 0.0f64;

    let steps = sweeps.max(1);
    for t in 1..=steps {
        let tw = f64::from(t);
        weight_sum += tw;

        // 1. Regret-matching+ own strategy `p_cur` from `r_own`.
        let mut r_sum = 0.0f64;
        for &rv in &r_own {
            r_sum += rv;
        }
        if r_sum > 1e-15 {
            let inv = 1.0 / r_sum;
            for i in 0..n_own {
                p_cur[i] = r_own[i] * inv;
            }
        } else {
            p_cur.fill(inv_n_own);
        }
        for i in 0..n_own {
            avg_own[i] = fmadd_f64(tw, p_cur[i], avg_own[i]);
        }

        // 2. Update each world's opponent regrets against `p_cur`, then derive `q_cur[w]` (alternating RM+).
        for w in 0..n_w {
            let (_, m, vals) = worlds[w];
            if m == 0 {
                continue;
            }
            let off = offsets[w];
            let cev = &mut col_ev[..m];
            cev.fill(0.0);
            for i in 0..n_own {
                let pi = p_cur[i];
                if pi > 0.0 {
                    let row = &vals[i * m..(i + 1) * m];
                    for j in 0..m {
                        cev[j] = fmadd_f64(pi, row[j], cev[j]);
                    }
                }
            }
            let q = &mut q_cur[off..off + m];
            let mut val_w = 0.0;
            for j in 0..m {
                val_w = fmadd_f64(q[j], cev[j], val_w);
            }
            let ro = &mut r_opp[off..off + m];
            let mut ro_sum = 0.0;
            for j in 0..m {
                let nr = (ro[j] + (val_w - cev[j])).max(0.0);
                ro[j] = nr;
                ro_sum += nr;
            }
            if ro_sum > 1e-15 {
                let inv = 1.0 / ro_sum;
                for j in 0..m {
                    q[j] = ro[j] * inv;
                }
            } else {
                q.fill(1.0 / (m as f64));
            }
            let ao = &mut avg_opp[off..off + m];
            for j in 0..m {
                ao[j] = fmadd_f64(tw, q[j], ao[j]);
            }
        }

        // 3. Update own regrets against updated `q_cur`.
        row_ev.fill(0.0);
        for w in 0..n_w {
            let (pi_w, m, vals) = worlds[w];
            if m == 0 || pi_w <= 0.0 {
                continue;
            }
            let off = offsets[w];
            let q = &q_cur[off..off + m];
            for i in 0..n_own {
                let row = &vals[i * m..(i + 1) * m];
                let mut acc = 0.0;
                for j in 0..m {
                    acc = fmadd_f64(row[j], q[j], acc);
                }
                row_ev[i] = fmadd_f64(pi_w, acc, row_ev[i]);
            }
        }
        let mut val_cur = 0.0;
        for i in 0..n_own {
            val_cur = fmadd_f64(p_cur[i], row_ev[i], val_cur);
        }
        for i in 0..n_own {
            r_own[i] = (r_own[i] + (row_ev[i] - val_cur)).max(0.0);
        }
    }

    let inv_w = 1.0 / weight_sum.max(1.0);
    let mut own_policy: Vec<f64> = avg_own.iter().map(|&v| v * inv_w).collect();
    let p_sum: f64 = own_policy.iter().sum();
    if p_sum > 0.0 {
        let inv_p = 1.0 / p_sum;
        for p in &mut own_policy {
            *p *= inv_p;
        }
    }
    let opp_policies: Vec<Vec<f64>> = (0..n_w)
        .map(|w| {
            let m = worlds[w].1;
            let off = offsets[w];
            let mut q: Vec<f64> = avg_opp[off..off + m].iter().map(|&v| v * inv_w).collect();
            let s: f64 = q.iter().sum();
            if s > 0.0 {
                let inv_s = 1.0 / s;
                for x in &mut q {
                    *x *= inv_s;
                }
            }
            q
        })
        .collect();

    // Exact evaluation of average strategies `(own_policy, opp_policies)`.
    let mut row_vs_q = vec![0.0f64; n_own];
    let mut row_guarantees = vec![0.0f64; n_own];
    let mut col_vs_p: Vec<Vec<f64>> = Vec::with_capacity(n_w);
    let mut world_values = Vec::with_capacity(n_w);
    let mut lower_bound = 0.0;

    for w in 0..n_w {
        let (pi_w, m, vals) = worlds[w];
        let opp_q = &opp_policies[w];
        let mut cp = vec![0.0f64; m];
        for i in 0..n_own {
            let row = &vals[i * m..(i + 1) * m];
            let mut rmin = f64::INFINITY;
            let mut r_q = 0.0;
            let pi = own_policy[i];
            for j in 0..m {
                let v = row[j];
                if v < rmin {
                    rmin = v;
                }
                r_q = fmadd_f64(v, opp_q[j], r_q);
                if pi > 0.0 {
                    cp[j] = fmadd_f64(pi, v, cp[j]);
                }
            }
            row_guarantees[i] = fmadd_f64(pi_w, rmin, row_guarantees[i]);
            row_vs_q[i] = fmadd_f64(pi_w, r_q, row_vs_q[i]);
        }
        let min_cp = cp.iter().copied().fold(f64::INFINITY, f64::min);
        let mut vw = 0.0;
        for j in 0..m {
            vw = fmadd_f64(cp[j], opp_q[j], vw);
        }
        lower_bound = fmadd_f64(pi_w, min_cp, lower_bound);
        world_values.push(vw);
        col_vs_p.push(cp);
    }
    let upper_bound = row_vs_q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let value: f64 = own_policy
        .iter()
        .zip(&row_vs_q)
        .map(|(&p, &u)| p * u)
        .sum();
    let duality_gap = (upper_bound - lower_bound).max(0.0);

    BayesianRmSolution {
        own_policy,
        opp_policies,
        value,
        duality_gap,
        row_guarantees,
        row_vs_q,
        col_vs_p,
        world_values,
    }
}

/// Multi-World Bayesian RM+ solver supporting per-world fixed opponent preview priors.
///
/// - When every world has `opp_priors[w] == None`, dispatches directly to
///   `solve_bayesian_rm_plus` for 0-ULP bit-exact invariance on default PS & Castle.
/// - When every world has `opp_priors[w] == Some(q_w)`, computes the exact closed-form
///   Bayesian best response `\max_i \sum_w \pi_w E_{j \sim q_w}[V_w[i, j]]` with `duality_gap = 0`.
/// - When some worlds have `Some(q_w)` and others `None` (partial prior coverage), solves
///   the exact hybrid Bayesian equilibrium: fixed `q_w` in prioritized worlds and adversarial
///   minimax RM+ in unprioritized worlds.
pub fn solve_bayesian_rm_plus_with_priors(
    n_own: usize,
    worlds: &[(f64, usize, &[f64])],
    opp_priors: &[Option<&[f64]>],
    sweeps: u32,
) -> BayesianRmSolution {
    assert!(n_own > 0 && !worlds.is_empty());
    assert_eq!(worlds.len(), opp_priors.len());
    if opp_priors.iter().all(Option::is_none) {
        return solve_bayesian_rm_plus(n_own, worlds, sweeps);
    }

    let n_w = worlds.len();
    let norm_prior = |m: usize, qp: &[f64]| -> Vec<f64> {
        debug_assert_eq!(qp.len(), m);
        let mut q = vec![0.0f64; m];
        let mut s = 0.0;
        for j in 0..m {
            let v = qp[j].max(0.0);
            q[j] = v;
            s += v;
        }
        if s > 0.0 {
            let inv = 1.0 / s;
            for x in &mut q {
                *x *= inv;
            }
        } else if m > 0 {
            let u = 1.0 / (m as f64);
            for x in &mut q {
                *x = u;
            }
        }
        q
    };

    if opp_priors.iter().all(Option::is_some) {
        let opp_policies: Vec<Vec<f64>> = (0..n_w)
            .map(|w| norm_prior(worlds[w].1, opp_priors[w].unwrap()))
            .collect();
        let mut row_vs_q = vec![0.0f64; n_own];
        for w in 0..n_w {
            let (pi_w, m, vals) = worlds[w];
            if m == 0 || pi_w <= 0.0 {
                continue;
            }
            let q = &opp_policies[w];
            for i in 0..n_own {
                let row = &vals[i * m..(i + 1) * m];
                let mut acc = 0.0;
                for j in 0..m {
                    acc += row[j] * q[j];
                }
                row_vs_q[i] += pi_w * acc;
            }
        }
        let best_i = (0..n_own)
            .max_by(|&a, &b| row_vs_q[a].total_cmp(&row_vs_q[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        let mut own_policy = vec![0.0f64; n_own];
        own_policy[best_i] = 1.0;
        let mut col_vs_p: Vec<Vec<f64>> = Vec::with_capacity(n_w);
        let mut world_values = Vec::with_capacity(n_w);
        for w in 0..n_w {
            let (_, m, vals) = worlds[w];
            let cp = vals[best_i * m..(best_i + 1) * m].to_vec();
            let mut vw = 0.0;
            for j in 0..m {
                vw += cp[j] * opp_policies[w][j];
            }
            world_values.push(vw);
            col_vs_p.push(cp);
        }
        let value = row_vs_q[best_i];
        let row_guarantees = row_vs_q.clone();
        return BayesianRmSolution {
            own_policy,
            opp_policies,
            value,
            duality_gap: 0.0,
            row_guarantees,
            row_vs_q,
            col_vs_p,
            world_values,
        };
    }

    // Hybrid case: some worlds fixed to `opp_priors[w]`, others adversarial RM+.
    // Flattened contiguous buffers (zero per-world inner Vec allocations).
    let mut r_own = vec![0.0f64; n_own];
    let mut avg_own = vec![0.0f64; n_own];
    let inv_own = 1.0 / (n_own as f64);
    let mut p_cur = vec![inv_own; n_own];

    let mut offsets = Vec::with_capacity(n_w);
    let mut total_m = 0usize;
    let mut max_m = 0usize;
    for &(_, m, _) in worlds {
        offsets.push(total_m);
        total_m += m;
        if m > max_m {
            max_m = m;
        }
    }
    let mut r_opp_flat = vec![0.0f64; total_m];
    let mut avg_opp_flat = vec![0.0f64; total_m];
    let mut q_cur_flat = vec![0.0f64; total_m];
    for w in 0..n_w {
        let m = worlds[w].1;
        let off = offsets[w];
        if let Some(qp) = opp_priors[w] {
            let np = norm_prior(m, qp);
            q_cur_flat[off..off + m].copy_from_slice(&np);
        } else if m > 0 {
            let u = 1.0 / (m as f64);
            q_cur_flat[off..off + m].fill(u);
        }
    }

    let mut row_ev = vec![0.0f64; n_own];
    let mut col_ev = vec![0.0f64; max_m];
    let mut weight_sum = 0.0f64;

    let steps = sweeps.max(1);
    for t in 1..=steps {
        let tw = f64::from(t);
        weight_sum += tw;

        let r_sum: f64 = r_own.iter().sum();
        if r_sum > 1e-15 {
            let inv = 1.0 / r_sum;
            for i in 0..n_own {
                p_cur[i] = r_own[i] * inv;
            }
        } else {
            p_cur.fill(inv_own);
        }
        for i in 0..n_own {
            avg_own[i] = fmadd_f64(tw, p_cur[i], avg_own[i]);
        }

        for w in 0..n_w {
            if opp_priors[w].is_some() {
                continue;
            }
            let (_, m, vals) = worlds[w];
            if m == 0 {
                continue;
            }
            let off = offsets[w];
            let cev = &mut col_ev[..m];
            cev.fill(0.0);
            for i in 0..n_own {
                let pi = p_cur[i];
                if pi > 0.0 {
                    let row = &vals[i * m..(i + 1) * m];
                    for j in 0..m {
                        cev[j] = fmadd_f64(pi, row[j], cev[j]);
                    }
                }
            }
            let q = &mut q_cur_flat[off..off + m];
            let mut val_w = 0.0;
            for j in 0..m {
                val_w = fmadd_f64(q[j], cev[j], val_w);
            }
            let ro = &mut r_opp_flat[off..off + m];
            let mut ro_sum = 0.0;
            for j in 0..m {
                let nr = (ro[j] + (val_w - cev[j])).max(0.0);
                ro[j] = nr;
                ro_sum += nr;
            }
            if ro_sum > 1e-15 {
                let inv = 1.0 / ro_sum;
                for j in 0..m {
                    q[j] = ro[j] * inv;
                }
            } else {
                q.fill(1.0 / (m as f64));
            }
            let ao = &mut avg_opp_flat[off..off + m];
            for j in 0..m {
                ao[j] = fmadd_f64(tw, q[j], ao[j]);
            }
        }

        row_ev.fill(0.0);
        for w in 0..n_w {
            let (pi_w, m, vals) = worlds[w];
            if m == 0 || pi_w <= 0.0 {
                continue;
            }
            let off = offsets[w];
            let q = &q_cur_flat[off..off + m];
            for i in 0..n_own {
                let row = &vals[i * m..(i + 1) * m];
                let mut acc = 0.0;
                for j in 0..m {
                    acc = fmadd_f64(row[j], q[j], acc);
                }
                row_ev[i] = fmadd_f64(pi_w, acc, row_ev[i]);
            }
        }
        let mut val_cur = 0.0;
        for i in 0..n_own {
            val_cur = fmadd_f64(p_cur[i], row_ev[i], val_cur);
        }
        for i in 0..n_own {
            r_own[i] = (r_own[i] + (row_ev[i] - val_cur)).max(0.0);
        }
    }

    let inv_w = 1.0 / weight_sum.max(1.0);
    let mut own_policy: Vec<f64> = avg_own.iter().map(|&v| v * inv_w).collect();
    let p_sum: f64 = own_policy.iter().sum();
    if p_sum > 0.0 {
        let inv_p = 1.0 / p_sum;
        for p in &mut own_policy {
            *p *= inv_p;
        }
    }
    let opp_policies: Vec<Vec<f64>> = (0..n_w)
        .map(|w| {
            let m = worlds[w].1;
            let off = offsets[w];
            if opp_priors[w].is_some() {
                q_cur_flat[off..off + m].to_vec()
            } else {
                let mut q: Vec<f64> = avg_opp_flat[off..off + m]
                    .iter()
                    .map(|&v| v * inv_w)
                    .collect();
                let s: f64 = q.iter().sum();
                if s > 0.0 {
                    let inv_s = 1.0 / s;
                    for x in &mut q {
                        *x *= inv_s;
                    }
                }
                q
            }
        })
        .collect();

    let mut row_vs_q = vec![0.0f64; n_own];
    let mut row_guarantees = vec![0.0f64; n_own];
    let mut col_vs_p: Vec<Vec<f64>> = Vec::with_capacity(n_w);
    let mut world_values = Vec::with_capacity(n_w);
    let mut lower_bound = 0.0;

    for w in 0..n_w {
        let (pi_w, m, vals) = worlds[w];
        let is_fixed = opp_priors[w].is_some();
        let mut cp = vec![0.0f64; m];
        for i in 0..n_own {
            let row = &vals[i * m..(i + 1) * m];
            let mut rmin = f64::INFINITY;
            let mut r_q = 0.0;
            let pi = own_policy[i];
            for j in 0..m {
                let v = row[j];
                if v < rmin {
                    rmin = v;
                }
                r_q += v * opp_policies[w][j];
                if pi > 0.0 {
                    cp[j] += pi * v;
                }
            }
            row_guarantees[i] += pi_w * if is_fixed { r_q } else { rmin };
            row_vs_q[i] += pi_w * r_q;
        }
        let min_cp = cp.iter().copied().fold(f64::INFINITY, f64::min);
        let mut vw = 0.0;
        for j in 0..m {
            vw += cp[j] * opp_policies[w][j];
        }
        lower_bound += pi_w * if is_fixed { vw } else { min_cp };
        world_values.push(vw);
        col_vs_p.push(cp);
    }
    let upper_bound = row_vs_q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let value: f64 = own_policy
        .iter()
        .zip(&row_vs_q)
        .map(|(&p, &u)| p * u)
        .sum();
    let duality_gap = (upper_bound - lower_bound).max(0.0);

    BayesianRmSolution {
        own_policy,
        opp_policies,
        value,
        duality_gap,
        row_guarantees,
        row_vs_q,
        col_vs_p,
        world_values,
    }
}

fn select_prior_opp_support(opp_prior: &[f64], opp_ev: &[f64], k: usize) -> Vec<usize> {
    let m = opp_prior.len();
    if m <= k {
        return (0..m).collect();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        opp_prior[b]
            .total_cmp(&opp_prior[a])
            .then_with(|| opp_ev[b].total_cmp(&opp_ev[a]))
            .then_with(|| a.cmp(&b))
    });
    order.truncate(k);
    order
}

fn restrict_opp_prior(opp_prior: Option<&[f64]>, cols: &[usize]) -> Option<Vec<f64>> {
    let qp = opp_prior?;
    let mut sub: Vec<f64> = cols.iter().map(|&j| qp[j].max(0.0)).collect();
    let sum: f64 = sub.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for x in &mut sub {
            *x *= inv;
        }
    } else if !sub.is_empty() {
        let u = 1.0 / (sub.len() as f64);
        for x in &mut sub {
            *x = u;
        }
    }
    Some(sub)
}

fn shed_dust(p: &mut [f64], ratio: f64) {
    let pmax = p.iter().copied().fold(0.0f64, f64::max);
    if pmax <= 0.0 {
        return;
    }
    let thresh = pmax * ratio;
    for v in p.iter_mut() {
        if *v < thresh {
            *v = 0.0;
        }
    }
    let sum: f64 = p.iter().sum();
    if sum > 0.0 {
        for v in p.iter_mut() {
            *v /= sum;
        }
    }
}

// =========================================================================
// 2. Canonical Action Helpers & Lead Tactical Archetype Tagging
// =========================================================================

fn canonical_preview_actions(
    dex: &Dex,
    battle: &mut Battle,
    side: usize,
) -> (Vec<SearchChoice>, Vec<(usize, [u8; 3])>) {
    let legal = battle.legal_choices(dex, side);
    let order_matters = party_order_matters(dex, &battle.sides[side].roster);
    let mut canon = Vec::with_capacity(legal.len());
    let mut seen: Vec<[u8; 3]> = Vec::with_capacity(60);
    for (idx, &ch) in legal.iter().enumerate() {
        let SearchChoice::Team(t) = ch else {
            continue;
        };
        if !order_matters && t[2] != 0 {
            let mut key = t;
            if key[1] > key[2] {
                key.swap(1, 2);
            }
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
        }
        canon.push((idx, t));
    }
    (legal, canon)
}

#[inline]
fn subset_key(t: [u8; 3]) -> [u8; 3] {
    let mut s = t;
    s.sort_unstable();
    s
}

/// Detect 0-ply Stage-1 tactical blind-spot lead mechanics (Sleep, Spikes, Baton Pass,
/// Explosion/Self-Destruct, Pursuit/Counter/MirrorCoat, PerishSong/MeanLook/Encore, BellyDrum)
/// strictly from that side's roster (used for anti-pruning lead diversity).
fn lead_tactical_flags(dex: &Dex, battle: &Battle, side: usize) -> [bool; 6] {
    let mut flags = [false; 6];
    let s = &battle.sides[side];
    for (pos, &r_slot) in s.party.iter().take(6).enumerate() {
        let mon = &s.roster[usize::from(r_slot)];
        for slot in &mon.base_move_slots {
            let k = dex.moves.key(slot.id);
            if matches!(
                k,
                "spore"
                    | "sleeppowder"
                    | "lovelykiss"
                    | "hypnosis"
                    | "sing"
                    | "spikes"
                    | "batonpass"
                    | "explosion"
                    | "selfdestruct"
                    | "pursuit"
                    | "counter"
                    | "mirrorcoat"
                    | "perishsong"
                    | "meanlook"
                    | "spiderweb"
                    | "encore"
                    | "bellydrum"
            ) {
                flags[pos] = true;
                break;
            }
        }
    }
    flags
}

/// Select `<= k` candidate action indices with Stage-1 Nash support, mandatory every-legal-lead
/// diversity quota (prioritizing 0-ply blind-spot tactical leads), pure maximin top picks, and
/// a same-3-mon-subset cap (`<= 2` outside Nash support).
pub(crate) fn select_diverse_support(
    canon: &[(usize, [u8; 3])],
    nash_p: &[f64],
    ev_vs_opp: &[f64],
    pure_guar: &[f64],
    tactical_lead: &[bool; 6],
    k: usize,
) -> Vec<usize> {
    let n = canon.len();
    if n <= k {
        return (0..n).collect();
    }
    let mut selected: Vec<usize> = Vec::with_capacity(k);
    let mut in_sel = vec![false; n];
    let mut subset_counts: Vec<([u8; 3], usize)> = Vec::new();
    let add = |idx: usize, sel: &mut Vec<usize>, flags: &mut [bool], sub_c: &mut Vec<([u8; 3], usize)>| {
        if flags[idx] || sel.len() >= k {
            return;
        }
        flags[idx] = true;
        sel.push(idx);
        let sk = subset_key(canon[idx].1);
        if let Some((_, c)) = sub_c.iter_mut().find(|(k0, _)| *k0 == sk) {
            *c += 1;
        } else {
            sub_c.push((sk, 1));
        }
    };
    let sub_cnt = |idx: usize, sub_c: &[([u8; 3], usize)]| -> usize {
        let sk = subset_key(canon[idx].1);
        sub_c.iter().find(|(k0, _)| *k0 == sk).map_or(0, |&(_, c)| c)
    };

    // 1. Stage-1 Nash support (`p >= 0.01`), highest mass first (up to k/2 + 2 so leads always fit).
    let mut nash_order: Vec<usize> = (0..n).filter(|&i| nash_p[i] >= 0.01).collect();
    nash_order.sort_by(|&a, &b| nash_p[b].total_cmp(&nash_p[a]));
    let nash_cap = k.saturating_sub(4).max(1);
    for &i in nash_order.iter().take(nash_cap) {
        add(i, &mut selected, &mut in_sel, &mut subset_counts);
    }

    // 2. Mandatory Lead-Diversity Quota: guarantee >= 1 triple for every legal lead.
    let mut leads: Vec<u8> = Vec::with_capacity(6);
    for &(_, t) in canon {
        if !leads.contains(&t[0]) {
            leads.push(t[0]);
        }
    }
    // Order unrepresented leads by tactical lead flag + best EV for that lead.
    let mut lead_best: Vec<(u8, usize, f64)> = Vec::new();
    for &ld in &leads {
        let already = selected.iter().any(|&i| canon[i].1[0] == ld);
        if already {
            continue;
        }
        let bonus = if ld >= 1 && (ld as usize) <= 6 && tactical_lead[ld as usize - 1] {
            0.018
        } else {
            0.0
        };
        if let Some(best_i) = (0..n)
            .filter(|&i| canon[i].1[0] == ld && !in_sel[i])
            .max_by(|&a, &b| {
                let sa = ev_vs_opp[a] + 0.25 * pure_guar[a];
                let sb = ev_vs_opp[b] + 0.25 * pure_guar[b];
                sa.total_cmp(&sb)
            })
        {
            lead_best.push((ld, best_i, ev_vs_opp[best_i] + bonus));
        }
    }
    lead_best.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (_, bi, _) in lead_best {
        add(bi, &mut selected, &mut in_sel, &mut subset_counts);
    }

    // 3. Top pure maximin guarantee picks (respecting same-subset cap <= 2).
    let mut guar_order: Vec<usize> = (0..n).filter(|&i| !in_sel[i]).collect();
    guar_order.sort_by(|&a, &b| pure_guar[b].total_cmp(&pure_guar[a]));
    for &i in guar_order.iter().take(3) {
        if sub_cnt(i, &subset_counts) < 2 {
            add(i, &mut selected, &mut in_sel, &mut subset_counts);
        }
    }

    // 4. Fill remaining slots by best Stage-1 `ev_vs_opp` with same-subset cap <= 2.
    let mut ev_order: Vec<usize> = (0..n).filter(|&i| !in_sel[i]).collect();
    ev_order.sort_by(|&a, &b| ev_vs_opp[b].total_cmp(&ev_vs_opp[a]));
    for &i in &ev_order {
        if selected.len() >= k {
            break;
        }
        if sub_cnt(i, &subset_counts) < 2 {
            add(i, &mut selected, &mut in_sel, &mut subset_counts);
        }
    }
    // Fallback if same-subset cap left slots empty.
    for &i in &ev_order {
        if selected.len() >= k {
            break;
        }
        add(i, &mut selected, &mut in_sel, &mut subset_counts);
    }
    selected
}

// =========================================================================
// 3. Persistent Turn-1 `cfv-0r@puct@lam0` Cell Tree
// =========================================================================

/// Exact 64-byte cache-line-aligned single-side Team Preview PUCT node stats.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CfPrevSide {
    sums: [f32; 6],
    visits: [u32; 6],
    priors_q: [u16; 6],
    meta: u32, // bits 0..18: acts[0..6] (3b each), 18..21: n_acts, 21..27: noop_mask, 31: priors_ready (side 0)
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CfPrevNode {
    sides: [CfPrevSide; 2],
}

const _: () = {
    assert!(std::mem::size_of::<CfPrevSide>() == 64);
    assert!(std::mem::size_of::<CfPrevNode>() == 128);
    assert!(std::mem::align_of::<CfPrevNode>() == 64);
};

const CF_PREV_PRIORS_READY: u32 = 1u32 << 31;

impl CfPrevNode {
    #[inline(always)]
    fn n_acts(&self, side: usize) -> usize {
        ((self.sides[side].meta >> 18) & 7) as usize
    }

    #[inline(always)]
    fn act(&self, side: usize, i: usize) -> u8 {
        ((self.sides[side].meta >> (i * 3)) & 7) as u8
    }

    #[inline(always)]
    fn noop_mask(&self, side: usize) -> u8 {
        ((self.sides[side].meta >> 21) & 0x3F) as u8
    }

    #[inline(always)]
    fn acts_array(&self, side: usize) -> [u8; 6] {
        let m = self.sides[side].meta;
        [
            (m & 7) as u8,
            ((m >> 3) & 7) as u8,
            ((m >> 6) & 7) as u8,
            ((m >> 9) & 7) as u8,
            ((m >> 12) & 7) as u8,
            ((m >> 15) & 7) as u8,
        ]
    }

    #[inline(always)]
    fn priors_ready(&self) -> bool {
        (self.sides[0].meta & CF_PREV_PRIORS_READY) != 0
    }

    #[inline]
    fn new(cb: &CompactBattle, table: &MatchTable) -> Self {
        let mut t0 = [0u8; 7];
        let mut t1 = [0u8; 7];
        let n0 = cb.legal_actions(table, 0, &mut t0).min(6);
        let n1 = cb.legal_actions(table, 1, &mut t1).min(6);
        let mut m0 = (n0 as u32) << 18;
        for i in 0..n0 {
            m0 |= u32::from(t0[i] & 7) << (i * 3);
        }
        let mut m1 = (n1 as u32) << 18;
        for i in 0..n1 {
            m1 |= u32::from(t1[i] & 7) << (i * 3);
        }
        Self {
            sides: [
                CfPrevSide {
                    sums: [0.0; 6],
                    visits: [0; 6],
                    priors_q: [0; 6],
                    meta: m0,
                },
                CfPrevSide {
                    sums: [0.0; 6],
                    visits: [0; 6],
                    priors_q: [0; 6],
                    meta: m1,
                },
            ],
        }
    }

    #[inline(always)]
    fn ensure_priors(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        cache: &TempoMatchCache,
        eps_p: f32,
        use_cf_policy: bool,
    ) {
        if self.priors_ready() {
            return;
        }
        self.init_priors(cb, table, cache, eps_p, use_cf_policy);
    }

    #[cold]
    #[inline(never)]
    fn init_priors(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        cache: &TempoMatchCache,
        eps_p: f32,
        use_cf_policy: bool,
    ) {
        let _ = use_cf_policy;
        let a0 = self.acts_array(0);
        let a1 = self.acts_array(1);
        let ((p0, m0), (p1, m1)) = policy_priors_both(
            cb,
            table,
            Some(cache),
            &a0,
            self.n_acts(0),
            &a1,
            self.n_acts(1),
            eps_p,
        );
        for i in 0..6 {
            self.sides[0].priors_q[i] = (p0[i].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            self.sides[1].priors_q[i] = (p1[i].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        }
        self.sides[0].meta = (self.sides[0].meta & !(0x3Fu32 << 21))
            | (u32::from(m0 & 0x3F) << 21)
            | CF_PREV_PRIORS_READY;
        self.sides[1].meta =
            (self.sides[1].meta & !(0x3Fu32 << 21)) | (u32::from(m1 & 0x3F) << 21);
    }

    #[inline(always)]
    fn select_puct(&self, side: usize, c_puct: f64, fpu_red: f64) -> usize {
        use crate::smmcts::INV_U32_F32;
        let sn = &self.sides[side];
        let meta = sn.meta;
        let n = ((meta >> 18) & 7) as usize;
        if n <= 1 {
            return 0;
        }
        let mask = ((meta >> 21) & 0x3F) as u8;
        let mut n_tot = 0u32;
        let mut w_tot = 0.0f32;
        for i in 0..n {
            n_tot += sn.visits[i];
            w_tot += sn.sums[i];
        }
        if n_tot == 0 {
            let mut best_i = 0usize;
            let mut best_p = 0u16;
            let mut found = false;
            for i in 0..n {
                if ((mask >> i) & 1) == 0 {
                    let p = sn.priors_q[i];
                    if !found || p > best_p {
                        found = true;
                        best_p = p;
                        best_i = i;
                    }
                }
            }
            return best_i;
        }
        let inv_ntot = if (n_tot as usize) < INV_U32_F32.len() {
            INV_U32_F32[n_tot as usize]
        } else {
            1.0 / (n_tot as f32)
        };
        let r_bar0 = w_tot * inv_ntot;
        let r_bar_s = if side == 0 { r_bar0 } else { 1.0 - r_bar0 };
        let fpu = (r_bar_s - fpu_red as f32).clamp(0.01, 0.99);
        let scale = (c_puct as f32 * (1.0 / 65535.0)) * (n_tot as f32).sqrt();
        let mut best_i = 0usize;
        let mut best_u = f32::NEG_INFINITY;
        for i in 0..n {
            if ((mask >> i) & 1) != 0 {
                continue;
            }
            let vi = sn.visits[i];
            let (q, inv_v1) = if vi == 0 {
                (fpu, 1.0f32)
            } else {
                let (raw, inv1) = if (vi as usize) < INV_U32_F32.len() - 1 {
                    (sn.sums[i] * INV_U32_F32[vi as usize], INV_U32_F32[vi as usize + 1])
                } else {
                    let vf = vi as f32;
                    (sn.sums[i] / vf, 1.0 / (vf + 1.0))
                };
                (if side == 0 { raw } else { 1.0 - raw }, inv1)
            };
            let u = fmadd_f32(scale * f32::from(sn.priors_q[i]), inv_v1, q);
            if u > best_u {
                best_u = u;
                best_i = i;
            }
        }
        best_i
    }
}

struct CfPreviewCell {
    table: MatchTable,
    root_cb: CompactBattle,
    cache: TempoMatchCache,
    turn_cap: u16,
    berserk_confused: [bool; 2],
    nodes: Vec<CfPrevNode>,
    tt: crate::smmcts::CompactTt,
    root_joint_n: [[f64; 6]; 6],
    root_joint_w0: [[f64; 6]; 6],
    total_n: u32,
    total_w0: f64,
    late_n: f64,
    late_w0: f64,
    next_halve: u32,
    prior_v0: f64,
}

impl CfPreviewCell {
    fn new(
        roster: &CompactPreviewRoster,
        preview_cache: &PreviewTempoCache,
        picks: [[u8; 3]; 2],
        prior_v0: f64,
        cfg: &PreviewSearchConfig,
    ) -> Self {
        let (table, mut root_cb) = roster.build_turn1(picks, 0);
        if root_cb.sides[0].request == 1 && root_cb.sides[1].request == 1 {
            root_cb.quick_claw_roll = 0;
        }
        let berserk_confused = [
            (root_cb.mons[0].vol_flags & vol_bit::CONFUSION) != 0,
            (root_cb.mons[3].vol_flags & vol_bit::CONFUSION) != 0,
        ];
        let cache = preview_cache.slice_for(&root_cb);
        let mut turn_cap = root_cb.turn.saturating_add(100);
        if let Some(lim) = table.ruleset.turn_limit() {
            turn_cap = turn_cap.min(lim);
        }
        let mut rn = CfPrevNode::new(&root_cb, &table);
        rn.ensure_priors(&root_cb, &table, &cache, cfg.puct_eps, cfg.use_cf_policy);
        let omit_qc = (root_cb.sides[0].request == 1 && root_cb.sides[1].request == 1)
            || !root_cb.quick_claw_observable(&table);
        let rk = root_cb.search_key(&table, 16, omit_qc);
        let mut nodes = Vec::with_capacity(64);
        let mut tt = crate::smmcts::CompactTt::with_capacity(64);
        nodes.push(rn);
        tt.insert_materialized(rk, 0);
        Self {
            table,
            root_cb,
            cache,
            turn_cap,
            berserk_confused,
            nodes,
            tt,
            root_joint_n: [[0.0; 6]; 6],
            root_joint_w0: [[0.0; 6]; 6],
            total_n: 0,
            total_w0: 0.0,
            late_n: 0.0,
            late_w0: 0.0,
            next_halve: 64,
            prior_v0,
        }
    }

    fn step_one(
        &mut self,
        cfg: &PreviewSearchConfig,
        rng: &mut SplitMix64,
        eg_weights: &EvalWeights,
        eg_playout: &Playout,
        rollout_rules: crate::mcts::RolloutRules,
        path: &mut Vec<(usize, usize, usize)>,
    ) -> (f64, u32) {
        let c_puct = cfg.c_puct;
        let fpu_red = cfg.fpu_red;
        let puct_eps = cfg.puct_eps;
        let use_cf_policy = cfg.use_cf_policy;
        let leaf_temp = cfg.leaf_temp;

        let mut cb = self.root_cb;
        {
            let mut prng = nc2000_engine::prng::Prng::new(rng.next());
            let qc = Battle::roll_quick_claw_with(self.table.ruleset, &mut prng);
            cb.quick_claw_roll = (qc[0] as u8) | ((qc[1] as u8) << 1);
            // Resample Berserk Gene lead confusion duration uniformly in {2, 3, 4, 5}.
            for s in 0..2usize {
                if self.berserk_confused[s] {
                    cb.mons[s * 3].timers[timer_idx::CONFUSION] = (2 + prng.random(4)) as u8;
                }
            }
            cb.prng_seed = prng.seed();
        }
        let mut cur_id = 0usize;
        let mut depth = 0u8;
        let mut root_i0 = 0usize;
        let mut root_i1 = 0usize;
        path.clear();

        let val0 = loop {
            self.nodes[cur_id].ensure_priors(
                &cb,
                &self.table,
                &self.cache,
                puct_eps,
                use_cf_policy,
            );
            let node = &self.nodes[cur_id];
            let n0_cur = node.n_acts(0);
            let n1_cur = node.n_acts(1);
            let i0 = node.select_puct(0, c_puct, fpu_red);
            let i1 = node.select_puct(1, c_puct, fpu_red);
            if depth == 0 {
                root_i0 = i0;
                root_i1 = i1;
            }
            let a0 = if n0_cur > 0 { node.act(0, i0) } else { 7 };
            let a1 = if n1_cur > 0 { node.act(1, i1) } else { 7 };
            if depth == 0 || n0_cur > 1 || n1_cur > 1 {
                path.push((cur_id, i0, i1));
            }
            cb.apply_actions(&self.table, [a0, a1]);
            depth = depth.saturating_add(1);
            if cb.outcome != 0 {
                break match cb.outcome {
                    1 => 1.0,
                    2 => 0.0,
                    _ => 0.5,
                };
            }
            if let Some(v) = compact_turn_limit_outcome(&cb, &self.table) {
                break v;
            }
            if depth >= 250 || cb.turn > self.turn_cap {
                let alive_sum = cb.sides[0].alive_mask.count_ones()
                    + cb.sides[1].alive_mask.count_ones();
                if alive_sum <= 3 {
                    break compact_eval_leaf_blindspot(&cb, &self.table, eg_weights);
                }
                break evaluate_cf_value_resolving_switches(
                    &cb,
                    &self.table,
                    Some(&self.cache),
                    leaf_temp,
                );
            }
            let oq = !cb.quick_claw_observable(&self.table);
            let nk = cb.search_key(&self.table, 16, oq);
            if let Some(nid) = self.tt.probe_or_mark(nk, &mut self.nodes, || {
                CfPrevNode::new(&cb, &self.table)
            }) {
                cur_id = nid;
            } else {
                let alive_sum = cb.sides[0].alive_mask.count_ones()
                    + cb.sides[1].alive_mask.count_ones();
                if alive_sum <= 3 {
                    // Hybrid Endgame Guard (`n0 + n1 <= 3` -> `8r EvalBlindspot + linear.rs`).
                    let cutoff = self.turn_cap.min(cb.turn.saturating_add(7));
                    break crate::mcts::compact_playout_with_leaf(
                        &mut cb,
                        &self.table,
                        eg_playout,
                        cutoff,
                        rng,
                        rollout_rules,
                        |cb_l, t_l| compact_eval_leaf_blindspot(cb_l, t_l, eg_weights),
                    );
                }
                break evaluate_cf_value_resolving_switches(
                    &cb,
                    &self.table,
                    Some(&self.cache),
                    leaf_temp,
                );
            }
        };

        // Pure MC backup (`lam = 0.0`), matching certified in-battle Champion.
        let val0_f32 = val0 as f32;
        for &(nid, i0, i1) in path.iter().rev() {
            let n = &mut self.nodes[nid];
            if n.n_acts(0) > 0 {
                n.sides[0].visits[i0] += 1;
                n.sides[0].sums[i0] += val0_f32;
            }
            if n.n_acts(1) > 0 {
                n.sides[1].visits[i1] += 1;
                n.sides[1].sums[i1] += val0_f32;
            }
        }
        self.total_n += 1;
        self.total_w0 += val0;
        self.late_n += 1.0;
        self.late_w0 += val0;
        if root_i0 < 6 && root_i1 < 6 {
            self.root_joint_n[root_i0][root_i1] += 1.0;
            self.root_joint_w0[root_i0][root_i1] += val0;
        }
        if self.total_n == self.next_halve {
            self.late_n *= 0.5;
            self.late_w0 *= 0.5;
            for r in 0..6 {
                for c in 0..6 {
                    if self.root_joint_n[r][c] >= 4.0 {
                        self.root_joint_n[r][c] *= 0.5;
                        self.root_joint_w0[r][c] *= 0.5;
                    }
                }
            }
            self.next_halve = self.next_halve.saturating_mul(2);
        }
        (val0, u32::from(depth))
    }

    /// Side-0 value readout for this Turn-1 cell.
    fn value0(&self, readout: PreviewCellReadout) -> f64 {
        if self.total_n == 0 {
            return self.prior_v0;
        }
        let raw = self.total_w0 / f64::from(self.total_n);
        let late = if self.late_n >= 16.0 {
            self.late_w0 / self.late_n
        } else {
            raw
        };
        match readout {
            PreviewCellReadout::RawMean => raw,
            PreviewCellReadout::LateWindowMean => late,
            PreviewCellReadout::Turn1Minimax => {
                if self.total_n < 256 {
                    return late;
                }
                let rn = &self.nodes[0];
                let k0 = rn.n_acts(0);
                let k1 = rn.n_acts(1);
                let m0 = rn.noop_mask(0);
                let m1 = rn.noop_mask(1);
                let min_v = (self.total_n / 32).max(4);
                let mut rows = [0usize; 6];
                let mut nr = 0usize;
                for i in 0..k0 {
                    if ((m0 >> i) & 1) == 0 && rn.sides[0].visits[i] >= min_v {
                        rows[nr] = i;
                        nr += 1;
                    }
                }
                let mut cols = [0usize; 6];
                let mut nc = 0usize;
                for j in 0..k1 {
                    if ((m1 >> j) & 1) == 0 && rn.sides[1].visits[j] >= min_v {
                        cols[nc] = j;
                        nc += 1;
                    }
                }
                if nr == 0 || nc == 0 {
                    return late;
                }
                if nr == 1 && nc == 1 {
                    let n = self.root_joint_n[rows[0]][cols[0]];
                    return if n > 0.0 {
                        self.root_joint_w0[rows[0]][cols[0]] / n
                    } else {
                        late
                    };
                }
                // Build shrunk `nr × nc` Turn-1 root payoff matrix (kappa = 4 toward marginal row/col mean).
                let mut mat = [0.5f64; 36];
                let mut m_idx = 0usize;
                for r_i in 0..nr {
                    let ri = rows[r_i];
                    let row_m = if rn.sides[0].visits[ri] > 0 {
                        f64::from(rn.sides[0].sums[ri]) / f64::from(rn.sides[0].visits[ri])
                    } else {
                        late
                    };
                    for c_i in 0..nc {
                        let cj = cols[c_i];
                        let col_m = if rn.sides[1].visits[cj] > 0 {
                            f64::from(rn.sides[1].sums[cj]) / f64::from(rn.sides[1].visits[cj])
                        } else {
                            late
                        };
                        let prior_ij = (row_m + col_m - raw).clamp(0.02, 0.98);
                        let n_ij = self.root_joint_n[ri][cj];
                        let v_ij = (self.root_joint_w0[ri][cj] + 4.0 * prior_ij) / (n_ij + 4.0);
                        mat[m_idx] = v_ij.clamp(0.0, 1.0);
                        m_idx += 1;
                    }
                }
                let sol_val = solve_small_rm_plus_value(nr, nc, &mat[..nr * nc], 100);
                // Blend lightly toward `late` when visits are small to prevent minimax over-optimism.
                let alpha = (f64::from(self.total_n) / (f64::from(self.total_n) + 128.0)).clamp(0.0, 0.85);
                (alpha * sol_val + (1.0 - alpha) * late).clamp(0.000_1, 0.999_9)
            }
        }
    }
}

// =========================================================================
// 4. Main `solve_cf_preview` Entrypoint (Zero Hidden-Info Leakage)
// =========================================================================

struct PreviewWorldData {
    weight: f64,
    opp_canon: Vec<(usize, [u8; 3])>,
    opp_tactical: [bool; 6],
    opp_prior: Option<Vec<f64>>,
    compact: Option<(CompactPreviewRoster, PreviewTempoCache)>,
    stage1_vals: Vec<f64>, // row-major `[n_own * n_opp]` from `side`'s perspective
}

#[inline]
fn sample_dist(p: &[f64], draw: f64) -> usize {
    let mut acc = 0.0;
    let mut best = 0usize;
    let mut best_p = -1.0;
    for (i, &pr) in p.iter().enumerate() {
        if pr > best_p {
            best_p = pr;
            best = i;
        }
        acc += pr;
        if draw < acc {
            return i;
        }
    }
    best
}

// =========================================================================
// 5. Incrementally Steppable `SteppedCfPreview` (Production `BlindSearch`)
// =========================================================================

/// Configuration for Control-Variate Multi-Turn Horizon Calibration (`TrajCalib`)
/// running ahead of `SteppedCfPreview`'s persistent Turn-1 Double-Oracle search.
#[derive(Clone, Debug)]
pub struct TrajCalibConfig {
    /// Fraction of `total_iters` spent on CRN-paired multi-turn trajectory calibration (`0.0` = disabled).
    pub calib_frac: f64,
    /// Turn-1 PUCT iterations inside each calibration trajectory (for low-variance CRN `V_T1`).
    pub turn1_iters: u32,
    /// Subsequent-turn PUCT iterations inside each calibration trajectory.
    pub iters_per_turn: u32,
    /// Rao-Blackwellized `SearchVroot` early-exit threshold (`alive_sum <= rb_max_alive`).
    pub rb_max_alive: u32,
    /// Rao-Blackwellized `SearchVroot` evaluation iterations.
    pub rb_eval_iters: u32,
    /// Ridge feature basis for fitting `(V_traj - V_s1)` and `(V_traj - V_T1)`.
    pub ridge_basis: TrajRidgeBasis,
    /// L2 ridge penalty on intercept (`f = 0`).
    pub ridge_lambda_int: f64,
    /// L2 ridge penalty on main species presence features.
    pub ridge_lambda_main: f64,
    /// L2 ridge penalty on lead-delta and interaction features.
    pub ridge_lambda_inter: f64,
    /// Fit shrunk per-world `delta_w` on `W > 1` (`false` pools strictly across all worlds via `theta_shared`).
    pub per_world_delta: bool,
    /// GLS weighting pseudo-count `(kappa + 1) * n / (kappa + n)`.
    pub kappa_gls: f64,
    /// Scale applied to Stage-1 ridge delta (`V_traj - V_s1`).
    pub delta_s1_beta: f64,
    /// Scale applied to Stage-2 Turn-1 control-variate delta (`V_traj - V_T1`).
    pub delta_t1_beta: f64,
    /// Stage-2 support width (`support_k`).
    pub support_k: usize,
    /// Stage-2 DO rounds (`do_rounds`).
    pub do_rounds: usize,
    /// LCB-gated mix parameters (`min_mix_margin`, `dust_ratio`, `lcb_z`).
    pub min_mix_margin: f64,
    pub dust_ratio: f64,
    pub lcb_z: f64,
    /// Optional Rubin Bayesian Bootstrap draws over CRN calibration blocks (`0` = LcbGatedMixed).
    pub bootstrap_draws: usize,
    /// Dust shedding ratio when `bootstrap_draws > 1`.
    pub bootstrap_dust: f64,
    /// Union calibrated Stage-1 support with raw `CF-V_net` Stage-1 top picks (prevents seed-drop of tactical cores).
    pub union_raw_support: bool,
    /// Evaluate final equilibrium over `s_me x ALL opponent columns` (eliminates outside-support killer blindspots).
    pub full_opp_readout: bool,
}

impl Default for TrajCalibConfig {
    fn default() -> Self {
        Self {
            calib_frac: 0.65,
            turn1_iters: 128,
            iters_per_turn: 128,
            rb_max_alive: 3,
            rb_eval_iters: 64,
            ridge_basis: TrajRidgeBasis::Present19,
            ridge_lambda_int: 4.0,
            ridge_lambda_main: 45.0,
            ridge_lambda_inter: 70.0,
            per_world_delta: false,
            kappa_gls: 12.0,
            delta_s1_beta: 1.0,
            delta_t1_beta: 0.85,
            support_k: 12,
            do_rounds: 1,
            min_mix_margin: 0.010,
            dust_ratio: 0.08,
            lcb_z: 0.75,
            bootstrap_draws: 16,
            bootstrap_dust: 0.15,
            union_raw_support: true,
            full_opp_readout: true,
        }
    }
}

#[derive(Clone, Copy)]
struct CalibObs {
    wi: u16,
    own_i: u16,
    opp_j: u16,
    block_id: u32,
    r_s1: f32,
    r_t1: f32,
    has_t1: bool,
}

struct TrajCalibState {
    calib_iters: u32,
    explore_iters: u32,
    traj_cfg: TrajPreviewConfig,
    scratch: TrajTurnScratch,
    active_slots: Vec<Option<Box<ActiveTrajGame>>>,
    cur_slot: usize,
    task_queue: std::collections::VecDeque<TrajTask>,
    s2_metas: Vec<WorldInteractMeta>,
    tail_metas: Vec<WorldInteractMeta>,
    obs_s1_n: Vec<Vec<u32>>,
    obs_s1_sum: Vec<Vec<f64>>,
    obs_t1_n: Vec<Vec<u32>>,
    obs_t1_sum: Vec<Vec<f64>>,
    own_mon_cnt: [u32; 6],
    own_lead_cnt: [u32; 6],
    own_bench_pair_cnt: [u32; 15],
    opp_mon_cnt: Vec<[u32; 6]>,
    opp_lead_cnt: Vec<[u32; 6]>,
    opp_bench_pair_cnt: Vec<[u32; 15]>,
    world_games: Vec<u32>,
    next_block_id: u32,
    games_completed: u32,
    #[cfg(not(target_arch = "wasm32"))]
    wave_scratches: Vec<TrajTurnScratch>,
}

enum SteppedPreviewPhase {
    TrajCalib,
    CoarseTier0,
    CoarseTier1,
    CoarseTier2,
    DoOpp {
        round: usize,
        do_cap_iters: u32,
        opp_do_cap: u32,
        supp_me: Vec<usize>,
        supp_p_sum: f64,
        wi: usize,
        candidates: Vec<usize>,
        cand_pos: usize,
        active_cand: Option<(usize, bool)>,
        pending_admit: Vec<usize>,
        admitted_opp: bool,
    },
    DoOppFinalize {
        round: usize,
        do_cap_iters: u32,
        admitted_opp: bool,
    },
    DoOwn {
        round: usize,
        do_cap_iters: u32,
        supp_opp: Vec<Vec<usize>>,
        candidates: Vec<usize>,
        cand_pos: usize,
        active_cand: Option<(usize, bool)>,
        pending_admit: Vec<usize>,
        admitted_opp: bool,
        admitted_me: bool,
    },
    DoOwnFinalize {
        round: usize,
        do_cap_iters: u32,
        admitted_opp: bool,
        admitted_me: bool,
    },
    Polish {
        polish_steps: u32,
    },
}

/// Incrementally steppable, slice-invariant Two-Stage Persistent-Tree Double-Oracle
/// Team Preview searcher driven 1 iteration at a time by `BlindSearch`.
/// Supports optional Control-Variate Multi-Turn Horizon Calibration (`TrajCalib`).
pub struct SteppedCfPreview {
    my_acts: Vec<SearchChoice>,
    side: usize,
    cfg: PreviewSearchConfig,
    own_canon: Vec<(usize, [u8; 3])>,
    own_tactical: [bool; 6],
    worlds: Vec<PreviewWorldData>,
    raw_stage1_vals: Vec<Vec<f64>>,
    delta_t1: Vec<Vec<f64>>,
    calib_cfg: Option<TrajCalibConfig>,
    calib: Option<Box<TrajCalibState>>,
    calib_obs: Vec<CalibObs>,
    calib_s2_metas: Vec<WorldInteractMeta>,
    calib_tail_metas: Vec<WorldInteractMeta>,
    calib_iters_spent: u32,
    s2_world_ids: Vec<usize>,
    tail_world_ids: Vec<usize>,
    s2_alloc_weights: Vec<f64>,
    s2_post_weights: Vec<f64>,
    tail_post_weights: Vec<f64>,
    s_me: Vec<usize>,
    s_opp: Vec<Vec<usize>>,
    coarse_per_w: Vec<u32>,
    cells: FxHashMap<(usize, usize, usize), CfPreviewCell>,
    eg_weights: EvalWeights,
    eg_playout: Playout,
    rollout_rules: crate::mcts::RolloutRules,
    path_buf: Vec<(usize, usize, usize)>,
    sol2: BayesianRmSolution,
    iters_done: u32,
    total_nodes: usize,
    current_work: Option<(usize, usize, usize, u32)>,
    work_queue: std::collections::VecDeque<(usize, usize, usize, u32)>,
    phase: SteppedPreviewPhase,
}

impl SteppedCfPreview {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        base: &Battle,
        dex: &Dex,
        belief: &Belief,
        obs: &crate::observe::Observer,
        side: usize,
        my_acts: &[SearchChoice],
        my_mask: Option<&[bool]>,
        c_ucb: f64,
        rng: &mut SplitMix64,
    ) -> Option<Self> {
        Self::try_new_with_calib(
            base, dex, belief, obs, side, my_acts, my_mask, c_ucb, None, rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new_calibrated(
        base: &Battle,
        dex: &Dex,
        belief: &Belief,
        obs: &crate::observe::Observer,
        side: usize,
        my_acts: &[SearchChoice],
        my_mask: Option<&[bool]>,
        c_ucb: f64,
        use_opp_prior: bool,
        rng: &mut SplitMix64,
    ) -> Option<Self> {
        Self::try_new_with_calib_and_prior(
            base,
            dex,
            belief,
            obs,
            side,
            my_acts,
            my_mask,
            c_ucb,
            None,
            Some(TrajCalibConfig::default()),
            use_opp_prior,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_calib(
        base: &Battle,
        dex: &Dex,
        belief: &Belief,
        obs: &crate::observe::Observer,
        side: usize,
        my_acts: &[SearchChoice],
        my_mask: Option<&[bool]>,
        c_ucb: f64,
        calib_cfg: Option<TrajCalibConfig>,
        rng: &mut SplitMix64,
    ) -> Option<Self> {
        let use_opp_prior = belief.has_preview_prior(obs);
        Self::try_new_with_calib_and_prior(
            base,
            dex,
            belief,
            obs,
            side,
            my_acts,
            my_mask,
            c_ucb,
            None,
            calib_cfg,
            use_opp_prior,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_budget(
        base: &Battle,
        dex: &Dex,
        belief: &Belief,
        obs: &crate::observe::Observer,
        side: usize,
        my_acts: &[SearchChoice],
        my_mask: Option<&[bool]>,
        c_ucb: f64,
        total_iters: u32,
        calib_cfg: Option<TrajCalibConfig>,
        use_opp_prior: bool,
        rng: &mut SplitMix64,
    ) -> Option<Self> {
        Self::try_new_with_calib_and_prior(
            base,
            dex,
            belief,
            obs,
            side,
            my_acts,
            my_mask,
            c_ucb,
            Some(total_iters),
            calib_cfg,
            use_opp_prior,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_with_calib_and_prior(
        base: &Battle,
        dex: &Dex,
        belief: &Belief,
        obs: &crate::observe::Observer,
        side: usize,
        my_acts: &[SearchChoice],
        my_mask: Option<&[bool]>,
        c_ucb: f64,
        total_iters_override: Option<u32>,
        calib_cfg: Option<TrajCalibConfig>,
        use_opp_prior: bool,
        rng: &mut SplitMix64,
    ) -> Option<Self> {
        if base.request_state != RequestState::TeamPreview {
            return None;
        }
        let opp = 1 - side;
        let order_matters = party_order_matters(dex, &base.sides[side].roster);
        let mut own_canon: Vec<(usize, [u8; 3])> = Vec::with_capacity(my_acts.len());
        let mut seen: Vec<[u8; 3]> = Vec::with_capacity(60);
        for (idx, &ch) in my_acts.iter().enumerate() {
            if my_mask.is_some_and(|m| !m[idx]) {
                continue;
            }
            let SearchChoice::Team(t) = ch else {
                return None;
            };
            if !order_matters && t[2] != 0 {
                let mut key = t;
                if key[1] > key[2] {
                    key.swap(1, 2);
                }
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
            }
            own_canon.push((idx, t));
        }
        let n_own = own_canon.len();
        if n_own <= 1 {
            return None;
        }

        let mut cfg = PreviewSearchConfig::default();
        if let Some(t) = total_iters_override {
            cfg.total_iters = t;
        }
        cfg.c_puct = (1.0 * (c_ucb / 0.4)).clamp(0.25, 4.0);
        if let Some(ref cc) = calib_cfg {
            cfg.support_k = cc.support_k.max(4);
            cfg.do_rounds = cc.do_rounds;
            cfg.policy_mode = PreviewPolicyMode::LcbGatedMixed {
                min_mix_margin: cc.min_mix_margin,
                dust_ratio: cc.dust_ratio,
                lcb_z: cc.lcb_z,
            };
        }

        let own_tactical = lead_tactical_flags(dex, base, side);
        let world_plan = belief.preview_world_distribution(cfg.max_stage1_worlds, rng);
        if world_plan.is_empty() {
            return None;
        }

        let mut det_worlds: Vec<(crate::belief::TeamPlanPick, f64, Battle)> =
            Vec::with_capacity(world_plan.len());
        for &(plan_pick, weight) in &world_plan {
            let mut sim_w = base.clone();
            sim_w.set_log_enabled(false);
            belief.determinize_in_place_planned(dex, &mut sim_w, obs, plan_pick, rng);
            sim_w.quick_claw_rolls = [false, false];
            if !is_compact_preview_supported(&sim_w, dex) {
                return None;
            }
            det_worlds.push((plan_pick, weight, sim_w));
        }

        let calib_active = calib_cfg
            .as_ref()
            .is_some_and(|cc| cc.calib_frac > 0.0 && cfg.total_iters >= 1024);
        let build_world_entry =
            |(plan_pick, weight, mut sim_w): (crate::belief::TeamPlanPick, f64, Battle)|
             -> Option<(PreviewWorldData, Option<WorldInteractMeta>)> {
                let (opp_legal, opp_canon) = canonical_preview_actions(dex, &mut sim_w, opp);
                let n_opp = opp_canon.len();
                if n_opp == 0 {
                    return None;
                }
                let opp_prior = if use_opp_prior {
                    let opp_order_matters = party_order_matters(dex, &sim_w.sides[opp].roster);
                    belief.preview_prior_probs_canonical(
                        plan_pick,
                        obs,
                        &opp_legal,
                        &opp_canon,
                        opp_order_matters,
                    )
                } else {
                    None
                };
                let opp_tactical = lead_tactical_flags(dex, &sim_w, opp);
                let party_lens = [sim_w.sides[0].party.len(), sim_w.sides[1].party.len()];
                let roster = CompactPreviewRoster::from_battle(&sim_w, dex, None);
                let pcache = PreviewTempoCache::build_for_preview_roster(&roster, party_lens);
                let meta = calib_active
                    .then(|| WorldInteractMeta::build(&roster, &pcache, party_lens));
                let mut stage1_vals = vec![0.5f64; n_own * n_opp];
                for (i, &(_, own_t)) in own_canon.iter().enumerate() {
                    for (j, &(_, opp_t)) in opp_canon.iter().enumerate() {
                        let picks = if side == 0 {
                            [own_t, opp_t]
                        } else {
                            [opp_t, own_t]
                        };
                        let (table, mut cb) = roster.build_turn1(picks, 0);
                        if cb.sides[0].request == 1 && cb.sides[1].request == 1 {
                            cb.quick_claw_roll = 0;
                        }
                        let sliced = pcache.slice_for(&cb);
                        let v0 = evaluate_cf_value(&cb, &table, Some(&sliced), cfg.leaf_temp);
                        stage1_vals[i * n_opp + j] = if side == 0 { v0 } else { 1.0 - v0 };
                    }
                }
                Some((
                    PreviewWorldData {
                        weight,
                        opp_canon,
                        opp_tactical,
                        opp_prior,
                        compact: Some((roster, pcache)),
                        stage1_vals,
                    },
                    meta,
                ))
            };

        let mut worlds: Vec<PreviewWorldData> = Vec::with_capacity(det_worlds.len());
        let mut all_metas: Vec<WorldInteractMeta> = Vec::with_capacity(det_worlds.len());
        #[cfg(not(target_arch = "wasm32"))]
        let stage1_threads = crate::threads::poll_threads_now().min(det_worlds.len());
        #[cfg(target_arch = "wasm32")]
        let stage1_threads = 1usize;

        #[cfg(not(target_arch = "wasm32"))]
        if stage1_threads > 1 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let n_w = det_worlds.len();
            let mut inputs: Vec<Option<(crate::belief::TeamPlanPick, f64, Battle)>> =
                det_worlds.into_iter().map(Some).collect();
            let mut outputs: Vec<Option<(PreviewWorldData, Option<WorldInteractMeta>)>> =
                (0..n_w).map(|_| None).collect();
            // Partition indices statically by worker using AtomicUsize dynamic claiming
            // through Mutex-free disjoint slots via a chunked work queue.
            let next_idx = AtomicUsize::new(0);
            let inputs_mu = std::sync::Mutex::new(&mut inputs);
            let outputs_mu = std::sync::Mutex::new(&mut outputs);
            let build_ref = &build_world_entry;
            std::thread::scope(|s| {
                let run_worker = || loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_w {
                        break;
                    }
                    let item = inputs_mu.lock().unwrap()[idx].take().unwrap();
                    let res = build_ref(item);
                    outputs_mu.lock().unwrap()[idx] = res;
                };
                for _ in 1..stage1_threads {
                    s.spawn(run_worker);
                }
                run_worker();
            });
            for entry in outputs.into_iter().flatten() {
                worlds.push(entry.0);
                if let Some(m) = entry.1 {
                    all_metas.push(m);
                }
            }
        } else {
            for item in det_worlds {
                if let Some((wd, meta)) = build_world_entry(item) {
                    worlds.push(wd);
                    if let Some(m) = meta {
                        all_metas.push(m);
                    }
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            for item in det_worlds {
                if let Some((wd, meta)) = build_world_entry(item) {
                    worlds.push(wd);
                    if let Some(m) = meta {
                        all_metas.push(m);
                    }
                }
            }
        }
        if worlds.is_empty() {
            return None;
        }

        let w_sum: f64 = worlds.iter().map(|w| w.weight).sum();
        let w_len = worlds.len() as f64;
        for w in &mut worlds {
            w.weight = if w_sum > 0.0 {
                w.weight / w_sum
            } else {
                1.0 / w_len
            };
        }

        let s1_slices: Vec<(f64, usize, &[f64])> = worlds
            .iter()
            .map(|w| (w.weight, w.opp_canon.len(), w.stage1_vals.as_slice()))
            .collect();
        let s1_priors: Vec<Option<&[f64]>> =
            worlds.iter().map(|w| w.opp_prior.as_deref()).collect();
        let sol1 = solve_bayesian_rm_plus_with_priors(
            n_own,
            &s1_slices,
            &s1_priors,
            cfg.rm_sweeps_stage1,
        );

        let mut ordered_worlds: Vec<usize> = (0..worlds.len()).collect();
        ordered_worlds.sort_by(|&a, &b| worlds[b].weight.total_cmp(&worlds[a].weight));
        let n_w2 = ordered_worlds.len().min(cfg.max_stage2_worlds.max(1));
        let s2_world_ids: Vec<usize> = ordered_worlds[..n_w2].to_vec();
        let tail_world_ids: Vec<usize> = ordered_worlds[n_w2..].to_vec();

        let w2_sum: f64 = s2_world_ids.iter().map(|&w| worlds[w].weight).sum();
        let s2_alloc_weights: Vec<f64> = s2_world_ids
            .iter()
            .map(|&w| {
                if w2_sum > 0.0 {
                    worlds[w].weight / w2_sum
                } else {
                    1.0 / (n_w2 as f64)
                }
            })
            .collect();
        let w_all_sum: f64 = ordered_worlds.iter().map(|&w| worlds[w].weight).sum();
        let norm_w = |w_id: usize| -> f64 {
            if w_all_sum > 0.0 {
                worlds[w_id].weight / w_all_sum
            } else {
                1.0 / (ordered_worlds.len().max(1) as f64)
            }
        };
        let s2_post_weights: Vec<f64> = s2_world_ids.iter().map(|&w| norm_w(w)).collect();
        let tail_post_weights: Vec<f64> = tail_world_ids.iter().map(|&w| norm_w(w)).collect();

        let k_eff = if n_w2 >= 4 {
            cfg.support_k.min(8)
        } else {
            cfg.support_k
        };
        let s_me = select_diverse_support(
            &own_canon,
            &sol1.own_policy,
            &sol1.row_vs_q,
            &sol1.row_guarantees,
            &own_tactical,
            k_eff,
        );
        let mut s_opp: Vec<Vec<usize>> = Vec::with_capacity(n_w2);
        for &w_id in &s2_world_ids {
            let wd = &worlds[w_id];
            let m = wd.opp_canon.len();
            let opp_ev: Vec<f64> = sol1.col_vs_p[w_id].iter().map(|&v| 1.0 - v).collect();
            if let Some(ref qp) = wd.opp_prior {
                s_opp.push(select_prior_opp_support(qp, &opp_ev, k_eff));
                continue;
            }
            let mut opp_guar = vec![1.0f64; m];
            for j in 0..m {
                let mut mx = 0.0f64;
                for i in 0..n_own {
                    let v = wd.stage1_vals[i * m + j];
                    if v > mx {
                        mx = v;
                    }
                }
                opp_guar[j] = 1.0 - mx;
            }
            s_opp.push(select_diverse_support(
                &wd.opp_canon,
                &sol1.opp_policies[w_id],
                &opp_ev,
                &opp_guar,
                &wd.opp_tactical,
                k_eff,
            ));
        }
        if s_me.is_empty() || s_opp.iter().any(Vec::is_empty) {
            return None;
        }

        let raw_stage1_vals: Vec<Vec<f64>> = if calib_active {
            worlds.iter().map(|w| w.stage1_vals.clone()).collect()
        } else {
            Vec::new()
        };
        let delta_t1: Vec<Vec<f64>> = if calib_active {
            s2_world_ids
                .iter()
                .map(|&w_id| vec![0.0f64; n_own * worlds[w_id].opp_canon.len()])
                .collect()
        } else {
            Vec::new()
        };

        let (calib, phase, work_queue) = if calib_active {
            let cc = calib_cfg.as_ref().unwrap();
            let calib_iters =
                ((f64::from(cfg.total_iters) * cc.calib_frac.clamp(0.05, 0.70)).round() as u32)
                    .max(512);
            let traj_cfg = TrajPreviewConfig {
                total_iters: calib_iters,
                iters_per_turn: cc.iters_per_turn.max(16),
                turn1_iters: cc.turn1_iters,
                rb_exit: RbExitMode::CondSearchVroot {
                    max_alive: cc.rb_max_alive,
                    eval_iters: cc.rb_eval_iters,
                },
                ridge_basis: cc.ridge_basis,
                ridge_lambda_main: cc.ridge_lambda_main,
                ridge_lambda_inter: cc.ridge_lambda_inter,
                ridge_gls: true,
                ridge_shared_multiworld: true,
                kappa: cc.kappa_gls,
                crn_mode: TrajCrnMode::PairedCrnStratified,
                c_puct: cfg.c_puct,
                fpu_red: cfg.fpu_red,
                puct_eps: cfg.puct_eps,
                use_cf_policy: cfg.use_cf_policy,
                leaf_temp: cfg.leaf_temp,
                stepped_slots: 4,
                ..TrajPreviewConfig::default()
            };
            let s2_metas = s2_world_ids.iter().map(|&w_id| all_metas[w_id].clone()).collect();
            let tail_metas = tail_world_ids.iter().map(|&w_id| all_metas[w_id].clone()).collect();
            let obs_s1_n: Vec<Vec<u32>> = s2_world_ids
                .iter()
                .map(|&w_id| vec![0u32; n_own * worlds[w_id].opp_canon.len()])
                .collect();
            let obs_s1_sum: Vec<Vec<f64>> = s2_world_ids
                .iter()
                .map(|&w_id| vec![0.0f64; n_own * worlds[w_id].opp_canon.len()])
                .collect();
            let obs_t1_n: Vec<Vec<u32>> = s2_world_ids
                .iter()
                .map(|&w_id| vec![0u32; n_own * worlds[w_id].opp_canon.len()])
                .collect();
            let obs_t1_sum: Vec<Vec<f64>> = s2_world_ids
                .iter()
                .map(|&w_id| vec![0.0f64; n_own * worlds[w_id].opp_canon.len()])
                .collect();
            let st = TrajCalibState {
                calib_iters,
                explore_iters: calib_iters / 2,
                traj_cfg,
                scratch: TrajTurnScratch::new(),
                active_slots: (0..4).map(|_| None).collect(),
                cur_slot: 0,
                task_queue: std::collections::VecDeque::with_capacity(16),
                s2_metas,
                tail_metas,
                obs_s1_n,
                obs_s1_sum,
                obs_t1_n,
                obs_t1_sum,
                own_mon_cnt: [0; 6],
                own_lead_cnt: [0; 6],
                own_bench_pair_cnt: [0; 15],
                opp_mon_cnt: vec![[0; 6]; n_w2],
                opp_lead_cnt: vec![[0; 6]; n_w2],
                opp_bench_pair_cnt: vec![[0; 15]; n_w2],
                world_games: vec![0; n_w2],
                next_block_id: 0,
                games_completed: 0,
                #[cfg(not(target_arch = "wasm32"))]
                wave_scratches: Vec::new(),
            };
            (
                Some(Box::new(st)),
                SteppedPreviewPhase::TrajCalib,
                std::collections::VecDeque::with_capacity(s_me.len() * 2),
            )
        } else {
            let mut wq = std::collections::VecDeque::with_capacity(s_me.len() * 2);
            let first_opp = s_opp[0][0];
            for &own_i in &s_me {
                wq.push_back((0usize, own_i, first_opp, 1u32));
            }
            (None, SteppedPreviewPhase::CoarseTier0, wq)
        };

        let coarse_budget = (u64::from(cfg.total_iters) * 45 / 100) as u32;
        let coarse_cap = (cfg.total_iters / 320).clamp(cfg.coarse_iters.min(640), 640).max(1);
        let mut coarse_per_w = vec![cfg.coarse_iters; n_w2];
        for wi in 0..n_w2 {
            let w_budget = ((f64::from(coarse_budget) * s2_alloc_weights[wi]).round() as u32).max(1);
            let n_c = (s_me.len() * s_opp[wi].len()).max(1) as u32;
            coarse_per_w[wi] = (w_budget / n_c).clamp(coarse_cap.min(32), coarse_cap);
        }

        let eg_weights = EvalWeights::default();
        let eg_playout = Playout::Heavy {
            turns: 8,
            eps: 0.2,
            weights: eg_weights.clone(),
        };
        let rollout_rules = RmConfig::default().rollout_rules();

        Some(Self {
            my_acts: my_acts.to_vec(),
            side,
            cfg,
            own_canon,
            own_tactical,
            worlds,
            raw_stage1_vals,
            delta_t1,
            calib_cfg,
            calib,
            calib_obs: Vec::new(),
            calib_s2_metas: Vec::new(),
            calib_tail_metas: Vec::new(),
            calib_iters_spent: 0,
            s2_world_ids,
            tail_world_ids,
            s2_alloc_weights,
            s2_post_weights,
            tail_post_weights,
            s_me,
            s_opp,
            coarse_per_w,
            cells: FxHashMap::default(),
            eg_weights,
            eg_playout,
            rollout_rules,
            path_buf: Vec::with_capacity(64),
            sol2: sol1,
            iters_done: 0,
            total_nodes: 0,
            current_work: None,
            work_queue,
            phase,
        })
    }

    pub fn node_count(&self) -> usize {
        self.total_nodes
    }

    pub fn iters_done(&self) -> u32 {
        self.iters_done
    }

    #[inline]
    fn cell_val_mine(&self, wi: usize, own_i: usize, opp_j: usize) -> f64 {
        let w_id = self.s2_world_ids[wi];
        let m_full = self.worlds[w_id].opp_canon.len();
        let idx = own_i * m_full + opp_j;
        if let Some(cell) = self.cells.get(&(wi, own_i, opp_j)) {
            let v0 = cell.value0(self.cfg.cell_readout);
            let v_t1 = if self.side == 0 { v0 } else { 1.0 - v0 };
            let dt = self
                .delta_t1
                .get(wi)
                .and_then(|v| v.get(idx))
                .copied()
                .unwrap_or(0.0);
            (v_t1 + dt).clamp(0.01, 0.99)
        } else {
            self.worlds[w_id].stage1_vals[idx]
        }
    }

    fn fit_calib_ridge(
        &self,
        cc: &TrajCalibConfig,
        s2_metas: &[WorldInteractMeta],
        obs_n: &[Vec<u32>],
        obs_sum: &[Vec<f64>],
    ) -> ([f64; MAX_RIDGE_DIM], Vec<[f64; MAX_RIDGE_DIM]>) {
        let n_own = self.own_canon.len();
        let n_w2 = self.s2_world_ids.len();
        let basis = cc.ridge_basis;
        let dim = basis.dim();
        let main_end = basis.main_end();
        let kappa = cc.kappa_gls.max(0.5);
        let mut feats = [(0usize, 0.0f64); MAX_RIDGE_NNZ];

        // 1. Fit shared residual ridge across all Stage-2 worlds.
        let mut theta_shared = [0.0f64; MAX_RIDGE_DIM];
        {
            let mut ata = [[0.0f64; MAX_RIDGE_DIM]; MAX_RIDGE_DIM];
            let mut atb = [0.0f64; MAX_RIDGE_DIM];
            let mut any_obs = false;
            for wi in 0..n_w2 {
                let w_id = self.s2_world_ids[wi];
                let wd = &self.worlds[w_id];
                let m = wd.opp_canon.len();
                let meta = &s2_metas[wi];
                for i in 0..n_own {
                    let own_t = self.own_canon[i].1;
                    for j in 0..m {
                        let idx = i * m + j;
                        let n = obs_n[wi][idx];
                        if n == 0 {
                            continue;
                        }
                        any_obs = true;
                        let nf = f64::from(n);
                        let r_bar = obs_sum[wi][idx] / nf;
                        let w_cell = (kappa + 1.0) * nf / (kappa + nf);
                        let nnz = extract_ridge_features(
                            basis,
                            self.side,
                            own_t,
                            wd.opp_canon[j].1,
                            meta,
                            &mut feats,
                        );
                        for a in 0..nnz {
                            let (fa, va) = feats[a];
                            atb[fa] += w_cell * va * r_bar;
                            for b in 0..=a {
                                let (fb, vb) = feats[b];
                                let prod = w_cell * va * vb;
                                ata[fa][fb] += prod;
                                if fa != fb {
                                    ata[fb][fa] += prod;
                                }
                            }
                        }
                    }
                }
            }
            if any_obs {
                theta_shared = solve_spd_cholesky_split(
                    dim,
                    main_end,
                    &ata,
                    &atb,
                    cc.ridge_lambda_int,
                    cc.ridge_lambda_main,
                    cc.ridge_lambda_inter,
                );
            }
        }

        // 2. Shrunk per-world residual deltas when W > 1 (optional; disabled by default to prevent W=8 overfitting).
        let mut deltas_w = vec![[0.0f64; MAX_RIDGE_DIM]; n_w2];
        if n_w2 > 1 && cc.per_world_delta {
            for wi in 0..n_w2 {
                let w_id = self.s2_world_ids[wi];
                let wd = &self.worlds[w_id];
                let m = wd.opp_canon.len();
                let meta = &s2_metas[wi];
                let mut ata = [[0.0f64; MAX_RIDGE_DIM]; MAX_RIDGE_DIM];
                let mut atb = [0.0f64; MAX_RIDGE_DIM];
                let mut any_w = false;
                for i in 0..n_own {
                    let own_t = self.own_canon[i].1;
                    for j in 0..m {
                        let idx = i * m + j;
                        let n = obs_n[wi][idx];
                        if n == 0 {
                            continue;
                        }
                        any_w = true;
                        let nf = f64::from(n);
                        let nnz = extract_ridge_features(
                            basis,
                            self.side,
                            own_t,
                            wd.opp_canon[j].1,
                            meta,
                            &mut feats,
                        );
                        let mut shared_pred = 0.0;
                        for &(f, v) in &feats[..nnz] {
                            shared_pred += theta_shared[f] * v;
                        }
                        let r_rem = (obs_sum[wi][idx] / nf) - shared_pred;
                        let w_cell = (kappa + 1.0) * nf / (kappa + nf);
                        for a in 0..nnz {
                            let (fa, va) = feats[a];
                            atb[fa] += w_cell * va * r_rem;
                            for b in 0..=a {
                                let (fb, vb) = feats[b];
                                let prod = w_cell * va * vb;
                                ata[fa][fb] += prod;
                                if fa != fb {
                                    ata[fb][fa] += prod;
                                }
                            }
                        }
                    }
                }
                if any_w {
                    deltas_w[wi] = solve_spd_cholesky_split(
                        dim,
                        main_end,
                        &ata,
                        &atb,
                        2.0,
                        cc.ridge_lambda_main * 2.0,
                        cc.ridge_lambda_inter * 2.0,
                    );
                }
            }
        }
        (theta_shared, deltas_w)
    }

    fn enqueue_calib_batch(&mut self, rng: &mut SplitMix64) {
        let n_own = self.own_canon.len();
        let n_w2 = self.s2_world_ids.len();
        let cc = self.calib_cfg.clone().unwrap();

        let (wi, in_explore) = {
            let cal = self.calib.as_ref().unwrap();
            let mut best_wi = 0usize;
            let mut best_ratio = f64::INFINITY;
            for w in 0..n_w2 {
                let ratio = f64::from(cal.world_games[w]) / self.s2_alloc_weights[w].max(1e-6);
                if ratio < best_ratio {
                    best_ratio = ratio;
                    best_wi = w;
                }
            }
            (best_wi, self.iters_done < cal.explore_iters)
        };
        let w_id = self.s2_world_ids[wi];
        let m = self.worlds[w_id].opp_canon.len();

        let score_triple = |t: [u8; 3],
                            mon_cnt: &[u32; 6],
                            lead_cnt: &[u32; 6],
                            bp_cnt: &[u32; 15]|
         -> f64 {
            let mut sc = 0.0;
            for (pos, &s) in t.iter().enumerate() {
                if s >= 1 && (s as usize) <= 6 {
                    let idx = s as usize - 1;
                    sc += f64::from(mon_cnt[idx]) * 1.0;
                    if pos == 0 {
                        sc += f64::from(lead_cnt[idx]) * 0.7;
                    }
                }
            }
            if let Some(bp) = bench_pair_index(t) {
                sc += f64::from(bp_cnt[bp]) * 0.5;
            }
            sc
        };

        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(4);
        if in_explore {
            let cal = self.calib.as_ref().unwrap();
            let mut used_i: Vec<usize> = Vec::with_capacity(4);
            let mut used_j: Vec<usize> = Vec::with_capacity(4);
            for _ in 0..4 {
                let mut best_i = 0usize;
                let mut best_si = f64::INFINITY;
                for i in 0..n_own {
                    if used_i.contains(&i) {
                        continue;
                    }
                    let sc = score_triple(
                        self.own_canon[i].1,
                        &cal.own_mon_cnt,
                        &cal.own_lead_cnt,
                        &cal.own_bench_pair_cnt,
                    ) + rng.next_f64() * 0.05;
                    if sc < best_si {
                        best_si = sc;
                        best_i = i;
                    }
                }
                let best_j = if let Some(ref qp) = self.worlds[w_id].opp_prior {
                    sample_dist(qp, rng.next_f64())
                } else {
                    let mut best_j = 0usize;
                    let mut best_sj = f64::INFINITY;
                    for j in 0..m {
                        if used_j.contains(&j) {
                            continue;
                        }
                        let sc = score_triple(
                            self.worlds[w_id].opp_canon[j].1,
                            &cal.opp_mon_cnt[wi],
                            &cal.opp_lead_cnt[wi],
                            &cal.opp_bench_pair_cnt[wi],
                        ) + rng.next_f64() * 0.05;
                        if sc < best_sj {
                            best_sj = sc;
                            best_j = j;
                        }
                    }
                    used_j.push(best_j);
                    best_j
                };
                used_i.push(best_i);
                pairs.push((best_i, best_j));
            }
        } else {
            // Equilibrium-guided DO trajectories on the current calibrated Stage-1 + Ridge matrix!
            let (theta_s1, dw_s1) = {
                let cal = self.calib.as_ref().unwrap();
                self.fit_calib_ridge(&cc, &cal.s2_metas, &cal.obs_s1_n, &cal.obs_s1_sum)
            };
            let basis = cc.ridge_basis;
            let mut feats = [(0usize, 0.0f64); MAX_RIDGE_NNZ];
            let mut mats: Vec<Vec<f64>> = Vec::with_capacity(n_w2);
            let mut col_lens: Vec<usize> = Vec::with_capacity(n_w2);
            {
                let cal = self.calib.as_ref().unwrap();
                for w in 0..n_w2 {
                    let wid = self.s2_world_ids[w];
                    let wd = &self.worlds[wid];
                    let mw = wd.opp_canon.len();
                    let meta = &cal.s2_metas[w];
                    let mut mat = vec![0.5f64; n_own * mw];
                    for i in 0..n_own {
                        let own_t = self.own_canon[i].1;
                        for j in 0..mw {
                            let idx = i * mw + j;
                            let nnz = extract_ridge_features(
                                basis,
                                self.side,
                                own_t,
                                wd.opp_canon[j].1,
                                meta,
                                &mut feats,
                            );
                            let mut corr = 0.0;
                            for &(f, v) in &feats[..nnz] {
                                corr += (theta_s1[f] + dw_s1[w][f]) * v;
                            }
                            mat[idx] = (self.raw_stage1_vals[wid][idx] + cc.delta_s1_beta * corr)
                                .clamp(0.02, 0.98);
                        }
                    }
                    mats.push(mat);
                    col_lens.push(mw);
                }
            }
            let slices: Vec<(f64, usize, &[f64])> = (0..n_w2)
                .map(|w| (self.s2_alloc_weights[w], col_lens[w], mats[w].as_slice()))
                .collect();
            let priors: Vec<Option<&[f64]>> = (0..n_w2)
                .map(|w| self.worlds[self.s2_world_ids[w]].opp_prior.as_deref())
                .collect();
            let sol = solve_bayesian_rm_plus_with_priors(n_own, &slices, &priors, 250);
            let cal = self.calib.as_ref().unwrap();

            // 1. Paired own challenger vs incumbent against equilibrium opponent.
            let j_tgt = sample_dist(&sol.opp_policies[wi], rng.next_f64());
            let i_inc = sample_dist(&sol.own_policy, rng.next_f64());
            let mut own_cands: Vec<(usize, f64)> = (0..n_own)
                .filter(|&i| i != i_inc)
                .map(|i| {
                    let n = cal.obs_s1_n[wi][i * m + j_tgt];
                    (i, sol.row_vs_q[i] + 0.08 / f64::from(n + 1).sqrt())
                })
                .collect();
            own_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
            let i_ch = own_cands.first().map_or(i_inc, |&(i, _)| i);
            pairs.push((i_inc, j_tgt));
            pairs.push((i_ch, j_tgt));

            // 2. Paired opp challenger vs incumbent against equilibrium own pick.
            let i_tgt = sample_dist(&sol.own_policy, rng.next_f64());
            let j_inc = sample_dist(&sol.opp_policies[wi], rng.next_f64());
            let j_ch = if let Some(ref qp) = self.worlds[w_id].opp_prior {
                (0..m)
                    .filter(|&j| j != j_inc)
                    .max_by(|&a, &b| {
                        let sa = qp[a] / f64::from(cal.obs_s1_n[wi][i_tgt * m + a] + 1).sqrt();
                        let sb = qp[b] / f64::from(cal.obs_s1_n[wi][i_tgt * m + b] + 1).sqrt();
                        sa.total_cmp(&sb)
                    })
                    .unwrap_or(j_inc)
            } else {
                let mut opp_cands: Vec<(usize, f64)> = (0..m)
                    .filter(|&j| j != j_inc)
                    .map(|j| {
                        let n = cal.obs_s1_n[wi][i_tgt * m + j];
                        (j, (1.0 - sol.col_vs_p[wi][j]) + 0.08 / f64::from(n + 1).sqrt())
                    })
                    .collect();
                opp_cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                opp_cands.first().map_or(j_inc, |&(j, _)| j)
            };
            pairs.push((i_tgt, j_inc));
            pairs.push((i_tgt, j_ch));
        }

        let cal = self.calib.as_mut().unwrap();
        let blk = cal.next_block_id;
        cal.next_block_id += 1;
        let shared_seed = rng.next();
        for &(ri, cj) in &pairs {
            let own_t = self.own_canon[ri].1;
            let opp_t = self.worlds[w_id].opp_canon[cj].1;
            for (pos, &s) in own_t.iter().enumerate() {
                if s >= 1 && (s as usize) <= 6 {
                    let idx = s as usize - 1;
                    cal.own_mon_cnt[idx] += 1;
                    if pos == 0 {
                        cal.own_lead_cnt[idx] += 1;
                    }
                }
            }
            if let Some(bp) = bench_pair_index(own_t) {
                cal.own_bench_pair_cnt[bp] += 1;
            }
            for (pos, &s) in opp_t.iter().enumerate() {
                if s >= 1 && (s as usize) <= 6 {
                    let idx = s as usize - 1;
                    cal.opp_mon_cnt[wi][idx] += 1;
                    if pos == 0 {
                        cal.opp_lead_cnt[wi][idx] += 1;
                    }
                }
            }
            if let Some(bp) = bench_pair_index(opp_t) {
                cal.opp_bench_pair_cnt[wi][bp] += 1;
            }
            cal.world_games[wi] += 1;
            let visit_k = cal.obs_s1_n[wi][ri * m + cj];
            cal.task_queue.push_back(TrajTask {
                wi,
                own_i: ri,
                opp_j: cj,
                block_id: blk,
                game_seed: shared_seed,
                cell_visit_k: visit_k,
            });
        }
    }

    fn finalize_calib(&mut self) {
        let Some(cal) = self.calib.take() else {
            return;
        };
        let cc = self.calib_cfg.clone().unwrap();
        let n_own = self.own_canon.len();
        let n_w2 = self.s2_world_ids.len();
        let basis = cc.ridge_basis;
        let mut feats = [(0usize, 0.0f64); MAX_RIDGE_NNZ];

        // 1. Fit Stage-1 horizon delta (V_traj - raw_stage1) and update `worlds[*].stage1_vals`.
        let (theta_s1, dw_s1) =
            self.fit_calib_ridge(&cc, &cal.s2_metas, &cal.obs_s1_n, &cal.obs_s1_sum);
        for wi in 0..n_w2 {
            let w_id = self.s2_world_ids[wi];
            let m = self.worlds[w_id].opp_canon.len();
            let meta = &cal.s2_metas[wi];
            for i in 0..n_own {
                let own_t = self.own_canon[i].1;
                for j in 0..m {
                    let idx = i * m + j;
                    let nnz = extract_ridge_features(
                        basis,
                        self.side,
                        own_t,
                        self.worlds[w_id].opp_canon[j].1,
                        meta,
                        &mut feats,
                    );
                    let mut corr = 0.0;
                    for &(f, v) in &feats[..nnz] {
                        corr += (theta_s1[f] + dw_s1[wi][f]) * v;
                    }
                    self.worlds[w_id].stage1_vals[idx] =
                        (self.raw_stage1_vals[w_id][idx] + cc.delta_s1_beta * corr)
                            .clamp(0.02, 0.98);
                }
            }
        }
        // Transfer 75% of shared species-level horizon delta to tail belief worlds.
        for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
            let m = self.worlds[w_id].opp_canon.len();
            let meta = &cal.tail_metas[ti];
            for i in 0..n_own {
                let own_t = self.own_canon[i].1;
                for j in 0..m {
                    let idx = i * m + j;
                    let nnz = extract_ridge_features(
                        basis,
                        self.side,
                        own_t,
                        self.worlds[w_id].opp_canon[j].1,
                        meta,
                        &mut feats,
                    );
                    let mut corr = 0.0;
                    for &(f, v) in &feats[..nnz] {
                        corr += theta_s1[f] * v;
                    }
                    self.worlds[w_id].stage1_vals[idx] =
                        (self.raw_stage1_vals[w_id][idx] + 0.75 * cc.delta_s1_beta * corr)
                            .clamp(0.02, 0.98);
                }
            }
        }

        // 2. Fit Stage-2 Turn-1 control-variate delta (V_traj - V_T1) for every S2 world.
        let (theta_t1, dw_t1) =
            self.fit_calib_ridge(&cc, &cal.s2_metas, &cal.obs_t1_n, &cal.obs_t1_sum);
        for wi in 0..n_w2 {
            let w_id = self.s2_world_ids[wi];
            let m = self.worlds[w_id].opp_canon.len();
            let meta = &cal.s2_metas[wi];
            for i in 0..n_own {
                let own_t = self.own_canon[i].1;
                for j in 0..m {
                    let idx = i * m + j;
                    let nnz = extract_ridge_features(
                        basis,
                        self.side,
                        own_t,
                        self.worlds[w_id].opp_canon[j].1,
                        meta,
                        &mut feats,
                    );
                    let mut corr = 0.0;
                    for &(f, v) in &feats[..nnz] {
                        corr += (theta_t1[f] + dw_t1[wi][f]) * v;
                    }
                    self.delta_t1[wi][idx] = (cc.delta_t1_beta * corr).clamp(-0.35, 0.35);
                }
            }
        }

        // 3. Re-solve calibrated Stage-1 equilibrium and re-select Stage-2 diverse support!
        let s1_slices: Vec<(f64, usize, &[f64])> = self
            .worlds
            .iter()
            .map(|w| (w.weight, w.opp_canon.len(), w.stage1_vals.as_slice()))
            .collect();
        let s1_priors: Vec<Option<&[f64]>> =
            self.worlds.iter().map(|w| w.opp_prior.as_deref()).collect();
        let sol1 = solve_bayesian_rm_plus_with_priors(
            n_own,
            &s1_slices,
            &s1_priors,
            self.cfg.rm_sweeps_stage1,
        );
        let k_eff = if n_w2 >= 4 {
            self.cfg.support_k.min(8)
        } else {
            self.cfg.support_k
        };
        let k_cal = if cc.union_raw_support {
            (k_eff * 2 / 3).max(4)
        } else {
            k_eff
        };
        let mut new_s_me = select_diverse_support(
            &self.own_canon,
            &sol1.own_policy,
            &sol1.row_vs_q,
            &sol1.row_guarantees,
            &self.own_tactical,
            k_cal,
        );
        if cc.union_raw_support {
            for &raw_i in &self.s_me {
                if new_s_me.len() >= k_eff {
                    break;
                }
                if !new_s_me.contains(&raw_i) {
                    new_s_me.push(raw_i);
                }
            }
        }
        let mut new_s_opp: Vec<Vec<usize>> = Vec::with_capacity(n_w2);
        for (wi, &w_id) in self.s2_world_ids.iter().enumerate() {
            let wd = &self.worlds[w_id];
            let m = wd.opp_canon.len();
            let opp_ev: Vec<f64> = sol1.col_vs_p[w_id].iter().map(|&v| 1.0 - v).collect();
            let mut so = if let Some(ref qp) = wd.opp_prior {
                select_prior_opp_support(qp, &opp_ev, k_cal)
            } else {
                let mut opp_guar = vec![1.0f64; m];
                for j in 0..m {
                    let mut mx = 0.0f64;
                    for i in 0..n_own {
                        let v = wd.stage1_vals[i * m + j];
                        if v > mx {
                            mx = v;
                        }
                    }
                    opp_guar[j] = 1.0 - mx;
                }
                select_diverse_support(
                    &wd.opp_canon,
                    &sol1.opp_policies[w_id],
                    &opp_ev,
                    &opp_guar,
                    &wd.opp_tactical,
                    k_cal,
                )
            };
            if cc.union_raw_support {
                for &raw_j in &self.s_opp[wi] {
                    if so.len() >= k_eff {
                        break;
                    }
                    if !so.contains(&raw_j) {
                        so.push(raw_j);
                    }
                }
            }
            new_s_opp.push(so);
        }
        if !new_s_me.is_empty() && !new_s_opp.iter().any(Vec::is_empty) {
            self.s_me = new_s_me;
            self.s_opp = new_s_opp;
        }
        self.sol2 = sol1;

        // 4. Recompute Stage-2 Coarse budget from remaining iterations and kick off CoarseTier0.
        self.calib_s2_metas = cal.s2_metas;
        self.calib_tail_metas = cal.tail_metas;
        self.calib_iters_spent = self.iters_done;
        let rem_budget = self.cfg.total_iters.saturating_sub(self.iters_done).max(1024);
        let coarse_budget = (u64::from(rem_budget) * 45 / 100) as u32;
        let coarse_cap = (rem_budget / 256).clamp(self.cfg.coarse_iters.min(640), 640).max(1);
        for wi in 0..n_w2 {
            let w_budget =
                ((f64::from(coarse_budget) * self.s2_alloc_weights[wi]).round() as u32).max(1);
            let n_c = (self.s_me.len() * self.s_opp[wi].len()).max(1) as u32;
            self.coarse_per_w[wi] = (w_budget / n_c).clamp(coarse_cap.min(32), coarse_cap);
        }

        self.work_queue.clear();
        let first_opp = self.s_opp[0][0];
        for &own_i in &self.s_me {
            self.work_queue.push_back((0usize, own_i, first_opp, 1u32));
        }
        self.phase = SteppedPreviewPhase::CoarseTier0;
    }

    fn step_calib_one(&mut self, rng: &mut SplitMix64) -> (usize, SearchChoice, f64, f64, u32) {
        let n_slots = self.calib.as_ref().unwrap().active_slots.len();
        loop {
            let need_spawn = {
                let cal = self.calib.as_ref().unwrap();
                cal.active_slots[cal.cur_slot].is_none()
            };
            if need_spawn {
                if self.calib.as_ref().unwrap().task_queue.is_empty() {
                    self.enqueue_calib_batch(rng);
                }
                let cal = self.calib.as_mut().unwrap();
                let task = cal.task_queue.pop_front().unwrap();
                let w_id = self.s2_world_ids[task.wi];
                let wd = &self.worlds[w_id];
                let (ref roster, ref pcache) = wd.compact.as_ref().unwrap();
                let own_t = self.own_canon[task.own_i].1;
                let opp_t = wd.opp_canon[task.opp_j].1;
                let picks = if self.side == 0 {
                    [own_t, opp_t]
                } else {
                    [opp_t, own_t]
                };
                cal.active_slots[cal.cur_slot] = Some(Box::new(ActiveTrajGame::new(
                    task.wi,
                    task.own_i,
                    task.opp_j,
                    task.block_id,
                    roster,
                    pcache,
                    picks,
                    task.game_seed,
                    task.cell_visit_k,
                    cal.traj_cfg.crn_mode,
                    0,
                )));
            }

            let mut slot_game = {
                let cal = self.calib.as_mut().unwrap();
                cal.active_slots[cal.cur_slot].take().unwrap()
            };
            if !slot_game.turn_ready {
                let done_opt = {
                    let cal = self.calib.as_mut().unwrap();
                    slot_game.prepare_next_turn(&cal.traj_cfg, &mut cal.scratch)
                };
                if let Some((v0, _rb)) = done_opt {
                    let wi = slot_game.wi;
                    let own_i = slot_game.own_i;
                    let opp_j = slot_game.opp_j;
                    let v_mine = if self.side == 0 { v0 } else { 1.0 - v0 };
                    let w_id = self.s2_world_ids[wi];
                    let m = self.worlds[w_id].opp_canon.len();
                    let idx = own_i * m + opp_j;
                    let cal = self.calib.as_mut().unwrap();
                    let r_s1 = v_mine - self.raw_stage1_vals[w_id][idx];
                    cal.obs_s1_n[wi][idx] += 1;
                    cal.obs_s1_sum[wi][idx] += r_s1;
                    let (r_t1, has_t1) = if let Some(t1_v0) = slot_game.turn1_v0 {
                        let t1_mine = if self.side == 0 { t1_v0 } else { 1.0 - t1_v0 };
                        let d = v_mine - t1_mine;
                        cal.obs_t1_n[wi][idx] += 1;
                        cal.obs_t1_sum[wi][idx] += d;
                        (d as f32, true)
                    } else {
                        (0.0, false)
                    };
                    cal.games_completed += 1;
                    cal.cur_slot = (cal.cur_slot + 1) % n_slots;
                    self.calib_obs.push(CalibObs {
                        wi: wi as u16,
                        own_i: own_i as u16,
                        opp_j: opp_j as u16,
                        block_id: slot_game.block_id,
                        r_s1: r_s1 as f32,
                        r_t1,
                        has_t1,
                    });
                    continue;
                }
            }

            let (val0, depth, added) = {
                let cal = self.calib.as_mut().unwrap();
                cal.scratch.step_puct_iter(
                    &slot_game.turn_root_cb,
                    &slot_game.table,
                    &slot_game.cache,
                    slot_game.turn_cap,
                    cal.traj_cfg.c_puct,
                    cal.traj_cfg.fpu_red,
                    cal.traj_cfg.puct_eps,
                    cal.traj_cfg.use_cf_policy,
                    cal.traj_cfg.leaf_temp,
                    &mut slot_game.turn_rng,
                )
            };
            self.total_nodes += added;
            self.iters_done += 1;
            slot_game.turn_iters_done += 1;
            if slot_game.turn1_v0.is_none()
                && slot_game.cb.turn == 1
                && slot_game.turn_iters_done.saturating_mul(2) > slot_game.turn_target_iters
            {
                slot_game.t1_late_sum += val0;
                slot_game.t1_late_n += 1;
            }

            let wi = slot_game.wi;
            let own_i = slot_game.own_i;
            let opp_j = slot_game.opp_j;
            let opp_t = self.worlds[self.s2_world_ids[wi]].opp_canon[opp_j].1;

            if slot_game.turn_iters_done >= slot_game.turn_target_iters {
                if slot_game.turn1_v0.is_none() && slot_game.cb.turn == 1 {
                    let cal = self.calib.as_ref().unwrap();
                    let t1_v0 = if slot_game.t1_late_n > 0 {
                        (slot_game.t1_late_sum / f64::from(slot_game.t1_late_n)).clamp(0.0, 1.0)
                    } else {
                        cal.scratch.readout_turn().1
                    };
                    slot_game.turn1_v0 = Some(t1_v0);
                }
                let finished = {
                    let cal = self.calib.as_ref().unwrap();
                    slot_game.finish_turn(&cal.scratch)
                };
                let mut completed_obs: Option<CalibObs> = None;
                let cal = self.calib.as_mut().unwrap();
                if let Some((final_v0, _rb)) = finished {
                    let v_mine = if self.side == 0 {
                        final_v0
                    } else {
                        1.0 - final_v0
                    };
                    let w_id = self.s2_world_ids[wi];
                    let m = self.worlds[w_id].opp_canon.len();
                    let idx = own_i * m + opp_j;
                    let r_s1 = v_mine - self.raw_stage1_vals[w_id][idx];
                    cal.obs_s1_n[wi][idx] += 1;
                    cal.obs_s1_sum[wi][idx] += r_s1;
                    let (r_t1, has_t1) = if let Some(t1_v0) = slot_game.turn1_v0 {
                        let t1_mine = if self.side == 0 { t1_v0 } else { 1.0 - t1_v0 };
                        let d = v_mine - t1_mine;
                        cal.obs_t1_n[wi][idx] += 1;
                        cal.obs_t1_sum[wi][idx] += d;
                        (d as f32, true)
                    } else {
                        (0.0, false)
                    };
                    cal.games_completed += 1;
                    completed_obs = Some(CalibObs {
                        wi: wi as u16,
                        own_i: own_i as u16,
                        opp_j: opp_j as u16,
                        block_id: slot_game.block_id,
                        r_s1: r_s1 as f32,
                        r_t1,
                        has_t1,
                    });
                } else {
                    cal.active_slots[cal.cur_slot] = Some(slot_game);
                }
                cal.cur_slot = (cal.cur_slot + 1) % n_slots;
                if let Some(obs) = completed_obs {
                    self.calib_obs.push(obs);
                }
            } else {
                let cal = self.calib.as_mut().unwrap();
                cal.active_slots[cal.cur_slot] = Some(slot_game);
            }

            if self.iters_done >= self.calib.as_ref().unwrap().calib_iters {
                self.finalize_calib();
            }

            let val_mine = if self.side == 0 { val0 } else { 1.0 - val0 };
            let own_orig_idx = self.own_canon[own_i].0;
            return (own_orig_idx, SearchChoice::Team(opp_t), val0, val_mine, depth);
        }
    }

    /// Execute a parallel wave of `2..=4` independent `TrajCalib` active-slot turns when
    /// `threads > 1` on native targets, committing all stats and observations in exact
    /// round-robin slot order for 0-ULP bit-identity with sequential `step_calib_one`.
    ///
    /// Returns `(iters_executed, progressed)`. When `progressed == false`, caller should
    /// advance one iteration via `step_one`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_calib_wave<F>(
        &mut self,
        max_iters: u32,
        threads: usize,
        mut on_iter: F,
    ) -> (u32, bool)
    where
        F: FnMut(usize, SearchChoice, f64, f64, u32),
    {
        if threads <= 1 || self.calib.is_none() {
            return (0, false);
        }
        let (k, start_slot, n_slots, traj_cfg) = {
            let cal = self.calib.as_ref().unwrap();
            let n_slots = cal.active_slots.len();
            let max_k = n_slots.min(threads);
            let mut k = 0usize;
            while k < max_k {
                let s = (cal.cur_slot + k) % n_slots;
                if cal.active_slots[s]
                    .as_ref()
                    .is_some_and(|g| !g.turn_ready)
                {
                    k += 1;
                } else {
                    break;
                }
            }
            if k < 2 {
                return (0, false);
            }
            let rb_eval = match cal.traj_cfg.rb_exit {
                RbExitMode::CondSearchVroot { eval_iters, .. } => eval_iters,
                _ => 0,
            };
            let max_turn_iters = cal
                .traj_cfg
                .turn1_iters
                .max(cal.traj_cfg.iters_per_turn)
                .max(rb_eval)
                .max(1);
            let rem_calib = cal.calib_iters.saturating_sub(self.iters_done);
            let budget = rem_calib.min(max_iters);
            let affordable = (budget / max_turn_iters) as usize;
            let k = k.min(affordable);
            if k < 2 {
                return (0, false);
            }
            (k, cal.cur_slot, n_slots, cal.traj_cfg.clone())
        };

        enum WaveOutcome {
            FinishedBeforeTurn {
                slot_idx: usize,
                game: Box<ActiveTrajGame>,
                v0: f64,
            },
            RanTurn {
                slot_idx: usize,
                game: Box<ActiveTrajGame>,
                iters_out: Vec<(f64, u32)>,
                added_nodes: usize,
                finished: Option<(f64, bool)>,
            },
        }

        let mut tasks: Vec<(usize, Box<ActiveTrajGame>, TrajTurnScratch)> = Vec::with_capacity(k);
        {
            let cal = self.calib.as_mut().unwrap();
            while cal.wave_scratches.len() < k {
                cal.wave_scratches.push(TrajTurnScratch::new());
            }
            for offset in 0..k {
                let s = (start_slot + offset) % n_slots;
                let g = cal.active_slots[s].take().unwrap();
                let scr = cal.wave_scratches.pop().unwrap();
                tasks.push((s, g, scr));
            }
        }

        let cfg_for_wave = traj_cfg.clone();
        let results = crate::threads::run_parallel_ordered(
            threads.min(k),
            tasks,
            move |(slot_idx, mut slot_game, mut scratch)| {
                let outcome = if let Some((v0, _rb)) =
                    slot_game.prepare_next_turn(&cfg_for_wave, &mut scratch)
                {
                    WaveOutcome::FinishedBeforeTurn {
                        slot_idx,
                        game: slot_game,
                        v0,
                    }
                } else {
                    let target = slot_game.turn_target_iters;
                    let mut iters_out: Vec<(f64, u32)> = Vec::with_capacity(target as usize);
                    let mut added_nodes = 0usize;
                    while slot_game.turn_iters_done < target {
                        let (val0, depth, added) = scratch.step_puct_iter(
                            &slot_game.turn_root_cb,
                            &slot_game.table,
                            &slot_game.cache,
                            slot_game.turn_cap,
                            cfg_for_wave.c_puct,
                            cfg_for_wave.fpu_red,
                            cfg_for_wave.puct_eps,
                            cfg_for_wave.use_cf_policy,
                            cfg_for_wave.leaf_temp,
                            &mut slot_game.turn_rng,
                        );
                        added_nodes += added;
                        slot_game.turn_iters_done += 1;
                        if slot_game.turn1_v0.is_none()
                            && slot_game.cb.turn == 1
                            && slot_game.turn_iters_done.saturating_mul(2) > target
                        {
                            slot_game.t1_late_sum += val0;
                            slot_game.t1_late_n += 1;
                        }
                        iters_out.push((val0, depth));
                    }
                    if slot_game.turn1_v0.is_none() && slot_game.cb.turn == 1 {
                        let t1_v0 = if slot_game.t1_late_n > 0 {
                            (slot_game.t1_late_sum / f64::from(slot_game.t1_late_n))
                                .clamp(0.0, 1.0)
                        } else {
                            scratch.readout_turn().1
                        };
                        slot_game.turn1_v0 = Some(t1_v0);
                    }
                    let finished = slot_game.finish_turn(&scratch);
                    WaveOutcome::RanTurn {
                        slot_idx,
                        game: slot_game,
                        iters_out,
                        added_nodes,
                        finished,
                    }
                };
                (outcome, scratch)
            },
        );

        let mut outcomes: Vec<WaveOutcome> = Vec::with_capacity(k);
        {
            let cal = self.calib.as_mut().unwrap();
            for (outcome, scratch) in results {
                cal.wave_scratches.push(scratch);
                outcomes.push(outcome);
            }
        }

        let mut total_iters = 0u32;
        for outcome in outcomes {
            match outcome {
                WaveOutcome::FinishedBeforeTurn {
                    slot_idx,
                    game,
                    v0,
                } => {
                    let wi = game.wi;
                    let own_i = game.own_i;
                    let opp_j = game.opp_j;
                    let v_mine = if self.side == 0 { v0 } else { 1.0 - v0 };
                    let w_id = self.s2_world_ids[wi];
                    let m = self.worlds[w_id].opp_canon.len();
                    let idx = own_i * m + opp_j;
                    let r_s1 = v_mine - self.raw_stage1_vals[w_id][idx];
                    let (r_t1, has_t1) = {
                        let cal = self.calib.as_mut().unwrap();
                        cal.obs_s1_n[wi][idx] += 1;
                        cal.obs_s1_sum[wi][idx] += r_s1;
                        let pair = if let Some(t1_v0) = game.turn1_v0 {
                            let t1_mine = if self.side == 0 { t1_v0 } else { 1.0 - t1_v0 };
                            let d = v_mine - t1_mine;
                            cal.obs_t1_n[wi][idx] += 1;
                            cal.obs_t1_sum[wi][idx] += d;
                            (d as f32, true)
                        } else {
                            (0.0, false)
                        };
                        cal.games_completed += 1;
                        cal.cur_slot = (slot_idx + 1) % n_slots;
                        pair
                    };
                    self.calib_obs.push(CalibObs {
                        wi: wi as u16,
                        own_i: own_i as u16,
                        opp_j: opp_j as u16,
                        block_id: game.block_id,
                        r_s1: r_s1 as f32,
                        r_t1,
                        has_t1,
                    });
                }
                WaveOutcome::RanTurn {
                    slot_idx,
                    game,
                    iters_out,
                    added_nodes,
                    finished,
                } => {
                    let wi = game.wi;
                    let own_i = game.own_i;
                    let opp_j = game.opp_j;
                    let w_id = self.s2_world_ids[wi];
                    let opp_t = self.worlds[w_id].opp_canon[opp_j].1;
                    let own_orig_idx = self.own_canon[own_i].0;
                    let opp_choice = SearchChoice::Team(opp_t);
                    self.total_nodes += added_nodes;
                    let n_it = iters_out.len() as u32;
                    self.iters_done += n_it;
                    total_iters += n_it;
                    for (val0, depth) in iters_out {
                        let val_mine = if self.side == 0 { val0 } else { 1.0 - val0 };
                        on_iter(own_orig_idx, opp_choice, val0, val_mine, depth);
                    }
                    let mut completed_obs: Option<CalibObs> = None;
                    {
                        let cal = self.calib.as_mut().unwrap();
                        if let Some((final_v0, _rb)) = finished {
                            let v_mine = if self.side == 0 {
                                final_v0
                            } else {
                                1.0 - final_v0
                            };
                            let m = self.worlds[w_id].opp_canon.len();
                            let idx = own_i * m + opp_j;
                            let r_s1 = v_mine - self.raw_stage1_vals[w_id][idx];
                            cal.obs_s1_n[wi][idx] += 1;
                            cal.obs_s1_sum[wi][idx] += r_s1;
                            let (r_t1, has_t1) = if let Some(t1_v0) = game.turn1_v0 {
                                let t1_mine = if self.side == 0 { t1_v0 } else { 1.0 - t1_v0 };
                                let d = v_mine - t1_mine;
                                cal.obs_t1_n[wi][idx] += 1;
                                cal.obs_t1_sum[wi][idx] += d;
                                (d as f32, true)
                            } else {
                                (0.0, false)
                            };
                            cal.games_completed += 1;
                            completed_obs = Some(CalibObs {
                                wi: wi as u16,
                                own_i: own_i as u16,
                                opp_j: opp_j as u16,
                                block_id: game.block_id,
                                r_s1: r_s1 as f32,
                                r_t1,
                                has_t1,
                            });
                        } else {
                            cal.active_slots[slot_idx] = Some(game);
                        }
                        cal.cur_slot = (slot_idx + 1) % n_slots;
                    }
                    if let Some(obs) = completed_obs {
                        self.calib_obs.push(obs);
                    }
                }
            }
        }

        if self.iters_done >= self.calib.as_ref().unwrap().calib_iters {
            self.finalize_calib();
        }
        (total_iters, true)
    }

    fn solve_subgame(&self, sweeps: u32) -> (Vec<Vec<f64>>, BayesianRmSolution) {
        let k_me = self.s_me.len();
        let n_w2 = self.s2_world_ids.len();
        let n_tail = self.tail_world_ids.len();
        let mut mats: Vec<Vec<f64>> = Vec::with_capacity(n_w2 + n_tail);
        let mut col_lens: Vec<usize> = Vec::with_capacity(n_w2 + n_tail);
        let mut w_list: Vec<f64> = Vec::with_capacity(n_w2 + n_tail);
        let mut sub_priors: Vec<Option<Vec<f64>>> = Vec::with_capacity(n_w2 + n_tail);
        for wi in 0..n_w2 {
            let w_id = self.s2_world_ids[wi];
            let k_opp = self.s_opp[wi].len();
            let mut mat = vec![0.5f64; k_me * k_opp];
            for (ri, &own_i) in self.s_me.iter().enumerate() {
                for (cj, &opp_j) in self.s_opp[wi].iter().enumerate() {
                    mat[ri * k_opp + cj] = self.cell_val_mine(wi, own_i, opp_j);
                }
            }
            mats.push(mat);
            col_lens.push(k_opp);
            w_list.push(self.s2_post_weights[wi]);
            sub_priors.push(restrict_opp_prior(
                self.worlds[w_id].opp_prior.as_deref(),
                &self.s_opp[wi],
            ));
        }
        for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
            let wd = &self.worlds[w_id];
            let m_full = wd.opp_canon.len();
            let mut mat = vec![0.5f64; k_me * m_full];
            for (ri, &own_i) in self.s_me.iter().enumerate() {
                let src = &wd.stage1_vals[own_i * m_full..(own_i + 1) * m_full];
                mat[ri * m_full..(ri + 1) * m_full].copy_from_slice(src);
            }
            mats.push(mat);
            col_lens.push(m_full);
            w_list.push(self.tail_post_weights[ti]);
            sub_priors.push(wd.opp_prior.clone());
        }
        let slices: Vec<(f64, usize, &[f64])> = (0..mats.len())
            .map(|idx| (w_list[idx], col_lens[idx], mats[idx].as_slice()))
            .collect();
        let prior_refs: Vec<Option<&[f64]>> = sub_priors.iter().map(|p| p.as_deref()).collect();
        let sol = solve_bayesian_rm_plus_with_priors(k_me, &slices, &prior_refs, sweeps);
        (mats, sol)
    }

    fn build_do_opp_candidates(&self, wi: usize, supp_me: &[usize], supp_p_sum: f64) -> Vec<usize> {
        let n_w2 = self.s2_world_ids.len();
        if n_w2 > 1 && self.s2_alloc_weights[wi] < 0.04 {
            return Vec::new();
        }
        let wd = &self.worlds[self.s2_world_ids[wi]];
        if wd.opp_prior.is_some() {
            return Vec::new();
        }
        let m_full = wd.opp_canon.len();
        let mut outside: Vec<(usize, f64)> = Vec::new();
        for j in 0..m_full {
            if self.s_opp[wi].contains(&j) {
                continue;
            }
            let mut ev = 0.0;
            for &ri in supp_me {
                let pw = if supp_p_sum > 0.0 {
                    self.sol2.own_policy[ri] / supp_p_sum
                } else {
                    1.0 / (supp_me.len() as f64)
                };
                ev += pw * wd.stage1_vals[self.s_me[ri] * m_full + j];
            }
            outside.push((j, ev));
        }
        outside.sort_by(|a, b| a.1.total_cmp(&b.1));
        outside
            .into_iter()
            .take(self.cfg.do_candidates)
            .map(|(j, _)| j)
            .collect()
    }

    fn start_do_round(&mut self, round: usize, do_cap_iters: u32, opp_do_cap: u32) {
        let mut supp_me: Vec<usize> = (0..self.s_me.len())
            .filter(|&ri| self.sol2.own_policy[ri] >= 0.02)
            .collect();
        if supp_me.is_empty() {
            if let Some(best_r) = (0..self.s_me.len())
                .max_by(|&a, &b| self.sol2.own_policy[a].total_cmp(&self.sol2.own_policy[b]))
            {
                supp_me.push(best_r);
            }
        }
        let supp_p_sum: f64 = supp_me.iter().map(|&ri| self.sol2.own_policy[ri]).sum();
        let candidates = self.build_do_opp_candidates(0, &supp_me, supp_p_sum);
        self.phase = SteppedPreviewPhase::DoOpp {
            round,
            do_cap_iters,
            opp_do_cap,
            supp_me,
            supp_p_sum,
            wi: 0,
            candidates,
            cand_pos: 0,
            active_cand: None,
            pending_admit: Vec::new(),
            admitted_opp: false,
        };
    }

    fn start_do_own(&mut self, round: usize, do_cap_iters: u32, admitted_opp: bool) {
        let n_w2 = self.s2_world_ids.len();
        let supp_opp: Vec<Vec<usize>> = (0..n_w2)
            .map(|wi| {
                let mut v: Vec<usize> = (0..self.s_opp[wi].len())
                    .filter(|&cj| self.sol2.opp_policies[wi][cj] >= 0.02)
                    .collect();
                if v.is_empty() {
                    if let Some(bc) = (0..self.s_opp[wi].len()).max_by(|&a, &b| {
                        self.sol2.opp_policies[wi][a].total_cmp(&self.sol2.opp_policies[wi][b])
                    }) {
                        v.push(bc);
                    }
                }
                v
            })
            .collect();
        let n_own = self.own_canon.len();
        let mut outside_me: Vec<(usize, f64)> = Vec::new();
        for i in 0..n_own {
            if self.s_me.contains(&i) {
                continue;
            }
            let mut ev = 0.0;
            for wi in 0..n_w2 {
                let wd = &self.worlds[self.s2_world_ids[wi]];
                let m_full = wd.opp_canon.len();
                let qsum: f64 = supp_opp[wi]
                    .iter()
                    .map(|&cj| self.sol2.opp_policies[wi][cj])
                    .sum();
                let mut ev_w = 0.0;
                for &cj in &supp_opp[wi] {
                    let qw = if qsum > 0.0 {
                        self.sol2.opp_policies[wi][cj] / qsum
                    } else {
                        1.0 / (supp_opp[wi].len() as f64)
                    };
                    ev_w += qw * wd.stage1_vals[i * m_full + self.s_opp[wi][cj]];
                }
                ev += self.s2_post_weights[wi] * ev_w;
            }
            for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
                let wd = &self.worlds[w_id];
                let m_full = wd.opp_canon.len();
                let q_tail = &self.sol2.opp_policies[n_w2 + ti];
                let mut ev_w = 0.0;
                for j in 0..m_full {
                    let qj = q_tail[j];
                    if qj > 0.0 {
                        ev_w += qj * wd.stage1_vals[i * m_full + j];
                    }
                }
                ev += self.tail_post_weights[ti] * ev_w;
            }
            outside_me.push((i, ev));
        }
        outside_me.sort_by(|a, b| b.1.total_cmp(&a.1));
        let candidates: Vec<usize> = outside_me
            .into_iter()
            .take(self.cfg.do_candidates)
            .map(|(i, _)| i)
            .collect();
        self.phase = SteppedPreviewPhase::DoOwn {
            round,
            do_cap_iters,
            supp_opp,
            candidates,
            cand_pos: 0,
            active_cand: None,
            pending_admit: Vec::new(),
            admitted_opp,
            admitted_me: false,
        };
    }

    fn advance_phase(&mut self) {
        let n_w2 = self.s2_world_ids.len();
        loop {
            if !self.work_queue.is_empty() {
                return;
            }
            let phase = std::mem::replace(
                &mut self.phase,
                SteppedPreviewPhase::Polish { polish_steps: 0 },
            );
            match phase {
                SteppedPreviewPhase::TrajCalib => {
                    self.phase = SteppedPreviewPhase::TrajCalib;
                    return;
                }
                SteppedPreviewPhase::CoarseTier0 => {
                    for wi in 0..n_w2 {
                        let target = self.coarse_per_w[wi].min(32);
                        for &own_i in &self.s_me {
                            for &opp_j in &self.s_opp[wi] {
                                let cur = self
                                    .cells
                                    .get(&(wi, own_i, opp_j))
                                    .map_or(0, |c| c.total_n);
                                if target > cur {
                                    self.work_queue.push_back((wi, own_i, opp_j, target - cur));
                                }
                            }
                        }
                    }
                    self.phase = SteppedPreviewPhase::CoarseTier1;
                }
                SteppedPreviewPhase::CoarseTier1 => {
                    let mut budget_rem = self.cfg.total_iters.saturating_sub(self.iters_done);
                    for wi in 0..n_w2 {
                        let target = self.coarse_per_w[wi];
                        for &own_i in &self.s_me {
                            for &opp_j in &self.s_opp[wi] {
                                if budget_rem == 0 {
                                    break;
                                }
                                let cur = self
                                    .cells
                                    .get(&(wi, own_i, opp_j))
                                    .map_or(0, |c| c.total_n);
                                if target > cur {
                                    let add = (target - cur).min(budget_rem);
                                    self.work_queue.push_back((wi, own_i, opp_j, add));
                                    budget_rem -= add;
                                }
                            }
                        }
                    }
                    self.phase = SteppedPreviewPhase::CoarseTier2;
                }
                SteppedPreviewPhase::CoarseTier2 => {
                    let (_, sol2) = self.solve_subgame(600);
                    self.sol2 = sol2;
                    let rem_after_calib =
                        self.cfg.total_iters.saturating_sub(self.calib_iters_spent);
                    let do_cap_iters = self
                        .calib_iters_spent
                        .saturating_add((u64::from(rem_after_calib) * 65 / 100) as u32);
                    if self.cfg.do_rounds > 0 && self.iters_done < do_cap_iters {
                        let opp_do_cap = self.iters_done.saturating_add(
                            (do_cap_iters.saturating_sub(self.iters_done)) * 60 / 100,
                        );
                        self.start_do_round(0, do_cap_iters, opp_do_cap);
                    } else {
                        self.phase = SteppedPreviewPhase::Polish { polish_steps: 0 };
                    }
                }
                SteppedPreviewPhase::DoOpp {
                    round,
                    do_cap_iters,
                    opp_do_cap,
                    supp_me,
                    supp_p_sum,
                    mut wi,
                    mut candidates,
                    mut cand_pos,
                    mut active_cand,
                    mut pending_admit,
                    mut admitted_opp,
                } => {
                    if let Some((cand_j, probed_all)) = active_cand.take() {
                        if probed_all {
                            let mut ev2 = 0.0;
                            for &ri in &supp_me {
                                let own_i = self.s_me[ri];
                                let pw = if supp_p_sum > 0.0 {
                                    self.sol2.own_policy[ri] / supp_p_sum
                                } else {
                                    1.0 / (supp_me.len() as f64)
                                };
                                let v = self.cell_val_mine(wi, own_i, cand_j);
                                ev2 += pw * v;
                            }
                            if ev2 < self.sol2.world_values[wi] - self.cfg.do_margin {
                                pending_admit.push(cand_j);
                            }
                        }
                    }

                    if wi < n_w2 && cand_pos < candidates.len() && self.iters_done < opp_do_cap {
                        let cand_j = candidates[cand_pos];
                        cand_pos += 1;
                        let do_step_w = self.coarse_per_w[wi].clamp(64, self.cfg.do_iters.max(192));
                        let mut rem = opp_do_cap.saturating_sub(self.iters_done);
                        let mut probed_all = true;
                        for &ri in &supp_me {
                            let step_n = do_step_w.min(rem);
                            if step_n == 0 {
                                probed_all = false;
                                break;
                            }
                            self.work_queue.push_back((wi, self.s_me[ri], cand_j, step_n));
                            rem -= step_n;
                        }
                        active_cand = Some((cand_j, probed_all));
                        self.phase = SteppedPreviewPhase::DoOpp {
                            round,
                            do_cap_iters,
                            opp_do_cap,
                            supp_me,
                            supp_p_sum,
                            wi,
                            candidates,
                            cand_pos,
                            active_cand,
                            pending_admit,
                            admitted_opp,
                        };
                        continue;
                    }

                    // Finished probing candidates for world `wi`: admit violators and fill.
                    if wi < n_w2 && !pending_admit.is_empty() {
                        let do_step_w = self.coarse_per_w[wi].clamp(64, self.cfg.do_iters.max(192));
                        let per_fill = (do_step_w / 2).clamp(48, 128);
                        let mut rem = opp_do_cap.saturating_sub(self.iters_done);
                        for cand_j in pending_admit.drain(..) {
                            if self.s_opp[wi].contains(&cand_j) {
                                continue;
                            }
                            let missing = self
                                .s_me
                                .iter()
                                .filter(|&&own_i| !self.cells.contains_key(&(wi, own_i, cand_j)))
                                .count() as u32;
                            if rem < missing.saturating_mul(per_fill) {
                                continue;
                            }
                            self.s_opp[wi].push(cand_j);
                            admitted_opp = true;
                            for &own_i in &self.s_me {
                                if self.cells.contains_key(&(wi, own_i, cand_j)) {
                                    continue;
                                }
                                let step_n = per_fill.min(rem);
                                if step_n > 0 {
                                    self.work_queue.push_back((wi, own_i, cand_j, step_n));
                                    rem -= step_n;
                                }
                            }
                        }
                    }

                    wi += 1;
                    if wi < n_w2 && self.iters_done < opp_do_cap {
                        candidates = self.build_do_opp_candidates(wi, &supp_me, supp_p_sum);
                        cand_pos = 0;
                        self.phase = SteppedPreviewPhase::DoOpp {
                            round,
                            do_cap_iters,
                            opp_do_cap,
                            supp_me,
                            supp_p_sum,
                            wi,
                            candidates,
                            cand_pos,
                            active_cand: None,
                            pending_admit: Vec::new(),
                            admitted_opp,
                        };
                    } else {
                        // Drain any newly enqueued admission fill cells BEFORE re-solving `sol2`
                        // and transitioning to Own BR / Polish.
                        self.phase = SteppedPreviewPhase::DoOppFinalize {
                            round,
                            do_cap_iters,
                            admitted_opp,
                        };
                    }
                }
                SteppedPreviewPhase::DoOppFinalize {
                    round,
                    do_cap_iters,
                    admitted_opp,
                } => {
                    if admitted_opp {
                        let (_, updated) = self.solve_subgame(600);
                        self.sol2 = updated;
                    }
                    if self.iters_done < do_cap_iters {
                        self.start_do_own(round, do_cap_iters, admitted_opp);
                    } else {
                        self.phase = SteppedPreviewPhase::Polish { polish_steps: 0 };
                    }
                }
                SteppedPreviewPhase::DoOwn {
                    round,
                    do_cap_iters,
                    supp_opp,
                    candidates,
                    mut cand_pos,
                    mut active_cand,
                    mut pending_admit,
                    admitted_opp,
                    mut admitted_me,
                } => {
                    if let Some((cand_i, probed_all)) = active_cand.take() {
                        if probed_all {
                            let mut ev2 = 0.0;
                            for wi in 0..n_w2 {
                                let qsum: f64 = supp_opp[wi]
                                    .iter()
                                    .map(|&cj| self.sol2.opp_policies[wi][cj])
                                    .sum();
                                let mut ev_w = 0.0;
                                for &cj in &supp_opp[wi] {
                                    let opp_j = self.s_opp[wi][cj];
                                    let qw = if qsum > 0.0 {
                                        self.sol2.opp_policies[wi][cj] / qsum
                                    } else {
                                        1.0 / (supp_opp[wi].len() as f64)
                                    };
                                    let v = self.cell_val_mine(wi, cand_i, opp_j);
                                    ev_w += qw * v;
                                }
                                ev2 += self.s2_post_weights[wi] * ev_w;
                            }
                            for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
                                let wd = &self.worlds[w_id];
                                let m_full = wd.opp_canon.len();
                                let q_tail = &self.sol2.opp_policies[n_w2 + ti];
                                let mut ev_w = 0.0;
                                for j in 0..m_full {
                                    let qj = q_tail[j];
                                    if qj > 0.0 {
                                        ev_w += qj * wd.stage1_vals[cand_i * m_full + j];
                                    }
                                }
                                ev2 += self.tail_post_weights[ti] * ev_w;
                            }
                            if ev2 > self.sol2.value + self.cfg.do_margin {
                                pending_admit.push(cand_i);
                            }
                        }
                    }

                    if cand_pos < candidates.len() && self.iters_done < do_cap_iters {
                        let cand_i = candidates[cand_pos];
                        cand_pos += 1;
                        let mut rem = do_cap_iters.saturating_sub(self.iters_done);
                        let mut probed_all = true;
                        for wi in 0..n_w2 {
                            let do_step_w = self.coarse_per_w[wi].clamp(64, self.cfg.do_iters.max(192));
                            for &cj in &supp_opp[wi] {
                                let step_n = do_step_w.min(rem);
                                if step_n == 0 {
                                    probed_all = false;
                                    break;
                                }
                                self.work_queue.push_back((wi, cand_i, self.s_opp[wi][cj], step_n));
                                rem -= step_n;
                            }
                            if !probed_all {
                                break;
                            }
                        }
                        active_cand = Some((cand_i, probed_all));
                        self.phase = SteppedPreviewPhase::DoOwn {
                            round,
                            do_cap_iters,
                            supp_opp,
                            candidates,
                            cand_pos,
                            active_cand,
                            pending_admit,
                            admitted_opp,
                            admitted_me,
                        };
                        continue;
                    }

                    // Admit winning outside own candidates and enqueue missing fills.
                    if !pending_admit.is_empty() {
                        let per_fill = (self.coarse_per_w[0] / 2).clamp(48, 128);
                        let mut rem = do_cap_iters.saturating_sub(self.iters_done);
                        for cand_i in pending_admit.drain(..) {
                            if self.s_me.contains(&cand_i) {
                                continue;
                            }
                            let mut missing = 0u32;
                            for wi in 0..n_w2 {
                                missing += self.s_opp[wi]
                                    .iter()
                                    .filter(|&&opp_j| !self.cells.contains_key(&(wi, cand_i, opp_j)))
                                    .count() as u32;
                            }
                            if rem < missing.saturating_mul(per_fill) {
                                continue;
                            }
                            self.s_me.push(cand_i);
                            admitted_me = true;
                            for wi in 0..n_w2 {
                                for &opp_j in &self.s_opp[wi] {
                                    if self.cells.contains_key(&(wi, cand_i, opp_j)) {
                                        continue;
                                    }
                                    let step_n = per_fill.min(rem);
                                    if step_n > 0 {
                                        self.work_queue.push_back((wi, cand_i, opp_j, step_n));
                                        rem -= step_n;
                                    }
                                }
                            }
                        }
                    }

                    // Drain any newly enqueued admission fill cells BEFORE re-solving `sol2`
                    // and entering the next DO round or Polish.
                    self.phase = SteppedPreviewPhase::DoOwnFinalize {
                        round,
                        do_cap_iters,
                        admitted_opp,
                        admitted_me,
                    };
                }
                SteppedPreviewPhase::DoOwnFinalize {
                    round,
                    do_cap_iters,
                    admitted_opp,
                    admitted_me,
                } => {
                    if admitted_me {
                        let (_, updated) = self.solve_subgame(600);
                        self.sol2 = updated;
                    }
                    if round + 1 < self.cfg.do_rounds
                        && (admitted_opp || admitted_me)
                        && self.iters_done < do_cap_iters
                    {
                        let opp_do_cap = self.iters_done.saturating_add(
                            (do_cap_iters.saturating_sub(self.iters_done)) * 60 / 100,
                        );
                        self.start_do_round(round + 1, do_cap_iters, opp_do_cap);
                    } else {
                        self.phase = SteppedPreviewPhase::Polish { polish_steps: 0 };
                    }
                }
                SteppedPreviewPhase::Polish { mut polish_steps } => {
                    if polish_steps > 0 && polish_steps % 8 == 0 {
                        let (_, updated) = self.solve_subgame(600);
                        self.sol2 = updated;
                    }
                    let mut active_rows: Vec<usize> = (0..self.s_me.len())
                        .filter(|&ri| {
                            self.sol2.own_policy[ri] >= 0.01
                                || self.sol2.row_vs_q[ri] >= self.sol2.value - self.cfg.polish_gap
                        })
                        .collect();
                    let pure_r_opt = (0..self.s_me.len()).max_by(|&a, &b| {
                        self.sol2.row_guarantees[a].total_cmp(&self.sol2.row_guarantees[b])
                    });
                    if let Some(pure_r) = pure_r_opt {
                        if !active_rows.contains(&pure_r) {
                            active_rows.push(pure_r);
                        }
                    }
                    if active_rows.len() < 2 {
                        let mut ord: Vec<usize> = (0..self.s_me.len()).collect();
                        ord.sort_by(|&a, &b| {
                            self.sol2.row_vs_q[b].total_cmp(&self.sol2.row_vs_q[a])
                        });
                        for ri in ord {
                            if active_rows.len() >= 2 {
                                break;
                            }
                            if !active_rows.contains(&ri) {
                                active_rows.push(ri);
                            }
                        }
                    }

                    let mut best_target: Option<(usize, usize, usize, f64)> = None;
                    let mut best_uncapped: Option<(usize, usize, usize, f64)> = None;
                    for wi in 0..n_w2 {
                        let cell_cap_w = (self.coarse_per_w[wi].saturating_mul(4)).clamp(512, 2048);
                        let mut active_cols: Vec<usize> = (0..self.s_opp[wi].len())
                            .filter(|&cj| {
                                self.sol2.opp_policies[wi][cj] >= 0.01
                                    || self.sol2.col_vs_p[wi][cj]
                                        <= self.sol2.world_values[wi] + self.cfg.polish_gap
                            })
                            .collect();
                        if let Some(pure_r) = pure_r_opt {
                            let own_i = self.s_me[pure_r];
                            if self.worlds[self.s2_world_ids[wi]].opp_prior.is_none() {
                                if let Some(worst_cj) = (0..self.s_opp[wi].len()).min_by(|&a, &b| {
                                    let va = self.cell_val_mine(wi, own_i, self.s_opp[wi][a]);
                                    let vb = self.cell_val_mine(wi, own_i, self.s_opp[wi][b]);
                                    va.total_cmp(&vb)
                                }) {
                                    if !active_cols.contains(&worst_cj) {
                                        active_cols.push(worst_cj);
                                    }
                                }
                            }
                        }
                        if active_cols.len() < 2 {
                            let mut ord: Vec<usize> = (0..self.s_opp[wi].len()).collect();
                            ord.sort_by(|&a, &b| {
                                self.sol2.col_vs_p[wi][a].total_cmp(&self.sol2.col_vs_p[wi][b])
                            });
                            for cj in ord {
                                if active_cols.len() >= 2 {
                                    break;
                                }
                                if !active_cols.contains(&cj) {
                                    active_cols.push(cj);
                                }
                            }
                        }
                        for &ri in &active_rows {
                            let own_i = self.s_me[ri];
                            let pw = self.sol2.own_policy[ri] + 0.05;
                            for &cj in &active_cols {
                                let opp_j = self.s_opp[wi][cj];
                                let visits =
                                    self.cells.get(&(wi, own_i, opp_j)).map_or(0, |c| c.total_n);
                                let qw = self.sol2.opp_policies[wi][cj] + 0.05;
                                let score = self.s2_alloc_weights[wi] * pw * qw
                                    / f64::from(visits + 1).sqrt();
                                if best_uncapped.map_or(true, |bt| score > bt.3) {
                                    best_uncapped = Some((wi, own_i, opp_j, score));
                                }
                                if visits < cell_cap_w
                                    && best_target.map_or(true, |bt| score > bt.3)
                                {
                                    best_target = Some((wi, own_i, opp_j, score));
                                }
                            }
                        }
                    }
                    if best_target.is_none() {
                        for wi in 0..n_w2 {
                            let half_cap =
                                self.coarse_per_w[wi].saturating_mul(2).clamp(256, 1024);
                            for &ri in &active_rows {
                                let own_i = self.s_me[ri];
                                let pw = self.sol2.own_policy[ri] + 0.05;
                                for &opp_j in &self.s_opp[wi] {
                                    let visits = self
                                        .cells
                                        .get(&(wi, own_i, opp_j))
                                        .map_or(0, |c| c.total_n);
                                    if visits >= half_cap {
                                        continue;
                                    }
                                    let score = self.s2_alloc_weights[wi] * pw
                                        / f64::from(visits + 1).sqrt();
                                    if best_target.map_or(true, |bt| score > bt.3) {
                                        best_target = Some((wi, own_i, opp_j, score));
                                    }
                                }
                            }
                        }
                    }
                    let (wi, own_i, opp_j, _) = best_target
                        .or(best_uncapped)
                        .unwrap_or((0, self.s_me[0], self.s_opp[0][0], 0.0));
                    self.work_queue
                        .push_back((wi, own_i, opp_j, self.cfg.polish_chunk));
                    polish_steps = polish_steps.saturating_add(1);
                    self.phase = SteppedPreviewPhase::Polish { polish_steps };
                }
            }
        }
    }

    /// Execute exactly ONE Turn-1 `cfv-0r@puct@lam0` iteration (or calibration trajectory iter).
    /// Returns `(own_orig_idx, opp_choice, val0, val_mine, depth)`.
    pub fn step_one(&mut self, rng: &mut SplitMix64) -> (usize, SearchChoice, f64, f64, u32) {
        if self.calib.is_some() {
            return self.step_calib_one(rng);
        }
        let (wi, own_i, opp_j) = loop {
            if let Some((wi, own_i, opp_j, ref mut rem)) = self.current_work {
                if *rem > 0 {
                    *rem -= 1;
                    break (wi, own_i, opp_j);
                }
            }
            self.current_work = None;
            if self.work_queue.is_empty() {
                self.advance_phase();
            }
            self.current_work = self.work_queue.pop_front();
        };

        let w_id = self.s2_world_ids[wi];
        let wd = &self.worlds[w_id];
        let (ref roster, ref pcache) = wd.compact.as_ref().unwrap();
        let m = wd.opp_canon.len();
        let prior_v_mine = self
            .raw_stage1_vals
            .get(w_id)
            .and_then(|v| v.get(own_i * m + opp_j))
            .copied()
            .unwrap_or_else(|| wd.stage1_vals[own_i * m + opp_j]);
        let prior_v0 = if self.side == 0 {
            prior_v_mine
        } else {
            1.0 - prior_v_mine
        };
        let own_t = self.own_canon[own_i].1;
        let opp_t = wd.opp_canon[opp_j].1;
        let picks = if self.side == 0 {
            [own_t, opp_t]
        } else {
            [opp_t, own_t]
        };

        let mut added_nodes = 0usize;
        let cell = self.cells.entry((wi, own_i, opp_j)).or_insert_with(|| {
            let c = CfPreviewCell::new(roster, pcache, picks, prior_v0, &self.cfg);
            added_nodes = c.nodes.len();
            c
        });
        let prev_nodes = cell.nodes.len();
        let (val0, depth) = cell.step_one(
            &self.cfg,
            rng,
            &self.eg_weights,
            &self.eg_playout,
            self.rollout_rules,
            &mut self.path_buf,
        );
        self.total_nodes += added_nodes + (cell.nodes.len() - prev_nodes);
        self.iters_done += 1;

        let val_mine = if self.side == 0 { val0 } else { 1.0 - val0 };
        let own_orig_idx = self.own_canon[own_i].0;
        let opp_choice = SearchChoice::Team(opp_t);
        (own_orig_idx, opp_choice, val0, val_mine, depth)
    }

    /// Solve the execution readout over the full 100% posterior without mutating search state.
    /// Uses Rubin Bayesian Bootstrap over CRN calibration blocks when `bootstrap_draws > 1`,
    /// otherwise uses `LcbGatedMixed`.
    fn solve_execution_mix(&self, done: u32) -> (bool, usize, Vec<f64>) {
        let sweeps = if done >= 4096 {
            self.cfg.rm_sweeps_final
        } else {
            self.cfg.rm_sweeps_stage1
        };
        let use_full_opp = self.calib.is_none()
            && self.calib_cfg.as_ref().is_some_and(|cc| cc.full_opp_readout);
        let (final_mats, final_sol) = if use_full_opp {
            self.solve_subgame_full_opp(sweeps)
        } else {
            self.solve_subgame(sweeps)
        };
        let k_me = self.s_me.len();
        let n_w2 = self.s2_world_ids.len();
        let n_tail = self.tail_world_ids.len();
        let best_pure_r = (0..k_me)
            .max_by(|&a, &b| {
                final_sol.row_guarantees[a]
                    .total_cmp(&final_sol.row_guarantees[b])
                    .then_with(|| final_sol.row_vs_q[a].total_cmp(&final_sol.row_vs_q[b]))
            })
            .unwrap_or(0);

        // Early-stop readout while still inside `TrajCalib`: apply interim calibrated Stage-1 ridge
        // if enough calibration trajectories have completed, without mutating search state.
        if let (Some(ref cc), Some(ref cal)) = (&self.calib_cfg, &self.calib) {
            if cal.games_completed >= 8 {
                let (th_s1, dw_s1) =
                    self.fit_calib_ridge(cc, &cal.s2_metas, &cal.obs_s1_n, &cal.obs_s1_sum);
                let basis = cc.ridge_basis;
                let mut feats = [(0usize, 0.0f64); MAX_RIDGE_NNZ];
                let mut mats: Vec<Vec<f64>> = Vec::with_capacity(n_w2 + n_tail);
                let mut col_lens: Vec<usize> = Vec::with_capacity(n_w2 + n_tail);
                let mut w_list: Vec<f64> = Vec::with_capacity(n_w2 + n_tail);
                for wi in 0..n_w2 {
                    let w_id = self.s2_world_ids[wi];
                    let wd = &self.worlds[w_id];
                    let m_full = wd.opp_canon.len();
                    let meta = &cal.s2_metas[wi];
                    let mut mat = vec![0.5f64; k_me * m_full];
                    for (ri, &own_i) in self.s_me.iter().enumerate() {
                        let own_t = self.own_canon[own_i].1;
                        for j in 0..m_full {
                            let nnz = extract_ridge_features(
                                basis,
                                self.side,
                                own_t,
                                wd.opp_canon[j].1,
                                meta,
                                &mut feats,
                            );
                            let mut corr = 0.0;
                            for &(f, v) in &feats[..nnz] {
                                corr += (th_s1[f] + dw_s1[wi][f]) * v;
                            }
                            mat[ri * m_full + j] = (self.raw_stage1_vals[w_id][own_i * m_full + j]
                                + cc.delta_s1_beta * corr)
                                .clamp(0.02, 0.98);
                        }
                    }
                    mats.push(mat);
                    col_lens.push(m_full);
                    w_list.push(self.s2_post_weights[wi]);
                }
                for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
                    let wd = &self.worlds[w_id];
                    let m_full = wd.opp_canon.len();
                    let meta = &cal.tail_metas[ti];
                    let mut mat = vec![0.5f64; k_me * m_full];
                    for (ri, &own_i) in self.s_me.iter().enumerate() {
                        let own_t = self.own_canon[own_i].1;
                        for j in 0..m_full {
                            let nnz = extract_ridge_features(
                                basis,
                                self.side,
                                own_t,
                                wd.opp_canon[j].1,
                                meta,
                                &mut feats,
                            );
                            let mut corr = 0.0;
                            for &(f, v) in &feats[..nnz] {
                                corr += th_s1[f] * v;
                            }
                            mat[ri * m_full + j] = (self.raw_stage1_vals[w_id][own_i * m_full + j]
                                + 0.75 * cc.delta_s1_beta * corr)
                                .clamp(0.02, 0.98);
                        }
                    }
                    mats.push(mat);
                    col_lens.push(m_full);
                    w_list.push(self.tail_post_weights[ti]);
                }
                let slices: Vec<(f64, usize, &[f64])> = (0..mats.len())
                    .map(|idx| (w_list[idx], col_lens[idx], mats[idx].as_slice()))
                    .collect();
                let mut priors: Vec<Option<&[f64]>> = Vec::with_capacity(n_w2 + n_tail);
                for &w_id in &self.s2_world_ids {
                    priors.push(self.worlds[w_id].opp_prior.as_deref());
                }
                for &w_id in &self.tail_world_ids {
                    priors.push(self.worlds[w_id].opp_prior.as_deref());
                }
                let sol = solve_bayesian_rm_plus_with_priors(k_me, &slices, &priors, sweeps);
                let mut p_mix = sol.own_policy.clone();
                shed_dust(&mut p_mix, cc.bootstrap_dust);
                let use_mix = p_mix.iter().filter(|&&x| x > 0.0).count() > 1;
                let top_r = (0..k_me)
                    .max_by(|&a, &b| p_mix[a].total_cmp(&p_mix[b]))
                    .unwrap_or(best_pure_r);
                return (use_mix, top_r, p_mix);
            }
        }

        if let Some(ref cc) = self.calib_cfg {
            if cc.bootstrap_draws > 1
                && self.calib.is_none()
                && self.calib_obs.len() >= 8
                && self.calib_s2_metas.len() == n_w2
            {
                let mut max_blk = 0u32;
                for o in &self.calib_obs {
                    if o.block_id > max_blk {
                        max_blk = o.block_id;
                    }
                }
                let n_blk = (max_blk as usize) + 1;
                let mut blk_seen = vec![false; n_blk];
                let mut active_blks = Vec::with_capacity(n_blk);
                for o in &self.calib_obs {
                    let b = o.block_id as usize;
                    if !blk_seen[b] {
                        blk_seen[b] = true;
                        active_blks.push(b);
                    }
                }
                let nb_f = active_blks.len().max(1) as f64;
                let mut brng = SplitMix64::new(
                    0xB007_57AA_0000_0001u64
                        ^ (u64::from(done).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((self.calib_obs.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                );
                let basis = cc.ridge_basis;
                let dim = basis.dim();
                let main_end = basis.main_end();
                let mut feats = [(0usize, 0.0f64); MAX_RIDGE_NNZ];
                let mut blk_w = vec![0.0f64; n_blk];
                let mut avg_p = vec![0.0f64; k_me];
                let draws = cc.bootstrap_draws;
                let mut col_lens: Vec<usize> = Vec::with_capacity(n_w2 + n_tail);
                let mut w_list: Vec<f64> = Vec::with_capacity(n_w2 + n_tail);
                let mut boot_priors_owned: Vec<Option<Vec<f64>>> =
                    Vec::with_capacity(n_w2 + n_tail);
                for wi in 0..n_w2 {
                    let w_id = self.s2_world_ids[wi];
                    col_lens.push(if use_full_opp {
                        self.worlds[w_id].opp_canon.len()
                    } else {
                        self.s_opp[wi].len()
                    });
                    w_list.push(self.s2_post_weights[wi]);
                    boot_priors_owned.push(if use_full_opp {
                        self.worlds[w_id].opp_prior.clone()
                    } else {
                        restrict_opp_prior(self.worlds[w_id].opp_prior.as_deref(), &self.s_opp[wi])
                    });
                }
                for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
                    col_lens.push(self.worlds[w_id].opp_canon.len());
                    w_list.push(self.tail_post_weights[ti]);
                    boot_priors_owned.push(self.worlds[w_id].opp_prior.clone());
                }
                let boot_prior_refs: Vec<Option<&[f64]>> =
                    boot_priors_owned.iter().map(|p| p.as_deref()).collect();

                for _ in 0..draws {
                    let mut w_sum = 0.0;
                    for &b in &active_blks {
                        let u = brng.next_f64().clamp(1e-12, 1.0 - 1e-12);
                        let e = -u.ln();
                        blk_w[b] = e;
                        w_sum += e;
                    }
                    let scale = if w_sum > 0.0 { nb_f / w_sum } else { 1.0 };
                    for &b in &active_blks {
                        blk_w[b] *= scale;
                    }

                    let mut ata_t1 = [[0.0f64; MAX_RIDGE_DIM]; MAX_RIDGE_DIM];
                    let mut atb_t1 = [0.0f64; MAX_RIDGE_DIM];
                    let mut any_t1 = false;
                    let mut ata_s1 = [[0.0f64; MAX_RIDGE_DIM]; MAX_RIDGE_DIM];
                    let mut atb_s1 = [0.0f64; MAX_RIDGE_DIM];
                    let mut any_s1 = false;
                    for o in &self.calib_obs {
                        let bw = blk_w[o.block_id as usize];
                        if bw <= 0.0 {
                            continue;
                        }
                        let wi = o.wi as usize;
                        let w_id = self.s2_world_ids[wi];
                        let nnz = extract_ridge_features(
                            basis,
                            self.side,
                            self.own_canon[o.own_i as usize].1,
                            self.worlds[w_id].opp_canon[o.opp_j as usize].1,
                            &self.calib_s2_metas[wi],
                            &mut feats,
                        );
                        any_s1 = true;
                        let rs1 = f64::from(o.r_s1);
                        for a in 0..nnz {
                            let (fa, va) = feats[a];
                            atb_s1[fa] += bw * va * rs1;
                            for b in 0..=a {
                                let (fb, vb) = feats[b];
                                let prod = bw * va * vb;
                                ata_s1[fa][fb] += prod;
                                if fa != fb {
                                    ata_s1[fb][fa] += prod;
                                }
                            }
                        }
                        if o.has_t1 {
                            any_t1 = true;
                            let rt1 = f64::from(o.r_t1);
                            for a in 0..nnz {
                                let (fa, va) = feats[a];
                                atb_t1[fa] += bw * va * rt1;
                                for b in 0..=a {
                                    let (fb, vb) = feats[b];
                                    let prod = bw * va * vb;
                                    ata_t1[fa][fb] += prod;
                                    if fa != fb {
                                        ata_t1[fb][fa] += prod;
                                    }
                                }
                            }
                        }
                    }
                    let th_t1 = if any_t1 {
                        solve_spd_cholesky_split(
                            dim,
                            main_end,
                            &ata_t1,
                            &atb_t1,
                            cc.ridge_lambda_int,
                            cc.ridge_lambda_main,
                            cc.ridge_lambda_inter,
                        )
                    } else {
                        [0.0; MAX_RIDGE_DIM]
                    };
                    let th_s1 = if any_s1 {
                        solve_spd_cholesky_split(
                            dim,
                            main_end,
                            &ata_s1,
                            &atb_s1,
                            cc.ridge_lambda_int,
                            cc.ridge_lambda_main,
                            cc.ridge_lambda_inter,
                        )
                    } else {
                        [0.0; MAX_RIDGE_DIM]
                    };

                    let mut bmats: Vec<Vec<f64>> = Vec::with_capacity(n_w2 + n_tail);
                    for wi in 0..n_w2 {
                        let w_id = self.s2_world_ids[wi];
                        let wd = &self.worlds[w_id];
                        let m_full = wd.opp_canon.len();
                        let k_opp = if use_full_opp { m_full } else { self.s_opp[wi].len() };
                        let meta = &self.calib_s2_metas[wi];
                        let mut mat = vec![0.5f64; k_me * k_opp];
                        for (ri, &own_i) in self.s_me.iter().enumerate() {
                            let own_t = self.own_canon[own_i].1;
                            for cj in 0..k_opp {
                                let opp_j = if use_full_opp { cj } else { self.s_opp[wi][cj] };
                                let nnz = extract_ridge_features(
                                    basis,
                                    self.side,
                                    own_t,
                                    wd.opp_canon[opp_j].1,
                                    meta,
                                    &mut feats,
                                );
                                let val = if let Some(cell) = self.cells.get(&(wi, own_i, opp_j)) {
                                    let v0 = cell.value0(self.cfg.cell_readout);
                                    let v_t1 = if self.side == 0 { v0 } else { 1.0 - v0 };
                                    let mut corr = 0.0;
                                    for &(f, v) in &feats[..nnz] {
                                        corr += th_t1[f] * v;
                                    }
                                    (v_t1 + (cc.delta_t1_beta * corr).clamp(-0.35, 0.35))
                                        .clamp(0.01, 0.99)
                                } else {
                                    let mut corr = 0.0;
                                    for &(f, v) in &feats[..nnz] {
                                        corr += th_s1[f] * v;
                                    }
                                    (self.raw_stage1_vals[w_id][own_i * m_full + opp_j]
                                        + cc.delta_s1_beta * corr)
                                        .clamp(0.02, 0.98)
                                };
                                mat[ri * k_opp + cj] = val;
                            }
                        }
                        bmats.push(mat);
                    }
                    for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
                        let wd = &self.worlds[w_id];
                        let m_full = wd.opp_canon.len();
                        let meta = &self.calib_tail_metas[ti];
                        let mut mat = vec![0.5f64; k_me * m_full];
                        for (ri, &own_i) in self.s_me.iter().enumerate() {
                            let own_t = self.own_canon[own_i].1;
                            for j in 0..m_full {
                                let nnz = extract_ridge_features(
                                    basis,
                                    self.side,
                                    own_t,
                                    wd.opp_canon[j].1,
                                    meta,
                                    &mut feats,
                                );
                                let mut corr = 0.0;
                                for &(f, v) in &feats[..nnz] {
                                    corr += th_s1[f] * v;
                                }
                                mat[ri * m_full + j] = (self.raw_stage1_vals[w_id]
                                    [own_i * m_full + j]
                                    + 0.75 * cc.delta_s1_beta * corr)
                                    .clamp(0.02, 0.98);
                            }
                        }
                        bmats.push(mat);
                    }
                    let slices: Vec<(f64, usize, &[f64])> = (0..bmats.len())
                        .map(|idx| (w_list[idx], col_lens[idx], bmats[idx].as_slice()))
                        .collect();
                    let bsol = solve_bayesian_rm_plus_with_priors(
                        k_me,
                        &slices,
                        &boot_prior_refs,
                        500,
                    );
                    let inv_d = 1.0 / (draws as f64);
                    for ri in 0..k_me {
                        avg_p[ri] += bsol.own_policy[ri] * inv_d;
                    }
                }
                shed_dust(&mut avg_p, cc.bootstrap_dust);
                let use_mix = avg_p.iter().filter(|&&x| x > 0.0).count() > 1;
                let top_r = (0..k_me)
                    .max_by(|&a, &b| avg_p[a].total_cmp(&avg_p[b]))
                    .unwrap_or(best_pure_r);
                return (use_mix, top_r, avg_p);
            }
        }
        let pure_guarantee = final_sol.row_guarantees[best_pure_r];

        let mut p_mix = final_sol.own_policy.clone();
        let (min_mix_margin, dust_ratio, lcb_z) = match self.cfg.policy_mode {
            PreviewPolicyMode::LcbGatedMixed {
                min_mix_margin,
                dust_ratio,
                lcb_z,
            } => (min_mix_margin, dust_ratio, lcb_z),
            _ => (0.015, 0.08, 1.0),
        };
        shed_dust(&mut p_mix, dust_ratio);

        let mut mixed_guarantee = 0.0;
        let mut mixed_guarantee_lcb = 0.0;
        for wi in 0..n_w2 {
            let w_id = self.s2_world_ids[wi];
            let k_opp = if use_full_opp {
                self.worlds[w_id].opp_canon.len()
            } else {
                self.s_opp[wi].len()
            };
            let mat = &final_mats[wi];
            let q_prior = if use_full_opp {
                self.worlds[w_id].opp_prior.clone()
            } else {
                restrict_opp_prior(self.worlds[w_id].opp_prior.as_deref(), &self.s_opp[wi])
            };
            if let Some(q_w) = q_prior {
                let mut ev_w = 0.0;
                let mut var_w = 0.0;
                for cj in 0..k_opp {
                    let qj = q_w[cj];
                    if qj <= 0.0 {
                        continue;
                    }
                    let opp_j = if use_full_opp { cj } else { self.s_opp[wi][cj] };
                    let mut mean_j = 0.0;
                    let mut var_j = 0.0;
                    for ri in 0..k_me {
                        let pr = p_mix[ri];
                        if pr > 0.0 {
                            let v = mat[ri * k_opp + cj];
                            mean_j += pr * v;
                            if let Some(c) = self.cells.get(&(wi, self.s_me[ri], opp_j)) {
                                let n_c = c.total_n.max(1);
                                var_j += (pr * pr) * (0.25 / f64::from(n_c));
                            } else if !use_full_opp {
                                var_j += (pr * pr) * 0.25;
                            }
                        }
                    }
                    ev_w += qj * mean_j;
                    var_w += (qj * qj) * var_j;
                }
                mixed_guarantee += self.s2_post_weights[wi] * ev_w;
                mixed_guarantee_lcb += self.s2_post_weights[wi] * (ev_w - lcb_z * var_w.sqrt());
                continue;
            }
            let mut min_col = f64::INFINITY;
            let mut min_col_lcb = f64::INFINITY;
            for cj in 0..k_opp {
                let opp_j = if use_full_opp { cj } else { self.s_opp[wi][cj] };
                let mut mean_j = 0.0;
                let mut var_j = 0.0;
                for ri in 0..k_me {
                    let pr = p_mix[ri];
                    if pr > 0.0 {
                        let v = mat[ri * k_opp + cj];
                        mean_j += pr * v;
                        if let Some(c) = self.cells.get(&(wi, self.s_me[ri], opp_j)) {
                            let n_c = c.total_n.max(1);
                            var_j += (pr * pr) * (0.25 / f64::from(n_c));
                        } else if !use_full_opp {
                            var_j += (pr * pr) * 0.25;
                        }
                    }
                }
                if mean_j < min_col {
                    min_col = mean_j;
                }
                let lcb_j = mean_j - lcb_z * var_j.sqrt();
                if lcb_j < min_col_lcb {
                    min_col_lcb = lcb_j;
                }
            }
            mixed_guarantee += self.s2_post_weights[wi] * min_col;
            mixed_guarantee_lcb += self.s2_post_weights[wi] * min_col_lcb;
        }
        for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
            let m_full = self.worlds[w_id].opp_canon.len();
            let mat = &final_mats[n_w2 + ti];
            if let Some(ref qp) = self.worlds[w_id].opp_prior {
                let mut ev_w = 0.0;
                for cj in 0..m_full {
                    let qj = qp[cj];
                    if qj <= 0.0 {
                        continue;
                    }
                    let mut mean_j = 0.0;
                    for ri in 0..k_me {
                        let pr = p_mix[ri];
                        if pr > 0.0 {
                            mean_j += pr * mat[ri * m_full + cj];
                        }
                    }
                    ev_w += qj * mean_j;
                }
                mixed_guarantee += self.tail_post_weights[ti] * ev_w;
                mixed_guarantee_lcb += self.tail_post_weights[ti] * ev_w;
                continue;
            }
            let mut min_col = f64::INFINITY;
            for cj in 0..m_full {
                let mut mean_j = 0.0;
                for ri in 0..k_me {
                    let pr = p_mix[ri];
                    if pr > 0.0 {
                        mean_j += pr * mat[ri * m_full + cj];
                    }
                }
                if mean_j < min_col {
                    min_col = mean_j;
                }
            }
            mixed_guarantee += self.tail_post_weights[ti] * min_col;
            mixed_guarantee_lcb += self.tail_post_weights[ti] * min_col;
        }

        let use_mix = p_mix.iter().filter(|&&x| x > 0.0).count() > 1
            && mixed_guarantee > pure_guarantee + min_mix_margin
            && mixed_guarantee_lcb > pure_guarantee - 0.005;

        (use_mix, best_pure_r, p_mix)
    }

    fn solve_subgame_full_opp(&self, sweeps: u32) -> (Vec<Vec<f64>>, BayesianRmSolution) {
        let k_me = self.s_me.len();
        let n_w2 = self.s2_world_ids.len();
        let n_tail = self.tail_world_ids.len();
        let mut mats: Vec<Vec<f64>> = Vec::with_capacity(n_w2 + n_tail);
        let mut col_lens: Vec<usize> = Vec::with_capacity(n_w2 + n_tail);
        let mut w_list: Vec<f64> = Vec::with_capacity(n_w2 + n_tail);
        let mut priors: Vec<Option<&[f64]>> = Vec::with_capacity(n_w2 + n_tail);
        for wi in 0..n_w2 {
            let w_id = self.s2_world_ids[wi];
            let m_full = self.worlds[w_id].opp_canon.len();
            let mut mat = vec![0.5f64; k_me * m_full];
            for (ri, &own_i) in self.s_me.iter().enumerate() {
                for opp_j in 0..m_full {
                    mat[ri * m_full + opp_j] = self.cell_val_mine(wi, own_i, opp_j);
                }
            }
            mats.push(mat);
            col_lens.push(m_full);
            w_list.push(self.s2_post_weights[wi]);
            priors.push(self.worlds[w_id].opp_prior.as_deref());
        }
        for (ti, &w_id) in self.tail_world_ids.iter().enumerate() {
            let wd = &self.worlds[w_id];
            let m_full = wd.opp_canon.len();
            let mut mat = vec![0.5f64; k_me * m_full];
            for (ri, &own_i) in self.s_me.iter().enumerate() {
                let src = &wd.stage1_vals[own_i * m_full..(own_i + 1) * m_full];
                mat[ri * m_full..(ri + 1) * m_full].copy_from_slice(src);
            }
            mats.push(mat);
            col_lens.push(m_full);
            w_list.push(self.tail_post_weights[ti]);
            priors.push(wd.opp_prior.as_deref());
        }
        let slices: Vec<(f64, usize, &[f64])> = (0..mats.len())
            .map(|idx| (w_list[idx], col_lens[idx], mats[idx].as_slice()))
            .collect();
        let sol = solve_bayesian_rm_plus_with_priors(k_me, &slices, &priors, sweeps);
        (mats, sol)
    }

    /// Read-only Nash value (from `self.side`'s perspective) over the active Stage-2 posterior.
    pub fn nash_value(&self, done: u32) -> f64 {
        let sweeps = if done >= 4096 {
            self.cfg.rm_sweeps_final
        } else {
            self.cfg.rm_sweeps_stage1
        };
        let use_full_opp = self.calib.is_none()
            && self.calib_cfg.as_ref().is_some_and(|cc| cc.full_opp_readout);
        let (_, final_sol) = if use_full_opp {
            self.solve_subgame_full_opp(sweeps)
        } else {
            self.solve_subgame(sweeps)
        };
        final_sol.value
    }

    /// Read-only `LcbGatedMixed` execution distribution over canonical legal preview picks.
    /// Exact match to the distribution sampled by `best_choice(decision_seed, done)`.
    pub fn execution_policy(&self, done: u32) -> Vec<(SearchChoice, f64)> {
        let (use_mix, best_pure_r, p_mix) = self.solve_execution_mix(done);
        if !use_mix {
            let choice = self.my_acts[self.own_canon[self.s_me[best_pure_r]].0];
            return vec![(choice, 1.0)];
        }
        let mut out = Vec::with_capacity(p_mix.len());
        for (r, &pr) in p_mix.iter().enumerate() {
            if pr > 0.0 {
                let choice = self.my_acts[self.own_canon[self.s_me[r]].0];
                out.push((choice, pr));
            }
        }
        if out.is_empty() {
            let choice = self.my_acts[self.own_canon[self.s_me[best_pure_r]].0];
            vec![(choice, 1.0)]
        } else {
            out
        }
    }

    /// Deterministic `LcbGatedMixed` Bayesian RM+ choice readout over the full 100% posterior.
    pub fn best_choice(&self, decision_seed: u64, done: u32) -> SearchChoice {
        let (use_mix, best_pure_r, p_mix) = self.solve_execution_mix(done);
        let picked_r = if use_mix {
            let draw = SplitMix64::new(decision_seed ^ u64::from(done)).next_f64();
            sample_dist(&p_mix, draw)
        } else {
            best_pure_r
        };
        let picked_canon_i = self.s_me[picked_r];
        self.my_acts[self.own_canon[picked_canon_i].0]
    }
}

// =========================================================================
// 6. Live Trajectory-DO Team Preview Engine (`TrajPreview` / `SteppedTrajPreview`)
// =========================================================================

/// Rao-Blackwellized early-exit policy for full-game `CompactBattle` trajectories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RbExitMode {
    /// Play every trajectory to terminal battle outcome (or `max_turns`).
    Terminal,
    /// Unconditionally exit on any idle turn with `alive_sum <= max_alive`,
    /// returning `compact_eval_leaf_blindspot` (`linear.rs` stage-game value).
    UncondBlindspot { max_alive: u32 },
    /// Conditionally exit on any idle turn with `alive_sum <= max_alive` ONLY when
    /// no living mon has unmodeled endgame hazards (`Endure`, `Flail`/`Reversal`,
    /// `Focus Band`, `Destiny Bond`, `Perish Song`, `Explosion`/`Self-Destruct`,
    /// `Counter`/`Mirror Coat`, or low-PP/mutual-recovery stall).
    CondBlindspot { max_alive: u32 },
    /// On an idle turn with `alive_sum <= max_alive`, run one final `eval_iters`
    /// PUCT turn (with `8r` `compact_playout_with_leaf` + `linear.rs`) and return
    /// its continuous root value `v_root0`.
    SearchVroot { max_alive: u32, eval_iters: u32 },
    /// Same as `SearchVroot`, except skips early exit when `has_tactical_endgame_hazard`
    /// is active so Endure/Reversal/FocusBand/DBond/Perish endgames play to terminal.
    CondSearchVroot { max_alive: u32, eval_iters: u32 },
    /// Conditional fast static exit when hazard-free; otherwise fall back to
    /// `SearchVroot { eval_iters }` on `alive_sum <= max_alive`.
    HybridCond { max_alive: u32, eval_iters: u32 },
}

/// Residual regression feature basis `R(i, j) = Y(i, j) - V_s1(i, j)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajRidgeBasis {
    /// 25 dims: intercept + lead0[6] + bench0[6] + lead1[6] + bench1[6].
    Additive25,
    /// 31 dims: `Additive25` + 6 side-symmetric interaction features:
    /// `spikes_phaze_grounded` (2), `bp_setup_synergy` (2), `lead_pressure_after_switchin` (2).
    Interact31,
    /// 33 dims: `Interact31` + `spikes_grounded` (2).
    Interact33,
    /// 19 dims (core-only horizon bias, invariant to Turn-1 lead order):
    /// intercept + `own_present[6]` + `opp_present[6]` (main) + 6 multi-turn domain interactions
    /// (`spikes_phaze_grounded` x2, `bp_setup` x2, `spikes_grounded` x2).
    Present19,
    /// 33 dims (variance-reduced): intercept + `own_present[6]` + `opp_present[6]` (main)
    /// + `own_lead_delta[6]` + `opp_lead_delta[6]` + 8 domain interactions (inter).
    PresentInteract33,
    /// 39 dims: `Interact33` + 6 side-symmetric Turn-1 lead-vs-lead matchup features:
    /// `lead_dmg` (2), `faster_lead_dmg` (2), `faster_lead_sleep` (2).
    Interact39,
    /// 55 dims: `Additive25` + unordered own pairs (15) + unordered opp pairs (15).
    Pair55,
    /// 61 dims: `Additive25` + `mon0 x mon1` presence cross-terms (36, scaled by 1/3).
    MonCross61,
    /// 67 dims: `Interact31` + `mon0 x mon1` presence cross-terms (36, scaled by 1/3).
    Interact67,
}

impl TrajRidgeBasis {
    #[inline]
    pub const fn dim(self) -> usize {
        match self {
            Self::Present19 => 19,
            Self::Additive25 => 25,
            Self::Interact31 => 31,
            Self::Interact33 | Self::PresentInteract33 => 33,
            Self::Interact39 => 39,
            Self::Pair55 => 55,
            Self::MonCross61 => 61,
            Self::Interact67 => 67,
        }
    }

    #[inline]
    pub const fn main_end(self) -> usize {
        match self {
            Self::Present19 | Self::PresentInteract33 => 13,
            _ => 25,
        }
    }
}

/// Common Random Numbers & Turn-1 stratification schedule for trajectory sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajCrnMode {
    /// Independent battle seed per trajectory game.
    Independent,
    /// Turn-indexed PRNG + paired challenger-vs-incumbent CRN + synchronized active polish.
    PairedCrn,
    /// `PairedCrn` + deterministic Turn-1 Berserk Gene `{2,3,4,5}` & Quick Claw stratification.
    PairedCrnStratified,
}

/// Policy extraction rule from the Trajectory-DO posterior payoff matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrajPolicyMode {
    /// Existing LCB-gated mix rule (`use_neff = true` uses `cell_n + kappa` effective samples).
    LcbGatedMixed {
        min_mix_margin: f64,
        dust_ratio: f64,
        lcb_z: f64,
        use_neff: bool,
    },
    /// Pure Multi-World Bayesian RM+ equilibrium with dust shedding.
    MixedNash { dust_ratio: f64 },
    /// L2-regularized Multi-World Bayesian RM+ (`max_p min_q p^T V q - l2_reg * ||p||_2^2`).
    RegRm { l2_reg: f64, dust_ratio: f64 },
    /// Rubin Bayesian Bootstrap ensemble over CRN seed blocks (`Exp(1)` block weights).
    BayesianBootstrapRm { draws: usize, dust_ratio: f64 },
}

/// Configuration for the live Trajectory-DO Team Preview engine.
#[derive(Clone, Debug)]
pub struct TrajPreviewConfig {
    /// Total PUCT iterations across all trajectory turns (matches `unknownPreview` scale).
    pub total_iters: u32,
    /// PUCT iterations per decision turn inside a trajectory game.
    pub iters_per_turn: u32,
    /// Optional higher PUCT iteration count specifically on Turn 1 (`0` = use `iters_per_turn`).
    pub turn1_iters: u32,
    /// Rao-Blackwellized early-exit mode.
    pub rb_exit: RbExitMode,
    /// Residual ridge feature basis.
    pub ridge_basis: TrajRidgeBasis,
    /// L2 ridge penalty on main mon effects (`1..25`).
    pub ridge_lambda_main: f64,
    /// L2 ridge penalty on interaction / pair / cross effects (`25..D`).
    pub ridge_lambda_inter: f64,
    /// Use inverse-variance GLS cell weighting `w = (kappa + 1) * n / (kappa + n)` in ridge fit.
    pub ridge_gls: bool,
    /// Share cross-world species-level residual ridge across belief worlds (`theta_shared + delta_w`).
    pub ridge_shared_multiworld: bool,
    /// Empirical-Bayes shrinkage pseudo-count toward Stage-1 + ridge prior.
    pub kappa: f64,
    /// Common Random Numbers and Turn-1 stratification schedule.
    pub crn_mode: TrajCrnMode,
    /// Fraction of `total_iters` spent on roster- & bench-pair-balanced exploration.
    pub explore_frac: f64,
    /// Fraction of `total_iters` spent on Paired CRN Double-Oracle rounds (remainder -> Polish).
    pub do_frac: f64,
    /// Fraction of `total_iters` reserved at the end for Turn-1 Tactical Lead Polish
    /// (zero-mean control-variate `V_T1 - V_s1` over active cores and all their lead permutations).
    pub t1_polish_frac: f64,
    /// Turn-1 PUCT iterations per active cell in `T1Polish`.
    pub t1_polish_iters: u32,
    /// Control-variate blend weight on centered `(V_T1 - V_s1)` (`0.0` = disabled).
    pub t1_polish_alpha: f64,
    /// Number of challengers paired per side per DO batch (including reserved bench-coverage probe).
    pub do_challengers: usize,
    /// UCB exploration constant for DO challenger selection.
    pub do_ucb_c: f64,
    /// Maximum Turn-0 belief worlds screened in Stage 1.
    pub max_stage1_worlds: usize,
    /// Maximum highest-weight belief worlds refined with trajectories in Stage 2.
    pub max_stage2_worlds: usize,
    /// Maximum turns per trajectory game before blindspot fallback.
    pub max_turns: u16,
    /// Bayesian RM+ sweeps during DO rounds and final readout.
    pub rm_sweeps_do: u32,
    pub rm_sweeps_final: u32,
    /// Final policy extraction rule.
    pub policy_mode: TrajPolicyMode,
    /// Interior PUCT hyperparameters (aligned with `search_compact_cfv_puct`).
    pub c_puct: f64,
    pub fpu_red: f64,
    pub puct_eps: f32,
    pub use_cf_policy: bool,
    pub leaf_temp: f64,
    /// Number of interleaved active trajectory slots for slice-invariant stepped execution.
    pub stepped_slots: usize,
    /// Fallback `BlindSearch` iterations when any belief world is unsupported by `CompactPreviewRoster`.
    pub fallback_iters: u32,
}

impl Default for TrajPreviewConfig {
    fn default() -> Self {
        Self {
            total_iters: 720_000,
            iters_per_turn: 32,
            turn1_iters: 0,
            rb_exit: RbExitMode::SearchVroot {
                max_alive: 3,
                eval_iters: 64,
            },
            ridge_basis: TrajRidgeBasis::Interact33,
            ridge_lambda_main: 12.0,
            ridge_lambda_inter: 20.0,
            ridge_gls: true,
            ridge_shared_multiworld: true,
            kappa: 16.0,
            crn_mode: TrajCrnMode::PairedCrnStratified,
            explore_frac: 0.30,
            do_frac: 0.45,
            t1_polish_frac: 0.0,
            t1_polish_iters: 320,
            t1_polish_alpha: 0.0,
            do_challengers: 4,
            do_ucb_c: 0.10,
            max_stage1_worlds: 24,
            max_stage2_worlds: 8,
            max_turns: 180,
            rm_sweeps_do: 350,
            rm_sweeps_final: 1500,
            policy_mode: TrajPolicyMode::BayesianBootstrapRm {
                draws: 16,
                dust_ratio: 0.15,
            },
            c_puct: 1.0,
            fpu_red: 0.09,
            puct_eps: 0.02,
            use_cf_policy: false,
            leaf_temp: 1.0,
            stepped_slots: 4,
            fallback_iters: 27_000,
        }
    }
}

#[inline]
fn splitmix_hash(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Detect whether any living mon on the board carries an endgame tactical mechanic
/// that static `compact_eval_leaf_blindspot` / `linear.rs` does not accurately model:
/// `Endure`, `Flail`/`Reversal`, `Focus Band`, `Destiny Bond`, `Perish Song`,
/// `Explosion`/`Self-Destruct`, `Counter`/`Mirror Coat`, active `Encore`, or low-PP /
/// mutual-recovery stall.
pub fn has_tactical_endgame_hazard(cb: &CompactBattle, table: &MatchTable) -> bool {
    const HAZARD_VOL: u16 =
        vol_bit::PERISH_SONG | vol_bit::DESTINY_BOND | vol_bit::ENCORE | vol_bit::ENDURE;

    let mut active_has_recovery = [false; 2];
    for side in 0..2usize {
        let mask = cb.sides[side].alive_mask;
        let act_slot = cb.sides[side].active_idx as usize;
        for slot in 0..3usize {
            if (mask & (1 << slot)) == 0 {
                continue;
            }
            let idx = side * 3 + slot;
            let mon = &cb.mons[idx];
            if mon.hp() <= 0 {
                continue;
            }
            if (mon.vol_flags & HAZARD_VOL) != 0 {
                return true;
            }
            if mon.item > 0 {
                let ispec = &table.item_specs[(mon.item as usize - 1).min(table.item_specs.len().saturating_sub(1))];
                if ispec.is_focus_band {
                    return true;
                }
            }
            let nm = (table.mons[idx].num_moves as usize).min(4);
            for m in 0..nm {
                let pp = mon.pp[m];
                if pp == 0 {
                    continue;
                }
                let ms = &table.move_specs[idx][m];
                if ms.is_endure
                    || ms.is_selfdestruct
                    || ms.var_bp_kind == VarBpKind::FlailReversal
                    || matches!(
                        ms.special_kind,
                        SpecialMoveKind::FlailReversal
                            | SpecialMoveKind::DestinyBond
                            | SpecialMoveKind::PerishSong
                            | SpecialMoveKind::Counter
                            | SpecialMoveKind::MirrorCoat
                    )
                {
                    return true;
                }
                if ms.is_rest || ms.is_half_heal {
                    if pp <= 4 {
                        return true;
                    }
                    if slot == act_slot {
                        active_has_recovery[side] = true;
                    }
                }
            }
        }
    }
    if active_has_recovery[0] && active_has_recovery[1] && cb.turn >= 20 {
        return true;
    }
    false
}

/// Reusable zero-allocation per-turn PUCT scratchpad (`cfv-0r@puct@lam0` + `n0+n1 <= 3` 8r guard).
pub struct TrajTurnScratch {
    nodes: Vec<CfPrevNode>,
    tt: crate::smmcts::CompactTt,
    path: Vec<(usize, usize, usize)>,
    eg_weights: EvalWeights,
    eg_playout: Playout,
    rollout_rules: crate::mcts::RolloutRules,
}

impl Default for TrajTurnScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl TrajTurnScratch {
    pub fn new() -> Self {
        let eg_weights = EvalWeights::default();
        let eg_playout = Playout::Heavy {
            turns: 8,
            eps: 0.2,
            weights: eg_weights.clone(),
        };
        let rollout_rules = RmConfig::default().rollout_rules();
        Self {
            nodes: Vec::with_capacity(64),
            tt: crate::smmcts::CompactTt::with_capacity(64),
            path: Vec::with_capacity(64),
            eg_weights,
            eg_playout,
            rollout_rules,
        }
    }

    /// Initialize the scratch tree for a new decision turn on `root_cb`.
    fn reset_for_turn(
        &mut self,
        base_cb: &CompactBattle,
        table: &MatchTable,
        cache: &TempoMatchCache,
        puct_eps: f32,
        use_cf_policy: bool,
    ) -> (CompactBattle, u16) {
        let mut turn_cap = base_cb.turn.saturating_add(100);
        if let Some(lim) = table.ruleset.turn_limit() {
            turn_cap = turn_cap.min(lim);
        }
        let mut root_cb = *base_cb;
        let root_idle = root_cb.sides[0].request == 1 && root_cb.sides[1].request == 1;
        if root_idle {
            root_cb.quick_claw_roll = 0;
        }
        let mut rn0 = CfPrevNode::new(&root_cb, table);
        rn0.ensure_priors(&root_cb, table, cache, puct_eps, use_cf_policy);
        let omit_qc = root_idle || !root_cb.quick_claw_observable(table);
        let root_key = root_cb.search_key(table, 16, omit_qc);
        self.nodes.clear();
        self.tt.clear();
        self.nodes.push(rn0);
        self.tt.insert_materialized(root_key, 0);
        (root_cb, turn_cap)
    }

    /// Execute one PUCT iteration on the active turn tree; returns `(leaf_val0, depth, added_nodes)`.
    #[allow(clippy::too_many_arguments)]
    fn step_puct_iter(
        &mut self,
        root_cb: &CompactBattle,
        table: &MatchTable,
        cache: &TempoMatchCache,
        turn_cap: u16,
        c_puct: f64,
        fpu_red: f64,
        puct_eps: f32,
        use_cf_policy: bool,
        leaf_temp: f64,
        rng: &mut SplitMix64,
    ) -> (f64, u32, usize) {
        let prev_nodes = self.nodes.len();
        let mut cb = *root_cb;
        {
            let mut prng = nc2000_engine::prng::Prng::new(rng.next());
            let qc = Battle::roll_quick_claw_with(table.ruleset, &mut prng);
            cb.quick_claw_roll = (qc[0] as u8) | ((qc[1] as u8) << 1);
            cb.prng_seed = prng.seed();
        }
        let mut cur_id = 0usize;
        let mut depth = 0u8;
        self.path.clear();

        let leaf_val = loop {
            self.nodes[cur_id].ensure_priors(&cb, table, cache, puct_eps, use_cf_policy);
            let node = &self.nodes[cur_id];
            let n0_cur = node.n_acts(0);
            let n1_cur = node.n_acts(1);
            let i0 = node.select_puct(0, c_puct, fpu_red);
            let i1 = node.select_puct(1, c_puct, fpu_red);
            let a0 = if n0_cur > 0 { node.act(0, i0) } else { 7 };
            let a1 = if n1_cur > 0 { node.act(1, i1) } else { 7 };
            if depth == 0 || n0_cur > 1 || n1_cur > 1 {
                self.path.push((cur_id, i0, i1));
            }
            cb.apply_actions(table, [a0, a1]);
            depth = depth.saturating_add(1);
            if cb.outcome != 0 {
                break match cb.outcome {
                    1 => 1.0,
                    2 => 0.0,
                    _ => 0.5,
                };
            }
            if let Some(v) = compact_turn_limit_outcome(&cb, table) {
                break v;
            }
            if depth >= 250 || cb.turn > turn_cap {
                let alive_sum = cb.sides[0].alive_mask.count_ones()
                    + cb.sides[1].alive_mask.count_ones();
                if alive_sum <= 3 {
                    break compact_eval_leaf_blindspot(&cb, table, &self.eg_weights);
                }
                break evaluate_cf_value_resolving_switches(&cb, table, Some(cache), leaf_temp);
            }
            let oq = !cb.quick_claw_observable(table);
            let nk = cb.search_key(table, 16, oq);
            if let Some(nid) = self.tt.probe_or_mark(nk, &mut self.nodes, || {
                CfPrevNode::new(&cb, table)
            }) {
                cur_id = nid;
            } else {
                let alive_sum = cb.sides[0].alive_mask.count_ones()
                    + cb.sides[1].alive_mask.count_ones();
                if alive_sum <= 3 {
                    let cutoff = turn_cap.min(cb.turn.saturating_add(7));
                    break crate::mcts::compact_playout_with_leaf(
                        &mut cb,
                        table,
                        &self.eg_playout,
                        cutoff,
                        rng,
                        self.rollout_rules,
                        |cb_l, t_l| compact_eval_leaf_blindspot(cb_l, t_l, &self.eg_weights),
                    );
                }
                break evaluate_cf_value_resolving_switches(&cb, table, Some(cache), leaf_temp);
            }
        };

        let leaf_f32 = leaf_val as f32;
        for &(nid, i0, i1) in self.path.iter().rev() {
            let n = &mut self.nodes[nid];
            if n.n_acts(0) > 0 {
                n.sides[0].visits[i0] += 1;
                n.sides[0].sums[i0] += leaf_f32;
            }
            if n.n_acts(1) > 0 {
                n.sides[1].visits[i1] += 1;
                n.sides[1].sums[i1] += leaf_f32;
            }
        }
        (leaf_val, u32::from(depth), self.nodes.len() - prev_nodes)
    }

    /// Extract most-visited non-noop actions per side and root value `v_root0`.
    fn readout_turn(&self) -> ([u8; 2], f64) {
        let rn = &self.nodes[0];
        let mut best_acts = [7u8; 2];
        for s in 0..2usize {
            let k = rn.n_acts(s);
            let mask = rn.noop_mask(s);
            if k > 0 {
                let mut best_i = 0usize;
                let mut best_v = 0u32;
                let mut best_q = f64::NEG_INFINITY;
                let mut found = false;
                for i in 0..k {
                    if ((mask >> i) & 1) != 0 {
                        continue;
                    }
                    let vi = rn.sides[s].visits[i];
                    let qi = if vi > 0 {
                        let raw = f64::from(rn.sides[s].sums[i]) / f64::from(vi);
                        if s == 0 { raw } else { 1.0 - raw }
                    } else {
                        0.5
                    };
                    if !found || vi > best_v || (vi == best_v && qi > best_q) {
                        found = true;
                        best_i = i;
                        best_v = vi;
                        best_q = qi;
                    }
                }
                best_acts[s] = rn.act(s, best_i);
            }
        }
        let k0 = rn.n_acts(0);
        let n0_tot: u32 = rn.sides[0].visits[..k0].iter().sum();
        let v_root0 = if n0_tot > 0 {
            let w0: f64 = rn.sides[0].sums[..k0].iter().map(|&x| f64::from(x)).sum();
            (w0 / f64::from(n0_tot)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        (best_acts, v_root0)
    }
}

/// Precomputed per-world static metadata for compact interaction features (`Interact31` / `Interact33`).
#[derive(Clone)]
struct WorldInteractMeta {
    has_spikes: [[bool; 6]; 2],
    has_forced_phaze: [[bool; 6]; 2],
    is_grounded: [[bool; 6]; 2],
    has_bp: [[bool; 6]; 2],
    has_setup: [[bool; 6]; 2],
    has_sleep: [[bool; 6]; 2],
    spe: [[i16; 6]; 2],
    /// Pairwise Turn-1 expected best damage fraction `[att_side][att_slot_0..6][def_slot_0..6]` in `[0, 1]`.
    dmg_frac: [[[f64; 6]; 6]; 2],
}

impl WorldInteractMeta {
    fn build(
        roster: &CompactPreviewRoster,
        pcache: &PreviewTempoCache,
        party_lens: [usize; 2],
    ) -> Self {
        let mut meta = Self {
            has_spikes: [[false; 6]; 2],
            has_forced_phaze: [[false; 6]; 2],
            is_grounded: [[true; 6]; 2],
            has_bp: [[false; 6]; 2],
            has_setup: [[false; 6]; 2],
            has_sleep: [[false; 6]; 2],
            spe: [[0; 6]; 2],
            dmg_frac: [[[0.0; 6]; 6]; 2],
        };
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
        for b0 in 0..n0 {
            for b1 in 0..n1 {
                let (table, cb) = roster.build_turn1([blk0[b0], blk1[b1]], 0);
                let sliced = pcache.slice_for(&cb);
                let Some(view) = sliced.view_for(&cb) else {
                    continue;
                };
                for s in 0..2usize {
                    let blk = if s == 0 { blk0[b0] } else { blk1[b1] };
                    for slot in 0..3usize {
                        let rslot = blk[slot];
                        if rslot == 0 || (rslot as usize) > 6 {
                            continue;
                        }
                        let pos = rslot as usize - 1;
                        let midx = s * 3 + slot;
                        let sm = view.mon(s, slot);
                        meta.has_forced_phaze[s][pos] = sm.phaze_slot != 0xFF;
                        meta.has_bp[s][pos] = sm.bp_slot != 0xFF;
                        meta.is_grounded[s][pos] =
                            (table.mons[midx].type_mask & (1u32 << table.flying_type)) == 0;
                        let mut spikes = false;
                        let mut setup = sm.setup_mask != 0;
                        let nm = (table.mons[midx].num_moves as usize).min(4);
                        for m in 0..nm {
                            let ms = &table.move_specs[midx][m];
                            if ms.special_kind == SpecialMoveKind::Spikes {
                                spikes = true;
                            }
                            if ms.is_substitute
                                || matches!(
                                    ms.special_kind,
                                    SpecialMoveKind::Curse | SpecialMoveKind::BellyDrum
                                )
                            {
                                setup = true;
                            }
                        }
                        meta.has_spikes[s][pos] = spikes;
                        meta.has_setup[s][pos] = setup;
                        meta.has_sleep[s][pos] = sm.sleep_mask != 0;
                        meta.spe[s][pos] = table.mons[midx].stored_stats[4];
                    }
                }
                for a_slot in 0..3usize {
                    let a_r = blk0[b0][a_slot];
                    if a_r == 0 || (a_r as usize) > 6 {
                        continue;
                    }
                    let a_pos = a_r as usize - 1;
                    let inv_hp0 = view.mon(0, a_slot).inv_maxhp;
                    for d_slot in 0..3usize {
                        let d_r = blk1[b1][d_slot];
                        if d_r == 0 || (d_r as usize) > 6 {
                            continue;
                        }
                        let d_pos = d_r as usize - 1;
                        let inv_hp1 = view.mon(1, d_slot).inv_maxhp;

                        let p01 = view.pair(0, a_slot, d_slot);
                        let mut best01 = 0.0f64;
                        for mv in &p01.moves {
                            if (mv.flags & (1 << 6)) != 0 {
                                continue; // ignore Self-Destruct/Explosion for sustainable pressure
                            }
                            let d = f64::from(mv.mean_dmg * mv.p_hit) * inv_hp1;
                            if d > best01 {
                                best01 = d;
                            }
                        }
                        meta.dmg_frac[0][a_pos][d_pos] = best01.clamp(0.0, 1.0);

                        let p10 = view.pair(1, d_slot, a_slot);
                        let mut best10 = 0.0f64;
                        for mv in &p10.moves {
                            if (mv.flags & (1 << 6)) != 0 {
                                continue;
                            }
                            let d = f64::from(mv.mean_dmg * mv.p_hit) * inv_hp0;
                            if d > best10 {
                                best10 = d;
                            }
                        }
                        meta.dmg_frac[1][d_pos][a_pos] = best10.clamp(0.0, 1.0);
                    }
                }
            }
        }
        meta
    }
}

const MAX_RIDGE_DIM: usize = 68;
const MAX_RIDGE_NNZ: usize = 32;

#[inline]
fn unordered_pair_idx(a: usize, b: usize) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    // Map 0 <= lo < hi <= 5 into 0..15.
    let base = lo * 5 - (lo * (lo.saturating_sub(1))) / 2;
    (base + (hi - lo - 1)).min(14)
}

/// Extract sparse `(feature_idx, feature_val)` entries for a `(own_triple, opp_triple)` pair
/// oriented from `side`'s perspective (slots `1..=6`; `0` safely skipped on `< 3`-mon teams).
fn extract_ridge_features(
    basis: TrajRidgeBasis,
    side: usize,
    own_t: [u8; 3],
    opp_t: [u8; 3],
    meta: &WorldInteractMeta,
    out: &mut [(usize, f64); MAX_RIDGE_NNZ],
) -> usize {
    let mut k = 0usize;
    out[k] = (0, 1.0);
    k += 1;

    let mut own_slots = [0usize; 3];
    let mut n_own = 0usize;
    let mut opp_slots = [0usize; 3];
    let mut n_opp = 0usize;
    if basis == TrajRidgeBasis::Present19 {
        for &s in &own_t {
            if s >= 1 && (s as usize) <= 6 {
                let idx = s as usize - 1;
                own_slots[n_own] = idx;
                n_own += 1;
                out[k] = (1 + idx, 1.0);
                k += 1;
            }
        }
        for &s in &opp_t {
            if s >= 1 && (s as usize) <= 6 {
                let idx = s as usize - 1;
                opp_slots[n_opp] = idx;
                n_opp += 1;
                out[k] = (7 + idx, 1.0);
                k += 1;
            }
        }
    } else if basis == TrajRidgeBasis::PresentInteract33 {
        for (pos, &s) in own_t.iter().enumerate() {
            if s >= 1 && (s as usize) <= 6 {
                let idx = s as usize - 1;
                own_slots[n_own] = idx;
                n_own += 1;
                out[k] = (1 + idx, 1.0);
                k += 1;
                if pos == 0 {
                    out[k] = (13 + idx, 1.0);
                    k += 1;
                }
            }
        }
        for (pos, &s) in opp_t.iter().enumerate() {
            if s >= 1 && (s as usize) <= 6 {
                let idx = s as usize - 1;
                opp_slots[n_opp] = idx;
                n_opp += 1;
                out[k] = (7 + idx, 1.0);
                k += 1;
                if pos == 0 {
                    out[k] = (19 + idx, 1.0);
                    k += 1;
                }
            }
        }
    } else {
        for (pos, &s) in own_t.iter().enumerate() {
            if s >= 1 && (s as usize) <= 6 {
                let idx = s as usize - 1;
                own_slots[n_own] = idx;
                n_own += 1;
                let f = if pos == 0 { 1 + idx } else { 7 + idx };
                out[k] = (f, 1.0);
                k += 1;
            }
        }
        for (pos, &s) in opp_t.iter().enumerate() {
            if s >= 1 && (s as usize) <= 6 {
                let idx = s as usize - 1;
                opp_slots[n_opp] = idx;
                n_opp += 1;
                let f = if pos == 0 { 13 + idx } else { 19 + idx };
                out[k] = (f, 1.0);
                k += 1;
            }
        }
    }

    let s_me = side;
    let s_op = 1 - side;

    let add_domain_interact = |k: &mut usize,
                               out: &mut [(usize, f64); MAX_RIDGE_NNZ],
                               include_spikes_only: bool| {
        let own_spikes = own_slots[..n_own].iter().any(|&p| meta.has_spikes[s_me][p]);
        let own_phaze = own_slots[..n_own].iter().any(|&p| meta.has_forced_phaze[s_me][p]);
        let opp_grounded = opp_slots[..n_opp]
            .iter()
            .filter(|&&p| meta.is_grounded[s_op][p])
            .count() as f64
            / (n_opp.max(1) as f64);

        let opp_spikes = opp_slots[..n_opp].iter().any(|&p| meta.has_spikes[s_op][p]);
        let opp_phaze = opp_slots[..n_opp].iter().any(|&p| meta.has_forced_phaze[s_op][p]);
        let own_grounded = own_slots[..n_own]
            .iter()
            .filter(|&&p| meta.is_grounded[s_me][p])
            .count() as f64
            / (n_own.max(1) as f64);

        if own_spikes && own_phaze && opp_grounded > 0.0 {
            out[*k] = (25, opp_grounded);
            *k += 1;
        }
        if opp_spikes && opp_phaze && own_grounded > 0.0 {
            out[*k] = (26, own_grounded);
            *k += 1;
        }

        let own_bp = own_slots[..n_own].iter().any(|&p| meta.has_bp[s_me][p]);
        let own_setup = own_slots[..n_own].iter().any(|&p| meta.has_setup[s_me][p]);
        if own_bp && own_setup && n_own >= 2 {
            out[*k] = (27, 1.0);
            *k += 1;
        }
        let opp_bp = opp_slots[..n_opp].iter().any(|&p| meta.has_bp[s_op][p]);
        let opp_setup = opp_slots[..n_opp].iter().any(|&p| meta.has_setup[s_op][p]);
        if opp_bp && opp_setup && n_opp >= 2 {
            out[*k] = (28, 1.0);
            *k += 1;
        }

        // Lead pressure after accounting for opponent's safest switch-in among picked 3.
        if n_own > 0 && n_opp > 0 {
            let l_me = own_slots[0];
            let mut min_p_me = f64::INFINITY;
            for &d in &opp_slots[..n_opp] {
                let net = meta.dmg_frac[s_me][l_me][d] - 0.5 * meta.dmg_frac[s_op][d][l_me];
                if net < min_p_me {
                    min_p_me = net;
                }
            }
            if min_p_me.is_finite() {
                out[*k] = (29, min_p_me.clamp(-0.5, 1.0));
                *k += 1;
            }
            let l_op = opp_slots[0];
            let mut min_p_op = f64::INFINITY;
            for &d in &own_slots[..n_own] {
                let net = meta.dmg_frac[s_op][l_op][d] - 0.5 * meta.dmg_frac[s_me][d][l_op];
                if net < min_p_op {
                    min_p_op = net;
                }
            }
            if min_p_op.is_finite() {
                out[*k] = (30, min_p_op.clamp(-0.5, 1.0));
                *k += 1;
            }
        }
        if include_spikes_only {
            if own_spikes && opp_grounded > 0.0 {
                out[*k] = (31, opp_grounded);
                *k += 1;
            }
            if opp_spikes && own_grounded > 0.0 {
                out[*k] = (32, own_grounded);
                *k += 1;
            }
        }
    };

    match basis {
        TrajRidgeBasis::Present19 => {
            let own_spikes = own_slots[..n_own].iter().any(|&p| meta.has_spikes[s_me][p]);
            let own_phaze = own_slots[..n_own].iter().any(|&p| meta.has_forced_phaze[s_me][p]);
            let opp_grounded = opp_slots[..n_opp]
                .iter()
                .filter(|&&p| meta.is_grounded[s_op][p])
                .count() as f64
                / (n_opp.max(1) as f64);
            let opp_spikes = opp_slots[..n_opp].iter().any(|&p| meta.has_spikes[s_op][p]);
            let opp_phaze = opp_slots[..n_opp].iter().any(|&p| meta.has_forced_phaze[s_op][p]);
            let own_grounded = own_slots[..n_own]
                .iter()
                .filter(|&&p| meta.is_grounded[s_me][p])
                .count() as f64
                / (n_own.max(1) as f64);
            if own_spikes && own_phaze && opp_grounded > 0.0 {
                out[k] = (13, opp_grounded);
                k += 1;
            }
            if opp_spikes && opp_phaze && own_grounded > 0.0 {
                out[k] = (14, own_grounded);
                k += 1;
            }
            let own_bp = own_slots[..n_own].iter().any(|&p| meta.has_bp[s_me][p]);
            let own_setup = own_slots[..n_own].iter().any(|&p| meta.has_setup[s_me][p]);
            if own_bp && own_setup && n_own >= 2 {
                out[k] = (15, 1.0);
                k += 1;
            }
            let opp_bp = opp_slots[..n_opp].iter().any(|&p| meta.has_bp[s_op][p]);
            let opp_setup = opp_slots[..n_opp].iter().any(|&p| meta.has_setup[s_op][p]);
            if opp_bp && opp_setup && n_opp >= 2 {
                out[k] = (16, 1.0);
                k += 1;
            }
            if own_spikes && opp_grounded > 0.0 {
                out[k] = (17, opp_grounded);
                k += 1;
            }
            if opp_spikes && own_grounded > 0.0 {
                out[k] = (18, own_grounded);
                k += 1;
            }
        }
        TrajRidgeBasis::Additive25 => {}
        TrajRidgeBasis::Interact31 => {
            add_domain_interact(&mut k, out, false);
        }
        TrajRidgeBasis::Interact33 | TrajRidgeBasis::PresentInteract33 => {
            add_domain_interact(&mut k, out, true);
        }
        TrajRidgeBasis::Interact39 => {
            add_domain_interact(&mut k, out, true);
            if n_own > 0 && n_opp > 0 {
                let l_me = own_slots[0];
                let l_op = opp_slots[0];
                let d_me = meta.dmg_frac[s_me][l_me][l_op];
                let d_op = meta.dmg_frac[s_op][l_op][l_me];
                if d_me > 0.0 {
                    out[k] = (33, d_me);
                    k += 1;
                }
                if d_op > 0.0 {
                    out[k] = (34, d_op);
                    k += 1;
                }
                let spe_me = meta.spe[s_me][l_me];
                let spe_op = meta.spe[s_op][l_op];
                let fast_me = if spe_me > spe_op {
                    1.0
                } else if spe_me == spe_op {
                    0.5
                } else {
                    0.0
                };
                let fast_op = 1.0 - fast_me;
                if fast_me * d_me > 0.0 {
                    out[k] = (35, fast_me * d_me);
                    k += 1;
                }
                if fast_op * d_op > 0.0 {
                    out[k] = (36, fast_op * d_op);
                    k += 1;
                }
                if fast_me > 0.0 && meta.has_sleep[s_me][l_me] {
                    out[k] = (37, fast_me);
                    k += 1;
                }
                if fast_op > 0.0 && meta.has_sleep[s_op][l_op] {
                    out[k] = (38, fast_op);
                    k += 1;
                }
            }
        }
        TrajRidgeBasis::Pair55 => {
            for a in 0..n_own {
                for b in (a + 1)..n_own {
                    if own_slots[a] != own_slots[b] {
                        out[k] = (25 + unordered_pair_idx(own_slots[a], own_slots[b]), 1.0);
                        k += 1;
                    }
                }
            }
            for a in 0..n_opp {
                for b in (a + 1)..n_opp {
                    if opp_slots[a] != opp_slots[b] {
                        out[k] = (40 + unordered_pair_idx(opp_slots[a], opp_slots[b]), 1.0);
                        k += 1;
                    }
                }
            }
        }
        TrajRidgeBasis::MonCross61 => {
            for &a in &own_slots[..n_own] {
                for &b in &opp_slots[..n_opp] {
                    out[k] = (25 + a * 6 + b, 1.0 / 3.0);
                    k += 1;
                }
            }
        }
        TrajRidgeBasis::Interact67 => {
            add_domain_interact(&mut k, out, false);
            for &a in &own_slots[..n_own] {
                for &b in &opp_slots[..n_opp] {
                    out[k] = (31 + a * 6 + b, 1.0 / 3.0);
                    k += 1;
                }
            }
        }
    }
    k
}

/// Fast Cholesky SPD solver for `(A + diag(lambda)) w = b` (`dim <= MAX_RIDGE_DIM`).
fn solve_spd_cholesky_split(
    dim: usize,
    main_end: usize,
    ata: &[[f64; MAX_RIDGE_DIM]; MAX_RIDGE_DIM],
    atb: &[f64; MAX_RIDGE_DIM],
    lambda_int: f64,
    lambda_main: f64,
    lambda_inter: f64,
) -> [f64; MAX_RIDGE_DIM] {
    let mut l = [[0.0f64; MAX_RIDGE_DIM]; MAX_RIDGE_DIM];
    for i in 0..dim {
        let reg = if i == 0 {
            lambda_int
        } else if i < main_end {
            lambda_main
        } else {
            lambda_inter
        };
        for j in 0..=i {
            let mut sum = ata[i][j];
            if i == j {
                sum += reg;
            }
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = if sum > 1e-12 { sum.sqrt() } else { 1e-6 };
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    // Forward substitution: L y = atb.
    let mut y = [0.0f64; MAX_RIDGE_DIM];
    for i in 0..dim {
        let mut sum = atb[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    // Backward substitution: L^T w = y.
    let mut w = [0.0f64; MAX_RIDGE_DIM];
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= l[k][i] * w[k];
        }
        w[i] = sum / l[i][i];
    }
    w
}

#[derive(Clone, Copy)]
struct TrajTask {
    wi: usize,
    own_i: usize,
    opp_j: usize,
    block_id: u32,
    game_seed: u64,
    cell_visit_k: u32,
}

struct ActiveTrajGame {
    wi: usize,
    own_i: usize,
    opp_j: usize,
    block_id: u32,
    game_seed: u64,
    indep_rng: SplitMix64,
    table: MatchTable,
    cb: CompactBattle,
    cache: TempoMatchCache,
    turn_root_cb: CompactBattle,
    turn_cap: u16,
    turn_rng: SplitMix64,
    turn_iters_done: u32,
    turn_target_iters: u32,
    is_vroot_exit_turn: bool,
    t1_only_iters: u32,
    t1_late_sum: f64,
    t1_late_n: u32,
    turn1_v0: Option<f64>,
    steps_taken: u16,
    turn_ready: bool,
}

impl ActiveTrajGame {
    #[allow(clippy::too_many_arguments)]
    fn new(
        wi: usize,
        own_i: usize,
        opp_j: usize,
        block_id: u32,
        roster: &CompactPreviewRoster,
        pcache: &PreviewTempoCache,
        picks: [[u8; 3]; 2],
        game_seed: u64,
        cell_visit_k: u32,
        crn_mode: TrajCrnMode,
        t1_only_iters: u32,
    ) -> Self {
        let mut indep_rng = SplitMix64::new(game_seed);
        let init_seed = match crn_mode {
            TrajCrnMode::Independent => indep_rng.next(),
            TrajCrnMode::PairedCrn | TrajCrnMode::PairedCrnStratified => {
                splitmix_hash(game_seed ^ 0xA11C_E001)
            }
        };
        let (table, mut cb) = roster.build_turn1(picks, init_seed);
        let cache = pcache.slice_for(&cb);

        // Resample Turn-1 Quick Claw and Berserk Gene confusion duration.
        let t1_seed = match crn_mode {
            TrajCrnMode::Independent => indep_rng.next(),
            TrajCrnMode::PairedCrn | TrajCrnMode::PairedCrnStratified => {
                splitmix_hash(game_seed ^ 0xB22D_F002)
            }
        };
        let mut prng = nc2000_engine::prng::Prng::new(t1_seed);
        let mut qc = Battle::roll_quick_claw_with(table.ruleset, &mut prng);
        if crn_mode == TrajCrnMode::PairedCrnStratified {
            const PHI: f64 = 0.618_033_988_749_894_9;
            if table.ruleset.independent_quick_claw() {
                for s in 0..2usize {
                    let item = cb.mons[s * 3].item;
                    if item > 0 {
                        let ispec = &table.item_specs
                            [(item as usize - 1).min(table.item_specs.len().saturating_sub(1))];
                        if ispec.is_quick_claw {
                            let u0 = (splitmix_hash(game_seed ^ ((s as u64 + 1) * 0x517C_C1B7))
                                >> 11) as f64
                                * (1.0 / ((1u64 << 53) as f64));
                            let u = (u0 + f64::from(cell_visit_k) * PHI).fract();
                            qc[s] = u < (60.0 / 256.0);
                        }
                    }
                }
            } else {
                let any_qc = (0..2usize).any(|s| {
                    let item = cb.mons[s * 3].item;
                    item > 0
                        && table.item_specs
                            [(item as usize - 1).min(table.item_specs.len().saturating_sub(1))]
                        .is_quick_claw
                });
                if any_qc {
                    let u0 = (splitmix_hash(game_seed ^ 0x517C_C1B7) >> 11) as f64
                        * (1.0 / ((1u64 << 53) as f64));
                    let u = (u0 + f64::from(cell_visit_k) * PHI).fract();
                    let shared = u < (60.0 / 256.0);
                    qc = [shared, shared];
                }
            }
        }
        cb.quick_claw_roll = (qc[0] as u8) | ((qc[1] as u8) << 1);
        for s in 0..2usize {
            if (cb.mons[s * 3].vol_flags & vol_bit::CONFUSION) != 0 {
                let dur = if crn_mode == TrajCrnMode::PairedCrnStratified {
                    let perm = (splitmix_hash(game_seed ^ ((s as u64 + 3) * 0x9E37_79B9)) & 3) as u32;
                    2 + ((cell_visit_k.wrapping_add(perm)) & 3)
                } else {
                    2 + prng.random(4)
                };
                cb.mons[s * 3].timers[timer_idx::CONFUSION] = dur as u8;
            }
        }
        cb.prng_seed = prng.seed();

        let turn_root_cb = cb;
        Self {
            wi,
            own_i,
            opp_j,
            block_id,
            game_seed,
            indep_rng,
            table,
            cb,
            cache,
            turn_root_cb,
            turn_cap: 101,
            turn_rng: SplitMix64::new(0),
            turn_iters_done: 0,
            turn_target_iters: 0,
            is_vroot_exit_turn: false,
            t1_only_iters,
            t1_late_sum: 0.0,
            t1_late_n: 0,
            turn1_v0: None,
            steps_taken: 0,
            turn_ready: false,
        }
    }

    /// Advance forced/trivial turns until either the game ends (returning `Some((val0, rb_exit))`)
    /// or the next decision turn is initialized inside `scratch`.
    fn prepare_next_turn(
        &mut self,
        cfg: &TrajPreviewConfig,
        scratch: &mut TrajTurnScratch,
    ) -> Option<(f64, bool)> {
        let max_steps = cfg.max_turns.saturating_mul(3).saturating_add(16);
        while self.steps_taken < max_steps {
            if self.cb.outcome != 0 {
                let v0 = match self.cb.outcome {
                    1 => 1.0,
                    2 => 0.0,
                    _ => 0.5,
                };
                return Some((v0, false));
            }
            if let Some(v) = compact_turn_limit_outcome(&self.cb, &self.table) {
                return Some((v, false));
            }
            if self.cb.turn > cfg.max_turns {
                return Some((
                    compact_eval_leaf_blindspot(&self.cb, &self.table, &scratch.eg_weights),
                    true,
                ));
            }

            let is_idle = self.cb.sides[0].request == 1 && self.cb.sides[1].request == 1;
            self.is_vroot_exit_turn = false;
            if is_idle && self.t1_only_iters == 0 {
                let alive_sum = self.cb.sides[0].alive_mask.count_ones()
                    + self.cb.sides[1].alive_mask.count_ones();
                match cfg.rb_exit {
                    RbExitMode::Terminal => {}
                    RbExitMode::UncondBlindspot { max_alive } if alive_sum <= max_alive => {
                        return Some((
                            compact_eval_leaf_blindspot(&self.cb, &self.table, &scratch.eg_weights),
                            true,
                        ));
                    }
                    RbExitMode::CondBlindspot { max_alive }
                        if alive_sum <= max_alive
                            && !has_tactical_endgame_hazard(&self.cb, &self.table) =>
                    {
                        return Some((
                            compact_eval_leaf_blindspot(&self.cb, &self.table, &scratch.eg_weights),
                            true,
                        ));
                    }
                    RbExitMode::SearchVroot {
                        max_alive,
                        eval_iters,
                    } if alive_sum <= max_alive => {
                        self.is_vroot_exit_turn = true;
                        self.turn_target_iters = eval_iters.max(1);
                    }
                    RbExitMode::CondSearchVroot {
                        max_alive,
                        eval_iters,
                    } if alive_sum <= max_alive
                        && !has_tactical_endgame_hazard(&self.cb, &self.table) =>
                    {
                        self.is_vroot_exit_turn = true;
                        self.turn_target_iters = eval_iters.max(1);
                    }
                    RbExitMode::HybridCond {
                        max_alive,
                        eval_iters,
                    } if alive_sum <= max_alive => {
                        if !has_tactical_endgame_hazard(&self.cb, &self.table) {
                            return Some((
                                compact_eval_leaf_blindspot(
                                    &self.cb,
                                    &self.table,
                                    &scratch.eg_weights,
                                ),
                                true,
                            ));
                        }
                        self.is_vroot_exit_turn = true;
                        self.turn_target_iters = eval_iters.max(1);
                    }
                    _ => {}
                }

                // Reseed idle-turn PRNG (turn-indexed for CRN synchronization), except on Turn 1's
                // initial entry where `new()` already seeded/stratified Turn-1 Quick Claw and confusion.
                if !(self.steps_taken == 0 && self.cb.turn == 1) {
                    let prng_s = match cfg.crn_mode {
                        TrajCrnMode::Independent => self.indep_rng.next(),
                        TrajCrnMode::PairedCrn | TrajCrnMode::PairedCrnStratified => splitmix_hash(
                            self.game_seed
                                ^ ((u64::from(self.cb.turn)).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                ^ 0x1357_9BDF,
                        ),
                    };
                    let mut prng = nc2000_engine::prng::Prng::new(prng_s);
                    let qc = Battle::roll_quick_claw_with(self.table.ruleset, &mut prng);
                    self.cb.quick_claw_roll = (qc[0] as u8) | ((qc[1] as u8) << 1);
                    self.cb.prng_seed = prng.seed();
                }
            }

            let mut a0 = [0u8; 7];
            let mut a1 = [0u8; 7];
            let n0 = if self.cb.sides[0].request > 0 {
                self.cb.legal_actions(&self.table, 0, &mut a0).min(6)
            } else {
                0
            };
            let n1 = if self.cb.sides[1].request > 0 {
                self.cb.legal_actions(&self.table, 1, &mut a1).min(6)
            } else {
                0
            };
            if n0 == 0 && n1 == 0 {
                break;
            }
            if !self.is_vroot_exit_turn && self.t1_only_iters == 0 && n0 <= 1 && n1 <= 1 {
                let p0 = if n0 == 1 { a0[0] } else { 7 };
                let p1 = if n1 == 1 { a1[0] } else { 7 };
                self.cb.apply_actions(&self.table, [p0, p1]);
                self.steps_taken = self.steps_taken.saturating_add(1);
                continue;
            }

            let sseed = match cfg.crn_mode {
                TrajCrnMode::Independent => self.indep_rng.next(),
                TrajCrnMode::PairedCrn | TrajCrnMode::PairedCrnStratified => splitmix_hash(
                    self.game_seed
                        ^ ((u64::from(self.cb.turn)).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ (u64::from(self.steps_taken) << 24)
                        ^ 0x2468_ACE0,
                ),
            };
            let (root_cb, tcap) = scratch.reset_for_turn(
                &self.cb,
                &self.table,
                &self.cache,
                cfg.puct_eps,
                cfg.use_cf_policy,
            );
            self.turn_root_cb = root_cb;
            self.turn_cap = tcap;
            self.turn_rng = SplitMix64::new(sseed ^ 0xA24B_AED4_963E_E407);
            self.turn_iters_done = 0;
            if !self.is_vroot_exit_turn {
                self.turn_target_iters = if self.t1_only_iters > 0 {
                    self.t1_only_iters
                } else if self.cb.turn == 1 && cfg.turn1_iters > 0 {
                    cfg.turn1_iters
                } else {
                    cfg.iters_per_turn.max(1)
                };
            }
            self.turn_ready = true;
            return None;
        }
        let v0 = if self.cb.outcome != 0 {
            match self.cb.outcome {
                1 => 1.0,
                2 => 0.0,
                _ => 0.5,
            }
        } else {
            compact_eval_leaf_blindspot(&self.cb, &self.table, &scratch.eg_weights)
        };
        Some((v0, self.cb.outcome == 0))
    }

    fn finish_turn(&mut self, scratch: &TrajTurnScratch) -> Option<(f64, bool)> {
        let (best_acts, v_root0) = scratch.readout_turn();
        self.turn_ready = false;
        if self.is_vroot_exit_turn {
            return Some((v_root0, true));
        }
        self.cb.apply_actions(&self.table, best_acts);
        self.steps_taken = self.steps_taken.saturating_add(1);
        None
    }
}

#[inline]
fn bench_pair_index(t: [u8; 3]) -> Option<usize> {
    if t[1] >= 1 && t[1] <= 6 && t[2] >= 1 && t[2] <= 6 && t[1] != t[2] {
        Some(unordered_pair_idx(t[1] as usize - 1, t[2] as usize - 1))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player_state::LocalPlayer;
    use crate::preview::{MetaPool, MetaTeam};
    use nc2000_engine::battle::PokemonSet;
    use serde_json::json;
    use std::sync::Arc;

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

    #[test]
    fn preview_tempo_cache_exact_parity_and_bayesian_rm_convergence() {
        let dex = conformance::load_dex();
        let t1 = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
            mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide", "Swords Dance", "Hidden Power Bug"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
            mk("Skarmory", 50, "Leftovers", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
        ];
        let t2 = vec![
            mk("Raikou", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"]),
            mk("Suicune", 50, "Leftovers", &["Surf", "Ice Beam", "Rest", "Sleep Talk"]),
            mk("Exeggutor", 50, "Leftovers", &["Psychic", "Giga Drain", "Sleep Powder", "Explosion"]),
            mk("Tyranitar", 50, "Leftovers", &["Rock Slide", "Crunch", "Earthquake", "Pursuit"]),
            mk("Machamp", 50, "Berserk Gene", &["Cross Chop", "Earthquake", "Rock Slide", "Hidden Power Bug"]),
            mk("Umbreon", 50, "Leftovers", &["Pursuit", "Charm", "Rest", "Baton Pass"]),
        ];
        let b = Battle::from_fixture(&dex, "1,2,3,4", &t1, &t2).unwrap();
        assert!(is_compact_preview_supported(&b, &dex));
        let roster = CompactPreviewRoster::from_battle(&b, &dex, None);
        let pcache = PreviewTempoCache::build_for_preview_roster(&roster, [6, 6]);

        // Verify 0-ULP parity of `PreviewTempoCache::slice_for` vs fresh `TempoMatchCache::build`
        // including Berserk Gene lead (slot 5 of t2) and Baton Pass lead (slot 6 of t2).
        for picks in [
            [[1, 2, 3], [1, 2, 3]],
            [[4, 5, 6], [4, 5, 6]],
            [[3, 1, 6], [5, 2, 4]],
            [[2, 4, 5], [6, 1, 3]],
        ] {
            let (table, cb) = roster.build_turn1(picks, 0);
            let direct = TempoMatchCache::build(&cb, &table);
            let sliced = pcache.slice_for(&cb);
            let v_direct = evaluate_cf_value(&cb, &table, Some(&direct), 1.0);
            let v_sliced = evaluate_cf_value(&cb, &table, Some(&sliced), 1.0);
            assert!(
                (v_direct - v_sliced).abs() < 1e-12,
                "PreviewTempoCache::slice_for drift: {v_direct} vs {v_sliced} on {picks:?}"
            );
        }

        // Verify Multi-World Bayesian RM+ exactness on RPS + heterogeneous column counts.
        let rps = [0.5, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.5];
        let sol = solve_bayesian_rm_plus(3, &[(1.0, 3, &rps)], 1000);
        assert!(sol.duality_gap < 1e-3, "RPS gap {}", sol.duality_gap);
        for &p in &sol.own_policy {
            assert!((p - 1.0 / 3.0).abs() < 0.01, "RPS policy {:?}", sol.own_policy);
        }
        // Heterogeneous column counts (world 0 has 2 cols, world 1 has 4 cols).
        let w0 = [0.8, 0.2, 0.2, 0.8];
        let w1 = [0.7, 0.3, 0.9, 0.9, 0.3, 0.7, 0.9, 0.9];
        let hsol = solve_bayesian_rm_plus(2, &[(0.5, 2, &w0), (0.5, 4, &w1)], 1000);
        assert!(hsol.duality_gap < 1e-3, "hetero gap {}", hsol.duality_gap);
        assert!((hsol.value - 0.5).abs() < 0.01, "hetero value {}", hsol.value);
    }

    #[test]
    fn stepped_cf_preview_slice_invariance_c_sensitivity_and_mask_legality() {
        let dex = conformance::load_dex();
        let t_a = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
            mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide", "Swords Dance", "Hidden Power Bug"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
            mk("Skarmory", 50, "Leftovers", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
        ];
        let t_b = vec![
            mk("Raikou", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"]),
            mk("Suicune", 50, "Leftovers", &["Surf", "Ice Beam", "Rest", "Sleep Talk"]),
            mk("Exeggutor", 50, "Leftovers", &["Psychic", "Giga Drain", "Sleep Powder", "Explosion"]),
            mk("Tyranitar", 50, "Leftovers", &["Rock Slide", "Crunch", "Earthquake", "Pursuit"]),
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Umbreon", 50, "Leftovers", &["Pursuit", "Charm", "Rest", "Baton Pass"]),
        ];
        let pool = Arc::new(MetaPool {
            teams: vec![MetaTeam { id: "tb".into(), sets: t_b.clone(), weight: Some(1.0) }],
        });
        let b = Battle::from_fixture(&dex, "1,2,3,4", &t_a, &t_b).unwrap();
        let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(&b, &dex, 0, t_a.clone()).unwrap();
        lp.observe(&b, &dex, &mut obs).unwrap();
        let mut belief = Belief::new(&dex, &pool, &obs);
        belief.sync(&dex, &obs);
        let pos = lp.position(&dex, &mut belief, &obs, &mut SplitMix64::new(99)).unwrap();

        // 1. Exact bit-identical slice invariance (`step(1)*256 == step(64)*4 == step(256)`).
        let mk_search = |c: f64| {
            let mut bs = BlindSearch::from_observation(
                &pos,
                &dex,
                RmConfig { c, ..Default::default() },
                0,
                777,
            );
            bs.prune_preview_aliases(&dex);
            bs
        };
        let mut s_one = mk_search(0.4);
        for _ in 0..256 {
            s_one.step(&dex, &belief, &obs, 1);
        }
        let mut s_chunk = mk_search(0.4);
        for _ in 0..4 {
            s_chunk.step(&dex, &belief, &obs, 64);
        }
        let mut s_full = mk_search(0.4);
        s_full.step(&dex, &belief, &obs, 256);

        assert_eq!(s_one.visits(), s_full.visits());
        assert_eq!(s_chunk.visits(), s_full.visits());
        assert_eq!(s_one.means(), s_full.means());
        assert_eq!(s_chunk.means(), s_full.means());
        assert_eq!(s_one.best(), s_full.best());
        assert_eq!(s_chunk.best(), s_full.best());
        assert_eq!(s_one.node_count(), s_full.node_count());
        assert!(s_full.node_count() > 0);
        assert!(!s_full.root_replies().is_empty());
        // Visit-sample invariant: >= 2 distinct actions visited early.
        assert!(s_full.visits().iter().filter(|&&n| n > 0).count() >= 2);

        // 2. Double-Oracle admission-fill finalize invariant: fills MUST drain before `sol2` / `Polish`.
        let mut rng_do = SplitMix64::new(5151);
        let mut model_clone = pos.model().clone();
        let acts = model_clone.legal_choices(&dex, 0);
        let mut stepped = SteppedCfPreview::try_new(
            pos.model(),
            &dex,
            &belief,
            &obs,
            0,
            &acts,
            None,
            0.4,
            &mut rng_do,
        )
        .unwrap();
        stepped.cfg.total_iters = 3000;
        stepped.cfg.coarse_iters = 24;
        stepped.cfg.do_iters = 32;
        stepped.cfg.do_candidates = 4;
        stepped.cfg.do_margin = -0.5;
        stepped.cfg.polish_chunk = 32;
        for w in &mut stepped.coarse_per_w {
            *w = 8;
        }
        let mut entered_polish = false;
        for _ in 0..3000 {
            stepped.step_one(&mut rng_do);
            if matches!(stepped.phase, SteppedPreviewPhase::Polish { .. }) {
                entered_polish = true;
                for wi in 0..stepped.s2_world_ids.len() {
                    for &own_i in &stepped.s_me {
                        for &opp_j in &stepped.s_opp[wi] {
                            let n = stepped
                                .cells
                                .get(&(wi, own_i, opp_j))
                                .map_or(0, |c| c.total_n);
                            assert!(
                                n > 0,
                                "entered Polish before DO fill drained for ({wi},{own_i},{opp_j})"
                            );
                        }
                    }
                }
                break;
            }
        }
        assert!(entered_polish, "SteppedCfPreview should reach Polish under tight test budget");

        // 2. Exploration constant `c` sensitivity (`c = 0.4` vs `c = 1.0` at 512 iters).
        let mut s_c04 = mk_search(0.4);
        let mut s_c10 = mk_search(1.0);
        s_c04.step(&dex, &belief, &obs, 512);
        s_c10.step(&dex, &belief, &obs, 512);
        assert_ne!(
            s_c04.means(),
            s_c10.means(),
            "c = 0.4 vs c = 1.0 must produce distinct SteppedCfPreview rollouts"
        );

        // 3. Explicit `mask_actions` enforcement: masked actions get 0 visits and are never chosen.
        let mut s_masked = mk_search(0.4);
        let mut allowed = vec![false; s_masked.actions().len()];
        allowed[0] = true;
        allowed[5] = true;
        allowed[10] = true;
        s_masked.mask_actions(&allowed);
        s_masked.step(&dex, &belief, &obs, 128);
        assert!(s_masked
            .visits()
            .iter()
            .zip(&allowed)
            .all(|(&n, &ok)| ok || n == 0));
        let chosen = s_masked.best().unwrap();
        let chosen_idx = s_masked.actions().iter().position(|&c| c == chosen).unwrap();
        assert!(allowed[chosen_idx], "best() returned masked preview action");
    }

    #[test]
    fn stepped_cf_preview_execution_policy_matches_best_choice_and_protocol_agent() {
        use crate::decision::{DecisionPolicy, PolicyMode};
        use crate::player::PlayerChannel;
        use crate::ProtocolAgent;

        let dex = conformance::load_dex();
        let t_a = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
            mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide", "Swords Dance", "Hidden Power Bug"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
            mk("Skarmory", 50, "Leftovers", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
        ];
        let t_b = vec![
            mk("Raikou", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"]),
            mk("Suicune", 50, "Leftovers", &["Surf", "Ice Beam", "Rest", "Sleep Talk"]),
            mk("Exeggutor", 50, "Leftovers", &["Psychic", "Giga Drain", "Sleep Powder", "Explosion"]),
            mk("Tyranitar", 50, "Leftovers", &["Rock Slide", "Crunch", "Earthquake", "Pursuit"]),
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Umbreon", 50, "Leftovers", &["Pursuit", "Charm", "Rest", "Baton Pass"]),
        ];
        let pool = MetaPool {
            teams: vec![MetaTeam { id: "tb".into(), sets: t_b.clone(), weight: Some(1.0) }],
        };
        let mut b = Battle::from_fixture(&dex, "1,2,3,4", &t_a, &t_b).unwrap();
        let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(&b, &dex, 0, t_a.clone()).unwrap();
        lp.observe(&b, &dex, &mut obs).unwrap();
        let mut belief = Belief::new(&dex, &pool, &obs);
        belief.sync(&dex, &obs);
        let pos = lp.position(&dex, &mut belief, &obs, &mut SplitMix64::new(99)).unwrap();

        let mut rng = SplitMix64::new(4242);
        let mut model_clone = pos.model().clone();
        let acts = model_clone.legal_choices(&dex, 0);
        let mut stepped = SteppedCfPreview::try_new(
            pos.model(),
            &dex,
            &belief,
            &obs,
            0,
            &acts,
            None,
            0.4,
            &mut rng,
        )
        .unwrap();
        for _ in 0..512 {
            stepped.step_one(&mut rng);
        }

        // Test both pure gate (high margin) and mixed gate (negative margin) for exact parity.
        for (min_margin, expect_pure) in [(10.0, true), (-1.0, false)] {
            stepped.cfg.policy_mode = PreviewPolicyMode::LcbGatedMixed {
                min_mix_margin: min_margin,
                dust_ratio: 0.08,
                lcb_z: 0.0,
            };
            let done = 512u32;
            let entries = stepped.execution_policy(done);
            assert!(!entries.is_empty());
            let sum: f64 = entries.iter().map(|(_, p)| *p).sum();
            assert!((sum - 1.0).abs() < 1e-12, "policy sum {sum} != 1.0");
            assert!(entries.iter().all(|(_, p)| p.is_finite() && *p > 0.0));
            if expect_pure {
                assert_eq!(entries.len(), 1, "high margin must yield pure execution policy");
            }
            let dp = DecisionPolicy::new("test", entries.iter().copied()).unwrap();
            for seed in 0u64..256 {
                let draw = SplitMix64::new(seed ^ u64::from(done)).next_f64();
                assert_eq!(
                    dp.sample(draw),
                    stepped.best_choice(seed, done),
                    "execution_policy sample diverged from best_choice at seed={seed}, margin={min_margin}"
                );
            }
        }

        // Verify ProtocolAgent::preview_execution_policy preserves PolicyMode::Legacy untouched.
        let mut ch = PlayerChannel::new(0);
        let frame = ch.frame(&mut b, &dex).unwrap();
        let req_json = serde_json::to_string(&frame.request).unwrap();
        let mut agent = ProtocolAgent::new(&dex, 0, pool, RmConfig { c: 0.4, ..Default::default() }, 777);
        agent.set_own_team(t_a);
        for line in &frame.lines {
            agent.push_line(&dex, line);
        }
        assert!(agent.on_request(&dex, &req_json).unwrap());
        agent.step(&dex, 256).unwrap();

        let legacy_before = agent.decision_policy(&dex, PolicyMode::Legacy).unwrap();
        let exec_pol = agent.preview_execution_policy(&dex).unwrap();
        let legacy_after = agent.decision_policy(&dex, PolicyMode::Legacy).unwrap();

        assert_eq!(legacy_before, legacy_after, "preview_execution_policy must be strictly read-only");
        assert_eq!(legacy_before.source(), "legacy");
        assert_eq!(legacy_before.actions().len(), 1);
        assert!(
            matches!(exec_pol.source(), "cf-preview-mix" | "cf-preview-pure"),
            "unexpected source: {}",
            exec_pol.source()
        );
        let legacy_input = &legacy_before.actions()[0].input;
        assert!(
            exec_pol.actions().iter().any(|a| &a.input == legacy_input),
            "legacy best choice {legacy_input} not in execution policy support {:?}",
            exec_pol.actions()
        );
    }

    #[test]
    fn stepped_calib_preview_phase_boundary_slice_invariance_and_zero_leak() {
        use crate::decision::DecisionPolicy;
        let dex = conformance::load_dex();
        let t_a = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Leftovers", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
            mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide", "Swords Dance", "Hidden Power Bug"]),
            mk("Gengar", 50, "Leftovers", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
            mk("Skarmory", 50, "Leftovers", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
        ];
        let t_b1 = vec![
            mk("Raikou", 50, "Leftovers", &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"]),
            mk("Suicune", 50, "Leftovers", &["Surf", "Ice Beam", "Rest", "Sleep Talk"]),
            mk("Exeggutor", 50, "Leftovers", &["Psychic", "Giga Drain", "Sleep Powder", "Explosion"]),
            mk("Tyranitar", 50, "Leftovers", &["Rock Slide", "Crunch", "Earthquake", "Pursuit"]),
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Umbreon", 50, "Leftovers", &["Pursuit", "Charm", "Rest", "Baton Pass"]),
        ];
        let t_b2 = vec![
            mk("Raikou", 50, "Leftovers", &["Thunder", "Crunch", "Rest", "Sleep Talk"]),
            mk("Suicune", 50, "Leftovers", &["Hydro Pump", "Ice Beam", "Toxic", "Rest"]),
            mk("Exeggutor", 50, "Leftovers", &["Psychic", "Stun Spore", "Leech Seed", "Explosion"]),
            mk("Tyranitar", 50, "Leftovers", &["Rock Slide", "Fire Blast", "Dynamic Punch", "Crunch"]),
            mk("Snorlax", 55, "Leftovers", &["Double-Edge", "Belly Drum", "Earthquake", "Lovely Kiss"]),
            mk("Umbreon", 50, "Leftovers", &["Mean Look", "Baton Pass", "Charm", "Rest"]),
        ];
        let pool = MetaPool {
            teams: vec![
                MetaTeam { id: "tb1".into(), sets: t_b1.clone(), weight: Some(0.6) },
                MetaTeam { id: "tb2".into(), sets: t_b2.clone(), weight: Some(0.4) },
            ],
        };

        let make_env = |opp_sets: &[PokemonSet]| {
            let b = Battle::from_fixture(&dex, "1,2,3,4", &t_a, opp_sets).unwrap();
            let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(&b, &dex, 0, t_a.clone()).unwrap();
            lp.observe(&b, &dex, &mut obs).unwrap();
            let mut belief = Belief::new(&dex, &pool, &obs);
            belief.sync(&dex, &obs);
            let pos = lp.position(&dex, &mut belief, &obs, &mut SplitMix64::new(123)).unwrap();
            (pos, belief, obs)
        };
        let (pos1, bel1, obs1) = make_env(&t_b1);
        let (pos2, bel2, obs2) = make_env(&t_b2);

        let mk_calib = |model: &Battle, bel: &Belief, obs: &crate::observe::Observer| {
            let mut rng = SplitMix64::new(2026_0303);
            let mut model_clone = model.clone();
            let acts = model_clone.legal_choices(&dex, 0);
            let mut s = SteppedCfPreview::try_new_with_calib(
                model,
                &dex,
                bel,
                obs,
                0,
                &acts,
                None,
                0.4,
                Some(TrajCalibConfig {
                    turn1_iters: 16,
                    iters_per_turn: 16,
                    rb_eval_iters: 16,
                    support_k: 6,
                    ..TrajCalibConfig::default()
                }),
                &mut rng,
            )
            .unwrap();
            // Compact total budget so `4096` steps cross `TrajCalib -> Coarse -> DO -> Polish`.
            s.cfg.total_iters = 4096;
            s.cfg.coarse_iters = 16;
            s.cfg.do_iters = 16;
            s.cfg.polish_chunk = 32;
            if let Some(ref mut cal) = s.calib {
                cal.calib_iters = 1600;
                cal.explore_iters = 800;
                cal.traj_cfg.total_iters = 1600;
            }
            (s, rng)
        };

        // 1. Exact bit-identical slice invariance across the TrajCalib -> Stage-2 phase boundary.
        let (mut s_one, mut r_one) = mk_calib(pos1.model(), &bel1, &obs1);
        for _ in 0..4096 {
            s_one.step_one(&mut r_one);
        }
        assert!(s_one.calib.is_none(), "TrajCalib must finalize and drop scratch state");
        assert!(!s_one.calib_obs.is_empty(), "TrajCalib must collect CRN calibration observations");

        let (mut s_chunk, mut r_chunk) = mk_calib(pos1.model(), &bel1, &obs1);
        for _ in 0..64 {
            for _ in 0..64 {
                s_chunk.step_one(&mut r_chunk);
            }
        }
        assert_eq!(s_one.node_count(), s_chunk.node_count());
        assert_eq!(s_one.nash_value(4096), s_chunk.nash_value(4096));
        assert_eq!(s_one.execution_policy(4096), s_chunk.execution_policy(4096));
        for seed in 0u64..64 {
            assert_eq!(s_one.best_choice(seed, 4096), s_chunk.best_choice(seed, 4096));
        }
        let entries = s_one.execution_policy(4096);
        let dp = DecisionPolicy::new("calib-test", entries.iter().copied()).unwrap();
        for seed in 0u64..64 {
            let draw = SplitMix64::new(seed ^ 4096u64).next_f64();
            assert_eq!(dp.sample(draw), s_one.best_choice(seed, 4096));
        }

        // 2. Zero hidden-info leakage: swapping true opponent hidden moves/items gives bit-identical output.
        let (mut s_alt, mut r_alt) = mk_calib(pos2.model(), &bel2, &obs2);
        for _ in 0..4096 {
            s_alt.step_one(&mut r_alt);
        }
        assert_eq!(s_one.execution_policy(4096), s_alt.execution_policy(4096));
        assert_eq!(s_one.nash_value(4096), s_alt.nash_value(4096));
        for seed in 0u64..32 {
            assert_eq!(s_one.best_choice(seed, 4096), s_alt.best_choice(seed, 4096));
        }
    }

    #[test]
    fn stepped_cf_preview_traj_calib_castle_free_invariance_zero_leak_and_turn_cap() {
        use crate::decision::DecisionPolicy;
        use crate::player::PlayerChannel;
        use crate::preview::{MetaPool, MetaTeam};
        use crate::{ProtocolAgent, RmConfig};
        use nc2000_engine::rules::Ruleset;

        let dex = conformance::load_dex();
        // 100% Castle-legal (no NYPC Lovely Kiss, valid min-levels, distinct items per team) multi-world rosters.
        let t_a = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Bright Powder", &["Thunderbolt", "Drill Peck", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Gold Berry", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
            mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide", "Swords Dance", "Body Slam"]),
            mk("Gengar", 50, "Quick Claw", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
            mk("Skarmory", 50, "Mint Berry", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
        ];
        let t_b1 = vec![
            mk("Raikou", 50, "Magnet", &["Thunderbolt", "Protect", "Roar", "Rest"]),
            mk("Suicune", 50, "Mint Berry", &["Surf", "Ice Beam", "Rest", "Sleep Talk"]),
            mk("Exeggutor", 50, "Quick Claw", &["Psychic", "Giga Drain", "Sleep Powder", "Explosion"]),
            mk("Tyranitar", 55, "Miracle Berry", &["Rock Slide", "Crunch", "Earthquake", "Pursuit"]),
            mk("Snorlax", 50, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Umbreon", 50, "Gold Berry", &["Pursuit", "Charm", "Rest", "Baton Pass"]),
        ];
        let t_b2 = vec![
            mk("Raikou", 50, "Mint Berry", &["Thunder", "Roar", "Rest", "Sleep Talk"]),
            mk("Suicune", 50, "Leftovers", &["Surf", "Ice Beam", "Toxic", "Rest"]),
            mk("Exeggutor", 50, "Gold Berry", &["Psychic", "Stun Spore", "Leech Seed", "Explosion"]),
            mk("Tyranitar", 55, "Quick Claw", &["Rock Slide", "Fire Blast", "Dynamic Punch", "Crunch"]),
            mk("Snorlax", 50, "Miracle Berry", &["Double-Edge", "Earthquake", "Self-Destruct", "Curse"]),
            mk("Umbreon", 50, "Bright Powder", &["Mean Look", "Baton Pass", "Charm", "Rest"]),
        ];
        let pool = MetaPool {
            teams: vec![
                MetaTeam { id: "tb1".into(), sets: t_b1.clone(), weight: Some(0.6) },
                MetaTeam { id: "tb2".into(), sets: t_b2.clone(), weight: Some(0.4) },
            ],
        };

        let make_env = |side: usize, opp_sets: &[PokemonSet], ruleset: Ruleset| {
            let (p1, p2) = if side == 0 { (&t_a[..], opp_sets) } else { (opp_sets, &t_a[..]) };
            let b = Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", p1, p2, ruleset).unwrap();
            let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(&b, &dex, side, t_a.clone()).unwrap();
            lp.observe(&b, &dex, &mut obs).unwrap();
            let mut belief = Belief::new(&dex, &pool, &obs);
            belief.sync(&dex, &obs);
            assert!(!belief.is_fallback(), "Castle-legal multi-world pool must stay alive");
            assert_eq!(belief.alive().len(), 2);
            let pos = lp.position(&dex, &mut belief, &obs, &mut SplitMix64::new(123)).unwrap();
            assert_eq!(pos.model().ruleset, ruleset);
            (pos, belief, obs)
        };

        let mk_calib = |model: &Battle, bel: &Belief, obs: &crate::observe::Observer, side: usize| {
            let mut rng = SplitMix64::new(2026_1126 ^ (side as u64));
            let mut model_clone = model.clone();
            let acts = model_clone.legal_choices(&dex, side);
            let mut s = SteppedCfPreview::try_new_with_calib(
                model,
                &dex,
                bel,
                obs,
                side,
                &acts,
                None,
                0.4,
                Some(TrajCalibConfig {
                    turn1_iters: 16,
                    iters_per_turn: 16,
                    rb_eval_iters: 16,
                    support_k: 6,
                    ..TrajCalibConfig::default()
                }),
                &mut rng,
            )
            .expect("SteppedCfPreview::try_new_with_calib must activate on Castle");
            s.cfg.total_iters = 4096;
            s.cfg.coarse_iters = 16;
            s.cfg.do_iters = 16;
            s.cfg.polish_chunk = 32;
            if let Some(ref mut cal) = s.calib {
                cal.calib_iters = 2048;
                cal.explore_iters = 1024;
                cal.traj_cfg.total_iters = 2048;
            }
            (s, rng)
        };

        // 1. Both Side 0 (1P) and Side 1 (2P) under `castle-free`: full phase progression,
        //    bit-identical slice invariance across TrajCalib -> Stage-2, and zero hidden-info leakage.
        for side in [0usize, 1usize] {
            let (pos1, bel1, obs1) = make_env(side, &t_b1, Ruleset::castle_free());
            let (pos2, bel2, obs2) = make_env(side, &t_b2, Ruleset::castle_free());

            let (mut s_one, mut r_one) = mk_calib(pos1.model(), &bel1, &obs1, side);
            for _ in 0..4096 {
                s_one.step_one(&mut r_one);
            }
            assert!(s_one.calib.is_none(), "Castle side {side}: TrajCalib must finalize");
            assert!(!s_one.calib_obs.is_empty(), "Castle side {side}: must collect TrajCalib obs");
            let v_nash = s_one.nash_value(4096);
            assert!(v_nash.is_finite() && (0.0..=1.0).contains(&v_nash));

            // Confirm cells preserve `castle-free` ruleset and uncapped horizon (`turn_cap == 101`).
            assert!(!s_one.cells.is_empty());
            for cell in s_one.cells.values() {
                assert_eq!(cell.table.ruleset, Ruleset::castle_free());
                assert_eq!(cell.turn_cap, 101);
            }

            let (mut s_chunk, mut r_chunk) = mk_calib(pos1.model(), &bel1, &obs1, side);
            for _ in 0..64 {
                for _ in 0..64 {
                    s_chunk.step_one(&mut r_chunk);
                }
            }
            assert_eq!(s_one.node_count(), s_chunk.node_count());
            assert_eq!(s_one.nash_value(4096), s_chunk.nash_value(4096));
            assert_eq!(s_one.execution_policy(4096), s_chunk.execution_policy(4096));
            let entries = s_one.execution_policy(4096);
            let dp = DecisionPolicy::new("castle-calib-test", entries.iter().copied()).unwrap();
            for seed in 0u64..32 {
                let draw = SplitMix64::new(seed ^ 4096u64).next_f64();
                assert_eq!(dp.sample(draw), s_one.best_choice(seed, 4096));
                assert_eq!(s_one.best_choice(seed, 4096), s_chunk.best_choice(seed, 4096));
            }

            // Zero hidden-info leakage under `castle-free`: swapping true opponent hidden moves/items
            // produces bit-identical policy and Nash value.
            let (mut s_alt, mut r_alt) = mk_calib(pos2.model(), &bel2, &obs2, side);
            for _ in 0..4096 {
                s_alt.step_one(&mut r_alt);
            }
            assert_eq!(s_one.execution_policy(4096), s_alt.execution_policy(4096));
            assert_eq!(s_one.nash_value(4096), s_alt.nash_value(4096));
        }

        // 2. Explicit `castle-tournament` (`L_TURN = 80`) clamps CfPreviewCell & TrajTurnScratch `turn_cap` to 80.
        {
            let (pos_t, bel_t, obs_t) = make_env(0, &t_b1, Ruleset::castle_tournament());
            let (mut s_t, mut r_t) = mk_calib(pos_t.model(), &bel_t, &obs_t, 0);
            for _ in 0..2560 {
                s_t.step_one(&mut r_t);
            }
            assert!(!s_t.cells.is_empty());
            for cell in s_t.cells.values() {
                assert_eq!(cell.table.ruleset, Ruleset::castle_tournament());
                assert_eq!(cell.turn_cap, 80);
            }
        }

        // 3. End-to-end `ProtocolAgent::new_with_ruleset(..., Ruleset::castle_free())` activates
        //    `SteppedCfPreview` (policy-v4) on Turn 0 and returns a legal Castle Team Preview choice.
        {
            let mut b = Battle::from_fixture_with_ruleset(
                &dex,
                "1,2,3,4",
                &t_a,
                &t_b1,
                Ruleset::castle_free(),
            )
            .unwrap();
            let mut ch = PlayerChannel::new(0);
            let frame = ch.frame(&mut b, &dex).unwrap();
            let req_json = serde_json::to_string(&frame.request).unwrap();
            let mut agent = ProtocolAgent::new_with_ruleset(
                &dex,
                0,
                pool.clone(),
                RmConfig::default(),
                777,
                Ruleset::castle_free(),
            );
            agent.set_own_team(t_a.clone());
            for line in &frame.lines {
                agent.push_line(&dex, line);
            }
            assert!(agent.on_request(&dex, &req_json).unwrap());
            agent.step(&dex, 256).unwrap();
            let pol = agent
                .preview_execution_policy(&dex)
                .expect("ProtocolAgent under castle-free must activate SteppedCfPreview at Turn 0");
            assert!(
                !pol.actions().is_empty(),
                "Castle SteppedCfPreview execution policy must be non-empty"
            );
            let pick = agent.best(&dex).expect("Castle Team Preview pick");
            assert!(pick.starts_with("team "), "expected team choice, got {pick:?}");
            b.choose(&dex, 0, &pick).expect("Castle preview choice must be legal in Battle");
        }
    }

    #[test]
    fn solve_bayesian_rm_plus_with_priors_invariance_best_response_and_hybrid() {
        // 1. All-None fast path is 0-ULP bit-identical to `solve_bayesian_rm_plus`.
        let w0 = [0.5, 0.2, 0.8, 0.7, 0.5, 0.3, 0.1, 0.9, 0.5];
        let w1 = [0.4, 0.6, 0.7, 0.3, 0.2, 0.9];
        let worlds = [(0.6, 3usize, w0.as_slice()), (0.4, 2usize, w1.as_slice())];
        let base = solve_bayesian_rm_plus(3, &worlds, 400);
        let none = solve_bayesian_rm_plus_with_priors(3, &worlds, &[None, None], 400);
        assert_eq!(base.own_policy, none.own_policy);
        assert_eq!(base.opp_policies, none.opp_policies);
        assert_eq!(base.value.to_bits(), none.value.to_bits());
        assert_eq!(base.duality_gap.to_bits(), none.duality_gap.to_bits());
        assert_eq!(base.row_guarantees, none.row_guarantees);

        // 2. All-Some computes exact closed-form Bayesian best response with 0 duality gap.
        let q0 = [0.1, 0.8, 0.1];
        let q1 = [0.25, 0.75];
        let br = solve_bayesian_rm_plus_with_priors(3, &worlds, &[Some(&q0), Some(&q1)], 400);
        assert_eq!(br.duality_gap, 0.0);
        assert_eq!(br.opp_policies[0], q0);
        assert_eq!(br.opp_policies[1], q1);
        let expected_ev = |i: usize| -> f64 {
            let e0: f64 = (0..3).map(|j| w0[i * 3 + j] * q0[j]).sum();
            let e1: f64 = (0..2).map(|j| w1[i * 2 + j] * q1[j]).sum();
            0.6 * e0 + 0.4 * e1
        };
        let evs = [expected_ev(0), expected_ev(1), expected_ev(2)];
        let best_i = (0..3)
            .max_by(|&a, &b| evs[a].total_cmp(&evs[b]))
            .unwrap();
        assert_eq!(br.own_policy[best_i], 1.0);
        assert!((br.value - evs[best_i]).abs() < 1e-12);
        for i in 0..3 {
            assert!((br.row_vs_q[i] - evs[i]).abs() < 1e-12);
            assert!((br.row_guarantees[i] - evs[i]).abs() < 1e-12);
        }

        // 3. Hybrid (world 0 fixed to q0, world 1 adversarial matching pennies):
        //    world 0 gives row 0 = 0.9, row 1 = 0.5 against q0=[1, 0];
        //    world 1 is 2x2 matching pennies [1, 0; 0, 1].
        //    With weights (0.5, 0.5): maximizing 0.5*(0.9 p + 0.5(1-p)) + 0.5*min(p, 1-p)
        //    peaks at p = 0.5 (value = 0.5*0.7 + 0.5*0.5 = 0.60), NOT pure row 0 (value = 0.45)!
        let hw0 = [0.9, 0.1, 0.5, 0.5];
        let hw1 = [1.0, 0.0, 0.0, 1.0];
        let hworlds = [(0.5, 2usize, hw0.as_slice()), (0.5, 2usize, hw1.as_slice())];
        let hq0 = [1.0, 0.0];
        let hsol = solve_bayesian_rm_plus_with_priors(2, &hworlds, &[Some(&hq0), None], 1000);
        assert_eq!(hsol.opp_policies[0], hq0);
        assert!(hsol.duality_gap < 1e-3, "duality gap {}", hsol.duality_gap);
        assert!((hsol.value - 0.60).abs() < 5e-3, "value {}", hsol.value);
        assert!(
            (hsol.own_policy[0] - 0.5).abs() < 0.03,
            "own_policy {:?}",
            hsol.own_policy
        );
    }

    #[test]
    fn stepped_cf_preview_consumes_belief_prior_and_pick_prior_without_legacy_downgrade() {
        use crate::player::PlayerChannel;
        use crate::preview::{MetaPool, MetaTeam};
        use crate::{BeliefPrior, BlindSearch, PickPrior, ProtocolAgent, RmConfig};
        use nc2000_engine::rules::Ruleset;
        use std::sync::Arc;

        let dex = conformance::load_dex();
        let t_a = vec![
            mk("Snorlax", 55, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Zapdos", 50, "Bright Powder", &["Thunderbolt", "Drill Peck", "Rest", "Sleep Talk"]),
            mk("Cloyster", 50, "Gold Berry", &["Surf", "Spikes", "Explosion", "Rapid Spin"]),
            mk("Marowak", 50, "Thick Club", &["Earthquake", "Rock Slide", "Swords Dance", "Body Slam"]),
            mk("Gengar", 50, "Quick Claw", &["Thunderbolt", "Ice Punch", "Hypnosis", "Explosion"]),
            mk("Skarmory", 50, "Mint Berry", &["Drill Peck", "Whirlwind", "Rest", "Curse"]),
        ];
        let t_b = vec![
            mk("Raikou", 50, "Magnet", &["Thunderbolt", "Protect", "Roar", "Rest"]),
            mk("Suicune", 50, "Mint Berry", &["Surf", "Ice Beam", "Rest", "Sleep Talk"]),
            mk("Exeggutor", 50, "Quick Claw", &["Psychic", "Giga Drain", "Sleep Powder", "Explosion"]),
            mk("Tyranitar", 55, "Miracle Berry", &["Rock Slide", "Crunch", "Earthquake", "Pursuit"]),
            mk("Snorlax", 50, "Leftovers", &["Body Slam", "Earthquake", "Curse", "Rest"]),
            mk("Umbreon", 50, "Gold Berry", &["Pursuit", "Charm", "Rest", "Baton Pass"]),
        ];
        // Also test `party_order_matters` (Beat Up) folding with an off-pool team.
        let mut t_b_beatup = t_b.clone();
        t_b_beatup[5].moves = vec!["Beat Up".into(), "Pursuit".into(), "Rest".into(), "Charm".into()];

        let in_pool = MetaPool {
            teams: vec![MetaTeam {
                id: "tb_castle".into(),
                sets: t_b.clone(),
                weight: Some(1.0),
            }],
        };
        let empty_pool = MetaPool { teams: Vec::new() };

        // A. Off-pool `BeliefPrior.lead` under BOTH PS and `castle-free`:
        //    must keep `SteppedCfPreview` active (no LegacyRollout downgrade!),
        //    must stay slice-invariant, and must shift preview evaluation across opposite priors.
        let prior_lead_raikou = Arc::new(BeliefPrior::from_json(
            r#"{"species":{"raikou":{"lead":0.99},"exeggutor":{"lead":0.01},"tyranitar":{"lead":0.01},"suicune":{"lead":0.01},"snorlax":{"lead":0.01},"umbreon":{"lead":0.01}}}"#,
        ));
        let prior_lead_egg = Arc::new(BeliefPrior::from_json(
            r#"{"species":{"raikou":{"lead":0.01},"exeggutor":{"lead":0.99},"tyranitar":{"lead":0.01},"suicune":{"lead":0.01},"snorlax":{"lead":0.01},"umbreon":{"lead":0.01}}}"#,
        ));
        for ruleset in [Ruleset::default(), Ruleset::castle_free()] {
            let run_blind_prior = |prior: Arc<BeliefPrior>, opp_sets: &[PokemonSet], chunk: u32| {
                let b = Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", &t_a, opp_sets, ruleset).unwrap();
                let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(&b, &dex, 0, t_a.clone()).unwrap();
                lp.observe(&b, &dex, &mut obs).unwrap();
                let mut belief = Belief::new(&dex, &empty_pool, &obs);
                belief.set_prior(prior);
                belief.sync(&dex, &obs);
                assert!(belief.has_preview_prior(&obs));
                let pos = lp.position(&dex, &mut belief, &obs, &mut SplitMix64::new(42)).unwrap();
                let mut bs = BlindSearch::from_observation(&pos, &dex, RmConfig::default(), 0, 0xCAFE_0001);
                bs.prune_preview_aliases(&dex);
                bs.set_opponent_preview_prior(true);
                let mut rem = 256u32;
                while rem > 0 {
                    let s = chunk.min(rem);
                    bs.step(&dex, &belief, &obs, s);
                    rem -= s;
                }
                assert!(
                    bs.uses_cf_preview(),
                    "{ruleset:?}: BlindSearch with BeliefPrior.lead must stay on SteppedCfPreview"
                );
                (bs.best().unwrap(), bs.preview_execution_policy().unwrap())
            };
            let (pick_r1, pol_r1) = run_blind_prior(prior_lead_raikou.clone(), &t_b, 256);
            let (pick_r2, pol_r2) = run_blind_prior(prior_lead_raikou.clone(), &t_b, 16);
            assert_eq!(pick_r1, pick_r2, "{ruleset:?}: slice invariance failed");
            assert_eq!(pol_r1.actions(), pol_r2.actions());
            assert!(
                pol_r1.source().starts_with("cf-preview-"),
                "expected cf-preview source, got {}",
                pol_r1.source()
            );
            // Beat Up opponent (`opp_order_matters == true`) also activates cleanly.
            let (_, pol_bu) = run_blind_prior(prior_lead_raikou.clone(), &t_b_beatup, 128);
            assert!(pol_bu.source().starts_with("cf-preview-"));

            let (pick_e, _) = run_blind_prior(prior_lead_egg.clone(), &t_b, 256);
            // Check Stage-1/calibrated Nash value explicitly differs across opposite lead priors.
            let b_cmp = Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", &t_a, &t_b, ruleset).unwrap();
            let (mut lp_a, mut obs_a) = LocalPlayer::new_with_own_sets(&b_cmp, &dex, 0, t_a.clone()).unwrap();
            lp_a.observe(&b_cmp, &dex, &mut obs_a).unwrap();
            let mut bel_a = Belief::new(&dex, &empty_pool, &obs_a);
            bel_a.set_prior(prior_lead_raikou.clone());
            bel_a.sync(&dex, &obs_a);
            let mut bel_b = Belief::new(&dex, &empty_pool, &obs_a);
            bel_b.set_prior(prior_lead_egg.clone());
            bel_b.sync(&dex, &obs_a);
            let pos_a = lp_a.position(&dex, &mut bel_a, &obs_a, &mut SplitMix64::new(9)).unwrap();
            let mut m_acts = pos_a.model().clone();
            let acts = m_acts.legal_choices(&dex, 0);
            let sa = SteppedCfPreview::try_new_with_calib(
                pos_a.model(), &dex, &bel_a, &obs_a, 0, &acts, None, 0.4, None, &mut SplitMix64::new(7),
            ).unwrap();
            let sb = SteppedCfPreview::try_new_with_calib(
                pos_a.model(), &dex, &bel_b, &obs_a, 0, &acts, None, 0.4, None, &mut SplitMix64::new(7),
            ).unwrap();
            assert!(
                (sa.nash_value(0) - sb.nash_value(0)).abs() > 1e-4 || pick_r1 != pick_e,
                "{ruleset:?}: SteppedCfPreview did not respond to opposite BeliefPrior.lead"
            );
        }

        // B. In-pool `PickPrior` through `ProtocolAgent` under `castle-free`:
        //    keeps `SteppedCfPreview` active and shifts policy across opposite PickPriors.
        let make_pick_prior = |fav: [&str; 3]| -> Arc<PickPrior> {
            let text = serde_json::json!({
                "schema": "nc2000-pick-prior-v1",
                "smoothing": 0.001,
                "backoff_strength": 1.0,
                "source": {},
                "rows": [{
                    "team": "tb_castle",
                    "enemy_preview": [],
                    "side": 1,
                    "choices": [{ "species": fav, "count": 500 }]
                }]
            })
            .to_string();
            Arc::new(PickPrior::from_json(&text).unwrap())
        };
        let pp_a = make_pick_prior(["raikou", "suicune", "snorlax"]);
        let pp_b = make_pick_prior(["tyranitar", "exeggutor", "umbreon"]);
        let run_proto_pp = |pp: Arc<PickPrior>| {
            let mut b = Battle::from_fixture_with_ruleset(
                &dex, "1,2,3,4", &t_a, &t_b, Ruleset::castle_free(),
            ).unwrap();
            let mut ch = PlayerChannel::new(0);
            let frame = ch.frame(&mut b, &dex).unwrap();
            let req_json = serde_json::to_string(&frame.request).unwrap();
            let mut agent = ProtocolAgent::new_with_ruleset(
                &dex, 0, in_pool.clone(), RmConfig::default(), 777, Ruleset::castle_free(),
            );
            agent.set_own_team(t_a.clone());
            agent.set_pick_prior(pp);
            for line in &frame.lines {
                agent.push_line(&dex, line);
            }
            assert!(agent.on_request(&dex, &req_json).unwrap());
            agent.step(&dex, 256).unwrap();
            let pol = agent.preview_execution_policy(&dex).unwrap();
            assert!(
                pol.source().starts_with("cf-preview-"),
                "PickPrior under castle-free must stay on SteppedCfPreview, got {}",
                pol.source()
            );
            agent.best(&dex).unwrap()
        };
        let pick_pp_a = run_proto_pp(pp_a);
        let pick_pp_b = run_proto_pp(pp_b);
        assert_ne!(
            pick_pp_a, pick_pp_b,
            "Castle ProtocolAgent with opposite PickPriors must shift Team Preview choice"
        );
    }
}
