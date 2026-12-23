//! Slice-invariant unified Bayesian Root Double-Oracle (`Stage C2`: native `64 B` `IS-DUCT`).
//!
//! Ported from `nc2000-bot::root_do` (`policy-v8`):
//! - Single-side forced switches (`all worlds have <= 1 opp reply`) use deterministic
//!   2-checkpoint `LegacyAdaptiveBudget` early stopping + `EndgameRootStats`.
//! - Contested 2-player roots run Phase 1a -> Phase 1b (Opp-BR) -> Phase 2 (Own-BR +
//!   Pure-Nash `1×1` Certificate Gate at ~1/3 cap) -> Phase 3a + Double-Oracle loop
//!   (`2×2 .. |A|×|B|`) solved via exact `bayesian_lp::solve_bayesian_game`, finishing
//!   with a 32-sample Bootstrap LCB mixing / pure-switch gate.
//! - Calling `SteppedRootDo::step(&mut oracle, slice)` with ANY positive slice sequence
//!   (`1`, `512`, `7_777`, `u32::MAX`) produces the 0-ULP bit-identical tree, stopping
//!   iteration, mixed strategy, and sampled choice.

use gen2_castle_engine::Action;
use serde::{Deserialize, Serialize};

use crate::bayesian_lp::{solve_bayesian_game, WorldPayoff};
use crate::endgame_root::EndgameRegime;
use crate::nash::MAX_MAT;

/// Per-shard world assignment for wave-synchronous parallel `SteppedRootDo` (native & WASM).
/// Keeps every world with `w_k <= 1.25 / W` unsplit as one full-depth single tree, splitting
/// only dominant worlds (or when `K < W`) so all `W` cores stay load-balanced.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldShardPlan {
    pub shard_idx: usize,
    /// Global world indices (`0..K`) owned by this shard.
    pub worlds: Vec<usize>,
    /// Normalized cumulative distribution over `worlds`.
    pub local_cdf: Vec<f64>,
    /// Total root probability mass assigned to this shard (`sum_s weight == 1.0`).
    pub weight: f64,
}

/// Partition `K` worlds with weights `world_weights` into `W` balanced shards.
pub fn build_world_shards(world_weights: &[f64], n_workers: usize) -> Vec<WorldShardPlan> {
    let k_cnt = world_weights.len().max(1);
    let w_cnt = n_workers.clamp(1, 32);
    let mut norm_w = Vec::with_capacity(k_cnt);
    let mut sum_w = 0.0f64;
    for k in 0..k_cnt {
        let wk = world_weights.get(k).copied().unwrap_or(1.0).max(0.0);
        norm_w.push(wk);
        sum_w += wk;
    }
    if sum_w > 0.0 {
        for wk in &mut norm_w {
            *wk /= sum_w;
        }
    } else {
        norm_w.fill(1.0 / (k_cnt as f64));
    }

    if w_cnt == 1 {
        let mut cdf = Vec::with_capacity(k_cnt);
        let mut acc = 0.0;
        for &wk in &norm_w {
            acc += wk;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        return vec![WorldShardPlan {
            shard_idx: 0,
            worlds: (0..k_cnt).collect(),
            local_cdf: cdf,
            weight: 1.0,
        }];
    }

    // Split any dominant world `w_k > 1.25 / W`, keeping all non-dominant worlds 100% unsplit.
    let mut pieces: Vec<(usize, f64)> = Vec::with_capacity(k_cnt + w_cnt);
    for (k, &wk) in norm_w.iter().enumerate() {
        if wk <= 0.0 {
            continue;
        }
        let splits = if wk * (w_cnt as f64) > 1.25 {
            (wk * (w_cnt as f64)).ceil() as usize
        } else {
            1
        };
        let sub_w = wk / (splits as f64);
        for _ in 0..splits {
            pieces.push((k, sub_w));
        }
    }
    if pieces.is_empty() {
        pieces.push((0, 1.0));
    }
    // If `K < W`, split the heaviest piece iteratively so every core receives work.
    while pieces.len() < w_cnt {
        let mut best_i = 0usize;
        let mut best_w = pieces[0].1;
        for (i, &(_, pw)) in pieces.iter().enumerate().skip(1) {
            if pw > best_w {
                best_w = pw;
                best_i = i;
            }
        }
        let (k, pw) = pieces[best_i];
        pieces[best_i].1 = pw * 0.5;
        pieces.push((k, pw * 0.5));
    }

    // LPT greedy bin-packing onto `w_cnt` shards.
    pieces.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut shard_lists: Vec<Vec<(usize, f64)>> = vec![Vec::new(); w_cnt];
    let mut shard_sums: Vec<f64> = vec![0.0; w_cnt];
    for (k, pw) in pieces {
        let mut best_s = 0usize;
        let mut best_sum = shard_sums[0];
        for s in 1..w_cnt {
            if shard_sums[s] < best_sum {
                best_sum = shard_sums[s];
                best_s = s;
            }
        }
        // Merge duplicate `k` within the same shard if it ever occurs.
        if let Some(existing) = shard_lists[best_s].iter_mut().find(|e| e.0 == k) {
            existing.1 += pw;
        } else {
            shard_lists[best_s].push((k, pw));
        }
        shard_sums[best_s] += pw;
    }

    let mut plans = Vec::with_capacity(w_cnt);
    for (s, mut list) in shard_lists.into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        list.sort_by_key(|&(k, _)| k);
        let sw: f64 = list.iter().map(|&(_, w)| w).sum();
        let inv = if sw > 0.0 { 1.0 / sw } else { 1.0 / (list.len() as f64) };
        let mut worlds = Vec::with_capacity(list.len());
        let mut cdf = Vec::with_capacity(list.len());
        let mut acc = 0.0;
        for (k, pw) in list {
            worlds.push(k);
            acc += pw * inv;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        plans.push(WorldShardPlan {
            shard_idx: plans.len(),
            worlds,
            local_cdf: cdf,
            weight: sw,
        });
        let _ = s;
    }
    plans
}

/// Exact deterministic largest-remainder apportionment of `total_n` simulations across `shards`.
pub fn apportion_wave_iters(total_n: u32, shards: &[WorldShardPlan]) -> Vec<u32> {
    let m = shards.len();
    if m == 0 || total_n == 0 {
        return vec![0; m];
    }
    let tot_f = f64::from(total_n);
    let mut counts = vec![0u32; m];
    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(m);
    let mut assigned = 0u32;
    for (i, sh) in shards.iter().enumerate() {
        let exact = tot_f * sh.weight;
        let fl = exact.floor() as u32;
        counts[i] = fl;
        assigned += fl;
        fracs.push((i, exact - f64::from(fl)));
    }
    let rem = total_n.saturating_sub(assigned) as usize;
    if rem > 0 {
        fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(idx, _) in fracs.iter().take(rem) {
            counts[idx] += 1;
        }
    }
    counts
}

/// Phase-specific wave command emitted by `SteppedRootDo::next_wave_cmd` for parallel execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RootDoWaveCmd {
    Standard {
        n_sims: u32,
    },
    OppBr {
        n_sims: u32,
        phase_seq: u32,
        pos_entries: Vec<(usize, f64)>,
        init_n_op: Vec<Vec<u32>>,
        init_w_op: Vec<Vec<f64>>,
        init_n_pair: Vec<Vec<Vec<u32>>>,
        init_w_pair: Vec<Vec<Vec<f64>>>,
        init_n_tot: Vec<u32>,
    },
    Polish {
        n_sims: u32,
        phase_seq: u32,
        active_a: Vec<usize>,
        active_b: Vec<Vec<usize>>,
        init_cell_n: Vec<Vec<u32>>,
    },
    OwnBr {
        n_sims: u32,
        phase_seq: u32,
        elig_idxs: Vec<usize>,
        active_b: Vec<Vec<usize>>,
        opp_marginals: Vec<Vec<f64>>,
        o_n_base: Vec<u32>,
        o_w_base: Vec<f64>,
        done_base: u32,
    },
}

impl RootDoWaveCmd {
    #[inline]
    pub fn total_sims(&self) -> u32 {
        match *self {
            Self::Standard { n_sims }
            | Self::OppBr { n_sims, .. }
            | Self::Polish { n_sims, .. }
            | Self::OwnBr { n_sims, .. } => n_sims,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OppBrWorldDelta {
    pub world_k: usize,
    pub d_n_op: Vec<u32>,
    pub d_w_op: Vec<f64>,
    pub d_n_pair: Vec<Vec<u32>>,
    pub d_w_pair: Vec<Vec<f64>>,
    pub d_n_tot: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolishWorldDelta {
    pub world_k: usize,
    pub d_cell_n: Vec<u32>,
    pub d_cell_w: Vec<f64>,
}

/// Aggregated wave delta consumed by `SteppedRootDo::ingest_wave_delta`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RootDoWaveDelta {
    Standard {
        iters_done: u32,
    },
    OppBr {
        iters_done: u32,
        worlds: Vec<OppBrWorldDelta>,
    },
    Polish {
        iters_done: u32,
        worlds: Vec<PolishWorldDelta>,
    },
    OwnBr {
        iters_done: u32,
        d_o_n: Vec<u32>,
        d_o_w: Vec<f64>,
    },
}

/// Configuration for `SteppedRootDo`.
#[derive(Clone, Copy, Debug)]
pub struct RootDoConfig {
    pub phase1a: u32,
    pub oracle_iters: u32,
    pub phase2: u32,
    pub polish_unit: u32,
    pub total_cap: u32,
    pub adaptive_interval: u32,
    pub pure_gate_margin: f64,
    pub pure_gate_z: f64,
    pub expand_margin: f64,
    pub expand_z: f64,
    /// Minimum minimax advantage (`g_star - best_pure_g`) required to mix (`0.03`).
    pub mix_margin: f64,
    /// Minimum pure-guarantee advantage required to replace Phase 1a leader `a1` (`0.01`).
    pub pure_switch_margin: f64,
}

impl RootDoConfig {
    /// Scaled budgets for a given total cap (`243_000` -> `40.5k` P1a, `13.5k` per BR oracle,
    /// `27k` Round-1 Own-BR, `9k` polish per new cell-unit; certifies pure-Nash `1×1` boards in
    /// `81k` and expands dynamically up to the full `|A|×|B|` game until convergence or `cap`).
    pub fn for_budget(cap: u32) -> Self {
        let cap_eff = cap.max(1);
        let scale = (f64::from(cap_eff) / 243_000.0).min(8.0);
        let q = |base: f64, lo: u32| ((base * scale).round() as u32).max(lo).min(cap_eff);
        Self {
            phase1a: q(40_500.0, 512),
            oracle_iters: q(13_500.0, 256),
            phase2: q(27_000.0, 512),
            polish_unit: q(9_000.0, 256),
            total_cap: cap_eff,
            adaptive_interval: q(13_500.0, 1_024),
            pure_gate_margin: 0.01,
            pure_gate_z: 1.28,
            expand_margin: 0.01,
            expand_z: 1.28,
            mix_margin: 0.03,
            pure_switch_margin: 0.01,
        }
    }
}

/// Output of `SteppedRootDo`.
#[derive(Clone, Debug)]
pub struct RootDoResult {
    pub chosen_idx: usize,
    pub chosen_action: Action,
    pub policy: [f64; MAX_MAT],
    pub total_iters: u32,
    pub phase_reached: u8,
    pub is_mix: bool,
    pub eq_val: f64,
    pub pure1_val: f64,
    pub pure2_val: f64,
    pub support_a: usize,
    pub max_support_b: usize,
    pub policy_support: usize,
    pub do_rounds: u8,
    pub converged: bool,
}

/// Decoupled oracle interface implemented by `IS-DUCT` single-tree runner (and unit tests).
pub(crate) trait RootDoOracle {
    fn actions(&self) -> &[Action];
    fn iterations(&self) -> u32;
    fn decision_seed(&self) -> u64;
    fn root_visits(&self) -> &[u32];
    fn root_rewards(&self) -> &[f64];
    fn root_world_replies(&self) -> &[usize];
    fn root_world_weights(&self) -> &[f64];
    fn root_world_fallback_reply(&self, world_k: usize, own_idx: usize) -> usize;
    fn step_standard(&mut self, n: u32) -> u32;
    fn step_do_probe(
        &mut self,
        pick: &mut dyn FnMut(usize, usize) -> (usize, Option<usize>),
    ) -> (usize, usize, f64);
    fn endgame_best(&self) -> Option<(usize, EndgameRegime)>;
    fn sole_candidate(&self) -> Option<usize>;
}

/// Deterministic SplitMix64 PRNG matching `nc2000-bot::rng::SplitMix64` for bootstrap & mixing.
#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Default)]
struct LegacyAdaptiveBudget {
    previous: Option<(u32, usize)>,
    stopped: bool,
}

impl LegacyAdaptiveBudget {
    fn step(
        &mut self,
        oracle: &mut impl RootDoOracle,
        n: u32,
        cap: u32,
        interval: u32,
    ) -> u32 {
        let interval = interval.max(256);
        let mut done = oracle.iterations();
        if done == 0 && oracle.actions().len() <= 1 {
            self.stopped = true;
            return done;
        }
        let target = done.saturating_add(n).min(cap);
        while !self.stopped && done < target {
            let next = target.min(done + interval - (done % interval));
            done = oracle.step_standard(next - done);
            if done < cap && done % interval == 0 {
                let cand = oracle.sole_candidate();
                self.record(done, cand, interval);
            }
        }
        done
    }

    fn record(&mut self, done: u32, candidate: Option<usize>, interval: u32) {
        self.stopped =
            candidate.is_some_and(|idx| self.previous == Some((done.saturating_sub(interval), idx)));
        self.previous = candidate.map(|idx| (done, idx));
    }
}

struct OppBrState {
    pos_entries: Vec<(usize, f64)>,
    n_worlds: usize,
    n_op: Vec<Vec<u32>>,
    w_op: Vec<Vec<f64>>,
    n_pair: Vec<Vec<Vec<u32>>>,
    w_pair: Vec<Vec<Vec<f64>>>,
    n_tot: Vec<u32>,
    done: u32,
    target: u32,
}

impl OppBrState {
    fn new(own_acts: &[usize], probs: &[f64], world_replies: &[usize], target: u32) -> Self {
        let mut pos_entries: Vec<(usize, f64)> = own_acts
            .iter()
            .copied()
            .zip(probs.iter().copied())
            .filter(|&(_, p)| p > 1e-4)
            .collect();
        if pos_entries.is_empty() {
            pos_entries.push((own_acts[0], 1.0));
        } else {
            let s: f64 = pos_entries.iter().map(|&(_, p)| p).sum();
            for (_, p) in &mut pos_entries {
                *p /= s;
            }
        }
        let k_pos = pos_entries.len();
        let n_worlds = world_replies.len();
        Self {
            pos_entries,
            n_worlds,
            n_op: world_replies.iter().map(|&m| vec![0u32; m]).collect(),
            w_op: world_replies.iter().map(|&m| vec![0.0f64; m]).collect(),
            n_pair: world_replies
                .iter()
                .map(|&m| vec![vec![0u32; k_pos]; m])
                .collect(),
            w_pair: world_replies
                .iter()
                .map(|&m| vec![vec![0.0f64; k_pos]; m])
                .collect(),
            n_tot: vec![0u32; n_worlds],
            done: 0,
            target,
        }
    }

    fn step_one(&mut self, oracle: &mut impl RootDoOracle) {
        let k_pos = self.pos_entries.len();
        let n_worlds = self.n_worlds;
        let mut chosen_pos = 0usize;
        let pos_entries = &self.pos_entries;
        let n_op = &self.n_op;
        let w_op = &self.w_op;
        let n_pair = &self.n_pair;
        let n_tot = &self.n_tot;
        let (k_idx, rep_j, r_mine) = oracle.step_do_probe(&mut |k, n_opp_k| {
            if k >= n_worlds || n_opp_k == 0 {
                chosen_pos = 0;
                return (pos_entries[0].0, None);
            }
            let m = n_opp_k.min(n_op[k].len());
            if m == 0 {
                chosen_pos = 0;
                return (pos_entries[0].0, None);
            }
            let nt = n_tot[k];
            let pick_j = if m == 1 {
                0
            } else if (nt as usize) < m * k_pos.min(2) {
                (nt as usize) % m
            } else {
                let ln_t = f64::from(nt).ln();
                let mut best_j = 0usize;
                let mut best_lcb = f64::INFINITY;
                for j in 0..m {
                    let nj = f64::from(n_op[k][j].max(1));
                    let lcb = (w_op[k][j] / nj) - 0.4 * (ln_t / nj).sqrt();
                    if lcb < best_lcb {
                        best_lcb = lcb;
                        best_j = j;
                    }
                }
                best_j
            };
            let pi = if k_pos == 1 {
                0
            } else {
                let next_n = f64::from(n_op[k][pick_j] + 1);
                let mut best_p = 0usize;
                let mut best_def = f64::NEG_INFINITY;
                for (idx, &(_, p)) in pos_entries.iter().enumerate() {
                    let def = p * next_n - f64::from(n_pair[k][pick_j][idx]);
                    if def > best_def {
                        best_def = def;
                        best_p = idx;
                    }
                }
                best_p
            };
            chosen_pos = pi;
            (pos_entries[pi].0, Some(pick_j))
        });
        if k_idx < n_worlds && rep_j < self.n_op[k_idx].len() {
            self.n_op[k_idx][rep_j] += 1;
            self.w_op[k_idx][rep_j] += r_mine;
            self.n_pair[k_idx][rep_j][chosen_pos] += 1;
            self.w_pair[k_idx][rep_j][chosen_pos] += r_mine;
            self.n_tot[k_idx] += 1;
        }
        self.done += 1;
    }

    fn finish(self, oracle: &impl RootDoOracle) -> (Vec<Vec<u32>>, Vec<Vec<f64>>, Vec<usize>) {
        let k_pos = self.pos_entries.len();
        let mut means_op: Vec<Vec<f64>> = self.n_op.iter().map(|v| vec![0.5; v.len()]).collect();
        let mut best_rep: Vec<usize> = vec![0; self.n_worlds];
        for k in 0..self.n_worlds {
            let m = self.n_op[k].len();
            if m <= 1 {
                if m == 1 && self.n_op[k][0] > 0 {
                    means_op[k][0] = self.w_op[k][0] / f64::from(self.n_op[k][0]);
                }
                best_rep[k] = 0;
                continue;
            }
            let mut best_j = 0usize;
            let mut best_mean = f64::INFINITY;
            let mut any = false;
            for j in 0..m {
                if self.n_op[k][j] > 0 {
                    any = true;
                    let mean = if k_pos == 1 {
                        self.w_op[k][j] / f64::from(self.n_op[k][j])
                    } else {
                        let mut w_sum = 0.0;
                        let mut p_sum = 0.0;
                        for (idx, &(_, p)) in self.pos_entries.iter().enumerate() {
                            let np = self.n_pair[k][j][idx];
                            if np > 0 {
                                w_sum += p * (self.w_pair[k][j][idx] / f64::from(np));
                                p_sum += p;
                            }
                        }
                        if p_sum > 0.0 {
                            w_sum / p_sum
                        } else {
                            self.w_op[k][j] / f64::from(self.n_op[k][j])
                        }
                    };
                    means_op[k][j] = mean;
                    if mean < best_mean {
                        best_mean = mean;
                        best_j = j;
                    }
                }
            }
            best_rep[k] = if any {
                best_j
            } else {
                oracle.root_world_fallback_reply(k, self.pos_entries[0].0)
            };
        }
        (self.n_op, means_op, best_rep)
    }
}

struct OwnBrState {
    elig_idxs: Vec<usize>,
    active_b: Vec<Vec<usize>>,
    opp_marginals: Vec<Vec<f64>>,
    o_n: Vec<u32>,
    o_w: Vec<f64>,
    n_rep: Vec<Vec<Vec<u32>>>,
    n_rep_tot: Vec<Vec<u32>>,
    done: u32,
    target: u32,
}

impl OwnBrState {
    fn new(
        elig_idxs: &[usize],
        active_b: &[Vec<usize>],
        opp_marginals: &[Vec<f64>],
        target: u32,
    ) -> Self {
        let k_el = elig_idxs.len();
        let n_worlds = active_b.len();
        Self {
            elig_idxs: elig_idxs.to_vec(),
            active_b: active_b.to_vec(),
            opp_marginals: opp_marginals.to_vec(),
            o_n: vec![0u32; k_el],
            o_w: vec![0.0f64; k_el],
            n_rep: (0..k_el)
                .map(|_| {
                    active_b
                        .iter()
                        .map(|cols| vec![0u32; cols.len().max(1)])
                        .collect()
                })
                .collect(),
            n_rep_tot: vec![vec![0u32; n_worlds]; k_el],
            done: 0,
            target,
        }
    }

    fn step_one(&mut self, oracle: &mut impl RootDoOracle) {
        let k_el = self.elig_idxs.len();
        let n_worlds = self.active_b.len();
        let it = self.done;
        let pick_k = if (it as usize) < k_el {
            it as usize
        } else {
            let ln_t = f64::from(it).ln();
            let mut best_k = 0usize;
            let mut best_u = f64::NEG_INFINITY;
            for kk in 0..k_el {
                let nk = f64::from(self.o_n[kk].max(1));
                let u = (self.o_w[kk] / nk) + 0.4 * (ln_t / nk).sqrt();
                if u > best_u {
                    best_u = u;
                    best_k = kk;
                }
            }
            best_k
        };
        let own_idx = self.elig_idxs[pick_k];
        let mut chosen_col_pos = 0usize;
        let active_b = &self.active_b;
        let opp_marginals = &self.opp_marginals;
        let n_rep = &self.n_rep;
        let n_rep_tot = &self.n_rep_tot;
        let (k_idx, _, r_mine) = oracle.step_do_probe(&mut |k, n_opp_k| {
            if k >= n_worlds || n_opp_k == 0 || active_b[k].is_empty() {
                chosen_col_pos = 0;
                return (own_idx, None);
            }
            let cols = &active_b[k];
            let marg = &opp_marginals[k];
            let col_pos = if cols.len() == 1 {
                0
            } else {
                let next_n = f64::from(n_rep_tot[pick_k][k] + 1);
                let mut best_c = 0usize;
                let mut best_def = f64::NEG_INFINITY;
                for (c_idx, &p) in marg.iter().enumerate() {
                    if p <= 1e-6 {
                        continue;
                    }
                    let def = p * next_n - f64::from(n_rep[pick_k][k][c_idx]);
                    if def > best_def {
                        best_def = def;
                        best_c = c_idx;
                    }
                }
                best_c
            };
            chosen_col_pos = col_pos;
            let rep = cols[col_pos];
            let rep_opt = (rep < n_opp_k).then_some(rep);
            (own_idx, rep_opt)
        });
        self.o_n[pick_k] += 1;
        self.o_w[pick_k] += r_mine;
        if k_idx < n_worlds && chosen_col_pos < self.n_rep[pick_k][k_idx].len() {
            self.n_rep[pick_k][k_idx][chosen_col_pos] += 1;
            self.n_rep_tot[pick_k][k_idx] += 1;
        }
        self.done += 1;
    }

    fn finish(self) -> (Vec<u32>, Vec<f64>) {
        let o_m: Vec<f64> = (0..self.o_n.len())
            .map(|kk| {
                if self.o_n[kk] > 0 {
                    self.o_w[kk] / f64::from(self.o_n[kk])
                } else {
                    0.5
                }
            })
            .collect();
        (self.o_n, o_m)
    }
}

struct ActiveWorldMat {
    world_idx: usize,
    weight: f64,
    cols: usize,
    means: Vec<f64>,
    counts: Vec<u32>,
}

struct RootDoCtx {
    elig_idxs: Vec<usize>,
    a1: usize,
    act1: Action,
    n_worlds: usize,
    world_replies: Vec<usize>,
    world_weights: Vec<f64>,
    active_a: Vec<usize>,
    active_b: Vec<Vec<usize>>,
    pure_opp_br_done: u64,
    v1_p2: f64,
    v2_p2: f64,
    cell_n: Vec<Vec<u32>>,
    cell_w: Vec<Vec<f64>>,
    last_active_mats: Vec<ActiveWorldMat>,
    last_active_a: Vec<usize>,
    last_x: Vec<f64>,
    full_opp_marg: Vec<Vec<f64>>,
    do_rounds: u8,
    converged: bool,
}

enum RootDoPhase {
    Init,
    LegacyAdaptive,
    Phase1a {
        check_at: u32,
        checked: bool,
    },
    Phase1b(OppBrState),
    Phase2(OwnBrState),
    Phase3a(OppBrState),
    LoopPolish {
        done: u32,
        target: u32,
    },
    LoopOppBr {
        state: OppBrState,
        pure_x_action: Option<usize>,
        k_pos: u32,
    },
    LoopOwnBr(OwnBrState),
    Done,
}

/// Slice-invariant Bayesian Root Double-Oracle controller.
pub(crate) struct SteppedRootDo {
    cfg: RootDoConfig,
    legacy: LegacyAdaptiveBudget,
    ctx: Option<RootDoCtx>,
    phase: RootDoPhase,
    phase_seq: u32,
    result: Option<RootDoResult>,
}

impl SteppedRootDo {
    pub(crate) fn new(cfg: RootDoConfig) -> Self {
        Self {
            cfg,
            legacy: LegacyAdaptiveBudget::default(),
            ctx: None,
            phase: RootDoPhase::Init,
            phase_seq: 0,
            result: None,
        }
    }

    #[inline]
    pub(crate) fn is_done(&self) -> bool {
        matches!(self.phase, RootDoPhase::Done)
    }

    #[inline]
    pub(crate) fn result(&self) -> Option<&RootDoResult> {
        self.result.as_ref()
    }

    fn pure_policy(idx: usize) -> [f64; MAX_MAT] {
        let mut pol = [0.0f64; MAX_MAT];
        if idx < MAX_MAT {
            pol[idx] = 1.0;
        }
        pol
    }

    fn ensure_init(&mut self, oracle: &impl RootDoOracle) {
        if !matches!(self.phase, RootDoPhase::Init) {
            return;
        }
        let m = oracle.actions().len();
        if m <= 1 {
            let act = oracle.actions().first().copied().unwrap_or(Action::FIGHT);
            self.result = Some(RootDoResult {
                chosen_idx: 0,
                chosen_action: act,
                policy: Self::pure_policy(0),
                total_iters: oracle.iterations(),
                phase_reached: 1,
                is_mix: false,
                eq_val: 0.5,
                pure1_val: 0.5,
                pure2_val: 0.5,
                support_a: 1,
                max_support_b: 1,
                policy_support: 1,
                do_rounds: 0,
                converged: true,
            });
            self.phase = RootDoPhase::Done;
            return;
        }
        if oracle.iterations() > 0 {
            self.phase = RootDoPhase::LegacyAdaptive;
        } else {
            let single_side = oracle.root_world_replies().is_empty()
                || oracle.root_world_replies().iter().all(|&r| r <= 1);
            if single_side {
                self.phase = RootDoPhase::LegacyAdaptive;
            } else {
                let check_at = self.cfg.phase1a.min(self.cfg.adaptive_interval).max(256);
                self.phase = RootDoPhase::Phase1a {
                    check_at,
                    checked: false,
                };
            }
        }
    }

    fn finish_legacy_adaptive(&mut self, oracle: &impl RootDoOracle) {
        let done = oracle.iterations();
        let visits = oracle.root_visits();
        let rewards = oracle.root_rewards();
        let chosen_idx = oracle.endgame_best().map(|(i, _)| i).unwrap_or_else(|| {
            (0..oracle.actions().len())
                .max_by(|&a, &b| crate::endgame_root::cmp_visits_then_mean(visits, rewards, a, b))
                .unwrap_or(0)
        });
        let act = oracle.actions()[chosen_idx];
        let mean = if visits.get(chosen_idx).copied().unwrap_or(0) > 0 {
            rewards[chosen_idx] / f64::from(visits[chosen_idx])
        } else {
            0.5
        };
        self.result = Some(RootDoResult {
            chosen_idx,
            chosen_action: act,
            policy: Self::pure_policy(chosen_idx),
            total_iters: done,
            phase_reached: 1,
            is_mix: false,
            eq_val: mean,
            pure1_val: mean,
            pure2_val: mean,
            support_a: 1,
            max_support_b: 1,
            policy_support: 1,
            do_rounds: 0,
            converged: true,
        });
        self.phase = RootDoPhase::Done;
    }

    /// Emit the next parallel wave command (`None` once `Done`).
    /// - `coupled_wave_cap`: max sims per wave for `Standard` / `OwnBr` (worlds couple through `<= 6` own-action stats).
    /// - `uncoupled_wave_cap`: max sims per wave for `OppBr` / `Polish` (100% independent per world; `u32::MAX` on native!).
    pub(crate) fn next_wave_cmd(
        &mut self,
        oracle: &impl RootDoOracle,
        coupled_wave_cap: u32,
        uncoupled_wave_cap: u32,
    ) -> Option<RootDoWaveCmd> {
        self.ensure_init(oracle);
        let c_cap = coupled_wave_cap.max(1);
        let u_cap = uncoupled_wave_cap.max(1);
        loop {
            let cur = oracle.iterations();
            match &mut self.phase {
                RootDoPhase::Done | RootDoPhase::Init => return None,
                RootDoPhase::LegacyAdaptive => {
                    let interval = self.cfg.adaptive_interval.max(256);
                    let raw_cap = self.cfg.phase1a.saturating_add(self.cfg.phase2);
                    let leg_cap = ((raw_cap / interval).max(2).saturating_mul(interval))
                        .min(self.cfg.total_cap);
                    if self.legacy.stopped || cur >= leg_cap {
                        self.finish_legacy_adaptive(oracle);
                        return None;
                    }
                    let next_ckpt = leg_cap.min(cur + interval - (cur % interval));
                    let n_sims = (next_ckpt - cur).min(c_cap);
                    return Some(RootDoWaveCmd::Standard { n_sims });
                }
                RootDoPhase::Phase1a { check_at, checked } => {
                    let p1a_end = self.cfg.phase1a.min(self.cfg.total_cap);
                    let next_stop = if !*checked {
                        p1a_end.min(*check_at)
                    } else {
                        p1a_end
                    };
                    if cur < next_stop {
                        let n_sims = (next_stop - cur).min(c_cap);
                        return Some(RootDoWaveCmd::Standard { n_sims });
                    }
                    if !*checked && cur >= *check_at {
                        *checked = true;
                        let interval = self.cfg.adaptive_interval.max(256);
                        if cur % interval == 0 {
                            self.legacy.record(cur, oracle.sole_candidate(), interval);
                        }
                    }
                    if cur >= p1a_end {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.start_phase1b(oracle);
                        continue;
                    }
                }
                RootDoPhase::Phase1b(state) => {
                    if state.done >= state.target {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.finish_phase1b(oracle);
                        continue;
                    }
                    let n_sims = (state.target - state.done).min(u_cap);
                    return Some(RootDoWaveCmd::OppBr {
                        n_sims,
                        phase_seq: self.phase_seq,
                        pos_entries: state.pos_entries.clone(),
                        init_n_op: state.n_op.clone(),
                        init_w_op: state.w_op.clone(),
                        init_n_pair: state.n_pair.clone(),
                        init_w_pair: state.w_pair.clone(),
                        init_n_tot: state.n_tot.clone(),
                    });
                }
                RootDoPhase::Phase2(state) => {
                    if state.done >= state.target {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.finish_phase2(oracle);
                        continue;
                    }
                    let n_sims = (state.target - state.done).min(c_cap);
                    return Some(RootDoWaveCmd::OwnBr {
                        n_sims,
                        phase_seq: self.phase_seq,
                        elig_idxs: state.elig_idxs.clone(),
                        active_b: state.active_b.clone(),
                        opp_marginals: state.opp_marginals.clone(),
                        o_n_base: state.o_n.clone(),
                        o_w_base: state.o_w.clone(),
                        done_base: state.done,
                    });
                }
                RootDoPhase::Phase3a(state) => {
                    if state.done >= state.target {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.finish_phase3a(oracle);
                        continue;
                    }
                    let n_sims = (state.target - state.done).min(u_cap);
                    return Some(RootDoWaveCmd::OppBr {
                        n_sims,
                        phase_seq: self.phase_seq,
                        pos_entries: state.pos_entries.clone(),
                        init_n_op: state.n_op.clone(),
                        init_w_op: state.w_op.clone(),
                        init_n_pair: state.n_pair.clone(),
                        init_w_pair: state.w_pair.clone(),
                        init_n_tot: state.n_tot.clone(),
                    });
                }
                RootDoPhase::LoopPolish { done, target } => {
                    if *done >= *target {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.finish_polish_and_solve(oracle);
                        continue;
                    }
                    let ctx = self.ctx.as_ref().unwrap();
                    let n_sims = (*target - *done).min(u_cap);
                    return Some(RootDoWaveCmd::Polish {
                        n_sims,
                        phase_seq: self.phase_seq,
                        active_a: ctx.active_a.clone(),
                        active_b: ctx.active_b.clone(),
                        init_cell_n: ctx.cell_n.clone(),
                    });
                }
                RootDoPhase::LoopOppBr { state, .. } => {
                    if state.done >= state.target {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.finish_loop_opp_br(oracle);
                        continue;
                    }
                    let n_sims = (state.target - state.done).min(u_cap);
                    return Some(RootDoWaveCmd::OppBr {
                        n_sims,
                        phase_seq: self.phase_seq,
                        pos_entries: state.pos_entries.clone(),
                        init_n_op: state.n_op.clone(),
                        init_w_op: state.w_op.clone(),
                        init_n_pair: state.n_pair.clone(),
                        init_w_pair: state.w_pair.clone(),
                        init_n_tot: state.n_tot.clone(),
                    });
                }
                RootDoPhase::LoopOwnBr(state) => {
                    if state.done >= state.target {
                        self.phase_seq = self.phase_seq.wrapping_add(1);
                        self.finish_loop_own_br(oracle);
                        continue;
                    }
                    let n_sims = (state.target - state.done).min(c_cap);
                    return Some(RootDoWaveCmd::OwnBr {
                        n_sims,
                        phase_seq: self.phase_seq,
                        elig_idxs: state.elig_idxs.clone(),
                        active_b: state.active_b.clone(),
                        opp_marginals: state.opp_marginals.clone(),
                        o_n_base: state.o_n.clone(),
                        o_w_base: state.o_w.clone(),
                        done_base: state.done,
                    });
                }
            }
        }
    }

    /// Ingest an aggregated wave delta (after caller has updated `oracle` with `Standard`/iters).
    pub(crate) fn ingest_wave_delta(
        &mut self,
        oracle: &impl RootDoOracle,
        delta: &RootDoWaveDelta,
    ) {
        let cur = oracle.iterations();
        match (&mut self.phase, delta) {
            (RootDoPhase::LegacyAdaptive, RootDoWaveDelta::Standard { .. }) => {
                let interval = self.cfg.adaptive_interval.max(256);
                let raw_cap = self.cfg.phase1a.saturating_add(self.cfg.phase2);
                let leg_cap = ((raw_cap / interval).max(2).saturating_mul(interval))
                    .min(self.cfg.total_cap);
                if cur < leg_cap && cur % interval == 0 {
                    self.legacy.record(cur, oracle.sole_candidate(), interval);
                }
                if self.legacy.stopped || cur >= leg_cap {
                    self.finish_legacy_adaptive(oracle);
                }
            }
            (RootDoPhase::Phase1a { check_at, checked }, RootDoWaveDelta::Standard { .. }) => {
                if !*checked && cur >= *check_at {
                    *checked = true;
                    let interval = self.cfg.adaptive_interval.max(256);
                    if cur % interval == 0 {
                        self.legacy.record(cur, oracle.sole_candidate(), interval);
                    }
                }
                let p1a_end = self.cfg.phase1a.min(self.cfg.total_cap);
                if cur >= p1a_end {
                    self.phase_seq = self.phase_seq.wrapping_add(1);
                    self.start_phase1b(oracle);
                }
            }
            (
                RootDoPhase::Phase1b(state)
                | RootDoPhase::Phase3a(state)
                | RootDoPhase::LoopOppBr { state, .. },
                RootDoWaveDelta::OppBr { iters_done, worlds },
            ) => {
                for wd in worlds {
                    let k = wd.world_k;
                    if k >= state.n_worlds {
                        continue;
                    }
                    let m = state.n_op[k].len().min(wd.d_n_op.len());
                    for j in 0..m {
                        state.n_op[k][j] = state.n_op[k][j].saturating_add(wd.d_n_op[j]);
                        state.w_op[k][j] += wd.d_w_op[j];
                        let kp = state.n_pair[k][j].len().min(wd.d_n_pair[j].len());
                        for p in 0..kp {
                            state.n_pair[k][j][p] =
                                state.n_pair[k][j][p].saturating_add(wd.d_n_pair[j][p]);
                            state.w_pair[k][j][p] += wd.d_w_pair[j][p];
                        }
                    }
                    state.n_tot[k] = state.n_tot[k].saturating_add(wd.d_n_tot);
                }
                state.done = state.done.saturating_add(*iters_done);
                if state.done >= state.target {
                    self.phase_seq = self.phase_seq.wrapping_add(1);
                    match self.phase {
                        RootDoPhase::Phase1b(_) => self.finish_phase1b(oracle),
                        RootDoPhase::Phase3a(_) => self.finish_phase3a(oracle),
                        RootDoPhase::LoopOppBr { .. } => self.finish_loop_opp_br(oracle),
                        _ => {}
                    }
                }
            }
            (
                RootDoPhase::LoopPolish { done, target },
                RootDoWaveDelta::Polish { iters_done, worlds },
            ) => {
                let ctx = self.ctx.as_mut().unwrap();
                for wd in worlds {
                    let k = wd.world_k;
                    if k >= ctx.n_worlds {
                        continue;
                    }
                    let len = ctx.cell_n[k].len().min(wd.d_cell_n.len());
                    for idx in 0..len {
                        ctx.cell_n[k][idx] = ctx.cell_n[k][idx].saturating_add(wd.d_cell_n[idx]);
                        ctx.cell_w[k][idx] += wd.d_cell_w[idx];
                    }
                }
                *done = done.saturating_add(*iters_done);
                if *done >= *target {
                    self.phase_seq = self.phase_seq.wrapping_add(1);
                    self.finish_polish_and_solve(oracle);
                }
            }
            (
                RootDoPhase::Phase2(state) | RootDoPhase::LoopOwnBr(state),
                RootDoWaveDelta::OwnBr {
                    iters_done,
                    d_o_n,
                    d_o_w,
                },
            ) => {
                let len = state.o_n.len().min(d_o_n.len());
                for kk in 0..len {
                    state.o_n[kk] = state.o_n[kk].saturating_add(d_o_n[kk]);
                    state.o_w[kk] += d_o_w[kk];
                }
                state.done = state.done.saturating_add(*iters_done);
                if state.done >= state.target {
                    self.phase_seq = self.phase_seq.wrapping_add(1);
                    match self.phase {
                        RootDoPhase::Phase2(_) => self.finish_phase2(oracle),
                        RootDoPhase::LoopOwnBr(_) => self.finish_loop_own_br(oracle),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Advance up to `n` iterations, stopping early once certified or `cfg.total_cap` reached.
    /// 0-ULP invariant to the caller's choice of slice size `n`.
    pub(crate) fn step(&mut self, oracle: &mut impl RootDoOracle, n: u32) -> u32 {
        self.ensure_init(oracle);

        if matches!(self.phase, RootDoPhase::Done) {
            return oracle.iterations();
        }

        let start_done = oracle.iterations();
        let slice_end = start_done.saturating_add(n).min(self.cfg.total_cap);

        loop {
            let cur = oracle.iterations();
            let rem_slice = slice_end.saturating_sub(cur);
            match &mut self.phase {
                RootDoPhase::Done | RootDoPhase::Init => return oracle.iterations(),
                RootDoPhase::LegacyAdaptive => {
                    let interval = self.cfg.adaptive_interval.max(256);
                    let raw_cap = self.cfg.phase1a.saturating_add(self.cfg.phase2);
                    let leg_cap = ((raw_cap / interval).max(2).saturating_mul(interval))
                        .min(self.cfg.total_cap);
                    let rem_leg = leg_cap.saturating_sub(cur).min(rem_slice);
                    let done = self.legacy.step(
                        oracle,
                        rem_leg,
                        leg_cap,
                        interval,
                    );
                    if self.legacy.stopped || done >= leg_cap {
                        let visits = oracle.root_visits();
                        let rewards = oracle.root_rewards();
                        let chosen_idx = oracle.endgame_best().map(|(i, _)| i).unwrap_or_else(|| {
                            (0..oracle.actions().len())
                                .max_by(|&a, &b| {
                                    crate::endgame_root::cmp_visits_then_mean(
                                        visits, rewards, a, b,
                                    )
                                })
                                .unwrap_or(0)
                        });
                        let act = oracle.actions()[chosen_idx];
                        let mean = if visits.get(chosen_idx).copied().unwrap_or(0) > 0 {
                            rewards[chosen_idx] / f64::from(visits[chosen_idx])
                        } else {
                            0.5
                        };
                        self.result = Some(RootDoResult {
                            chosen_idx,
                            chosen_action: act,
                            policy: Self::pure_policy(chosen_idx),
                            total_iters: done,
                            phase_reached: 1,
                            is_mix: false,
                            eq_val: mean,
                            pure1_val: mean,
                            pure2_val: mean,
                            support_a: 1,
                            max_support_b: 1,
                            policy_support: 1,
                            do_rounds: 0,
                            converged: true,
                        });
                        self.phase = RootDoPhase::Done;
                    }
                    return oracle.iterations();
                }
                RootDoPhase::Phase1a { check_at, checked } => {
                    let p1a_end = self.cfg.phase1a.min(self.cfg.total_cap);
                    let next_stop = if !*checked {
                        p1a_end.min(*check_at)
                    } else {
                        p1a_end
                    };
                    if cur < next_stop {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let step_n = (next_stop - cur).min(rem_slice);
                        oracle.step_standard(step_n);
                        continue;
                    }
                    if !*checked && cur == *check_at {
                        *checked = true;
                        let interval = self.cfg.adaptive_interval.max(256);
                        if cur % interval == 0 {
                            self.legacy.record(cur, oracle.sole_candidate(), interval);
                        }
                    }
                    if cur >= p1a_end {
                        self.start_phase1b(oracle);
                        continue;
                    }
                }
                RootDoPhase::Phase1b(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(oracle);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_phase1b(oracle);
                        continue;
                    }
                    return oracle.iterations();
                }
                RootDoPhase::Phase2(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(oracle);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_phase2(oracle);
                        continue;
                    }
                    return oracle.iterations();
                }
                RootDoPhase::Phase3a(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(oracle);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_phase3a(oracle);
                        continue;
                    }
                    return oracle.iterations();
                }
                RootDoPhase::LoopPolish { done, target } => {
                    if *done < *target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (*target - *done).min(rem_slice);
                        let ctx = self.ctx.as_mut().unwrap();
                        for _ in 0..steps {
                            let mut chosen_own = ctx.active_a[0];
                            let mut chosen_rep = 0usize;
                            let n_worlds = ctx.n_worlds;
                            let active_a = &ctx.active_a;
                            let active_b = &ctx.active_b;
                            let world_replies = &ctx.world_replies;
                            let cell_n = &ctx.cell_n;
                            let (k_idx, _, r_mine) = oracle.step_do_probe(&mut |k, n_opp_k| {
                                if k >= n_worlds || n_opp_k == 0 || active_b[k].is_empty() {
                                    chosen_own = active_a[0];
                                    chosen_rep = 0;
                                    return (active_a[0], None);
                                }
                                let m = world_replies[k];
                                let mut best_own = active_a[0];
                                let mut best_rep = active_b[k][0].min(n_opp_k - 1);
                                let mut best_cnt = u32::MAX;
                                for &own_i in active_a {
                                    for &raw_j in &active_b[k] {
                                        let j = raw_j.min(n_opp_k - 1);
                                        let cnt = cell_n[k][own_i * m + j];
                                        if cnt < best_cnt {
                                            best_cnt = cnt;
                                            best_own = own_i;
                                            best_rep = j;
                                        }
                                    }
                                }
                                chosen_own = best_own;
                                chosen_rep = best_rep;
                                (best_own, Some(best_rep))
                            });
                            if k_idx < n_worlds {
                                let m = ctx.world_replies[k_idx];
                                if chosen_rep < m {
                                    let idx = chosen_own * m + chosen_rep;
                                    ctx.cell_n[k_idx][idx] += 1;
                                    ctx.cell_w[k_idx][idx] += r_mine;
                                }
                            }
                            *done += 1;
                        }
                    }
                    if *done >= *target {
                        self.finish_polish_and_solve(oracle);
                        continue;
                    }
                    return oracle.iterations();
                }
                RootDoPhase::LoopOppBr { state, .. } => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(oracle);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_loop_opp_br(oracle);
                        continue;
                    }
                    return oracle.iterations();
                }
                RootDoPhase::LoopOwnBr(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(oracle);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_loop_own_br(oracle);
                        continue;
                    }
                    return oracle.iterations();
                }
            }
        }
    }

    #[inline]
    fn min_polish_budget(&self) -> u32 {
        (self.cfg.polish_unit / 2).max(256)
    }

    #[inline]
    fn min_oracle_budget(&self) -> u32 {
        (self.cfg.oracle_iters / 3).max(256)
    }

    fn polish_target(&self, oracle: &impl RootDoOracle, pending_cell_units: f64) -> u32 {
        let rem = self.cfg.total_cap.saturating_sub(oracle.iterations());
        ((f64::from(self.cfg.polish_unit) * pending_cell_units).round() as u32)
            .max(self.min_polish_budget())
            .min(rem)
    }

    fn start_phase1b(&mut self, oracle: &impl RootDoOracle) {
        let m_own = oracle.actions().len();
        let elig_idxs: Vec<usize> = (0..m_own).collect();
        let visits = oracle.root_visits();
        let rewards = oracle.root_rewards();
        let a1 = elig_idxs
            .iter()
            .copied()
            .max_by(|&a, &b| crate::endgame_root::cmp_visits_then_mean(visits, rewards, a, b))
            .unwrap_or(0);
        let act1 = oracle.actions()[a1];
        let world_replies = oracle.root_world_replies().to_vec();
        let n_worlds = world_replies.len();
        let raw_w = oracle.root_world_weights();
        let w_sum: f64 = raw_w.iter().copied().sum::<f64>().max(1e-12);
        let world_weights: Vec<f64> = raw_w.iter().map(|&w| w / w_sum).collect();
        let cell_n = world_replies
            .iter()
            .map(|&m| vec![0u32; m_own * m])
            .collect();
        let cell_w = world_replies
            .iter()
            .map(|&m| vec![0.0f64; m_own * m])
            .collect();
        let p1b_iters = self
            .cfg
            .oracle_iters
            .min(self.cfg.total_cap.saturating_sub(oracle.iterations()));
        let opp_state = OppBrState::new(&[a1], &[1.0], &world_replies, p1b_iters);
        let mean_a1 = if visits[a1] > 0 {
            rewards[a1] / f64::from(visits[a1])
        } else {
            0.5
        };
        self.ctx = Some(RootDoCtx {
            elig_idxs,
            a1,
            act1,
            n_worlds,
            world_replies,
            world_weights,
            active_a: vec![a1],
            active_b: Vec::new(),
            pure_opp_br_done: 1u64 << a1,
            v1_p2: mean_a1,
            v2_p2: mean_a1,
            cell_n,
            cell_w,
            last_active_mats: Vec::new(),
            last_active_a: Vec::new(),
            last_x: Vec::new(),
            full_opp_marg: Vec::new(),
            do_rounds: 0,
            converged: false,
        });
        self.phase = RootDoPhase::Phase1b(opp_state);
    }

    fn finish_phase1b(&mut self, oracle: &impl RootDoOracle) {
        let RootDoPhase::Phase1b(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (_, _, b1) = state.finish(oracle);
        let ctx = self.ctx.as_mut().unwrap();
        ctx.active_b = b1.iter().map(|&j| vec![j]).collect();
        let b1_marg: Vec<Vec<f64>> = vec![vec![1.0]; ctx.n_worlds];
        let p2_iters = self
            .cfg
            .phase2
            .min(self.cfg.total_cap.saturating_sub(oracle.iterations()));
        self.phase = RootDoPhase::Phase2(OwnBrState::new(
            &ctx.elig_idxs,
            &ctx.active_b,
            &b1_marg,
            p2_iters,
        ));
    }

    fn finish_phase2(&mut self, oracle: &impl RootDoOracle) {
        let RootDoPhase::Phase2(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (p2_n, p2_m) = state.finish();
        let ctx = self.ctx.as_mut().unwrap();
        let k_el = ctx.elig_idxs.len();
        let a1_pos = ctx.elig_idxs.iter().position(|&i| i == ctx.a1).unwrap_or(0);
        let v1_p2 = p2_m[a1_pos];
        ctx.v1_p2 = v1_p2;
        let best_alt = (0..k_el)
            .filter(|&kk| kk != a1_pos && p2_n[kk] >= 16)
            .max_by(|&a, &b| p2_m[a].total_cmp(&p2_m[b]));

        let Some(a2_pos) = best_alt else {
            let p2_sampled = p2_n.iter().any(|&n| n > 0);
            let eq_val = if p2_sampled {
                v1_p2
            } else {
                let vn = oracle.root_visits().get(ctx.a1).copied().unwrap_or(0);
                if vn > 0 {
                    oracle.root_rewards()[ctx.a1] / f64::from(vn)
                } else {
                    0.5
                }
            };
            self.result = Some(RootDoResult {
                chosen_idx: ctx.a1,
                chosen_action: ctx.act1,
                policy: Self::pure_policy(ctx.a1),
                total_iters: oracle.iterations(),
                phase_reached: 2,
                is_mix: false,
                eq_val,
                pure1_val: eq_val,
                pure2_val: eq_val,
                support_a: 1,
                max_support_b: 1,
                policy_support: 1,
                do_rounds: 0,
                converged: k_el <= 1,
            });
            self.phase = RootDoPhase::Done;
            return;
        };
        let v2_p2 = p2_m[a2_pos];
        ctx.v2_p2 = v2_p2;
        let se_21 = (0.25 / f64::from(p2_n[a1_pos].max(1))
            + 0.25 / f64::from(p2_n[a2_pos].max(1)))
        .sqrt();
        let adv_21 = v2_p2 - v1_p2;

        // Pure-Nash Certificate Gate (`1×1` collapse).
        if adv_21 <= self.cfg.pure_gate_margin || adv_21 <= self.cfg.pure_gate_z * se_21 {
            self.result = Some(RootDoResult {
                chosen_idx: ctx.a1,
                chosen_action: ctx.act1,
                policy: Self::pure_policy(ctx.a1),
                total_iters: oracle.iterations(),
                phase_reached: 2,
                is_mix: false,
                eq_val: v1_p2,
                pure1_val: v1_p2,
                pure2_val: v2_p2,
                support_a: 1,
                max_support_b: 1,
                policy_support: 1,
                do_rounds: 0,
                converged: true,
            });
            self.phase = RootDoPhase::Done;
            return;
        }

        let a2 = ctx.elig_idxs[a2_pos];
        ctx.active_a.push(a2);
        let p3a_iters = self
            .cfg
            .oracle_iters
            .min(self.cfg.total_cap.saturating_sub(oracle.iterations()));
        if p3a_iters > 0 {
            self.phase = RootDoPhase::Phase3a(OppBrState::new(
                &[a2],
                &[1.0],
                &ctx.world_replies,
                p3a_iters,
            ));
        } else {
            let units: f64 = (0..ctx.n_worlds)
                .map(|k| ctx.world_weights[k] * (ctx.active_a.len() * ctx.active_b[k].len()) as f64)
                .sum::<f64>()
                .max(1.0);
            let target = self.polish_target(oracle, units);
            self.phase = RootDoPhase::LoopPolish { done: 0, target };
        }
    }

    fn finish_phase3a(&mut self, oracle: &impl RootDoOracle) {
        let RootDoPhase::Phase3a(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (_, _, b2) = state.finish(oracle);
        let units = {
            let ctx = self.ctx.as_mut().unwrap();
            let a2 = *ctx.active_a.last().unwrap();
            ctx.pure_opp_br_done |= 1u64 << a2;
            for k in 0..ctx.n_worlds {
                if !ctx.active_b[k].contains(&b2[k]) {
                    ctx.active_b[k].push(b2[k]);
                }
            }
            (0..ctx.n_worlds)
                .map(|k| ctx.world_weights[k] * (ctx.active_a.len() * ctx.active_b[k].len()) as f64)
                .sum::<f64>()
                .max(1.0)
        };
        let polish_iters = self.polish_target(oracle, units);
        self.phase = RootDoPhase::LoopPolish {
            done: 0,
            target: polish_iters,
        };
    }

    fn finish_polish_and_solve(&mut self, oracle: &impl RootDoOracle) {
        let (lp_sol, any_unexpanded_b, pure_x_action, k_pos, active_a_len, elig_len) = {
            let ctx = self.ctx.as_mut().unwrap();
            let k_a = ctx.active_a.len();
            let mut active_mats: Vec<ActiveWorldMat> = Vec::with_capacity(ctx.n_worlds);
            let mut w_active = 0.0f64;
            for k in 0..ctx.n_worlds {
                let m = ctx.world_replies[k];
                let cols = ctx.active_b[k].len();
                if cols == 0 {
                    continue;
                }
                let mut ok = true;
                let mut means = Vec::with_capacity(k_a * cols);
                let mut counts = Vec::with_capacity(k_a * cols);
                for &own_i in &ctx.active_a {
                    for &j in &ctx.active_b[k] {
                        let idx = own_i * m + j;
                        let n = ctx.cell_n[k][idx];
                        if n == 0 {
                            ok = false;
                            break;
                        }
                        means.push(ctx.cell_w[k][idx] / f64::from(n));
                        counts.push(n);
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                w_active += ctx.world_weights[k];
                active_mats.push(ActiveWorldMat {
                    world_idx: k,
                    weight: ctx.world_weights[k],
                    cols,
                    means,
                    counts,
                });
            }
            if active_mats.is_empty() || w_active <= 0.0 {
                self.finalize_subgame(oracle);
                return;
            }
            for mat in &mut active_mats {
                mat.weight /= w_active;
            }
            let wps: Vec<WorldPayoff> = active_mats
                .iter()
                .map(|mat| {
                    let mut pay = [[0.5f64; MAX_MAT]; MAX_MAT];
                    for i in 0..k_a {
                        for j in 0..mat.cols {
                            pay[i][j] = mat.means[i * mat.cols + j];
                        }
                    }
                    WorldPayoff {
                        weight: mat.weight,
                        n: mat.cols,
                        payoff: pay,
                    }
                })
                .collect();
            let sol = solve_bayesian_game(&wps, k_a);
            let x_vec: Vec<f64> = sol.row_strat[..k_a].to_vec();
            let mut full_opp_marg: Vec<Vec<f64>> = ctx
                .active_b
                .iter()
                .map(|cols| {
                    let c = cols.len().max(1);
                    vec![1.0 / c as f64; c]
                })
                .collect();
            for (local_k, mat) in active_mats.iter().enumerate() {
                full_opp_marg[mat.world_idx] = sol.col_strats[local_k][..mat.cols].to_vec();
            }
            let any_unexpanded_b = active_mats
                .iter()
                .any(|mat| ctx.active_b[mat.world_idx].len() < ctx.world_replies[mat.world_idx]);
            let pure_x_action = x_vec
                .iter()
                .enumerate()
                .find(|&(_, &p)| p > 0.98)
                .map(|(i, _)| ctx.active_a[i]);
            let k_pos = x_vec.iter().filter(|&&p| p > 1e-4).count().max(1) as u32;
            ctx.last_active_mats = active_mats;
            ctx.last_active_a = ctx.active_a.clone();
            ctx.last_x = x_vec.clone();
            ctx.full_opp_marg = full_opp_marg;
            (
                x_vec,
                any_unexpanded_b,
                pure_x_action,
                k_pos,
                ctx.active_a.len(),
                ctx.elig_idxs.len(),
            )
        };

        let ctx = self.ctx.as_ref().unwrap();
        let skip_opp_br = !any_unexpanded_b
            || pure_x_action.is_some_and(|a_idx| (ctx.pure_opp_br_done & (1u64 << a_idx)) != 0);
        let rem = self.cfg.total_cap.saturating_sub(oracle.iterations());
        if !skip_opp_br {
            if rem < self.min_oracle_budget() {
                self.finalize_subgame(oracle);
                return;
            }
            let br_iters = self.cfg.oracle_iters.min(rem);
            self.phase = RootDoPhase::LoopOppBr {
                state: OppBrState::new(&ctx.active_a, &lp_sol, &ctx.world_replies, br_iters),
                pure_x_action,
                k_pos,
            };
            return;
        }
        if active_a_len < elig_len {
            if rem < self.min_oracle_budget() {
                self.finalize_subgame(oracle);
                return;
            }
            let br_iters = self.cfg.oracle_iters.min(rem);
            self.phase = RootDoPhase::LoopOwnBr(OwnBrState::new(
                &ctx.elig_idxs,
                &ctx.active_b,
                &ctx.full_opp_marg,
                br_iters,
            ));
        } else {
            self.ctx.as_mut().unwrap().converged = true;
            self.finalize_subgame(oracle);
        }
    }

    fn finish_loop_opp_br(&mut self, oracle: &impl RootDoOracle) {
        let RootDoPhase::LoopOppBr {
            state,
            pure_x_action,
            k_pos,
        } = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (n_op, means_op, _) = state.finish(oracle);
        let min_polish = self.min_polish_budget();
        let min_oracle = self.min_oracle_budget();
        let rem = self.cfg.total_cap.saturating_sub(oracle.iterations());

        let expanded_units = {
            let ctx = self.ctx.as_mut().unwrap();
            if let Some(a_idx) = pure_x_action {
                ctx.pure_opp_br_done |= 1u64 << a_idx;
            }
            let min_cand_n = (k_pos * 2).max(4);
            let mut opp_gap = 0.0f64;
            let mut var_opp = 0.0f64;
            let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
            for mat in &ctx.last_active_mats {
                let k = mat.world_idx;
                let m = ctx.world_replies[k];
                if ctx.active_b[k].len() >= m {
                    continue;
                }
                let mut best_old_mean = f64::INFINITY;
                let mut best_old_n = 0u32;
                for &j in &ctx.active_b[k] {
                    if n_op[k][j] > 0 && means_op[k][j] < best_old_mean {
                        best_old_mean = means_op[k][j];
                        best_old_n = n_op[k][j];
                    }
                }
                if best_old_n == 0 {
                    continue;
                }
                let mut best_new_j = None;
                let mut best_new_mean = best_old_mean;
                let mut best_new_n = 0u32;
                for j in 0..m {
                    if !ctx.active_b[k].contains(&j)
                        && n_op[k][j] >= min_cand_n
                        && means_op[k][j] < best_new_mean
                    {
                        best_new_mean = means_op[k][j];
                        best_new_n = n_op[k][j];
                        best_new_j = Some(j);
                    }
                }
                if let Some(new_j) = best_new_j {
                    let diff = best_old_mean - best_new_mean;
                    opp_gap += mat.weight * diff;
                    var_opp += mat.weight
                        * mat.weight
                        * (0.25 / f64::from(best_old_n) + 0.25 / f64::from(best_new_n));
                    candidates.push((k, new_j, mat.weight));
                }
            }
            if !candidates.is_empty()
                && opp_gap > self.cfg.expand_margin
                && opp_gap > self.cfg.expand_z * var_opp.sqrt()
            {
                if rem < min_polish {
                    None
                } else {
                    let mut added_w = 0.0f64;
                    for (k, new_j, w) in candidates {
                        if !ctx.active_b[k].contains(&new_j) {
                            ctx.active_b[k].push(new_j);
                            added_w += w;
                        }
                    }
                    ctx.do_rounds = ctx.do_rounds.saturating_add(1);
                    Some((ctx.active_a.len() as f64 * added_w).max(1.0))
                }
            } else {
                Some(0.0)
            }
        };

        match expanded_units {
            None => self.finalize_subgame(oracle),
            Some(units) if units > 0.0 => {
                let target = self.polish_target(oracle, units);
                self.phase = RootDoPhase::LoopPolish { done: 0, target };
            }
            Some(_) => {
                let ctx = self.ctx.as_ref().unwrap();
                if ctx.active_a.len() < ctx.elig_idxs.len() {
                    if rem < min_oracle {
                        self.finalize_subgame(oracle);
                    } else {
                        let br_iters = self.cfg.oracle_iters.min(rem);
                        self.phase = RootDoPhase::LoopOwnBr(OwnBrState::new(
                            &ctx.elig_idxs,
                            &ctx.active_b,
                            &ctx.full_opp_marg,
                            br_iters,
                        ));
                    }
                } else {
                    self.ctx.as_mut().unwrap().converged = true;
                    self.finalize_subgame(oracle);
                }
            }
        }
    }

    fn finish_loop_own_br(&mut self, oracle: &impl RootDoOracle) {
        let RootDoPhase::LoopOwnBr(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (o_n, o_m) = state.finish();
        let min_polish = self.min_polish_budget();
        let rem = self.cfg.total_cap.saturating_sub(oracle.iterations());

        let expanded_units = {
            let ctx = self.ctx.as_mut().unwrap();
            let k_el = ctx.elig_idxs.len();
            let best_in = (0..k_el)
                .filter(|&kk| ctx.active_a.contains(&ctx.elig_idxs[kk]) && o_n[kk] > 0)
                .max_by(|&a, &b| o_m[a].total_cmp(&o_m[b]));
            let best_out = (0..k_el)
                .filter(|&kk| !ctx.active_a.contains(&ctx.elig_idxs[kk]) && o_n[kk] >= 16)
                .max_by(|&a, &b| o_m[a].total_cmp(&o_m[b]));
            if let (Some(in_k), Some(out_k)) = (best_in, best_out) {
                let own_gap = o_m[out_k] - o_m[in_k];
                let se_own =
                    (0.25 / f64::from(o_n[in_k].max(1)) + 0.25 / f64::from(o_n[out_k].max(1)))
                        .sqrt();
                if own_gap > self.cfg.expand_margin && own_gap > self.cfg.expand_z * se_own {
                    if rem < min_polish {
                        None
                    } else {
                        ctx.active_a.push(ctx.elig_idxs[out_k]);
                        let avg_cols: f64 = ctx
                            .last_active_mats
                            .iter()
                            .map(|mat| mat.weight * ctx.active_b[mat.world_idx].len() as f64)
                            .sum();
                        ctx.do_rounds = ctx.do_rounds.saturating_add(1);
                        Some(avg_cols.max(1.0))
                    }
                } else {
                    ctx.converged = true;
                    Some(0.0)
                }
            } else {
                ctx.converged = true;
                Some(0.0)
            }
        };

        match expanded_units {
            Some(units) if units > 0.0 => {
                let target = self.polish_target(oracle, units);
                self.phase = RootDoPhase::LoopPolish { done: 0, target };
            }
            _ => self.finalize_subgame(oracle),
        }
    }

    fn finalize_subgame(&mut self, oracle: &impl RootDoOracle) {
        let ctx = self.ctx.as_ref().unwrap();
        let max_support_b = ctx.active_b.iter().map(|v| v.len()).max().unwrap_or(1);
        let solved_a = if ctx.last_active_a.len() == ctx.last_x.len() && !ctx.last_active_a.is_empty()
        {
            &ctx.last_active_a
        } else {
            &ctx.active_a
        };
        let support_a = solved_a.len();
        let phase_reached = 3u8.saturating_add(ctx.do_rounds).min(9);
        let done = oracle.iterations();

        let res = if ctx.last_active_mats.is_empty() || ctx.last_x.len() != support_a {
            RootDoResult {
                chosen_idx: ctx.a1,
                chosen_action: ctx.act1,
                policy: Self::pure_policy(ctx.a1),
                total_iters: done,
                phase_reached,
                is_mix: false,
                eq_val: ctx.v1_p2,
                pure1_val: ctx.v1_p2,
                pure2_val: ctx.v2_p2,
                support_a,
                max_support_b,
                policy_support: 1,
                do_rounds: ctx.do_rounds,
                converged: ctx.converged,
            }
        } else {
            let mut x_clean = ctx.last_x.clone();
            for p in &mut x_clean {
                if *p < 0.03 {
                    *p = 0.0;
                }
            }
            let x_sum: f64 = x_clean.iter().sum();
            if x_sum > 0.0 {
                for p in &mut x_clean {
                    *p /= x_sum;
                }
            } else {
                let best_i = ctx
                    .last_x
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                x_clean = vec![0.0; support_a];
                x_clean[best_i] = 1.0;
            }

            let eval_general_g = |mats: &[(f64, usize, &[f64])], x: &[f64]| -> f64 {
                mats.iter()
                    .map(|&(w, cols, vals)| {
                        let mut min_col = f64::INFINITY;
                        for j in 0..cols {
                            let mut v = 0.0;
                            for (i, &p) in x.iter().enumerate() {
                                v += p * vals[i * cols + j];
                            }
                            if v < min_col {
                                min_col = v;
                            }
                        }
                        w * min_col
                    })
                    .sum()
            };
            let eval_pure_g = |mats: &[(f64, usize, &[f64])], row_i: usize| -> f64 {
                mats.iter()
                    .map(|&(w, cols, vals)| {
                        let row = &vals[row_i * cols..(row_i + 1) * cols];
                        let min_col = row.iter().copied().fold(f64::INFINITY, f64::min);
                        w * min_col
                    })
                    .sum()
            };

            let base_refs: Vec<(f64, usize, &[f64])> = ctx
                .last_active_mats
                .iter()
                .map(|mat| (mat.weight, mat.cols, mat.means.as_slice()))
                .collect();
            let g_star = eval_general_g(&base_refs, &x_clean);
            let g_pures: Vec<f64> = (0..support_a)
                .map(|i| eval_pure_g(&base_refs, i))
                .collect();
            let g_pure1 = g_pures[0];
            let g_pure2 = g_pures.get(1).copied().unwrap_or(g_pure1);
            let (best_pure_idx, best_pure_g) = g_pures
                .iter()
                .copied()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap_or((0, g_pure1));

            let mut boot_rng = SplitMix64::new(
                oracle.decision_seed() ^ u64::from(done).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            );
            const N_BOOT: usize = 32;
            let mut mix_advs = [0.0f64; N_BOOT];
            let mut pure_advs = [0.0f64; N_BOOT];
            let mut pert_bufs: Vec<Vec<f64>> = ctx
                .last_active_mats
                .iter()
                .map(|mat| vec![0.0; mat.means.len()])
                .collect();
            for b in 0..N_BOOT {
                for (mi, mat) in ctx.last_active_mats.iter().enumerate() {
                    for (ci, (&v, &n)) in mat.means.iter().zip(mat.counts.iter()).enumerate() {
                        let z = 2.0
                            * (boot_rng.next_f64()
                                + boot_rng.next_f64()
                                + boot_rng.next_f64()
                                - 1.5);
                        let se = ((v * (1.0 - v)).max(0.01) / f64::from(n + 1)).sqrt();
                        pert_bufs[mi][ci] = (v + z * se).clamp(0.0, 1.0);
                    }
                }
                let pert_refs: Vec<(f64, usize, &[f64])> = ctx
                    .last_active_mats
                    .iter()
                    .zip(pert_bufs.iter())
                    .map(|(mat, buf)| (mat.weight, mat.cols, buf.as_slice()))
                    .collect();
                let gb_star = eval_general_g(&pert_refs, &x_clean);
                let mut gb_best_pure = f64::NEG_INFINITY;
                let mut gb_pure0 = 0.0;
                let mut gb_pure_best_idx = 0.0;
                for i in 0..support_a {
                    let gi = eval_pure_g(&pert_refs, i);
                    if i == 0 {
                        gb_pure0 = gi;
                    }
                    if i == best_pure_idx {
                        gb_pure_best_idx = gi;
                    }
                    if gi > gb_best_pure {
                        gb_best_pure = gi;
                    }
                }
                mix_advs[b] = gb_star - gb_best_pure;
                pure_advs[b] = gb_pure_best_idx - gb_pure0;
            }
            mix_advs.sort_by(|a, b| a.total_cmp(b));
            pure_advs.sort_by(|a, b| a.total_cmp(b));
            let mix_lcb = mix_advs[N_BOOT / 5];
            let pure_lcb = pure_advs[N_BOOT / 5];

            let supp_count = x_clean.iter().filter(|&&p| p > 0.0).count();
            if supp_count >= 2 && g_star > best_pure_g + self.cfg.mix_margin && mix_lcb > 0.0 {
                let mut policy = [0.0f64; MAX_MAT];
                let mut entries: Vec<(usize, f64)> = Vec::with_capacity(supp_count);
                for (&own_idx, &p) in solved_a.iter().zip(x_clean.iter()) {
                    if p > 0.0 {
                        policy[own_idx] = p;
                        entries.push((own_idx, p));
                    }
                }
                let draw = SplitMix64::new(oracle.decision_seed() ^ u64::from(done)).next_f64();
                let mut acc = 0.0;
                let mut chosen_idx = entries.last().unwrap().0;
                for &(own_idx, p) in &entries {
                    acc += p;
                    if draw < acc {
                        chosen_idx = own_idx;
                        break;
                    }
                }
                RootDoResult {
                    chosen_idx,
                    chosen_action: oracle.actions()[chosen_idx],
                    policy,
                    total_iters: done,
                    phase_reached,
                    is_mix: true,
                    eq_val: g_star,
                    pure1_val: g_pure1,
                    pure2_val: g_pure2,
                    support_a,
                    max_support_b,
                    policy_support: entries.len(),
                    do_rounds: ctx.do_rounds,
                    converged: ctx.converged,
                }
            } else if best_pure_idx != 0
                && best_pure_g > g_pure1 + self.cfg.pure_switch_margin
                && pure_lcb > 0.0
            {
                let chosen_idx = solved_a[best_pure_idx];
                RootDoResult {
                    chosen_idx,
                    chosen_action: oracle.actions()[chosen_idx],
                    policy: Self::pure_policy(chosen_idx),
                    total_iters: done,
                    phase_reached,
                    is_mix: false,
                    eq_val: best_pure_g,
                    pure1_val: g_pure1,
                    pure2_val: best_pure_g,
                    support_a,
                    max_support_b,
                    policy_support: 1,
                    do_rounds: ctx.do_rounds,
                    converged: ctx.converged,
                }
            } else {
                RootDoResult {
                    chosen_idx: ctx.a1,
                    chosen_action: ctx.act1,
                    policy: Self::pure_policy(ctx.a1),
                    total_iters: done,
                    phase_reached,
                    is_mix: false,
                    eq_val: g_pure1,
                    pure1_val: g_pure1,
                    pure2_val: g_pure2,
                    support_a,
                    max_support_b,
                    policy_support: 1,
                    do_rounds: ctx.do_rounds,
                    converged: ctx.converged,
                }
            }
        };

        self.result = Some(res);
        self.phase = RootDoPhase::Done;
    }
}
