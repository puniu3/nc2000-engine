//! Slice-invariant uncapped Bayesian Root Double-Oracle (`policy-v7`).
//!
//! Certifies pure-Nash `1×1` boards at Phase 2 (`81k` at default `243k` cap) and dynamically
//! expands the active subgame (`2×2`, `2×3`, `3×3`, …, up to the full `|A|×|B| <= 6×6` game)
//! via exact Bayesian LP + stratified best-response oracles until neither side has a profitable
//! deviation or `total_cap` is reached.
//!
//! Because every phase advances one atomic iteration at a time against absolute config budgets,
//! calling `SteppedRootDo::step(..., slice)` with ANY positive slice sequence (`1`, `512`,
//! `8_321`, `243_000`, `u32::MAX`) produces the 0-ULP bit-identical tree, stopping iteration,
//! mixed strategy, and sampled choice.

use crate::adaptive_budget::{sole_candidate, LegacyAdaptiveBudget, INTERVAL};
use crate::blind::{BlindSearch, RootDoConfig, RootDoResult};
use crate::endgame_root::EndgameRegime;
use crate::rng::SplitMix64;
use crate::root_policy::{solve_bayesian_subgame, SubgameTypeMatrix};
use crate::{Belief, Observer};
use nc2000_engine::{battle::SearchChoice, dex::Dex};

struct OppBrState {
    pos_entries: Vec<(usize, f64)>,
    n_types: usize,
    n_op: Vec<Vec<u32>>,
    w_op: Vec<Vec<f64>>,
    n_pair: Vec<Vec<Vec<u32>>>,
    w_pair: Vec<Vec<Vec<f64>>>,
    n_tot: Vec<u32>,
    done: u32,
    target: u32,
}

impl OppBrState {
    fn new(
        own_acts: &[usize],
        probs: &[f64],
        type_replies: &[usize],
        target: u32,
    ) -> Self {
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
        let n_types = type_replies.len();
        Self {
            pos_entries,
            n_types,
            n_op: type_replies.iter().map(|&m| vec![0u32; m]).collect(),
            w_op: type_replies.iter().map(|&m| vec![0.0f64; m]).collect(),
            n_pair: type_replies
                .iter()
                .map(|&m| vec![vec![0u32; k_pos]; m])
                .collect(),
            w_pair: type_replies
                .iter()
                .map(|&m| vec![vec![0.0f64; k_pos]; m])
                .collect(),
            n_tot: vec![0u32; n_types],
            done: 0,
            target,
        }
    }

    fn step_one(&mut self, search: &mut BlindSearch, dex: &Dex, belief: &Belief, obs: &Observer) {
        let k_pos = self.pos_entries.len();
        let n_types = self.n_types;
        let mut chosen_pos = 0usize;
        let pos_entries = &self.pos_entries;
        let n_op = &self.n_op;
        let w_op = &self.w_op;
        let n_pair = &self.n_pair;
        let n_tot = &self.n_tot;
        let (t_idx, rep_j, r_mine) = search.step_do_probe(dex, belief, obs, |t, opp_acts| {
            if t >= n_types || opp_acts.is_empty() {
                chosen_pos = 0;
                return (pos_entries[0].0, None);
            }
            let m = opp_acts.len().min(n_op[t].len());
            if m == 0 {
                chosen_pos = 0;
                return (pos_entries[0].0, None);
            }
            let nt = n_tot[t];
            let pick_j = if m == 1 {
                0
            } else if (nt as usize) < m * k_pos.min(2) {
                (nt as usize) % m
            } else {
                let ln_t = f64::from(nt).ln();
                let mut best_j = 0usize;
                let mut best_lcb = f64::INFINITY;
                for j in 0..m {
                    let nj = f64::from(n_op[t][j].max(1));
                    let lcb = (w_op[t][j] / nj) - 0.4 * (ln_t / nj).sqrt();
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
                let next_n = f64::from(n_op[t][pick_j] + 1);
                let mut best_p = 0usize;
                let mut best_def = f64::NEG_INFINITY;
                for (idx, &(_, p)) in pos_entries.iter().enumerate() {
                    let def = p * next_n - f64::from(n_pair[t][pick_j][idx]);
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
        if t_idx < n_types && rep_j < self.n_op[t_idx].len() {
            self.n_op[t_idx][rep_j] += 1;
            self.w_op[t_idx][rep_j] += r_mine;
            self.n_pair[t_idx][rep_j][chosen_pos] += 1;
            self.w_pair[t_idx][rep_j][chosen_pos] += r_mine;
            self.n_tot[t_idx] += 1;
        }
        self.done += 1;
    }

    fn finish(self, search: &BlindSearch) -> (Vec<Vec<u32>>, Vec<Vec<f64>>, Vec<usize>) {
        let k_pos = self.pos_entries.len();
        let mut means_op: Vec<Vec<f64>> = self.n_op.iter().map(|v| vec![0.5; v.len()]).collect();
        let mut best_rep: Vec<usize> = vec![0; self.n_types];
        for t in 0..self.n_types {
            let m = self.n_op[t].len();
            if m <= 1 {
                if m == 1 && self.n_op[t][0] > 0 {
                    means_op[t][0] = self.w_op[t][0] / f64::from(self.n_op[t][0]);
                }
                best_rep[t] = 0;
                continue;
            }
            let mut best_j = 0usize;
            let mut best_mean = f64::INFINITY;
            let mut any = false;
            for j in 0..m {
                if self.n_op[t][j] > 0 {
                    any = true;
                    let mean = if k_pos == 1 {
                        self.w_op[t][j] / f64::from(self.n_op[t][j])
                    } else {
                        let mut w_sum = 0.0;
                        let mut p_sum = 0.0;
                        for (idx, &(_, p)) in self.pos_entries.iter().enumerate() {
                            let np = self.n_pair[t][j][idx];
                            if np > 0 {
                                w_sum += p * (self.w_pair[t][j][idx] / f64::from(np));
                                p_sum += p;
                            }
                        }
                        if p_sum > 0.0 {
                            w_sum / p_sum
                        } else {
                            self.w_op[t][j] / f64::from(self.n_op[t][j])
                        }
                    };
                    means_op[t][j] = mean;
                    if mean < best_mean {
                        best_mean = mean;
                        best_j = j;
                    }
                }
            }
            if any {
                best_rep[t] = best_j;
            } else {
                best_rep[t] = search.root_type_fallback_reply(t, self.pos_entries[0].0);
            }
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
        let n_types = active_b.len();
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
            n_rep_tot: vec![vec![0u32; n_types]; k_el],
            done: 0,
            target,
        }
    }

    fn step_one(&mut self, search: &mut BlindSearch, dex: &Dex, belief: &Belief, obs: &Observer) {
        let k_el = self.elig_idxs.len();
        let n_types = self.active_b.len();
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
        let (t_idx, _, r_mine) = search.step_do_probe(dex, belief, obs, |t, opp_acts| {
            if t >= n_types || opp_acts.is_empty() || active_b[t].is_empty() {
                chosen_col_pos = 0;
                return (own_idx, None);
            }
            let cols = &active_b[t];
            let marg = &opp_marginals[t];
            let col_pos = if cols.len() == 1 {
                0
            } else {
                let next_n = f64::from(n_rep_tot[pick_k][t] + 1);
                let mut best_c = 0usize;
                let mut best_def = f64::NEG_INFINITY;
                for (c_idx, &p) in marg.iter().enumerate() {
                    if p <= 1e-6 {
                        continue;
                    }
                    let def = p * next_n - f64::from(n_rep[pick_k][t][c_idx]);
                    if def > best_def {
                        best_def = def;
                        best_c = c_idx;
                    }
                }
                best_c
            };
            chosen_col_pos = col_pos;
            let rep = cols[col_pos];
            let rep_opt = (rep < opp_acts.len()).then_some(rep);
            (own_idx, rep_opt)
        });
        self.o_n[pick_k] += 1;
        self.o_w[pick_k] += r_mine;
        if t_idx < n_types && chosen_col_pos < self.n_rep[pick_k][t_idx].len() {
            self.n_rep[pick_k][t_idx][chosen_col_pos] += 1;
            self.n_rep_tot[pick_k][t_idx] += 1;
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

struct ActiveTypeMat {
    type_idx: usize,
    weight: f64,
    cols: usize,
    means: Vec<f64>,
    counts: Vec<u32>,
}

struct RootDoCtx {
    elig_idxs: Vec<usize>,
    a1: usize,
    ch1: SearchChoice,
    n_types: usize,
    type_replies: Vec<usize>,
    type_weights: Vec<f64>,
    active_a: Vec<usize>,
    active_b: Vec<Vec<usize>>,
    pure_opp_br_done: u64,
    v1_p2: f64,
    v2_p2: f64,
    cell_n: Vec<Vec<u32>>,
    cell_w: Vec<Vec<f64>>,
    last_active_mats: Vec<ActiveTypeMat>,
    last_active_a: Vec<usize>,
    last_x: Vec<f64>,
    full_opp_marg: Vec<Vec<f64>>,
    do_rounds: u8,
    converged: bool,
}

enum RootDoPhase {
    Init,
    PreviewPassthrough,
    LegacyAdaptive,
    Phase1a {
        p1a_first: u32,
        checked_13k: bool,
        checked_first: bool,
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

pub(crate) struct SteppedRootDo {
    cfg: RootDoConfig,
    pub(crate) legacy: LegacyAdaptiveBudget,
    ctx: Option<RootDoCtx>,
    phase: RootDoPhase,
    result: Option<RootDoResult>,
}

impl SteppedRootDo {
    pub(crate) fn new(cfg: RootDoConfig) -> Self {
        Self {
            cfg,
            legacy: LegacyAdaptiveBudget::default(),
            ctx: None,
            phase: RootDoPhase::Init,
            result: None,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        matches!(self.phase, RootDoPhase::Done)
    }

    pub(crate) fn result(&self) -> Option<&RootDoResult> {
        self.result.as_ref()
    }

    /// Advance up to `n` iterations, stopping early once the root is certified or `cfg.total_cap`
    /// is reached. 0-ULP invariant to the caller's choice of slice size `n`.
    pub(crate) fn step(
        &mut self,
        search: &mut BlindSearch,
        dex: &Dex,
        belief: &Belief,
        obs: &Observer,
        n: u32,
    ) -> u32 {
        if matches!(self.phase, RootDoPhase::Init) {
            if search.is_preview() {
                self.phase = RootDoPhase::PreviewPassthrough;
            } else if search.iterations() > 0 {
                // Caller manually pre-stepped this search (e.g. evidence tests / probe resumption):
                // stay in legacy adaptive early-stop mode so manual prefixes keep exact behavior.
                self.phase = RootDoPhase::LegacyAdaptive;
            } else {
                let elig_flags = search.eligible_flags();
                let elig_idxs: Vec<usize> = (0..search.actions().len())
                    .filter(|&i| elig_flags[i])
                    .collect();
                if elig_idxs.len() <= 1 {
                    let ch = elig_idxs
                        .first()
                        .map(|&i| search.actions()[i])
                        .unwrap_or_else(|| search.actions()[0]);
                    let res = RootDoResult {
                        choice: ch,
                        policy: vec![(ch, 1.0)],
                        total_iters: search.iterations(),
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
                    };
                    search.set_root_do_result(Some(res.clone()));
                    self.result = Some(res);
                    self.phase = RootDoPhase::Done;
                    return search.iterations();
                }
                let p1a_first = self.cfg.phase1a.min(27_000).max(256);
                self.phase = RootDoPhase::Phase1a {
                    p1a_first,
                    checked_13k: false,
                    checked_first: false,
                };
            }
        }

        if matches!(self.phase, RootDoPhase::PreviewPassthrough) {
            return search.step(dex, belief, obs, n);
        }
        if matches!(self.phase, RootDoPhase::Done) {
            return search.iterations();
        }

        let start_done = search.iterations();
        let slice_end = start_done.saturating_add(n).min(self.cfg.total_cap);

        loop {
            let cur = search.iterations();
            let rem_slice = slice_end.saturating_sub(cur);
            match &mut self.phase {
                RootDoPhase::Done | RootDoPhase::Init | RootDoPhase::PreviewPassthrough => {
                    return search.iterations();
                }
                RootDoPhase::LegacyAdaptive => {
                    let done = self.legacy.step(search, dex, belief, obs, rem_slice, self.cfg.total_cap);
                    if self.legacy.stopped || done >= self.cfg.total_cap {
                        let elig_flags = search.eligible_flags();
                        let fallback = (0..search.actions().len())
                            .find(|&i| elig_flags[i])
                            .unwrap_or(0);
                        let ch = search.best().unwrap_or(search.actions()[fallback]);
                        let m = search
                            .actions()
                            .iter()
                            .position(|&a| a == ch)
                            .map_or(0.5, |i| search.means()[i]);
                        self.result = Some(RootDoResult {
                            choice: ch,
                            policy: vec![(ch, 1.0)],
                            total_iters: done,
                            phase_reached: 1,
                            is_mix: false,
                            eq_val: m,
                            pure1_val: m,
                            pure2_val: m,
                            support_a: 1,
                            max_support_b: 1,
                            policy_support: 1,
                            do_rounds: 0,
                            converged: true,
                        });
                        // Keep `search.root_do_result = None` on legacy path so `search.best()`
                        // retains exact legacy endgame/forced-switch selection.
                        self.phase = RootDoPhase::Done;
                    }
                    return search.iterations();
                }
                RootDoPhase::Phase1a {
                    p1a_first,
                    checked_13k,
                    checked_first,
                } => {
                    let p1a_end = self.cfg.phase1a.min(self.cfg.total_cap);
                    let mut next_stop = p1a_end;
                    if !*checked_13k && INTERVAL <= *p1a_first {
                        next_stop = next_stop.min(INTERVAL);
                    }
                    if !*checked_first {
                        next_stop = next_stop.min(*p1a_first);
                    }
                    if cur < next_stop {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let step_n = (next_stop - cur).min(rem_slice);
                        search.step(dex, belief, obs, step_n);
                        continue;
                    }
                    // Hit checkpoint at `cur == next_stop`.
                    if !*checked_13k && INTERVAL <= *p1a_first && cur == INTERVAL {
                        *checked_13k = true;
                        self.legacy.record(cur, sole_candidate(search));
                        let (replies, _) = search.root_type_summary();
                        let single_side_switch =
                            replies.is_empty() || replies.iter().all(|&m| m <= 1);
                        if single_side_switch {
                            self.phase = RootDoPhase::LegacyAdaptive;
                            continue;
                        }
                    }
                    if !*checked_first && cur == *p1a_first {
                        *checked_first = true;
                        if cur % INTERVAL == 0 && cur != INTERVAL {
                            self.legacy.record(cur, sole_candidate(search));
                        }
                        let (replies, _) = search.root_type_summary();
                        let single_side_switch =
                            replies.is_empty() || replies.iter().all(|&m| m <= 1);
                        let settled_endgame = search
                            .endgame_analysis()
                            .is_some_and(|info| !matches!(info.regime, EndgameRegime::Normal));
                        if single_side_switch || settled_endgame {
                            self.phase = RootDoPhase::LegacyAdaptive;
                            continue;
                        }
                    }
                    if cur >= p1a_end {
                        self.start_phase1b(search);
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
                            state.step_one(search, dex, belief, obs);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_phase1b(search);
                        continue;
                    }
                    return search.iterations();
                }
                RootDoPhase::Phase2(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(search, dex, belief, obs);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_phase2(search);
                        continue;
                    }
                    return search.iterations();
                }
                RootDoPhase::Phase3a(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(search, dex, belief, obs);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_phase3a(search);
                        continue;
                    }
                    return search.iterations();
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
                            let n_types = ctx.n_types;
                            let active_a = &ctx.active_a;
                            let active_b = &ctx.active_b;
                            let type_replies = &ctx.type_replies;
                            let cell_n = &ctx.cell_n;
                            let (t_idx, _, r_mine) =
                                search.step_do_probe(dex, belief, obs, |t, opp_acts| {
                                    if t >= n_types || opp_acts.is_empty() || active_b[t].is_empty()
                                    {
                                        chosen_own = active_a[0];
                                        chosen_rep = 0;
                                        return (active_a[0], None);
                                    }
                                    let m = type_replies[t];
                                    let mut best_own = active_a[0];
                                    let mut best_rep = active_b[t][0].min(opp_acts.len() - 1);
                                    let mut best_cnt = u32::MAX;
                                    for &own_i in active_a {
                                        for &raw_j in &active_b[t] {
                                            let j = raw_j.min(opp_acts.len() - 1);
                                            let cnt = cell_n[t][own_i * m + j];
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
                            if t_idx < n_types {
                                let m = ctx.type_replies[t_idx];
                                if chosen_rep < m {
                                    let idx = chosen_own * m + chosen_rep;
                                    ctx.cell_n[t_idx][idx] += 1;
                                    ctx.cell_w[t_idx][idx] += r_mine;
                                }
                            }
                            *done += 1;
                        }
                    }
                    if *done >= *target {
                        self.finish_polish_and_solve(search);
                        continue;
                    }
                    return search.iterations();
                }
                RootDoPhase::LoopOppBr { state, .. } => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(search, dex, belief, obs);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_loop_opp_br(search);
                        continue;
                    }
                    return search.iterations();
                }
                RootDoPhase::LoopOwnBr(state) => {
                    if state.done < state.target {
                        if rem_slice == 0 {
                            return cur;
                        }
                        let steps = (state.target - state.done).min(rem_slice);
                        for _ in 0..steps {
                            state.step_one(search, dex, belief, obs);
                        }
                    }
                    if state.done >= state.target {
                        self.finish_loop_own_br(search);
                        continue;
                    }
                    return search.iterations();
                }
            }
        }
    }

    fn min_polish_budget(&self) -> u32 {
        (self.cfg.polish_unit / 2).max(256)
    }

    fn min_oracle_budget(&self) -> u32 {
        (self.cfg.oracle_iters / 3).max(512)
    }

    fn polish_target(&self, search: &BlindSearch, pending_cell_units: f64) -> u32 {
        let rem = self.cfg.total_cap.saturating_sub(search.iterations());
        ((f64::from(self.cfg.polish_unit) * pending_cell_units).round() as u32)
            .max(self.min_polish_budget())
            .min(rem)
    }

    fn start_phase1b(&mut self, search: &mut BlindSearch) {
        let elig_flags = search.eligible_flags();
        let elig_idxs: Vec<usize> = (0..search.actions().len())
            .filter(|&i| elig_flags[i])
            .collect();
        let visits = search.visits();
        let means = search.means();
        let a1 = elig_idxs
            .iter()
            .copied()
            .max_by(|&a, &b| {
                visits[a]
                    .cmp(&visits[b])
                    .then_with(|| means[a].total_cmp(&means[b]))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();
        let ch1 = search.actions()[a1];
        let n_own_total = search.actions().len();
        let (type_replies, type_samples) = search.root_type_summary();
        let n_types = type_replies.len();
        let total_type_s: f64 = type_samples.iter().map(|&s| f64::from(s)).sum::<f64>().max(1.0);
        let type_weights: Vec<f64> = type_samples
            .iter()
            .map(|&s| f64::from(s) / total_type_s)
            .collect();
        let cell_n = type_replies
            .iter()
            .map(|&m| vec![0u32; n_own_total * m])
            .collect();
        let cell_w = type_replies
            .iter()
            .map(|&m| vec![0.0f64; n_own_total * m])
            .collect();
        let p1b_iters = self
            .cfg
            .oracle_iters
            .min(self.cfg.total_cap.saturating_sub(search.iterations()));
        let opp_state = OppBrState::new(&[a1], &[1.0], &type_replies, p1b_iters);
        self.ctx = Some(RootDoCtx {
            elig_idxs,
            a1,
            ch1,
            n_types,
            type_replies,
            type_weights,
            active_a: vec![a1],
            active_b: Vec::new(),
            pure_opp_br_done: 1u64 << a1,
            v1_p2: means[a1],
            v2_p2: means[a1],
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

    fn finish_phase1b(&mut self, search: &BlindSearch) {
        let RootDoPhase::Phase1b(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (_, _, b1) = state.finish(search);
        let ctx = self.ctx.as_mut().unwrap();
        ctx.active_b = b1.iter().map(|&j| vec![j]).collect();
        let b1_marg: Vec<Vec<f64>> = vec![vec![1.0]; ctx.n_types];
        let p2_iters = self
            .cfg
            .phase2
            .min(self.cfg.total_cap.saturating_sub(search.iterations()));
        self.phase = RootDoPhase::Phase2(OwnBrState::new(
            &ctx.elig_idxs,
            &ctx.active_b,
            &b1_marg,
            p2_iters,
        ));
    }

    fn finish_phase2(&mut self, search: &mut BlindSearch) {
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
                search.means().get(ctx.a1).copied().unwrap_or(0.5)
            };
            let res = RootDoResult {
                choice: ctx.ch1,
                policy: vec![(ctx.ch1, 1.0)],
                total_iters: search.iterations(),
                phase_reached: 2,
                is_mix: false,
                eq_val,
                pure1_val: eq_val,
                pure2_val: eq_val,
                support_a: 1,
                max_support_b: 1,
                policy_support: 1,
                do_rounds: 0,
                converged: p2_sampled,
            };
            search.set_root_do_result(Some(res.clone()));
            self.result = Some(res);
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
            let res = RootDoResult {
                choice: ctx.ch1,
                policy: vec![(ctx.ch1, 1.0)],
                total_iters: search.iterations(),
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
            };
            search.set_root_do_result(Some(res.clone()));
            self.result = Some(res);
            self.phase = RootDoPhase::Done;
            return;
        }

        let a2 = ctx.elig_idxs[a2_pos];
        ctx.active_a.push(a2);
        let p3a_iters = self
            .cfg
            .oracle_iters
            .min(self.cfg.total_cap.saturating_sub(search.iterations()));
        if p3a_iters > 0 {
            self.phase = RootDoPhase::Phase3a(OppBrState::new(
                &[a2],
                &[1.0],
                &ctx.type_replies,
                p3a_iters,
            ));
        } else {
            let units: f64 = (0..ctx.n_types)
                .map(|t| ctx.type_weights[t] * (ctx.active_a.len() * ctx.active_b[t].len()) as f64)
                .sum::<f64>()
                .max(1.0);
            let target = self.polish_target(search, units);
            self.phase = RootDoPhase::LoopPolish { done: 0, target };
        }
    }

    fn finish_phase3a(&mut self, search: &BlindSearch) {
        let RootDoPhase::Phase3a(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (_, _, b2) = state.finish(search);
        let (units, target) = {
            let ctx = self.ctx.as_mut().unwrap();
            let a2 = *ctx.active_a.last().unwrap();
            ctx.pure_opp_br_done |= 1u64 << a2;
            for t in 0..ctx.n_types {
                if !ctx.active_b[t].contains(&b2[t]) {
                    ctx.active_b[t].push(b2[t]);
                }
            }
            let units: f64 = (0..ctx.n_types)
                .map(|t| ctx.type_weights[t] * (ctx.active_a.len() * ctx.active_b[t].len()) as f64)
                .sum::<f64>()
                .max(1.0);
            (units, 0u32)
        };
        let _ = target;
        let polish_iters = self.polish_target(search, units);
        self.phase = RootDoPhase::LoopPolish {
            done: 0,
            target: polish_iters,
        };
    }

    fn finish_polish_and_solve(&mut self, search: &mut BlindSearch) {
        let (lp_sol, any_unexpanded_b, pure_x_action, k_pos, active_a_len, elig_len) = {
            let ctx = self.ctx.as_mut().unwrap();
            let k_a = ctx.active_a.len();
            let mut active_mats: Vec<ActiveTypeMat> = Vec::with_capacity(ctx.n_types);
            let mut w_active = 0.0f64;
            for t in 0..ctx.n_types {
                let m = ctx.type_replies[t];
                let cols = ctx.active_b[t].len();
                if cols == 0 {
                    continue;
                }
                let mut ok = true;
                let mut means = Vec::with_capacity(k_a * cols);
                let mut counts = Vec::with_capacity(k_a * cols);
                for &own_i in &ctx.active_a {
                    for &j in &ctx.active_b[t] {
                        let idx = own_i * m + j;
                        let n = ctx.cell_n[t][idx];
                        if n == 0 {
                            ok = false;
                            break;
                        }
                        means.push(ctx.cell_w[t][idx] / f64::from(n));
                        counts.push(n);
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                w_active += ctx.type_weights[t];
                active_mats.push(ActiveTypeMat {
                    type_idx: t,
                    weight: ctx.type_weights[t],
                    cols,
                    means,
                    counts,
                });
            }
            if active_mats.is_empty() || w_active <= 0.0 {
                self.finalize_subgame(search);
                return;
            }
            for mat in &mut active_mats {
                mat.weight /= w_active;
            }
            let lp_types: Vec<SubgameTypeMatrix> = active_mats
                .iter()
                .map(|mat| SubgameTypeMatrix {
                    weight: mat.weight,
                    replies: mat.cols,
                    values: mat.means.clone(),
                })
                .collect();
            let Some(sol) = solve_bayesian_subgame(&lp_types, k_a) else {
                self.finalize_subgame(search);
                return;
            };
            let mut full_opp_marg: Vec<Vec<f64>> = ctx
                .active_b
                .iter()
                .map(|cols| {
                    let c = cols.len().max(1);
                    vec![1.0 / c as f64; c]
                })
                .collect();
            for (local_t, mat) in active_mats.iter().enumerate() {
                full_opp_marg[mat.type_idx] = sol.opp_marginals[local_t].clone();
            }
            let any_unexpanded_b = active_mats
                .iter()
                .any(|mat| ctx.active_b[mat.type_idx].len() < ctx.type_replies[mat.type_idx]);
            let pure_x_action = sol
                .x
                .iter()
                .enumerate()
                .find(|&(_, &p)| p > 0.98)
                .map(|(i, _)| ctx.active_a[i]);
            let k_pos = sol.x.iter().filter(|&&p| p > 1e-4).count().max(1) as u32;
            ctx.last_active_mats = active_mats;
            ctx.last_active_a = ctx.active_a.clone();
            ctx.last_x = sol.x.clone();
            ctx.full_opp_marg = full_opp_marg;
            (
                sol.x,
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
        let rem = self.cfg.total_cap.saturating_sub(search.iterations());
        if !skip_opp_br {
            if rem < self.min_oracle_budget() {
                self.finalize_subgame(search);
                return;
            }
            let br_iters = self.cfg.oracle_iters.min(rem);
            self.phase = RootDoPhase::LoopOppBr {
                state: OppBrState::new(&ctx.active_a, &lp_sol, &ctx.type_replies, br_iters),
                pure_x_action,
                k_pos,
            };
            return;
        }
        // Opp-BR already satisfied -> proceed to Own-BR or certify convergence.
        if active_a_len < elig_len {
            if rem < self.min_oracle_budget() {
                self.finalize_subgame(search);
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
            self.finalize_subgame(search);
        }
    }

    fn finish_loop_opp_br(&mut self, search: &mut BlindSearch) {
        let RootDoPhase::LoopOppBr {
            state,
            pure_x_action,
            k_pos,
        } = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (n_op, means_op, _) = state.finish(search);
        let min_polish = self.min_polish_budget();
        let min_oracle = self.min_oracle_budget();
        let rem = self.cfg.total_cap.saturating_sub(search.iterations());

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
                let t = mat.type_idx;
                let m = ctx.type_replies[t];
                if ctx.active_b[t].len() >= m {
                    continue;
                }
                let mut best_old_mean = f64::INFINITY;
                let mut best_old_n = 0u32;
                for &j in &ctx.active_b[t] {
                    if n_op[t][j] > 0 && means_op[t][j] < best_old_mean {
                        best_old_mean = means_op[t][j];
                        best_old_n = n_op[t][j];
                    }
                }
                if best_old_n == 0 {
                    continue;
                }
                let mut best_new_j = None;
                let mut best_new_mean = best_old_mean;
                let mut best_new_n = 0u32;
                for j in 0..m {
                    if !ctx.active_b[t].contains(&j)
                        && n_op[t][j] >= min_cand_n
                        && means_op[t][j] < best_new_mean
                    {
                        best_new_mean = means_op[t][j];
                        best_new_n = n_op[t][j];
                        best_new_j = Some(j);
                    }
                }
                if let Some(new_j) = best_new_j {
                    let diff = best_old_mean - best_new_mean;
                    opp_gap += mat.weight * diff;
                    var_opp += mat.weight
                        * mat.weight
                        * (0.25 / f64::from(best_old_n) + 0.25 / f64::from(best_new_n));
                    candidates.push((t, new_j, mat.weight));
                }
            }
            if !candidates.is_empty()
                && opp_gap > self.cfg.expand_margin
                && opp_gap > self.cfg.expand_z * var_opp.sqrt()
            {
                if rem < min_polish {
                    None // budget-capped
                } else {
                    let mut added_w = 0.0f64;
                    for (t, new_j, w) in candidates {
                        if !ctx.active_b[t].contains(&new_j) {
                            ctx.active_b[t].push(new_j);
                            added_w += w;
                        }
                    }
                    ctx.do_rounds = ctx.do_rounds.saturating_add(1);
                    Some((ctx.active_a.len() as f64 * added_w).max(1.0))
                }
            } else {
                Some(0.0) // Opp-BR certified (0.0 sentinel = no expansion needed)
            }
        };

        match expanded_units {
            None => self.finalize_subgame(search),
            Some(units) if units > 0.0 => {
                let target = self.polish_target(search, units);
                self.phase = RootDoPhase::LoopPolish { done: 0, target };
            }
            Some(_) => {
                // Opp-BR certified -> check Own-BR.
                let ctx = self.ctx.as_ref().unwrap();
                if ctx.active_a.len() < ctx.elig_idxs.len() {
                    if rem < min_oracle {
                        self.finalize_subgame(search);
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
                    self.finalize_subgame(search);
                }
            }
        }
    }

    fn finish_loop_own_br(&mut self, search: &mut BlindSearch) {
        let RootDoPhase::LoopOwnBr(state) = std::mem::replace(&mut self.phase, RootDoPhase::Done)
        else {
            unreachable!();
        };
        let (o_n, o_m) = state.finish();
        let min_polish = self.min_polish_budget();
        let rem = self.cfg.total_cap.saturating_sub(search.iterations());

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
                            .map(|mat| mat.weight * ctx.active_b[mat.type_idx].len() as f64)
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
                let target = self.polish_target(search, units);
                self.phase = RootDoPhase::LoopPolish { done: 0, target };
            }
            _ => self.finalize_subgame(search),
        }
    }

    fn finalize_subgame(&mut self, search: &mut BlindSearch) {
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
        let done = search.iterations();

        let res = if ctx.last_active_mats.is_empty() || ctx.last_x.len() != support_a {
            RootDoResult {
                choice: ctx.ch1,
                policy: vec![(ctx.ch1, 1.0)],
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
                search.decision_seed() ^ u64::from(done).wrapping_mul(0x9e37_79b9_7f4a_7c15),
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
                let policy: Vec<(SearchChoice, f64)> = solved_a
                    .iter()
                    .zip(x_clean.iter())
                    .filter(|&(_, &p)| p > 0.0)
                    .map(|(&own_idx, &p)| (search.actions()[own_idx], p))
                    .collect();
                let draw = SplitMix64::new(search.decision_seed() ^ u64::from(done)).next_f64();
                let mut acc = 0.0;
                let mut chosen = policy.last().unwrap().0;
                for &(ch, p) in &policy {
                    acc += p;
                    if draw < acc {
                        chosen = ch;
                        break;
                    }
                }
                let policy_support = policy.len();
                RootDoResult {
                    choice: chosen,
                    policy,
                    total_iters: done,
                    phase_reached,
                    is_mix: true,
                    eq_val: g_star,
                    pure1_val: g_pure1,
                    pure2_val: g_pure2,
                    support_a,
                    max_support_b,
                    policy_support,
                    do_rounds: ctx.do_rounds,
                    converged: ctx.converged,
                }
            } else if best_pure_idx != 0
                && best_pure_g > g_pure1 + self.cfg.mix_margin
                && pure_lcb > 0.0
            {
                let ch_best = search.actions()[solved_a[best_pure_idx]];
                RootDoResult {
                    choice: ch_best,
                    policy: vec![(ch_best, 1.0)],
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
                    choice: ctx.ch1,
                    policy: vec![(ctx.ch1, 1.0)],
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

        search.set_root_do_result(Some(res.clone()));
        self.result = Some(res);
        self.phase = RootDoPhase::Done;
    }
}
