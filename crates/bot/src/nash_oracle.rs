//! Stage A: Depth-D Lazy Empirical-Bernstein Shapley-Bellman Matrix-LP Oracle.
//!
//! Computes multi-turn simultaneous-move Nash equilibria natively on 256-byte `CompactBattle`
//! by solving exact zero-sum matrix games (`exact::solve_matrix_into`) at every internal decision
//! node and backing up exact LP values rather than decoupled PUCT / MC averages.
//!
//! Key mechanisms:
//! - Persistent `(search_key, rem_depth)` transposition DAG with configurable HP bucketing.
//! - Forced-switch sub-plies (`request == 2`) resolved cleanly without consuming turn depth
//!   (exact `max`/`min` for 1-sided switches, exact `2x2` LP for double-KO switches).
//! - Empirical-Bernstein cell intervals `[L_ij, U_ij]` propagating both child recursion width
//!   and chance-sampling uncertainty, with pointwise dominance pruning and LUCB-Nash
//!   (support + optimistic best-response) sample allocation.
//! - Exact terminal / turn-limit outcomes, Hybrid Endgame Guard (`n0 + n1 <= 3` playout +
//!   `linear.rs` Schur-Bellman) or optional `BoundSolver` anchor, and `CF-V_net` leaves.

use nc2000_engine::battle::SearchChoice;
use nc2000_engine::compact::{CompactBattle, MatchTable};
use nc2000_engine::dex::Dex;
use nc2000_engine::fxhash::FxHashMap;
use nc2000_engine::smallvec::SmallVec;
use nc2000_engine::state::Battle;

use crate::accounting::LeafSettlementMode;
use crate::compact_az::{
    compact_interior_noop_mask, evaluate_cf_value_resolving_switches, policy_priors_both,
};
use crate::eval::compact_turn_limit_outcome;
use crate::exact::solve_matrix_into;
use crate::mcts::{compact_playout_value, Playout, RolloutRules};
use crate::rng::SplitMix64;
use crate::tempo::TempoMatchCache;

/// Configuration for the Stage A Multi-Turn Matrix-LP Oracle.
#[derive(Clone, Debug)]
pub struct NashOracleConfig {
    /// Full decision turns to expand with exact internal Matrix-LP (`0` = raw leaf eval,
    /// `1` = 1-turn Matrix-LP, `2` = 2-turn Nash, `3` = 3-turn Nash, ...).
    pub depth: u8,
    /// Initial chance samples per active matrix cell at root (`rem_depth == depth`).
    pub k_init_root: u32,
    /// Maximum chance samples per active matrix cell at root.
    pub k_max_root: u32,
    /// Initial chance samples per active matrix cell at interior nodes (`rem_depth < depth`).
    pub k_init_inner: u32,
    /// Maximum chance samples per active matrix cell at interior nodes.
    pub k_max_inner: u32,
    /// Batch size for LUCB-Nash cell refinement.
    pub refine_batch: u32,
    /// Target interval width `v_hi - v_lo` at root.
    pub eps_root: f64,
    /// Target interval width `v_hi - v_lo` at interior nodes.
    pub eps_inner: f64,
    /// Confidence multiplier `z` for Empirical-Bernstein cell half-widths.
    pub z_conf: f64,
    /// HP bucketing granularity for `CompactBattle::search_key` (`0` = exact HP).
    pub hp_buckets: i64,
    /// Whether to apply `compact_interior_noop_mask` on normal simultaneous turns.
    pub use_interior_mask: bool,
    /// Number of 8-turn `BlindSpotLeaf` playouts averaged on `n0 + n1 <= 3` leaves
    /// (`0` = static `compact_eval01_blindspot_norelay` via `evaluate_cf_value_resolving_switches`).
    pub endgame_rollouts: u32,
    /// Root dust pruning threshold relative to probability mass (drop entries `< mix_threshold`).
    pub mix_threshold: f64,
    /// Hard safety cap on total TT entries per solve call (0 = unlimited).
    pub max_tt_entries: usize,
    /// Base deterministic seed.
    pub seed: u64,
}

impl Default for NashOracleConfig {
    fn default() -> Self {
        Self {
            depth: 2,
            k_init_root: 8,
            k_max_root: 48,
            k_init_inner: 4,
            k_max_inner: 16,
            refine_batch: 4,
            eps_root: 0.015,
            eps_inner: 0.035,
            z_conf: 1.5,
            hp_buckets: 32,
            use_interior_mask: true,
            endgame_rollouts: 4,
            mix_threshold: 1e-3,
            max_tt_entries: 500_000,
            seed: 0x5EED_A100_0001,
        }
    }
}

impl NashOracleConfig {
    pub fn preset_for_depth(depth: u8) -> Self {
        match depth {
            0 => Self {
                depth: 0,
                ..Default::default()
            },
            1 => Self {
                depth: 1,
                k_init_root: 12,
                k_max_root: 64,
                eps_root: 0.012,
                ..Default::default()
            },
            2 => Self {
                depth: 2,
                k_init_root: 10,
                k_max_root: 48,
                k_init_inner: 6,
                k_max_inner: 24,
                eps_root: 0.015,
                eps_inner: 0.025,
                ..Default::default()
            },
            3 => Self {
                depth: 3,
                k_init_root: 8,
                k_max_root: 32,
                k_init_inner: 4,
                k_max_inner: 16,
                eps_root: 0.02,
                eps_inner: 0.03,
                ..Default::default()
            },
            _ => Self {
                depth,
                k_init_root: 6,
                k_max_root: 24,
                k_init_inner: 4,
                k_max_inner: 12,
                eps_root: 0.025,
                eps_inner: 0.035,
                ..Default::default()
            },
        }
    }
}

/// Diagnostic counters for one `NashOracle` solve.
#[derive(Clone, Debug, Default)]
pub struct NashOracleStats {
    pub nodes_solved: u64,
    pub tt_hits: u64,
    pub step_calls: u64,
    pub leaf_evals: u64,
    pub lp_solves: u64,
    pub pruned_actions: u64,
}

/// Root equilibrium result (Side 0 win probability in `[0, 1]`).
#[derive(Clone, Debug)]
pub struct NashRootSolution {
    /// Sound-ish empirical lower bound on Side 0 Nash value.
    pub v_lo: f64,
    /// Point estimate of Side 0 Nash value from midpoint payoff matrix.
    pub v_mid: f64,
    /// Sound-ish empirical upper bound on Side 0 Nash value.
    pub v_hi: f64,
    /// Raw depth-0 leaf value (`CF-V_net` / endgame eval) at the root for bias auditing.
    pub leaf_v0: f64,
    /// Legal (post-mask) compact action codes per side.
    pub compact_acts: [Vec<u8>; 2],
    /// Equilibrium mixed strategies `[p0, p1]` aligned with `compact_acts`.
    pub strategies: [Vec<f64>; 2],
    /// Decoded `(SearchChoice, prob)` distributions per side (filtered by `mix_threshold`).
    pub policy: [Vec<(SearchChoice, f64)>; 2],
    /// Estimated midpoint payoff matrix (row-major `n0 x n1`, Side 0 perspective).
    pub matrix_mid: Vec<f64>,
    /// Per-cell sample counts (row-major `n0 x n1`).
    pub matrix_n: Vec<u32>,
    pub stats: NashOracleStats,
}

impl NashRootSolution {
    pub fn width(&self) -> f64 {
        (self.v_hi - self.v_lo).max(0.0)
    }

    /// Sample a `SearchChoice` for `side` from the root Nash policy.
    pub fn sample_choice(&self, side: usize, rng: &mut SplitMix64) -> Option<SearchChoice> {
        let pol = &self.policy[side];
        if pol.is_empty() {
            return None;
        }
        if pol.len() == 1 {
            return Some(pol[0].0);
        }
        let u = rng.next_f64();
        let mut acc = 0.0;
        for &(ch, p) in pol {
            acc += p;
            if u <= acc {
                return Some(ch);
            }
        }
        Some(pol.last().unwrap().0)
    }
}

#[derive(Clone, Copy, Default)]
struct CellAcc {
    n: u32,
    sum_lo: f64,
    sum_mid: f64,
    sum_hi: f64,
    sum_sq_mid: f64,
}

impl CellAcc {
    #[inline]
    fn add(&mut self, lo: f64, mid: f64, hi: f64) {
        self.n += 1;
        self.sum_lo += lo;
        self.sum_mid += mid;
        self.sum_hi += hi;
        self.sum_sq_mid += mid * mid;
    }

    #[inline]
    fn bounds(&self, z: f64) -> (f64, f64, f64) {
        if self.n == 0 {
            return (0.0, 0.5, 1.0);
        }
        let nf = f64::from(self.n);
        let mean_lo = self.sum_lo / nf;
        let mean_mid = self.sum_mid / nf;
        let mean_hi = self.sum_hi / nf;
        let var = (self.sum_sq_mid / nf - mean_mid * mean_mid).max(0.0);
        // Empirical-Bernstein style sampling half-width; combines with child interval
        // half-widths in quadrature (child sampling errors across draws are independent)
        // so uncertainty does not explode linearly across plies.
        let r_samp = z * ((var + 2e-5) / nf).sqrt() + (0.04 * z / nf);
        let child_lo_gap = (mean_mid - mean_lo).max(0.0);
        let child_hi_gap = (mean_hi - mean_mid).max(0.0);
        let r_lo = (r_samp * r_samp + child_lo_gap * child_lo_gap).sqrt();
        let r_hi = (r_samp * r_samp + child_hi_gap * child_hi_gap).sqrt();
        let lo = (mean_mid - r_lo).clamp(0.0, 1.0);
        let hi = (mean_mid + r_hi).clamp(0.0, 1.0);
        (lo.min(mean_mid), mean_mid.clamp(0.0, 1.0), hi.max(mean_mid))
    }
}

#[derive(Clone, Copy)]
struct CachedVal {
    lo: f64,
    mid: f64,
    hi: f64,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn cell_sample_seed(base_seed: u64, state_key: u64, a0: u8, a1: u8, sample_idx: u32) -> u64 {
    let mix = base_seed
        ^ state_key.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((u64::from(a0) << 8) | u64::from(a1)).wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ u64::from(sample_idx).wrapping_mul(0x94D0_49BB_1331_11EB);
    let s = splitmix64(mix);
    if s == 0 { 1 } else { s }
}

/// Reusable Stage A solver workspace (persists transposition table across calls for the
/// same match if desired, or cleared per decision).
pub struct NashOracle {
    pub cfg: NashOracleConfig,
    tt: FxHashMap<(u64, u8), CachedVal>,
    leaf_tt: FxHashMap<u64, f64>,
    playout: Playout,
    rollout_rules: RolloutRules,
    stats: NashOracleStats,
}

impl NashOracle {
    pub fn new(cfg: NashOracleConfig) -> Self {
        Self {
            cfg,
            tt: FxHashMap::default(),
            leaf_tt: FxHashMap::default(),
            playout: Playout::heavy(),
            rollout_rules: RolloutRules {
                perish_combo: true,
                baton_pass: true,
                settlement: LeafSettlementMode::CfValuePuct,
            },
            stats: NashOracleStats::default(),
        }
    }

    pub fn clear_cache(&mut self) {
        self.tt.clear();
        self.leaf_tt.clear();
    }

    /// Solve the full multi-turn simultaneous-move Nash equilibrium from a `Battle` state.
    pub fn solve_battle(&mut self, battle: &Battle, dex: &Dex) -> NashRootSolution {
        let (table, cb) = CompactBattle::from_battle(battle, dex);
        let tc = TempoMatchCache::build(&cb, &table);
        let party0 = battle.sides[0].party.as_slice();
        let party1 = battle.sides[1].party.as_slice();
        self.solve_compact(&cb, &table, &tc, dex, [party0, party1])
    }

    /// Solve from a `CompactBattle` directly (zero `Battle` conversion overhead).
    pub fn solve_compact(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        dex: &Dex,
        party_orders: [&[u8]; 2],
    ) -> NashRootSolution {
        self.clear_cache();
        self.stats = NashOracleStats::default();

        let leaf_v0 = self.eval_leaf(cb, table, tc, self.cfg.seed ^ 0x1234_5678);

        if let Some(tv) = terminal_value(cb, table) {
            return NashRootSolution {
                v_lo: tv,
                v_mid: tv,
                v_hi: tv,
                leaf_v0,
                compact_acts: [Vec::new(), Vec::new()],
                strategies: [Vec::new(), Vec::new()],
                policy: [Vec::new(), Vec::new()],
                matrix_mid: Vec::new(),
                matrix_n: Vec::new(),
                stats: self.stats.clone(),
            };
        }

        let (acts0, n0) = self.masked_actions(cb, table, 0);
        let (acts1, n1) = self.masked_actions(cb, table, 1);

        if self.cfg.depth == 0 || n0 == 0 || n1 == 0 {
            let mut pol0 = Vec::new();
            let mut pol1 = Vec::new();
            if n0 > 0 {
                if let Some(ch) = cb.decode_action(table, dex, 0, acts0[0], party_orders[0]) {
                    pol0.push((ch, 1.0));
                }
            }
            if n1 > 0 {
                if let Some(ch) = cb.decode_action(table, dex, 1, acts1[0], party_orders[1]) {
                    pol1.push((ch, 1.0));
                }
            }
            return NashRootSolution {
                v_lo: leaf_v0,
                v_mid: leaf_v0,
                v_hi: leaf_v0,
                leaf_v0,
                compact_acts: [acts0[..n0].to_vec(), acts1[..n1].to_vec()],
                strategies: [
                    if n0 > 0 {
                        let mut v = vec![0.0; n0];
                        v[0] = 1.0;
                        v
                    } else {
                        Vec::new()
                    },
                    if n1 > 0 {
                        let mut v = vec![0.0; n1];
                        v[0] = 1.0;
                        v
                    } else {
                        Vec::new()
                    },
                ],
                policy: [pol0, pol1],
                matrix_mid: Vec::new(),
                matrix_n: Vec::new(),
                stats: self.stats.clone(),
            };
        }

        let is_switch = cb.sides[0].request == 2 || cb.sides[1].request == 2;
        let (val, x, y, mat_mid, mat_n) = self.solve_matrix_node(
            cb,
            table,
            tc,
            &acts0[..n0],
            &acts1[..n1],
            self.cfg.depth,
            is_switch,
            0,
            true,
        );

        let pol0 = build_decoded_policy(cb, table, dex, 0, &acts0[..n0], &x, party_orders[0], self.cfg.mix_threshold);
        let pol1 = build_decoded_policy(cb, table, dex, 1, &acts1[..n1], &y, party_orders[1], self.cfg.mix_threshold);

        NashRootSolution {
            v_lo: val.lo,
            v_mid: val.mid,
            v_hi: val.hi,
            leaf_v0,
            compact_acts: [acts0[..n0].to_vec(), acts1[..n1].to_vec()],
            strategies: [x, y],
            policy: [pol0, pol1],
            matrix_mid: mat_mid,
            matrix_n: mat_n,
            stats: self.stats.clone(),
        }
    }

    /// Evaluate the multi-turn Nash continuation value of a `CompactBattle` state
    /// at `rem_depth` without decoding choices (useful as a `depth >= 1` continuation oracle).
    pub fn evaluate_value(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        rem_depth: u8,
    ) -> (f64, f64, f64) {
        let v = self.solve_value_node(cb, table, tc, rem_depth, 0);
        (v.lo, v.mid, v.hi)
    }

    #[inline]
    fn masked_actions(&self, cb: &CompactBattle, table: &MatchTable, side: usize) -> ([u8; 7], usize) {
        let mut raw = [0u8; 7];
        let n_raw = cb.legal_actions(table, side, &mut raw);
        if n_raw <= 1 || !self.cfg.use_interior_mask || cb.sides[side].request != 1 {
            return (raw, n_raw);
        }
        let mask = compact_interior_noop_mask(cb, table, side, &raw, n_raw);
        if mask == 0 {
            return (raw, n_raw);
        }
        let mut out = [0u8; 7];
        let mut n = 0;
        for i in 0..n_raw {
            if (mask & (1u8 << i)) == 0 {
                out[n] = raw[i];
                n += 1;
            }
        }
        if n == 0 {
            (raw, n_raw)
        } else {
            (out, n)
        }
    }

    #[inline]
    fn eval_leaf(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        seed: u64,
    ) -> f64 {
        if let Some(tv) = terminal_value(cb, table) {
            return tv;
        }
        let omit_qc = !cb.quick_claw_observable(table);
        let key = cb.search_key(table, self.cfg.hp_buckets, omit_qc);
        if let Some(&v) = self.leaf_tt.get(&key) {
            self.stats.tt_hits += 1;
            return v;
        }
        self.stats.leaf_evals += 1;

        let alive_sum = cb.sides[0].alive_mask.count_ones() + cb.sides[1].alive_mask.count_ones();
        let v = if alive_sum <= 3 && self.cfg.endgame_rollouts > 0 {
            let mut sum = 0.0;
            let k = self.cfg.endgame_rollouts;
            let turn_cap = cb.turn.saturating_add(100);
            for r in 0..k {
                let mut sim = *cb;
                let s = splitmix64(seed ^ key ^ u64::from(r).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                sim.prng_seed = if s == 0 { 1 } else { s };
                let mut rng = SplitMix64::new(sim.prng_seed ^ 0xA5A5_5A5A);
                sum += compact_playout_value(
                    &mut sim,
                    table,
                    &self.playout,
                    turn_cap,
                    &mut rng,
                    self.rollout_rules,
                );
            }
            (sum / f64::from(k)).clamp(0.0, 1.0)
        } else {
            evaluate_cf_value_resolving_switches(cb, table, Some(tc), 1.0)
        };

        if self.cfg.max_tt_entries == 0 || self.leaf_tt.len() < self.cfg.max_tt_entries {
            self.leaf_tt.insert(key, v);
        }
        v
    }

    fn solve_value_node(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        rem_depth: u8,
        switch_depth: u8,
    ) -> CachedVal {
        if let Some(tv) = terminal_value(cb, table) {
            return CachedVal { lo: tv, mid: tv, hi: tv };
        }
        let is_switch = cb.sides[0].request == 2 || cb.sides[1].request == 2;
        if rem_depth == 0 || (is_switch && switch_depth >= 2) {
            let v = self.eval_leaf(cb, table, tc, self.cfg.seed ^ u64::from(cb.turn));
            return CachedVal { lo: v, mid: v, hi: v };
        }

        let omit_qc = !cb.quick_claw_observable(table);
        let skey = cb.search_key(table, self.cfg.hp_buckets, omit_qc);
        let tt_key = (skey, rem_depth);
        if let Some(&cached) = self.tt.get(&tt_key) {
            self.stats.tt_hits += 1;
            return cached;
        }

        let (acts0, n0) = self.masked_actions(cb, table, 0);
        let (acts1, n1) = self.masked_actions(cb, table, 1);
        if n0 == 0 || n1 == 0 {
            let v = self.eval_leaf(cb, table, tc, self.cfg.seed ^ skey);
            return CachedVal { lo: v, mid: v, hi: v };
        }

        let (val, _, _, _, _) = self.solve_matrix_node(
            cb,
            table,
            tc,
            &acts0[..n0],
            &acts1[..n1],
            rem_depth,
            is_switch,
            switch_depth,
            false,
        );
        if self.cfg.max_tt_entries == 0 || self.tt.len() < self.cfg.max_tt_entries {
            self.tt.insert(tt_key, val);
        }
        val
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_matrix_node(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        acts0: &[u8],
        acts1: &[u8],
        rem_depth: u8,
        is_switch: bool,
        switch_depth: u8,
        is_root: bool,
    ) -> (CachedVal, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u32>) {
        self.stats.nodes_solved += 1;
        let n0 = acts0.len();
        let n1 = acts1.len();
        let omit_qc = !cb.quick_claw_observable(table);
        let skey = cb.search_key(table, self.cfg.hp_buckets, omit_qc);

        // Forced switches are deterministic (`step_switch` has no damage rolls/crits), so 1 sample suffices!
        let (k_init, k_max, eps) = if is_switch {
            (1u32, 1u32, 0.0)
        } else if is_root {
            (self.cfg.k_init_root.max(1), self.cfg.k_max_root.max(1), self.cfg.eps_root)
        } else {
            (self.cfg.k_init_inner.max(1), self.cfg.k_max_inner.max(1), self.cfg.eps_inner)
        };
        let next_rem = if is_switch { rem_depth } else { rem_depth.saturating_sub(1) };
        let next_sw = if is_switch { switch_depth + 1 } else { 0 };
        let z = if is_switch { 0.0 } else { self.cfg.z_conf };

        let mut cells = vec![CellAcc::default(); n0 * n1];

        // Initial pass over all cells.
        for i in 0..n0 {
            for j in 0..n1 {
                self.sample_cell(
                    cb,
                    table,
                    tc,
                    skey,
                    acts0[i],
                    acts1[j],
                    next_rem,
                    next_sw,
                    k_init,
                    &mut cells[i * n1 + j],
                );
            }
        }

        // Fast path: 1x1 singleton.
        if n0 == 1 && n1 == 1 {
            let (mut lo, mut mid, mut hi) = cells[0].bounds(z);
            while hi - lo > eps && cells[0].n < k_max {
                let batch = self.cfg.refine_batch.min(k_max - cells[0].n);
                self.sample_cell(cb, table, tc, skey, acts0[0], acts1[0], next_rem, next_sw, batch, &mut cells[0]);
                (lo, mid, hi) = cells[0].bounds(z);
            }
            return (
                CachedVal { lo, mid, hi },
                vec![1.0],
                vec![1.0],
                vec![mid],
                vec![cells[0].n],
            );
        }

        // Fast path: 1-sided max (n1 == 1) or min (n0 == 1).
        if n1 == 1 {
            loop {
                let mut best_i = 0usize;
                let mut best_mid = f64::NEG_INFINITY;
                let mut best_lo = f64::NEG_INFINITY;
                let mut best_hi = f64::NEG_INFINITY;
                let mut best_hi_i = 0usize;
                for i in 0..n0 {
                    let (lo, mid, hi) = cells[i].bounds(z);
                    if mid > best_mid {
                        best_mid = mid;
                        best_i = i;
                    }
                    if lo > best_lo {
                        best_lo = lo;
                    }
                    if hi > best_hi {
                        best_hi = hi;
                        best_hi_i = i;
                    }
                }
                if best_hi - best_lo <= eps {
                    let mut x = vec![0.0; n0];
                    x[best_i] = 1.0;
                    let mat_mid: Vec<f64> = (0..n0).map(|i| cells[i].bounds(z).1).collect();
                    let mat_n: Vec<u32> = cells.iter().map(|c| c.n).collect();
                    return (
                        CachedVal {
                            lo: best_lo.min(best_mid),
                            mid: best_mid,
                            hi: best_hi.max(best_mid),
                        },
                        x,
                        vec![1.0],
                        mat_mid,
                        mat_n,
                    );
                }
                // LUCB 1D: refine leader or most optimistic challenger.
                let mut pick = None;
                let mut best_score = -1.0;
                for i in [best_i, best_hi_i] {
                    if cells[i].n < k_max {
                        let (lo, _, hi) = cells[i].bounds(z);
                        if hi - lo > best_score {
                            best_score = hi - lo;
                            pick = Some(i);
                        }
                    }
                }
                if pick.is_none() {
                    // Fallback: any challenger with hi > best_lo
                    for i in 0..n0 {
                        let (lo, _, hi) = cells[i].bounds(z);
                        if cells[i].n < k_max && hi > best_lo && hi - lo > best_score {
                            best_score = hi - lo;
                            pick = Some(i);
                        }
                    }
                }
                let Some(idx) = pick else {
                    let mut x = vec![0.0; n0];
                    x[best_i] = 1.0;
                    let mat_mid: Vec<f64> = (0..n0).map(|i| cells[i].bounds(z).1).collect();
                    let mat_n: Vec<u32> = cells.iter().map(|c| c.n).collect();
                    return (
                        CachedVal {
                            lo: best_lo.min(best_mid),
                            mid: best_mid,
                            hi: best_hi.max(best_mid),
                        },
                        x,
                        vec![1.0],
                        mat_mid,
                        mat_n,
                    );
                };
                let batch = self.cfg.refine_batch.min(k_max - cells[idx].n);
                self.sample_cell(cb, table, tc, skey, acts0[idx], acts1[0], next_rem, next_sw, batch, &mut cells[idx]);
            }
        }

        if n0 == 1 {
            loop {
                let mut best_j = 0usize;
                let mut best_mid = f64::INFINITY;
                let mut best_lo = f64::INFINITY;
                let mut best_hi = f64::INFINITY;
                let mut best_lo_j = 0usize;
                for j in 0..n1 {
                    let (lo, mid, hi) = cells[j].bounds(z);
                    if mid < best_mid {
                        best_mid = mid;
                        best_j = j;
                    }
                    if lo < best_lo {
                        best_lo = lo;
                        best_lo_j = j;
                    }
                    if hi < best_hi {
                        best_hi = hi;
                    }
                }
                if best_hi - best_lo <= eps {
                    let mut y = vec![0.0; n1];
                    y[best_j] = 1.0;
                    let mat_mid: Vec<f64> = (0..n1).map(|j| cells[j].bounds(z).1).collect();
                    let mat_n: Vec<u32> = cells.iter().map(|c| c.n).collect();
                    return (
                        CachedVal {
                            lo: best_lo.min(best_mid),
                            mid: best_mid,
                            hi: best_hi.max(best_mid),
                        },
                        vec![1.0],
                        y,
                        mat_mid,
                        mat_n,
                    );
                }
                let mut pick = None;
                let mut best_score = -1.0;
                for j in [best_j, best_lo_j] {
                    if cells[j].n < k_max {
                        let (lo, _, hi) = cells[j].bounds(z);
                        if hi - lo > best_score {
                            best_score = hi - lo;
                            pick = Some(j);
                        }
                    }
                }
                if pick.is_none() {
                    for j in 0..n1 {
                        let (lo, _, hi) = cells[j].bounds(z);
                        if cells[j].n < k_max && lo < best_hi && hi - lo > best_score {
                            best_score = hi - lo;
                            pick = Some(j);
                        }
                    }
                }
                let Some(idx) = pick else {
                    let mut y = vec![0.0; n1];
                    y[best_j] = 1.0;
                    let mat_mid: Vec<f64> = (0..n1).map(|j| cells[j].bounds(z).1).collect();
                    let mat_n: Vec<u32> = cells.iter().map(|c| c.n).collect();
                    return (
                        CachedVal {
                            lo: best_lo.min(best_mid),
                            mid: best_mid,
                            hi: best_hi.max(best_mid),
                        },
                        vec![1.0],
                        y,
                        mat_mid,
                        mat_n,
                    );
                };
                let batch = self.cfg.refine_batch.min(k_max - cells[idx].n);
                self.sample_cell(cb, table, tc, skey, acts0[0], acts1[idx], next_rem, next_sw, batch, &mut cells[idx]);
            }
        }

        // General n0 >= 2 && n1 >= 2 simultaneous-move matrix game:
        // Iterative Empirical-Bernstein LUCB-Matrix-LP with pointwise dominance pruning.
        let mut alive_r: Vec<usize> = (0..n0).collect();
        let mut alive_c: Vec<usize> = (0..n1).collect();
        let mut lo_buf = [0.0f64; 49];
        let mut mid_buf = [0.0f64; 49];
        let mut hi_buf = [0.0f64; 49];
        let mut x_lo = [0.0f64; 7];
        let mut y_lo = [0.0f64; 7];
        let mut x_mid = [0.0f64; 7];
        let mut y_mid = [0.0f64; 7];
        let mut x_hi = [0.0f64; 7];
        let mut y_hi = [0.0f64; 7];

        loop {
            let mr = alive_r.len();
            let mc = alive_c.len();
            for (ri, &i) in alive_r.iter().enumerate() {
                for (cj, &j) in alive_c.iter().enumerate() {
                    let (lo, mid, hi) = cells[i * n1 + j].bounds(z);
                    lo_buf[ri * mc + cj] = lo;
                    mid_buf[ri * mc + cj] = mid;
                    hi_buf[ri * mc + cj] = hi;
                }
            }

            let (v_lo, v_mid, v_hi) = if mr == 1 && mc == 1 {
                x_lo[0] = 1.0;
                y_lo[0] = 1.0;
                x_mid[0] = 1.0;
                y_mid[0] = 1.0;
                x_hi[0] = 1.0;
                y_hi[0] = 1.0;
                (lo_buf[0], mid_buf[0], hi_buf[0])
            } else if mr == 1 {
                x_lo[0] = 1.0;
                x_mid[0] = 1.0;
                x_hi[0] = 1.0;
                let (j_lo, vl) = argmin_slice(&lo_buf[..mc]);
                let (j_mid, vm) = argmin_slice(&mid_buf[..mc]);
                let (j_hi, vh) = argmin_slice(&hi_buf[..mc]);
                y_lo[..mc].fill(0.0);
                y_mid[..mc].fill(0.0);
                y_hi[..mc].fill(0.0);
                y_lo[j_lo] = 1.0;
                y_mid[j_mid] = 1.0;
                y_hi[j_hi] = 1.0;
                (vl, vm, vh)
            } else if mc == 1 {
                y_lo[0] = 1.0;
                y_mid[0] = 1.0;
                y_hi[0] = 1.0;
                let (i_lo, vl) = argmax_slice(&lo_buf[..mr]);
                let (i_mid, vm) = argmax_slice(&mid_buf[..mr]);
                let (i_hi, vh) = argmax_slice(&hi_buf[..mr]);
                x_lo[..mr].fill(0.0);
                x_mid[..mr].fill(0.0);
                x_hi[..mr].fill(0.0);
                x_lo[i_lo] = 1.0;
                x_mid[i_mid] = 1.0;
                x_hi[i_hi] = 1.0;
                (vl, vm, vh)
            } else {
                let (vl, _) = solve_matrix_into(&lo_buf[..mr * mc], mr, mc, &mut x_lo[..mr], &mut y_lo[..mc]);
                let (vm, _) = solve_matrix_into(&mid_buf[..mr * mc], mr, mc, &mut x_mid[..mr], &mut y_mid[..mc]);
                let (vh, _) = solve_matrix_into(&hi_buf[..mr * mc], mr, mc, &mut x_hi[..mr], &mut y_hi[..mc]);
                self.stats.lp_solves += 3;
                (vl, vm, vh)
            };

            let v_lo = v_lo.min(v_mid).clamp(0.0, 1.0);
            let v_hi = v_hi.max(v_mid).clamp(0.0, 1.0);

            // Pointwise dominance pruning on `L`/`U` (sound against the confidence bounds).
            let mut pruned_any = false;
            if mr > 1 {
                let mut keep_r = Vec::with_capacity(mr);
                for ri in 0..mr {
                    let row_max_u = (0..mc)
                        .map(|cj| hi_buf[ri * mc + cj])
                        .fold(f64::NEG_INFINITY, f64::max);
                    if row_max_u < v_lo - 1e-9 {
                        pruned_any = true;
                        self.stats.pruned_actions += 1;
                        continue;
                    }
                    let dominated = (0..mr).any(|rk| {
                        rk != ri
                            && (0..mc).all(|cj| hi_buf[ri * mc + cj] < lo_buf[rk * mc + cj] - 1e-9)
                    });
                    if dominated {
                        pruned_any = true;
                        self.stats.pruned_actions += 1;
                    } else {
                        keep_r.push(alive_r[ri]);
                    }
                }
                if !keep_r.is_empty() && keep_r.len() < alive_r.len() {
                    alive_r = keep_r;
                }
            }
            if mc > 1 {
                let mut keep_c = Vec::with_capacity(mc);
                for cj in 0..mc {
                    let col_min_l = (0..mr)
                        .map(|ri| lo_buf[ri * mc + cj])
                        .fold(f64::INFINITY, f64::min);
                    if col_min_l > v_hi + 1e-9 {
                        pruned_any = true;
                        self.stats.pruned_actions += 1;
                        continue;
                    }
                    let dominated = (0..mc).any(|ck| {
                        ck != cj
                            && (0..mr).all(|ri| lo_buf[ri * mc + cj] > hi_buf[ri * mc + ck] + 1e-9)
                    });
                    if dominated {
                        pruned_any = true;
                        self.stats.pruned_actions += 1;
                    } else {
                        keep_c.push(alive_c[cj]);
                    }
                }
                if !keep_c.is_empty() && keep_c.len() < alive_c.len() {
                    alive_c = keep_c;
                }
            }
            if pruned_any {
                continue;
            }

            if v_hi - v_lo <= eps || k_max <= k_init {
                return finish_matrix_solution(
                    n0,
                    n1,
                    &alive_r,
                    &alive_c,
                    &x_mid[..mr],
                    &y_mid[..mc],
                    &cells,
                    z,
                    CachedVal { lo: v_lo, mid: v_mid, hi: v_hi },
                );
            }

            // LUCB-Nash cell selection:
            // Pick the highest-impact under-sampled cell across:
            // 1) LP support `(x_mid, y_mid)` and `(x_hi, y_hi)` / `(x_lo, y_lo)`
            // 2) Optimistic deviating row BR `i_br` against `y_mid`
            // 3) Optimistic deviating col BR `j_br` against `x_mid`
            let mut i_br = 0usize;
            let mut best_br_r = f64::NEG_INFINITY;
            for ri in 0..mr {
                let mut val = 0.0;
                for cj in 0..mc {
                    val += hi_buf[ri * mc + cj] * y_mid[cj];
                }
                if val > best_br_r {
                    best_br_r = val;
                    i_br = ri;
                }
            }
            let mut j_br = 0usize;
            let mut best_br_c = f64::INFINITY;
            for cj in 0..mc {
                let mut val = 0.0;
                for ri in 0..mr {
                    val += x_mid[ri] * lo_buf[ri * mc + cj];
                }
                if val < best_br_c {
                    best_br_c = val;
                    j_br = cj;
                }
            }

            let mut best_cell: Option<(usize, usize)> = None;
            let mut best_score = 0.0f64;
            for ri in 0..mr {
                for cj in 0..mc {
                    let i = alive_r[ri];
                    let j = alive_c[cj];
                    if cells[i * n1 + j].n >= k_max {
                        continue;
                    }
                    let w = (hi_buf[ri * mc + cj] - lo_buf[ri * mc + cj]).max(0.0);
                    if w <= 1e-9 {
                        continue;
                    }
                    let w_sup = (x_mid[ri] * y_mid[cj])
                        .max(0.75 * x_lo[ri] * y_hi[cj])
                        .max(0.75 * x_hi[ri] * y_lo[cj]);
                    let w_br_r = if ri == i_br { 0.85 * y_mid[cj] } else { 0.0 };
                    let w_br_c = if cj == j_br { 0.85 * x_mid[ri] } else { 0.0 };
                    let weight = w_sup.max(w_br_r).max(w_br_c);
                    let score = weight * w;
                    if score > best_score {
                        best_score = score;
                        best_cell = Some((i, j));
                    }
                }
            }

            let Some((pi, pj)) = best_cell else {
                return finish_matrix_solution(
                    n0,
                    n1,
                    &alive_r,
                    &alive_c,
                    &x_mid[..mr],
                    &y_mid[..mc],
                    &cells,
                    z,
                    CachedVal { lo: v_lo, mid: v_mid, hi: v_hi },
                );
            };

            let batch = self.cfg.refine_batch.min(k_max - cells[pi * n1 + pj].n);
            self.sample_cell(
                cb,
                table,
                tc,
                skey,
                acts0[pi],
                acts1[pj],
                next_rem,
                next_sw,
                batch,
                &mut cells[pi * n1 + pj],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_cell(
        &mut self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        skey: u64,
        a0: u8,
        a1: u8,
        next_rem: u8,
        next_sw: u8,
        count: u32,
        acc: &mut CellAcc,
    ) {
        let start_idx = acc.n;
        for k in 0..count {
            let mut next = *cb;
            next.prng_seed = cell_sample_seed(self.cfg.seed, skey, a0, a1, start_idx + k);
            next.apply_actions(table, [a0, a1]);
            self.stats.step_calls += 1;
            let cv = self.solve_value_node(&next, table, tc, next_rem, next_sw);
            acc.add(cv.lo, cv.mid, cv.hi);
        }
    }
}

#[inline]
fn terminal_value(cb: &CompactBattle, table: &MatchTable) -> Option<f64> {
    if cb.outcome != 0 {
        return Some(match cb.outcome {
            1 => 1.0,
            2 => 0.0,
            _ => 0.5,
        });
    }
    compact_turn_limit_outcome(cb, table)
}

#[inline]
fn argmin_slice(s: &[f64]) -> (usize, f64) {
    let mut best_i = 0;
    let mut best_v = f64::INFINITY;
    for (i, &v) in s.iter().enumerate() {
        if v < best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

#[inline]
fn argmax_slice(s: &[f64]) -> (usize, f64) {
    let mut best_i = 0;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in s.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

#[allow(clippy::too_many_arguments)]
fn finish_matrix_solution(
    n0: usize,
    n1: usize,
    alive_r: &[usize],
    alive_c: &[usize],
    x_sub: &[f64],
    y_sub: &[f64],
    cells: &[CellAcc],
    z: f64,
    val: CachedVal,
) -> (CachedVal, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u32>) {
    let mut x = vec![0.0; n0];
    let mut y = vec![0.0; n1];
    let sx: f64 = x_sub.iter().sum();
    let sy: f64 = y_sub.iter().sum();
    for (&i, &p) in alive_r.iter().zip(x_sub.iter()) {
        x[i] = if sx > 1e-12 { p / sx } else { 1.0 / alive_r.len() as f64 };
    }
    for (&j, &p) in alive_c.iter().zip(y_sub.iter()) {
        y[j] = if sy > 1e-12 { p / sy } else { 1.0 / alive_c.len() as f64 };
    }
    let mat_mid: Vec<f64> = cells.iter().map(|c| c.bounds(z).1).collect();
    let mat_n: Vec<u32> = cells.iter().map(|c| c.n).collect();
    (val, x, y, mat_mid, mat_n)
}

#[allow(clippy::too_many_arguments)]
fn build_decoded_policy(
    cb: &CompactBattle,
    table: &MatchTable,
    dex: &Dex,
    side: usize,
    acts: &[u8],
    probs: &[f64],
    party_order: &[u8],
    threshold: f64,
) -> Vec<(SearchChoice, f64)> {
    let mut raw: Vec<(SearchChoice, f64)> = Vec::new();
    for (&a, &p) in acts.iter().zip(probs.iter()) {
        if p >= threshold {
            if let Some(ch) = cb.decode_action(table, dex, side, a, party_order) {
                raw.push((ch, p));
            }
        }
    }
    if raw.is_empty() && !acts.is_empty() {
        let (best_i, _) = argmax_slice(probs);
        if let Some(ch) = cb.decode_action(table, dex, side, acts[best_i], party_order) {
            raw.push((ch, 1.0));
        }
    }
    let s: f64 = raw.iter().map(|&(_, p)| p).sum();
    if s > 1e-12 {
        for (_, p) in &mut raw {
            *p /= s;
        }
    }
    raw
}

// =========================================================================
// Mode 2: Anytime Recursive Double-Oracle Matrix-LP Tree Search (`NashTree`)
// =========================================================================

/// Configuration for Mode 2 (`NashTree`): Anytime Hybrid PUCT -> Recursive Double-Oracle
/// Matrix-LP Tree Search.
///
/// Deep low-visit frontier nodes (`n_tot < lp_min_visits`) run fast `P_net` PUCT + pure MC
/// backup (zero Winner's Curse, deep tactical horizon on forcing lines/endgames). Once a node
/// matures (`n_tot >= lp_min_visits`, and root immediately), it promotes to a Double-Oracle
/// Matrix-LP node that backs up exact `solve_matrix_into` Nash values over fresh child values.
#[derive(Clone, Debug)]
pub struct NashTreeConfig {
    /// Total tree iterations per decision.
    pub iterations: u32,
    /// Exploration constant `c` for cell UCB/LCB deviation bounds on promoted LP nodes.
    pub c_exp: f64,
    /// `P_net` PUCT constant on interior nodes (`1.0` matches production `smmcts.rs`).
    pub c_puct: f64,
    /// First-Play Urgency reduction on interior `P_net` PUCT (`0.09` matches `smmcts.rs`).
    pub fpu_red: f64,
    /// Visit threshold before an interior node promotes from `P_net` PUCT to Matrix-LP
    /// (`0` = promote immediately on visit 1; `64` default avoids low-visit LP Winner's Curse).
    pub lp_min_visits: u32,
    /// Root LCB purification margin: only emit a mixed strategy if `v_lp > best_pure + mix_margin`.
    pub mix_margin: f64,
    /// Minimum probability mass kept in a purified root mixture.
    pub mix_threshold: f64,
    /// HP bucketing granularity for `CompactBattle::search_key` (`0` = exact HP).
    pub hp_buckets: i64,
    /// Whether to apply `compact_interior_noop_mask` on normal simultaneous turns.
    pub use_interior_mask: bool,
    /// Hard per-iteration depth guard.
    pub max_depth: u16,
    /// Base deterministic seed.
    pub seed: u64,
}

impl Default for NashTreeConfig {
    fn default() -> Self {
        Self {
            iterations: 27_000,
            c_exp: 0.4,
            c_puct: 1.0,
            fpu_red: 0.09,
            lp_min_visits: 64,
            mix_margin: 0.01,
            mix_threshold: 0.01,
            hp_buckets: 16,
            use_interior_mask: true,
            max_depth: 64,
            seed: 0x5EED_A200_0001,
        }
    }
}

#[derive(Clone, Default)]
struct TreeCell {
    n: u32,
    direct_w: f64,
    edges: SmallVec<[(u32, u32); 3]>,
    q_cache: f64,
}

struct TreeNode {
    acts: [[u8; 7]; 2],
    len: [u8; 2],
    priors: [[f32; 7]; 2],
    priors_ready: bool,
    is_terminal: bool,
    leaf_v: f64,
    /// Total visits and pure-MC return sum (side-0 perspective) for frontier PUCT phase.
    n_tot: u32,
    mc_w: f64,
    side_n: [[u32; 7]; 2],
    side_w: [[f64; 7]; 2],
    /// Promoted Matrix-LP state (allocated lazily once `n_tot >= lp_min_visits`, or at root).
    promoted: bool,
    lp_n: u32,
    v_lp: f64,
    x_lp: [f64; 7],
    y_lp: [f64; 7],
    adm_r: u8,
    adm_c: u8,
    cells: Vec<TreeCell>,
}

impl TreeNode {
    fn new_leaf(
        cb: &CompactBattle,
        table: &MatchTable,
        leaf_v: f64,
        is_terminal: bool,
        use_mask: bool,
    ) -> Self {
        let mut acts = [[0u8; 7]; 2];
        let mut len = [0u8; 2];
        if !is_terminal {
            for s in 0..2 {
                let mut raw = [0u8; 7];
                let n_raw = cb.legal_actions(table, s, &mut raw);
                if n_raw > 1 && use_mask && cb.sides[s].request == 1 {
                    let mask = compact_interior_noop_mask(cb, table, s, &raw, n_raw);
                    if mask != 0 {
                        let mut k = 0;
                        for i in 0..n_raw {
                            if (mask & (1u8 << i)) == 0 {
                                acts[s][k] = raw[i];
                                k += 1;
                            }
                        }
                        if k > 0 {
                            len[s] = k as u8;
                            continue;
                        }
                    }
                }
                acts[s][..n_raw].copy_from_slice(&raw[..n_raw]);
                len[s] = n_raw as u8;
            }
        }
        Self {
            acts,
            len,
            priors: [[0.0; 7]; 2],
            priors_ready: false,
            is_terminal,
            leaf_v,
            n_tot: 0,
            mc_w: 0.0,
            side_n: [[0; 7]; 2],
            side_w: [[0.0; 7]; 2],
            promoted: false,
            lp_n: 0,
            v_lp: leaf_v,
            x_lp: [0.0; 7],
            y_lp: [0.0; 7],
            adm_r: 0,
            adm_c: 0,
            cells: Vec::new(),
        }
    }

    /// Value exported to parent cells: pure MC mean while immature, smoothly blending to
    /// exact Matrix-LP value `v_lp` once promoted and populated.
    #[inline]
    fn exported_v(&self) -> f64 {
        if self.n_tot == 0 {
            return self.leaf_v;
        }
        let mc_mean = self.mc_w / f64::from(self.n_tot);
        if !self.promoted || self.lp_n == 0 || self.adm_r == 0 || self.adm_c == 0 {
            return mc_mean;
        }
        let w_lp = f64::from(self.lp_n) / (f64::from(self.lp_n) + 32.0);
        ((1.0 - w_lp) * mc_mean + w_lp * self.v_lp).clamp(0.0, 1.0)
    }

    #[inline]
    fn ensure_priors(&mut self, cb: &CompactBattle, table: &MatchTable, tc: &TempoMatchCache, at_root: bool) {
        if self.priors_ready {
            return;
        }
        self.priors_ready = true;
        let n0 = self.len[0] as usize;
        let n1 = self.len[1] as usize;
        if at_root || cb.sides[0].request != 1 || cb.sides[1].request != 1 || (n0 <= 1 && n1 <= 1) {
            for s in 0..2 {
                let k = self.len[s] as usize;
                if k > 0 {
                    let u = 1.0 / (k as f32);
                    for i in 0..k {
                        self.priors[s][i] = u;
                    }
                }
            }
        } else {
            let ((p0, _), (p1, _)) = policy_priors_both(
                cb,
                table,
                Some(tc),
                &self.acts[0][..n0],
                n0,
                &self.acts[1][..n1],
                n1,
                0.02,
            );
            self.priors[0] = p0;
            self.priors[1] = p1;
        }
    }

    #[inline]
    fn maybe_promote(&mut self, at_root: bool, lp_min_visits: u32) {
        if self.promoted {
            return;
        }
        let n0 = self.len[0] as usize;
        let n1 = self.len[1] as usize;
        if n0 == 0 || n1 == 0 {
            return;
        }
        if at_root || self.n_tot >= lp_min_visits {
            self.promoted = true;
            if self.cells.is_empty() {
                self.cells = vec![TreeCell::default(); n0 * n1];
            }
            if self.n_tot > 0 {
                self.v_lp = self.mc_w / f64::from(self.n_tot);
            }
        }
    }

    #[inline]
    fn select_puct_side(&self, side: usize, c_puct: f64, fpu_red: f64) -> usize {
        let k = self.len[side] as usize;
        if k <= 1 {
            return 0;
        }
        let n_tot = self.n_tot;
        let r_bar = if n_tot > 0 {
            let m0 = self.mc_w / f64::from(n_tot);
            if side == 0 { m0 } else { 1.0 - m0 }
        } else {
            if side == 0 { self.leaf_v } else { 1.0 - self.leaf_v }
        };
        let fpu = (r_bar - fpu_red).clamp(0.01, 0.99);
        let sqrt_n = f64::from(n_tot.max(1)).sqrt();
        let mut best_i = 0usize;
        let mut best_u = f64::NEG_INFINITY;
        for i in 0..k {
            let ni = self.side_n[side][i];
            let q = if ni == 0 {
                fpu
            } else {
                self.side_w[side][i] / f64::from(ni)
            };
            let u = q + c_puct * f64::from(self.priors[side][i]) * sqrt_n / (1.0 + f64::from(ni));
            if u > best_u {
                best_u = u;
                best_i = i;
            }
        }
        best_i
    }

    #[inline]
    fn select_joint(&self, cfg: &NashTreeConfig, at_root: bool) -> (usize, usize) {
        let n0 = self.len[0] as usize;
        let n1 = self.len[1] as usize;
        if n0 == 1 && n1 == 1 {
            return (0, 0);
        }
        if !self.promoted {
            return (
                self.select_puct_side(0, cfg.c_puct, cfg.fpu_red),
                self.select_puct_side(1, cfg.c_puct, cfg.fpu_red),
            );
        }

        // First post-promotion visit: anchor the 1x1 initial active subgame on the current
        // PUCT/prior leaders (so we immediately start on the best PV cell!).
        if self.lp_n == 0 || self.adm_r == 0 || self.adm_c == 0 {
            let i0 = if self.n_tot > 0 {
                (0..n0).max_by_key(|&i| self.side_n[0][i]).unwrap_or(0)
            } else if at_root {
                0
            } else {
                (0..n0)
                    .max_by(|&a, &b| self.priors[0][a].total_cmp(&self.priors[0][b]))
                    .unwrap_or(0)
            };
            let j0 = if self.n_tot > 0 {
                (0..n1).max_by_key(|&j| self.side_n[1][j]).unwrap_or(0)
            } else if at_root {
                0
            } else {
                (0..n1)
                    .max_by(|&a, &b| self.priors[1][a].total_cmp(&self.priors[1][b]))
                    .unwrap_or(0)
            };
            return (i0, j0);
        }

        let ln_t = f64::from(self.lp_n.max(2)).ln();

        // 1-sided max (n1 == 1).
        if n1 == 1 {
            let mut best_i = 0;
            let mut best_u = f64::NEG_INFINITY;
            for i in 0..n0 {
                let cell = &self.cells[i];
                let u = if cell.n == 0 {
                    if at_root {
                        1.0
                    } else {
                        (self.v_lp - cfg.fpu_red + cfg.c_puct * f64::from(self.priors[0][i]) * f64::from(self.lp_n).sqrt()).min(1.0)
                    }
                } else {
                    cell.q_cache + cfg.c_exp * (ln_t / f64::from(cell.n)).sqrt()
                };
                if u > best_u {
                    best_u = u;
                    best_i = i;
                }
            }
            return (best_i, 0);
        }

        // 1-sided min (n0 == 1).
        if n0 == 1 {
            let mut best_j = 0;
            let mut best_l = f64::INFINITY;
            for j in 0..n1 {
                let cell = &self.cells[j];
                let l = if cell.n == 0 {
                    if at_root {
                        0.0
                    } else {
                        (self.v_lp + cfg.fpu_red - cfg.c_puct * f64::from(self.priors[1][j]) * f64::from(self.lp_n).sqrt()).max(0.0)
                    }
                } else {
                    cell.q_cache - cfg.c_exp * (ln_t / f64::from(cell.n)).sqrt()
                };
                if l < best_l {
                    best_l = l;
                    best_j = j;
                }
            }
            return (0, best_j);
        }

        // General simultaneous-move Double-Oracle Nash-UCB selection:
        // At `depth == 0` (root), unvisited moves are prior-free optimistic so every legal
        // action is checked; at `depth >= 1` (interior), unvisited moves use pessimistic
        // `P_net` FPU so low-prior trash moves do NOT flood interior matrices before deep PV search!
        let sqrt_lp = f64::from(self.lp_n.max(1)).sqrt();
        let unvis_u_r = |i: usize| -> f64 {
            if at_root {
                (self.v_lp + 0.35).min(1.0)
            } else {
                (self.v_lp - cfg.fpu_red + cfg.c_puct * f64::from(self.priors[0][i]) * sqrt_lp * 0.25)
                    .clamp(0.0, 1.0)
            }
        };
        let unvis_l_c = |j: usize| -> f64 {
            if at_root {
                (self.v_lp - 0.35).max(0.0)
            } else {
                (self.v_lp + cfg.fpu_red - cfg.c_puct * f64::from(self.priors[1][j]) * sqrt_lp * 0.25)
                    .clamp(0.0, 1.0)
            }
        };

        let mut i_br = 0usize;
        let mut best_row_u = f64::NEG_INFINITY;
        for i in 0..n0 {
            let mut acc = 0.0;
            for j in 0..n1 {
                let yj = self.y_lp[j];
                if yj <= 1e-9 {
                    continue;
                }
                let c = &self.cells[i * n1 + j];
                let u = if c.n == 0 {
                    unvis_u_r(i)
                } else {
                    (c.q_cache + cfg.c_exp * (ln_t / f64::from(c.n)).sqrt()).min(1.0)
                };
                acc += yj * u;
            }
            if acc > best_row_u {
                best_row_u = acc;
                i_br = i;
            }
        }

        let mut j_br = 0usize;
        let mut best_col_l = f64::INFINITY;
        for j in 0..n1 {
            let mut acc = 0.0;
            for i in 0..n0 {
                let xi = self.x_lp[i];
                if xi <= 1e-9 {
                    continue;
                }
                let c = &self.cells[i * n1 + j];
                let l = if c.n == 0 {
                    unvis_l_c(j)
                } else {
                    (c.q_cache - cfg.c_exp * (ln_t / f64::from(c.n)).sqrt()).max(0.0)
                };
                acc += xi * l;
            }
            if acc < best_col_l {
                best_col_l = acc;
                j_br = j;
            }
        }

        let r_outside = (self.adm_r & (1u8 << i_br)) == 0 || self.x_lp[i_br] < 1e-3;
        let c_outside = (self.adm_c & (1u8 << j_br)) == 0 || self.y_lp[j_br] < 1e-3;
        let gap_r = if r_outside { best_row_u - self.v_lp } else { -1.0 };
        let gap_c = if c_outside { self.v_lp - best_col_l } else { -1.0 };

        if gap_r > 0.0 || gap_c > 0.0 {
            if gap_r >= gap_c {
                let mut pick_j = 0usize;
                let mut best_sc = f64::NEG_INFINITY;
                for j in 0..n1 {
                    if (self.adm_c & (1u8 << j)) == 0 {
                        continue;
                    }
                    let c = &self.cells[i_br * n1 + j];
                    let sc = if c.n == 0 {
                        1e6 + self.y_lp[j]
                    } else if self.y_lp[j] > 1e-6 {
                        self.y_lp[j] / f64::from(c.n).sqrt()
                    } else {
                        -1.0
                    };
                    if sc > best_sc {
                        best_sc = sc;
                        pick_j = j;
                    }
                }
                return (i_br, pick_j);
            } else {
                let mut pick_i = 0usize;
                let mut best_sc = f64::NEG_INFINITY;
                for i in 0..n0 {
                    if (self.adm_r & (1u8 << i)) == 0 {
                        continue;
                    }
                    let c = &self.cells[i * n1 + j_br];
                    let sc = if c.n == 0 {
                        1e6 + self.x_lp[i]
                    } else if self.x_lp[i] > 1e-6 {
                        self.x_lp[i] / f64::from(c.n).sqrt()
                    } else {
                        -1.0
                    };
                    if sc > best_sc {
                        best_sc = sc;
                        pick_i = i;
                    }
                }
                return (pick_i, j_br);
            }
        }

        // Priority 2: Stratified zero-variance allocation over the active LP support `(x_lp x y_lp)`.
        let mut best_pair = (i_br, j_br);
        let mut best_def = f64::NEG_INFINITY;
        let next_tot = f64::from(self.lp_n + 1);
        for i in 0..n0 {
            if self.x_lp[i] <= 1e-4 {
                continue;
            }
            for j in 0..n1 {
                if self.y_lp[j] <= 1e-4 {
                    continue;
                }
                let def = (self.x_lp[i] * self.y_lp[j]) * next_tot - f64::from(self.cells[i * n1 + j].n);
                if def > best_def {
                    best_def = def;
                    best_pair = (i, j);
                }
            }
        }
        best_pair
    }

    #[inline]
    fn update_admission_and_lp(&mut self, i: usize, j: usize) {
        let n0 = self.len[0] as usize;
        let n1 = self.len[1] as usize;
        if self.adm_r == 0 || self.adm_c == 0 {
            self.adm_r = 1u8 << i;
            self.adm_c = 1u8 << j;
        } else {
            if (self.adm_r & (1u8 << i)) == 0 {
                let all_cols = (0..n1)
                    .filter(|&jc| (self.adm_c & (1u8 << jc)) != 0)
                    .all(|jc| self.cells[i * n1 + jc].n > 0);
                if all_cols {
                    self.adm_r |= 1u8 << i;
                }
            }
            if (self.adm_c & (1u8 << j)) == 0 {
                let all_rows = (0..n0)
                    .filter(|&ir| (self.adm_r & (1u8 << ir)) != 0)
                    .all(|ir| self.cells[ir * n1 + j].n > 0);
                if all_rows {
                    self.adm_c |= 1u8 << j;
                }
            }
        }

        let mut rows = [0usize; 7];
        let mut mr = 0;
        for r in 0..n0 {
            if (self.adm_r & (1u8 << r)) != 0 {
                rows[mr] = r;
                mr += 1;
            }
        }
        let mut cols = [0usize; 7];
        let mut mc = 0;
        for c in 0..n1 {
            if (self.adm_c & (1u8 << c)) != 0 {
                cols[mc] = c;
                mc += 1;
            }
        }
        if mr == 0 || mc == 0 {
            return;
        }
        self.x_lp[..n0].fill(0.0);
        self.y_lp[..n1].fill(0.0);

        if mr == 1 && mc == 1 {
            self.v_lp = self.cells[rows[0] * n1 + cols[0]].q_cache;
            self.x_lp[rows[0]] = 1.0;
            self.y_lp[cols[0]] = 1.0;
            return;
        }
        if mr == 1 {
            let r0 = rows[0];
            let mut best_c = cols[0];
            let mut best_v = f64::INFINITY;
            for &c in &cols[..mc] {
                let q = self.cells[r0 * n1 + c].q_cache;
                if q < best_v {
                    best_v = q;
                    best_c = c;
                }
            }
            self.v_lp = best_v;
            self.x_lp[r0] = 1.0;
            self.y_lp[best_c] = 1.0;
            return;
        }
        if mc == 1 {
            let c0 = cols[0];
            let mut best_r = rows[0];
            let mut best_v = f64::NEG_INFINITY;
            for &r in &rows[..mr] {
                let q = self.cells[r * n1 + c0].q_cache;
                if q > best_v {
                    best_v = q;
                    best_r = r;
                }
            }
            self.v_lp = best_v;
            self.x_lp[best_r] = 1.0;
            self.y_lp[c0] = 1.0;
            return;
        }

        let mut mat = [0.0f64; 49];
        for ri in 0..mr {
            for cj in 0..mc {
                mat[ri * mc + cj] = self.cells[rows[ri] * n1 + cols[cj]].q_cache;
            }
        }
        let mut xs = [0.0f64; 7];
        let mut ys = [0.0f64; 7];
        let (v, _) = solve_matrix_into(&mat[..mr * mc], mr, mc, &mut xs[..mr], &mut ys[..mc]);
        self.v_lp = v.clamp(0.0, 1.0);
        let sx: f64 = xs[..mr].iter().sum();
        let sy: f64 = ys[..mc].iter().sum();
        for ri in 0..mr {
            self.x_lp[rows[ri]] = if sx > 1e-12 { xs[ri] / sx } else { 1.0 / (mr as f64) };
        }
        for cj in 0..mc {
            self.y_lp[cols[cj]] = if sy > 1e-12 { ys[cj] / sy } else { 1.0 / (mc as f64) };
        }
    }
}

/// Anytime Hybrid PUCT -> Recursive Double-Oracle Matrix-LP Tree Search (`Mode 2`).
pub struct NashTree {
    pub cfg: NashTreeConfig,
    playout: Playout,
    rollout_rules: RolloutRules,
}

impl NashTree {
    pub fn new(cfg: NashTreeConfig) -> Self {
        Self {
            cfg,
            playout: Playout::heavy(),
            rollout_rules: RolloutRules {
                perish_combo: true,
                baton_pass: true,
                settlement: LeafSettlementMode::CfValuePuct,
            },
        }
    }

    pub fn solve_battle(&mut self, battle: &Battle, dex: &Dex) -> NashRootSolution {
        let (table, cb) = CompactBattle::from_battle(battle, dex);
        let tc = TempoMatchCache::build(&cb, &table);
        let party0 = battle.sides[0].party.as_slice();
        let party1 = battle.sides[1].party.as_slice();
        self.solve_compact(&cb, &table, &tc, dex, [party0, party1])
    }

    pub fn solve_compact(
        &mut self,
        root_cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        dex: &Dex,
        party_orders: [&[u8]; 2],
    ) -> NashRootSolution {
        let mut stats = NashOracleStats::default();
        let mut rng = SplitMix64::new(self.cfg.seed ^ 0xA2A2_5151);

        let root_term = terminal_value(root_cb, table);
        let leaf_v0 = root_term.unwrap_or_else(|| self.eval_leaf(root_cb, table, tc, &mut rng));
        if let Some(tv) = root_term {
            return NashRootSolution {
                v_lo: tv,
                v_mid: tv,
                v_hi: tv,
                leaf_v0,
                compact_acts: [Vec::new(), Vec::new()],
                strategies: [Vec::new(), Vec::new()],
                policy: [Vec::new(), Vec::new()],
                matrix_mid: Vec::new(),
                matrix_n: Vec::new(),
                stats,
            };
        }

        let mut nodes: Vec<TreeNode> = Vec::with_capacity(4096);
        let mut tt: FxHashMap<u64, u32> = FxHashMap::default();
        let root_node = TreeNode::new_leaf(root_cb, table, leaf_v0, false, self.cfg.use_interior_mask);
        let n0 = root_node.len[0] as usize;
        let n1 = root_node.len[1] as usize;
        let root_key = root_cb.search_key(table, self.cfg.hp_buckets, !root_cb.quick_claw_observable(table));
        nodes.push(root_node);
        tt.insert(root_key, 0);

        if n0 == 0 || n1 == 0 {
            return NashRootSolution {
                v_lo: leaf_v0,
                v_mid: leaf_v0,
                v_hi: leaf_v0,
                leaf_v0,
                compact_acts: [Vec::new(), Vec::new()],
                strategies: [Vec::new(), Vec::new()],
                policy: [Vec::new(), Vec::new()],
                matrix_mid: Vec::new(),
                matrix_n: Vec::new(),
                stats,
            };
        }

        let mut path: SmallVec<[(u32, usize, usize, Option<u32>, f64); 32]> = SmallVec::new();
        let turn_cap = root_cb.turn.saturating_add(100);

        for _it in 0..self.cfg.iterations {
            path.clear();
            let mut cb = *root_cb;
            let mut node_idx = 0u32;
            let mut depth = 0u16;
            let mut leaf_ret = leaf_v0;

            while depth < self.cfg.max_depth {
                let at_root = node_idx == 0;
                {
                    let node = &mut nodes[node_idx as usize];
                    if node.is_terminal || node.len[0] == 0 || node.len[1] == 0 {
                        leaf_ret = node.exported_v();
                        break;
                    }
                    node.ensure_priors(&cb, table, tc, at_root);
                    node.maybe_promote(at_root, self.cfg.lp_min_visits);
                }
                let (i, j) = nodes[node_idx as usize].select_joint(&self.cfg, at_root);
                let a0 = nodes[node_idx as usize].acts[0][i];
                let a1 = nodes[node_idx as usize].acts[1][j];

                let s = rng.next();
                cb.prng_seed = if s == 0 { 1 } else { s };
                cb.apply_actions(table, [a0, a1]);
                stats.step_calls += 1;

                if let Some(tv) = terminal_value(&cb, table) {
                    leaf_ret = tv;
                    path.push((node_idx, i, j, None, tv));
                    break;
                }
                if cb.turn > turn_cap {
                    let lv = self.eval_leaf(&cb, table, tc, &mut rng);
                    stats.leaf_evals += 1;
                    leaf_ret = lv;
                    path.push((node_idx, i, j, None, lv));
                    break;
                }

                let omit_qc = !cb.quick_claw_observable(table);
                let ckey = cb.search_key(table, self.cfg.hp_buckets, omit_qc);
                if let Some(&child_id) = tt.get(&ckey) {
                    stats.tt_hits += 1;
                    path.push((node_idx, i, j, Some(child_id), 0.0));
                    node_idx = child_id;
                    depth += 1;
                } else {
                    let lv = self.eval_leaf(&cb, table, tc, &mut rng);
                    stats.leaf_evals += 1;
                    leaf_ret = lv;
                    let child_id = nodes.len() as u32;
                    nodes.push(TreeNode::new_leaf(
                        &cb,
                        table,
                        lv,
                        false,
                        self.cfg.use_interior_mask,
                    ));
                    tt.insert(ckey, child_id);
                    path.push((node_idx, i, j, Some(child_id), 0.0));
                    break;
                }
            }

            // Bottom-up hybrid backup:
            // - Unpromoted frontier nodes accumulate pure MC returns (`lam = 0.0`) for PUCT.
            // - Promoted upper-tree nodes update cell edges from fresh `child.exported_v()`
            //   and re-solve exact Matrix-LP.
            let mut backed = leaf_ret;
            for &(ni, i, j, opt_child, direct_v) in path.iter().rev() {
                let is_promoted = nodes[ni as usize].promoted;
                {
                    let node = &mut nodes[ni as usize];
                    node.n_tot += 1;
                    node.mc_w += backed;
                    node.side_n[0][i] += 1;
                    node.side_w[0][i] += backed;
                    node.side_n[1][j] += 1;
                    node.side_w[1][j] += 1.0 - backed;
                }
                if is_promoted {
                    let n1_loc = nodes[ni as usize].len[1] as usize;
                    let cidx = i * n1_loc + j;
                    {
                        let node = &mut nodes[ni as usize];
                        node.lp_n += 1;
                        let cell = &mut node.cells[cidx];
                        cell.n += 1;
                        if let Some(cid) = opt_child {
                            if let Some(e) = cell.edges.iter_mut().find(|e| e.0 == cid) {
                                e.1 += 1;
                            } else {
                                cell.edges.push((cid, 1));
                            }
                        } else {
                            cell.direct_w += direct_v;
                        }
                    }
                    let mut sum_v = nodes[ni as usize].cells[cidx].direct_w;
                    let n_edges = nodes[ni as usize].cells[cidx].edges.len();
                    for ei in 0..n_edges {
                        let (cid, cnt) = nodes[ni as usize].cells[cidx].edges[ei];
                        sum_v += f64::from(cnt) * nodes[cid as usize].exported_v();
                    }
                    let node = &mut nodes[ni as usize];
                    node.cells[cidx].q_cache = sum_v / f64::from(node.cells[cidx].n);
                    node.update_admission_and_lp(i, j);
                    stats.lp_solves += 1;
                    backed = node.exported_v();
                }
            }
        }

        stats.nodes_solved = nodes.len() as u64;
        let root = &nodes[0];
        let acts0 = root.acts[0][..n0].to_vec();
        let acts1 = root.acts[1][..n1].to_vec();
        let mat_mid: Vec<f64> = root.cells.iter().map(|c| c.q_cache).collect();
        let mat_n: Vec<u32> = root.cells.iter().map(|c| c.n).collect();

        let x_final = purify_root_strategy(
            n0,
            n1,
            root.adm_r,
            root.adm_c,
            &root.x_lp[..n0],
            &mat_mid,
            root.v_lp,
            self.cfg.mix_margin,
            true,
        );
        let y_final = purify_root_strategy(
            n0,
            n1,
            root.adm_r,
            root.adm_c,
            &root.y_lp[..n1],
            &mat_mid,
            root.v_lp,
            self.cfg.mix_margin,
            false,
        );

        let pol0 = build_decoded_policy(
            root_cb,
            table,
            dex,
            0,
            &acts0,
            &x_final,
            party_orders[0],
            self.cfg.mix_threshold,
        );
        let pol1 = build_decoded_policy(
            root_cb,
            table,
            dex,
            1,
            &acts1,
            &y_final,
            party_orders[1],
            self.cfg.mix_threshold,
        );

        NashRootSolution {
            v_lo: root.v_lp,
            v_mid: root.v_lp,
            v_hi: root.v_lp,
            leaf_v0,
            compact_acts: [acts0, acts1],
            strategies: [x_final, y_final],
            policy: [pol0, pol1],
            matrix_mid: mat_mid,
            matrix_n: mat_n,
            stats,
        }
    }

    #[inline]
    fn eval_leaf(
        &self,
        cb: &CompactBattle,
        table: &MatchTable,
        tc: &TempoMatchCache,
        rng: &mut SplitMix64,
    ) -> f64 {
        if let Some(tv) = terminal_value(cb, table) {
            return tv;
        }
        let alive_sum = cb.sides[0].alive_mask.count_ones() + cb.sides[1].alive_mask.count_ones();
        if alive_sum <= 3 {
            let mut sim = *cb;
            let s = rng.next();
            sim.prng_seed = if s == 0 { 1 } else { s };
            let turn_cap = sim.turn.saturating_add(100);
            return compact_playout_value(
                &mut sim,
                table,
                &self.playout,
                turn_cap,
                rng,
                self.rollout_rules,
            );
        }
        evaluate_cf_value_resolving_switches(cb, table, Some(tc), 1.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn purify_root_strategy(
    n0: usize,
    n1: usize,
    adm_r: u8,
    adm_c: u8,
    strat: &[f64],
    mat_mid: &[f64],
    v_lp: f64,
    mix_margin: f64,
    is_row: bool,
) -> Vec<f64> {
    let k = if is_row { n0 } else { n1 };
    let mut out = vec![0.0; k];
    if k == 0 {
        return out;
    }
    if k == 1 {
        out[0] = 1.0;
        return out;
    }
    if is_row {
        let mut best_i = 0usize;
        let mut best_g = f64::NEG_INFINITY;
        for i in 0..n0 {
            if (adm_r & (1u8 << i)) == 0 {
                continue;
            }
            let mut g = f64::INFINITY;
            for j in 0..n1 {
                if (adm_c & (1u8 << j)) != 0 {
                    g = g.min(mat_mid[i * n1 + j]);
                }
            }
            if g > best_g {
                best_g = g;
                best_i = i;
            }
        }
        if v_lp <= best_g + mix_margin {
            out[best_i] = 1.0;
            return out;
        }
    } else {
        let mut best_j = 0usize;
        let mut best_g = f64::INFINITY;
        for j in 0..n1 {
            if (adm_c & (1u8 << j)) == 0 {
                continue;
            }
            let mut g = f64::NEG_INFINITY;
            for i in 0..n0 {
                if (adm_r & (1u8 << i)) != 0 {
                    g = g.max(mat_mid[i * n1 + j]);
                }
            }
            if g < best_g {
                best_g = g;
                best_j = j;
            }
        }
        if v_lp >= best_g - mix_margin {
            out[best_j] = 1.0;
            return out;
        }
    }
    out.copy_from_slice(strat);
    out
}

