//! `64 B` native lazy certified `BoundSolver` (`ARCHITECTURE.md §4`) for `gen2-castle`.
//!
//! Persistent acyclic-guarded search graph over canonicalized `64 B` `BattleState`:
//! - Dense L2-resident `bounds: Vec<[f64; 2]>` (`16 B / node`) for cache-friendly lookups.
//! - Turn-agnostic (`L_TURN = 0`) + unobservable `last_move_slot`/`SPITE_CLEARED` quotienting
//!   via a flat open-addressed intern table.
//! - Directed `Lower`/`Upper` `support_br_scheduling` with periodic fair cell coverage.
//! - `stall.rs` (`OneSidedHeal`/`TwoSidedHeal`) monotone resource-closure scheduling with
//!   runtime `check_edge` proof-obligation guard.
//! - `RootPayoffs`, mixed-strategy `solve_policy_loss_threshold`, shared-successor
//!   `CorrelatedLoss`, threshold-band stops, and `v_leaf`-guided unclosed cell evaluation.

use std::collections::{BTreeSet, HashMap};

use gen2_castle_engine::state::Winner;
use gen2_castle_engine::{legal_actions, step_noop, Action, BattleRng, BattleState, BattleStatic};

use crate::cert::{certify_position, certify_with_witness, Cert};
use crate::chance::{
    cell_monotone_bracket_mask, BracketEval, DamageRollMode, LazyBracketChance, LazyCellChance,
    MAX_INLINE_DRAWS,
};
use crate::nash::{
    prune_interval_dominated, solve_interval_matrix, solve_matrix_game, MAX_MAT,
};
use crate::stall::{
    canonicalize_for_graph, classify_stall, compute_last_move_quotient_mask, StallClass, StallRank,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub lo: f64,
    pub hi: f64,
}

impl Bounds {
    #[inline]
    pub fn mid(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    #[inline]
    pub fn width(self) -> f64 {
        (self.hi - self.lo).max(0.0)
    }

    /// Soundly guide an unclosed interval using an external leaf estimate `v_leaf ∈ [0, 1]`:
    /// `(1 - v_leaf) * lo + v_leaf * hi` (`ARCHITECTURE.md §1 #3`).
    #[inline]
    pub fn guided(self, v_leaf: f64) -> f64 {
        let t = v_leaf.clamp(0.0, 1.0);
        (1.0 - t) * self.lo + t * self.hi
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundDirection {
    Lower,
    Upper,
}

#[derive(Clone, Copy, Debug)]
pub struct BoundConfig {
    /// Maximum `step_noop` calls per `solve` invocation.
    pub work_budget: u32,
    /// Maximum distinct graph nodes allocated (memory guard).
    pub node_budget: usize,
    /// Target interval width `v_hi - v_lo <= eps` to stop as value-certified.
    pub eps: f64,
    /// Optional early action-dominance stop for `act_side`: stop as soon as `act_side`'s
    /// certified worst-case regret (independent OR correlated!) is `<= policy_loss_eps` (`0.0` disables).
    pub policy_loss_eps: f64,
    /// Optional threshold band `(tau_lo, tau_hi)`: stop early with `ProvenAbove` (`v_lo > tau_hi`),
    /// `ProvenBelow` (`v_hi < tau_lo`), or `Contained` (`tau_lo <= v_lo && v_hi <= tau_hi`).
    pub threshold_band: Option<(f64, f64)>,
    /// Maximum recursion depth per trial (guards `L_TURN = 0` infinite switch/heal cycles).
    pub max_depth: usize,
    /// Initial eager `step_noop` runs per cell when a node is first expanded.
    pub init_cell_runs: u32,
    /// Incremental `step_noop` runs when refining a pending chance cell.
    pub refine_cell_runs: u32,
    /// Shallow-first threshold: expand pending chance before descending into a child unless
    /// `child_mass * child_width > cell_pending_mass.max(descend_floor)`.
    pub descend_floor: f64,
    /// Enable certified pointwise action dominance pruning inside matrix nodes.
    pub certified_pruning: bool,
    /// Prioritize LP-support × optimistic best-response cells with alternating Lower/Upper direction.
    pub support_br_scheduling: bool,
    /// Enable `stall.rs` (`OneSidedHeal`/`TwoSidedHeal`) monotone resource-closure scheduling.
    pub stall_scheduling: bool,
    /// Node count threshold to activate resource-closure child ordering (`None` => `3/4 * node_budget`).
    pub resource_closure_nodes: Option<usize>,
    /// Erase unobservable `last_move_slot`/`SPITE_CLEARED` bits when opposing roster lacks Encore/Spite.
    pub last_move_quotient: bool,
    /// Enable 100%-sound 2-corner monotone HP bracketing across `217..=255` damage rolls in `Exact39`.
    pub monotone_roll_bracket: bool,
    /// Damage roll mode (`Exact39` for 100% sound certificates; `ThresholdGl2`/`Mid1` for fast approx).
    pub roll_mode: DamageRollMode,
}

impl Default for BoundConfig {
    fn default() -> Self {
        Self {
            work_budget: 200_000,
            node_budget: 65_536,
            eps: 0.02,
            policy_loss_eps: 0.0,
            threshold_band: None,
            max_depth: 18,
            init_cell_runs: 12,
            refine_cell_runs: 24,
            descend_floor: 0.015,
            certified_pruning: true,
            support_br_scheduling: true,
            stall_scheduling: true,
            resource_closure_nodes: None,
            last_move_quotient: true,
            monotone_roll_bracket: true,
            roll_mode: DamageRollMode::Exact39,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundStop {
    ExactClosed,
    WidthGoal,
    PolicyLossCertified,
    ProvenAbove,
    ProvenBelow,
    Contained,
    WorkBudget,
    NodeBudget,
    DepthLimited,
}

#[derive(Clone, Debug)]
pub struct BoundResult {
    /// Sound P1 win-probability lower bound.
    pub v_lo: f64,
    /// Sound P1 win-probability upper bound.
    pub v_hi: f64,
    pub stop: BoundStop,
    pub p1_actions: Vec<Action>,
    pub p2_actions: Vec<Action>,
    /// Row strategy achieving `v_lo` (P1 maximin over lower matrix).
    pub p1_lo_strat: Vec<f64>,
    /// Col strategy achieving `v_hi` (P2 minimax over upper matrix).
    pub p2_hi_strat: Vec<f64>,
    pub work_spent: u32,
    pub trials: u32,
    pub nodes: usize,
    pub cert_hits: u32,
}

impl BoundResult {
    #[inline]
    pub fn bounds(&self) -> Bounds {
        Bounds {
            lo: self.v_lo,
            hi: self.v_hi,
        }
    }

    #[inline]
    pub fn width(&self) -> f64 {
        (self.v_hi - self.v_lo).max(0.0)
    }

    #[inline]
    pub fn mid(&self) -> f64 {
        0.5 * (self.v_lo + self.v_hi)
    }
}

/// Root payoff interval matrix (`m × n`, P1 perspective) exposed for search, policy evaluation,
/// and `PolicyLossThreshold` / `CorrelatedLoss` certification.
#[derive(Clone, Debug)]
pub struct RootPayoffs {
    pub actions: [Vec<Action>; 2],
    pub cells: Vec<Bounds>,
    pub value: Bounds,
}

fn normalized_policy(policy: &[f64]) -> Option<Vec<f64>> {
    if policy.is_empty() || policy.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return None;
    }
    let sum: f64 = policy.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return None;
    }
    Some(policy.iter().map(|&w| w / sum).collect())
}

impl RootPayoffs {
    #[inline]
    pub fn cell(&self, side: usize, action: usize, reply: usize) -> Bounds {
        let cols = self.actions[1].len();
        if side == 0 {
            self.cells[action * cols + reply]
        } else {
            let c = self.cells[reply * cols + action];
            Bounds {
                lo: (1.0 - c.hi).clamp(0.0, 1.0),
                hi: (1.0 - c.lo).clamp(0.0, 1.0),
            }
        }
    }

    /// Sound interval on `side`'s worst-case value when committing to mixed `policy`.
    pub fn policy_value(&self, side: usize, policy: &[f64]) -> Bounds {
        assert!(side < 2 && policy.len() == self.actions[side].len());
        let policy = normalized_policy(policy).expect("nonnegative nonempty policy");
        let mut val = Bounds { lo: 1.0, hi: 1.0 };
        for reply in 0..self.actions[1 - side].len() {
            let mut b = Bounds { lo: 0.0, hi: 0.0 };
            for (action, &mass) in policy.iter().enumerate() {
                let c = self.cell(side, action, reply);
                b.lo += mass * c.lo;
                b.hi += mass * c.hi;
            }
            val.lo = val.lo.min(b.lo);
            val.hi = val.hi.min(b.hi);
        }
        let pad = 1e-12 * (self.cells.len() + 1) as f64;
        Bounds {
            lo: (val.lo - pad).max(0.0),
            hi: (val.hi + pad).min(1.0),
        }
    }

    /// Sound interval on `side`'s regret `v*_side - min_reply E[u_side(policy, reply)]`.
    pub fn policy_loss(&self, side: usize, policy: &[f64]) -> Bounds {
        let guarantee = self.policy_value(side, policy);
        if self.actions[side].len() == 1 {
            return Bounds { lo: 0.0, hi: 0.0 };
        }
        let val = if side == 0 {
            self.value
        } else {
            Bounds {
                lo: (1.0 - self.value.hi).clamp(0.0, 1.0),
                hi: (1.0 - self.value.lo).clamp(0.0, 1.0),
            }
        };
        Bounds {
            lo: (val.lo - guarantee.hi).max(0.0),
            hi: (val.hi - guarantee.lo).max(0.0),
        }
    }
}

/// Affine cell model exposing shared open successors across root cells for `CorrelatedLoss`.
#[derive(Clone, Debug)]
pub struct AffineCell {
    pub fixed: [f64; 2],
    pub pending_mass: f64,
    pub successors: Vec<(usize, f64)>,
}

/// Root shared-successor correlation model (`bounds/correlated.rs` mathematics).
#[derive(Clone, Debug)]
pub struct RootCorrelation {
    pub dimensions: [usize; 2],
    pub cell_bounds: Vec<[f64; 2]>,
    pub children: Vec<[f64; 2]>,
    pub cells: Vec<AffineCell>,
    pub policies: [Vec<f64>; 2],
}

#[derive(Clone, Debug)]
pub struct CorrelatedLoss {
    pub cell_gap: f64,
    pub successor_gap: f64,
    pub max_loss: [f64; 2],
    pub shared_children: usize,
}

impl RootCorrelation {
    /// Compute airtight correlated duality gap & per-side maximum policy loss by cancelling
    /// shared open successor variables across `(row, col)` cells before taking interval extrema!
    pub fn loss_bounds(&self) -> CorrelatedLoss {
        let [rows, cols] = self.dimensions;
        assert_eq!(self.cells.len(), rows * cols);
        assert_eq!(self.cell_bounds.len(), self.cells.len());
        let policies = [
            normalized_policy(&self.policies[0]).expect("valid row policy"),
            normalized_policy(&self.policies[1]).expect("valid col policy"),
        ];
        assert_eq!(policies[0].len(), rows);
        assert_eq!(policies[1].len(), cols);

        let edges: usize = self.cells.iter().map(|c| c.successors.len()).sum();
        let cell_pad = 1e-12 * (self.cells.len() + 1) as f64;
        let successor_pad = 1e-12 * (edges + self.children.len() + self.cells.len() + 1) as f64;
        let mut cell_gap = 0.0f64;
        let mut successor_gap = 0.0f64;

        let mut coeffs = vec![0.0f64; rows * cols];
        let mut child_coeffs = vec![0.0f64; self.children.len()];

        for row in 0..rows {
            for col in 0..cols {
                coeffs.fill(0.0);
                for j in 0..cols {
                    coeffs[row * cols + j] += policies[1][j];
                }
                for i in 0..rows {
                    coeffs[i * cols + col] -= policies[0][i];
                }
                child_coeffs.fill(0.0);
                let mut independent = 0.0f64;
                let mut combined = 0.0f64;
                for (idx, &coeff) in coeffs.iter().enumerate() {
                    if coeff == 0.0 {
                        continue;
                    }
                    let hi_idx = usize::from(coeff > 0.0);
                    independent += coeff * self.cell_bounds[idx][hi_idx];
                    let cell = &self.cells[idx];
                    combined += coeff
                        * (cell.fixed[hi_idx] + if coeff > 0.0 { cell.pending_mass } else { 0.0 });
                    for &(child, mass) in &cell.successors {
                        child_coeffs[child] += coeff * mass;
                    }
                }
                for (&coeff, bounds) in child_coeffs.iter().zip(&self.children) {
                    if coeff != 0.0 {
                        combined += coeff * bounds[usize::from(coeff > 0.0)];
                    }
                }
                cell_gap = cell_gap.max(independent + cell_pad);
                successor_gap = successor_gap.max(combined + successor_pad);
            }
        }

        let mut incidence = vec![0usize; self.children.len()];
        for cell in &self.cells {
            let keys: BTreeSet<usize> = cell
                .successors
                .iter()
                .filter(|(_, m)| *m > 0.0)
                .map(|(k, _)| *k)
                .collect();
            for k in keys {
                incidence[k] += 1;
            }
        }

        let gap = cell_gap.min(successor_gap).min(1.0);
        // Independent sound loss via exact stack-allocated `solve_matrix_game`
        let mut lo_mat = [[0.0f64; MAX_MAT]; MAX_MAT];
        let mut hi_mat = [[1.0f64; MAX_MAT]; MAX_MAT];
        for i in 0..rows {
            for j in 0..cols {
                lo_mat[i][j] = self.cell_bounds[i * cols + j][0];
                hi_mat[i][j] = self.cell_bounds[i * cols + j][1];
            }
        }
        let v_lo = solve_matrix_game(&lo_mat, rows, cols).v_lo;
        let v_hi = solve_matrix_game(&hi_mat, rows, cols).v_hi;

        let row_floor = (0..cols)
            .map(|j| {
                (0..rows)
                    .map(|i| policies[0][i] * self.cell_bounds[i * cols + j][0])
                    .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        let col_ceil = (0..rows)
            .map(|i| {
                (0..cols)
                    .map(|j| policies[1][j] * self.cell_bounds[i * cols + j][1])
                    .sum::<f64>()
            })
            .fold(f64::NEG_INFINITY, f64::max);

        let indep_loss = [
            if rows == 1 {
                0.0
            } else {
                (v_hi - row_floor).clamp(0.0, 1.0)
            },
            if cols == 1 {
                0.0
            } else {
                (col_ceil - v_lo).clamp(0.0, 1.0)
            },
        ];

        CorrelatedLoss {
            cell_gap: cell_gap.min(1.0),
            successor_gap: successor_gap.min(1.0),
            max_loss: [indep_loss[0].min(gap), indep_loss[1].min(gap)],
            shared_children: incidence.into_iter().filter(|&n| n > 1).count(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyLossThresholdStop {
    AboveThreshold,
    AtMostThreshold,
    WorkExhausted,
    NodeBudget,
    DepthLimited,
}

#[derive(Clone, Debug)]
pub struct PolicyLossThresholdReport {
    pub value_p0: Bounds,
    pub policy_loss: Bounds,
    pub stop: PolicyLossThresholdStop,
    pub work_spent: u32,
}

fn witness_cell(payoffs: &RootPayoffs, side: usize, policy: &[f64]) -> Option<usize> {
    let ceiling = payoffs.policy_value(side, policy).hi;
    let mut best: Option<(f64, f64, f64, usize)> = None;
    let cols = payoffs.actions[1].len();
    for reply in 0..payoffs.actions[1 - side].len() {
        let mut lower = 0.0;
        let mut upper = 0.0;
        let mut widest: Option<(f64, usize)> = None;
        for (action, &mass) in policy.iter().enumerate() {
            let b = payoffs.cell(side, action, reply);
            lower += mass * b.lo;
            upper += mass * b.hi;
            let score = mass * b.width();
            let idx = if side == 0 {
                action * cols + reply
            } else {
                reply * cols + action
            };
            if score > 1e-12 && widest.is_none_or(|(old, _)| score > old) {
                widest = Some((score, idx));
            }
        }
        if lower >= ceiling {
            continue;
        }
        let Some((width, idx)) = widest else {
            continue;
        };
        let cand = (upper, lower, -width, idx);
        if best.is_none_or(|old| cand < old) {
            best = Some(cand);
        }
    }
    best.map(|(_, _, _, idx)| idx)
}

const CHILD_INLINE: u32 = u32::MAX;
const CHILD_BUDGET_CAP: u32 = u32::MAX - 1;
const CLOSED_EPS: f64 = 1e-11;

#[inline]
fn cid_bounds(cid: u32, inline_val: f64, bounds: &[[f64; 2]]) -> [f64; 2] {
    if cid == CHILD_INLINE {
        [inline_val, inline_val]
    } else if cid == CHILD_BUDGET_CAP {
        [0.0, 1.0]
    } else {
        bounds[cid as usize]
    }
}

struct BracketEntry {
    prob: f64,
    lo_cid: u32,
    lo_inline: f64,
    hi_cid: u32,
    hi_inline: f64,
    n_rolls: u8,
    ranges: [[u8; 2]; 2],
    script_len: u8,
    script: [u8; MAX_INLINE_DRAWS],
}

enum CellDriver {
    Exact(LazyCellChance),
    Bracketed(LazyBracketChance),
}

#[derive(Clone, Copy, Debug)]
enum CellAction {
    Descend(u32, f64),
    SplitBracket(usize, f64),
}

impl CellAction {
    #[inline]
    fn imp(self) -> f64 {
        match self {
            CellAction::Descend(_, v) | CellAction::SplitBracket(_, v) => v,
        }
    }
}

struct Cell {
    driver: CellDriver,
    child_ids: Vec<u32>,
    inline_val: Vec<f64>,
    compacted: bool,
    folded_lo: f64,
    folded_hi: f64,
    open_children: Vec<(u32, f64)>,
    brackets: Vec<BracketEntry>,
    lo: f64,
    hi: f64,
}

impl Cell {
    #[inline]
    fn new_exact(mode: DamageRollMode, quotient_mask: u8) -> Self {
        Self {
            driver: CellDriver::Exact(LazyCellChance::with_quotient(mode, quotient_mask)),
            child_ids: Vec::new(),
            inline_val: Vec::new(),
            compacted: false,
            folded_lo: 0.0,
            folded_hi: 0.0,
            open_children: Vec::new(),
            brackets: Vec::new(),
            lo: 0.0,
            hi: 1.0,
        }
    }

    #[inline]
    fn new_bracketed(bracket_mask: u8, quotient_mask: u8) -> Self {
        Self {
            driver: CellDriver::Bracketed(LazyBracketChance::new(bracket_mask, quotient_mask)),
            child_ids: Vec::new(),
            inline_val: Vec::new(),
            compacted: false,
            folded_lo: 0.0,
            folded_hi: 0.0,
            open_children: Vec::new(),
            brackets: Vec::new(),
            lo: 0.0,
            hi: 1.0,
        }
    }

    #[inline]
    fn pending_mass(&self) -> f64 {
        match &self.driver {
            CellDriver::Exact(c) => c.pending_mass(),
            CellDriver::Bracketed(b) => b.pending_mass(),
        }
    }

    fn compact_if_exhausted(&mut self, bounds: &[[f64; 2]]) {
        let CellDriver::Exact(chance) = &mut self.driver else {
            return;
        };
        if self.compacted || !chance.is_exhausted() {
            return;
        }
        let mut flo = 0.0f64;
        let mut fhi = 0.0f64;
        let mut open = Vec::new();
        for k in 0..chance.outcomes.len() {
            let p = chance.outcomes[k].1;
            let cid = self.child_ids[k];
            if cid == CHILD_INLINE {
                let v = self.inline_val[k];
                flo += p * v;
                fhi += p * v;
            } else if cid == CHILD_BUDGET_CAP {
                fhi += p;
            } else {
                let b = bounds[cid as usize];
                if b[1] - b[0] <= CLOSED_EPS {
                    let v = 0.5 * (b[0] + b[1]);
                    flo += p * v;
                    fhi += p * v;
                } else {
                    open.push((cid, p));
                }
            }
        }
        self.compacted = true;
        self.folded_lo = flo;
        self.folded_hi = fhi;
        self.open_children = open;
        chance.outcomes = Vec::new();
        self.child_ids = Vec::new();
        self.inline_val = Vec::new();
    }

    #[inline]
    fn recompute_bounds(&mut self, bounds: &[[f64; 2]]) -> (f64, f64) {
        match &self.driver {
            CellDriver::Bracketed(br) => {
                let mut lo_acc = self.folded_lo;
                let mut hi_acc = self.folded_hi + br.pending_mass();
                let mut i = 0usize;
                while i < self.open_children.len() {
                    let (cid, p) = self.open_children[i];
                    let b = bounds[cid as usize];
                    if b[1] - b[0] <= CLOSED_EPS {
                        let v = 0.5 * (b[0] + b[1]);
                        self.folded_lo += p * v;
                        self.folded_hi += p * v;
                        lo_acc += p * v;
                        hi_acc += p * v;
                        self.open_children.swap_remove(i);
                    } else {
                        lo_acc += p * b[0];
                        hi_acc += p * b[1];
                        i += 1;
                    }
                }
                let mut k = 0usize;
                while k < self.brackets.len() {
                    let be = &self.brackets[k];
                    let blo = cid_bounds(be.lo_cid, be.lo_inline, bounds);
                    let bhi = cid_bounds(be.hi_cid, be.hi_inline, bounds);
                    let lo_v = blo[0];
                    let hi_v = bhi[1].max(lo_v);
                    if hi_v - lo_v <= CLOSED_EPS {
                        let v = 0.5 * (lo_v + hi_v);
                        self.folded_lo += be.prob * v;
                        self.folded_hi += be.prob * v;
                        lo_acc += be.prob * v;
                        hi_acc += be.prob * v;
                        self.brackets.swap_remove(k);
                    } else {
                        lo_acc += be.prob * lo_v;
                        hi_acc += be.prob * hi_v;
                        k += 1;
                    }
                }
                let lo_c = lo_acc.clamp(0.0, 1.0);
                let hi_c = hi_acc.clamp(lo_c, 1.0);
                (lo_c, hi_c)
            }
            CellDriver::Exact(chance) => {
                if self.compacted {
                    let mut lo_acc = self.folded_lo;
                    let mut hi_acc = self.folded_hi;
                    let mut i = 0usize;
                    while i < self.open_children.len() {
                        let (cid, p) = self.open_children[i];
                        let b = bounds[cid as usize];
                        if b[1] - b[0] <= CLOSED_EPS {
                            let v = 0.5 * (b[0] + b[1]);
                            self.folded_lo += p * v;
                            self.folded_hi += p * v;
                            lo_acc += p * v;
                            hi_acc += p * v;
                            self.open_children.swap_remove(i);
                        } else {
                            lo_acc += p * b[0];
                            hi_acc += p * b[1];
                            i += 1;
                        }
                    }
                    let lo_c = lo_acc.clamp(0.0, 1.0);
                    let hi_c = hi_acc.clamp(lo_c, 1.0);
                    return (lo_c, hi_c);
                }

                let mut lo_acc = 0.0f64;
                let mut hi_acc = chance.pending_mass();
                for k in 0..chance.outcomes.len() {
                    let p = chance.outcomes[k].1;
                    let cid = self.child_ids[k];
                    if cid == CHILD_INLINE {
                        let v = self.inline_val[k];
                        lo_acc += p * v;
                        hi_acc += p * v;
                    } else if cid == CHILD_BUDGET_CAP {
                        hi_acc += p;
                    } else {
                        let b = bounds[cid as usize];
                        lo_acc += p * b[0];
                        hi_acc += p * b[1];
                    }
                }
                let lo_c = lo_acc.clamp(0.0, 1.0);
                let hi_c = hi_acc.clamp(lo_c, 1.0);
                (lo_c, hi_c)
            }
        }
    }

    /// Pick the highest-impact expandable action (`Descend(cid)` or `SplitBracket(bidx)`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn select_best_action(
        &self,
        bounds: &[[f64; 2]],
        exhausted: &[(u32, u8)],
        stall_ranks: Option<&[Option<StallRank>]>,
        direction: Option<BoundDirection>,
        epoch: u32,
        rem_depth: usize,
        in_path: &[u8],
        skipped_children: &[u32],
    ) -> (Option<CellAction>, f64, f64, bool) {
        let can_descend = rem_depth > 0;
        let mut best_act: Option<CellAction> = None;
        let mut best_rank: Option<StallRank> = None;
        let mut any_cycle = false;

        let consider_child = |cid: u32,
                              imp: f64,
                              best_act: &mut Option<CellAction>,
                              best_rank: &mut Option<StallRank>| {
            if let Some(ranks) = stall_ranks {
                if let Some(r) = ranks[cid as usize] {
                    let better = match (*best_rank, *best_act) {
                        (None, _) => true,
                        (Some(old_r), Some(old_a)) => {
                            r < old_r || (r == old_r && imp > old_a.imp())
                        }
                        _ => true,
                    };
                    if better {
                        *best_rank = Some(r);
                        *best_act = Some(CellAction::Descend(cid, imp));
                    }
                    return;
                }
            }
            if best_rank.is_none() && imp > best_act.map(CellAction::imp).unwrap_or(0.0) {
                *best_act = Some(CellAction::Descend(cid, imp));
            }
        };

        let child_expandable = |cid: u32, any_cyc: &mut bool| -> bool {
            if !can_descend || cid >= CHILD_BUDGET_CAP {
                return false;
            }
            let b = bounds[cid as usize];
            if b[1] - b[0] <= CLOSED_EPS {
                return false;
            }
            let ex = exhausted[cid as usize];
            if ex.0 == epoch && (ex.1 as usize) >= rem_depth - 1 {
                return false;
            }
            if in_path[cid as usize] != 0 {
                *any_cyc = true;
                return false;
            }
            if !skipped_children.is_empty() && skipped_children.contains(&cid) {
                return false;
            }
            true
        };

        match &self.driver {
            CellDriver::Bracketed(br) => {
                let mut lo_acc = self.folded_lo;
                let mut hi_acc = self.folded_hi + br.pending_mass();
                for &(cid, p) in &self.open_children {
                    let b = bounds[cid as usize];
                    lo_acc += p * b[0];
                    hi_acc += p * b[1];
                    let w = (b[1] - b[0]).max(0.0);
                    if w > CLOSED_EPS && child_expandable(cid, &mut any_cycle) {
                        consider_child(cid, p * w, &mut best_act, &mut best_rank);
                    }
                }
                for (bidx, be) in self.brackets.iter().enumerate() {
                    let blo = cid_bounds(be.lo_cid, be.lo_inline, bounds);
                    let bhi = cid_bounds(be.hi_cid, be.hi_inline, bounds);
                    let lo_v = blo[0];
                    let hi_v = bhi[1].max(lo_v);
                    lo_acc += be.prob * lo_v;
                    hi_acc += be.prob * hi_v;
                    let total_gap = (hi_v - lo_v).max(0.0);
                    if total_gap <= CLOSED_EPS {
                        continue;
                    }
                    let w_lo = (blo[1] - blo[0]).max(0.0);
                    let w_hi = (bhi[1] - bhi[0]).max(0.0);
                    let w_spread = (bhi[0] - blo[1]).max(0.0);
                    let lo_can = w_lo > CLOSED_EPS && child_expandable(be.lo_cid, &mut any_cycle);
                    let hi_can = w_hi > CLOSED_EPS && child_expandable(be.hi_cid, &mut any_cycle);
                    let can_split = (0..(be.n_rolls as usize))
                        .any(|d| be.ranges[d][1] > be.ranges[d][0]);

                    if can_split && (w_spread > 0.25 * total_gap || (!lo_can && !hi_can)) {
                        let imp = be.prob * total_gap;
                        if best_rank.is_none()
                            && imp > best_act.map(CellAction::imp).unwrap_or(0.0)
                        {
                            best_act = Some(CellAction::SplitBracket(bidx, imp));
                        }
                    } else {
                        let pick_cid = match direction {
                            Some(BoundDirection::Lower) => {
                                if lo_can {
                                    Some((be.lo_cid, be.prob * w_lo.max(0.5 * total_gap)))
                                } else if hi_can {
                                    Some((be.hi_cid, be.prob * w_hi))
                                } else {
                                    None
                                }
                            }
                            Some(BoundDirection::Upper) => {
                                if hi_can {
                                    Some((be.hi_cid, be.prob * w_hi.max(0.5 * total_gap)))
                                } else if lo_can {
                                    Some((be.lo_cid, be.prob * w_lo))
                                } else {
                                    None
                                }
                            }
                            None => match (lo_can, hi_can) {
                                (true, true) => {
                                    if w_lo >= w_hi {
                                        Some((be.lo_cid, be.prob * total_gap))
                                    } else {
                                        Some((be.hi_cid, be.prob * total_gap))
                                    }
                                }
                                (true, false) => Some((be.lo_cid, be.prob * total_gap)),
                                (false, true) => Some((be.hi_cid, be.prob * total_gap)),
                                (false, false) => None,
                            },
                        };
                        if let Some((cid, imp)) = pick_cid {
                            consider_child(cid, imp, &mut best_act, &mut best_rank);
                        }
                    }
                }
                let lo_c = lo_acc.clamp(0.0, 1.0);
                let hi_c = hi_acc.clamp(lo_c, 1.0);
                (best_act, lo_c, hi_c, any_cycle)
            }
            CellDriver::Exact(chance) => {
                if self.compacted {
                    let mut lo_acc = self.folded_lo;
                    let mut hi_acc = self.folded_hi;
                    for &(cid, p) in &self.open_children {
                        let b = bounds[cid as usize];
                        lo_acc += p * b[0];
                        hi_acc += p * b[1];
                        let w = (b[1] - b[0]).max(0.0);
                        if w > CLOSED_EPS && child_expandable(cid, &mut any_cycle) {
                            consider_child(cid, p * w, &mut best_act, &mut best_rank);
                        }
                    }
                    let lo_c = lo_acc.clamp(0.0, 1.0);
                    let hi_c = hi_acc.clamp(lo_c, 1.0);
                    return (best_act, lo_c, hi_c, any_cycle);
                }

                let mut lo_acc = 0.0f64;
                let mut hi_acc = chance.pending_mass();
                for k in 0..chance.outcomes.len() {
                    let p = chance.outcomes[k].1;
                    let cid = self.child_ids[k];
                    if cid == CHILD_INLINE {
                        let v = self.inline_val[k];
                        lo_acc += p * v;
                        hi_acc += p * v;
                        continue;
                    }
                    if cid == CHILD_BUDGET_CAP {
                        hi_acc += p;
                        continue;
                    }
                    let b = bounds[cid as usize];
                    lo_acc += p * b[0];
                    hi_acc += p * b[1];
                    let w = (b[1] - b[0]).max(0.0);
                    if w > CLOSED_EPS && child_expandable(cid, &mut any_cycle) {
                        consider_child(cid, p * w, &mut best_act, &mut best_rank);
                    }
                }
                let lo_c = lo_acc.clamp(0.0, 1.0);
                let hi_c = hi_acc.clamp(lo_c, 1.0);
                (best_act, lo_c, hi_c, any_cycle)
            }
        }
    }

    fn export_affine(&self, bounds: &[[f64; 2]]) -> ([f64; 2], f64, Vec<(u32, f64)>) {
        match &self.driver {
            CellDriver::Bracketed(br) => {
                let mut fixed = [self.folded_lo, self.folded_hi];
                let mut succ = Vec::new();
                for &(cid, p) in &self.open_children {
                    let b = bounds[cid as usize];
                    if b[1] - b[0] <= CLOSED_EPS {
                        let v = 0.5 * (b[0] + b[1]);
                        fixed[0] += p * v;
                        fixed[1] += p * v;
                    } else {
                        succ.push((cid, p));
                    }
                }
                for be in &self.brackets {
                    if be.lo_cid == be.hi_cid && be.lo_cid < CHILD_BUDGET_CAP {
                        let b = bounds[be.lo_cid as usize];
                        if b[1] - b[0] <= CLOSED_EPS {
                            let v = 0.5 * (b[0] + b[1]);
                            fixed[0] += be.prob * v;
                            fixed[1] += be.prob * v;
                        } else {
                            succ.push((be.lo_cid, be.prob));
                        }
                    } else {
                        let blo = cid_bounds(be.lo_cid, be.lo_inline, bounds);
                        let bhi = cid_bounds(be.hi_cid, be.hi_inline, bounds);
                        fixed[0] += be.prob * blo[0];
                        fixed[1] += be.prob * bhi[1].max(blo[0]);
                    }
                }
                (fixed, br.pending_mass(), succ)
            }
            CellDriver::Exact(chance) => {
                if self.compacted {
                    let mut fixed = [self.folded_lo, self.folded_hi];
                    let mut succ = Vec::new();
                    for &(cid, p) in &self.open_children {
                        let b = bounds[cid as usize];
                        if b[1] - b[0] <= CLOSED_EPS {
                            let v = 0.5 * (b[0] + b[1]);
                            fixed[0] += p * v;
                            fixed[1] += p * v;
                        } else {
                            succ.push((cid, p));
                        }
                    }
                    return (fixed, 0.0, succ);
                }
                let mut fixed = [0.0f64; 2];
                let mut succ = Vec::new();
                for k in 0..chance.outcomes.len() {
                    let p = chance.outcomes[k].1;
                    let cid = self.child_ids[k];
                    if cid == CHILD_INLINE {
                        let v = self.inline_val[k];
                        fixed[0] += p * v;
                        fixed[1] += p * v;
                    } else if cid == CHILD_BUDGET_CAP {
                        fixed[1] += p;
                    } else {
                        let b = bounds[cid as usize];
                        if b[1] - b[0] <= CLOSED_EPS {
                            let v = 0.5 * (b[0] + b[1]);
                            fixed[0] += p * v;
                            fixed[1] += p * v;
                        } else {
                            succ.push((cid, p));
                        }
                    }
                }
                (fixed, chance.pending_mass(), succ)
            }
        }
    }
}

struct Node {
    state: BattleState,
    key: u64,
    expanded: bool,
    p1_acts: [Action; MAX_MAT],
    p2_acts: [Action; MAX_MAT],
    m: usize,
    n: usize,
    row_alive: u8,
    col_alive: u8,
    cells: Vec<Cell>,
    p_lo: [f64; MAX_MAT],
    q_lo: [f64; MAX_MAT],
    p_hi: [f64; MAX_MAT],
    q_hi: [f64; MAX_MAT],
    gap_lo: f64,
    gap_hi: f64,
    select_count: u32,
    fair_cursor: usize,
}

impl Node {
    #[inline]
    fn new_frontier(state: BattleState, key: u64) -> Self {
        Self {
            state,
            key,
            expanded: false,
            p1_acts: [Action::PASS; MAX_MAT],
            p2_acts: [Action::PASS; MAX_MAT],
            m: 0,
            n: 0,
            row_alive: 0,
            col_alive: 0,
            cells: Vec::new(),
            p_lo: [0.0; MAX_MAT],
            q_lo: [0.0; MAX_MAT],
            p_hi: [0.0; MAX_MAT],
            q_hi: [0.0; MAX_MAT],
            gap_lo: 1.0,
            gap_hi: 1.0,
            select_count: 0,
            fair_cursor: 0,
        }
    }
}

/// Persistent `64 B` certified bound solver reusing its graph across repeated queries on one `BattleStatic`.
pub struct BoundSolver {
    nodes: Vec<Node>,
    bounds: Vec<[f64; 2]>,
    exhausted: Vec<(u32, u8)>,
    stall_ranks: Vec<Option<StallRank>>,
    in_path: Vec<u8>,
    intern_slots: Vec<u32>,
    solve_epoch: u32,
    quotient_mask: u8,
    roll_mode: DamageRollMode,
    active_stall: Option<StallClass>,
    last_root_id: Option<u32>,
    last_node_budget: usize,
    hit_node_budget: bool,
    pub cert_hits: u32,
}

impl BoundSolver {
    const INIT_TABLE_CAP: usize = 2048;

    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(1024),
            bounds: Vec::with_capacity(1024),
            exhausted: Vec::with_capacity(1024),
            stall_ranks: Vec::with_capacity(1024),
            in_path: Vec::with_capacity(1024),
            intern_slots: vec![0u32; Self::INIT_TABLE_CAP],
            solve_epoch: 0,
            quotient_mask: 0,
            roll_mode: DamageRollMode::Exact39,
            active_stall: None,
            last_root_id: None,
            last_node_budget: 0,
            hit_node_budget: false,
            cert_hits: 0,
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.bounds.clear();
        self.exhausted.clear();
        self.stall_ranks.clear();
        self.in_path.clear();
        self.intern_slots.fill(0);
        self.solve_epoch = 0;
        self.quotient_mask = 0;
        self.roll_mode = DamageRollMode::Exact39;
        self.active_stall = None;
        self.last_root_id = None;
        self.last_node_budget = 0;
        self.hit_node_budget = false;
        self.cert_hits = 0;
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn active_stall(&self) -> Option<StallClass> {
        self.active_stall
    }

    #[inline]
    fn is_closed(&self, nid: u32) -> bool {
        let b = self.bounds[nid as usize];
        b[1] - b[0] <= CLOSED_EPS
    }

    #[inline]
    fn width_of(&self, nid: u32) -> f64 {
        let b = self.bounds[nid as usize];
        (b[1] - b[0]).max(0.0)
    }

    #[inline]
    fn lookup_intern(&self, state: &BattleState, key: u64) -> Option<u32> {
        let mask = self.intern_slots.len() - 1;
        let mut pos = (key as usize) & mask;
        loop {
            let slot_v = self.intern_slots[pos];
            if slot_v == 0 {
                return None;
            }
            let id = slot_v - 1;
            let nd = &self.nodes[id as usize];
            if nd.key == key && nd.state == *state {
                return Some(id);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn grow_intern_table(&mut self) {
        let new_cap = self.intern_slots.len() * 2;
        let mut new_slots = vec![0u32; new_cap];
        let mask = new_cap - 1;
        for (id, nd) in self.nodes.iter().enumerate() {
            let mut pos = (nd.key as usize) & mask;
            while new_slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = (id as u32) + 1;
        }
        self.intern_slots = new_slots;
    }

    #[inline]
    fn push_node(&mut self, canon: BattleState, key: u64, v_lo: f64, v_hi: f64) -> u32 {
        if (self.nodes.len() + 1) * 2 > self.intern_slots.len() {
            self.grow_intern_table();
        }
        let id = self.nodes.len() as u32;
        let srank = self.active_stall.and_then(|cls| cls.rank(&canon));
        self.nodes.push(Node::new_frontier(canon, key));
        self.bounds.push([v_lo, v_hi]);
        self.exhausted.push((0, 0));
        self.stall_ranks.push(srank);
        self.in_path.push(0);

        let mask = self.intern_slots.len() - 1;
        let mut pos = (key as usize) & mask;
        while self.intern_slots[pos] != 0 {
            pos = (pos + 1) & mask;
        }
        self.intern_slots[pos] = id + 1;
        id
    }

    fn get_or_insert(&mut self, state: BattleState, info: &BattleStatic) -> u32 {
        let canon = canonicalize_for_graph(state, self.quotient_mask);
        let key = canon.state_key();
        if let Some(id) = self.lookup_intern(&canon, key) {
            if let Some(cls) = self.active_stall {
                if self.stall_ranks[id as usize].is_none() {
                    self.stall_ranks[id as usize] = cls.rank(&canon);
                }
            }
            return id;
        }
        let (v_lo, v_hi) = match canon.winner() {
            Winner::P1 => (1.0, 1.0),
            Winner::P2 => (0.0, 0.0),
            Winner::Tie => (0.5, 0.5),
            Winner::Ongoing => match certify_position(&canon, info) {
                Cert::Unknown => (0.0, 1.0),
                c => {
                    self.cert_hits += 1;
                    let v = c.to_p1_value().unwrap();
                    (v, v)
                }
            },
        };
        self.push_node(canon, key, v_lo, v_hi)
    }

    #[inline]
    fn intern_child_state(
        &mut self,
        parent_state: &BattleState,
        child_st: BattleState,
        key: u64,
        info: &BattleStatic,
        cfg: &BoundConfig,
    ) -> (u32, f64) {
        match child_st.winner() {
            Winner::P1 => (CHILD_INLINE, 1.0),
            Winner::P2 => (CHILD_INLINE, 0.0),
            Winner::Tie => (CHILD_INLINE, 0.5),
            Winner::Ongoing => {
                if let Some(cls) = self.active_stall {
                    if !cls.check_edge(parent_state, &child_st) {
                        self.active_stall = None;
                    }
                }
                if let Some(existing) = self.lookup_intern(&child_st, key) {
                    if let Some(cls) = self.active_stall {
                        if self.stall_ranks[existing as usize].is_none() {
                            self.stall_ranks[existing as usize] = cls.rank(&child_st);
                        }
                    }
                    (existing, 0.0)
                } else if let Some(cv) = certify_position(&child_st, info).to_p1_value() {
                    self.cert_hits += 1;
                    (CHILD_INLINE, cv)
                } else if self.nodes.len() < cfg.node_budget {
                    (self.push_node(child_st, key, 0.0, 1.0), 0.0)
                } else {
                    self.hit_node_budget = true;
                    (CHILD_BUDGET_CAP, 0.0)
                }
            }
        }
    }

    fn ingest_bracket_evals(
        &mut self,
        nid: u32,
        cidx: usize,
        evals: &[BracketEval],
        info: &BattleStatic,
        cfg: &BoundConfig,
    ) {
        let parent_state = self.nodes[nid as usize].state;
        for &ev in evals {
            match ev {
                BracketEval::Single { prob, state, key } => {
                    let (cid, iv) = self.intern_child_state(&parent_state, state, key, info, cfg);
                    let cell = &mut self.nodes[nid as usize].cells[cidx];
                    if cid == CHILD_INLINE {
                        cell.folded_lo += prob * iv;
                        cell.folded_hi += prob * iv;
                    } else if cid == CHILD_BUDGET_CAP {
                        cell.folded_hi += prob;
                    } else {
                        let b = self.bounds[cid as usize];
                        if b[1] - b[0] <= CLOSED_EPS {
                            let v = 0.5 * (b[0] + b[1]);
                            cell.folded_lo += prob * v;
                            cell.folded_hi += prob * v;
                        } else {
                            // Merge probability if same open child already present
                            if let Some(slot) =
                                cell.open_children.iter_mut().find(|(c, _)| *c == cid)
                            {
                                slot.1 += prob;
                            } else {
                                cell.open_children.push((cid, prob));
                            }
                        }
                    }
                }
                BracketEval::SoundBracket {
                    prob,
                    s_worst,
                    key_worst,
                    s_best,
                    key_best,
                    n_rolls,
                    ranges,
                    script_len,
                    script,
                } => {
                    let (lo_cid, lo_iv) =
                        self.intern_child_state(&parent_state, s_worst, key_worst, info, cfg);
                    let (hi_cid, hi_iv) =
                        self.intern_child_state(&parent_state, s_best, key_best, info, cfg);
                    let blo = cid_bounds(lo_cid, lo_iv, &self.bounds);
                    let bhi = cid_bounds(hi_cid, hi_iv, &self.bounds);
                    let cell = &mut self.nodes[nid as usize].cells[cidx];
                    if bhi[1] - blo[0] <= CLOSED_EPS {
                        let v = 0.5 * (blo[0] + bhi[1]);
                        cell.folded_lo += prob * v;
                        cell.folded_hi += prob * v;
                    } else {
                        cell.brackets.push(BracketEntry {
                            prob,
                            lo_cid,
                            lo_inline: lo_iv,
                            hi_cid,
                            hi_inline: hi_iv,
                            n_rolls,
                            ranges,
                            script_len,
                            script,
                        });
                    }
                }
                BracketEval::NeedsSplit { .. } | BracketEval::FallbackExact => {}
            }
        }
    }

    fn fallback_cell_to_exact(
        &mut self,
        nid: u32,
        cidx: usize,
        actions: [Action; 2],
        runs: u32,
        info: &BattleStatic,
        cfg: &BoundConfig,
    ) -> u32 {
        let state = self.nodes[nid as usize].state;
        let mut cell = Cell::new_exact(cfg.roll_mode, self.quotient_mask);
        let w = match &mut cell.driver {
            CellDriver::Exact(ch) => ch.expand_more(&state, info, actions, runs, 0.0),
            CellDriver::Bracketed(_) => 0,
        };
        self.nodes[nid as usize].cells[cidx] = cell;
        self.sync_cell_children_at(nid, cidx, info, cfg);
        w
    }

    fn sync_cell_children_at(
        &mut self,
        nid: u32,
        cidx: usize,
        info: &BattleStatic,
        cfg: &BoundConfig,
    ) {
        let parent_state = self.nodes[nid as usize].state;
        let (start, end) = {
            let cell = &self.nodes[nid as usize].cells[cidx];
            match &cell.driver {
                CellDriver::Exact(ch) => (cell.child_ids.len(), ch.outcomes.len()),
                CellDriver::Bracketed(_) => return,
            }
        };
        for k in start..end {
            let (key, _, child_st) = match &self.nodes[nid as usize].cells[cidx].driver {
                CellDriver::Exact(ch) => ch.outcomes[k],
                CellDriver::Bracketed(_) => unreachable!(),
            };
            let (cid, inline_v) =
                self.intern_child_state(&parent_state, child_st, key, info, cfg);
            let cell = &mut self.nodes[nid as usize].cells[cidx];
            cell.child_ids.push(cid);
            cell.inline_val.push(inline_v);
        }
        self.nodes[nid as usize].cells[cidx].compact_if_exhausted(&self.bounds);
    }

    fn expand_node(
        &mut self,
        nid: u32,
        rem_work: u32,
        info: &BattleStatic,
        cfg: &BoundConfig,
    ) -> u32 {
        let state = self.nodes[nid as usize].state;
        let m0 = legal_actions(&state, info, 0);
        let m1 = legal_actions(&state, info, 1);
        let mut p1_acts = [Action::PASS; MAX_MAT];
        let mut p2_acts = [Action::PASS; MAX_MAT];
        let m = m0.count().clamp(1, MAX_MAT);
        let n = m1.count().clamp(1, MAX_MAT);
        if m0.is_empty() {
            p1_acts[0] = Action::PASS;
        } else {
            for i in 0..m {
                p1_acts[i] = m0.nth(i);
            }
        }
        if m1.is_empty() {
            p2_acts[0] = Action::PASS;
        } else {
            for j in 0..n {
                p2_acts[j] = m1.nth(j);
            }
        }

        let qmask = self.quotient_mask;
        let allow_bracket = cfg.monotone_roll_bracket && cfg.roll_mode == DamageRollMode::Exact39;
        let mut cells = Vec::with_capacity(m * n);
        let mut pending_evals: Vec<(usize, Vec<BracketEval>)> = Vec::new();
        let mut work = 0u32;

        for i in 0..m {
            for j in 0..n {
                let acts = [p1_acts[i], p2_acts[j]];
                let budget_left = rem_work.saturating_sub(work);
                let cell_runs = cfg.init_cell_runs.min(budget_left);
                let bmask = if allow_bracket && cell_runs >= 2 {
                    cell_monotone_bracket_mask(&state, info, acts)
                } else {
                    0
                };
                if bmask != 0 {
                    let mut cell = Cell::new_bracketed(bmask, qmask);
                    let mut evs = Vec::new();
                    let (w, fb) = match &mut cell.driver {
                        CellDriver::Bracketed(br) => {
                            br.expand_more(&state, info, acts, cell_runs, &mut evs)
                        }
                        CellDriver::Exact(_) => (0, false),
                    };
                    work += w;
                    if fb {
                        let fb_runs = cfg.init_cell_runs.min(rem_work.saturating_sub(work));
                        let mut ex = Cell::new_exact(cfg.roll_mode, qmask);
                        if fb_runs > 0 {
                            if let CellDriver::Exact(ch) = &mut ex.driver {
                                work += ch.expand_more(&state, info, acts, fb_runs, 0.0);
                            }
                        }
                        cells.push(ex);
                    } else {
                        pending_evals.push((i * n + j, evs));
                        cells.push(cell);
                    }
                } else {
                    let mut cell = Cell::new_exact(cfg.roll_mode, qmask);
                    if cell_runs > 0 {
                        if let CellDriver::Exact(ch) = &mut cell.driver {
                            work += ch.expand_more(&state, info, acts, cell_runs, 0.0);
                        }
                    }
                    cells.push(cell);
                }
            }
        }

        {
            let nd = &mut self.nodes[nid as usize];
            nd.p1_acts = p1_acts;
            nd.p2_acts = p2_acts;
            nd.m = m;
            nd.n = n;
            nd.row_alive = ((1u16 << m) - 1) as u8;
            nd.col_alive = ((1u16 << n) - 1) as u8;
            nd.cells = cells;
            nd.expanded = true;
        }

        for (cidx, evs) in pending_evals {
            self.ingest_bracket_evals(nid, cidx, &evs, info, cfg);
        }
        for cidx in 0..(m * n) {
            self.sync_cell_children_at(nid, cidx, info, cfg);
        }
        self.backup_node(nid, None, true, cfg);
        work
    }

    fn backup_node(
        &mut self,
        nid: u32,
        dirty_cell: Option<usize>,
        force_lp: bool,
        cfg: &BoundConfig,
    ) -> bool {
        let already_closed = self.is_closed(nid);
        if already_closed && dirty_cell.is_none() && !force_lp {
            return false;
        }
        let (m, n, row_alive, col_alive) = {
            let nd = &self.nodes[nid as usize];
            if !nd.expanded {
                return false;
            }
            (nd.m, nd.n, nd.row_alive, nd.col_alive)
        };

        let mut any_cell_changed = force_lp;
        if let Some(cidx) = dirty_cell {
            let cell = &mut self.nodes[nid as usize].cells[cidx];
            let (clo, chi) = cell.recompute_bounds(&self.bounds);
            if (clo - cell.lo).abs() > 1e-13 || (chi - cell.hi).abs() > 1e-13 {
                cell.lo = clo;
                cell.hi = chi;
                any_cell_changed = true;
            }
        } else {
            let nd = &mut self.nodes[nid as usize];
            for i in 0..m {
                if !already_closed && (row_alive & (1 << i)) == 0 {
                    continue;
                }
                for j in 0..n {
                    if !already_closed && (col_alive & (1 << j)) == 0 {
                        continue;
                    }
                    let cell = &mut nd.cells[i * n + j];
                    let (clo, chi) = cell.recompute_bounds(&self.bounds);
                    if (clo - cell.lo).abs() > 1e-13 || (chi - cell.hi).abs() > 1e-13 {
                        cell.lo = clo;
                        cell.hi = chi;
                        any_cell_changed = true;
                    }
                }
            }
        }

        if already_closed || !any_cell_changed {
            return false;
        }

        let mut full_lo = [[0.0f64; MAX_MAT]; MAX_MAT];
        let mut full_hi = [[1.0f64; MAX_MAT]; MAX_MAT];
        {
            let nd = &self.nodes[nid as usize];
            for i in 0..m {
                if (row_alive & (1 << i)) == 0 {
                    continue;
                }
                for j in 0..n {
                    if (col_alive & (1 << j)) == 0 {
                        continue;
                    }
                    let cell = &nd.cells[i * n + j];
                    full_lo[i][j] = cell.lo;
                    full_hi[i][j] = cell.hi;
                }
            }
        }

        let (new_r, new_c) = if cfg.certified_pruning {
            prune_interval_dominated(&full_lo, &full_hi, row_alive, col_alive, m, n)
        } else {
            (row_alive, col_alive)
        };

        let mut r_map = [0usize; MAX_MAT];
        let mut c_map = [0usize; MAX_MAT];
        let mut mr = 0usize;
        let mut nc = 0usize;
        for i in 0..m {
            if (new_r & (1 << i)) != 0 {
                r_map[mr] = i;
                mr += 1;
            }
        }
        for j in 0..n {
            if (new_c & (1 << j)) != 0 {
                c_map[nc] = j;
                nc += 1;
            }
        }

        let mut sub_lo = [[0.0f64; MAX_MAT]; MAX_MAT];
        let mut sub_hi = [[1.0f64; MAX_MAT]; MAX_MAT];
        for ri in 0..mr {
            for cj in 0..nc {
                sub_lo[ri][cj] = full_lo[r_map[ri]][c_map[cj]];
                sub_hi[ri][cj] = full_hi[r_map[ri]][c_map[cj]];
            }
        }
        let sol = solve_interval_matrix(&sub_lo, &sub_hi, mr, nc);

        let b = &mut self.bounds[nid as usize];
        let old_v_lo = b[0];
        let old_v_hi = b[1];
        b[0] = b[0].max(sol.v_lo).min(1.0);
        b[1] = b[1].min(sol.v_hi).max(b[0]);
        let changed = (b[0] - old_v_lo).abs() > 1e-13 || (old_v_hi - b[1]).abs() > 1e-13;

        let nd = &mut self.nodes[nid as usize];
        nd.row_alive = new_r;
        nd.col_alive = new_c;
        nd.p_lo = [0.0; MAX_MAT];
        nd.q_lo = [0.0; MAX_MAT];
        nd.p_hi = [0.0; MAX_MAT];
        nd.q_hi = [0.0; MAX_MAT];
        for ri in 0..mr {
            nd.p_lo[r_map[ri]] = sol.lo_sol.row_strat[ri];
            nd.p_hi[r_map[ri]] = sol.hi_sol.row_strat[ri];
        }
        for cj in 0..nc {
            nd.q_lo[c_map[cj]] = sol.lo_sol.col_strat[cj];
            nd.q_hi[c_map[cj]] = sol.hi_sol.col_strat[cj];
        }
        nd.gap_lo = sol.lo_sol.gap();
        nd.gap_hi = sol.hi_sol.gap();
        changed
    }

    /// Directed `support_br_scheduling` cell selector (`O(m * n) <= 36`, exact legacy math).
    /// Alternates Lower/Upper witness support × optimistic best-response replies, with periodic
    /// fair coverage every 32nd visit so no unresolved live cell starves.
    fn select_cell(
        &mut self,
        nid: u32,
        direction: Option<BoundDirection>,
        skipped_cells_mask: u64,
        cfg: &BoundConfig,
    ) -> Option<(usize, usize, usize)> {
        const FAIR_PERIOD: u32 = 32;
        const EPS: f64 = 1e-12;

        let nd = &mut self.nodes[nid as usize];
        nd.select_count = nd.select_count.wrapping_add(1);
        let m = nd.m;
        let n = nd.n;

        // Collect unresolved non-skipped alive cells on stack (`<= 36`)
        let mut unres = [(0usize, 0usize, 0usize); MAX_MAT * MAX_MAT];
        let mut unres_len = 0usize;
        for i in 0..m {
            if (nd.row_alive & (1 << i)) == 0 {
                continue;
            }
            for j in 0..n {
                if (nd.col_alive & (1 << j)) == 0 {
                    continue;
                }
                let cidx = i * n + j;
                if (skipped_cells_mask & (1u64 << cidx)) != 0 {
                    continue;
                }
                let gap = (nd.cells[cidx].hi - nd.cells[cidx].lo).max(0.0);
                if gap <= CLOSED_EPS {
                    continue;
                }
                unres[unres_len] = (i, j, cidx);
                unres_len += 1;
            }
        }
        if unres_len == 0 {
            return None;
        }

        if cfg.support_br_scheduling && nd.select_count % FAIR_PERIOD == 0 {
            let pick = unres[nd.fair_cursor % unres_len];
            nd.fair_cursor = nd.fair_cursor.wrapping_add(1);
            return Some(pick);
        }

        let dir = if cfg.support_br_scheduling {
            direction.or_else(|| {
                if nd.select_count % 2 == 0 {
                    Some(BoundDirection::Lower)
                } else {
                    Some(BoundDirection::Upper)
                }
            })
        } else {
            None
        };

        let mut best: Option<(usize, usize, usize)> = None;
        let mut best_score = -1.0f64;

        match dir {
            Some(BoundDirection::Lower) => {
                // Raise `v_lo`: prioritize `p_lo[i]` crossed with P2's best-response cols `j`
                let mut g = [0.0f64; MAX_MAT];
                let mut best_resp = f64::INFINITY;
                for j in 0..n {
                    if (nd.col_alive & (1 << j)) == 0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for i in 0..m {
                        if (nd.row_alive & (1 << i)) != 0 {
                            acc += nd.p_lo[i] * nd.cells[i * n + j].lo;
                        }
                    }
                    g[j] = acc;
                    if acc < best_resp {
                        best_resp = acc;
                    }
                }
                for &(i, j, cidx) in &unres[..unres_len] {
                    let gap = (nd.cells[cidx].hi - nd.cells[cidx].lo).max(0.0);
                    let support = nd.p_lo[i] * nd.q_lo[j];
                    let br = if g[j] <= best_resp + nd.gap_lo + EPS {
                        nd.p_lo[i]
                    } else {
                        0.0
                    };
                    let weight = support.max(br).max(1e-4 * (nd.p_lo[i] + nd.p_hi[i]).max(0.02));
                    let score = weight * gap;
                    if score > best_score {
                        best_score = score;
                        best = Some((i, j, cidx));
                    }
                }
            }
            Some(BoundDirection::Upper) => {
                // Lower `v_hi`: prioritize `q_hi[j]` crossed with P1's best-response rows `i`
                let mut g = [0.0f64; MAX_MAT];
                let mut best_resp = f64::NEG_INFINITY;
                for i in 0..m {
                    if (nd.row_alive & (1 << i)) == 0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for j in 0..n {
                        if (nd.col_alive & (1 << j)) != 0 {
                            acc += nd.q_hi[j] * nd.cells[i * n + j].hi;
                        }
                    }
                    g[i] = acc;
                    if acc > best_resp {
                        best_resp = acc;
                    }
                }
                for &(i, j, cidx) in &unres[..unres_len] {
                    let gap = (nd.cells[cidx].hi - nd.cells[cidx].lo).max(0.0);
                    let support = nd.p_hi[i] * nd.q_hi[j];
                    let br = if g[i] >= best_resp - nd.gap_hi - EPS {
                        nd.q_hi[j]
                    } else {
                        0.0
                    };
                    let weight = support.max(br).max(1e-4 * (nd.q_lo[j] + nd.q_hi[j]).max(0.02));
                    let score = weight * gap;
                    if score > best_score {
                        best_score = score;
                        best = Some((i, j, cidx));
                    }
                }
            }
            None => {
                for &(i, j, cidx) in &unres[..unres_len] {
                    let gap = (nd.cells[cidx].hi - nd.cells[cidx].lo).max(0.0);
                    let wi = nd.p_lo[i].max(nd.p_hi[i]).max(0.02);
                    let wj = nd.q_lo[j].max(nd.q_hi[j]).max(0.02);
                    let score = wi * wj * gap;
                    if score > best_score {
                        best_score = score;
                        best = Some((i, j, cidx));
                    }
                }
            }
        }
        best
    }

    #[inline]
    fn use_stall_closure(&self, cfg: &BoundConfig) -> bool {
        if !cfg.stall_scheduling || self.active_stall.is_none() {
            return false;
        }
        match cfg.resource_closure_nodes {
            Some(thresh) => self.nodes.len() >= thresh,
            None => self.nodes.len().saturating_mul(4) >= cfg.node_budget.saturating_mul(3),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trial(
        &mut self,
        cur: u32,
        rem_depth: usize,
        rem_work: u32,
        forced_cell: Option<usize>,
        direction: Option<BoundDirection>,
        info: &BattleStatic,
        cfg: &BoundConfig,
    ) -> (bool, bool, u32, bool) {
        if forced_cell.is_none() && self.is_closed(cur) {
            return (false, false, 0, false);
        }
        let epoch = self.solve_epoch;
        let ex = self.exhausted[cur as usize];
        if forced_cell.is_none() && ex.0 == epoch && (ex.1 as usize) >= rem_depth {
            return (false, false, 0, false);
        }
        if !self.nodes[cur as usize].expanded {
            if rem_work == 0 {
                return (false, false, 0, false);
            }
            let old_b = self.bounds[cur as usize];
            let w = self.expand_node(cur, rem_work, info, cfg);
            let new_b = self.bounds[cur as usize];
            let changed =
                (new_b[0] - old_b[0]).abs() > 1e-13 || (old_b[1] - new_b[1]).abs() > 1e-13;
            return (true, changed, w, false);
        }

        let mut skipped_cells_mask: u64 = 0;
        let mut skipped_children: Vec<u32> = Vec::new();
        let mut any_cycle = false;
        let mut first_iter = true;

        loop {
            let picked = if first_iter && forced_cell.is_some() {
                first_iter = false;
                let cidx = forced_cell.unwrap();
                let n = self.nodes[cur as usize].n;
                Some((cidx / n, cidx % n, cidx))
            } else {
                first_iter = false;
                if forced_cell.is_some() {
                    return (false, false, 0, any_cycle);
                }
                self.select_cell(cur, direction, skipped_cells_mask, cfg)
            };

            let Some((ci, cj, cidx)) = picked else {
                if !any_cycle {
                    let ex = &mut self.exhausted[cur as usize];
                    if ex.0 != epoch || (ex.1 as usize) < rem_depth {
                        *ex = (epoch, rem_depth as u8);
                    }
                }
                return (false, false, 0, any_cycle);
            };

            let closure_ranks = if self.use_stall_closure(cfg) {
                Some(self.stall_ranks.as_slice())
            } else {
                None
            };

            let (best_act, live_lo, live_hi, cell_cycle, pending) = {
                let cell = &self.nodes[cur as usize].cells[cidx];
                let (ba, llo, lhi, cyc) = cell.select_best_action(
                    &self.bounds,
                    &self.exhausted,
                    closure_ranks,
                    direction,
                    epoch,
                    rem_depth,
                    &self.in_path,
                    &skipped_children,
                );
                (ba, llo, lhi, cyc, cell.pending_mass())
            };
            any_cycle |= cell_cycle;

            let cell_stale = {
                let cell = &self.nodes[cur as usize].cells[cidx];
                live_lo > cell.lo + 1e-11 || live_hi < cell.hi - 1e-11
            };
            if cell_stale {
                let changed = self.backup_node(cur, Some(cidx), false, cfg);
                if self.is_closed(cur) || changed {
                    return (true, changed, 0, any_cycle);
                }
                continue;
            }

            if pending <= CLOSED_EPS && best_act.is_none() {
                skipped_cells_mask |= 1u64 << cidx;
                continue;
            }

            let should_refine = pending > CLOSED_EPS
                && match best_act {
                    None => true,
                    Some(act) => act.imp() <= pending.max(cfg.descend_floor),
                };

            if should_refine {
                let ref_runs = cfg.refine_cell_runs.min(rem_work);
                if ref_runs == 0 {
                    return (false, false, 0, any_cycle);
                }
                let (st, a0, a1) = {
                    let nd = &self.nodes[cur as usize];
                    (nd.state, nd.p1_acts[ci], nd.p2_acts[cj])
                };
                let is_bracketed = matches!(
                    self.nodes[cur as usize].cells[cidx].driver,
                    CellDriver::Bracketed(_)
                );
                let w = if is_bracketed {
                    if ref_runs < 2 {
                        self.fallback_cell_to_exact(cur, cidx, [a0, a1], ref_runs, info, cfg)
                    } else {
                        let mut evs = Vec::new();
                        let (bw, fb) = match &mut self.nodes[cur as usize].cells[cidx].driver {
                            CellDriver::Bracketed(br) => {
                                br.expand_more(&st, info, [a0, a1], ref_runs, &mut evs)
                            }
                            CellDriver::Exact(_) => (0, false),
                        };
                        if fb {
                            let fb_runs = cfg.refine_cell_runs.min(rem_work.saturating_sub(bw));
                            bw + self.fallback_cell_to_exact(
                                cur,
                                cidx,
                                [a0, a1],
                                fb_runs,
                                info,
                                cfg,
                            )
                        } else {
                            self.ingest_bracket_evals(cur, cidx, &evs, info, cfg);
                            bw
                        }
                    }
                } else {
                    let ew = match &mut self.nodes[cur as usize].cells[cidx].driver {
                        CellDriver::Exact(ch) => {
                            ch.expand_more(&st, info, [a0, a1], ref_runs, 0.0)
                        }
                        CellDriver::Bracketed(_) => 0,
                    };
                    self.sync_cell_children_at(cur, cidx, info, cfg);
                    ew
                };
                let changed = self.backup_node(cur, Some(cidx), false, cfg);
                return (w > 0, changed, w, any_cycle);
            }

            match best_act.unwrap() {
                CellAction::SplitBracket(bidx, _) => {
                    if rem_work < 2 {
                        return (false, false, 0, any_cycle);
                    }
                    let (st, a0, a1) = {
                        let nd = &self.nodes[cur as usize];
                        (nd.state, nd.p1_acts[ci], nd.p2_acts[cj])
                    };
                    let be = self.nodes[cur as usize].cells[cidx].brackets.swap_remove(bidx);
                    let mut evs = Vec::new();
                    let (sw, fb) = match &mut self.nodes[cur as usize].cells[cidx].driver {
                        CellDriver::Bracketed(br) => br.split_until_sound(
                            &st,
                            info,
                            [a0, a1],
                            &be.script[..be.script_len as usize],
                            be.n_rolls,
                            be.ranges,
                            be.prob,
                            &mut evs,
                        ),
                        CellDriver::Exact(_) => (0, false),
                    };
                    let w = if fb {
                        let fb_runs = cfg.refine_cell_runs.min(rem_work.saturating_sub(sw));
                        sw + self.fallback_cell_to_exact(
                            cur,
                            cidx,
                            [a0, a1],
                            fb_runs,
                            info,
                            cfg,
                        )
                    } else {
                        self.ingest_bracket_evals(cur, cidx, &evs, info, cfg);
                        sw
                    };
                    let changed = self.backup_node(cur, Some(cidx), false, cfg);
                    return (w > 0, changed, w, any_cycle);
                }
                CellAction::Descend(cid, _) => {
                    self.in_path[cid as usize] = 1;
                    let (child_prog, child_changed, child_w, child_cycle) =
                        self.run_trial(cid, rem_depth - 1, rem_work, None, direction, info, cfg);
                    self.in_path[cid as usize] = 0;
                    any_cycle |= child_cycle;

                    if child_prog {
                        let changed = if child_changed {
                            self.backup_node(cur, Some(cidx), false, cfg)
                        } else {
                            false
                        };
                        return (true, changed, child_w, any_cycle);
                    }
                    skipped_children.push(cid);
                }
            }
        }
    }

    fn root_payoffs_by_id(&self, nid: u32) -> Option<RootPayoffs> {
        let nd = &self.nodes[nid as usize];
        if !nd.expanded {
            return None;
        }
        let mut cells = Vec::with_capacity(nd.m * nd.n);
        for c in &nd.cells {
            cells.push(Bounds { lo: c.lo, hi: c.hi });
        }
        let b = self.bounds[nid as usize];
        Some(RootPayoffs {
            actions: [nd.p1_acts[..nd.m].to_vec(), nd.p2_acts[..nd.n].to_vec()],
            cells,
            value: Bounds { lo: b[0], hi: b[1] },
        })
    }

    /// Expose root payoff interval matrix (`m × n`, P1 perspective) after solving.
    pub fn root_payoffs(&self, root_state: &BattleState) -> Option<RootPayoffs> {
        let canon = canonicalize_for_graph(*root_state, self.quotient_mask);
        let nid = self.lookup_intern(&canon, canon.state_key())?;
        self.root_payoffs_by_id(nid)
    }

    fn correlation_model_by_id(&self, nid: u32, policies: [Vec<f64>; 2]) -> Option<RootCorrelation> {
        let nd = &self.nodes[nid as usize];
        if !nd.expanded || policies[0].len() != nd.m || policies[1].len() != nd.n {
            return None;
        }
        let mut raw_cells = Vec::with_capacity(nd.cells.len());
        let mut child_set = BTreeSet::new();
        for c in &nd.cells {
            let (fixed, pending_mass, succ) = c.export_affine(&self.bounds);
            for &(cid, _) in &succ {
                child_set.insert(cid);
            }
            raw_cells.push((fixed, pending_mass, succ));
        }
        let mut index = HashMap::with_capacity(child_set.len());
        let mut children = Vec::with_capacity(child_set.len());
        for (i, cid) in child_set.into_iter().enumerate() {
            index.insert(cid, i);
            children.push(self.bounds[cid as usize]);
        }
        let cells = raw_cells
            .into_iter()
            .map(|(fixed, pending_mass, succ)| AffineCell {
                fixed,
                pending_mass,
                successors: succ.into_iter().map(|(cid, p)| (index[&cid], p)).collect(),
            })
            .collect();
        let cell_bounds = nd.cells.iter().map(|c| [c.lo, c.hi]).collect();
        Some(RootCorrelation {
            dimensions: [nd.m, nd.n],
            cell_bounds,
            children,
            cells,
            policies,
        })
    }

    /// Build shared-successor `RootCorrelation` using the solver's current LP strategies.
    pub fn root_correlation(&self, root_state: &BattleState) -> Option<RootCorrelation> {
        let canon = canonicalize_for_graph(*root_state, self.quotient_mask);
        let nid = self.lookup_intern(&canon, canon.state_key())?;
        let nd = &self.nodes[nid as usize];
        if !nd.expanded {
            return None;
        }
        let policies = [nd.p_lo[..nd.m].to_vec(), nd.q_hi[..nd.n].to_vec()];
        self.correlation_model_by_id(nid, policies)
    }

    /// Build shared-successor `RootCorrelation` for arbitrary candidate mixed policies.
    pub fn root_correlation_for_policies(
        &self,
        root_state: &BattleState,
        policies: [Vec<f64>; 2],
    ) -> Option<RootCorrelation> {
        let canon = canonicalize_for_graph(*root_state, self.quotient_mask);
        let nid = self.lookup_intern(&canon, canon.state_key())?;
        self.correlation_model_by_id(nid, policies)
    }

    /// Evaluate unclosed root cells using an external leaf evaluator `v_leaf(state, info) ∈ [0, 1]`,
    /// combining each open child's sound `[lo, hi]` with `(1 - v_leaf) * lo + v_leaf * hi`
    /// (`ARCHITECTURE.md §1 #3`) while preserving exact `[lo, hi]` containment.
    ///
    /// Evaluates both `Bracketed` endpoints (`be.lo_cid`, `be.hi_cid`) and replaces any unexpanded
    /// `pending_mass` / `CHILD_BUDGET_CAP` mass with a 1-step mid-roll `leaf_fn` fallback rather
    /// than a hardcoded `0.5` stub.
    pub fn guided_root_matrix<F>(
        &self,
        root_state: &BattleState,
        info: &BattleStatic,
        mut leaf_fn: F,
    ) -> Option<([[f64; MAX_MAT]; MAX_MAT], usize, usize)>
    where
        F: FnMut(&BattleState, &BattleStatic) -> f64,
    {
        struct GuidedMidRng {
            speed_tie_p2: bool,
            tied: bool,
        }
        impl BattleRng for GuidedMidRng {
            fn random(&mut self, n: u32) -> u32 {
                n / 2
            }
            fn random_chance(&mut self, num: u32, den: u32) -> bool {
                num * 2 >= den
            }
            fn damage_roll(&mut self) -> u32 {
                236
            }
            fn speed_tie(&mut self) -> bool {
                self.tied = true;
                self.speed_tie_p2
            }
            fn quick_claw_pair(&mut self, _: bool, _: bool) -> [bool; 2] {
                [false, false]
            }
        }

        let canon = canonicalize_for_graph(*root_state, self.quotient_mask);
        let nid = self.lookup_intern(&canon, canon.state_key())?;
        let nd = &self.nodes[nid as usize];
        if !nd.expanded {
            return None;
        }
        let mut child_cache: HashMap<u32, f64> = HashMap::new();
        let mut eval_cid = |cid: u32, inline: f64, lf: &mut F| -> f64 {
            if cid == CHILD_INLINE {
                return inline;
            }
            if let Some(&cached) = child_cache.get(&cid) {
                return cached;
            }
            let b = self.bounds[cid as usize];
            let v = if b[1] - b[0] <= CLOSED_EPS {
                0.5 * (b[0] + b[1])
            } else {
                let raw = lf(&self.nodes[cid as usize].state, info).clamp(0.0, 1.0);
                (1.0 - raw) * b[0] + raw * b[1]
            };
            child_cache.insert(cid, v);
            v
        };

        let mut mat = [[0.5f64; MAX_MAT]; MAX_MAT];
        for i in 0..nd.m {
            for j in 0..nd.n {
                let c = &nd.cells[i * nd.n + j];
                if c.hi - c.lo <= CLOSED_EPS {
                    mat[i][j] = 0.5 * (c.lo + c.hi);
                    continue;
                }
                let mut fb_cache: Option<f64> = None;
                let mut fallback_val = |lf: &mut F| -> f64 {
                    if let Some(v) = fb_cache {
                        return v;
                    }
                    let mut st0 = nd.state;
                    let mut r0 = GuidedMidRng {
                        speed_tie_p2: false,
                        tied: false,
                    };
                    step_noop(&mut st0, info, [nd.p1_acts[i], nd.p2_acts[j]], &mut r0);
                    let v0 = lf(&st0, info).clamp(0.0, 1.0);
                    let v = if r0.tied {
                        let mut st1 = nd.state;
                        let mut r1 = GuidedMidRng {
                            speed_tie_p2: true,
                            tied: false,
                        };
                        step_noop(&mut st1, info, [nd.p1_acts[i], nd.p2_acts[j]], &mut r1);
                        let v1 = lf(&st1, info).clamp(0.0, 1.0);
                        0.5 * (v0 + v1)
                    } else {
                        v0
                    };
                    fb_cache = Some(v);
                    v
                };

                let mut val = 0.0f64;
                let mut unexpanded = 0.0f64;
                match &c.driver {
                    CellDriver::Bracketed(br) => {
                        val += 0.5 * (c.folded_lo + c.folded_hi);
                        for &(cid, p) in &c.open_children {
                            val += p * eval_cid(cid, 0.5, &mut leaf_fn);
                        }
                        for be in &c.brackets {
                            if be.lo_cid == be.hi_cid {
                                if be.lo_cid == CHILD_BUDGET_CAP {
                                    unexpanded += be.prob;
                                } else {
                                    val += be.prob * eval_cid(be.lo_cid, be.lo_inline, &mut leaf_fn);
                                }
                            } else {
                                let blo = cid_bounds(be.lo_cid, be.lo_inline, &self.bounds);
                                let bhi = cid_bounds(be.hi_cid, be.hi_inline, &self.bounds);
                                let v_lo = if be.lo_cid == CHILD_BUDGET_CAP {
                                    fallback_val(&mut leaf_fn)
                                } else {
                                    eval_cid(be.lo_cid, be.lo_inline, &mut leaf_fn)
                                };
                                let v_hi = if be.hi_cid == CHILD_BUDGET_CAP {
                                    fallback_val(&mut leaf_fn)
                                } else {
                                    eval_cid(be.hi_cid, be.hi_inline, &mut leaf_fn)
                                };
                                let v_br = (0.5 * (v_lo + v_hi)).clamp(blo[0], bhi[1].max(blo[0]));
                                val += be.prob * v_br;
                            }
                        }
                        unexpanded += br.pending_mass();
                    }
                    CellDriver::Exact(chance) => {
                        if c.compacted {
                            val += 0.5 * (c.folded_lo + c.folded_hi);
                            for &(cid, p) in &c.open_children {
                                val += p * eval_cid(cid, 0.5, &mut leaf_fn);
                            }
                        } else {
                            for k in 0..chance.outcomes.len() {
                                let p = chance.outcomes[k].1;
                                let cid = c.child_ids[k];
                                if cid == CHILD_INLINE {
                                    val += p * c.inline_val[k];
                                } else if cid == CHILD_BUDGET_CAP {
                                    unexpanded += p;
                                } else {
                                    val += p * eval_cid(cid, 0.5, &mut leaf_fn);
                                }
                            }
                            unexpanded += chance.pending_mass();
                        }
                    }
                }
                if unexpanded > 1e-12 {
                    val += unexpanded * fallback_val(&mut leaf_fn);
                }
                mat[i][j] = val.clamp(c.lo, c.hi);
            }
        }
        Some((mat, nd.m, nd.n))
    }

    fn has_policy_loss_cert(&self, nid: u32, act_side: usize, loss_eps: f64) -> bool {
        if loss_eps <= 0.0 {
            return false;
        }
        let nd = &self.nodes[nid as usize];
        if !nd.expanded {
            return false;
        }
        // Fast pure/mixed independent check first
        let [v_lo, v_hi] = self.bounds[nid as usize];
        if act_side == 0 {
            let mut row_floor = 1.0f64;
            for j in 0..nd.n {
                if (nd.col_alive & (1 << j)) == 0 {
                    continue;
                }
                let mut ev = 0.0;
                for i in 0..nd.m {
                    if (nd.row_alive & (1 << i)) != 0 {
                        ev += nd.p_lo[i] * nd.cells[i * nd.n + j].lo;
                    }
                }
                row_floor = row_floor.min(ev);
            }
            if v_hi - row_floor <= loss_eps + 1e-12 {
                return true;
            }
        } else {
            let mut col_ceil = 0.0f64;
            for i in 0..nd.m {
                if (nd.row_alive & (1 << i)) == 0 {
                    continue;
                }
                let mut ev = 0.0;
                for j in 0..nd.n {
                    if (nd.col_alive & (1 << j)) != 0 {
                        ev += nd.q_hi[j] * nd.cells[i * nd.n + j].hi;
                    }
                }
                col_ceil = col_ceil.max(ev);
            }
            if col_ceil - v_lo <= loss_eps + 1e-12 {
                return true;
            }
        }
        // Shared-successor correlated cancellation check (closes shared-unknown subgames!)
        let policies = [nd.p_lo[..nd.m].to_vec(), nd.q_hi[..nd.n].to_vec()];
        if let Some(corr) = self.correlation_model_by_id(nid, policies) {
            if corr.loss_bounds().max_loss[act_side] <= loss_eps + 1e-12 {
                return true;
            }
        }
        false
    }

    fn init_solve_context(&mut self, root_state: &BattleState, info: &BattleStatic, cfg: &BoundConfig) {
        let qmask = if cfg.last_move_quotient {
            compute_last_move_quotient_mask(info)
        } else {
            0
        };
        if self.nodes.is_empty() {
            self.quotient_mask = qmask;
            self.roll_mode = cfg.roll_mode;
        } else if self.quotient_mask != qmask
            || self.roll_mode != cfg.roll_mode
            || (self.hit_node_budget && cfg.node_budget > self.last_node_budget)
        {
            // Incompatible quotient/roll_mode domain, OR prior solve permanently truncated children
            // into `CHILD_BUDGET_CAP` and caller now provides a larger `node_budget` -> reset cleanly!
            self.clear();
            self.quotient_mask = qmask;
            self.roll_mode = cfg.roll_mode;
        } else if self.nodes.len().saturating_mul(4) >= cfg.node_budget.saturating_mul(3) {
            // Reused across turns: clear accumulated dead nodes from prior turns when >= 75% full,
            // EXCEPT when resuming the same root or when the new root is already closed (0-work hit!).
            let canon = canonicalize_for_graph(*root_state, self.quotient_mask);
            let existing = self.lookup_intern(&canon, canon.state_key());
            let keep = existing.is_some_and(|id| {
                self.last_root_id == Some(id) || self.is_closed(id)
            });
            if !keep {
                self.clear();
                self.quotient_mask = qmask;
                self.roll_mode = cfg.roll_mode;
            }
        }
        self.last_node_budget = cfg.node_budget;
        self.active_stall = if cfg.stall_scheduling {
            classify_stall(root_state, info)
        } else {
            None
        };
        self.solve_epoch = self.solve_epoch.wrapping_add(1).max(1);
    }

    /// Solve `root_state` under `info` and `cfg` (with optional `act_side` for `policy_loss_eps`).
    pub fn solve(
        &mut self,
        root_state: &BattleState,
        info: &BattleStatic,
        act_side: usize,
        cfg: &BoundConfig,
    ) -> BoundResult {
        self.init_solve_context(root_state, info, cfg);
        let root_id = self.get_or_insert(*root_state, info);
        self.last_root_id = Some(root_id);
        let mut work_spent = 0u32;
        let mut trials = 0u32;
        let stop;

        if self.is_closed(root_id) {
            stop = BoundStop::ExactClosed;
        } else {
            if !self.nodes[root_id as usize].expanded && work_spent < cfg.work_budget {
                work_spent += self.expand_node(
                    root_id,
                    cfg.work_budget.saturating_sub(work_spent),
                    info,
                    cfg,
                );
            }
            loop {
                let [v_lo, v_hi] = self.bounds[root_id as usize];
                if self.is_closed(root_id) {
                    stop = BoundStop::ExactClosed;
                    break;
                }
                if let Some((tau_lo, tau_hi)) = cfg.threshold_band {
                    if v_lo > tau_hi {
                        stop = BoundStop::ProvenAbove;
                        break;
                    }
                    if v_hi < tau_lo {
                        stop = BoundStop::ProvenBelow;
                        break;
                    }
                    if v_lo >= tau_lo && v_hi <= tau_hi {
                        stop = BoundStop::Contained;
                        break;
                    }
                }
                if self.width_of(root_id) <= cfg.eps {
                    stop = BoundStop::WidthGoal;
                    break;
                }
                if self.has_policy_loss_cert(root_id, act_side, cfg.policy_loss_eps) {
                    stop = BoundStop::PolicyLossCertified;
                    break;
                }
                if work_spent >= cfg.work_budget {
                    stop = BoundStop::WorkBudget;
                    break;
                }
                if self.nodes.len() >= cfg.node_budget {
                    stop = BoundStop::NodeBudget;
                    break;
                }

                let dir = if cfg.support_br_scheduling {
                    if trials % 2 == 0 {
                        Some(BoundDirection::Lower)
                    } else {
                        Some(BoundDirection::Upper)
                    }
                } else {
                    None
                };

                self.in_path[root_id as usize] = 1;
                let rem_depth = cfg.max_depth.saturating_sub(1);
                let rem_work = cfg.work_budget.saturating_sub(work_spent);
                let (progressed, _changed, w, _) =
                    self.run_trial(root_id, rem_depth, rem_work, None, dir, info, cfg);
                self.in_path[root_id as usize] = 0;
                work_spent += w;
                trials += 1;

                if !progressed {
                    stop = if work_spent >= cfg.work_budget {
                        BoundStop::WorkBudget
                    } else {
                        BoundStop::DepthLimited
                    };
                    break;
                }
            }
        }

        let [v_lo, v_hi] = self.bounds[root_id as usize];
        let r = &self.nodes[root_id as usize];
        let has_valid_lp = r.expanded
            && r.p_lo[..r.m].iter().sum::<f64>() > 0.5
            && r.q_hi[..r.n].iter().sum::<f64>() > 0.5;
        let (p1_actions, p2_actions, p1_lo_strat, p2_hi_strat) = if has_valid_lp {
            (
                r.p1_acts[..r.m].to_vec(),
                r.p2_acts[..r.n].to_vec(),
                r.p_lo[..r.m].to_vec(),
                r.q_hi[..r.n].to_vec(),
            )
        } else if r.state.winner() == Winner::Ongoing {
            // Certified root (`ExactClosed` via `cert`, even if later expanded by `solve_policy_loss_threshold`):
            // populate legal actions + exact winning witness!
            let (a0, a1) = if r.expanded {
                (r.p1_acts[..r.m].to_vec(), r.p2_acts[..r.n].to_vec())
            } else {
                let m0 = legal_actions(&r.state, info, 0);
                let m1 = legal_actions(&r.state, info, 1);
                (
                    if m0.is_empty() {
                        vec![Action::PASS]
                    } else {
                        (0..m0.count()).map(|i| m0.nth(i)).collect()
                    },
                    if m1.is_empty() {
                        vec![Action::PASS]
                    } else {
                        (0..m1.count()).map(|j| m1.nth(j)).collect()
                    },
                )
            };
            let (cert, witness) = certify_with_witness(&r.state, info);
            let mut s0 = vec![1.0 / (a0.len() as f64); a0.len()];
            let mut s1 = vec![1.0 / (a1.len() as f64); a1.len()];
            if let Some(w_act) = witness {
                match cert {
                    Cert::P1Win => {
                        if let Some(pos) = a0.iter().position(|&a| a == w_act) {
                            s0.fill(0.0);
                            s0[pos] = 1.0;
                        }
                    }
                    Cert::P2Win => {
                        if let Some(pos) = a1.iter().position(|&a| a == w_act) {
                            s1.fill(0.0);
                            s1[pos] = 1.0;
                        }
                    }
                    _ => {}
                }
            }
            (a0, a1, s0, s1)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        BoundResult {
            v_lo,
            v_hi,
            stop,
            p1_actions,
            p2_actions,
            p1_lo_strat,
            p2_hi_strat,
            work_spent,
            trials,
            nodes: self.nodes.len(),
            cert_hits: self.cert_hits,
        }
    }

    /// Certify whether `side`'s candidate mixed `policy` has worst-case regret `> threshold`
    /// (`AboveThreshold`) or `<= threshold` (`AtMostThreshold`), alternating between witness-reply
    /// refinement and game-value refinement (`bounds/loss_threshold.rs` mathematics).
    pub fn solve_policy_loss_threshold(
        &mut self,
        root_state: &BattleState,
        info: &BattleStatic,
        side: usize,
        policy: &[f64],
        threshold: f64,
        cfg: &BoundConfig,
    ) -> PolicyLossThresholdReport {
        assert!(side < 2 && threshold.is_finite() && (0.0..1.0).contains(&threshold));
        self.init_solve_context(root_state, info, cfg);
        let root_id = self.get_or_insert(*root_state, info);
        self.last_root_id = Some(root_id);
        let mut work_spent = 0u32;
        // Always expand non-terminal roots even if already certified by `cert`, so individual
        // suboptimal action cells can be measured against `policy`!
        if !self.nodes[root_id as usize].expanded {
            work_spent += self.expand_node(
                root_id,
                cfg.work_budget.saturating_sub(work_spent),
                info,
                cfg,
            );
        }
        let policy = normalized_policy(policy).expect("valid target policy");
        let mut cursor = 0u32;

        loop {
            let payoffs = self
                .root_payoffs_by_id(root_id)
                .expect("non-terminal root must be expanded");
            let loss = payoffs.policy_loss(side, &policy);
            let stop = if loss.lo > threshold {
                Some(PolicyLossThresholdStop::AboveThreshold)
            } else if loss.hi <= threshold {
                Some(PolicyLossThresholdStop::AtMostThreshold)
            } else if work_spent >= cfg.work_budget {
                Some(PolicyLossThresholdStop::WorkExhausted)
            } else if self.nodes.len() >= cfg.node_budget {
                Some(PolicyLossThresholdStop::NodeBudget)
            } else {
                None
            };
            if let Some(stop) = stop {
                return PolicyLossThresholdReport {
                    value_p0: payoffs.value,
                    policy_loss: loss,
                    stop,
                    work_spent,
                };
            }

            let witness = witness_cell(&payoffs, side, &policy);
            let refine_value =
                witness.is_none() || (payoffs.value.width() > 1e-12 && cursor % 2 == 0);
            cursor += 1;
            let direction = if (side == 0) == refine_value {
                Some(BoundDirection::Lower)
            } else {
                Some(BoundDirection::Upper)
            };
            let forced_cell = if refine_value { None } else { witness };

            self.in_path[root_id as usize] = 1;
            let rem_depth = cfg.max_depth.saturating_sub(1);
            let rem_work = cfg.work_budget.saturating_sub(work_spent);
            let (progressed, _changed, w, _) =
                self.run_trial(root_id, rem_depth, rem_work, forced_cell, direction, info, cfg);
            self.in_path[root_id as usize] = 0;
            work_spent += w;

            if !progressed {
                if forced_cell.is_some() && work_spent < cfg.work_budget {
                    self.in_path[root_id as usize] = 1;
                    let rw2 = cfg.work_budget.saturating_sub(work_spent);
                    let (p2, _, w2, _) =
                        self.run_trial(root_id, rem_depth, rw2, None, direction, info, cfg);
                    self.in_path[root_id as usize] = 0;
                    work_spent += w2;
                    if p2 {
                        continue;
                    }
                }
                let payoffs = self.root_payoffs_by_id(root_id).unwrap();
                let stop = if work_spent >= cfg.work_budget {
                    PolicyLossThresholdStop::WorkExhausted
                } else {
                    PolicyLossThresholdStop::DepthLimited
                };
                return PolicyLossThresholdReport {
                    value_p0: payoffs.value,
                    policy_loss: payoffs.policy_loss(side, &policy),
                    stop,
                    work_spent,
                };
            }
        }
    }
}

impl Default for BoundSolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen2_castle_engine::dex_data::{
        item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK,
    };
    use gen2_castle_engine::{init_battle, Gen5Rng, MonStatic};

    fn mk(sp: &str, lv: u8, hp: u16, st: [u16; 5], mvs: &[&str], it: &str) -> MonStatic {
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
            TYPE_DARK,
            70,
            255,
        )
    }

    #[test]
    fn closes_1v1_protect_and_accuracy_race_tightly() {
        let zap = mk(
            "Zapdos",
            55,
            215,
            [150, 145, 190, 150, 165],
            &["Thunderbolt", "Thunder"],
            "Leftovers",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Protect"],
            "Leftovers",
        );
        let info = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut st = init_battle(&info, &mut Gen5Rng::new(1));
        st.mons[0][0].set_hp(50); // Cloyster Surf KOs Zapdos if Zapdos Splashes!
        assert_eq!(certify_position(&st, &info), Cert::Unknown);

        let mut solver = BoundSolver::new();
        let res = solver.solve(&st, &info, 0, &BoundConfig::default());
        assert!(
            res.v_lo >= 0.98 && res.v_hi <= 1.00001,
            "expected near-1.0 win, got [{:.4}, {:.4}] stop={:?} work={}",
            res.v_lo,
            res.v_hi,
            res.stop,
            res.work_spent
        );
    }

    #[test]
    fn solves_mixed_1v1_rps_game_with_boom_vs_protect() {
        let lax = mk(
            "Snorlax",
            55,
            292,
            [178, 128, 128, 178, 90],
            &["Double-Edge", "Self-Destruct"],
            "",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Protect"],
            "",
        );
        let info = BattleStatic::new(
            [lax, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut st = init_battle(&info, &mut Gen5Rng::new(1));
        st.mons[0][0].set_hp(45);
        st.mons[1][0].set_hp(110);

        let mut solver = BoundSolver::new();
        let res = solver.solve(&st, &info, 0, &BoundConfig::default());
        assert!(
            res.width() <= 0.02,
            "expected tight RPS solve, got [{:.4}, {:.4}] stop={:?} work={}",
            res.v_lo,
            res.v_hi,
            res.stop,
            res.work_spent
        );
        // Verify RootPayoffs & CorrelatedLoss APIs work and enclose true loss
        let payoffs = solver.root_payoffs(&st).unwrap();
        assert_eq!(payoffs.actions[0].len(), 2);
        let corr = solver.root_correlation(&st).unwrap();
        let cl = corr.loss_bounds();
        assert!(cl.max_loss[0] <= 0.03);
        // Verify guided_root_matrix stays strictly inside `[cell.lo, cell.hi]`
        let (gmat, m, n) = solver.guided_root_matrix(&st, &info, |_, _| 0.5).unwrap();
        for i in 0..m {
            for j in 0..n {
                let cb = payoffs.cells[i * n + j];
                assert!(gmat[i][j] >= cb.lo - 1e-12 && gmat[i][j] <= cb.hi + 1e-12);
            }
        }
    }

    #[test]
    fn shared_unknown_successor_cancels_in_correlated_loss() {
        let model = RootCorrelation {
            dimensions: [2, 2],
            cell_bounds: vec![[0.0, 1.0]; 4],
            children: vec![[0.0, 1.0]],
            cells: vec![
                AffineCell {
                    fixed: [0.0, 0.0],
                    pending_mass: 0.0,
                    successors: vec![(0, 1.0)],
                };
                4
            ],
            policies: [vec![0.2, 0.8], vec![0.7, 0.3]],
        };
        let res = model.loss_bounds();
        assert!(res.cell_gap > 0.5);
        assert!(res.successor_gap < 1e-9);
        assert!(res.max_loss[0] < 1e-9 && res.max_loss[1] < 1e-9);
        assert_eq!(res.shared_children, 1);
    }

    #[test]
    fn threshold_band_and_policy_loss_threshold_certify_early() {
        let zap = mk(
            "Zapdos",
            55,
            215,
            [150, 145, 190, 150, 165],
            &["Thunderbolt", "Splash"],
            "Leftovers",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Protect"],
            "Leftovers",
        );
        let info = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut st = init_battle(&info, &mut Gen5Rng::new(1));
        st.mons[0][0].set_hp(50); // Cloyster Surf KOs Zapdos if Zapdos Splashes!

        // ProvenAbove 0.90
        let mut solver = BoundSolver::new();
        let cfg = BoundConfig {
            threshold_band: Some((0.80, 0.90)),
            ..BoundConfig::default()
        };
        let res = solver.solve(&st, &info, 0, &cfg);
        assert_eq!(res.stop, BoundStop::ProvenAbove);
        assert!(res.v_lo > 0.90);

        // Policy [0.0, 1.0] (always Splash!) must be certified AboveThreshold (> 0.10 loss)
        let mut solver2 = BoundSolver::new();
        let rep = solver2.solve_policy_loss_threshold(
            &st,
            &info,
            0,
            &[0.0, 1.0],
            0.10,
            &BoundConfig::default(),
        );
        assert_eq!(rep.stop, PolicyLossThresholdStop::AboveThreshold);
        assert!(rep.policy_loss.lo > 0.10);

        // Policy [1.0, 0.0] (always Thunderbolt!) must be certified AtMostThreshold (<= 0.05 loss)
        let rep_ok = solver2.solve_policy_loss_threshold(
            &st,
            &info,
            0,
            &[1.0, 0.0],
            0.05,
            &BoundConfig::default(),
        );
        assert_eq!(rep_ok.stop, PolicyLossThresholdStop::AtMostThreshold);
        assert!(rep_ok.policy_loss.hi <= 0.05);
    }

    #[test]
    fn canonical_interning_merges_turns_and_unobservable_last_move() {
        let zap = mk(
            "Zapdos",
            55,
            215,
            [150, 145, 190, 150, 165],
            &["Thunderbolt", "Splash"],
            "Leftovers",
        );
        let clo = mk(
            "Cloyster",
            50,
            156,
            [146, 231, 136, 96, 121],
            &["Surf", "Splash"],
            "Leftovers",
        );
        let info = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut st1 = init_battle(&info, &mut Gen5Rng::new(1));
        let mut st2 = st1;
        st2.set_turn(42);
        st2.set_last_move_slot(0, 1);
        st2.set_last_move_slot(1, 0);

        let mut solver = BoundSolver::new();
        solver.init_solve_context(&st1, &info, &BoundConfig::default());
        let id1 = solver.get_or_insert(st1, &info);
        let id2 = solver.get_or_insert(st2, &info);
        assert_eq!(
            id1, id2,
            "turn + unobservable last_move_slot must share one canonical node"
        );
        st1.mons[0][0].set_hp(200);
        let id3 = solver.get_or_insert(st1, &info);
        assert_ne!(id1, id3);
    }
}
