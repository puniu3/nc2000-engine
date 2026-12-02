//! M17e step 2 — exact endgame solver.
//!
//! Perfect-information subgame value (side-0 win probability; tie = 0.5)
//! by depth-first backward induction over `enumerate_step`'s exact chance
//! distributions. Acyclicity is guaranteed within every iterative-deepening
//! pass: `state_key` includes `turn`, every within-turn step strictly shrinks
//! the queue, and lines exceeding `t_max` (or reaching `u16::MAX` under
//! unlimited `turn_limit: None` rulesets such as `castle-free`) return the
//! sound full-uncertainty bracket `(0.0, 1.0)`. Exact values (`hi - lo < 1e-12`)
//! are memoized only when every contributing line terminates genuinely, so
//! plain memoized DFS remains sound even when `turn_limit` is `None`. The memo
//! is shared across `solve` calls (endgame positions from one game overlap
//! heavily).
//!
//! Simultaneous decision nodes are zero-sum matrix games, solved by a
//! compact tableau simplex on the classic positive-shift LP; the returned
//! value is certified by a best-response bracket (row guarantee vs column
//! guarantee) whose worst width is reported in `ExactStats` — everything
//! here is deterministic, so re-runs are bit-identical.

use nc2000_engine::battle::enumerate::enumerate_step;
use nc2000_engine::battle::SearchChoice;
use nc2000_engine::dex::Dex;
use nc2000_engine::fxhash::FxHashMap;
use nc2000_engine::state::Battle;

#[derive(Clone, Debug)]
pub struct ExactConfig {
    /// Max NEW decision states expanded per `solve` call before giving up.
    pub state_budget: usize,
    /// Per-step chance-leaf cap (passed to `enumerate_step`).
    pub leaf_cap: usize,
    /// Max chance leaves enumerated per `solve` call — the actual work
    /// bound: state count alone lets one unsolvable attempt burn
    /// states × matrix-cells × leaves engine runs before giving up.
    pub work_budget: usize,
    /// Iterative-deepening horizons, in full turns past the root.
    pub horizons: &'static [u16],
    /// Stop deepening once the root interval is at most this wide.
    pub eps: f64,
    /// Stop deepening when one horizon step narrows the interval by less
    /// than this (stall positions never converge — spend nothing more).
    pub stall_gain: f64,
}

impl Default for ExactConfig {
    fn default() -> Self {
        ExactConfig {
            state_budget: 100_000,
            leaf_cap: 100_000,
            work_budget: 2_000_000,
            horizons: &[1, 2, 4, 8, 12],
            eps: 0.02,
            stall_gain: 0.05,
        }
    }
}

/// A certified value bracket: the true game value (respecting `ruleset.turn_limit()`)
/// lies in `[lo, hi]` — chance handled exactly, lines truncated `horizon` turns
/// past the root contribute their full [0,1] uncertainty. `hi − lo` ≤ eps
/// means solved-for-practical-purposes; width 0 means fully resolved.
#[derive(Clone, Copy, Debug)]
pub struct Certified {
    pub lo: f64,
    pub hi: f64,
    pub horizon: u16,
}

impl Certified {
    pub fn mid(&self) -> f64 {
        (self.lo + self.hi) * 0.5
    }
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }
}

#[derive(Clone, Debug, Default)]
pub struct ExactStats {
    /// Decision states solved (memo size).
    pub states: usize,
    /// ACTUAL engine executions (probes and endpoint evaluations included)
    /// — the quantity budgets and benchmarks must use.
    pub chance_runs: usize,
    /// Resolved chance leaves (≠ work: merging returns leaves cheaper than
    /// one run each, probing costs runs that return no leaf).
    pub leaves: usize,
    /// Worst certified simplex bracket width seen.
    pub worst_gap: f64,
    /// Largest simultaneous matrix solved.
    pub max_matrix: [usize; 2],
}

pub struct ExactSolver<'d> {
    dex: &'d Dex,
    pub cfg: ExactConfig,
    /// Fully-resolved subgame values (interval width 0: no truncated line
    /// contributes) — true values regardless of horizon, kept forever and
    /// shared across positions. Keyed by the 128-bit dual-hash fingerprint
    /// (certificate-grade identity).
    exact_memo: FxHashMap<u128, f64>,
    /// Interval memo for the current (root, horizon) pass only.
    ival_memo: FxHashMap<u128, (f64, f64)>,
    t_max: u16,
    expanded: usize,
    work_limit: usize,
    pub stats: ExactStats,
}

impl<'d> ExactSolver<'d> {
    pub fn new(dex: &'d Dex, cfg: ExactConfig) -> Self {
        ExactSolver {
            dex,
            cfg,
            exact_memo: FxHashMap::default(),
            ival_memo: FxHashMap::default(),
            t_max: 0,
            expanded: 0,
            work_limit: 0,
            stats: ExactStats::default(),
        }
    }

    /// Certified value bracket for `b` by iterative deepening over
    /// `cfg.horizons`. Returns the tightest bracket obtained before the
    /// budget ran out, `eps` was reached, or deepening stopped paying
    /// (`stall_gain`); `None` if not even the first horizon finished.
    pub fn solve(&mut self, b: &Battle) -> Option<Certified> {
        self.expanded = 0;
        self.work_limit = self.stats.chance_runs.saturating_add(self.cfg.work_budget);
        let mut best: Option<Certified> = None;
        let mut prev_width = f64::INFINITY;
        for &h in self.cfg.horizons {
            self.t_max = b.turn.saturating_add(h);
            self.ival_memo.clear();
            let Some((lo, hi)) = self.ival(b) else { break };
            best = Some(Certified { lo, hi, horizon: h });
            let w = hi - lo;
            if w <= self.cfg.eps || (w < 0.999 && prev_width - w < self.cfg.stall_gain) {
                break;
            }
            prev_width = w;
        }
        self.stats.states = self.exact_memo.len();
        best
    }

    /// The root's equilibrium MIXTURE, not just its value.
    ///
    /// `solve` answers "what is this position worth"; this answers "what does
    /// equilibrium play actually do here", which is the only way to get a
    /// ground-truth *action rate* to hold a policy against. Built for the
    /// switching question: measuring whether the bot switches too little needs
    /// a number that is right by construction, and neither human replays (skill
    /// is a proxy, outcome is a confound) nor a perturbed-bot duel (a strength
    /// change cannot separate "switching is bad" from "this bot switches badly")
    /// supplies one.
    ///
    /// Trust the mixture only when `gap` is ~0: a truncated horizon leaves the
    /// payoff matrix bracketed, and a mixture read off the midpoint of a wide
    /// bracket is not an equilibrium of anything. Use small positions.
    pub fn solve_root(&mut self, b: &Battle) -> Option<RootEquilibrium> {
        // Resolve the tree first so the root children are memoised, then read
        // the root layer back out. Cheaper than duplicating the recursion and
        // it inherits `solve`'s iterative deepening and budgets exactly.
        let certified = self.solve(b)?;
        if crate::eval::turn_limit_outcome_value(b).is_some() {
            return None;
        }
        // Re-walk at the horizon that actually certified the value, not at
        // whatever `t_max` was left over. `solve` breaks out of its deepening
        // loop when a horizon exhausts the budget, so `t_max` can point past
        // the deepest horizon that finished while `certified` came from a
        // shallower one. Re-walking at the leftover `t_max` then re-enters the
        // unfinished region and every root entry comes back as [0, 1] — which
        // showed up as a tight `certified.width()` sitting next to an
        // `entry_gap` near 1.0, a combination that cannot be true.
        self.t_max = b.turn.saturating_add(certified.horizon);
        self.ival_memo.clear();
        self.expanded = 0;
        self.work_limit = self.stats.chance_runs.saturating_add(self.cfg.work_budget);
        let needs = b.needs_choice();
        let mut probe = b.clone();
        let a0: Vec<Option<SearchChoice>> = if needs[0] {
            probe.legal_choices(self.dex, 0).into_iter().map(Some).collect()
        } else {
            vec![None]
        };
        let a1: Vec<Option<SearchChoice>> = if needs[1] {
            probe.legal_choices(self.dex, 1).into_iter().map(Some).collect()
        } else {
            vec![None]
        };
        let (n0, n1) = (a0.len(), a1.len());
        if n0 == 0 || n1 == 0 {
            return None;
        }
        let mut mid = vec![0.0f64; n0 * n1];
        let mut worst = 0.0f64;
        for (i, &c0) in a0.iter().enumerate() {
            for (j, &c1) in a1.iter().enumerate() {
                let rem_work = self.work_limit.saturating_sub(self.stats.chance_runs);
                let cell_cap = self.cfg.leaf_cap.min(rem_work);
                if cell_cap == 0 {
                    return None;
                }
                let Some(step) = enumerate_step(self.dex, b, [c0, c1], cell_cap) else {
                    self.stats.chance_runs += cell_cap;
                    return None;
                };
                self.stats.chance_runs += step.runs;
                self.stats.leaves += step.leaves.len();
                let mut agg: FxHashMap<u128, (f64, usize)> = FxHashMap::default();
                for (idx, l) in step.leaves.iter().enumerate() {
                    let e = agg.entry(l.battle.state_key128()).or_insert((0.0, idx));
                    e.0 += l.prob;
                }
                let (mut elo, mut ehi) = (0.0, 0.0);
                for (p, idx) in agg.values() {
                    let (lo, hi) = self.ival(&step.leaves[*idx].battle)?;
                    elo += p * lo;
                    ehi += p * hi;
                }
                worst = worst.max(ehi - elo);
                mid[i * n1 + j] = (elo + ehi) * 0.5;
            }
        }
        let sol = if n0 > 1 && n1 > 1 {
            solve_matrix_full(&mid, n0, n1)
        } else if n0 == 1 && n1 > 1 {
            // Side 0 is forced; Side 1 minimizes payoff over columns.
            let (best_j, &best_v) = mid
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .expect("non-empty row");
            let mut y = vec![0.0; n1];
            y[best_j] = 1.0;
            MatrixSolution { value: best_v, gap: 0.0, x: vec![1.0], y }
        } else if n1 == 1 && n0 > 1 {
            // Side 1 is forced; Side 0 maximizes payoff over rows.
            let (best_i, &best_v) = mid
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("non-empty col");
            let mut x = vec![0.0; n0];
            x[best_i] = 1.0;
            MatrixSolution { value: best_v, gap: 0.0, x, y: vec![1.0] }
        } else {
            MatrixSolution {
                value: mid.first().copied().unwrap_or(0.5),
                gap: 0.0,
                x: vec![1.0; n0],
                y: vec![1.0; n1],
            }
        };
        Some(RootEquilibrium {
            value: sol.value,
            entry_gap: worst,
            certified,
            actions: [
                a0.iter().map(|c| c.map(|c| c.to_input(self.dex))).collect(),
                a1.iter().map(|c| c.map(|c| c.to_input(self.dex))).collect(),
            ],
            mix: [sol.x, sol.y],
        })
    }

    fn ival(&mut self, b: &Battle) -> Option<(f64, f64)> {
        if let Some(v) = crate::eval::turn_limit_outcome_value(b) {
            return Some((v, v));
        }
        let key = b.state_key128();
        if let Some(&v) = self.exact_memo.get(&key) {
            return Some((v, v));
        }
        if b.turn > self.t_max || b.turn == u16::MAX {
            return Some((0.0, 1.0)); // truncated or turn counter saturated: full uncertainty
        }
        if let Some(&iv) = self.ival_memo.get(&key) {
            return Some(iv);
        }
        if self.expanded >= self.cfg.state_budget || self.stats.chance_runs >= self.work_limit {
            return None;
        }
        self.expanded += 1;

        let needs = b.needs_choice();
        let mut probe = b.clone();
        let acts = |probe: &mut Battle, dex, side: usize, need: bool| -> Vec<Option<SearchChoice>> {
            if need {
                probe.legal_choices(dex, side).into_iter().map(Some).collect()
            } else {
                vec![None]
            }
        };
        let a0 = acts(&mut probe, self.dex, 0, needs[0]);
        let a1 = acts(&mut probe, self.dex, 1, needs[1]);
        let (n0, n1) = (a0.len(), a1.len());
        if n0 == 0 || n1 == 0 {
            return None; // defensive: a side owes a choice but has none
        }

        let mut mlo = vec![0.0f64; n0 * n1];
        let mut mhi = vec![0.0f64; n0 * n1];
        for (i, &c0) in a0.iter().enumerate() {
            for (j, &c1) in a1.iter().enumerate() {
                let rem_work = self.work_limit.saturating_sub(self.stats.chance_runs);
                let cell_cap = self.cfg.leaf_cap.min(rem_work);
                if cell_cap == 0 {
                    return None;
                }
                let Some(step) = enumerate_step(self.dex, b, [c0, c1], cell_cap) else {
                    self.stats.chance_runs += cell_cap;
                    return None;
                };
                self.stats.chance_runs += step.runs;
                self.stats.leaves += step.leaves.len();
                // Merge identical successors before recursing.
                let mut agg: FxHashMap<u128, (f64, usize)> = FxHashMap::default();
                for (idx, l) in step.leaves.iter().enumerate() {
                    let e = agg.entry(l.battle.state_key128()).or_insert((0.0, idx));
                    e.0 += l.prob;
                }
                let (mut elo, mut ehi) = (0.0, 0.0);
                for (p, idx) in agg.values() {
                    let (lo, hi) = self.ival(&step.leaves[*idx].battle)?;
                    elo += p * lo;
                    ehi += p * hi;
                }
                mlo[i * n1 + j] = elo;
                mhi[i * n1 + j] = ehi;
            }
        }

        // The matrix-game value is monotone in every payoff entry, so
        // solving the all-lo and all-hi matrices (and widening outward by each
        // LP's own certified duality gap) rigorously brackets the true value.
        let mut game = |m: &[f64], upper: bool| -> f64 {
            if n0 == 1 && n1 == 1 {
                m[0]
            } else if n1 == 1 {
                m.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            } else if n0 == 1 {
                m.iter().cloned().fold(f64::INFINITY, f64::min)
            } else {
                let (v, gap) = solve_matrix(m, n0, n1);
                self.stats.worst_gap = self.stats.worst_gap.max(gap);
                if upper {
                    (v + gap * 0.5).min(1.0)
                } else {
                    (v - gap * 0.5).max(0.0)
                }
            }
        };
        let (lo, hi) = (game(&mlo, false), game(&mhi, true));
        if n0 > 1 && n1 > 1 && n0 * n1 > self.stats.max_matrix[0] * self.stats.max_matrix[1] {
            self.stats.max_matrix = [n0, n1];
        }
        if hi - lo < 1e-12 {
            self.exact_memo.insert(key, (lo + hi) * 0.5);
        }
        self.ival_memo.insert(key, (lo, hi));
        Some((lo, hi))
    }
}

/// The root equilibrium: value, both sides' mixtures, and the evidence needed
/// to decide whether to believe the mixtures.
pub struct RootEquilibrium {
    pub value: f64,
    /// Widest lo/hi spread over the root payoff entries. ~0 means the matrix
    /// the mixtures were solved from is exact; anything appreciable means the
    /// mixtures came off a guessed midpoint and are not equilibrium play.
    pub entry_gap: f64,
    /// The root value bracket `solve` certified, for cross-checking `value`.
    pub certified: Certified,
    /// PS-canonical action strings per side (`None` = the side owes no choice).
    pub actions: [Vec<Option<String>>; 2],
    /// Equilibrium mixture per side, aligned with `actions`.
    pub mix: [Vec<f64>; 2],
}

/// Full matrix-game solution: certified value bracket plus both players'
/// strategies (the e-5 frontier scheduler steers by LP supports).
pub struct MatrixSolution {
    pub value: f64,
    pub gap: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

/// Value of the zero-sum matrix game `a` (row maximizes, row-major n0×n1),
/// with a certified bracket: returns ((lower+upper)/2, upper−lower) where
/// lower = row strategy's guarantee, upper = column strategy's guarantee.
pub fn solve_matrix(a: &[f64], n0: usize, n1: usize) -> (f64, f64) {
    let mut x_stack = [0.0f64; 16];
    let mut y_stack = [0.0f64; 16];
    if n0 <= 16 && n1 <= 16 {
        solve_matrix_into(a, n0, n1, &mut x_stack[..n0], &mut y_stack[..n1])
    } else {
        let s = solve_matrix_full(a, n0, n1);
        (s.value, s.gap)
    }
}

pub fn solve_matrix_full(a: &[f64], n0: usize, n1: usize) -> MatrixSolution {
    let mut x = vec![0.0f64; n0];
    let mut y = vec![0.0f64; n1];
    let (value, gap) = solve_matrix_into(a, n0, n1, &mut x, &mut y);
    MatrixSolution { value, gap, x, y }
}

pub(crate) fn solve_matrix_into(
    a: &[f64],
    n0: usize,
    n1: usize,
    x: &mut [f64],
    y: &mut [f64],
) -> (f64, f64) {
    // Positive shift so the game value is > 0.
    let min = a.iter().cloned().fold(f64::INFINITY, f64::min);
    let shift = min - 1.0;

    // LP (column player, scaled): maximize Σw_j s.t. Σ_j A'[i][j] w_j ≤ 1.
    // Tableau: n1 vars + n0 slacks + rhs; objective row last (stores
    // reduced costs; slack entries at optimum = dual values = row strategy).
    let cols = n1 + n0 + 1;
    let tab_len = (n0 + 1) * cols;
    let mut tab_stack = [0.0f64; 352];
    let mut tab_heap;
    let tab: &mut [f64] = if tab_len <= 352 {
        &mut tab_stack[..tab_len]
    } else {
        tab_heap = vec![0.0f64; tab_len];
        &mut tab_heap
    };
    for i in 0..n0 {
        for j in 0..n1 {
            tab[i * cols + j] = a[i * n1 + j] - shift;
        }
        tab[i * cols + n1 + i] = 1.0;
        tab[i * cols + cols - 1] = 1.0;
    }
    for j in 0..n1 {
        tab[n0 * cols + j] = -1.0;
    }
    let mut basis_stack = [0usize; 16];
    let mut basis_heap;
    let basis: &mut [usize] = if n0 <= 16 {
        for i in 0..n0 {
            basis_stack[i] = n1 + i;
        }
        &mut basis_stack[..n0]
    } else {
        basis_heap = (n1..n1 + n0).collect::<Vec<_>>();
        &mut basis_heap
    };

    const EPS: f64 = 1e-12;
    // Pivot cap + graceful exit on fp-degenerate "unbounded" directions:
    // whatever state the tableau is left in, the best-response bracket
    // below certifies (a bad exit only widens the gap, never unsounds it).
    let mut pivots = 0;
    loop {
        pivots += 1;
        if pivots > 200 {
            break;
        }
        // Bland's rule: entering = lowest-index negative reduced cost.
        let Some(e) = (0..n1 + n0).find(|&j| tab[n0 * cols + j] < -EPS) else { break };
        // Ratio test; Bland tie-break on the leaving basis variable index.
        let mut leave: Option<(usize, f64)> = None;
        for i in 0..n0 {
            let coef = tab[i * cols + e];
            if coef > EPS {
                let ratio = tab[i * cols + cols - 1] / coef;
                let better = match leave {
                    None => true,
                    Some((li, lr)) => {
                        ratio < lr - EPS || (ratio < lr + EPS && basis[i] < basis[li])
                    }
                };
                if better {
                    leave = Some((i, ratio));
                }
            }
        }
        let Some((r, _)) = leave else { break };
        // Pivot on (r, e).
        let p = tab[r * cols + e];
        for j in 0..cols {
            tab[r * cols + j] /= p;
        }
        for i in 0..n0 + 1 {
            if i != r {
                let f = tab[i * cols + e];
                if f != 0.0 {
                    for j in 0..cols {
                        tab[i * cols + j] -= f * tab[r * cols + j];
                    }
                }
            }
        }
        basis[r] = e;
    }

    let inv_v: f64 = tab[n0 * cols + cols - 1]; // Σw at optimum = 1/v'
    let vp = 1.0 / inv_v.max(EPS);

    // Recover strategies: column player w from the basis; row player from
    // the slack reduced costs (dual values).
    y[..n1].fill(0.0);
    for (i, &bv) in basis.iter().enumerate() {
        if bv < n1 {
            y[bv] = tab[i * cols + cols - 1] * vp;
        }
    }
    for i in 0..n0 {
        x[i] = tab[n0 * cols + n1 + i] * vp;
    }
    for weights in [&mut x[..n0], &mut y[..n1]] {
        for weight in weights.iter_mut() {
            *weight = if weight.is_finite() { weight.max(0.0) } else { 0.0 };
        }
        let sum = weights.iter().sum::<f64>();
        if sum.is_finite() && sum > 0.0 {
            weights.iter_mut().for_each(|weight| *weight /= sum);
        } else {
            let uniform = 1.0 / weights.len() as f64;
            weights.fill(uniform);
        }
    }

    // Certified bracket in the ORIGINAL payoffs.
    let lower = (0..n1)
        .map(|j| (0..n0).map(|i| x[i] * a[i * n1 + j]).sum::<f64>())
        .fold(f64::INFINITY, f64::min);
    let upper = (0..n0)
        .map(|i| (0..n1).map(|j| y[j] * a[i * n1 + j]).sum::<f64>())
        .fold(f64::NEG_INFINITY, f64::max);
    ((lower + upper) * 0.5, (upper - lower).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::solve_matrix;

    #[test]
    fn degenerate_matrix_has_legal_witnesses_before_bounding_value() {
        let matrix = [0.9999999999999988, 0.9999508422226046,
                      0.9999999999999998, 1.0];
        let solution = super::solve_matrix_full(&matrix, 2, 2);
        for policy in [&solution.x, &solution.y] {
            assert!(policy.iter().all(|p| p.is_finite() && *p >= 0.0));
            assert!((policy.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
        let exact = matrix[2];
        assert!(solution.value - solution.gap * 0.5 <= exact + 1e-15);
        assert!(solution.value + solution.gap * 0.5 >= exact - 1e-15);
    }

    #[test]
    fn matching_pennies() {
        let (v, gap) = solve_matrix(&[1.0, 0.0, 0.0, 1.0], 2, 2);
        assert!((v - 0.5).abs() < 1e-9, "v={v}");
        assert!(gap < 1e-9, "gap={gap}");
    }

    #[test]
    fn dominant_row() {
        // Row 0 dominates; column picks its best response 0.3.
        let (v, gap) = solve_matrix(&[0.7, 0.3, 0.2, 0.1], 2, 2);
        assert!((v - 0.3).abs() < 1e-9, "v={v}");
        assert!(gap < 1e-9, "gap={gap}");
    }

    #[test]
    fn rps_like() {
        // Rock-paper-scissors in win-prob form: value 0.5.
        let a = [0.5, 1.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.5];
        let (v, gap) = solve_matrix(&a, 3, 3);
        assert!((v - 0.5).abs() < 1e-9, "v={v}");
        assert!(gap < 1e-9, "gap={gap}");
    }

    #[test]
    fn asymmetric_2x3() {
        // Known value: max_x min(...) for [[0,1,2],[2,1,0]] is 1.0 at x=(.5,.5).
        let a = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0];
        let (v, gap) = solve_matrix(&a, 2, 3);
        assert!((v - 1.0).abs() < 1e-9, "v={v}");
        assert!(gap < 1e-9, "gap={gap}");
    }

    #[test]
    fn solve_root_handles_single_action_sides_and_unsettled_early_horizon() {
        let dex = conformance::load_dex();
        let p1_one_move: Vec<nc2000_engine::battle::PokemonSet> = serde_json::from_value(serde_json::json!([
            {
                "name": "Caterpie", "species": "Caterpie", "item": "", "level": 1,
                "moves": ["Tackle"], "ability": "No Ability", "nature": "Hardy",
                "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "ivs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
            }
        ]))
        .unwrap();
        let p2_two_moves: Vec<nc2000_engine::battle::PokemonSet> = serde_json::from_value(serde_json::json!([
            {
                "name": "Mewtwo", "species": "Mewtwo", "item": "", "level": 55,
                "moves": ["Splash", "Psychic"], "ability": "No Ability", "nature": "Hardy",
                "evs": {"hp": 255, "atk": 255, "def": 255, "spa": 255, "spd": 255, "spe": 255},
                "ivs": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30, "spe": 30}
            }
        ]))
        .unwrap();

        // n0 == 1, n1 > 1: Side 1 must minimize Side 0's payoff by picking Psychic (value 0.0).
        let mut b01 = nc2000_engine::state::Battle::from_fixture(&dex, "1,2,3,4", &p1_one_move, &p2_two_moves).unwrap();
        b01.choose(&dex, 0, "team 1").unwrap();
        b01.choose(&dex, 1, "team 1").unwrap();
        let mut s01 = super::ExactSolver::new(&dex, super::ExactConfig { horizons: &[1, 2], ..Default::default() });
        let eq01 = s01.solve_root(&b01).unwrap();
        assert_eq!(eq01.mix[0].len(), 1);
        assert_eq!(eq01.mix[1].len(), 2);
        assert!((eq01.mix[0].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((eq01.mix[1].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(eq01.value < 0.01, "Side 1 should pick Psychic to minimize P1 value, got {}", eq01.value);
        assert!(s01.stats.chance_runs > 0 && s01.stats.leaves > 0);

        // n0 > 1, n1 == 1: Side 1 has 1 action; Side 0 maximizes payoff by picking Psychic.
        let mut b10 = nc2000_engine::state::Battle::from_fixture(&dex, "1,2,3,4", &p2_two_moves, &p1_one_move).unwrap();
        b10.choose(&dex, 0, "team 1").unwrap();
        b10.choose(&dex, 1, "team 1").unwrap();
        let mut s10 = super::ExactSolver::new(&dex, super::ExactConfig { horizons: &[1, 2], ..Default::default() });
        let eq10 = s10.solve_root(&b10).unwrap();
        assert_eq!(eq10.mix[0].len(), 2);
        assert_eq!(eq10.mix[1].len(), 1);
        assert!((eq10.mix[0].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(eq10.value > 0.99, "Side 0 should pick Psychic to win, got {}", eq10.value);

        // Early non-KO horizons (w == 1.0) must not stall before reaching a deeper lethal horizon.
        let tank_1: Vec<nc2000_engine::battle::PokemonSet> = serde_json::from_value(serde_json::json!([
            {
                "name": "Snorlax", "species": "Snorlax", "item": "", "level": 50,
                "moves": ["Splash"], "ability": "No Ability", "nature": "Hardy",
                "evs": {"hp": 255, "atk": 255, "def": 255, "spa": 255, "spd": 255, "spe": 255},
                "ivs": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30, "spe": 30}
            }
        ]))
        .unwrap();
        let hitter_2hko: Vec<nc2000_engine::battle::PokemonSet> = serde_json::from_value(serde_json::json!([
            {
                "name": "Machamp", "species": "Machamp", "item": "", "level": 55,
                "moves": ["Submission"], "ability": "No Ability", "nature": "Hardy",
                "evs": {"hp": 255, "atk": 255, "def": 255, "spa": 255, "spd": 255, "spe": 255},
                "ivs": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30, "spe": 30}
            }
        ]))
        .unwrap();
        let mut b_stall = nc2000_engine::state::Battle::from_fixture(&dex, "1,2,3,4", &hitter_2hko, &tank_1).unwrap();
        b_stall.choose(&dex, 0, "team 1").unwrap();
        b_stall.choose(&dex, 1, "team 1").unwrap();
        let mut s_stall = super::ExactSolver::new(
            &dex,
            super::ExactConfig { horizons: &[1, 2, 4], ..Default::default() },
        );
        let cert = s_stall.solve(&b_stall).unwrap();
        assert!(cert.horizon >= 2 && cert.width() < 0.999, "expected deepening past unsettled h=1: {cert:?}");
    }
}
