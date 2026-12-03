//! M7 mixed strategies: state-keyed tree + regret-matching equilibrium at
//! the root simultaneous decision, root play sampling the average strategy.
//!
//! Three pieces, each earning its place by measurement (all numbers: 60
//! games vs maxdamage, seed 11):
//!
//! 1. **State-keyed tree.** Nodes are keyed by `Battle::search_key`
//!    in a per-decision transposition table, so chance outcomes that differ
//!    in anything discrete (KOs, status procs, request kinds, volatile
//!    durations) get their own nodes instead of aliasing into one
//!    joint-action edge like the M6 open-loop tree. A node therefore has a
//!    stable request kind and legal-action set (enumerated once, cached).
//!    HP is bucketed (default 16 per maxhp) because *exact* keys split every
//!    damage roll into its own node and starve the tree of depth: skuct:300
//!    scores 0.78 with buckets vs 0.73 exact. The turn counter is in the
//!    key, so the DAG is cycle-free.
//!
//! 2. **Decoupled UCB1 selection** (per side, over the node's cached
//!    actions) everywhere except the root's mixed-strategy computation —
//!    identical in spirit to M6, reproduced on the state-keyed tree at
//!    parity (skuct:300 0.78 ≈ mcts:300 0.82). Two RM-based selection rules
//!    were built first and rejected by measurement: online outcome-sampling
//!    RM at every node (0.30–0.43) and online RM at the root only (0.50–0.58
//!    even with argmax play) — the importance-weighted estimator `u/p`
//!    (spikes up to |A|/γ) plus the flat γ exploration tax never converge
//!    the root stage game at product budgets. RM+ had additionally to be
//!    dropped for plain RM online: regret clamping erases the negative
//!    memory that absorbs IS spikes (0.30 → ping-pong strategies).
//!
//! 3. **Root stage game estimated by dedicated probes, solved full-width,
//!    offline.** The budget splits into a *tree phase* (pure UCB — builds
//!    the tree and ranks root actions) and a *probe phase* (default 25%):
//!    round-robin over the joint cells of the **top-m root actions per
//!    side** (by visits, default m=3), each probe forcing that root joint
//!    and continuing with normal selection below. Probing after the tree
//!    matures matters: cell means taken over the whole search history are
//!    polluted by early exploration below the root, and the solver then
//!    ranks actions worse than plain UCB does (measured 0.44 vs 0.50
//!    against mcts:300 before this split; γ-uniform root exploration
//!    instead of probes was equally flat, and an EMA over sparse probes
//!    starved the estimate to 0.30). Cells are seeded with the *late half*
//!    of the tree phase's on-policy root joints — mature-tree samples that
//!    concentrate exactly on each side's best replies. The resulting m×m
//!    matrix is solved by **full-width RM+ with linear
//!    averaging** — a few thousand matrix sweeps, microseconds, zero
//!    sampling noise — and play **samples the average strategy**
//!    (thresholded to shed dust). When the purified solution is a point
//!    mass, play defers to argmax-visits: the matrix's job is deciding
//!    where to mix and with what weights, while a point prediction is
//!    better estimated by the visit statistics (hundreds of samples vs
//!    ~tens per cell) — this final rule took rm:1000 vs mcts:1000 from
//!    0.46 to 0.51. This is regret matching exactly where M7 wants it: a
//!    per-decision-point equilibrium approximation over UCB-quality
//!    continuation values; whole-game CFR stays out of scope.
//!
//! **Team preview stays UCB1 + argmax.** 120 ordered picks is outside any
//! sampled-equilibrium regime at these budgets (RM previews measured
//! 0.30–0.40 where UCB previews sit at 0.78+), and M8 bakes preview policy
//! offline anyway. In-battle simultaneous nodes (|A| ≤ ~13) are where the
//! per-turn mixed equilibria (switch-vs-attack, counter-vs-setup) live.
//!
//! Playouts and leaf eval reuse the M6 heavy machinery unchanged (ε-greedy
//! max-damage rollouts, truncation, weighted static eval).

use nc2000_engine::battle::SearchChoice;
use nc2000_engine::dex::Dex;
use nc2000_engine::fxhash::FxHashMap;
use nc2000_engine::state::Battle;

use crate::mcts::{outcome_reward, Playout, RolloutRules};
use crate::rng::SplitMix64;

pub use crate::endgame_root::{
    reply_risk_and_mistake_ev, tactical_desperation_bonus, EndgameActionMetrics,
    EndgameDecisionInfo, EndgameRegime, EndgameRootStats,
};
pub(crate) use crate::endgame_root::cmp_visits_then_mean;
pub use crate::mask::dominated_actions;
pub(crate) use crate::mask::{dominated_reason, public_noop_reason};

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

/// Selection rule for the root decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelRule {
    /// Solve the estimated root stage game with RM+, play the (thresholded)
    /// average strategy — the M7 mixed agent.
    Rm,
    /// Argmax visits at the root — the ablation that isolates tree keying
    /// from the equilibrium layer (and the frozen-argmax exploitability
    /// reference on the identical tree).
    Ucb,
}

#[derive(Clone, Debug)]
pub struct RmConfig {
    /// Simulations per decision.
    pub iterations: u32,
    /// Root behavior: RM-solved mixed play vs argmax.
    pub rule: SelRule,
    /// Fraction of the budget spent on root-matrix probes (the rest builds
    /// the tree with pure UCB first).
    pub probe: f64,
    /// Matrix support: top-m root actions per side by tree-phase visits.
    pub mix_actions: usize,
    /// UCB1 exploration constant.
    pub c: f64,
    /// Tree horizon in turns (same meaning as `MctsConfig::horizon`).
    pub horizon: u16,
    /// Rollout policy + leaf eval (shared with the M6 agent).
    pub playout: Playout,
    /// Play-time purification: root actions whose average-strategy
    /// probability is below `threshold × max_prob` are dropped and the rest
    /// renormalized before sampling. Sheds solver dust without flattening
    /// genuine mixing.
    pub threshold: f64,
    /// HP buckets for the node key (`Battle::search_key`); 0 = exact
    /// keys (measured weaker — see the module doc).
    pub hp_buckets: i64,
    /// Full-width RM+ sweeps over the estimated root matrix.
    pub solve_sweeps: u32,
    /// Leaf tactical settlement & evaluation mode.
    pub settlement: crate::accounting::LeafSettlementMode,
}

impl RmConfig {
    pub fn rollout_rules(&self) -> RolloutRules {
        RolloutRules {
            perish_combo: true,
            baton_pass: true,
            settlement: self.settlement,
        }
    }
}

impl Default for RmConfig {
    fn default() -> Self {
        RmConfig {
            iterations: 1000,
            rule: SelRule::Rm,
            probe: 0.25,
            mix_actions: 3,
            c: 1.0,
            horizon: 100,
            playout: Playout::heavy(),
            threshold: 0.5,
            hp_buckets: 16,
            solve_sweeps: 2000,
            settlement: crate::accounting::LeafSettlementMode::CfValuePuct,
        }
    }
}

pub(crate) struct Node {
    /// Legal actions per side at this state (empty = side owes nothing; <= 6 for all move/switch states).
    pub(crate) acts: [nc2000_engine::smallvec::SmallVec<[SearchChoice; 6]>; 2],
    /// Per-action sample counts (UCB1).
    pub(crate) n: [nc2000_engine::smallvec::SmallVec<[u32; 6]>; 2],
    /// Per-action reward sums (UCB1).
    pub(crate) w: [nc2000_engine::smallvec::SmallVec<[f64; 6]>; 2],
    /// Team-preview node (always UCB1 + argmax).
    pub(crate) preview: bool,
}

pub enum SearchTrace<'a> {
    /// With multiple legal actions, visits include this selection; rewards exclude its backpropagation.
    Choice {
        battle: &'a Battle,
        node: usize,
        actions: &'a [Vec<SearchChoice>; 2],
        visits: &'a [Vec<u32>; 2],
        rewards: &'a [Vec<f64>; 2],
        chosen: [Option<SearchChoice>; 2],
    },
    Leaf {
        battle: &'a Battle,
        rng: &'a SplitMix64,
        rollout: bool,
    },
    Result {
        battle: &'a Battle,
        reward0: f64,
    },
}

impl Node {
    pub(crate) fn at(sim: &mut Battle, dex: &Dex) -> Node {
        use nc2000_engine::smallvec::{smallvec, SmallVec};
        let mut acts = [SmallVec::new(), SmallVec::new()];
        sim.legal_choices_into(dex, 0, &mut acts[0]);
        sim.legal_choices_into(dex, 1, &mut acts[1]);
        let preview = acts
            .iter()
            .any(|a| matches!(a.first(), Some(SearchChoice::Team(_))));
        Node {
            n: [smallvec![0; acts[0].len()], smallvec![0; acts[1].len()]],
            w: [smallvec![0.0; acts[0].len()], smallvec![0.0; acts[1].len()]],
            preview,
            acts,
        }
    }

    /// Blend a raw child trajectory return `raw_val0` toward the empirical-Bayes minimax value
    /// estimate `\hat{V}^*(v) = \bar{R}(v) + (\mu_0^*(v) - \bar{R}(v)) - (\mu_1^*(v) - \bar{R}_1(v))`
    /// of this internal node. This removes both Side 0's UCB exploration tax and Side 1's UCB
    /// exploration blunders when backing up to parent nodes, while remaining a strict contraction
    /// in `[0, 1]`.
    pub(crate) fn backed_up_value(&self, raw_val0: f64) -> f64 {
        let n0: u32 = self.n[0].iter().sum();
        let n1: u32 = self.n[1].iter().sum();
        let n = n0.max(n1);
        if n < 2 {
            return raw_val0;
        }
        let r_bar0 = if n0 > 0 {
            self.w[0].iter().sum::<f64>() / f64::from(n0)
        } else if n1 > 0 {
            1.0 - (self.w[1].iter().sum::<f64>() / f64::from(n1))
        } else {
            return raw_val0;
        };
        const TAU: f64 = 1.5;
        let gain0 = if self.acts[0].len() > 1 && n0 >= 2 {
            let mu0 = self.n[0]
                .iter()
                .zip(self.w[0].iter())
                .filter(|&(&na, _)| na > 0)
                .map(|(&na, &wa)| (wa + TAU * r_bar0) / (f64::from(na) + TAU))
                .fold(r_bar0, f64::max);
            (mu0 - r_bar0).max(0.0)
        } else {
            0.0
        };
        let blunder1 = if self.acts[1].len() > 1 && n1 >= 2 {
            let r_bar1 = self.w[1].iter().sum::<f64>() / f64::from(n1);
            let mu1 = self.n[1]
                .iter()
                .zip(self.w[1].iter())
                .filter(|&(&nb, _)| nb > 0)
                .map(|(&nb, &wb)| (wb + TAU * r_bar1) / (f64::from(nb) + TAU))
                .fold(r_bar1, f64::max);
            (mu1 - r_bar1).max(0.0)
        } else {
            0.0
        };
        let v_star = (r_bar0 + gain0 - blunder1).clamp(0.000_002, 0.999_998);
        let lambda = 0.85 * (f64::from(n) / (f64::from(n) + 6.0));
        ((1.0 - lambda) * raw_val0 + lambda * v_star).clamp(0.000_002, 0.999_998)
    }
}

// =========================================================================
// Flat 64-byte Cache-Line 5-Way Linear Transposition Table (`CompactTt`)
// =========================================================================

const TT_EMPTY: u32 = u32::MAX;
const TT_UNMATERIALIZED: u32 = u32::MAX - 1;
const TT_WAYS: usize = 5;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct TtBucket {
    keys: [u64; TT_WAYS],
    idxs: [u32; TT_WAYS],
    _pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<TtBucket>() == 64);
    assert!(std::mem::align_of::<TtBucket>() == 64);
};

impl TtBucket {
    const EMPTY: Self = Self {
        keys: [0; TT_WAYS],
        idxs: [TT_EMPTY; TT_WAYS],
        _pad: 0,
    };
}

/// Linear-memory open-addressed transposition table packing 5 `(u64, u32)` entries
/// into each 64-byte cache line. Supports all `2^64` keys (including `0`) and
/// single-probe lazy Visit-2 node materialization (zero Visit-1 arena allocation).
#[derive(Clone)]
pub(crate) struct CompactTt {
    buckets: Vec<TtBucket>,
    mask: usize,
    len: usize,
}

impl Default for CompactTt {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CompactTt {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            buckets: Vec::new(),
            mask: 0,
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn with_capacity(entries: usize) -> Self {
        if entries == 0 {
            return Self::new();
        }
        // Target <= 75% load: slots >= entries * 4 / 3, buckets = ceil(slots / 5) rounded to pow2.
        let need_buckets = ((entries.saturating_mul(4) / 3).saturating_add(TT_WAYS - 1) / TT_WAYS)
            .max(16)
            .next_power_of_two();
        Self {
            buckets: vec![TtBucket::EMPTY; need_buckets],
            mask: need_buckets - 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn bucket_idx(key: u64, mask: usize) -> usize {
        let h = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        ((h >> 32) as usize) & mask
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        for b in &mut self.buckets {
            b.idxs = [TT_EMPTY; TT_WAYS];
        }
        self.len = 0;
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[cold]
    #[inline(never)]
    fn ensure_init(&mut self) {
        if self.buckets.is_empty() {
            let n = 64usize;
            self.buckets = vec![TtBucket::EMPTY; n];
            self.mask = n - 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_n = (self.buckets.len() * 2).max(64);
        let new_mask = new_n - 1;
        let mut new_buckets = vec![TtBucket::EMPTY; new_n];
        for b in &self.buckets {
            for j in 0..TT_WAYS {
                let idx = b.idxs[j];
                if idx != TT_EMPTY {
                    let k = b.keys[j];
                    let mut bi = Self::bucket_idx(k, new_mask);
                    'place: loop {
                        let nb = unsafe { new_buckets.get_unchecked_mut(bi) };
                        for s in 0..TT_WAYS {
                            if nb.idxs[s] == TT_EMPTY {
                                nb.keys[s] = k;
                                nb.idxs[s] = idx;
                                break 'place;
                            }
                        }
                        bi = (bi + 1) & new_mask;
                    }
                }
            }
        }
        self.buckets = new_buckets;
        self.mask = new_mask;
    }

    #[inline]
    fn insert_fresh_no_dup(&mut self, key: u64, val: u32) {
        let mut bi = Self::bucket_idx(key, self.mask);
        loop {
            let b = unsafe { self.buckets.get_unchecked_mut(bi) };
            for j in 0..TT_WAYS {
                if b.idxs[j] == TT_EMPTY {
                    b.keys[j] = key;
                    b.idxs[j] = val;
                    self.len += 1;
                    return;
                }
            }
            bi = (bi + 1) & self.mask;
        }
    }

    /// Insert a root or pre-materialized entry (overwriting if key already present).
    #[inline]
    pub(crate) fn insert_materialized(&mut self, key: u64, idx: usize) {
        debug_assert!(idx < TT_UNMATERIALIZED as usize);
        if self.buckets.is_empty() {
            self.ensure_init();
        }
        let cap_thresh = self.buckets.len() * TT_WAYS * 3;
        let mut bi = Self::bucket_idx(key, self.mask);
        loop {
            let b = unsafe { self.buckets.get_unchecked_mut(bi) };
            for j in 0..TT_WAYS {
                let cur = b.idxs[j];
                if cur == TT_EMPTY {
                    if (self.len + 1) * 4 > cap_thresh {
                        self.grow();
                        self.insert_fresh_no_dup(key, idx as u32);
                    } else {
                        b.keys[j] = key;
                        b.idxs[j] = idx as u32;
                        self.len += 1;
                    }
                    return;
                }
                if b.keys[j] == key {
                    b.idxs[j] = idx as u32;
                    return;
                }
            }
            bi = (bi + 1) & self.mask;
        }
    }

    /// Look up `key`; if absent or `TT_UNMATERIALIZED`, materialize via `make_node` into `nodes`
    /// and return its arena index. Used for root / eager ply-1 entries.
    #[inline]
    pub(crate) fn get_or_materialize<T>(
        &mut self,
        key: u64,
        nodes: &mut Vec<T>,
        make_node: impl FnOnce() -> T,
    ) -> usize {
        if self.buckets.is_empty() {
            self.ensure_init();
        }
        let cap_thresh = self.buckets.len() * TT_WAYS * 3;
        let mut bi = Self::bucket_idx(key, self.mask);
        loop {
            let b = unsafe { self.buckets.get_unchecked_mut(bi) };
            for j in 0..TT_WAYS {
                let cur = b.idxs[j];
                if cur == TT_EMPTY {
                    let idx = nodes.len();
                    debug_assert!(idx < TT_UNMATERIALIZED as usize);
                    nodes.push(make_node());
                    if (self.len + 1) * 4 > cap_thresh {
                        self.grow();
                        self.insert_fresh_no_dup(key, idx as u32);
                    } else {
                        b.keys[j] = key;
                        b.idxs[j] = idx as u32;
                        self.len += 1;
                    }
                    return idx;
                }
                if b.keys[j] == key {
                    if cur == TT_UNMATERIALIZED {
                        let idx = nodes.len();
                        debug_assert!(idx < TT_UNMATERIALIZED as usize);
                        nodes.push(make_node());
                        b.idxs[j] = idx as u32;
                        return idx;
                    }
                    return cur as usize;
                }
            }
            bi = (bi + 1) & self.mask;
        }
    }

    /// Single-probe Visit-1 lazy leaf expansion:
    /// - Visit 1 (absent): marks `(key, TT_UNMATERIALIZED)` in-place and returns `None`
    ///   (zero arena allocation, zero `make_node` call!).
    /// - Visit 2 (marked): calls `make_node()`, pushes to `nodes`, updates slot, returns `Some(idx)`.
    /// - Visit 3+ (materialized): returns `Some(idx)` directly in one cache-line load.
    #[inline]
    pub(crate) fn probe_or_mark<T>(
        &mut self,
        key: u64,
        nodes: &mut Vec<T>,
        make_node: impl FnOnce() -> T,
    ) -> Option<usize> {
        if self.buckets.is_empty() {
            self.ensure_init();
        }
        let cap_thresh = self.buckets.len() * TT_WAYS * 3;
        let mut bi = Self::bucket_idx(key, self.mask);
        loop {
            let b = unsafe { self.buckets.get_unchecked_mut(bi) };
            for j in 0..TT_WAYS {
                let cur = b.idxs[j];
                if cur == TT_EMPTY {
                    if (self.len + 1) * 4 > cap_thresh {
                        self.grow();
                        self.insert_fresh_no_dup(key, TT_UNMATERIALIZED);
                    } else {
                        b.keys[j] = key;
                        b.idxs[j] = TT_UNMATERIALIZED;
                        self.len += 1;
                    }
                    return None;
                }
                if b.keys[j] == key {
                    if cur == TT_UNMATERIALIZED {
                        let idx = nodes.len();
                        debug_assert!(idx < TT_UNMATERIALIZED as usize);
                        nodes.push(make_node());
                        b.idxs[j] = idx as u32;
                        return Some(idx);
                    }
                    return Some(cur as usize);
                }
            }
            bi = (bi + 1) & self.mask;
        }
    }
}

/// Precomputed reciprocal lookup table `1.0 / (k as f32)` for `k in 1..256`.
pub(crate) const INV_U32_F32: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = 1.0 / (i as f32);
        i += 1;
    }
    t
};

/// Precomputed reciprocal lookup table `1.0 / (k as f64)` for `k in 1..256` (eliminates `fdiv`
/// in `select_puct` and `select_ucb_counts` on >99% of interior node arms with full `f64` accuracy).
pub(crate) const INV_U32_F64: [f64; 256] = {
    let mut t = [0.0f64; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = 1.0 / (i as f64);
        i += 1;
    }
    t
};

/// Single-side search node statistics (88 bytes: full `f64` reward sums + bitpacked metadata).
/// `meta` bit layout:
/// - bits `0..18`: 6 × 3-bit action codes (`0..=7`)
/// - bits `18..21`: `len` (`0..=6`)
/// - bits `21..27`: `noop_mask` (6 bits)
/// - bit  `31`: `priors_ready` (stored on `sides[0].meta`)
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CompactSideNode {
    pub(crate) w: [f64; 6],
    pub(crate) n: [u32; 6],
    pub(crate) priors_q: [u16; 6],
    pub(crate) meta: u32,
}

/// Zero-allocation 176-byte tree node for the 256-byte `CompactBattle` search core.
/// Action codes use `CompactBattle` encoding (`0..4` = move slot, `4..7` = party slot switch);
/// waiting sides (`request == 0`) have `len(s) == 0`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CompactNode {
    pub(crate) sides: [CompactSideNode; 2],
}

const _: () = {
    assert!(std::mem::size_of::<CompactSideNode>() == 88);
    assert!(std::mem::size_of::<CompactNode>() == 176);
};

const PRIORS_READY_BIT: u32 = 1u32 << 31;

impl CompactNode {
    #[inline(always)]
    pub(crate) fn len(&self, side: usize) -> usize {
        ((self.sides[side].meta >> 18) & 7) as usize
    }

    #[inline(always)]
    pub(crate) fn act(&self, side: usize, i: usize) -> u8 {
        ((self.sides[side].meta >> (i * 3)) & 7) as u8
    }

    #[inline(always)]
    pub(crate) fn acts_array(&self, side: usize) -> [u8; 6] {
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
    pub(crate) fn priors_ready(&self) -> bool {
        (self.sides[0].meta & PRIORS_READY_BIT) != 0
    }

    #[inline]
    pub(crate) fn at(
        cb: &nc2000_engine::compact::CompactBattle,
        table: &nc2000_engine::compact::MatchTable,
    ) -> Self {
        let mut metas = [0u32; 2];
        if cb.outcome == 0 {
            for s in 0..2usize {
                if cb.sides[s].request == 0 {
                    continue;
                }
                let mut buf = [0u8; 7];
                let k = cb.legal_actions(table, s, &mut buf).min(6);
                let mut m = (k as u32) << 18;
                for i in 0..k {
                    m |= u32::from(buf[i] & 7) << (i * 3);
                }
                metas[s] = m;
            }
        }
        Self {
            sides: [
                CompactSideNode {
                    w: [0.0; 6],
                    n: [0; 6],
                    priors_q: [0; 6],
                    meta: metas[0],
                },
                CompactSideNode {
                    w: [0.0; 6],
                    n: [0; 6],
                    priors_q: [0; 6],
                    meta: metas[1],
                },
            ],
        }
    }

    #[inline(always)]
    pub(crate) fn ensure_puct_priors(
        &mut self,
        cb: &nc2000_engine::compact::CompactBattle,
        table: &nc2000_engine::compact::MatchTable,
        tempo_cache: &crate::tempo::TempoMatchCache,
        eps_p: f32,
    ) {
        if self.priors_ready() {
            return;
        }
        self.init_puct_priors(cb, table, tempo_cache, eps_p);
    }

    #[cold]
    #[inline(never)]
    fn init_puct_priors(
        &mut self,
        cb: &nc2000_engine::compact::CompactBattle,
        table: &nc2000_engine::compact::MatchTable,
        tempo_cache: &crate::tempo::TempoMatchCache,
        eps_p: f32,
    ) {
        let a0 = self.acts_array(0);
        let a1 = self.acts_array(1);
        let ((p0, m0), (p1, m1)) = crate::compact_az::policy_priors_both(
            cb,
            table,
            Some(tempo_cache),
            &a0,
            self.len(0),
            &a1,
            self.len(1),
            eps_p,
        );
        for i in 0..6 {
            self.sides[0].priors_q[i] = (p0[i].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            self.sides[1].priors_q[i] = (p1[i].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        }
        self.sides[0].meta =
            (self.sides[0].meta & !(0x3Fu32 << 21)) | (u32::from(m0 & 0x3F) << 21) | PRIORS_READY_BIT;
        self.sides[1].meta =
            (self.sides[1].meta & !(0x3Fu32 << 21)) | (u32::from(m1 & 0x3F) << 21);
    }

    /// PUCT selection for `side` (touches only one 64-byte cache line `self.sides[side]`).
    #[inline(always)]
    pub(crate) fn select_puct(&mut self, side: usize, c_puct: f64, fpu_red: f64) -> usize {
        let sn = &mut self.sides[side];
        let meta = sn.meta;
        let k = ((meta >> 18) & 7) as usize;
        if k <= 1 {
            if k == 1 {
                sn.n[0] += 1;
            }
            return 0;
        }
        let mask = ((meta >> 21) & 0x3F) as u8;
        let mut n_tot = 0u32;
        let mut w_tot = 0.0f64;
        for i in 0..k {
            n_tot += sn.n[i];
            w_tot += sn.w[i];
        }
        let pick = if n_tot == 0 {
            let mut best_i = 0usize;
            let mut best_p = 0u16;
            let mut found = false;
            for i in 0..k {
                if ((mask >> i) & 1) == 0 {
                    let p = sn.priors_q[i];
                    if !found || p > best_p {
                        found = true;
                        best_p = p;
                        best_i = i;
                    }
                }
            }
            best_i
        } else {
            let inv_ntot = if (n_tot as usize) < INV_U32_F64.len() {
                INV_U32_F64[n_tot as usize]
            } else {
                1.0 / f64::from(n_tot)
            };
            let r_bar_s = w_tot * inv_ntot;
            let fpu = (r_bar_s - fpu_red).clamp(0.01, 0.99);
            let scale = c_puct * (1.0 / 65535.0) * f64::from(n_tot).sqrt();
            let mut best_i = 0usize;
            let mut best_u = f64::NEG_INFINITY;
            for i in 0..k {
                if ((mask >> i) & 1) != 0 {
                    continue;
                }
                let vi = sn.n[i];
                let (q, inv_v1) = if vi == 0 {
                    (fpu, 1.0f64)
                } else if (vi as usize) < INV_U32_F64.len() - 1 {
                    (sn.w[i] * INV_U32_F64[vi as usize], INV_U32_F64[vi as usize + 1])
                } else {
                    let vf = f64::from(vi);
                    (sn.w[i] / vf, 1.0 / (vf + 1.0))
                };
                let u = fmadd_f64(scale * f64::from(sn.priors_q[i]), inv_v1, q);
                if u > best_u {
                    best_u = u;
                    best_i = i;
                }
            }
            best_i
        };
        sn.n[pick] += 1;
        pick
    }

    /// Verify 1:1 root action order and choice identity against `Battle::legal_choices_into`.
    pub(crate) fn matches_battle_acts(
        &self,
        cb: &nc2000_engine::compact::CompactBattle,
        table: &nc2000_engine::compact::MatchTable,
        dex: &Dex,
        battle_acts: &[nc2000_engine::smallvec::SmallVec<[SearchChoice; 6]>; 2],
        battle_party: [&[u8]; 2],
    ) -> bool {
        for s in 0..2usize {
            let k = self.len(s);
            if k != battle_acts[s].len() {
                return false;
            }
            for i in 0..k {
                if cb.decode_action(table, dex, s, self.act(s, i), battle_party[s])
                    != Some(battle_acts[s][i])
                {
                    return false;
                }
            }
        }
        true
    }

    /// Identical empirical-Bayes minimax backup contraction to [`Node::backed_up_value`].
    #[inline]
    pub(crate) fn backed_up_value(&self, raw_val0: f64) -> f64 {
        let k0 = self.len(0);
        let k1 = self.len(1);
        let n0: u32 = self.sides[0].n[..k0].iter().sum();
        let n1: u32 = self.sides[1].n[..k1].iter().sum();
        let n = n0.max(n1);
        if n < 2 {
            return raw_val0;
        }
        let w0_sum: f64 = self.sides[0].w[..k0].iter().map(|&x| f64::from(x)).sum();
        let w1_sum: f64 = self.sides[1].w[..k1].iter().map(|&x| f64::from(x)).sum();
        let r_bar0 = if n0 > 0 {
            w0_sum / f64::from(n0)
        } else if n1 > 0 {
            1.0 - (w1_sum / f64::from(n1))
        } else {
            return raw_val0;
        };
        const TAU: f64 = 1.5;
        let gain0 = if k0 > 1 && n0 >= 2 {
            let mut mu0 = r_bar0;
            for a in 0..k0 {
                let na = self.sides[0].n[a];
                if na > 0 {
                    let q = (f64::from(self.sides[0].w[a]) + TAU * r_bar0) / (f64::from(na) + TAU);
                    if q > mu0 {
                        mu0 = q;
                    }
                }
            }
            (mu0 - r_bar0).max(0.0)
        } else {
            0.0
        };
        let blunder1 = if k1 > 1 && n1 >= 2 {
            let r_bar1 = w1_sum / f64::from(n1);
            let mut mu1 = r_bar1;
            for b in 0..k1 {
                let nb = self.sides[1].n[b];
                if nb > 0 {
                    let q = (f64::from(self.sides[1].w[b]) + TAU * r_bar1) / (f64::from(nb) + TAU);
                    if q > mu1 {
                        mu1 = q;
                    }
                }
            }
            (mu1 - r_bar1).max(0.0)
        } else {
            0.0
        };
        let v_star = (r_bar0 + gain0 - blunder1).clamp(0.000_002, 0.999_998);
        let lambda = 0.85 * (f64::from(n) / (f64::from(n) + 6.0));
        ((1.0 - lambda) * raw_val0 + lambda * v_star).clamp(0.000_002, 0.999_998)
    }
}

pub fn collapse_sleep_choices(b: &Battle, dex: &Dex, side: usize, choices: &mut Vec<SearchChoice>) {
    let Some(id) = b.active_id(side) else { return };
    let p = b.poke(id);
    if p.status != nc2000_engine::state::Status::Slp
        || p.status_state.get_int(nc2000_engine::state::DK::Time) <= 1
        || p.item.is_some_and(|item| {
            let si = Some(item);
            si == dex.known_items.mintberry || si == dex.known_items.miracleberry
        })
    {
        return;
    }
    let mut priorities = [false; 256];
    choices.retain(|action| {
        let SearchChoice::Move(id) = action else {
            return true;
        };
        let ms = dex.move_static(*id);
        if ms.sleep_usable || ms.callbacks.iter().any(|key| key == "beforeTurnCallback") {
            return true;
        }
        let priority = (i16::from(ms.priority) + 128) as usize;
        let first = !priorities[priority];
        priorities[priority] = true;
        first
    });
}

// ------------------------------------------------- search core (free fns)
//
// The iteration machinery lives in free functions so `RmAgent` (one-shot
// search per decision) and `SkuctSearch` (persistent, steppable — the M9
// wasm/ponder form) share it verbatim. Extracted mechanically from the M7
// `RmAgent` methods; bodies unchanged so agent behavior stays bit-identical
// (verified by the arena sanity run in M9a).

#[inline]
pub(crate) fn build_search_cache(
    cfg: &RmConfig,
    dex: &Dex,
    b: &Battle,
) -> nc2000_engine::battle::BattleSearchCache {
    let buckets = (cfg.hp_buckets > 0).then_some(cfg.hp_buckets);
    nc2000_engine::battle::BattleSearchCache::new(b, dex, buckets, false)
}

#[inline]
pub(crate) fn build_search_cache_with_template(
    cfg: &RmConfig,
    dex: &Dex,
    b: &Battle,
    own_side: usize,
    template: &nc2000_engine::battle::BattleSearchCache,
) -> nc2000_engine::battle::BattleSearchCache {
    let buckets = (cfg.hp_buckets > 0).then_some(cfg.hp_buckets);
    nc2000_engine::battle::BattleSearchCache::new_with_own_side_template(
        b, dex, buckets, false, own_side, template,
    )
}

/// Node search key over canonicalized HP buckets.
#[inline]
pub(crate) fn key_of(cfg: &RmConfig, dex: &Dex, b: &mut Battle) -> u64 {
    key_of_cached(cfg, dex, b, None)
}

#[inline]
fn quick_claw_observable_fast(
    b: &Battle,
    dex: &Dex,
    cache: &nc2000_engine::battle::BattleSearchCache,
) -> bool {
    if !cache.any_quick_claw {
        return false;
    }
    let Some(item) = dex.known_items.quickclaw else {
        return false;
    };
    if cache.selected
        && b.started
        && b.turn > 0
        && b.request_state != nc2000_engine::state::RequestState::TeamPreview
        && b.queue.is_empty()
    {
        let mut has_fainted_holder = false;
        for side in &b.sides {
            for &slot in &side.party {
                if let Some(p) = side.roster.get(slot as usize) {
                    if p.item == Some(item) {
                        if !p.fainted || p.hp > 0 {
                            return true;
                        }
                        has_fainted_holder = true;
                    }
                }
            }
        }
        if !has_fainted_holder {
            return false;
        }
        return b.mid_turn
            || b.request_state != nc2000_engine::state::RequestState::Move
            || !b.is_idle_move_request();
    }
    b.quick_claw_roll_observable(dex)
}

#[inline]
pub(crate) fn key_of_with_claw_omit(
    cfg: &RmConfig,
    dex: &Dex,
    b: &mut Battle,
    force_omit_claw: bool,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> u64 {
    let buckets = (cfg.hp_buckets > 0).then_some(cfg.hp_buckets);
    if let Some(c) = cache {
        let omit_qc = force_omit_claw || !quick_claw_observable_fast(b, dex, c);
        let saved_qc = b.quick_claw_rolls;
        let any_qc = saved_qc[0] || saved_qc[1];
        if omit_qc && any_qc {
            b.quick_claw_rolls = [false, false];
        }
        let key = b.search_key_with_cache(dex, buckets, false, false, c);
        if omit_qc && any_qc {
            b.quick_claw_rolls = saved_qc;
        }
        debug_assert_eq!(
            key,
            if force_omit_claw {
                let q = b.quick_claw_rolls;
                b.quick_claw_rolls = [false, false];
                let k = b.search_key(buckets, false);
                b.quick_claw_rolls = q;
                k
            } else {
                b.search_key_canonical_claw(dex, buckets, false)
            }
        );
        return key;
    }
    if force_omit_claw {
        let saved_qc = b.quick_claw_rolls;
        b.quick_claw_rolls = [false, false];
        let key = b.search_key(buckets, false);
        b.quick_claw_rolls = saved_qc;
        return key;
    }
    b.search_key_canonical_claw(dex, buckets, false)
}

#[inline]
pub(crate) fn key_of_cached(
    cfg: &RmConfig,
    dex: &Dex,
    b: &mut Battle,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> u64 {
    key_of_with_claw_omit(cfg, dex, b, false, cache)
}

/// UCB1 (untried-first, then mean + c·sqrt(ln N / n)).
pub(crate) fn select_ucb(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    node: &mut Node,
    side: usize,
) -> usize {
    select_ucb_counts(cfg.c, rng, &mut node.n[side], &node.w[side])
}

pub(crate) fn select_ucb_counts(
    c: f64,
    rng: &mut SplitMix64,
    counts: &mut [u32],
    rewards: &[f64],
) -> usize {
    let k = counts.len();
    let mut n_untried = 0usize;
    for &cnt in counts.iter() {
        if cnt == 0 {
            n_untried += 1;
        }
    }
    let pick = if n_untried > 0 {
        let mut target = rng.below(n_untried);
        let mut chosen = 0;
        for (a, &cnt) in counts.iter().enumerate() {
            if cnt == 0 {
                if target == 0 {
                    chosen = a;
                    break;
                }
                target -= 1;
            }
        }
        chosen
    } else {
        let total: u32 = counts.iter().sum();
        let ln_total = (total as f64).ln();
        let mut best = 0;
        let mut best_v = f64::NEG_INFINITY;
        for a in 0..k {
            let na = counts[a];
            let inv_n = if (na as usize) < INV_U32_F64.len() {
                INV_U32_F64[na as usize]
            } else {
                1.0 / f64::from(na)
            };
            let v = fmadd_f64(c, (ln_total * inv_n).sqrt(), rewards[a] * inv_n);
            if v > best_v {
                best_v = v;
                best = a;
            }
        }
        best
    };
    counts[pick] += 1;
    pick
}

/// One iteration starting at node `start` (0 for the classic per-decision
/// tree; a per-determinization root for the M10b blind search). Per-side
/// `force_root` fixes that side's root action index instead of UCB
/// selection (the probe phase forces both sides; the blind search forces
/// only its own, globally-selected action); forced picks still feed the
/// root's per-action means, and everything below the root selects normally.
/// Returns the iteration's side-0 reward and writes the root joint's action
/// indices into `root_joint`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_iteration_cached(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    nodes: &mut Vec<Node>,
    table: &mut FxHashMap<u64, usize>,
    sim: &mut Battle,
    dex: &Dex,
    turn_cap: u16,
    start: usize,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> f64 {
    run_iteration_with_root_child_value_cached(
        cfg,
        rng,
        nodes,
        table,
        sim,
        dex,
        turn_cap,
        start,
        force_root,
        root_joint,
        depth_out,
        &mut |sim, rng, rollout| default_leaf_cached(cfg, sim, dex, turn_cap, rng, rollout, cache),
        None,
        None,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_iteration_with_leaf_cached(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    nodes: &mut Vec<Node>,
    table: &mut FxHashMap<u64, usize>,
    sim: &mut Battle,
    dex: &Dex,
    turn_cap: u16,
    start: usize,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    leaf: &mut (impl FnMut(&mut Battle, &mut SplitMix64, bool) -> f64 + ?Sized),
    trace: Option<&mut dyn FnMut(SearchTrace<'_>)>,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> f64 {
    run_iteration_with_root_child_value_cached(
        cfg, rng, nodes, table, sim, dex, turn_cap, start, force_root, root_joint, depth_out, leaf,
        trace, None, cache,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_iteration_with_root_child_value_cached(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    nodes: &mut Vec<Node>,
    table: &mut FxHashMap<u64, usize>,
    sim: &mut Battle,
    dex: &Dex,
    turn_cap: u16,
    start: usize,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    leaf: &mut (impl FnMut(&mut Battle, &mut SplitMix64, bool) -> f64 + ?Sized),
    mut trace: Option<&mut dyn FnMut(SearchTrace<'_>)>,
    mut root_child_value: Option<&mut dyn FnMut(&Battle) -> Option<f64>>,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> f64 {
    let mut path = nc2000_engine::smallvec::SmallVec::<[(usize, [Option<usize>; 2]); 16]>::new();
    let mut node_idx = start;

    // ---- selection until a leaf: terminal, horizon, or unexpanded state
    let reward0 = loop {
        let at_root = node_idx == start;
        let mut joint = [None, None];
        let mut selected = [None; 2];
        for s in 0..2 {
            let k = nodes[node_idx].acts[s].len();
            if k == 0 {
                continue;
            }
            let ai = if k == 1 {
                // forced: skip the stats machinery
                0
            } else {
                let ai = match force_root[s] {
                    Some(f) if at_root => {
                        nodes[node_idx].n[s][f] += 1;
                        f
                    }
                    _ => select_ucb(cfg, rng, &mut nodes[node_idx], s),
                };
                selected[s] = Some(ai);
                ai
            };
            joint[s] = Some(nodes[node_idx].acts[s][ai]);
            if at_root {
                root_joint[s] = ai;
            }
        }
        if selected.iter().any(Option::is_some) {
            path.push((node_idx, selected));
        }
        if let Some(trace) = trace.as_deref_mut() {
            let node = &nodes[node_idx];
            let t_acts = [node.acts[0].to_vec(), node.acts[1].to_vec()];
            let t_n = [node.n[0].to_vec(), node.n[1].to_vec()];
            let t_w = [node.w[0].to_vec(), node.w[1].to_vec()];
            trace(SearchTrace::Choice {
                battle: sim,
                node: node_idx,
                actions: &t_acts,
                visits: &t_n,
                rewards: &t_w,
                chosen: joint,
            });
        }
        if joint == [None, None] {
            // defensive: a rest point where neither side owes a choice
            // (never reached in practice — battles end instead)
            if let Some(trace) = trace.as_deref_mut() {
                trace(SearchTrace::Leaf {
                    battle: sim,
                    rng,
                    rollout: false,
                });
            }
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_battle(sim, sim.outcome()));
            break leaf(sim, rng, false);
        }
        sim.apply_choices(dex, joint)
            .expect("cached legal choice rejected (state_key collision?)");
        if let Some(o) = sim.outcome() {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_battle(sim, Some(o)));
            break outcome_reward(o);
        }
        if let Some(v) = crate::eval::turn_limit_outcome_value(sim) {
            let inferred = if (v - 1.0).abs() < 1e-9 {
                Some(nc2000_engine::battle::Outcome::P1Win)
            } else if v.abs() < 1e-9 {
                Some(nc2000_engine::battle::Outcome::P2Win)
            } else {
                Some(nc2000_engine::battle::Outcome::Tie)
            };
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_battle(sim, inferred));
            break v;
        }
        if at_root {
            if let Some(value) = root_child_value
                .as_deref_mut()
                .and_then(|evaluate| evaluate(sim))
            {
                assert!((0. ..=1.).contains(&value));
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_battle(
                    sim,
                    sim.outcome(),
                ));
                break value;
            }
        }
        if sim.turn > turn_cap {
            if let Some(trace) = trace.as_deref_mut() {
                trace(SearchTrace::Leaf {
                    battle: sim,
                    rng,
                    rollout: false,
                });
            }
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_battle(sim, sim.outcome()));
            break leaf(sim, rng, false);
        }
        if cache.map_or(true, |c| c.any_quick_claw) {
            let s0 = sim.sides[0].active.is_some_and(|r| {
                sim.sides[0].roster[r as usize].speed
                    == nc2000_engine::state::QUICK_CLAW_ACTION_SPEED
            });
            let s1 = sim.sides[1].active.is_some_and(|r| {
                sim.sides[1].roster[r as usize].speed
                    == nc2000_engine::state::QUICK_CLAW_ACTION_SPEED
            });
            if (s0 || s1) && sim.is_idle_move_request() {
                let qc = sim.quick_claw_rolls;
                sim.quick_claw_rolls = [false, false];
                if s0 {
                    if let Some(id) = sim.active_id(0) {
                        sim.update_speed(dex, id);
                    }
                }
                if s1 {
                    if let Some(id) = sim.active_id(1) {
                        sim.update_speed(dex, id);
                    }
                }
                sim.quick_claw_rolls = qc;
            }
        }
        let key = key_of_cached(cfg, dex, sim, cache);
        match table.get(&key) {
            Some(&child) => {
                *depth_out += 1;
                node_idx = child;
            }
            None => {
                // expand exactly one node per iteration, then settle leaf
                let child = nodes.len();
                nodes.push(Node::at(sim, dex));
                table.insert(key, child);
                if let Some(trace) = trace.as_deref_mut() {
                    trace(SearchTrace::Leaf {
                        battle: sim,
                        rng,
                        rollout: true,
                    });
                }
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_battle(
                    sim,
                    sim.outcome(),
                ));
                break leaf(sim, rng, true);
            }
        }
    };

    let root_reward0 = back_up_path(nodes, &path, start, reward0);
    if let Some(trace) = trace {
        trace(SearchTrace::Result {
            battle: sim,
            reward0: root_reward0,
        });
    }
    root_reward0
}

fn back_up_path(
    nodes: &mut [Node],
    path: &[(usize, [Option<usize>; 2])],
    root: usize,
    reward0: f64,
) -> f64 {
    let mut value = reward0;
    let mut root_value = reward0;
    for &(index, actions) in path.iter().rev() {
        let node = &mut nodes[index];
        for (side, pick) in actions.into_iter().enumerate() {
            if let Some(action) = pick {
                node.w[side][action] += if side == 0 { value } else { 1.0 - value };
            }
        }
        if index == root {
            root_value = value;
        } else if value > 0.000_001 && value < 0.999_999 {
            value = node.backed_up_value(value);
        }
    }
    root_value
}

#[inline]
pub(crate) fn leaf_eval_cached(
    cfg: &RmConfig,
    sim: &Battle,
    dex: &Dex,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> f64 {
    let rc = cache.map(|c| &c.roster_compact);
    match &cfg.playout {
        Playout::Uniform => crate::mcts::hp_eval(sim),
        Playout::Heavy { weights, .. } => {
            if cfg.settlement.uses_blindspot_leaf() {
                crate::eval::eval_leaf_blindspot_cached(sim, dex, weights, rc)
            } else {
                crate::eval::eval_leaf_cached(sim, dex, weights, rc)
            }
        }
    }
}

pub(crate) fn default_leaf(
    cfg: &RmConfig,
    sim: &mut Battle,
    dex: &Dex,
    turn_cap: u16,
    rng: &mut SplitMix64,
    rollout: bool,
) -> f64 {
    default_leaf_cached(cfg, sim, dex, turn_cap, rng, rollout, None)
}

#[inline]
pub(crate) fn compact_leaf_eval(
    cfg: &RmConfig,
    cb: &nc2000_engine::compact::CompactBattle,
    table: &nc2000_engine::compact::MatchTable,
) -> f64 {
    match &cfg.playout {
        Playout::Uniform => crate::mcts::compact_hp_eval(cb, table),
        Playout::Heavy { weights, .. } => {
            if cfg.settlement.uses_blindspot_leaf() {
                crate::eval::compact_eval_leaf_blindspot(cb, table, weights)
            } else {
                crate::eval::compact_eval_leaf(cb, table, weights)
            }
        }
    }
}

#[inline]
pub(crate) fn compact_default_leaf(
    cfg: &RmConfig,
    cb: &mut nc2000_engine::compact::CompactBattle,
    table: &nc2000_engine::compact::MatchTable,
    turn_cap: u16,
    rng: &mut SplitMix64,
    rollout: bool,
) -> f64 {
    if !rollout {
        crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
        return compact_leaf_eval(cfg, cb, table);
    }
    if let Some(v) = crate::eval::compact_turn_limit_outcome(cb, table) {
        let mut info = crate::mcts::SimEndInfo::from_compact(cb);
        if info.outcome == 0 {
            info.outcome = crate::mcts::value_to_outcome_code(v);
        }
        crate::mcts::set_last_sim_end(info);
        return v;
    }
    if cb.turn > turn_cap || matches!(cfg.playout, Playout::Heavy { turns: 0, .. }) {
        crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
        return compact_leaf_eval(cfg, cb, table);
    }
    let effective_cap = table
        .ruleset
        .turn_limit()
        .map_or(turn_cap, |lim| turn_cap.min(lim));
    let cutoff = match cfg.playout {
        Playout::Uniform => effective_cap,
        Playout::Heavy { turns, .. } => {
            effective_cap.min(cb.turn.saturating_add(turns.saturating_sub(1)))
        }
    };
    let rules = cfg.rollout_rules();
    if !rules.baton_pass {
        cb.sides[0].side_flags |= nc2000_engine::compact::SIDE0_DISABLE_BP_FIX;
    }
    crate::mcts::compact_playout_value(cb, table, &cfg.playout, cutoff, rng, rules)
}

#[inline]
fn compact_cf_or_default_leaf(
    cfg: &RmConfig,
    cb: &mut nc2000_engine::compact::CompactBattle,
    table: &nc2000_engine::compact::MatchTable,
    tempo_cache: Option<&crate::tempo::TempoMatchCache>,
    turn_cap: u16,
    rng: &mut SplitMix64,
    rollout: bool,
) -> f64 {
    if let Some(tc) = tempo_cache.filter(|_| cfg.settlement.uses_cf_value_puct()) {
        if cb.outcome != 0 {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
            return match cb.outcome {
                1 => 1.0,
                2 => 0.0,
                _ => 0.5,
            };
        }
        if let Some(v) = crate::eval::compact_turn_limit_outcome(cb, table) {
            let mut info = crate::mcts::SimEndInfo::from_compact(cb);
            if info.outcome == 0 {
                info.outcome = crate::mcts::value_to_outcome_code(v);
            }
            crate::mcts::set_last_sim_end(info);
            return v;
        }
        let alive_sum =
            cb.sides[0].alive_mask.count_ones() + cb.sides[1].alive_mask.count_ones();
        if alive_sum <= 3 {
            // Hybrid Endgame Guard (`n0 + n1 <= 3` -> `8r` BlindSpotLeaf + linear.rs).
            return compact_default_leaf(cfg, cb, table, turn_cap, rng, rollout);
        }
        let v = crate::compact_az::evaluate_cf_value_resolving_switches(cb, table, Some(tc), 1.0);
        crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
        return v;
    }
    compact_default_leaf(cfg, cb, table, turn_cap, rng, rollout)
}

#[inline]
fn back_up_compact_path(
    nodes: &mut [CompactNode],
    path: &[(usize, [Option<usize>; 2])],
    root: usize,
    reward0: f64,
    pure_mc: bool,
) -> f64 {
    let mut value = reward0;
    let mut root_value = reward0;
    for &(index, actions) in path.iter().rev() {
        let node = &mut nodes[index];
        if let Some(action) = actions[0] {
            node.sides[0].w[action] += value;
        }
        if let Some(action) = actions[1] {
            node.sides[1].w[action] += 1.0 - value;
        }
        if index == root {
            root_value = value;
        } else if !pure_mc && value > 0.000_001 && value < 0.999_999 {
            value = node.backed_up_value(value);
        }
    }
    root_value
}

/// Back up every node in a ply-1+ compact subtree (including the Turn-1 node at ply 1)
/// and return the empirical-Bayes backed-up value for the ply-0 Team Preview root.
#[inline]
fn back_up_compact_subtree(
    nodes: &mut [CompactNode],
    path: &[(usize, [Option<usize>; 2])],
    reward0: f64,
) -> f64 {
    let mut value = reward0;
    for &(index, actions) in path.iter().rev() {
        let node = &mut nodes[index];
        if let Some(action) = actions[0] {
            node.sides[0].w[action] += value;
        }
        if let Some(action) = actions[1] {
            node.sides[1].w[action] += 1.0 - value;
        }
        if value > 0.000_001 && value < 0.999_999 {
            value = node.backed_up_value(value);
        }
    }
    value
}

#[inline]
fn select_preview_root(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    root_node: &mut Node,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
) -> ([Option<usize>; 2], [[u8; 3]; 2]) {
    let mut selected = [None; 2];
    let mut picks = [[0u8; 3]; 2];
    for s in 0..2usize {
        let k = root_node.acts[s].len();
        if k == 0 {
            continue;
        }
        let ai = if k == 1 {
            0
        } else {
            let ai = match force_root[s] {
                Some(f) => {
                    root_node.n[s][f] += 1;
                    f
                }
                None => select_ucb(cfg, rng, root_node, s),
            };
            selected[s] = Some(ai);
            ai
        };
        root_joint[s] = ai;
        if let SearchChoice::Team(slots) = root_node.acts[s][ai] {
            picks[s] = slots;
        } else {
            unreachable!("CompactPreview root contains non-Team choice");
        }
    }
    (selected, picks)
}

#[inline]
fn apply_preview_root_backup(
    root_node: &mut Node,
    selected: [Option<usize>; 2],
    value: f64,
) -> f64 {
    if let Some(a0) = selected[0] {
        root_node.w[0][a0] += value;
    }
    if let Some(a1) = selected[1] {
        root_node.w[1][a1] += 1.0 - value;
    }
    value
}

/// Hot-path Team Preview iteration: selects `(pick0, pick1)` on the 60×60 ply-0 `Node`,
/// synthesizes Turn 1 directly onto a 256-byte `CompactBattle` from `CompactPreviewRoster`,
/// and runs all ply-1+ tree descent, transposition lookup, rollout, and backup natively on
/// `CompactBattle` with zero `Battle` copies or heap allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_compact_preview_iteration(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    root_node: &mut Node,
    compact_nodes: &mut Vec<CompactNode>,
    compact_table: &mut CompactTt,
    roster: &nc2000_engine::compact::CompactPreviewRoster,
    turn1_seed: u64,
    turn_cap: u16,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
) -> f64 {
    let (root_selected, picks) = select_preview_root(cfg, rng, root_node, force_root, root_joint);
    let (match_table, mut cb) = roster.build_turn1(picks, turn1_seed);

    let child_value = if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &match_table) {
        let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
        if info.outcome == 0 {
            info.outcome = crate::mcts::value_to_outcome_code(v);
        }
        crate::mcts::set_last_sim_end(info);
        v
    } else if cb.turn > turn_cap {
        compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
    } else {
        let omit_qc = !cb.quick_claw_observable(&match_table);
        let key = cb.search_key(&match_table, cfg.hp_buckets, omit_qc);
        let prev_len = compact_table.len();
        let first_child = compact_table.get_or_materialize(key, compact_nodes, || {
            CompactNode::at(&cb, &match_table)
        });
        if compact_table.len() > prev_len {
            compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, true)
        } else {
            *depth_out += 1;
            let mut path = nc2000_engine::smallvec::SmallVec::<
                [(usize, [Option<usize>; 2]); 16],
            >::new();
            let mut node_idx = first_child;
            let reward0 = loop {
                let mut joint = [7u8, 7u8];
                let mut selected = [None; 2];
                for s in 0..2usize {
                    let k = compact_nodes[node_idx].len(s);
                    if k == 0 {
                        continue;
                    }
                    let ai = if k == 1 {
                        0
                    } else {
                        let sn = &mut compact_nodes[node_idx].sides[s];
                        let ai = select_ucb_counts(cfg.c, rng, &mut sn.n[..k], &sn.w[..k]);
                        selected[s] = Some(ai);
                        ai
                    };
                    joint[s] = compact_nodes[node_idx].act(s, ai);
                }
                if selected[0].is_some() || selected[1].is_some() {
                    path.push((node_idx, selected));
                }
                if joint == [7, 7] {
                    break compact_default_leaf(
                        cfg,
                        &mut cb,
                        &match_table,
                        turn_cap,
                        rng,
                        false,
                    );
                }
                cb.apply_actions(&match_table, joint);
                if cb.outcome != 0 {
                    crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                    break match cb.outcome {
                        1 => 1.0,
                        2 => 0.0,
                        _ => 0.5,
                    };
                }
                if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &match_table) {
                    let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
                    if info.outcome == 0 {
                        info.outcome = crate::mcts::value_to_outcome_code(v);
                    }
                    crate::mcts::set_last_sim_end(info);
                    break v;
                }
                if cb.turn > turn_cap {
                    break compact_default_leaf(
                        cfg,
                        &mut cb,
                        &match_table,
                        turn_cap,
                        rng,
                        false,
                    );
                }
                let omit_qc = !cb.quick_claw_observable(&match_table);
                let key = cb.search_key(&match_table, cfg.hp_buckets, omit_qc);
                match compact_table.probe_or_mark(key, compact_nodes, || {
                    CompactNode::at(&cb, &match_table)
                }) {
                    Some(child) => {
                        *depth_out += 1;
                        node_idx = child;
                    }
                    None => {
                        break compact_default_leaf(
                            cfg,
                            &mut cb,
                            &match_table,
                            turn_cap,
                            rng,
                            true,
                        );
                    }
                }
            };
            back_up_compact_subtree(compact_nodes, &path, reward0)
        }
    };

    apply_preview_root_backup(root_node, root_selected, child_value)
}

/// Fast-path Team Preview `CompactBattle` iteration with lazy `EndgameSession` leaf interception.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_compact_preview_iteration_with_endgame(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    root_node: &mut Node,
    compact_nodes: &mut Vec<CompactNode>,
    compact_table: &mut CompactTt,
    roster: &nc2000_engine::compact::CompactPreviewRoster,
    turn1_seed: u64,
    turn_cap: u16,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    session: &mut crate::endgame::EndgameSession,
    clock: &mut impl FnMut() -> f64,
    materialize: &mut impl FnMut(
        &nc2000_engine::compact::CompactBattle,
        &nc2000_engine::compact::MatchTable,
        &mut SplitMix64,
        bool,
        &mut crate::endgame::EndgameSession,
        &mut dyn FnMut() -> f64,
    ) -> f64,
) -> f64 {
    let (root_selected, picks) = select_preview_root(cfg, rng, root_node, force_root, root_joint);
    let (match_table, mut cb) = roster.build_turn1(picks, turn1_seed);

    let child_value = if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &match_table) {
        let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
        if info.outcome == 0 {
            info.outcome = crate::mcts::value_to_outcome_code(v);
        }
        crate::mcts::set_last_sim_end(info);
        v
    } else if cb.turn > turn_cap {
        if session.can_probe() && session.eligible_compact(&cb, &match_table) {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
            materialize(&cb, &match_table, rng, false, session, clock)
        } else {
            compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
        }
    } else {
        let omit_qc = !cb.quick_claw_observable(&match_table);
        let key = cb.search_key(&match_table, cfg.hp_buckets, omit_qc);
        let prev_len = compact_table.len();
        let first_child = compact_table.get_or_materialize(key, compact_nodes, || {
            CompactNode::at(&cb, &match_table)
        });
        if compact_table.len() > prev_len {
            if session.can_probe() && session.eligible_compact(&cb, &match_table) {
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                materialize(&cb, &match_table, rng, true, session, clock)
            } else {
                compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, true)
            }
        } else {
            *depth_out += 1;
            let mut path = nc2000_engine::smallvec::SmallVec::<
                [(usize, [Option<usize>; 2]); 16],
            >::new();
            let mut node_idx = first_child;
            let reward0 = loop {
                let mut joint = [7u8, 7u8];
                let mut selected = [None; 2];
                for s in 0..2usize {
                    let k = compact_nodes[node_idx].len(s);
                    if k == 0 {
                        continue;
                    }
                    let ai = if k == 1 {
                        0
                    } else {
                        let sn = &mut compact_nodes[node_idx].sides[s];
                        let ai = select_ucb_counts(cfg.c, rng, &mut sn.n[..k], &sn.w[..k]);
                        selected[s] = Some(ai);
                        ai
                    };
                    joint[s] = compact_nodes[node_idx].act(s, ai);
                }
                if selected[0].is_some() || selected[1].is_some() {
                    path.push((node_idx, selected));
                }
                if joint == [7, 7] {
                    break if session.can_probe() && session.eligible_compact(&cb, &match_table) {
                        crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                        materialize(&cb, &match_table, rng, false, session, clock)
                    } else {
                        compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
                    };
                }
                cb.apply_actions(&match_table, joint);
                if cb.outcome != 0 {
                    crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                    break match cb.outcome {
                        1 => 1.0,
                        2 => 0.0,
                        _ => 0.5,
                    };
                }
                if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &match_table) {
                    let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
                    if info.outcome == 0 {
                        info.outcome = crate::mcts::value_to_outcome_code(v);
                    }
                    crate::mcts::set_last_sim_end(info);
                    break v;
                }
                if cb.turn > turn_cap {
                    break if session.can_probe() && session.eligible_compact(&cb, &match_table) {
                        crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                        materialize(&cb, &match_table, rng, false, session, clock)
                    } else {
                        compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
                    };
                }
                let omit_qc = !cb.quick_claw_observable(&match_table);
                let key = cb.search_key(&match_table, cfg.hp_buckets, omit_qc);
                match compact_table.probe_or_mark(key, compact_nodes, || {
                    CompactNode::at(&cb, &match_table)
                }) {
                    Some(child) => {
                        *depth_out += 1;
                        node_idx = child;
                    }
                    None => {
                        break if session.can_probe()
                            && session.eligible_compact(&cb, &match_table)
                        {
                            crate::mcts::set_last_sim_end(
                                crate::mcts::SimEndInfo::from_compact(&cb),
                            );
                            materialize(&cb, &match_table, rng, true, session, clock)
                        } else {
                            compact_default_leaf(
                                cfg,
                                &mut cb,
                                &match_table,
                                turn_cap,
                                rng,
                                true,
                            )
                        };
                    }
                }
            };
            back_up_compact_subtree(compact_nodes, &path, reward0)
        }
    };

    apply_preview_root_backup(root_node, root_selected, child_value)
}

/// Callback-enabled Team Preview `CompactBattle` iteration (`step_observed`, `step_with_leaf`,
/// `step_forced_joint_with_root_child_value`). Executes identical ply-0/ply-1+ transitions,
/// TT keys, and RNG draws as [`run_compact_preview_iteration`], materializing `battle_buf`
/// via `sync_to_battle` only at callback points.
#[allow(clippy::too_many_arguments)]
#[cold]
pub(crate) fn run_compact_preview_iteration_with_hooks(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    root_node: &mut Node,
    root_node_idx: usize,
    compact_nodes: &mut Vec<CompactNode>,
    compact_table: &mut CompactTt,
    roster: &nc2000_engine::compact::CompactPreviewRoster,
    turn1_seed: u64,
    dex: &Dex,
    battle_buf: &mut Battle,
    turn_cap: u16,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    mut leaf: Option<&mut dyn FnMut(&mut Battle, &mut SplitMix64, bool) -> f64>,
    mut trace: Option<&mut dyn FnMut(SearchTrace<'_>)>,
    mut root_child_value: Option<&mut dyn FnMut(&Battle) -> Option<f64>>,
) -> f64 {
    let (root_selected, picks) = select_preview_root(cfg, rng, root_node, force_root, root_joint);
    if let Some(tr) = trace.as_deref_mut() {
        let t_acts = [root_node.acts[0].to_vec(), root_node.acts[1].to_vec()];
        let t_n = [root_node.n[0].to_vec(), root_node.n[1].to_vec()];
        let t_w = [root_node.w[0].to_vec(), root_node.w[1].to_vec()];
        let chosen = [
            root_node.acts[0].get(root_joint[0]).copied(),
            root_node.acts[1].get(root_joint[1]).copied(),
        ];
        tr(SearchTrace::Choice {
            battle: battle_buf,
            node: root_node_idx,
            actions: &t_acts,
            visits: &t_n,
            rewards: &t_w,
            chosen,
        });
    }

    let (match_table, mut cb) = roster.build_turn1(picks, turn1_seed);

    let child_value = 'eval: {
        if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &match_table) {
            let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
            if info.outcome == 0 {
                info.outcome = crate::mcts::value_to_outcome_code(v);
            }
            crate::mcts::set_last_sim_end(info);
            break 'eval v;
        }
        if let Some(eval_child) = root_child_value.as_deref_mut() {
            cb.sync_to_battle(&match_table, dex, battle_buf);
            if let Some(value) = eval_child(battle_buf) {
                assert!((0. ..=1.).contains(&value));
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                break 'eval value;
            }
        }
        if cb.turn > turn_cap {
            if let Some(tr) = trace.as_deref_mut() {
                cb.sync_to_battle(&match_table, dex, battle_buf);
                tr(SearchTrace::Leaf {
                    battle: battle_buf,
                    rng,
                    rollout: false,
                });
            }
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
            break 'eval if let Some(lf) = leaf.as_deref_mut() {
                cb.sync_to_battle(&match_table, dex, battle_buf);
                lf(battle_buf, rng, false)
            } else {
                compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
            };
        }
        let omit_qc = !cb.quick_claw_observable(&match_table);
        let key = cb.search_key(&match_table, cfg.hp_buckets, omit_qc);
        let prev_len = compact_table.len();
        let first_child = compact_table.get_or_materialize(key, compact_nodes, || {
            CompactNode::at(&cb, &match_table)
        });
        if compact_table.len() > prev_len {
            if let Some(tr) = trace.as_deref_mut() {
                cb.sync_to_battle(&match_table, dex, battle_buf);
                tr(SearchTrace::Leaf {
                    battle: battle_buf,
                    rng,
                    rollout: true,
                });
            }
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
            break 'eval if let Some(lf) = leaf.as_deref_mut() {
                cb.sync_to_battle(&match_table, dex, battle_buf);
                lf(battle_buf, rng, true)
            } else {
                compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, true)
            };
        }

        *depth_out += 1;
        let mut path = nc2000_engine::smallvec::SmallVec::<
            [(usize, [Option<usize>; 2]); 16],
        >::new();
        let mut node_idx = first_child;
        let reward0 = loop {
            let mut joint = [7u8, 7u8];
            let mut selected = [None; 2];
            for s in 0..2usize {
                let k = compact_nodes[node_idx].len(s);
                if k == 0 {
                    continue;
                }
                let ai = if k == 1 {
                    0
                } else {
                    let sn = &mut compact_nodes[node_idx].sides[s];
                    let ai = select_ucb_counts(cfg.c, rng, &mut sn.n[..k], &sn.w[..k]);
                    selected[s] = Some(ai);
                    ai
                };
                joint[s] = compact_nodes[node_idx].act(s, ai);
            }
            if selected[0].is_some() || selected[1].is_some() {
                path.push((node_idx, selected));
            }
            if let Some(tr) = trace.as_deref_mut() {
                emit_compact_choice_trace(
                    &cb,
                    &match_table,
                    dex,
                    battle_buf,
                    node_idx | (1usize << 30),
                    &compact_nodes[node_idx],
                    joint,
                    tr,
                );
            }
            if joint == [7, 7] {
                if let Some(tr) = trace.as_deref_mut() {
                    cb.sync_to_battle(&match_table, dex, battle_buf);
                    tr(SearchTrace::Leaf {
                        battle: battle_buf,
                        rng,
                        rollout: false,
                    });
                }
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                break if let Some(lf) = leaf.as_deref_mut() {
                    cb.sync_to_battle(&match_table, dex, battle_buf);
                    lf(battle_buf, rng, false)
                } else {
                    compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
                };
            }
            cb.apply_actions(&match_table, joint);
            if cb.outcome != 0 {
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                break match cb.outcome {
                    1 => 1.0,
                    2 => 0.0,
                    _ => 0.5,
                };
            }
            if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &match_table) {
                let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
                if info.outcome == 0 {
                    info.outcome = crate::mcts::value_to_outcome_code(v);
                }
                crate::mcts::set_last_sim_end(info);
                break v;
            }
            if cb.turn > turn_cap
                || (cb.turn == u16::MAX && *depth_out >= u32::from(cfg.horizon.max(1)) * 4)
            {
                if let Some(tr) = trace.as_deref_mut() {
                    cb.sync_to_battle(&match_table, dex, battle_buf);
                    tr(SearchTrace::Leaf {
                        battle: battle_buf,
                        rng,
                        rollout: false,
                    });
                }
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                break if let Some(lf) = leaf.as_deref_mut() {
                    cb.sync_to_battle(&match_table, dex, battle_buf);
                    lf(battle_buf, rng, false)
                } else {
                    compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, false)
                };
            }
            let omit_qc = !cb.quick_claw_observable(&match_table);
            let key = cb.search_key(&match_table, cfg.hp_buckets, omit_qc);
            match compact_table.probe_or_mark(key, compact_nodes, || {
                CompactNode::at(&cb, &match_table)
            }) {
                Some(child) => {
                    *depth_out += 1;
                    node_idx = child;
                }
                None => {
                    if let Some(tr) = trace.as_deref_mut() {
                        cb.sync_to_battle(&match_table, dex, battle_buf);
                        tr(SearchTrace::Leaf {
                            battle: battle_buf,
                            rng,
                            rollout: true,
                        });
                    }
                    crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
                    break if let Some(lf) = leaf.as_deref_mut() {
                        cb.sync_to_battle(&match_table, dex, battle_buf);
                        lf(battle_buf, rng, true)
                    } else {
                        compact_default_leaf(cfg, &mut cb, &match_table, turn_cap, rng, true)
                    };
                }
            }
        };
        back_up_compact_subtree(compact_nodes, &path, reward0)
    };

    let root_reward0 = apply_preview_root_backup(root_node, root_selected, child_value);
    if let Some(tr) = trace {
        cb.sync_to_battle(&match_table, dex, battle_buf);
        tr(SearchTrace::Result {
            battle: battle_buf,
            reward0: root_reward0,
        });
    }
    root_reward0
}

/// Hot-path iteration natively over 256-byte `CompactBattle` with zero `Battle` allocation
/// and zero `from_battle` conversion. When `cfg.settlement == CfValuePuct` and `tempo_cache`
/// is supplied, interior nodes use `P_net` PUCT (`c_puct = 1.0`, `fpu_red = 0.09`, `eps = 0.02`),
/// leaves settle via 0-rollout `CF-V_net` v2 (`n0+n1 <= 3` Hybrid Endgame Guard), and backup
/// uses pure MC (`lam = 0.0`), matching the certified `+52.3` Elo Champion.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_compact_iteration(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    nodes: &mut Vec<CompactNode>,
    table: &mut CompactTt,
    cb: &mut nc2000_engine::compact::CompactBattle,
    match_table: &nc2000_engine::compact::MatchTable,
    tempo_cache: Option<&crate::tempo::TempoMatchCache>,
    turn_cap: u16,
    start: usize,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
) -> f64 {
    let cf_tc = tempo_cache.filter(|_| cfg.settlement.uses_cf_value_puct());
    let mut path = nc2000_engine::smallvec::SmallVec::<[(usize, [Option<usize>; 2]); 16]>::new();
    let mut node_idx = start;

    let reward0 = loop {
        let at_root = node_idx == start;
        if !at_root {
            if let Some(tc) = cf_tc {
                nodes[node_idx].ensure_puct_priors(cb, match_table, tc, 0.02);
            }
        }
        let mut joint = [7u8, 7u8];
        let mut selected = [None; 2];
        for s in 0..2usize {
            let k = nodes[node_idx].len(s);
            if k == 0 {
                continue;
            }
            let ai = if k == 1 {
                0
            } else {
                let ai = match force_root[s] {
                    Some(f) if at_root => {
                        nodes[node_idx].sides[s].n[f] += 1;
                        f
                    }
                    _ if !at_root && cf_tc.is_some() => nodes[node_idx].select_puct(s, 1.0, 0.09),
                    _ => {
                        let sn = &mut nodes[node_idx].sides[s];
                        select_ucb_counts(cfg.c, rng, &mut sn.n[..k], &sn.w[..k])
                    }
                };
                selected[s] = Some(ai);
                ai
            };
            joint[s] = nodes[node_idx].act(s, ai);
            if at_root {
                root_joint[s] = ai;
            }
        }
        if selected[0].is_some() || selected[1].is_some() {
            path.push((node_idx, selected));
        }
        if joint == [7, 7] {
            break compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, false);
        }
        cb.apply_actions(match_table, joint);
        if cb.outcome != 0 {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
            break match cb.outcome {
                1 => 1.0,
                2 => 0.0,
                _ => 0.5,
            };
        }
        if let Some(v) = crate::eval::compact_turn_limit_outcome(cb, match_table) {
            let mut info = crate::mcts::SimEndInfo::from_compact(cb);
            if info.outcome == 0 {
                info.outcome = crate::mcts::value_to_outcome_code(v);
            }
            crate::mcts::set_last_sim_end(info);
            break v;
        }
        if cb.turn > turn_cap
            || (cb.turn == u16::MAX && *depth_out >= u32::from(cfg.horizon.max(1)) * 4)
        {
            break compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, false);
        }
        let omit_qc = !cb.quick_claw_observable(match_table);
        let key = cb.search_key(match_table, cfg.hp_buckets, omit_qc);
        match table.probe_or_mark(key, nodes, || CompactNode::at(cb, match_table)) {
            Some(child) => {
                *depth_out += 1;
                node_idx = child;
            }
            None => {
                break compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, true);
            }
        }
    };

    back_up_compact_path(nodes, &path, start, reward0, cf_tc.is_some())
}

/// Fast-path `CompactBattle` iteration with lazy `EndgameSession` leaf interception:
/// runs with ZERO `Battle` reset / `sync_to_battle` / `from_battle` overhead whenever the
/// reached leaf is ineligible for `EndgameSession` (e.g. 3v3 / 3v2 turns in WASM production),
/// materializing `Battle` via `sync_to_battle` ONLY on eligible small-endgame leaves (`<= 2v2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_compact_iteration_with_endgame(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    nodes: &mut Vec<CompactNode>,
    table: &mut CompactTt,
    cb: &mut nc2000_engine::compact::CompactBattle,
    match_table: &nc2000_engine::compact::MatchTable,
    tempo_cache: Option<&crate::tempo::TempoMatchCache>,
    turn_cap: u16,
    start: usize,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    session: &mut crate::endgame::EndgameSession,
    clock: &mut impl FnMut() -> f64,
    materialize: &mut impl FnMut(
        &nc2000_engine::compact::CompactBattle,
        &nc2000_engine::compact::MatchTable,
        &mut SplitMix64,
        bool,
        &mut crate::endgame::EndgameSession,
        &mut dyn FnMut() -> f64,
    ) -> f64,
) -> f64 {
    let cf_tc = tempo_cache.filter(|_| cfg.settlement.uses_cf_value_puct());
    let mut path = nc2000_engine::smallvec::SmallVec::<[(usize, [Option<usize>; 2]); 16]>::new();
    let mut node_idx = start;

    let reward0 = loop {
        let at_root = node_idx == start;
        if !at_root {
            if let Some(tc) = cf_tc {
                nodes[node_idx].ensure_puct_priors(cb, match_table, tc, 0.02);
            }
        }
        let mut joint = [7u8, 7u8];
        let mut selected = [None; 2];
        for s in 0..2usize {
            let k = nodes[node_idx].len(s);
            if k == 0 {
                continue;
            }
            let ai = if k == 1 {
                0
            } else {
                let ai = match force_root[s] {
                    Some(f) if at_root => {
                        nodes[node_idx].sides[s].n[f] += 1;
                        f
                    }
                    _ if !at_root && cf_tc.is_some() => nodes[node_idx].select_puct(s, 1.0, 0.09),
                    _ => {
                        let sn = &mut nodes[node_idx].sides[s];
                        select_ucb_counts(cfg.c, rng, &mut sn.n[..k], &sn.w[..k])
                    }
                };
                selected[s] = Some(ai);
                ai
            };
            joint[s] = nodes[node_idx].act(s, ai);
            if at_root {
                root_joint[s] = ai;
            }
        }
        if selected[0].is_some() || selected[1].is_some() {
            path.push((node_idx, selected));
        }
        if joint == [7, 7] {
            break if session.can_probe() && session.eligible_compact(cb, match_table) {
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
                materialize(cb, match_table, rng, false, session, clock)
            } else {
                compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, false)
            };
        }
        cb.apply_actions(match_table, joint);
        if cb.outcome != 0 {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
            break match cb.outcome {
                1 => 1.0,
                2 => 0.0,
                _ => 0.5,
            };
        }
        if let Some(v) = crate::eval::compact_turn_limit_outcome(cb, match_table) {
            let mut info = crate::mcts::SimEndInfo::from_compact(cb);
            if info.outcome == 0 {
                info.outcome = crate::mcts::value_to_outcome_code(v);
            }
            crate::mcts::set_last_sim_end(info);
            break v;
        }
        if cb.turn > turn_cap
            || (cb.turn == u16::MAX && *depth_out >= u32::from(cfg.horizon.max(1)) * 4)
        {
            break if session.can_probe() && session.eligible_compact(cb, match_table) {
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
                materialize(cb, match_table, rng, false, session, clock)
            } else {
                compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, false)
            };
        }
        let omit_qc = !cb.quick_claw_observable(match_table);
        let key = cb.search_key(match_table, cfg.hp_buckets, omit_qc);
        match table.probe_or_mark(key, nodes, || CompactNode::at(cb, match_table)) {
            Some(child) => {
                *depth_out += 1;
                node_idx = child;
            }
            None => {
                break if session.can_probe() && session.eligible_compact(cb, match_table) {
                    crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
                    materialize(cb, match_table, rng, true, session, clock)
                } else {
                    compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, true)
                };
            }
        }
    };

    back_up_compact_path(nodes, &path, start, reward0, cf_tc.is_some())
}

#[cold]
#[inline(never)]
fn emit_compact_choice_trace(
    cb: &nc2000_engine::compact::CompactBattle,
    match_table: &nc2000_engine::compact::MatchTable,
    dex: &Dex,
    battle_buf: &mut Battle,
    node_idx: usize,
    node: &CompactNode,
    joint: [u8; 2],
    trace: &mut dyn FnMut(SearchTrace<'_>),
) {
    cb.sync_to_battle(match_table, dex, battle_buf);
    let mut t_acts = [Vec::new(), Vec::new()];
    let mut t_n = [Vec::new(), Vec::new()];
    let mut t_w = [Vec::new(), Vec::new()];
    let mut t_chosen = [None, None];
    for s in 0..2usize {
        let k = node.len(s);
        t_acts[s].reserve(k);
        t_n[s].extend_from_slice(&node.sides[s].n[..k]);
        t_w[s].extend(node.sides[s].w[..k].iter().map(|&x| f64::from(x)));
        for i in 0..k {
            if let Some(sc) =
                cb.decode_action(match_table, dex, s, node.act(s, i), &battle_buf.sides[s].party)
            {
                t_acts[s].push(sc);
            }
        }
        if joint[s] < 7 {
            t_chosen[s] =
                cb.decode_action(match_table, dex, s, joint[s], &battle_buf.sides[s].party);
        }
    }
    trace(SearchTrace::Choice {
        battle: battle_buf,
        node: node_idx,
        actions: &t_acts,
        visits: &t_n,
        rewards: &t_w,
        chosen: t_chosen,
    });
}

/// Callback-enabled `CompactBattle` iteration (`step_observed`, `step_with_leaf`,
/// `step_with_endgame`, `step_forced_joint_with_root_child_value`). Executes the exact same
/// `CompactBattle` tree transitions, keys, and RNG stream as [`run_compact_iteration`],
/// materializing `battle_buf` via `sync_to_battle` only at callback points.
#[allow(clippy::too_many_arguments)]
#[cold]
pub(crate) fn run_compact_iteration_with_hooks(
    cfg: &RmConfig,
    rng: &mut SplitMix64,
    nodes: &mut Vec<CompactNode>,
    table: &mut CompactTt,
    cb: &mut nc2000_engine::compact::CompactBattle,
    match_table: &nc2000_engine::compact::MatchTable,
    tempo_cache: Option<&crate::tempo::TempoMatchCache>,
    dex: &Dex,
    battle_buf: &mut Battle,
    turn_cap: u16,
    start: usize,
    force_root: [Option<usize>; 2],
    root_joint: &mut [usize; 2],
    depth_out: &mut u32,
    mut leaf: Option<&mut dyn FnMut(&mut Battle, &mut SplitMix64, bool) -> f64>,
    mut trace: Option<&mut dyn FnMut(SearchTrace<'_>)>,
    mut root_child_value: Option<&mut dyn FnMut(&Battle) -> Option<f64>>,
) -> f64 {
    let cf_tc = tempo_cache.filter(|_| cfg.settlement.uses_cf_value_puct());
    let mut path = nc2000_engine::smallvec::SmallVec::<[(usize, [Option<usize>; 2]); 16]>::new();
    let mut node_idx = start;

    let reward0 = loop {
        let at_root = node_idx == start;
        if !at_root {
            if let Some(tc) = cf_tc {
                nodes[node_idx].ensure_puct_priors(cb, match_table, tc, 0.02);
            }
        }
        let mut joint = [7u8, 7u8];
        let mut selected = [None; 2];
        for s in 0..2usize {
            let k = nodes[node_idx].len(s);
            if k == 0 {
                continue;
            }
            let ai = if k == 1 {
                0
            } else {
                let ai = match force_root[s] {
                    Some(f) if at_root => {
                        nodes[node_idx].sides[s].n[f] += 1;
                        f
                    }
                    _ if !at_root && cf_tc.is_some() => nodes[node_idx].select_puct(s, 1.0, 0.09),
                    _ => {
                        let sn = &mut nodes[node_idx].sides[s];
                        select_ucb_counts(cfg.c, rng, &mut sn.n[..k], &sn.w[..k])
                    }
                };
                selected[s] = Some(ai);
                ai
            };
            joint[s] = nodes[node_idx].act(s, ai);
            if at_root {
                root_joint[s] = ai;
            }
        }
        if selected[0].is_some() || selected[1].is_some() {
            path.push((node_idx, selected));
        }
        if let Some(tr) = trace.as_deref_mut() {
            emit_compact_choice_trace(
                cb,
                match_table,
                dex,
                battle_buf,
                node_idx,
                &nodes[node_idx],
                joint,
                tr,
            );
        }
        if joint == [7, 7] {
            if let Some(tr) = trace.as_deref_mut() {
                cb.sync_to_battle(match_table, dex, battle_buf);
                tr(SearchTrace::Leaf {
                    battle: battle_buf,
                    rng,
                    rollout: false,
                });
            }
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
            break if let Some(lf) = leaf.as_deref_mut() {
                cb.sync_to_battle(match_table, dex, battle_buf);
                lf(battle_buf, rng, false)
            } else {
                compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, false)
            };
        }
        cb.apply_actions(match_table, joint);
        if cb.outcome != 0 {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
            break match cb.outcome {
                1 => 1.0,
                2 => 0.0,
                _ => 0.5,
            };
        }
        if let Some(v) = crate::eval::compact_turn_limit_outcome(cb, match_table) {
            let mut info = crate::mcts::SimEndInfo::from_compact(cb);
            if info.outcome == 0 {
                info.outcome = crate::mcts::value_to_outcome_code(v);
            }
            crate::mcts::set_last_sim_end(info);
            break v;
        }
        if at_root {
            if let Some(eval_child) = root_child_value.as_deref_mut() {
                cb.sync_to_battle(match_table, dex, battle_buf);
                if let Some(value) = eval_child(battle_buf) {
                    assert!((0. ..=1.).contains(&value));
                    crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
                    break value;
                }
            }
        }
        if cb.turn > turn_cap
            || (cb.turn == u16::MAX && *depth_out >= u32::from(cfg.horizon.max(1)) * 4)
        {
            if let Some(tr) = trace.as_deref_mut() {
                cb.sync_to_battle(match_table, dex, battle_buf);
                tr(SearchTrace::Leaf {
                    battle: battle_buf,
                    rng,
                    rollout: false,
                });
            }
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
            break if let Some(lf) = leaf.as_deref_mut() {
                cb.sync_to_battle(match_table, dex, battle_buf);
                lf(battle_buf, rng, false)
            } else {
                compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, false)
            };
        }
        let omit_qc = !cb.quick_claw_observable(match_table);
        let key = cb.search_key(match_table, cfg.hp_buckets, omit_qc);
        match table.probe_or_mark(key, nodes, || CompactNode::at(cb, match_table)) {
            Some(child) => {
                *depth_out += 1;
                node_idx = child;
            }
            None => {
                if let Some(tr) = trace.as_deref_mut() {
                    cb.sync_to_battle(match_table, dex, battle_buf);
                    tr(SearchTrace::Leaf {
                        battle: battle_buf,
                        rng,
                        rollout: true,
                    });
                }
                crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(cb));
                break if let Some(lf) = leaf.as_deref_mut() {
                    cb.sync_to_battle(match_table, dex, battle_buf);
                    lf(battle_buf, rng, true)
                } else {
                    compact_cf_or_default_leaf(cfg, cb, match_table, cf_tc, turn_cap, rng, true)
                };
            }
        }
    };

    let root_reward0 = back_up_compact_path(nodes, &path, start, reward0, cf_tc.is_some());
    if let Some(tr) = trace {
        cb.sync_to_battle(match_table, dex, battle_buf);
        tr(SearchTrace::Result {
            battle: battle_buf,
            reward0: root_reward0,
        });
    }
    root_reward0
}

#[inline]
pub(crate) fn default_leaf_cached(
    cfg: &RmConfig,
    sim: &mut Battle,
    dex: &Dex,
    turn_cap: u16,
    rng: &mut SplitMix64,
    rollout: bool,
    cache: Option<&nc2000_engine::battle::BattleSearchCache>,
) -> f64 {
    if cfg.settlement.uses_cf_value_puct()
        && !matches!(
            sim.request_state,
            nc2000_engine::state::RequestState::TeamPreview
        )
    {
        let (table, mut cb) =
            nc2000_engine::compact::CompactBattle::from_battle_with_roster_cache(
                sim,
                dex,
                cache.map(|c| &c.roster_compact),
            );
        if cb.outcome != 0 {
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
            return match cb.outcome {
                1 => 1.0,
                2 => 0.0,
                _ => 0.5,
            };
        }
        if let Some(v) = crate::eval::compact_turn_limit_outcome(&cb, &table) {
            let mut info = crate::mcts::SimEndInfo::from_compact(&cb);
            if info.outcome == 0 {
                info.outcome = crate::mcts::value_to_outcome_code(v);
            }
            crate::mcts::set_last_sim_end(info);
            return v;
        }
        let alive_sum =
            cb.sides[0].alive_mask.count_ones() + cb.sides[1].alive_mask.count_ones();
        if alive_sum > 3 {
            let tc = crate::tempo::TempoMatchCache::build(&cb, &table);
            let v =
                crate::compact_az::evaluate_cf_value_resolving_switches(&mut cb, &table, Some(&tc), 1.0);
            crate::mcts::set_last_sim_end(crate::mcts::SimEndInfo::from_compact(&cb));
            return v;
        }
    }
    if rollout {
        crate::mcts::playout_value_cached(
            sim,
            dex,
            &cfg.playout,
            turn_cap,
            rng,
            cfg.rollout_rules(),
            cache.map(|c| &c.roster_compact),
        )
    } else {
        leaf_eval_cached(cfg, sim, dex, cache)
    }
}

// ---------------------------------------------------- stepped search (M9)

/// Persistent, incrementally steppable state-keyed UCB search over ONE
/// decision point — the `skuct` flagship in the form the wasm bridge's
/// ponder loop needs: create it at the current battle state, pump
/// `step(n)` in small slices (returning to the JS event loop between
/// slices), read `best()` / visit stats whenever the move is actually
/// wanted. `cfg.iterations` is ignored — the caller owns the budget.
///
/// `RmAgent` drives this same struct internally (tree phase = `step_one`,
/// probe phase = `step_forced`), so the stepped form can never drift from
/// the gate-measured agents.
struct CompactSkuct {
    match_table: nc2000_engine::compact::MatchTable,
    tempo_cache: Option<crate::tempo::TempoMatchCache>,
    root_cb: nc2000_engine::compact::CompactBattle,
    nodes: Vec<CompactNode>,
    table: CompactTt,
}

struct CompactPreviewSkuct {
    roster: nc2000_engine::compact::CompactPreviewRoster,
    nodes: Vec<CompactNode>,
    table: CompactTt,
}

enum SkuctCompact {
    Battle(CompactSkuct),
    Preview(CompactPreviewSkuct),
}

pub struct SkuctSearch {
    cfg: RmConfig,
    rng: SplitMix64,
    root: Battle,
    cache: nc2000_engine::battle::BattleSearchCache,
    scratch: Option<Box<Battle>>,
    turn_cap: u16,
    nodes: Vec<Node>,
    table: FxHashMap<u64, usize>,
    compact: Option<Box<SkuctCompact>>,
    done: u32,
    depth_sum: u64,
    /// Final-choice exclusions from `dominated_reason`. Only `best()` uses
    /// this mask; RmAgent's sampled policy reads unfiltered root statistics.
    root_dominated: [Vec<bool>; 2],
    endgame: [EndgameRootStats; 2],
    joint_n: Vec<u32>,
    joint_w0: Vec<f64>,
}


impl SkuctSearch {
    pub fn new(battle: &Battle, dex: &Dex, cfg: RmConfig, seed: u64) -> SkuctSearch {
        Self::with_rng(battle, dex, cfg, SplitMix64::new(seed))
    }

    fn with_rng(battle: &Battle, dex: &Dex, mut cfg: RmConfig, rng: SplitMix64) -> SkuctSearch {
        if matches!(
            battle.request_state,
            nc2000_engine::state::RequestState::TeamPreview
        ) && matches!(
            cfg.settlement,
            crate::accounting::LeafSettlementMode::BlindSpotLeaf
                | crate::accounting::LeafSettlementMode::CfValuePuct
        ) {
            cfg.settlement = crate::accounting::LeafSettlementMode::LegacyRollout;
        }
        let mut root = battle.clone();
        root.set_log_enabled(false);
        let cache = build_search_cache(&cfg, dex, &root);
        let raw_cap = root.turn.saturating_add(cfg.horizon);
        let turn_cap = root
            .ruleset
            .turn_limit()
            .map_or(raw_cap, |lim| raw_cap.min(lim));
        let nodes = vec![Node::at(&mut root, dex)];
        let mut table = FxHashMap::default();
        table.insert(key_of_cached(&cfg, dex, &mut root, Some(&cache)), 0usize);
        let compact = if nc2000_engine::compact::is_compact_tree_supported(&root, dex) {
            let (match_table, root_cb) =
                nc2000_engine::compact::CompactBattle::from_battle_with_roster_cache(
                    &root,
                    dex,
                    Some(&cache.roster_compact),
                );
            let root_node = CompactNode::at(&root_cb, &match_table);
            if root_node.matches_battle_acts(
                &root_cb,
                &match_table,
                dex,
                &nodes[0].acts,
                [&root.sides[0].party, &root.sides[1].party],
            ) {
                let mut c_table = CompactTt::new();
                let omit_qc = !root_cb.quick_claw_observable(&match_table);
                c_table.insert_materialized(
                    root_cb.search_key(&match_table, cfg.hp_buckets, omit_qc),
                    0usize,
                );
                let tempo_cache = cfg
                    .settlement
                    .uses_cf_value_puct()
                    .then(|| crate::tempo::TempoMatchCache::build(&root_cb, &match_table));
                Some(Box::new(SkuctCompact::Battle(CompactSkuct {
                    match_table,
                    tempo_cache,
                    root_cb,
                    nodes: vec![root_node],
                    table: c_table,
                })))
            } else {
                None
            }
        } else if nc2000_engine::compact::is_compact_preview_supported(&root, dex)
            && !nodes[0].acts[0].is_empty()
            && !nodes[0].acts[1].is_empty()
            && nodes[0].acts[0]
                .iter()
                .all(|c| matches!(c, SearchChoice::Team(_)))
            && nodes[0].acts[1]
                .iter()
                .all(|c| matches!(c, SearchChoice::Team(_)))
        {
            let roster = nc2000_engine::compact::CompactPreviewRoster::from_battle(
                &root,
                dex,
                Some(&cache.roster_compact),
            );
            Some(Box::new(SkuctCompact::Preview(CompactPreviewSkuct {
                roster,
                nodes: Vec::new(),
                table: CompactTt::new(),
            })))
        } else {
            None
        };
        let root_dominated = [0usize, 1].map(|s| {
            nodes[0].acts[s]
                .iter()
                .map(|&c| dominated_reason(&root, dex, s, c).is_some())
                .collect::<Vec<bool>>()
        });
        let endgame = [0usize, 1].map(|s| EndgameRootStats::new(&root, dex, s, &nodes[0].acts[s]));
        let cells = nodes[0].acts[0].len().max(1) * nodes[0].acts[1].len().max(1);
        SkuctSearch {
            cfg,
            rng,
            root,
            cache,
            scratch: None,
            turn_cap,
            nodes,
            table,
            compact,
            done: 0,
            depth_sum: 0,
            root_dominated,
            endgame,
            joint_n: vec![0u32; cells],
            joint_w0: vec![0.0f64; cells],
        }
    }

    #[inline]
    fn sync_compact_root_stats(&mut self) {
        if let Some(c) = self.compact.as_deref() {
            if let SkuctCompact::Battle(c) = c {
                let cn = &c.nodes[0];
                for s in 0..2usize {
                    let k = cn.len(s);
                    self.nodes[0].n[s][..k].copy_from_slice(&cn.sides[s].n[..k]);
                    for i in 0..k {
                        self.nodes[0].w[s][i] = f64::from(cn.sides[s].w[i]);
                    }
                }
            }
        }
    }

    fn record_root_endgame(&mut self, r0: f64, joint: [usize; 2]) {
        let end = crate::mcts::last_sim_end();
        let k0 = self.nodes[0].acts[0].len();
        let k1 = self.nodes[0].acts[1].len();
        if k0 > 0 && joint[0] < k0 {
            self.endgame[0].record(self.root.turn, 0, joint[0], r0, end);
        }
        if k1 > 0 && joint[1] < k1 {
            self.endgame[1].record(self.root.turn, 1, joint[1], 1.0 - r0, end);
        }
        let k1_stride = k1.max(1);
        let cell = joint[0] * k1_stride + joint[1];
        if cell < self.joint_n.len() {
            self.joint_n[cell] += 1;
            self.joint_w0[cell] += r0;
        }
    }

    fn reply_metrics(&self, side: usize, own: usize, n_i: u32, mean_i: f64) -> (f64, f64) {
        let foe = 1 - side;
        let k_foe = self.nodes[0].acts[foe].len();
        let k1_stride = self.nodes[0].acts[1].len().max(1);
        if k_foe <= 1 {
            return (0.0, mean_i);
        }
        reply_risk_and_mistake_ev(
            n_i,
            mean_i,
            (0..k_foe).map(|j| {
                let cell = if side == 0 {
                    own * k1_stride + j
                } else {
                    j * k1_stride + own
                };
                let n = self.joint_n.get(cell).copied().unwrap_or(0);
                let w0 = self.joint_w0.get(cell).copied().unwrap_or(0.0);
                let w = if side == 0 { w0 } else { n as f64 - w0 };
                (n, w)
            }),
        )
    }

    pub fn endgame_analysis(&self, side: usize) -> Option<EndgameDecisionInfo> {
        let node = &self.nodes[0];
        let sui = &self.root_dominated[side];
        let safe = (0..node.acts[side].len()).any(|a| !sui.get(a).copied().unwrap_or(false));
        let eligible = |a: usize| !safe || !sui.get(a).copied().unwrap_or(false);
        self.endgame[side].analyze(
            &node.acts[side],
            &node.n[side],
            &node.n[side],
            &node.w[side],
            eligible,
            |own, n_i, mean_i| self.reply_metrics(side, own, n_i, mean_i),
        )
    }

    /// One UCB iteration (reset root, fresh chance seed, select/expand/
    /// rollout/backprop). Returns the side-0 reward and the root joint's
    /// action indices — `RmAgent`'s late-tree stage-game seeding needs both.
    pub fn step_one(&mut self, dex: &Dex) -> (f64, [usize; 2]) {
        if let Some(c) = self.compact.as_deref_mut() {
            let mut joint = [0usize; 2];
            let mut depth = 0u32;
            let r = match c {
                SkuctCompact::Battle(c) => {
                    let mut cb = c.root_cb;
                    cb.prng_seed = self.rng.next();
                    run_compact_iteration(
                        &self.cfg,
                        &mut self.rng,
                        &mut c.nodes,
                        &mut c.table,
                        &mut cb,
                        &c.match_table,
                        c.tempo_cache.as_ref(),
                        self.turn_cap,
                        0,
                        [None, None],
                        &mut joint,
                        &mut depth,
                    )
                }
                SkuctCompact::Preview(c) => {
                    let seed = self.rng.next();
                    run_compact_preview_iteration(
                        &self.cfg,
                        &mut self.rng,
                        &mut self.nodes[0],
                        &mut c.nodes,
                        &mut c.table,
                        &c.roster,
                        seed,
                        self.turn_cap,
                        [None, None],
                        &mut joint,
                        &mut depth,
                    )
                }
            };
            self.sync_compact_root_stats();
            self.depth_sum += depth as u64;
            self.done += 1;
            self.record_root_endgame(r, joint);
            return (r, joint);
        }
        let mut sim = match self.scratch.take() {
            Some(mut sim) => {
                sim.reset_search_sim(&self.root, [true, true]);
                sim
            }
            None => Box::new(self.root.clone()),
        };
        std::mem::swap(&mut sim.listener_pool, &mut self.root.listener_pool);
        sim.reseed(self.rng.next());
        let mut joint = [0usize; 2];
        let mut depth = 0u32;
        let r = run_iteration_cached(
            &self.cfg,
            &mut self.rng,
            &mut self.nodes,
            &mut self.table,
            &mut sim,
            dex,
            self.turn_cap,
            0,
            [None, None],
            &mut joint,
            &mut depth,
            Some(&self.cache),
        );
        std::mem::swap(&mut sim.listener_pool, &mut self.root.listener_pool);
        self.scratch = Some(sim);
        self.depth_sum += depth as u64;
        self.done += 1;
        self.record_root_endgame(r, joint);
        (r, joint)
    }

    /// `step` with a caller-supplied value at every expansion and horizon
    /// cutoff in place of the rollout/eval (`value::NetSearchAgent`).
    pub fn step_with_leaf(
        &mut self,
        dex: &Dex,
        n: u32,
        leaf: &mut dyn FnMut(&mut Battle, &mut SplitMix64, bool) -> f64,
    ) -> u32 {
        for _ in 0..n {
            if self.compact.is_some() {
                let mut sim = match self.scratch.take() {
                    Some(mut sim) => {
                        sim.reset_search_sim(&self.root, [false, false]);
                        sim
                    }
                    None => Box::new(self.root.clone()),
                };
                std::mem::swap(&mut sim.listener_pool, &mut self.root.listener_pool);
                let (r, joint, depth) = {
                    let mut joint = [0usize; 2];
                    let mut depth = 0u32;
                    let r = match self.compact.as_deref_mut().unwrap() {
                        SkuctCompact::Battle(c) => {
                            let mut cb = c.root_cb;
                            cb.prng_seed = self.rng.next();
                            run_compact_iteration_with_hooks(
                                &self.cfg,
                                &mut self.rng,
                                &mut c.nodes,
                                &mut c.table,
                                &mut cb,
                                &c.match_table,
                                c.tempo_cache.as_ref(),
                                dex,
                                &mut sim,
                                self.turn_cap,
                                0,
                                [None, None],
                                &mut joint,
                                &mut depth,
                                Some(leaf),
                                None,
                                None,
                            )
                        }
                        SkuctCompact::Preview(c) => {
                            let seed = self.rng.next();
                            sim.reseed(seed);
                            run_compact_preview_iteration_with_hooks(
                                &self.cfg,
                                &mut self.rng,
                                &mut self.nodes[0],
                                0,
                                &mut c.nodes,
                                &mut c.table,
                                &c.roster,
                                seed,
                                dex,
                                &mut sim,
                                self.turn_cap,
                                [None, None],
                                &mut joint,
                                &mut depth,
                                Some(leaf),
                                None,
                                None,
                            )
                        }
                    };
                    (r, joint, depth)
                };
                std::mem::swap(&mut sim.listener_pool, &mut self.root.listener_pool);
                self.scratch = Some(sim);
                self.sync_compact_root_stats();
                self.depth_sum += depth as u64;
                self.done += 1;
                self.record_root_endgame(r, joint);
                continue;
            }
            let mut sim = match self.scratch.take() {
                Some(mut sim) => {
                    sim.reset_search_sim(&self.root, [true, true]);
                    sim
                }
                None => Box::new(self.root.clone()),
            };
            std::mem::swap(&mut sim.listener_pool, &mut self.root.listener_pool);
            sim.reseed(self.rng.next());
            let mut joint = [0usize; 2];
            let mut depth = 0u32;
            let r = run_iteration_with_leaf_cached(
                &self.cfg,
                &mut self.rng,
                &mut self.nodes,
                &mut self.table,
                &mut sim,
                dex,
                self.turn_cap,
                0,
                [None, None],
                &mut joint,
                &mut depth,
                leaf,
                None,
                Some(&self.cache),
            );
            std::mem::swap(&mut sim.listener_pool, &mut self.root.listener_pool);
            self.scratch = Some(sim);
            self.depth_sum += depth as u64;
            self.done += 1;
            self.record_root_endgame(r, joint);
        }
        self.done
    }

    /// Pump `n` iterations, return the total run so far.
    pub fn step(&mut self, dex: &Dex, n: u32) -> u32 {
        for _ in 0..n {
            self.step_one(dex);
        }
        self.done
    }

    /// Distinct states in the per-decision transposition table. With a fixed
    /// iteration budget this is the tree-shape number the node key controls:
    /// fewer nodes = more visits per node = deeper effective search.
    pub fn node_count(&self) -> usize {
        match self.compact.as_deref() {
            Some(SkuctCompact::Battle(c)) => c.nodes.len(),
            Some(SkuctCompact::Preview(c)) => self.nodes.len() + c.nodes.len(),
            None => self.nodes.len(),
        }
    }

    /// Mean number of transposition hits an iteration walks through before it
    /// has to expand. This, not `node_count` (which the one-expansion-per-
    /// iteration rule pins to the budget), is the depth the node key buys.
    pub fn mean_depth(&self) -> f64 {
        if self.done == 0 {
            0.0
        } else {
            self.depth_sum as f64 / self.done as f64
        }
    }

    pub fn iterations(&self) -> u32 {
        self.done
    }

    /// The root's legal actions for `side` (empty = side owes nothing).
    pub fn actions(&self, side: usize) -> &[SearchChoice] {
        &self.nodes[0].acts[side]
    }

    /// Per-action visit counts at the root, aligned with `actions`.
    pub fn visits(&self, side: usize) -> &[u32] {
        &self.nodes[0].n[side]
    }

    /// Per-action mean rewards (side's own perspective), 0.5 when unvisited.
    pub fn means(&self, side: usize) -> Vec<f64> {
        let node = &self.nodes[0];
        (0..node.acts[side].len())
            .map(|a| {
                if node.n[side][a] == 0 {
                    0.5
                } else {
                    node.w[side][a] / node.n[side][a] as f64
                }
            })
            .collect()
    }

    /// Current best choice: argmax visits (the `skuct` play rule). `None`
    /// when the side owes nothing at this decision point.
    pub fn best(&self, side: usize) -> Option<SearchChoice> {
        // Certain-immediate-self-loss actions (self-KO move with the last
        // mon) never win the argmax while an alternative exists. In deep-loss
        // positions every action's mean is exactly 0 and visits tie exactly —
        // without this guard the tie-break is enumeration order and can pick
        // a guaranteed instant loss (2026-07-21 last-mon-Explosion report).
        let node = &self.nodes[0];
        let sui = &self.root_dominated[side];
        if !self.is_preview() {
            let safe = (0..node.acts[side].len()).any(|a| !sui.get(a).copied().unwrap_or(false));
            let eligible = |a: usize| !safe || !sui.get(a).copied().unwrap_or(false);
            return self.endgame[side]
                .select_best(
                    &node.acts[side],
                    &node.n[side],
                    &node.n[side],
                    &node.w[side],
                    eligible,
                    |own, n_i, mean_i| self.reply_metrics(side, own, n_i, mean_i),
                )
                .map(|a| node.acts[side][a]);
        }
        let n = &node.n[side];
        let w = &node.w[side];
        (0..node.acts[side].len())
            .filter(|&a| !sui.get(a).copied().unwrap_or(false))
            .max_by(|&a, &b| cmp_visits_then_mean(n, n, w, a, b))
            .or_else(|| (0..node.acts[side].len()).max_by(|&a, &b| cmp_visits_then_mean(n, n, w, a, b)))
            .map(|a| node.acts[side][a])
    }

    /// Whether the root decision is a team preview.
    pub fn is_preview(&self) -> bool {
        self.nodes[0].preview
    }
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use nc2000_engine::battle::PokemonSet;

    #[test]
    fn deep_child_value_reaches_root_across_inline_capacity() {
        use nc2000_engine::smallvec::smallvec;
        for depth in [2, 16, 17, 33] {
            let mut nodes: Vec<_> = (0..depth).map(|_| Node {
                acts: std::array::from_fn(|_| smallvec![SearchChoice::Switch(2), SearchChoice::Switch(3)]),
                n: [smallvec![1, 0], smallvec![1, 0]],
                w: [smallvec![0.0, 0.0], smallvec![0.0, 0.0]],
                preview: false,
            }).collect();
            let child = depth - 1;
            nodes[child].n = [smallvec![10, 0], smallvec![10, 0]];
            nodes[child].w = [smallvec![9.0, 0.0], smallvec![0.0, 0.0]];
            let path: Vec<_> = (0..depth).map(|i| (i, [Some(0), Some(0)])).collect();
            let leaf = 0.25;
            let root = back_up_path(&mut nodes, &path, 0, leaf);
            let expected = nodes[child].backed_up_value(leaf);
            assert!(expected > leaf);
            assert_eq!(root, expected, "depth {depth}");
            for node in &nodes[..child] {
                assert_eq!((node.w[0][0], node.w[1][0]), (expected, 1.0 - expected));
            }
        }
    }

    fn team() -> Vec<PokemonSet> {
        // from_fixture does not validate movesets — purpose-built slots
        serde_json::from_str(
            r#"[
            {"name":"Exeggutor","species":"Exeggutor","item":"","ability":"No Ability",
             "moves":["Sleep Powder","Reflect","Rest","Spikes"],
             "nature":"Serious","evs":{"hp":255,"atk":255,"def":255,"spa":255,"spd":255,"spe":255},"gender":"M","level":50},
            {"name":"Snorlax","species":"Snorlax","item":"","ability":"No Ability",
             "moves":["Body Slam","Substitute","Confuse Ray","Explosion"],
             "nature":"Serious","evs":{"hp":255,"atk":255,"def":255,"spa":255,"spd":255,"spe":255},"gender":"M","level":50},
            {"name":"Cloyster","species":"Cloyster","item":"","ability":"No Ability",
             "moves":["Surf","Ice Beam","Screech","Toxic"],
             "nature":"Serious","evs":{"hp":255,"atk":255,"def":255,"spa":255,"spd":255,"spe":255},"gender":"M","level":50}
        ]"#,
        )
        .unwrap()
    }

    fn setup() -> (Dex, Battle) {
        let dex = conformance::load_dex();
        let t = team();
        let mut b = Battle::from_fixture(&dex, "7,8,9,10", &t, &t).unwrap();
        b.set_log_enabled(false);
        b.choose(&dex, 0, "team 1, 2, 3").unwrap();
        b.choose(&dex, 1, "team 2, 1, 3").unwrap();
        (dex, b)
    }

    #[test]
    fn canonical_claw_key_preserves_observable_rolls_and_restores_state() {
        let (dex, root) = setup();
        let mut states = vec![(root.clone(), false)];
        for slot in [0, 1] {
            let mut holder = root.clone();
            holder.sides[0].roster[slot].item = dex.known_items.quickclaw;
            states.push((holder, true));
        }
        let mut unselected = root.clone();
        let mut holder = unselected.sides[0].roster[0].clone();
        holder.item = dex.known_items.quickclaw;
        unselected.sides[0].roster.push(holder);
        states.push((unselected.clone(), false));
        unselected.request_state = nc2000_engine::state::RequestState::TeamPreview;
        states.push((unselected, true));
        let mut fainted = states[2].0.clone();
        fainted.sides[0].roster[1].hp = 0;
        fainted.sides[0].roster[1].fainted = true;
        fainted.sides[0].pokemon_left -= 1;
        states.push((fainted.clone(), false));
        fainted.mid_turn = true;
        states.push((fainted, true));
        for (state, observable) in states {
            assert_eq!(state.quick_claw_roll_observable(&dex), observable);
            for hp_buckets in [0, 16] {
                let candidate = RmConfig {
                    hp_buckets,
                    ..Default::default()
                };
                let cache = build_search_cache(&candidate, &dex, &state);
                let mut a = state.clone();
                a.set_quick_claw_roll(false);
                let mut b = state.clone();
                b.set_quick_claw_roll(true);
                let before = [a.state_key128(), b.state_key128()];
                assert_eq!(
                    key_of(&candidate, &dex, &mut a) != key_of(&candidate, &dex, &mut b),
                    observable
                );
                assert_eq!(
                    key_of_cached(&candidate, &dex, &mut a, Some(&cache)),
                    key_of(&candidate, &dex, &mut a)
                );
                assert_eq!(
                    key_of_cached(&candidate, &dex, &mut b, Some(&cache)),
                    key_of(&candidate, &dex, &mut b)
                );
                assert_eq!(before, [a.state_key128(), b.state_key128()]);
            }
        }
    }

    #[test]
    fn canonical_claw_strips_stale_previous_turn_65535_speed_at_idle_continuation() {
        let (dex, mut b0) = setup();
        b0.sides[0].roster[0].item = dex.known_items.quickclaw;
        b0.sides[1].roster[0].hp = b0.sides[1].roster[0].maxhp;
        let mut b1 = b0.clone();
        // Simulate two trajectories reaching the exact same Turn 2 idle board
        // (`quick_claw_roll == false`), differing only in whether Turn 1 had
        // `quick_claw_roll == true` during Turn 1 Residual (`speed == 65535`).
        b0.set_quick_claw_roll(false);
        b0.choose(&dex, 0, "move reflect").unwrap();
        b0.choose(&dex, 1, "move confuseray").unwrap();
        b1.set_quick_claw_roll(true);
        b1.choose(&dex, 0, "move reflect").unwrap();
        b1.choose(&dex, 1, "move confuseray").unwrap();
        b0.set_quick_claw_roll(false);
        b1.set_quick_claw_roll(false);
        assert!(b0.is_idle_move_request() && b1.is_idle_move_request());
        assert_ne!(
            b0.sides[0].roster[0].speed,
            nc2000_engine::state::QUICK_CLAW_ACTION_SPEED
        );
        assert_eq!(
            b1.sides[0].roster[0].speed,
            nc2000_engine::state::QUICK_CLAW_ACTION_SPEED
        );
        let cfg = RmConfig::default();
        let cache = build_search_cache(&cfg, &dex, &b0);
        // Before stripping stale speed, raw hashes differ; after `run_iteration`'s
        // idle canonicalization, they merge and still produce identical transitions.
        let id = b1.active_id(0).unwrap();
        b1.update_speed(&dex, id);
        assert_eq!(
            key_of_cached(&cfg, &dex, &mut b0, Some(&cache)),
            key_of_cached(&cfg, &dex, &mut b1, Some(&cache))
        );
    }

    #[test]
    fn compact_skuct_activates_on_supported_ps_and_castle_and_falls_back_on_unsupported() {
        let (dex, b_ps) = setup();
        let cfg = RmConfig {
            iterations: 64,
            ..Default::default()
        };
        let mut s_ps_a = SkuctSearch::new(&b_ps, &dex, cfg.clone(), 99);
        let mut s_ps_b = SkuctSearch::new(&b_ps, &dex, cfg.clone(), 99);
        assert!(s_ps_a.compact.is_some(), "supported PS position must use CompactSkuct");
        s_ps_a.step(&dex, 64);
        s_ps_b.step(&dex, 64);
        assert_eq!(s_ps_a.visits(0), s_ps_b.visits(0));
        assert_eq!(s_ps_a.means(0), s_ps_b.means(0));
        assert!(s_ps_a.node_count() > 1);

        // Castle ruleset supported position also activates CompactSkuct
        let mut b_castle = b_ps.clone();
        b_castle.ruleset = nc2000_engine::rules::Ruleset::castle_tournament();
        let mut s_castle = SkuctSearch::new(&b_castle, &dex, cfg.clone(), 99);
        assert!(s_castle.compact.is_some(), "supported Castle position must use CompactSkuct");
        s_castle.step(&dex, 64);
        assert!(s_castle.node_count() > 1);

        // Unsupported move (Solar Beam) transparently falls back to Battle tree
        let mut b_unsup = b_ps.clone();
        let sb_id = dex.moves.id("solarbeam").unwrap();
        b_unsup.sides[0].roster[0].move_slots[0].id = sb_id;
        b_unsup.sides[0].roster[0].base_move_slots[0].id = sb_id;
        let mut s_unsup = SkuctSearch::new(&b_unsup, &dex, cfg.clone(), 99);
        assert!(s_unsup.compact.is_none(), "Solar Beam must fall back to Battle tree");
        s_unsup.step(&dex, 32);
        assert_eq!(s_unsup.visits(0).iter().sum::<u32>(), 32);
    }

    #[test]
    fn compact_preview_skuct_activates_ps_and_castle_and_supports_hooks_and_fallback() {
        let dex = conformance::load_dex();
        let pool = crate::preview::load_meta_pool(std::path::Path::new(
            "../../data/meta-pool-v0/meta-pool.json",
        ));
        let t0 = &pool.teams[0].sets;
        let t1 = &pool.teams[1].sets;
        let b_ps = Battle::from_fixture(&dex, "10,20,30,40", t0, t1).unwrap();
        assert_eq!(b_ps.request_state, nc2000_engine::state::RequestState::TeamPreview);

        let cfg = RmConfig {
            iterations: 200,
            ..Default::default()
        };
        let mut s_a = SkuctSearch::new(&b_ps, &dex, cfg.clone(), 123);
        let mut s_b = SkuctSearch::new(&b_ps, &dex, cfg.clone(), 123);
        assert!(matches!(s_a.compact.as_deref(), Some(SkuctCompact::Preview(_))));
        s_a.step(&dex, 200);
        s_b.step(&dex, 200);
        assert_eq!(s_a.visits(0), s_b.visits(0));
        assert_eq!(s_a.means(0), s_b.means(0));
        assert_eq!(s_a.node_count(), s_b.node_count());
        assert!(s_a.node_count() > 1);
        assert_eq!(s_a.visits(0).iter().sum::<u32>(), 200);

        // `step_with_leaf` works cleanly on CompactPreviewSkuct and passes valid Turn-1+ Battle
        let mut s_leaf = SkuctSearch::new(&b_ps, &dex, cfg.clone(), 123);
        let mut leaf_calls = 0usize;
        s_leaf.step_with_leaf(&dex, 40, &mut |sim, _, _| {
            assert!(sim.turn >= 1);
            assert_eq!(sim.sides[0].party.len(), 3);
            assert_eq!(sim.sides[1].party.len(), 3);
            leaf_calls += 1;
            0.5
        });
        assert_eq!(leaf_calls, 40);
        assert_eq!(s_leaf.visits(0).iter().sum::<u32>(), 40);

        // Castle ruleset TeamPreview also activates CompactPreviewSkuct
        let b_castle = Battle::from_fixture_with_ruleset(
            &dex,
            "10,20,30,40",
            t0,
            t1,
            nc2000_engine::rules::Ruleset::castle_tournament(),
        )
        .unwrap();
        let mut s_castle = SkuctSearch::new(&b_castle, &dex, cfg.clone(), 123);
        assert!(matches!(s_castle.compact.as_deref(), Some(SkuctCompact::Preview(_))));
        s_castle.step(&dex, 120);
        assert!(s_castle.node_count() > 1);

        // Berserk Gene activates CompactPreviewSkuct natively
        let mut t0_bg = t0.clone();
        t0_bg[0].item = "Berserk Gene".to_string();
        let b_bg = Battle::from_fixture(&dex, "10,20,30,40", &t0_bg, t1).unwrap();
        let mut s_bg = SkuctSearch::new(&b_bg, &dex, cfg.clone(), 123);
        assert!(matches!(s_bg.compact.as_deref(), Some(SkuctCompact::Preview(_))));
        s_bg.step(&dex, 32);
        assert_eq!(s_bg.visits(0).iter().sum::<u32>(), 32);

        // Unsupported move (Solar Beam) falls back to Battle tree transparently
        let mut t0_sb = t0.clone();
        t0_sb[0].moves[0] = "Solar Beam".to_string();
        let b_sb = Battle::from_fixture(&dex, "10,20,30,40", &t0_sb, t1).unwrap();
        let mut s_sb = SkuctSearch::new(&b_sb, &dex, cfg, 123);
        assert!(s_sb.compact.is_none());
        s_sb.step(&dex, 32);
        assert_eq!(s_sb.visits(0).iter().sum::<u32>(), 32);
    }

}
