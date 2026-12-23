//! Exact probability-first chance branching & Gen 2 `39`-roll compression (`K2`)
//! built directly on top of `gen2-castle-engine::step()` via an external typed `BattleRng`.
//!
//! Zero heap allocations per branch/script (`Copy` `PendingRange` collapsing all 38
//! sibling damage rolls into a single heap entry + stack `TraceRng`), lazy `BinaryHeap`
//! allocation (zero heap allocation on deterministic cells), and adaptive `O(1)` outcome
//! deduplication for wide `Exact39 × Exact39` chance cells.

use std::cell::Cell as StdCell;
use std::cmp::Ordering;
use std::collections::binary_heap::PeekMut;
use std::collections::BinaryHeap;

use gen2_castle_engine::dex_data::{
    ItemKind, MoveEffect, ITEM_TABLE, MF_MULTIHIT_2, MF_MULTIHIT_2_5, MF_RECOIL_QTR, MOVE_NONE,
    MOVE_STRUGGLE, MOVE_TABLE,
};
use gen2_castle_engine::state::{Phase, Winner};
use gen2_castle_engine::{step, step_noop, Action, BattleRng, BattleState, BattleStatic, ObsSink};

use crate::stall::canonicalize_for_graph;

/// How `BattleRng::damage_roll()` (`217..=255`, 39 values) is handled during branching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DamageRollMode {
    /// Exact all-39 discrete roll enumeration (100% sound for `BoundSolver` certification).
    Exact39,
    /// Variance-matched 2-point Gauss-Legendre (`225`, `247` — `50%/50%`, matching mean `236`
    /// and std `11.25` of `Uniform{217..=255}`) for fast approximate search.
    ThresholdGl2,
    /// Single mid-roll (`236`, exact mean of `217..=255`) — fastest for screening / interior search.
    Mid1,
}

pub const MAX_INLINE_DRAWS: usize = 64;
const MAX_PREFIX_LEN: usize = MAX_INLINE_DRAWS - 1;

/// Compact stack-stored branch point discovered during one `step_noop` trace.
#[derive(Clone, Copy, Debug)]
struct BranchEntry {
    draw_idx: u8,
    /// `0` => binary branch with single sibling `binary_alt`; `>= 2` => uniform `1..uniform_n`.
    uniform_n: u8,
    binary_alt: u8,
    est_prob: f64,
}

impl BranchEntry {
    const EMPTY: Self = Self {
        draw_idx: 0,
        uniform_n: 0,
        binary_alt: 0,
        est_prob: 0.0,
    };
}

/// Zero-allocation scripted RNG replay + branch trace recorder.
struct TraceRng<'a> {
    script: &'a [u8],
    pos: usize,
    path_prob: f64,
    mode: DamageRollMode,
    branches: [BranchEntry; MAX_INLINE_DRAWS],
    n_branches: usize,
    recorded: [u8; MAX_INLINE_DRAWS],
}

impl<'a> TraceRng<'a> {
    #[inline]
    fn new(script: &'a [u8], mode: DamageRollMode) -> Self {
        Self {
            script,
            pos: 0,
            path_prob: 1.0,
            mode,
            branches: [BranchEntry::EMPTY; MAX_INLINE_DRAWS],
            n_branches: 0,
            recorded: [0; MAX_INLINE_DRAWS],
        }
    }

    #[inline]
    fn choose_binary(&mut self, p_true: f64) -> bool {
        if p_true <= 0.0 {
            return false;
        }
        if p_true >= 1.0 {
            return true;
        }
        let p_false = 1.0 - p_true;
        let idx = self.pos;
        self.pos += 1;
        if idx < self.script.len() {
            let v = self.script[idx];
            if idx < MAX_INLINE_DRAWS {
                self.recorded[idx] = v;
            }
            if v != 0 {
                self.path_prob *= p_true;
                true
            } else {
                self.path_prob *= p_false;
                false
            }
        } else {
            let prefix_p = self.path_prob;
            // Pick higher-probability branch first (probability-first!)
            if p_true >= p_false {
                if idx < MAX_INLINE_DRAWS {
                    self.recorded[idx] = 1;
                    self.branches[self.n_branches] = BranchEntry {
                        draw_idx: idx as u8,
                        uniform_n: 0,
                        binary_alt: 0,
                        est_prob: prefix_p * p_false,
                    };
                    self.n_branches += 1;
                }
                self.path_prob *= p_true;
                true
            } else {
                if idx < MAX_INLINE_DRAWS {
                    self.recorded[idx] = 0;
                    self.branches[self.n_branches] = BranchEntry {
                        draw_idx: idx as u8,
                        uniform_n: 0,
                        binary_alt: 1,
                        est_prob: prefix_p * p_true,
                    };
                    self.n_branches += 1;
                }
                self.path_prob *= p_false;
                false
            }
        }
    }

    #[inline]
    fn choose_uniform(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        debug_assert!(n <= 255);
        let p = 1.0 / (n as f64);
        let idx = self.pos;
        self.pos += 1;
        if idx < self.script.len() {
            let v = (self.script[idx] as u32).min(n - 1);
            if idx < MAX_INLINE_DRAWS {
                self.recorded[idx] = v as u8;
            }
            self.path_prob *= p;
            v
        } else {
            let prefix_p = self.path_prob;
            if idx < MAX_INLINE_DRAWS {
                self.recorded[idx] = 0;
                self.branches[self.n_branches] = BranchEntry {
                    draw_idx: idx as u8,
                    uniform_n: n as u8,
                    binary_alt: 0,
                    est_prob: prefix_p * p,
                };
                self.n_branches += 1;
            }
            self.path_prob *= p;
            0
        }
    }
}

impl<'a> BattleRng for TraceRng<'a> {
    #[inline]
    fn random(&mut self, n: u32) -> u32 {
        self.choose_uniform(n)
    }

    #[inline]
    fn random_chance(&mut self, num: u32, den: u32) -> bool {
        if num == 0 || den == 0 {
            return false;
        }
        if num >= den {
            return true;
        }
        self.choose_binary((num as f64) / (den as f64))
    }

    #[inline]
    fn damage_roll(&mut self) -> u32 {
        match self.mode {
            DamageRollMode::Mid1 => 236,
            DamageRollMode::ThresholdGl2 => {
                // Variance-matched 2-point Gauss-Legendre on Uniform{217..=255}:
                // mean = 236, std = 11.25 -> 236 +/- 11.25 => {225, 247} (exact 50/50!).
                if self.choose_binary(0.5) { 247 } else { 225 }
            }
            DamageRollMode::Exact39 => 217 + self.choose_uniform(39),
        }
    }

    #[inline]
    fn speed_tie(&mut self) -> bool {
        self.choose_binary(0.5)
    }

    #[inline]
    fn quick_claw_pair(&mut self, p1_has_qc: bool, p2_has_qc: bool) -> [bool; 2] {
        [
            p1_has_qc && self.choose_binary(60.0 / 256.0),
            p2_has_qc && self.choose_binary(60.0 / 256.0),
        ]
    }
}

/// Compact `Copy` range of sibling scripts sharing the same prefix and exact probability.
/// Collapses all 38 sibling `Exact39` damage rolls into ONE heap entry (`38×` fewer pushes!).
#[derive(Clone, Copy, Debug)]
struct PendingRange {
    prob: f64,
    prefix_len: u8,
    val_cur: u8,
    val_end: u8,
    prefix: [u8; MAX_PREFIX_LEN],
}

impl PendingRange {
    #[inline]
    fn new(prob: f64, prefix_slice: &[u8], val_start: u8, val_end: u8) -> Self {
        let mut prefix = [0u8; MAX_PREFIX_LEN];
        let n = prefix_slice.len().min(MAX_PREFIX_LEN);
        prefix[..n].copy_from_slice(&prefix_slice[..n]);
        Self {
            prob,
            prefix_len: n as u8,
            val_cur: val_start,
            val_end,
            prefix,
        }
    }

    #[inline]
    fn copy_cur_script(&self, dst: &mut [u8; MAX_INLINE_DRAWS]) -> usize {
        let n = self.prefix_len as usize;
        dst[..n].copy_from_slice(&self.prefix[..n]);
        dst[n] = self.val_cur;
        n + 1
    }
}

impl PartialEq for PendingRange {
    fn eq(&self, other: &Self) -> bool {
        self.prob == other.prob
            && self.prefix_len == other.prefix_len
            && self.val_cur == other.val_cur
            && self.prefix[..self.prefix_len as usize] == other.prefix[..other.prefix_len as usize]
    }
}
impl Eq for PendingRange {}
impl PartialOrd for PendingRange {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PendingRange {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.prob
            .total_cmp(&other.prob)
            .then_with(|| {
                other.prefix[..other.prefix_len as usize]
                    .cmp(&self.prefix[..self.prefix_len as usize])
            })
            .then_with(|| other.val_cur.cmp(&self.val_cur))
    }
}

/// Push all sibling branches recorded by `trng` onto `heap` as compact `PendingRange` entries.
#[inline]
fn enqueue_branches(heap: &mut BinaryHeap<PendingRange>, trng: &TraceRng<'_>) {
    for b_i in 0..trng.n_branches {
        let bp = trng.branches[b_i];
        let prefix = &trng.recorded[..bp.draw_idx as usize];
        if bp.uniform_n == 0 {
            heap.push(PendingRange::new(
                bp.est_prob,
                prefix,
                bp.binary_alt,
                bp.binary_alt + 1,
            ));
        } else {
            heap.push(PendingRange::new(bp.est_prob, prefix, 1, bp.uniform_n));
        }
    }
}

/// Pop the next highest-probability script from `heap` into `dst`, advancing range entries in-place.
#[inline]
fn pop_next_script(
    heap: &mut BinaryHeap<PendingRange>,
    dst: &mut [u8; MAX_INLINE_DRAWS],
) -> Option<usize> {
    let mut top = heap.peek_mut()?;
    let len = top.copy_cur_script(dst);
    if top.val_cur + 1 < top.val_end {
        top.val_cur += 1;
    } else {
        PeekMut::pop(top);
    }
    Some(len)
}

/// Adaptive outcome deduplicator: linear scan for `<= 24` outcomes (zero overhead),
/// automatic power-of-2 open-addressed index table once `outcomes.len() > 24` (`O(1)` lookup).
#[derive(Clone, Debug, Default)]
struct OutcomeIndex {
    /// Stores `outcome_idx + 1` (`0` = empty slot); empty until `outcomes.len() > 24`.
    slots: Vec<u32>,
}

impl OutcomeIndex {
    const LINEAR_LIMIT: usize = 24;

    #[inline]
    fn insert_or_add(
        &mut self,
        outcomes: &mut Vec<(u64, f64, BattleState)>,
        key: u64,
        p: f64,
        child: BattleState,
    ) {
        if self.slots.is_empty() {
            for entry in outcomes.iter_mut() {
                if entry.0 == key && entry.2 == child {
                    entry.1 += p;
                    return;
                }
            }
            outcomes.push((key, p, child));
            if outcomes.len() > Self::LINEAR_LIMIT {
                self.rebuild(outcomes, 64);
            }
            return;
        }

        // Grow table when load factor exceeds 50%
        if (outcomes.len() + 1) * 2 > self.slots.len() {
            self.rebuild(outcomes, self.slots.len() * 2);
        }
        let mask = self.slots.len() - 1;
        let mut pos = (key as usize) & mask;
        loop {
            let slot_v = self.slots[pos];
            if slot_v == 0 {
                let idx = outcomes.len();
                outcomes.push((key, p, child));
                self.slots[pos] = (idx + 1) as u32;
                return;
            }
            let entry = &mut outcomes[(slot_v - 1) as usize];
            if entry.0 == key && entry.2 == child {
                entry.1 += p;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rebuild(&mut self, outcomes: &[(u64, f64, BattleState)], cap: usize) {
        self.slots.clear();
        self.slots.resize(cap, 0);
        let mask = cap - 1;
        for (idx, (key, _, _)) in outcomes.iter().enumerate() {
            let mut pos = (*key as usize) & mask;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.slots[pos] = (idx + 1) as u32;
        }
    }
}

/// Output of expanding one simultaneous-move cell `(state, a0, a1)`.
#[derive(Clone, Debug)]
pub struct ChanceExpansion {
    /// Deduplicated successor `(exact_prob, BattleState)` pairs sorted descending by probability.
    pub outcomes: Vec<(f64, BattleState)>,
    /// Exact unexpanded tail probability (`>= 0.0`, `sum(outcomes) + pending_mass == 1.0`).
    pub pending_mass: f64,
    /// Actual number of `step_noop` executions performed.
    pub runs: u32,
}

/// Expand `(state, a0, a1)` probability-first up to `max_runs` or `1.0 - pending_mass >= mass_target`.
///
/// Deduplicates identical resulting `BattleState`s (exact field equality via `state_key()`)
/// so identical damage-roll KOs or no-op rolls collapse automatically into one child!
pub fn expand_cell_chance(
    state: &BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    mode: DamageRollMode,
    max_runs: u32,
    mass_target: f64,
) -> ChanceExpansion {
    let mut lazy = LazyCellChance::new(mode);
    let target_pending = (1.0 - mass_target).max(0.0);
    lazy.expand_more(state, info, actions, max_runs, target_pending);
    let pending_mass = lazy.pending_mass();
    let runs = lazy.total_runs;
    let mut outcomes = lazy.outcomes;
    outcomes.sort_by(|a, b| b.1.total_cmp(&a.1));
    ChanceExpansion {
        outcomes: outcomes.into_iter().map(|(_, p, s)| (p, s)).collect(),
        pending_mass,
        runs,
    }
}

/// Incremental resumable cell chance expander for `BoundSolver`: never discards partial work!
/// Zero heap allocation on deterministic cells (`heap` & `index` stay empty unless needed).
#[derive(Clone, Debug)]
pub struct LazyCellChance {
    heap: BinaryHeap<PendingRange>,
    index: OutcomeIndex,
    started: bool,
    pub outcomes: Vec<(u64, f64, BattleState)>,
    pub resolved_mass: f64,
    pub total_runs: u32,
    pub mode: DamageRollMode,
    pub quotient_mask: u8,
}

impl LazyCellChance {
    #[inline]
    pub fn new(mode: DamageRollMode) -> Self {
        Self::with_quotient(mode, 0)
    }

    #[inline]
    pub fn with_quotient(mode: DamageRollMode, quotient_mask: u8) -> Self {
        Self {
            heap: BinaryHeap::new(),
            index: OutcomeIndex::default(),
            started: false,
            outcomes: Vec::new(),
            resolved_mass: 0.0,
            total_runs: 0,
            mode,
            quotient_mask,
        }
    }

    #[inline]
    pub fn pending_mass(&self) -> f64 {
        if self.started && self.heap.is_empty() {
            0.0
        } else {
            (1.0 - self.resolved_mass).max(0.0)
        }
    }

    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.started && self.heap.is_empty()
    }

    /// Expand up to `step_runs` more scripts (or until `pending_mass <= target_pending`).
    /// Returns number of `step_noop` executions performed.
    pub fn expand_more(
        &mut self,
        state: &BattleState,
        info: &BattleStatic,
        actions: [Action; 2],
        step_runs: u32,
        target_pending: f64,
    ) -> u32 {
        let mut did = 0u32;
        if !self.started && did < step_runs && self.pending_mass() > target_pending {
            self.started = true;
            let mut child = *state;
            let mut trng = TraceRng::new(&[], self.mode);
            step_noop(&mut child, info, actions, &mut trng);
            did += 1;
            self.total_runs += 1;

            let p = trng.path_prob;
            self.resolved_mass += p;
            let canon = canonicalize_for_graph(child, self.quotient_mask);
            let key = canon.state_key();
            self.index.insert_or_add(&mut self.outcomes, key, p, canon);
            if trng.n_branches > 0 {
                enqueue_branches(&mut self.heap, &trng);
            }
        }

        let mut script_buf = [0u8; MAX_INLINE_DRAWS];
        while did < step_runs && self.pending_mass() > target_pending {
            let Some(slen) = pop_next_script(&mut self.heap, &mut script_buf) else {
                break;
            };
            let mut child = *state;
            let mut trng = TraceRng::new(&script_buf[..slen], self.mode);
            step_noop(&mut child, info, actions, &mut trng);
            did += 1;
            self.total_runs += 1;

            let p = trng.path_prob;
            self.resolved_mass += p;
            let canon = canonicalize_for_graph(child, self.quotient_mask);
            let key = canon.state_key();
            self.index.insert_or_add(&mut self.outcomes, key, p, canon);
            if trng.n_branches > 0 {
                enqueue_branches(&mut self.heap, &trng);
            }
        }
        did
    }
}

// =========================================================================
// Exact Monotone Damage-Roll Bracketing (`1,521` rolls -> `2` corners!)
// =========================================================================

/// True iff no currently ALIVE mon on either side contains a move that reverses HP monotonicity
/// (`Reversal`, `Flail`, `PainSplit`), enabling 100%-sound HP-interval bracketing across `217..=255`.
pub fn alive_mons_support_hp_monotonicity(state: &BattleState, info: &BattleStatic) -> bool {
    for side in 0..2 {
        for slot in 0..3 {
            if !state.mons[side][slot].is_alive() {
                continue;
            }
            let sp = info.mon(side, slot);
            if sp.species == 0 {
                continue;
            }
            for m in 0..4 {
                let mv = sp.moves[m];
                if mv != MOVE_NONE
                    && matches!(
                        MOVE_TABLE[mv as usize].effect,
                        MoveEffect::ReversalFlail | MoveEffect::PainSplit
                    )
                {
                    return false;
                }
            }
        }
    }
    true
}

/// Per-cell 2-bit mask of defender sides whose `damage_roll()` can be soundly bracketed:
/// - Bit `def` (`0` or `1`) is set iff `alive_count(def) == 1` (no bench sacrifice paradox!),
///   `Phase::Normal`, zero confusion, zero active Substitutes, no alive `Reversal`/`Flail`/`PainSplit`,
///   attacker `att = def ^ 1` does not use recoil/multi-hit/variable/Thief/SleepTalk/Struggle,
///   and defender `def` does not use `Counter`/`MirrorCoat` this turn.
pub fn cell_monotone_bracket_mask(
    state: &BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
) -> u8 {
    if state.phase() != Phase::Normal
        || state.confusion_turns(0) > 0
        || state.confusion_turns(1) > 0
        || state.sub_hp[0] > 0
        || state.sub_hp[1] > 0
        || !alive_mons_support_hp_monotonicity(state, info)
    {
        return 0;
    }

    // Unconsumed healing berries break multi-turn HP monotonicity (more damage on turn t can
    // trigger +30 HP on turn t+1 and end at strictly higher HP than taking less damage on turn t).
    for side in 0..2 {
        let act = state.active_idx(side);
        if matches!(
            ITEM_TABLE[state.mon_item(info, side, act) as usize].kind,
            ItemKind::Berry | ItemKind::GoldBerry | ItemKind::BerryJuice
        ) {
            return 0;
        }
    }

    let mut mask = 0u8;
    for def in 0..2 {
        if state.alive_count(def) != 1 {
            continue;
        }
        let att = def ^ 1;
        // Defender must not use Counter / MirrorCoat this turn (same-turn damage reflection!)
        let a_def = actions[def];
        if a_def.0 < 4 {
            let dslot = state.active_idx(def);
            let dmv = info.mon(def, dslot).moves[a_def.0 as usize];
            if dmv != MOVE_NONE
                && matches!(
                    MOVE_TABLE[dmv as usize].effect,
                    MoveEffect::Counter | MoveEffect::MirrorCoat
                )
            {
                continue;
            }
        }
        // Attacker's move must have monotone single-roll damage with no recoil/multi-hit/SleepTalk
        let a_att = actions[att];
        if a_att == Action::FIGHT {
            continue;
        }
        let mut att_ok = true;
        if a_att.0 < 4 {
            let aslot = state.active_idx(att);
            let amv = info.mon(att, aslot).moves[a_att.0 as usize];
            if amv == MOVE_NONE || amv == MOVE_STRUGGLE {
                att_ok = false;
            } else {
                let md = &MOVE_TABLE[amv as usize];
                if (md.flags & (MF_RECOIL_QTR | MF_MULTIHIT_2 | MF_MULTIHIT_2_5)) != 0
                    || matches!(
                        md.effect,
                        MoveEffect::Counter
                            | MoveEffect::MirrorCoat
                            | MoveEffect::Present
                            | MoveEffect::Magnitude
                            | MoveEffect::Psywave
                            | MoveEffect::BeatUp
                            | MoveEffect::Rollout
                            | MoveEffect::Thief
                            | MoveEffect::SleepTalk
                    )
                {
                    att_ok = false;
                }
            }
        }
        if att_ok {
            mask |= 1 << def;
        }
    }
    mask
}

/// Soundness check: true iff `s_worst` and `s_best` are bit-identical on ALL non-HP fields
/// (items, sub, boosts, volatiles, PP, statuses, phase, winner == Ongoing), both actives are
/// alive, and `hp0(worst) <= hp0(best)` & `hp1(worst) >= hp1(best)`!
#[inline]
pub fn states_form_sound_hp_bracket(
    s_worst: &BattleState,
    s_best: &BattleState,
    bracket_mask: u8,
) -> bool {
    if s_worst.winner() != Winner::Ongoing || s_best.winner() != Winner::Ongoing {
        return false;
    }
    if s_worst.boosts_tc != s_best.boosts_tc
        || s_worst.active_vol != s_best.active_vol
        || s_worst.side_ctrl != s_best.side_ctrl
        || s_worst.turn_phase_win != s_best.turn_phase_win
        || s_worst.sub_hp != s_best.sub_hp
        || s_worst.items_field != s_best.items_field
    {
        return false;
    }
    let a0 = s_worst.active_idx(0);
    let a1 = s_worst.active_idx(1);
    for side in 0..2 {
        let act = if side == 0 { a0 } else { a1 };
        for slot in 0..3 {
            let mw = s_worst.mons[side][slot];
            let mb = s_best.mons[side][slot];
            if slot != act {
                if mw != mb {
                    return false;
                }
            } else {
                if mw.pp != mb.pp
                    || mw.status() != mb.status()
                    || mw.sleep_turns() != mb.sleep_turns()
                    || !mw.is_alive()
                    || !mb.is_alive()
                {
                    return false;
                }
                let hw = mw.hp();
                let hb = mb.hp();
                if (bracket_mask & (1 << side)) == 0 {
                    if hw != hb {
                        return false;
                    }
                } else if side == 0 {
                    if hw > hb {
                        return false;
                    }
                } else if hw < hb {
                    return false;
                }
            }
        }
    }
    true
}

/// Lightweight `ObsSink` tracking which side is currently executing a move (`on_move`).
struct AttackerSideObs<'a> {
    cur_attacker: &'a StdCell<u8>,
}

impl<'a> ObsSink for AttackerSideObs<'a> {
    #[inline(always)]
    fn on_move(&mut self, side: usize, _move_id: u8) {
        self.cur_attacker.set(side as u8);
    }
}

/// Scripted RNG that separates non-roll RNG from bracketed `damage_roll()` calls.
struct BracketTraceRng<'a> {
    script: &'a [u8],
    pos: usize,
    path_prob: f64,
    bracket_mask: u8,
    cur_attacker: &'a StdCell<u8>,
    /// Fixed rolls to inject for bracketed slots (`0..2`), and recorded defender sides.
    inject_rolls: [u8; 2],
    /// When `use_worst_polarity` is `Some(is_worst)`, picks `ranges[k][0]` or `ranges[k][1]`
    /// automatically based on `def_side`! Otherwise uses `inject_rolls[k]`.
    ranges: [[u8; 2]; 2],
    use_polarity: Option<bool>,
    n_rolls: usize,
    roll_def_sides: [u8; 2],
    overflowed_rolls: bool,
    branches: [BranchEntry; MAX_INLINE_DRAWS],
    n_branches: usize,
    recorded: [u8; MAX_INLINE_DRAWS],
}

impl<'a> BracketTraceRng<'a> {
    #[inline]
    fn new(
        script: &'a [u8],
        bracket_mask: u8,
        cur_attacker: &'a StdCell<u8>,
        ranges: [[u8; 2]; 2],
        use_polarity: Option<bool>,
    ) -> Self {
        Self {
            script,
            pos: 0,
            path_prob: 1.0,
            bracket_mask,
            cur_attacker,
            inject_rolls: [217, 217],
            ranges,
            use_polarity,
            n_rolls: 0,
            roll_def_sides: [0, 0],
            overflowed_rolls: false,
            branches: [BranchEntry::EMPTY; MAX_INLINE_DRAWS],
            n_branches: 0,
            recorded: [0; MAX_INLINE_DRAWS],
        }
    }

    #[inline]
    fn choose_binary(&mut self, p_true: f64) -> bool {
        if p_true <= 0.0 {
            return false;
        }
        if p_true >= 1.0 {
            return true;
        }
        let p_false = 1.0 - p_true;
        let idx = self.pos;
        self.pos += 1;
        if idx < self.script.len() {
            let v = self.script[idx];
            if idx < MAX_INLINE_DRAWS {
                self.recorded[idx] = v;
            }
            if v != 0 {
                self.path_prob *= p_true;
                true
            } else {
                self.path_prob *= p_false;
                false
            }
        } else {
            let prefix_p = self.path_prob;
            if p_true >= p_false {
                if idx < MAX_INLINE_DRAWS {
                    self.recorded[idx] = 1;
                    self.branches[self.n_branches] = BranchEntry {
                        draw_idx: idx as u8,
                        uniform_n: 0,
                        binary_alt: 0,
                        est_prob: prefix_p * p_false,
                    };
                    self.n_branches += 1;
                }
                self.path_prob *= p_true;
                true
            } else {
                if idx < MAX_INLINE_DRAWS {
                    self.recorded[idx] = 0;
                    self.branches[self.n_branches] = BranchEntry {
                        draw_idx: idx as u8,
                        uniform_n: 0,
                        binary_alt: 1,
                        est_prob: prefix_p * p_true,
                    };
                    self.n_branches += 1;
                }
                self.path_prob *= p_false;
                false
            }
        }
    }

    #[inline]
    fn choose_uniform(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let p = 1.0 / (n as f64);
        let idx = self.pos;
        self.pos += 1;
        if idx < self.script.len() {
            let v = (self.script[idx] as u32).min(n - 1);
            if idx < MAX_INLINE_DRAWS {
                self.recorded[idx] = v as u8;
            }
            self.path_prob *= p;
            v
        } else {
            let prefix_p = self.path_prob;
            if idx < MAX_INLINE_DRAWS {
                self.recorded[idx] = 0;
                self.branches[self.n_branches] = BranchEntry {
                    draw_idx: idx as u8,
                    uniform_n: n as u8,
                    binary_alt: 0,
                    est_prob: prefix_p * p,
                };
                self.n_branches += 1;
            }
            self.path_prob *= p;
            0
        }
    }
}

impl<'a> BattleRng for BracketTraceRng<'a> {
    #[inline]
    fn random(&mut self, n: u32) -> u32 {
        self.choose_uniform(n)
    }

    #[inline]
    fn random_chance(&mut self, num: u32, den: u32) -> bool {
        if num == 0 || den == 0 {
            return false;
        }
        if num >= den {
            return true;
        }
        self.choose_binary((num as f64) / (den as f64))
    }

    #[inline]
    fn damage_roll(&mut self) -> u32 {
        let att = self.cur_attacker.get();
        let def = if att < 2 { att ^ 1 } else { 2 };
        if def < 2 && (self.bracket_mask & (1 << def)) != 0 {
            if self.n_rolls < 2 {
                let k = self.n_rolls;
                self.n_rolls += 1;
                self.roll_def_sides[k] = def;
                let r = if let Some(is_worst) = self.use_polarity {
                    // For P1-worst: def==1 (P2 hit) -> min roll `ranges[k][0]`;
                    //               def==0 (P1 hit) -> max roll `ranges[k][1]`.
                    let want_hi = (def == 0) == is_worst;
                    self.ranges[k][usize::from(want_hi)]
                } else {
                    self.inject_rolls[k]
                };
                return r as u32;
            }
            self.overflowed_rolls = true;
        }
        217 + self.choose_uniform(39)
    }

    #[inline]
    fn speed_tie(&mut self) -> bool {
        self.choose_binary(0.5)
    }

    #[inline]
    fn quick_claw_pair(&mut self, p1_has_qc: bool, p2_has_qc: bool) -> [bool; 2] {
        [
            p1_has_qc && self.choose_binary(60.0 / 256.0),
            p2_has_qc && self.choose_binary(60.0 / 256.0),
        ]
    }
}

/// Output of evaluating one non-roll script + roll sub-box `[ranges[0], ranges[1]]`:
/// either collapsed to a single exact state, a sound 2-corner HP bracket, or needs splitting.
#[derive(Clone, Copy, Debug)]
pub enum BracketEval {
    /// All rolls in this box yielded the exact same canonical state.
    Single { prob: f64, state: BattleState, key: u64 },
    /// Sound 2-corner monotone bracket (`V(s_worst) <= V(s_r) <= V(s_best)` for all rolls in box).
    SoundBracket {
        prob: f64,
        s_worst: BattleState,
        key_worst: u64,
        s_best: BattleState,
        key_best: u64,
        n_rolls: u8,
        ranges: [[u8; 2]; 2],
        script_len: u8,
        script: [u8; MAX_INLINE_DRAWS],
    },
    /// Same non-roll trace, discrete state threshold (e.g. healing berry) crossed inside box: bisect!
    NeedsSplit {
        prob: f64,
        n_rolls: u8,
        ranges: [[u8; 2]; 2],
        script_len: u8,
        script: [u8; MAX_INLINE_DRAWS],
    },
    /// Non-roll RNG trace diverged between extreme rolls (e.g., straddles KO / Focus Band):
    /// caller MUST fall back this cell to exact unbracketed `LazyCellChance` for 100% soundness!
    FallbackExact,
}

/// Evaluate one non-roll `script` over roll box `ranges` (with box probability multiplier `box_mult`),
/// optionally enqueueing sibling non-roll branches into `heap` (only on initial discovery!).
/// Returns `(BracketEval, work_runs)`.
#[allow(clippy::too_many_arguments)]
fn eval_bracket_box(
    state: &BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    script: &[u8],
    ranges: [[u8; 2]; 2],
    box_mult: f64,
    bracket_mask: u8,
    quotient_mask: u8,
    enqueue_to: Option<&mut BinaryHeap<PendingRange>>,
) -> (BracketEval, u32) {
    let cur_att = StdCell::new(2u8);
    let mut s_worst = *state;
    let mut rng_w = BracketTraceRng::new(script, bracket_mask, &cur_att, ranges, Some(true));
    let mut obs_w = AttackerSideObs { cur_attacker: &cur_att };
    step(&mut s_worst, info, actions, &mut rng_w, &mut obs_w);
    let mut work = 1u32;

    if let Some(heap) = enqueue_to {
        if rng_w.n_branches > 0 {
            enqueue_branches_from_slice(heap, &rng_w.branches[..rng_w.n_branches], &rng_w.recorded);
        }
    }

    let prob = rng_w.path_prob * box_mult;
    let canon_w = canonicalize_for_graph(s_worst, quotient_mask);
    let key_w = canon_w.state_key();

    // If 0 bracketed rolls were hit (or all hit roll ranges are already singletons), we're exact!
    let n_rolls = rng_w.n_rolls;
    let is_singleton = n_rolls == 0
        || (0..n_rolls).all(|k| ranges[k][0] == ranges[k][1]);
    if is_singleton && !rng_w.overflowed_rolls {
        return (
            BracketEval::Single {
                prob,
                state: canon_w,
                key: key_w,
            },
            work,
        );
    }

    // Save the full recorded non-roll script from the worst-corner trace so best-corner replays
    // the EXACT same non-roll choices!
    let full_len = rng_w.pos.min(MAX_INLINE_DRAWS);
    let full_script = rng_w.recorded;

    // Run best-corner with the EXACT same full non-roll script
    cur_att.set(2);
    let mut s_best = *state;
    let mut rng_b =
        BracketTraceRng::new(&full_script[..full_len], bracket_mask, &cur_att, ranges, Some(false));
    let mut obs_b = AttackerSideObs { cur_attacker: &cur_att };
    step(&mut s_best, info, actions, &mut rng_b, &mut obs_b);
    work += 1;

    let canon_b = canonicalize_for_graph(s_best, quotient_mask);
    let key_b = canon_b.state_key();

    // Verify identical non-roll trace (no divergent KO/FocusBand/Endure/accuracy path!)
    let same_trace = !rng_w.overflowed_rolls
        && !rng_b.overflowed_rolls
        && rng_w.pos == rng_b.pos
        && rng_w.n_rolls == rng_b.n_rolls
        && (rng_w.path_prob - rng_b.path_prob).abs() <= 1e-15
        && (0..n_rolls).all(|k| rng_w.roll_def_sides[k] == rng_b.roll_def_sides[k]);

    if !same_trace {
        return (BracketEval::FallbackExact, work);
    }

    if key_w == key_b && canon_w == canon_b {
        return (
            BracketEval::Single {
                prob,
                state: canon_w,
                key: key_w,
            },
            work,
        );
    }

    if states_form_sound_hp_bracket(&canon_w, &canon_b, bracket_mask) {
        return (
            BracketEval::SoundBracket {
                prob,
                s_worst: canon_w,
                key_worst: key_w,
                s_best: canon_b,
                key_best: key_b,
                n_rolls: n_rolls as u8,
                ranges,
                script_len: full_len as u8,
                script: full_script,
            },
            work,
        );
    }

    // Same non-roll trace, discrete state threshold (e.g. berry) crossed -> bisect safely!
    (
        BracketEval::NeedsSplit {
            prob,
            n_rolls: n_rolls.max(1) as u8,
            ranges,
            script_len: full_len as u8,
            script: full_script,
        },
        work,
    )
}

#[inline]
fn enqueue_branches_from_slice(
    heap: &mut BinaryHeap<PendingRange>,
    branches: &[BranchEntry],
    recorded: &[u8; MAX_INLINE_DRAWS],
) {
    for &bp in branches {
        let prefix = &recorded[..bp.draw_idx as usize];
        if bp.uniform_n == 0 {
            heap.push(PendingRange::new(
                bp.est_prob,
                prefix,
                bp.binary_alt,
                bp.binary_alt + 1,
            ));
        } else {
            heap.push(PendingRange::new(bp.est_prob, prefix, 1, bp.uniform_n));
        }
    }
}

/// Resumable non-roll chance driver used when `bracket_mask != 0` in `Exact39` mode.
#[derive(Clone, Debug)]
pub struct LazyBracketChance {
    heap: BinaryHeap<PendingRange>,
    started: bool,
    pub resolved_mass: f64,
    pub total_runs: u32,
    pub bracket_mask: u8,
    pub quotient_mask: u8,
}

impl LazyBracketChance {
    #[inline]
    pub fn new(bracket_mask: u8, quotient_mask: u8) -> Self {
        Self {
            heap: BinaryHeap::new(),
            started: false,
            resolved_mass: 0.0,
            total_runs: 0,
            bracket_mask,
            quotient_mask,
        }
    }

    #[inline]
    pub fn pending_mass(&self) -> f64 {
        if self.started && self.heap.is_empty() {
            0.0
        } else {
            (1.0 - self.resolved_mass).max(0.0)
        }
    }

    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.started && self.heap.is_empty()
    }

    /// Expand up to `step_runs` engine steps of non-roll scripts, pushing exact/bracketed outputs
    /// into `out`. Returns `(work_runs, needs_fallback_exact)`: if `needs_fallback_exact` is true,
    /// a roll box straddled a non-roll trace divergence (e.g. KO / Focus Band) and the caller MUST
    /// replace this cell with exact unbracketed `LazyCellChance`.
    pub fn expand_more(
        &mut self,
        state: &BattleState,
        info: &BattleStatic,
        actions: [Action; 2],
        step_runs: u32,
        out: &mut Vec<BracketEval>,
    ) -> (u32, bool) {
        let mut did = 0u32;
        let mut script_buf = [0u8; MAX_INLINE_DRAWS];
        let full_ranges = [[217u8, 255u8], [217u8, 255u8]];

        while did + 2 <= step_runs && self.pending_mass() > 1e-12 {
            let slen = if !self.started {
                self.started = true;
                0
            } else if let Some(l) = pop_next_script(&mut self.heap, &mut script_buf) {
                l
            } else {
                break;
            };

            let (ev, w) = eval_bracket_box(
                state,
                info,
                actions,
                &script_buf[..slen],
                full_ranges,
                1.0,
                self.bracket_mask,
                self.quotient_mask,
                Some(&mut self.heap),
            );
            did += w;
            self.total_runs += w;

            match ev {
                BracketEval::FallbackExact => return (did, true),
                BracketEval::Single { prob, .. } | BracketEval::SoundBracket { prob, .. } => {
                    self.resolved_mass += prob;
                    out.push(ev);
                }
                BracketEval::NeedsSplit {
                    prob,
                    n_rolls,
                    ranges,
                    script_len,
                    script,
                } => {
                    self.resolved_mass += prob;
                    let (sw, fb) = self.split_until_sound(
                        state,
                        info,
                        actions,
                        &script[..script_len as usize],
                        n_rolls,
                        ranges,
                        prob,
                        out,
                    );
                    did += sw;
                    if fb {
                        return (did, true);
                    }
                }
            }
        }
        (did, false)
    }

    /// Bisect a `NeedsSplit` box (same non-roll trace, e.g. healing berry threshold) until every
    /// sub-box is either a `Single` or a `SoundBracket`. Returns `(work_runs, needs_fallback_exact)`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_until_sound(
        &mut self,
        state: &BattleState,
        info: &BattleStatic,
        actions: [Action; 2],
        script: &[u8],
        n_rolls: u8,
        ranges: [[u8; 2]; 2],
        box_prob: f64,
        out: &mut Vec<BracketEval>,
    ) -> (u32, bool) {
        let mut stack: Vec<([[u8; 2]; 2], f64)> = Vec::with_capacity(16);
        let (h1, f1, h2, f2) = bisect_ranges(ranges, n_rolls);
        stack.push((h2, box_prob * f2));
        stack.push((h1, box_prob * f1));
        let mut work = 0u32;

        while let Some((sub_r, sub_p)) = stack.pop() {
            let (ev, w) = eval_bracket_box(
                state,
                info,
                actions,
                script,
                sub_r,
                1.0,
                self.bracket_mask,
                self.quotient_mask,
                None,
            );
            work += w;
            self.total_runs += w;

            match ev {
                BracketEval::FallbackExact => return (work, true),
                BracketEval::Single { state: st, key, .. } => {
                    out.push(BracketEval::Single {
                        prob: sub_p,
                        state: st,
                        key,
                    });
                }
                BracketEval::SoundBracket {
                    s_worst,
                    key_worst,
                    s_best,
                    key_best,
                    n_rolls: nr,
                    ranges: rg,
                    script_len,
                    script: sc,
                    ..
                } => {
                    out.push(BracketEval::SoundBracket {
                        prob: sub_p,
                        s_worst,
                        key_worst,
                        s_best,
                        key_best,
                        n_rolls: nr,
                        ranges: rg,
                        script_len,
                        script: sc,
                    });
                }
                BracketEval::NeedsSplit {
                    n_rolls: nr,
                    ranges: rg,
                    ..
                } => {
                    let can_split = (0..(nr as usize)).any(|k| rg[k][1] > rg[k][0]);
                    if can_split {
                        let (a, fa, b, fb) = bisect_ranges(rg, nr);
                        stack.push((b, sub_p * fb));
                        stack.push((a, sub_p * fa));
                    } else {
                        return (work, true);
                    }
                }
            }
        }
        (work, false)
    }
}

/// Bisect the widest roll dimension in `ranges[0..n_rolls]` into two exact disjoint halves.
#[inline]
pub fn bisect_ranges(ranges: [[u8; 2]; 2], n_rolls: u8) -> ([[u8; 2]; 2], f64, [[u8; 2]; 2], f64) {
    let dim = if n_rolls >= 2 && (ranges[1][1] - ranges[1][0]) > (ranges[0][1] - ranges[0][0]) {
        1
    } else {
        0
    };
    let lo = ranges[dim][0];
    let hi = ranges[dim][1];
    let mid = lo + (hi - lo) / 2;
    let total = (hi - lo + 1) as f64;
    let f1 = (mid - lo + 1) as f64 / total;
    let f2 = (hi - mid) as f64 / total;
    let mut r1 = ranges;
    let mut r2 = ranges;
    r1[dim] = [lo, mid];
    r2[dim] = [mid + 1, hi];
    (r1, f1, r2, f2)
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
            if it.is_empty() { ITEM_NONE } else { item_from_name(it).unwrap() },
            1,
            TYPE_DARK,
            70,
            255,
        )
    }

    #[test]
    fn exact39_probability_sums_to_one_and_collapses_ko() {
        let zap = mk("Zapdos", 55, 215, [150, 145, 190, 150, 165], &["Thunderbolt", "Thunder"], "Leftovers");
        let clo = mk("Cloyster", 50, 156, [146, 231, 136, 96, 121], &["Surf", "Explosion"], "Leftovers");
        let info = BattleStatic::new(
            [zap, MonStatic::default(), MonStatic::default()],
            [clo, MonStatic::default(), MonStatic::default()],
        );
        let mut rng = Gen5Rng::new(1);
        let st = init_battle(&info, &mut rng);

        // Zapdos Thunderbolt OHKOs Cloyster on all 39 rolls (both crit & non-crit) -> 1 terminal state!
        let exp = expand_cell_chance(
            &st,
            &info,
            [Action::move_slot(0), Action::move_slot(0)],
            DamageRollMode::Exact39,
            200,
            1.0,
        );
        let tot: f64 = exp.outcomes.iter().map(|(p, _)| *p).sum::<f64>() + exp.pending_mass;
        assert!((tot - 1.0).abs() < 1e-12, "mass={tot}");
        assert!(exp.pending_mass < 1e-12);
        assert_eq!(exp.outcomes.len(), 1, "all 39 rolls + crit should collapse into 1 KO state");

        // Thunder (70% acc, 30% para, 17/256 crit, 39 rolls) -> exact probability conservation!
        let mut st2 = st;
        st2.mons[1][0].set_hp(156);
        let exp2 = expand_cell_chance(
            &st2,
            &info,
            [Action::move_slot(1), Action::move_slot(0)],
            DamageRollMode::Exact39,
            10_000,
            1.0,
        );
        let tot2: f64 = exp2.outcomes.iter().map(|(p, _)| *p).sum::<f64>() + exp2.pending_mass;
        assert!((tot2 - 1.0).abs() < 1e-11, "mass={tot2}");
        assert!(exp2.pending_mass < 1e-11);
    }
}
