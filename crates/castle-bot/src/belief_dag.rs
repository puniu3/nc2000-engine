//! Castle simultaneous-move search. The root shares one strategy across particles.
//! Up to `d_fold`, children with the same public history share a strategy too.
//! Beyond that depth the continuation estimate uses open information.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use gen2_castle_engine::dex_data::{ITEM_NONE, MOVE_NONE};
use gen2_castle_engine::obs::ObsSink;
use gen2_castle_engine::state::{vol_flag, Phase, Winner};
use gen2_castle_engine::{
    legal_actions, step, Action, BattleRng, BattleState, BattleStatic, FastRng,
};

use crate::bayesian_lp::{normalize_weights, solve_bayesian_game, WorldPayoff, MAX_BAYES_WORLDS};
use crate::bound_solver::{BoundConfig, BoundSolver, BoundStop};
use crate::cert::{certify_position, certify_with_witness, Cert};
use crate::chance::DamageRollMode;
use crate::leaf_net::{
    eval_vnet_with_weights_lut, get_global_vnet_alt_arc,
    get_global_vnet_arc, VnetWeights, VnetWorldLut,
};
pub use crate::mask::{extract_interior_actions, extract_public_root_actions};
use crate::nash::MAX_MAT;
use crate::physics::{eval_physics_detailed_with_lut, eval_s0, eval_s0_bellman, PhysicsWorldLut};
use crate::threads::{self, ThreadStats};
use crate::world_builder::{WorldParticle, WorldSet};

/// Publicly observable transition events emitted by `step()` via `ObsSink`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PublicTurnObs {
    pub own_side: u8,
    pub opp_move_id: u8,
    pub opp_item_id: u8,
    pub opp_switched_species: u8,
    pub opp_fainted_species: u8,
    pub first_mover: u8, // 0=none, 1=own, 2=opp
    pub crit_mask: u8,   // bit0=crit on own, bit1=crit on opp
}

struct PublicObsRecorder<'a> {
    info: &'a BattleStatic,
    own_side: usize,
    obs: PublicTurnObs,
}

impl<'a> PublicObsRecorder<'a> {
    fn new(info: &'a BattleStatic, own_side: usize) -> Self {
        Self {
            info,
            own_side: own_side & 1,
            obs: PublicTurnObs {
                own_side: (own_side & 1) as u8,
                ..PublicTurnObs::default()
            },
        }
    }
}

impl<'a> ObsSink for PublicObsRecorder<'a> {
    #[inline]
    fn on_switch(&mut self, side: usize, slot: usize) {
        if side != self.own_side {
            self.obs.opp_switched_species = self.info.mon(side, slot).species;
        }
    }

    #[inline]
    fn on_move(&mut self, side: usize, move_id: u8) {
        if self.obs.first_mover == 0 {
            self.obs.first_mover = if side == self.own_side { 1 } else { 2 };
        }
        if side != self.own_side && self.obs.opp_move_id == MOVE_NONE {
            self.obs.opp_move_id = move_id;
        }
    }

    #[inline]
    fn on_damage(&mut self, target_side: usize, _dmg: u16, crit: bool) {
        if crit {
            let bit = if target_side == self.own_side { 1 } else { 2 };
            self.obs.crit_mask |= bit;
        }
    }

    #[inline]
    fn on_item_trigger(&mut self, side: usize, item_id: u8) {
        if side != self.own_side && self.obs.opp_item_id == ITEM_NONE {
            self.obs.opp_item_id = item_id;
        }
    }

    #[inline]
    fn on_faint(&mut self, side: usize, slot: usize) {
        if side != self.own_side {
            self.obs.opp_fainted_species = self.info.mon(side, slot).species;
        }
    }
}

/// Public transition key, scoped to a single parent history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PublicObsKey {
    pub depth: u16,
    pub own_act_idx: u8,
    pub hash_lo: u64,
    pub hash_hi: u64,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn fold_u64(h: &mut u64, v: u64) {
    *h = mix64(h.wrapping_add(v.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
}

/// Compute strictly public `PublicObsKey` from `(depth, own_act, next_state, info, own_side, pub_obs)`.
pub fn compute_public_obs_key(
    depth: u16,
    own_act: Action,
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    pub_obs: PublicTurnObs,
) -> PublicObsKey {
    let own = own_side & 1;
    let opp = own ^ 1;
    let BattleState {
        mons,
        boosts_tc,
        active_vol,
        side_ctrl,
        turn_phase_win,
        sub_hp,
        items_field,
    } = *st;
    let own_legal_mask = legal_actions(st, info, own).0 as u64;
    let mut h1 = 0x243F_6A88_85A3_08D3u64
        ^ ((depth as u64) << 16)
        ^ (own_act.0 as u64)
        ^ (own_legal_mask << 40);
    let mut h2 = 0x1319_8A2E_0370_7344u64
        ^ ((depth as u64) << 32)
        ^ ((own_act.0 as u64) << 8)
        ^ (own_legal_mask << 48);

    // Hash resolved items, never the Thief victim's private party index.
    for slot in 0..3 {
        let m = mons[own][slot];
        let pp_u32 = u32::from_le_bytes(m.pp);
        let hp_st_pub = (m.hp_status & 0x1FFF) as u64; // excludes hidden `sleep_turns` bits 13..=15
        let item_id = st.mon_item(info, own, slot) as u64;
        let packed = hp_st_pub | ((pp_u32 as u64) << 16) | (item_id << 48);
        fold_u64(&mut h1, packed);
        fold_u64(&mut h2, packed ^ (slot as u64 + 1));
    }
    // Mask out hidden `confusion_turns` (bits 0..=2) and `encore_turns` (bits 3..=5),
    // replacing them with 1-bit presence indicators (`> 0`).
    let own_vol_pub = ((active_vol[own] & !0x3Fu32) as u64)
        | u64::from(st.confusion_turns(own) > 0)
        | (u64::from(st.encore_turns(own) > 0) << 1);
    let own_ctrl = (boosts_tc[own] as u64) | (own_vol_pub << 32);
    fold_u64(&mut h1, own_ctrl);
    let own_misc = (side_ctrl[own] as u64) | (u64::from(sub_hp[own] > 0) << 16);
    fold_u64(&mut h2, own_misc);

    // Castle exposes exact current and maximum HP on the active mon.
    let opp_act = st.active_idx(opp);
    let opp_spec = info.mon(opp, opp_act);
    let opp_dyn = mons[opp][opp_act];
    let opp_id_pub = (opp_spec.species as u64)
        | ((opp_spec.level() as u64) << 8)
        | ((opp_spec.gender() as u64) << 16)
        | ((opp_dyn.hp() as u64) << 24)
        | ((opp_spec.max_hp() as u64) << 34)
        | ((opp_dyn.status_raw() as u64) << 44)
        | ((st.alive_count(opp) as u64) << 48)
        | ((u64::from(sub_hp[opp] > 0)) << 56);
    fold_u64(&mut h1, opp_id_pub);
    fold_u64(&mut h2, opp_id_pub.rotate_left(17));

    // Opponent visible side_ctrl: mask out private `active_idx` (bits 0..=1)
    let opp_sctrl_pub = (side_ctrl[opp] & !0x3u16) as u64;
    // Opponent visible active_vol: visible flags + perish_turns + rollout_cnt + 1-bit confusion/encore
    const VISIBLE_VOL_FLAGS: u32 = vol_flag::CURSE
        | vol_flag::LEECH_SEED
        | vol_flag::TRAPPED
        | vol_flag::DESTINY_BOND
        | vol_flag::ATTRACT
        | vol_flag::DEFENSE_CURL
        | vol_flag::MINIMIZE
        | vol_flag::NIGHTMARE
        | vol_flag::FOCUS_ENERGY;
    let opp_vol_pub = ((active_vol[opp] & VISIBLE_VOL_FLAGS) as u64)
        | ((st.perish_turns(opp) as u64) << 32)
        | ((st.rollout_cnt(opp) as u64) << 36)
        | (u64::from(st.confusion_turns(opp) > 0) << 40)
        | (u64::from(st.encore_turns(opp) > 0) << 41);
    fold_u64(&mut h1, (boosts_tc[opp] as u64) | (opp_sctrl_pub << 32));
    fold_u64(&mut h2, opp_vol_pub);

    // Include both Rollout hit flags (P1 in turn_phase_win, P2 in
    // items_field) and successful Protect/Endure. Pending moves stay private.
    let field_pub = (((items_field >> 18) & 0x1F) as u64) | (((items_field >> 28) as u64) << 5);
    let global_pub = (turn_phase_win as u64) | (field_pub << 16);
    let ev_pub = (pub_obs.opp_move_id as u64)
        | ((pub_obs.opp_item_id as u64) << 8)
        | ((pub_obs.opp_switched_species as u64) << 16)
        | ((pub_obs.opp_fainted_species as u64) << 24)
        | ((pub_obs.first_mover as u64) << 32)
        | ((pub_obs.crit_mask as u64) << 40);
    fold_u64(&mut h1, global_pub ^ ev_pub);
    fold_u64(&mut h2, ev_pub.rotate_left(23) ^ global_pub);

    PublicObsKey {
        depth,
        own_act_idx: own_act.0,
        hash_lo: h1,
        hash_hi: h2,
    }
}

#[derive(Clone, Copy)]
struct Draw {
    // (0, n) denotes a uniform draw. Other pairs are Bernoulli odds.
    kind: (u32, u32),
    value: u32,
}

struct Path {
    draws: Vec<Draw>,
    prob: f64,
}

struct DagRng<'a> {
    script: &'a [Draw],
    frontier: Option<&'a mut Vec<Path>>,
    path: Path,
    pos: usize,
    rolls: &'a [u32],
    rolls_called: usize,
    wide: bool,
}

impl<'a> DagRng<'a> {
    fn new(script: &'a [Draw], rolls: &'a [u32]) -> Self {
        Self {
            script,
            rolls,
            frontier: None,
            path: Path {
                prob: 1.0,
                draws: Vec::new(),
            },
            pos: 0,
            rolls_called: 0,
            wide: false,
        }
    }

    fn choose(
        &mut self,
        kind: (u32, u32),
        main: (u32, f64),
        others: impl Iterator<Item = (u32, f64)>,
    ) -> u32 {
        if let Some(draw) = self.script.get(self.pos) {
            if draw.kind == kind {
                self.pos += 1;
                return draw.value;
            }
            // A KO roll can insert a Focus Band check before the next
            // attack. Do not reuse unrelated draws after a divergence.
            self.script = &[];
        }
        if let Some(frontier) = &mut self.frontier {
            for (v, p) in others {
                let prob = self.path.prob * p;
                if prob >= 0.005 {
                    let mut draws = Vec::with_capacity(self.path.draws.len() + 1);
                    draws.extend_from_slice(&self.path.draws);
                    draws.push(Draw { kind, value: v });
                    frontier.push(Path { draws, prob });
                }
            }
            self.path.draws.push(Draw {
                kind,
                value: main.0,
            });
            self.path.prob *= main.1;
        }
        main.0
    }
}

impl BattleRng for DagRng<'_> {
    fn random(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        if n <= 6 {
            let p = 1.0 / n as f64;
            self.choose((0, n), (0, p), (1..n).map(|k| (k, p)))
        } else {
            self.wide = true;
            let p = 1.0 / 3.0;
            self.choose((0, n), (n / 6, p), [(n / 2, p), (5 * n / 6, p)].into_iter())
        }
    }

    fn random_chance(&mut self, num: u32, den: u32) -> bool {
        if num == 0 || den == 0 {
            return false;
        }
        if num >= den {
            return true;
        }
        let p = num as f64 / den as f64;
        let yes = (1, p);
        let no = (0, 1.0 - p);
        let (main, alt) = if p > 0.5 { (yes, no) } else { (no, yes) };
        self.choose((num, den), main, std::iter::once(alt)) == 1
    }

    fn damage_roll(&mut self) -> u32 {
        let idx = self.rolls_called.min(self.rolls.len() - 1);
        self.rolls_called += 1;
        self.rolls[idx]
    }
}

#[inline]
fn structural_sig(st: &BattleState) -> (u8, u8, u8, u8, u32, u8) {
    (
        st.alive_count(0),
        st.alive_count(1),
        st.phase() as u8,
        st.winner() as u8,
        st.items_field & 0x3_FFFF, // all 6 item_src slots (healing berries / Focus Band / Thief)
        (u8::from(st.sub_hp[0] > 0)) | (u8::from(st.sub_hp[1] > 0) << 1),
    )
}

#[derive(Clone, Debug)]
struct DagTransition {
    state: BattleState,
    prob: f64,
    pub_obs: PublicTurnObs,
    /// False for any path using representative rolls or wide-draw quantiles.
    sound_exact: bool,
}

/// Only exact, unsampled paths can narrow bounds. Even when two rolls
/// have identical KO/berry flags, their HP can change a later forced win.
fn expand_dag_transition(
    st: &BattleState,
    info: &BattleStatic,
    acts: [Action; 2],
    own_side: usize,
    max_nr_paths: usize,
    use_lhc2: bool,
) -> (Vec<DagTransition>, f64) {
    let mut frontier: Vec<Path> = Vec::new();
    let mut out = Vec::new();
    let mut covered = 0.0;
    for idx in 0..max_nr_paths.max(1) {
        let path = if idx == 0 {
            Path {
                prob: 1.0,
                draws: Vec::new(),
            }
        } else {
            if frontier.is_empty() || covered >= 0.995 {
                break;
            }
            let mut best = 0;
            for i in 1..frontier.len() {
                if frontier[i].prob > frontier[best].prob {
                    best = i;
                }
            }
            frontier.swap_remove(best)
        };
        let mut mid = *st;
        let mut rec = PublicObsRecorder::new(info, own_side);
        let mut rng = DagRng::new(&path.draws, &[236]);
        rng.path.prob = path.prob;
        rng.path.draws.extend_from_slice(&path.draws);
        rng.frontier = Some(&mut frontier);
        step(&mut mid, info, acts, &mut rng, &mut rec);
        let p = rng.path.prob;
        covered += p;
        let mid = DagTransition {
            state: mid,
            pub_obs: rec.obs,
            prob: p,
            sound_exact: rng.rolls_called == 0 && !rng.wide,
        };
        if rng.rolls_called == 0 {
            out.push(mid);
            continue;
        }
        let replay = |rolls: &[u32], fraction: f64| {
            let mut state = *st;
            let mut rng = DagRng::new(&rng.path.draws, rolls);
            let mut rec = PublicObsRecorder::new(info, own_side);
            step(&mut state, info, acts, &mut rng, &mut rec);
            DagTransition {
                state,
                pub_obs: rec.obs,
                prob: p * fraction,
                sound_exact: false,
            }
        };
        let paired = use_lhc2 && p >= 0.15;
        if rng.rolls_called == 2 && paired {
            for rolls in [[221, 221], [221, 251], [251, 221], [251, 251]] {
                out.push(replay(&rolls, 0.25));
            }
            continue;
        }
        let low = replay(&[217], 0.25);
        let high = replay(&[255], 0.25);
        let sig = structural_sig(&low.state);
        let crossing = sig != structural_sig(&high.state);
        if rng.rolls_called > 1 {
            if crossing {
                out.push(low);
                out.push(DagTransition {
                    prob: p * 0.5,
                    ..mid
                });
                out.push(high);
            } else {
                out.push(mid);
            }
        } else if crossing {
            // Approximate the first change of KO, berry or Substitute regime.
            let (mut lo, mut hi) = (217, 255);
            while lo + 1 < hi {
                let r = (lo + hi) / 2;
                let sample = if r == 236 {
                    mid.state
                } else {
                    replay(&[r], 0.0).state
                };
                if structural_sig(&sample) == sig {
                    lo = r;
                } else {
                    hi = r;
                }
            }
            out.push(replay(&[(217 + lo) / 2], (lo - 216) as f64 / 39.0));
            out.push(replay(&[(hi + 255) / 2], (256 - hi) as f64 / 39.0));
        } else if paired {
            let a = replay(&[221], 0.5);
            let b = replay(&[251], 0.5);
            if a.state == b.state && a.pub_obs == b.pub_obs {
                out.push(DagTransition { prob: p, ..a });
            } else {
                out.push(a);
                out.push(b);
            }
        } else {
            out.push(mid);
        }
    }
    // Deduplicate identical `(state, pub_obs, sound_exact)` transitions to avoid redundant leaf evals.
    let mut dedup: Vec<DagTransition> = Vec::with_capacity(out.len());
    for tr in out {
        if let Some(prev) = dedup.iter_mut().find(|d| {
            d.state == tr.state && d.pub_obs == tr.pub_obs && d.sound_exact == tr.sound_exact
        }) {
            prev.prob += tr.prob;
        } else {
            dedup.push(tr);
        }
    }
    (dedup, (1.0 - covered).clamp(0.0, 1.0))
}

// =========================================================================
// Unified `BeliefDag` Configuration, Leaf Mode, & Output
// =========================================================================

/// Physics evaluator used at the search frontier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    /// Fast physics rule base `eval_s0`.
    PhysicsFast,
    /// Physics with the 2D Schur-Bellman evaluator `eval_s0_bellman`.
    PhysicsBellman,
    /// Adaptive: `PhysicsBellman` at `min_alive == 1`, `PhysicsFast` at `min_alive >= 2`.
    PhysicsAuto,
    /// Unified L1d Siamese Per-Mon DeepSets residual value leaf (`V_net`, `K11`).
    Vnet,
    /// Secondary `V_net` slot for direct in-process A/B evaluation (`v2` vs `v1`).
    VnetAlt,
    /// Native `64 B` port of `CF-V_net v8` (`Lin192 + 48 -> 24`, zero `s0_logit`).
    CfV8,
}

#[inline]
pub(crate) fn eval_leaf_pov_ctx(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    kind: LeafKind,
    vnet_w: Option<&VnetWeights>,
    vnet_lut: Option<&VnetWorldLut>,
    phys_lut: Option<&PhysicsWorldLut>,
    cf_lut: Option<&crate::cf_v8::CfV8WorldLut>,
) -> f64 {
    let v_p1 = if kind == LeafKind::CfV8 {
        if let Some(cl) = cf_lut {
            crate::cf_v8::eval_cf_v8_with_lut(st, info, cl, phys_lut, vnet_w, vnet_lut)
        } else {
            let cl = crate::cf_v8::CfV8WorldLut::new(info);
            crate::cf_v8::eval_cf_v8_with_lut(st, info, &cl, phys_lut, vnet_w, vnet_lut)
        }
    } else if let Some(w) = vnet_w {
        let base = eval_vnet_with_weights_lut(st, info, [0b111; 2], w, vnet_lut);
        if w.use_a1_base {
            base
        } else {
            crate::relay::apply_relay_leaf_lift(st, info, vnet_lut.map(|l| &l.phys_lut), base)
        }
    } else {
        let bellman = match kind {
            LeafKind::PhysicsBellman => true,
            LeafKind::PhysicsAuto => st.alive_count(0).min(st.alive_count(1)) == 1,
            _ => false,
        };
        eval_physics_detailed_with_lut(st, info, [0b111; 2], bellman, phys_lut).value
    };
    if own_side & 1 == 0 { v_p1 } else { 1.0 - v_p1 }
}

#[inline]
pub fn eval_leaf_pov(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    kind: LeafKind,
) -> f64 {
    let weights = match kind {
        LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
        LeafKind::VnetAlt => get_global_vnet_alt_arc(),
        _ => None,
    };
    eval_leaf_pov_ctx(st, info, own_side, kind, weights.as_deref(), None, None, None)
}

#[inline]
fn cert_to_pov_bounds(c: Cert, own_side: usize) -> Option<[f64; 2]> {
    match c {
        Cert::P1Win => Some(if (own_side & 1) == 0 {
            [1.0, 1.0]
        } else {
            [0.0, 0.0]
        }),
        Cert::P2Win => Some(if (own_side & 1) == 0 {
            [0.0, 0.0]
        } else {
            [1.0, 1.0]
        }),
        Cert::Draw => Some([0.5, 0.5]),
        Cert::Unknown => None,
    }
}

/// Search budgets, chance sampling and root policy settings.
#[derive(Clone, Copy, Debug)]
pub struct BeliefDagConfig {
    /// Maximum number of nodes to expand across all waves.
    pub node_budget: usize,
    /// Wave size stays fixed when the thread budget changes.
    pub wave_batch: usize,
    /// Maximum search depth (plies from root).
    pub max_depth: u16,
    /// Belief folding depth (`0` = Root Bayesian + open interior, `1` = 1-ply fold, `2` = 2-ply, `usize::MAX` = ∞).
    pub d_fold: usize,
    /// Leaf evaluator selection.
    pub leaf_kind: LeafKind,
    /// Maximum non-roll RNG paths per transition, with a minimum of one.
    pub max_nr_paths: usize,
    /// Use antithetic `LHC2` (221, 251) on smooth high-mass transitions (else `MID1` 236).
    pub use_lhc2: bool,
    /// Enable `O(1)` `cert` + `64 B` `BoundSolver` endgame acceleration at `min_alive == 1`.
    pub enable_endgame_solver: bool,
    /// Total solver work budget shared across worlds, with a minimum of 256 per job.
    pub bound_work_budget: u32,
    /// `BoundSolver` node cap for endgame subroutine.
    pub bound_node_budget: usize,
    /// Per-ply reach decay (`<= 1.0`) in `select_frontier` (`1.0` = no depth decay).
    /// Values `< 1.0` (e.g. `0.50`) prevent deep narrow-corridor tunneling and force
    /// competitive Turn-1 alternatives and opponent refutations to expand before depth 4+.
    pub frontier_depth_gamma: f64,
    /// Enable sound turn-order-independent interior no-op action masking (`depth >= 1`, open nodes only).
    /// Root (`depth == 0`) and multi-world folded nodes always retain 100% of legal actions.
    pub enable_interior_noop_mask: bool,
    /// Error-floor `mix_margin` (`K8`): pick best pure action if `v* - v_sec(i*) <= mix_margin`.
    pub mix_margin: f64,
    /// Minimum probability floor when mixing (`K8`).
    pub mix_prob_floor: f64,
}

impl Default for BeliefDagConfig {
    fn default() -> Self {
        Self {
            node_budget: 256,
            wave_batch: 8,
            max_depth: 12,
            d_fold: 1,
            leaf_kind: LeafKind::PhysicsFast,
            max_nr_paths: 8,
            use_lhc2: false,
            enable_endgame_solver: true,
            bound_work_budget: 16_000,
            bound_node_budget: 32_768,
            frontier_depth_gamma: 0.50,
            enable_interior_noop_mask: true,
            mix_margin: 0.020,
            mix_prob_floor: 0.05,
        }
    }
}

/// Per-world deep-search opponent root action summary for online Bayesian action belief updating.
#[derive(Clone, Debug)]
pub struct OppWorldPolicy {
    pub opp_picked: [usize; 3],
    pub opp_active_moves: [u8; 4],
    pub opp_active_item: u8,
    pub weight: f64,
    pub total_visits: u32,
    pub n_acts: usize,
    pub acts: [Action; MAX_MAT],
    pub visits: [u32; MAX_MAT],
}

/// Complete output of one `BeliefDag` root search.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub own_actions: Vec<Action>,
    /// Equilibrium mixed strategy `p*` over `own_actions` (`sum == 1.0`).
    pub policy: Vec<f64>,
    /// Post-`mix_margin` execution distribution over `own_actions`.
    pub play_policy: Vec<f64>,
    /// Selected action sampled deterministically from `play_policy`.
    pub chosen_action: Action,
    /// Root value estimate from `own_side`'s POV (`[0, 1]`).
    pub value: f64,
    /// Root lower and upper bounds for the supplied particles, from `own_side`'s POV.
    pub v_lo: f64,
    pub v_hi: f64,
    /// Expected value of each pure own action against the equilibrium opponent strategy
    /// `{q_k*}` (equals `value` on support; strictly separates `p == 0` runner-ups for CRN twins).
    pub action_q: Vec<f64>,
    /// Worst-case Bayesian security value for each own action.
    pub action_security: Vec<f64>,
    /// DAG expansions, or the number of per-world endgame jobs.
    pub nodes_expanded: usize,
    pub total_nodes: usize,
    pub waves: usize,
    pub max_depth_reached: u16,
    pub leaf_evals: usize,
    /// Number of expanded nodes at each depth `0..=12`.
    pub depth_exp_counts: [u32; 13],
    /// True if at least one job ran BoundSolver beyond the witness check.
    pub used_bound_solver: bool,
    pub cert_hits: usize,
    pub threads_stats: ThreadStats,
    /// Optional per-world deep-search opponent root visit counts (populated on Normal-phase `IS-DUCT`).
    pub opp_world_policies: Vec<OppWorldPolicy>,
}

// =========================================================================
// Internal DAG Structures
// =========================================================================

struct Edge {
    child: u32,
    local: usize,
    prob: f64,
    exact_prob: f64,
}

struct CellEdges {
    // Fixed contributions from terminal states and depth limits; `q` is unnormalized over `covered`.
    q: f64,
    covered: f64,
    lo: f64,
    hi: f64,
    edges: Vec<Edge>,
    opens_hidden: bool,
}

struct LocalWorld {
    id: u8,
    weight: f64,
    q: f64,
    lo: f64,
    hi: f64,
}

struct DagNode {
    depth: u16,
    worlds: Vec<LocalWorld>,
    // Moved to the worker on expansion. Only the backed-up values and
    // edges are needed afterwards.
    states: Vec<BattleState>,
    m: usize,
    expanded: bool,
    is_terminal: bool,
    visits: u32,
    /// Weighted expected value & bounds.
    q_val: f64,
    v_lo: f64,
    v_hi: f64,
    /// Cached equilibrium own strategy, expected action values, security values, and per-world opponent strategies.
    row_strat: [f64; MAX_MAT],
    row_ev: [f64; MAX_MAT],
    row_security: [f64; MAX_MAT],
    col_strats: Vec<[f64; MAX_MAT]>,
    /// Expanded transition edges per `[local_w][i * n_k + j]`.
    cells: Vec<Vec<CellEdges>>,
    /// Acyclic parent node IDs (all strictly at `depth - 1`).
    parents: Vec<u32>,
}

/// Pure worker input for parallel wave expansion (`Send + 'static`, read-only infos).
struct ExpandTask {
    node_id: u32,
    depth: u16,
    is_folded_children: bool,
    own_side: usize,
    worlds: Vec<(u8, f64, BattleStatic, Option<Arc<VnetWorldLut>>)>,
    states: Vec<BattleState>,
    own_actions: [Action; MAX_MAT],
    m: usize,
    cfg: BeliefDagConfig,
    vnet_w: Option<Arc<VnetWeights>>,
}

/// Pure worker output returned in exact input order by `threads::run_parallel_ordered`.
struct ExpandedLeaf {
    node_id: u32,
    /// Dropped mass and retained outcomes for each local matrix cell.
    cell_outcomes: Vec<Vec<(f64, Vec<ChildOutcomeSpec>)>>,
    cert_hits: usize,
    leaf_evals: usize,
}

#[derive(Clone, Debug)]
struct ChildOutcomeSpec {
    world_id: u8,
    world_weight: f64,
    state: BattleState,
    prob: f64,
    sound_exact: bool,
    pub_key: Option<PublicObsKey>,
    folded_child: Option<(u32, usize)>,
    leaf_q: f64,
    leaf_lo: f64,
    leaf_hi: f64,
    is_terminal: bool,
}

#[inline]
pub(crate) fn extract_actions(
    st: &BattleState,
    info: &BattleStatic,
    side: usize,
) -> ([Action; MAX_MAT], usize) {
    let mask = legal_actions(st, info, side);
    let mut out = [Action::PASS; MAX_MAT];
    if mask.is_empty() {
        return (out, 1);
    }
    let cnt = mask.count().min(MAX_MAT);
    for i in 0..cnt {
        out[i] = mask.nth(i);
    }
    (out, cnt)
}

/// A win in one concrete state may require a different action than a win
/// in another. Until the shared policy is solved it provides only a ceiling.
#[inline]
fn eval_state_leaf(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    cfg: &BeliefDagConfig,
    is_folded_multi_world: bool,
    vnet_w: Option<&VnetWeights>,
    vnet_lut: Option<&VnetWorldLut>,
) -> (f64, f64, f64, bool, bool) {
    match st.winner() {
        Winner::P1 => {
            let v = if own_side == 0 { 1.0 } else { 0.0 };
            return (v, v, v, true, false);
        }
        Winner::P2 => {
            let v = if own_side == 0 { 0.0 } else { 1.0 };
            return (v, v, v, true, false);
        }
        Winner::Tie => return (0.5, 0.5, 0.5, true, false),
        Winner::Ongoing => {}
    }
    if cfg.enable_endgame_solver
        && st.phase() == Phase::Normal
        && st.alive_count(0).min(st.alive_count(1)) == 1
    {
        if let Some([lo, hi]) = cert_to_pov_bounds(certify_position(st, info), own_side) {
            if !is_folded_multi_world {
                return (0.5 * (lo + hi), lo, hi, true, true);
            }
            if hi <= 1e-12 {
                return (0.0, 0.0, 0.0, true, true);
            }
            let q = eval_leaf_pov_ctx(st, info, own_side, cfg.leaf_kind, vnet_w, vnet_lut, None, None).clamp(0.0, hi);
            return (q, 0.0, hi, false, true);
        }
    }
    let q = eval_leaf_pov_ctx(st, info, own_side, cfg.leaf_kind, vnet_w, vnet_lut, None, None).clamp(0.0, 1.0);
    (q, 0.0, 1.0, false, false)
}

/// Pure worker function: expands one frontier `DagNode` with zero shared mutable state.
fn expand_task_pure(task: ExpandTask) -> ExpandedLeaf {
    let nw = task.worlds.len();
    let mut cell_outcomes = Vec::with_capacity(nw);
    let mut cert_hits = 0usize;
    let mut leaf_evals = 0usize;
    let child_depth = task.depth.saturating_add(1);
    let vnet_w_ref = task.vnet_w.as_deref();

    for lw in 0..nw {
        let (wid, ww, info, lut_arc) = &task.worlds[lw];
        let lut_ref = lut_arc.as_deref();
        let st = &task.states[lw];
        let (opp_acts, n_opp) = if task.cfg.enable_interior_noop_mask
            && task.depth >= 1
            && !task.is_folded_children
            && nw == 1
        {
            extract_interior_actions(st, info, task.own_side ^ 1)
        } else {
            extract_actions(st, info, task.own_side ^ 1)
        };
        let mut w_cells = Vec::with_capacity(task.m * n_opp);

        for i in 0..task.m {
            let own_act = task.own_actions[i];
            for j in 0..n_opp {
                let opp_act = opp_acts[j];
                let acts = if task.own_side == 0 {
                    [own_act, opp_act]
                } else {
                    [opp_act, own_act]
                };
                let (trans, dropped) = expand_dag_transition(
                    st,
                    info,
                    acts,
                    task.own_side,
                    task.cfg.max_nr_paths,
                    task.cfg.use_lhc2,
                );
                let mut specs = Vec::with_capacity(trans.len());
                for tr in trans {
                    let (q, lo, hi, term, is_cert) = eval_state_leaf(
                        &tr.state,
                        info,
                        task.own_side,
                        &task.cfg,
                        task.is_folded_children,
                        vnet_w_ref,
                        lut_ref,
                    );
                    leaf_evals += 1;
                    if is_cert {
                        cert_hits += 1;
                    }
                    let pub_key =
                        if task.is_folded_children && !term && child_depth < task.cfg.max_depth {
                            Some(compute_public_obs_key(
                                child_depth,
                                own_act,
                                &tr.state,
                                info,
                                task.own_side,
                                tr.pub_obs,
                            ))
                        } else {
                            None
                        };
                    specs.push(ChildOutcomeSpec {
                        world_id: *wid,
                        world_weight: *ww,
                        state: tr.state,
                        prob: tr.prob,
                        sound_exact: tr.sound_exact,
                        pub_key,
                        folded_child: None,
                        leaf_q: q,
                        leaf_lo: lo,
                        leaf_hi: hi,
                        is_terminal: term,
                    });
                }
                w_cells.push((dropped, specs));
            }
        }
        cell_outcomes.push(w_cells);
    }

    ExpandedLeaf {
        node_id: task.node_id,
        cell_outcomes,
        cert_hits,
        leaf_evals,
    }
}

// =========================================================================
// Unified `BeliefDag` Search Entry Points
// =========================================================================

/// Root `mix_margin` (`K8`) action selector with deterministic RNG sampling.
pub fn select_root_action(
    actions: &[Action],
    policy: &[f64],
    security: &[f64],
    v_star: f64,
    mix_margin: f64,
    mix_prob_floor: f64,
    seed: u64,
) -> (Action, Vec<f64>) {
    let m = actions.len();
    assert!(m >= 1 && policy.len() == m && security.len() == m);
    if m == 1 {
        return (actions[0], vec![1.0]);
    }

    // Break security ties by policy weight, then input order.
    let mut best_i = 0usize;
    for i in 1..m {
        if security[i] > security[best_i] + 1e-12
            || ((security[i] - security[best_i]).abs() <= 1e-12 && policy[i] > policy[best_i])
        {
            best_i = i;
        }
    }

    // K8 error-floor `mix_margin`: commit purely whenever worst-case gap <= leaf/belief noise floor
    if v_star - security[best_i] <= mix_margin.max(0.0) + 1e-12 {
        let mut play = vec![0.0; m];
        play[best_i] = 1.0;
        return (actions[best_i], play);
    }

    // Fall back to the original mix if the floor removes its entire support.
    let mut play: Vec<f64> = policy
        .iter()
        .map(|&p| if p >= mix_prob_floor { p } else { 0.0 })
        .collect();
    let s: f64 = play.iter().sum();
    let norm = if s <= 1e-12 {
        play.copy_from_slice(policy);
        play.iter().sum()
    } else {
        s
    };
    if norm > 0.0 {
        for p in &mut play {
            *p /= norm;
        }
    } else {
        play[best_i] = 1.0;
    }

    let mut rng = FastRng::new(seed ^ 0x517C_C1B7_2722_0A95);
    let r = (rng.random(1_000_000) as f64) / 1_000_000.0;
    let mut acc = 0.0;
    let mut chosen = best_i;
    for (i, &w) in play.iter().enumerate() {
        acc += w;
        if r < acc {
            chosen = i;
            break;
        }
    }
    (actions[chosen], play)
}

/// Sound 1-step chance evaluation `(q, lo, hi)` for a single `(st, info, acts)` cell.
fn eval_cell_1step_sound(
    st: &BattleState,
    info: &BattleStatic,
    acts: [Action; 2],
    own_side: usize,
    cfg: &BeliefDagConfig,
) -> (f64, f64, f64) {
    let (trans, dropped) = expand_dag_transition(
        st,
        info,
        acts,
        own_side,
        cfg.max_nr_paths.max(6),
        cfg.use_lhc2,
    );
    let mut q_acc = 0.0;
    let covered = (1.0 - dropped).max(0.0);
    let mut lo_acc = 0.0;
    let mut hi_acc = dropped;
    for tr in trans {
        let (q, lo, hi, _, _) = eval_state_leaf(&tr.state, info, own_side, cfg, false, None, None);
        q_acc += tr.prob * q;
        if tr.sound_exact {
            lo_acc += tr.prob * lo;
            hi_acc += tr.prob * hi;
        } else {
            hi_acc += tr.prob;
        }
    }
    let lo_c = lo_acc.clamp(0.0, 1.0);
    let hi_c = hi_acc.clamp(lo_c, 1.0);
    let q_raw = if covered > 1e-12 {
        q_acc / covered
    } else {
        0.5
    };
    (q_raw.clamp(lo_c, hi_c), lo_c, hi_c)
}

/// Evaluate one `min_alive == 1` world using `O(1)` `cert` + `BoundSolver` (`Exact39` + `stall.rs`)
/// and return the acting player’s matrices, certificate count and solver usage.
fn solve_endgame_world_matrix(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    own_actions: &[Action],
    opp_actions: &[Action],
    work_budget: u32,
    node_budget: usize,
    cfg: &BeliefDagConfig,
) -> (
    [[f64; MAX_MAT]; MAX_MAT],
    [[f64; MAX_MAT]; MAX_MAT],
    [[f64; MAX_MAT]; MAX_MAT],
    usize,
    bool,
    bool,
) {
    let m = own_actions.len();
    let n = opp_actions.len();
    let mut q_mat = [[0.5f64; MAX_MAT]; MAX_MAT];
    let mut lo_mat = [[0.0f64; MAX_MAT]; MAX_MAT];
    let mut hi_mat = [[1.0f64; MAX_MAT]; MAX_MAT];

    let (cert, witness) = certify_with_witness(st, info);
    if let Some([c_lo, c_hi]) = cert_to_pov_bounds(cert, own_side) {
        let v_cert = 0.5 * (c_lo + c_hi);
        // A witness fixes a row or column. Only evaluate the remaining cells.
        for i in 0..m {
            for j in 0..n {
                let acts = if own_side == 0 {
                    [own_actions[i], opp_actions[j]]
                } else {
                    [opp_actions[j], own_actions[i]]
                };
                let proven = (v_cert == 1.0 && witness == Some(own_actions[i]))
                    || (v_cert == 0.0 && witness == Some(opp_actions[j]));
                let (q, lo, hi) = if proven {
                    (v_cert, v_cert, v_cert)
                } else {
                    eval_cell_1step_sound(st, info, acts, own_side, cfg)
                };
                q_mat[i][j] = q;
                lo_mat[i][j] = lo;
                hi_mat[i][j] = hi;
            }
        }
        return (q_mat, lo_mat, hi_mat, 1, false, true);
    }

    let mut solver = BoundSolver::new();
    let bcfg = BoundConfig {
        work_budget,
        node_budget: node_budget.max(512),
        eps: 0.02,
        policy_loss_eps: 0.02,
        roll_mode: DamageRollMode::Exact39,
        ..BoundConfig::default()
    };
    let res = solver.solve(st, info, own_side, &bcfg);
    let closed = matches!(
        res.stop,
        BoundStop::ExactClosed | BoundStop::WidthGoal | BoundStop::PolicyLossCertified
    ) || res.width() <= 0.05 + 1e-9;
    if !closed {
        return (q_mat, lo_mat, hi_mat, res.cert_hits as usize, true, false);
    }
    let rp = solver.root_payoffs(st);

    // BoundSolver exposes its guided matrix from P1’s perspective.
    let leaf_kind = cfg.leaf_kind;
    let vnet_w: Option<Arc<VnetWeights>> = match leaf_kind {
        LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
        LeafKind::VnetAlt => get_global_vnet_alt_arc(),
        _ => None,
    };
    let vnet_lut = vnet_w
        .as_ref()
        .map(|w| VnetWorldLut::new_with_weights(info, w));
    let leaf_p1 = |s: &BattleState, inf: &BattleStatic| match leaf_kind {
        LeafKind::PhysicsFast => eval_s0(s, inf),
        LeafKind::PhysicsBellman | LeafKind::PhysicsAuto => eval_s0_bellman(s, inf),
        LeafKind::Vnet | LeafKind::VnetAlt | LeafKind::CfV8 => {
            if let Some(ref w) = vnet_w {
                eval_vnet_with_weights_lut(s, inf, [0b111, 0b111], w, vnet_lut.as_ref())
            } else {
                eval_s0(s, inf)
            }
        }
    };
    let guided = solver.guided_root_matrix(st, info, leaf_p1);

    for i in 0..m {
        for j in 0..n {
            let (p1_a, p2_a) = if own_side == 0 {
                (own_actions[i], opp_actions[j])
            } else {
                (opp_actions[j], own_actions[i])
            };
            let p1_idx = res.p1_actions.iter().position(|&a| a == p1_a);
            let p2_idx = res.p2_actions.iter().position(|&a| a == p2_a);
            if let (Some(r), Some(c)) = (p1_idx, p2_idx) {
                let (cell_lo, cell_hi) = if let Some(ref payoffs) = rp {
                    let (own_i, opp_j) = if own_side == 0 { (r, c) } else { (c, r) };
                    if own_i < payoffs.actions[own_side].len()
                        && opp_j < payoffs.actions[own_side ^ 1].len()
                    {
                        let b = payoffs.cell(own_side, own_i, opp_j);
                        (b.lo.clamp(0.0, 1.0), b.hi.clamp(b.lo.clamp(0.0, 1.0), 1.0))
                    } else {
                        (0.0, 1.0)
                    }
                } else {
                    (0.0, 1.0)
                };
                lo_mat[i][j] = cell_lo;
                hi_mat[i][j] = cell_hi;
                if let Some((ref gmat, gm, gn)) = guided {
                    if r < gm && c < gn {
                        let v_p1 = gmat[r][c];
                        let v_pov = if own_side == 0 { v_p1 } else { 1.0 - v_p1 };
                        q_mat[i][j] = v_pov.clamp(cell_lo, cell_hi);
                        continue;
                    }
                }
                q_mat[i][j] = 0.5 * (cell_lo + cell_hi);
                continue;
            }
            let (q, lo, hi) = eval_cell_1step_sound(st, info, [p1_a, p2_a], own_side, cfg);
            q_mat[i][j] = q;
            lo_mat[i][j] = lo;
            hi_mat[i][j] = hi;
        }
    }

    (q_mat, lo_mat, hi_mat, res.cert_hits as usize, true, true)
}

/// Run Unified `BeliefDag` search on a single open-info world (`K = 1` convenience wrapper).
pub fn search_open(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    cfg: &BeliefDagConfig,
    seed: u64,
) -> SearchResult {
    let ws = WorldSet {
        particles: vec![WorldParticle {
            state: *st,
            info: *info,
            weight: 1.0,
            raw_weight: 1.0,
            opp_picked: [0, 1, 2],
            own_picked: [0, 1, 2],
            threat_mask: 0,
        }],
        exact_cartesian: true,
        legal_picks: 1,
    };
    search_worlds(&ws, own_side, cfg, seed)
}

pub(crate) fn is_normal_1v1(s: &BattleState) -> bool {
    s.winner() == Winner::Ongoing
        && s.phase() == Phase::Normal
        && s.alive_count(0) == 1
        && s.alive_count(1) == 1
}

/// Try the per-world solver only when the requested continuation is open.
/// Return None if any world remains unresolved.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_solve_1v1_endgame_root(
    init_states: &[BattleState],
    infos: &[BattleStatic],
    root_weights: &[f64],
    own: usize,
    root_own_slice: &[Action],
    cfg: &BeliefDagConfig,
    seed: u64,
) -> Option<SearchResult> {
    let k_cnt = init_states.len();
    let root_m = root_own_slice.len();
    let opp = own ^ 1;
    if !(cfg.enable_endgame_solver
        && cfg.bound_work_budget > 0
        && (k_cnt == 1 || cfg.d_fold == 0)
        && init_states.iter().all(is_normal_1v1))
    {
        return None;
    }

    let per_world_work = (cfg.bound_work_budget / (k_cnt as u32)).max(256);
    let cfg_copy = *cfg;
    let mut own_arr = [Action::PASS; MAX_MAT];
    own_arr[..root_m].copy_from_slice(root_own_slice);
    let jobs: Vec<(BattleState, BattleStatic)> =
        init_states.iter().copied().zip(infos.iter().copied()).collect();
    let results =
        threads::run_parallel_ordered(threads::current_threads(), jobs, move |(st, inf)| {
            let (ba, n) = extract_actions(&st, &inf, opp);
            let result = solve_endgame_world_matrix(
                &st,
                &inf,
                own,
                &own_arr[..root_m],
                &ba[..n],
                per_world_work,
                cfg_copy.bound_node_budget,
                &cfg_copy,
            );
            (result, n)
        });

    let all_closed = results.iter().all(|((_, _, _, _, _, closed), _)| *closed);
    if !all_closed {
        return None;
    }

    let mut wp = Vec::with_capacity(k_cnt);
    let mut lo_mats = Vec::with_capacity(k_cnt);
    let mut hi_mats = Vec::with_capacity(k_cnt);
    let mut certs = 0usize;
    let mut used_bound_solver = false;
    for (k, ((q_mat, lo_mat, hi_mat, hits, used, _), n_opp)) in results.into_iter().enumerate() {
        wp.push(WorldPayoff {
            weight: root_weights[k],
            n: n_opp,
            payoff: q_mat,
        });
        lo_mats.push((lo_mat, n_opp));
        hi_mats.push((hi_mat, n_opp));
        certs += hits;
        used_bound_solver |= used;
    }
    let mut sol = solve_bayesian_game(&wp, root_m);
    // A heuristic can also saturate at 1. Prefer a proven action on ties.
    if let Some(i) = (0..root_m).find(|&i| {
        lo_mats
            .iter()
            .all(|(mat, n)| mat[i][..*n].iter().all(|&v| v == 1.0))
    }) {
        sol.row_strat.fill(0.0);
        sol.row_strat[i] = 1.0;
    }

    let mut v_lo_sound = 0.0;
    if k_cnt == 1 {
        let (lom, n_opp) = &lo_mats[0];
        let mut min_j = f64::INFINITY;
        for j in 0..*n_opp {
            let mut ev = 0.0;
            for i in 0..root_m {
                ev += sol.row_strat[i] * lom[i][j];
            }
            if ev < min_j {
                min_j = ev;
            }
        }
        v_lo_sound = min_j;
    }
    let mut v_hi_sound = f64::NEG_INFINITY;
    for i in 0..root_m {
        let mut ev_i = 0.0;
        for k in 0..k_cnt {
            let (him, n_opp) = &hi_mats[k];
            let mut wk_ev = 0.0;
            for j in 0..*n_opp {
                wk_ev += him[i][j] * sol.col_strats[k][j];
            }
            ev_i += root_weights[k] * wk_ev;
        }
        if ev_i > v_hi_sound {
            v_hi_sound = ev_i;
        }
    }
    // Per-world open continuations can require incompatible follow-ups.
    // With d_fold=0 only the upper bound survives that relaxation.
    let v_lo_c = v_lo_sound.clamp(0.0, 1.0);
    let v_hi_c = v_hi_sound.clamp(v_lo_c, 1.0);

    let pol = sol.row_strat[..root_m].to_vec();
    let act_q = sol.row_ev[..root_m].to_vec();
    let sec = sol.row_security[..root_m].to_vec();
    let (chosen, play_pol) = select_root_action(
        root_own_slice,
        &pol,
        &sec,
        sol.value,
        cfg.mix_margin,
        cfg.mix_prob_floor,
        seed,
    );
    Some(SearchResult {
        own_actions: root_own_slice.to_vec(),
        policy: pol,
        play_policy: play_pol,
        chosen_action: chosen,
        value: sol.value.clamp(v_lo_c, v_hi_c),
        v_lo: v_lo_c,
        v_hi: v_hi_c,
        action_q: act_q,
        action_security: sec,
        nodes_expanded: k_cnt,
        total_nodes: k_cnt,
        waves: 1,
        max_depth_reached: 1,
        leaf_evals: 0,
        depth_exp_counts: [k_cnt as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        used_bound_solver,
        cert_hits: certs,
        threads_stats: threads::stats(),
        opp_world_policies: Vec::new(),
    })
}

#[derive(Clone)]
pub(crate) struct SearchRoot {
    pub states: Vec<BattleState>,
    pub infos: Vec<BattleStatic>,
    pub weights: Vec<f64>,
    pub opp_picked: Vec<[usize; 3]>,
}

pub(crate) fn prepare_root(worlds: &WorldSet) -> SearchRoot {
    assert!(
        !worlds.particles.is_empty() && worlds.particles.len() <= MAX_BAYES_WORLDS,
        "worlds must have 1..={MAX_BAYES_WORLDS} particles"
    );
    // Sampling with replacement can yield duplicate concrete particles.
    // Combine their masses before allocating work or choosing the solver.
    let mut weights: Vec<_> = worlds.particles.iter().map(|p| p.weight.max(0.0)).collect();
    normalize_weights(&mut weights);
    let mut infos = Vec::with_capacity(weights.len());
    let mut init_states = Vec::with_capacity(weights.len());
    let mut root_weights = Vec::with_capacity(weights.len());
    let mut opp_picked = Vec::with_capacity(weights.len());
    for (particle, weight) in worlds.particles.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        if let Some(i) = init_states
            .iter()
            .zip(&infos)
            .position(|(s, info)| *s == particle.state && *info == particle.info)
        {
            root_weights[i] += weight;
        } else {
            init_states.push(particle.state);
            infos.push(particle.info);
            root_weights.push(weight);
            opp_picked.push(particle.opp_picked);
        }
    }
    // Terminal worlds still contribute to the expected value, but have
    // no legal actions. Both search backends read the public choices from
    // slot zero, including when expanding the root again.
    if let Some(live) = init_states.iter().position(|s| s.winner() == Winner::Ongoing) {
        init_states.swap(0, live);
        infos.swap(0, live);
        root_weights.swap(0, live);
        opp_picked.swap(0, live);
    }
    SearchRoot {
        states: init_states,
        infos,
        weights: root_weights,
        opp_picked,
    }
}

impl SearchRoot {
    pub fn terminal_result(&self, own: usize) -> Option<SearchResult> {
        if self.states[0].winner() == Winner::Ongoing {
            return None;
        }
        let q = self.states
            .iter()
            .zip(&self.weights)
            .map(|(st, weight)| {
                let p1 = match st.winner() {
                    Winner::P1 => 1.0,
                    Winner::P2 => 0.0,
                    Winner::Tie => 0.5,
                    Winner::Ongoing => unreachable!(),
                };
                weight * if own == 0 { p1 } else { 1.0 - p1 }
            })
            .sum::<f64>()
            .clamp(0.0, 1.0);
        Some(SearchResult {
            own_actions: vec![Action::PASS],
            policy: vec![1.0],
            play_policy: vec![1.0],
            chosen_action: Action::PASS,
            value: q,
            v_lo: q,
            v_hi: q,
            action_q: vec![q],
            action_security: vec![q],
            nodes_expanded: 0,
            total_nodes: 1,
            waves: 0,
            max_depth_reached: 0,
            leaf_evals: 0,
            depth_exp_counts: [0; 13],
            used_bound_solver: false,
            cert_hits: 0,
            threads_stats: threads::stats(),
            opp_world_policies: Vec::new(),
        })
    }
}

/// Run Unified `BeliefDag` search across `WorldSet` (`K = 1..=16` particles) from `own_side`'s POV.
///
/// Guarantees `0-ULP` thread invariance (`1T == 2T == 4T == elastic BARN_THREADS_FILE`) via
/// fixed `wave_batch` + `threads::run_parallel_ordered`.
pub fn search_worlds(
    worlds: &WorldSet,
    own_side: usize,
    cfg: &BeliefDagConfig,
    seed: u64,
) -> SearchResult {
    let own = own_side & 1;
    threads::poll_threads_now();

    let root = prepare_root(worlds);
    if let Some(res) = root.terminal_result(own) {
        return res;
    }
    search_prepared(root, own, cfg, seed)
}

pub(crate) fn search_prepared(
    root: SearchRoot,
    own: usize,
    cfg: &BeliefDagConfig,
    seed: u64,
) -> SearchResult {
    let SearchRoot { states: init_states, infos, weights: root_weights, .. } = root;
    let k_cnt = infos.len();

    let (root_own_acts, root_m) = if cfg.enable_interior_noop_mask {
        extract_public_root_actions(&init_states, &infos, own)
    } else {
        extract_actions(&init_states[0], &infos[0], own)
    };
    let root_own_slice = &root_own_acts[..root_m];

    if let Some(res) = try_solve_1v1_endgame_root(
        &init_states,
        &infos,
        &root_weights,
        own,
        root_own_slice,
        cfg,
        seed,
    ) {
        return res;
    }

    let mut nodes = Vec::with_capacity(cfg.node_budget.min(4096) * 8 + 1);
    let mut open_intern: HashMap<(u16, u8, u64), u32> = HashMap::new();
    let vnet_w: Option<Arc<VnetWeights>> = match cfg.leaf_kind {
        LeafKind::Vnet => get_global_vnet_arc(),
        LeafKind::VnetAlt => get_global_vnet_alt_arc(),
        _ => None,
    };
    let world_luts: Vec<Option<Arc<VnetWorldLut>>> = if let Some(ref w) = vnet_w {
        infos
            .iter()
            .map(|inf| Some(Arc::new(VnetWorldLut::new_with_weights(inf, w))))
            .collect()
    } else {
        vec![None; infos.len()]
    };

    let mut cert_hits = 0usize;
    let mut leaf_evals = 0usize;
    let mut max_depth_reached = 0u16;
    let mut depth_exp_counts = [0u32; 13];
    // Only a zero-budget search consumes the initial estimate. The first
    // expansion replaces it and supplies both equilibrium strategies.
    let root_q = if cfg.node_budget == 0 || cfg.max_depth == 0 {
        init_states
            .iter()
            .zip(&infos)
            .zip(&root_weights)
            .map(|((st, info), w)| w * eval_leaf_pov(st, info, own, cfg.leaf_kind))
            .sum::<f64>()
            .clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mut init_p = [0.0; MAX_MAT];
    init_p[..root_m].fill(1.0 / root_m as f64);

    let root_worlds = root_weights
        .into_iter()
        .enumerate()
        .map(|(id, weight)| LocalWorld {
            id: id as u8,
            weight,
            q: root_q,
            lo: 0.0,
            hi: 1.0,
        })
        .collect();
    let mut root = make_leaf_node(0, root_worlds, init_states, Vec::new());
    root.row_strat = init_p;
    root.row_ev.fill(root_q);
    root.row_security.fill(root_q);
    root.q_val = root_q;
    let root_w = if cfg.max_depth > 0 {
        (root.v_hi - root.v_lo).max(0.0)
    } else {
        0.0
    };
    nodes.push(root);

    // Compact `O(expanded)` frontier tracking (0-ULP identical to full-arena scan):
    // avoids streaming `O(total_nodes)` 1 KB `DagNode` structs per wave.
    let mut expanded_by_depth: Vec<Vec<u32>> = vec![Vec::new(); cfg.max_depth as usize];
    let mut leaf_width: Vec<f64> = Vec::with_capacity(cfg.node_budget.min(4096) * 8 + 1);
    leaf_width.push(root_w);
    let mut scratch = FrontierScratch::default();

    let wave_batch = cfg.wave_batch.max(1);
    let mut nodes_expanded = 0usize;
    let mut waves = 0usize;

    while nodes_expanded < cfg.node_budget {
        if nodes[0].is_terminal || nodes[0].v_hi - nodes[0].v_lo <= 1e-9 {
            break;
        }

        let limit = wave_batch.min(cfg.node_budget - nodes_expanded);
        let mut batch_ids = Vec::with_capacity(limit.min(nodes.len()));
        select_frontier(
            &nodes,
            &expanded_by_depth,
            &leaf_width,
            cfg.max_depth,
            cfg.frontier_depth_gamma,
            &mut scratch,
            &mut batch_ids,
            limit,
        );
        if batch_ids.is_empty() {
            break;
        }

        let tasks: Vec<ExpandTask> = batch_ids
            .iter()
            .map(|&nid| {
                let nd = &mut nodes[nid as usize];
                let child_depth = nd.depth.saturating_add(1) as usize;
                let fold_children = child_depth <= cfg.d_fold && k_cnt > 1;
                let (own_actions, m) = if nd.depth == 0 {
                    (root_own_acts, root_m)
                } else if cfg.enable_interior_noop_mask
                    && !fold_children
                    && nd.worlds.len() == 1
                {
                    extract_interior_actions(&nd.states[0], &infos[nd.worlds[0].id as usize], own)
                } else {
                    extract_actions(&nd.states[0], &infos[nd.worlds[0].id as usize], own)
                };
                nd.m = m;
                ExpandTask {
                    node_id: nid,
                    depth: nd.depth,
                    is_folded_children: fold_children,
                    own_side: own,
                    worlds: nd
                        .worlds
                        .iter()
                        .map(|w| {
                            (
                                w.id,
                                w.weight,
                                infos[w.id as usize],
                                world_luts[w.id as usize].clone(),
                            )
                        })
                        .collect(),
                    states: std::mem::take(&mut nd.states),
                    own_actions,
                    m,
                    cfg: *cfg,
                    vnet_w: vnet_w.clone(),
                }
            })
            .collect();

        let n_threads = threads::current_threads();
        let results = threads::run_parallel_ordered(n_threads, tasks, expand_task_pure);
        waves += 1;

        // Commit in input order so scheduling cannot affect node IDs.
        let mut dirty_by_depth: BTreeMap<u16, Vec<u32>> = BTreeMap::new();
        for mut res in results {
            cert_hits += res.cert_hits;
            leaf_evals += res.leaf_evals;
            let nid = res.node_id;
            let depth = nodes[nid as usize].depth;
            let child_depth = depth.saturating_add(1);
            if child_depth > max_depth_reached {
                max_depth_reached = child_depth;
            }
            let opens_hidden = k_cnt > 1 && depth as usize == cfg.d_fold;
            // A public observation only identifies an information set within
            // this parent's history. Never merge posteriors across parents.
            let mut groups = BTreeMap::<PublicObsKey, Vec<&mut ChildOutcomeSpec>>::new();
            for (_, specs) in res.cell_outcomes.iter_mut().flatten() {
                for sp in specs {
                    if let Some(key) = sp.pub_key {
                        groups.entry(key).or_default().push(sp);
                    }
                }
            }
            for entries in groups.into_values() {
                intern_folded_child(&mut nodes, &mut leaf_width, cfg.max_depth, child_depth, entries, nid);
            }

            let mut node_cells = Vec::with_capacity(res.cell_outcomes.len());
            for w_cells in res.cell_outcomes {
                let mut edges_for_w = Vec::with_capacity(w_cells.len());
                for (dropped, specs) in w_cells {
                    let mut cell = CellEdges {
                        q: 0.0,
                        covered: (1.0 - dropped).max(0.0),
                        lo: 0.0,
                        hi: dropped,
                        edges: Vec::new(),
                        opens_hidden,
                    };
                    for sp in specs {
                        let exact = if sp.sound_exact { sp.prob } else { 0.0 };
                        cell.hi += sp.prob - exact;
                        let child = if sp.is_terminal || child_depth >= cfg.max_depth {
                            None
                        } else if sp.pub_key.is_some() {
                            sp.folded_child
                        } else {
                            Some((
                                intern_open_child(
                                    &mut nodes,
                                    &mut leaf_width,
                                    cfg.max_depth,
                                    &mut open_intern,
                                    child_depth,
                                    &sp,
                                    nid,
                                ),
                                0,
                            ))
                        };
                        if let Some((child, local)) = child {
                            if let Some(edge) = cell
                                .edges
                                .iter_mut()
                                .find(|e| e.child == child && e.local == local)
                            {
                                edge.prob += sp.prob;
                                edge.exact_prob += exact;
                            } else {
                                cell.edges.push(Edge {
                                    child,
                                    local,
                                    prob: sp.prob,
                                    exact_prob: exact,
                                });
                            }
                        } else {
                            cell.q += sp.prob * sp.leaf_q;
                            if !opens_hidden || sp.state.winner() != Winner::Ongoing {
                                cell.lo += exact * sp.leaf_lo;
                            }
                            cell.hi += exact * sp.leaf_hi;
                        }
                    }
                    edges_for_w.push(cell);
                }
                node_cells.push(edges_for_w);
            }

            {
                let nd = &mut nodes[nid as usize];
                nd.cells = node_cells;
                nd.expanded = true;
            }
            leaf_width[nid as usize] = 0.0;
            if (depth as usize) < expanded_by_depth.len() {
                expanded_by_depth[depth as usize].push(nid);
            }
            depth_exp_counts[(depth as usize).min(12)] += 1;
            nodes_expanded += 1;
            dirty_by_depth.entry(depth).or_default().push(nid);
        }

        // Update each ancestor once, deepest first.
        while let Some((_, mut ids)) = dirty_by_depth.pop_last() {
            ids.sort_unstable();
            ids.dedup();
            for nid in ids {
                nodes[nid as usize].visits = nodes[nid as usize].visits.saturating_add(1);
                recompute_expanded_node(&mut nodes, nid);
                for &pid in &nodes[nid as usize].parents {
                    let pd = nodes[pid as usize].depth;
                    dirty_by_depth.entry(pd).or_default().push(pid);
                }
            }
        }
    }

    let root = &nodes[0];
    let pol = root.row_strat[..root_m].to_vec();
    let act_q = root.row_ev[..root_m].to_vec();
    let sec = root.row_security[..root_m].to_vec();
    let (chosen, play_pol) = select_root_action(
        root_own_slice,
        &pol,
        &sec,
        root.q_val,
        cfg.mix_margin,
        cfg.mix_prob_floor,
        seed,
    );

    SearchResult {
        own_actions: root_own_slice.to_vec(),
        policy: pol,
        play_policy: play_pol,
        chosen_action: chosen,
        value: root.q_val,
        v_lo: root.v_lo,
        v_hi: root.v_hi,
        action_q: act_q,
        action_security: sec,
        nodes_expanded,
        total_nodes: nodes.len(),
        waves,
        max_depth_reached,
        leaf_evals,
        depth_exp_counts,
        used_bound_solver: false,
        cert_hits,
        threads_stats: threads::stats(),
        opp_world_policies: Vec::new(),
    }
}

fn make_leaf_node(
    depth: u16,
    worlds: Vec<LocalWorld>,
    states: Vec<BattleState>,
    parents: Vec<u32>,
) -> DagNode {
    DagNode {
        depth,
        v_lo: worlds.iter().map(|w| w.weight * w.lo).sum(),
        v_hi: worlds.iter().map(|w| w.weight * w.hi).sum(),
        worlds,
        states,
        m: 0,
        expanded: false,
        is_terminal: false,
        visits: 0,
        q_val: 0.5,
        row_strat: [0.0; MAX_MAT],
        row_ev: [0.0; MAX_MAT],
        row_security: [0.0; MAX_MAT],
        col_strats: Vec::new(),
        cells: Vec::new(),
        parents,
    }
}

impl ChildOutcomeSpec {
    fn local_world(&self, weight: f64) -> LocalWorld {
        LocalWorld {
            id: self.world_id,
            weight,
            q: self.leaf_q,
            lo: self.leaf_lo,
            hi: self.leaf_hi,
        }
    }
}

fn intern_folded_child(
    nodes: &mut Vec<DagNode>,
    leaf_width: &mut Vec<f64>,
    max_depth: u16,
    depth: u16,
    mut entries: Vec<&mut ChildOutcomeSpec>,
    parent: u32,
) {
    // One particle can produce indistinguishable states (e.g. pending
    // moves during Baton Pass). Back up each under the shared policy.
    let cid = nodes.len() as u32;
    let capacity = entries.len().min(MAX_BAYES_WORLDS);
    let mut worlds: Vec<LocalWorld> = Vec::with_capacity(capacity);
    let mut states = Vec::with_capacity(capacity);
    for sp in &mut entries {
        let mass = sp.world_weight * sp.prob;
        let local = worlds
            .iter()
            .zip(&states)
            .position(|(w, state)| w.id == sp.world_id && *state == sp.state);
        let idx = if let Some(i) = local {
            worlds[i].weight += mass;
            i
        } else {
            // Leave the entire observation at the evaluation frontier if
            // it cannot fit in a single LP. Splitting it leaks hidden draws.
            if worlds.len() == MAX_BAYES_WORLDS {
                for entry in entries {
                    entry.folded_child = None;
                }
                return;
            }
            states.push(sp.state);
            worlds.push(sp.local_world(mass));
            worlds.len() - 1
        };
        sp.folded_child = Some((cid, idx));
    }
    let sum: f64 = worlds.iter().map(|w| w.weight).sum();
    let uniform = 1.0 / worlds.len() as f64;
    for w in &mut worlds {
        w.weight = if sum > 0.0 { w.weight / sum } else { uniform };
    }
    let nd = make_leaf_node(depth, worlds, states, vec![parent]);
    let w = if depth < max_depth && !nd.is_terminal {
        (nd.v_hi - nd.v_lo).max(0.0)
    } else {
        0.0
    };
    nodes.push(nd);
    leaf_width.push(w);
}

fn intern_open_child(
    nodes: &mut Vec<DagNode>,
    leaf_width: &mut Vec<f64>,
    max_depth: u16,
    open_intern: &mut HashMap<(u16, u8, u64), u32>,
    depth: u16,
    sp: &ChildOutcomeSpec,
    parent: u32,
) -> u32 {
    let key = (depth, sp.world_id, sp.state.state_key());
    if let Some(&cid) = open_intern.get(&key) {
        if !nodes[cid as usize].parents.contains(&parent) {
            nodes[cid as usize].parents.push(parent);
        }
        return cid;
    }
    let cid = nodes.len() as u32;
    let nd = make_leaf_node(
        depth,
        vec![sp.local_world(1.0)],
        vec![sp.state],
        vec![parent],
    );
    let w = if depth < max_depth && !nd.is_terminal {
        (nd.v_hi - nd.v_lo).max(0.0)
    } else {
        0.0
    };
    nodes.push(nd);
    leaf_width.push(w);
    open_intern.insert(key, cid);
    cid
}

/// Back up each concrete continuation under the shared Bayesian strategy.
fn recompute_expanded_node(nodes: &mut [DagNode], nid: u32) {
    let nw = nodes[nid as usize].worlds.len();
    let m = nodes[nid as usize].m;

    let mut q_wp: Vec<WorldPayoff> = Vec::with_capacity(nw);
    let mut lo_mats: Vec<([[f64; MAX_MAT]; MAX_MAT], usize)> = Vec::with_capacity(nw);
    let mut hi_mats: Vec<([[f64; MAX_MAT]; MAX_MAT], usize)> = Vec::with_capacity(nw);

    for lw in 0..nw {
        let w = nodes[nid as usize].worlds[lw].weight;
        let n_opp = nodes[nid as usize].cells[lw].len() / m;
        let mut qm = [[0.5f64; MAX_MAT]; MAX_MAT];
        let mut lom = [[0.0f64; MAX_MAT]; MAX_MAT];
        let mut him = [[1.0f64; MAX_MAT]; MAX_MAT];

        for i in 0..m {
            for j in 0..n_opp {
                let cell = &nodes[nid as usize].cells[lw][i * n_opp + j];
                let (mut q_acc, mut lo_acc, mut hi_acc) = (cell.q, cell.lo, cell.hi);
                for edge in &cell.edges {
                    let child = &nodes[edge.child as usize].worlds[edge.local];
                    q_acc += edge.prob * child.q;
                    if !cell.opens_hidden {
                        lo_acc += edge.exact_prob * child.lo;
                    }
                    hi_acc += edge.exact_prob * child.hi;
                }
                let lo_c = lo_acc.clamp(0.0, 1.0);
                let hi_c = hi_acc.clamp(lo_c, 1.0);
                lom[i][j] = lo_c;
                him[i][j] = hi_c;
                let q_raw = if cell.covered > 1e-12 {
                    q_acc / cell.covered
                } else {
                    0.5
                };
                qm[i][j] = q_raw.clamp(lo_c, hi_c);
            }
        }
        q_wp.push(WorldPayoff {
            weight: w,
            n: n_opp,
            payoff: qm,
        });
        lo_mats.push((lom, n_opp));
        hi_mats.push((him, n_opp));
    }

    let sol = solve_bayesian_game(&q_wp, m);

    let nd = &mut nodes[nid as usize];
    let mut upper_rows = [0.0; MAX_MAT];
    let mut lower = 0.0;
    for (lw, world) in nd.worlds.iter_mut().enumerate() {
        let (lom, n) = &lo_mats[lw];
        let him = &hi_mats[lw].0;
        // The informed opponent can choose a different reply in each world.
        let mut lo: f64 = 1.0;
        for j in 0..*n {
            let ev = (0..m).map(|i| sol.row_strat[i] * lom[i][j]).sum();
            lo = lo.min(ev);
        }
        // Back up a separate ceiling per world. The tighter node ceiling
        // uses the same row across worlds, so maximize after weighting.
        let mut hi: f64 = 0.0;
        for i in 0..m {
            let ev: f64 = (0..*n).map(|j| him[i][j] * sol.col_strats[lw][j]).sum();
            hi = hi.max(ev);
            upper_rows[i] += world.weight * ev;
        }
        world.q = sol.world_vals[lw];
        world.lo = lo.clamp(0.0, 1.0);
        world.hi = hi.clamp(world.lo, 1.0);
        lower += world.weight * world.lo;
    }
    nd.row_strat = sol.row_strat;
    nd.row_ev = sol.row_ev;
    nd.row_security = sol.row_security;
    nd.col_strats = sol.col_strats;
    nd.v_lo = lower.clamp(0.0, 1.0);
    nd.v_hi = upper_rows[..m]
        .iter()
        .copied()
        .fold(0.0, f64::max)
        .clamp(nd.v_lo, 1.0);
    nd.q_val = sol.value.clamp(nd.v_lo, nd.v_hi);
    nd.is_terminal = nd.v_hi - nd.v_lo <= 1e-9;
}

#[derive(Default)]
struct FrontierScratch {
    reach: Vec<f64>,
    touched: Vec<u32>,
    cands: Vec<(f64, u32)>,
}

/// Global topological reach-probability frontier selection (`O(expanded)` incremental pass).
///
/// Propagates exact cumulative reach probability `reach[u]` from the root down the acyclic
/// expanded layers (`0..max_depth`), then picks the top `limit` unexpanded non-terminal frontier
/// nodes globally by `reach[u] * (v_hi - v_lo)`. Deterministic (`0-ULP` tie-break by node ID).
fn select_frontier(
    nodes: &[DagNode],
    expanded_by_depth: &[Vec<u32>],
    leaf_width: &[f64],
    max_depth: u16,
    depth_gamma: f64,
    scratch: &mut FrontierScratch,
    batch: &mut Vec<u32>,
    limit: usize,
) {
    if nodes.is_empty() || limit == 0 {
        return;
    }
    let root = &nodes[0];
    if root.is_terminal || root.depth >= max_depth {
        return;
    }
    if !root.expanded {
        batch.push(0);
        return;
    }

    let n_nodes = nodes.len();
    if scratch.reach.len() < n_nodes {
        scratch.reach.resize(n_nodes, 0.0);
    }
    scratch.touched.clear();
    scratch.cands.clear();

    scratch.reach[0] = 1.0;
    scratch.touched.push(0);

    let gamma = depth_gamma.clamp(0.05, 1.0);
    for layer in expanded_by_depth {
        for &nid in layer {
            let r_raw = scratch.reach[nid as usize];
            if r_raw <= 0.0 {
                continue;
            }
            let nd = &nodes[nid as usize];
            if nd.is_terminal {
                continue;
            }
            let r_parent = if nd.depth > 0 { r_raw * gamma } else { r_raw };
            let m = nd.m;
            if m == 0 {
                continue;
            }
            // Retain exploration mass even on rows outside equilibrium support.
            let max_sec = nd.row_security[..m]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sm = [0.0f64; MAX_MAT];
            let mut sm_sum = 0.0;
            for i in 0..m {
                sm[i] = ((nd.row_security[i] - max_sec) / 0.08).exp();
                sm_sum += sm[i];
            }
            let mut p_exp = [0.0f64; MAX_MAT];
            for i in 0..m {
                p_exp[i] =
                    0.80 * nd.row_strat[i] + 0.15 * (sm[i] / sm_sum.max(1e-30)) + 0.05 / (m as f64);
            }

            for lw in 0..nd.worlds.len() {
                let w_k = nd.worlds[lw].weight;
                let n_opp = nd.cells[lw].len() / m;
                for i in 0..m {
                    let rp_i = r_parent * w_k * p_exp[i];
                    for j in 0..n_opp {
                        let q_exp = 0.85 * nd.col_strats[lw][j] + 0.15 / (n_opp as f64);
                        let cell_r = rp_i * q_exp;
                        if cell_r <= 0.0 {
                            continue;
                        }
                        let cell = &nd.cells[lw][i * n_opp + j];
                        for edge in &cell.edges {
                            let cid = edge.child as usize;
                            if scratch.reach[cid] == 0.0 {
                                scratch.touched.push(edge.child);
                            }
                            scratch.reach[cid] += cell_r * edge.prob;
                        }
                    }
                }
            }
        }
    }

    for &uid in &scratch.touched {
        let u = uid as usize;
        let r = scratch.reach[u];
        scratch.reach[u] = 0.0;
        let w = leaf_width[u];
        if w > 1e-9 && r > 0.0 {
            scratch.cands.push((r * w, uid));
        }
    }

    let cmp = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    if scratch.cands.len() > limit {
        scratch.cands.select_nth_unstable_by(limit, cmp);
        scratch.cands.truncate(limit);
    }
    scratch.cands.sort_unstable_by(cmp);
    for &(_, cid) in &scratch.cands {
        batch.push(cid);
    }
}
