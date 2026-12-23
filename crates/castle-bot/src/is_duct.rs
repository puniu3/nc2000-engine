//! `64 B`-native Information-Set Decoupled UCT (`IS-DUCT`) for First-Half (`3v3 / 3v2 / 2v2`)
//! search (`ARCHITECTURE.md §5 S4a`, `AGENTS.md` P1/P3).
//!
//! Design:
//! - **Single public information-set root**: one global own-action UCB1 table aggregated across
//!   all `K` worlds (`zero` root strategy fusion), paired with per-world opponent UCB1 tables.
//! - **i.i.d. world sampling**: each simulation draws world `k ~ root_weights` independently
//!   (`P3.3` trap guard — avoids UCB1 phase-locking from periodic world cycling).
//! - Each world has independent interior nodes. Statistics may share HP buckets,
//!   but positions eligible for certification always use exact state keys.
//! - Interior nodes cache action masks and optional PUCT priors on expansion.

use std::cell::RefCell;
use std::sync::Arc;

use gen2_castle_engine::dex_data::{ITEM_NONE, MOVE_NONE};
use gen2_castle_engine::obs::ObsSink;
use gen2_castle_engine::state::{vol_flag, Phase, Winner};
use gen2_castle_engine::{
    legal_actions, step, step_noop, Action, BattleRng, BattleState, BattleStatic, FastRng,
};

use crate::bayesian_lp::{solve_bayesian_game, WorldPayoff};
use crate::belief_dag::{
    eval_leaf_pov_ctx, extract_actions, is_normal_1v1, prepare_root, search_prepared,
    try_solve_1v1_endgame_root, BeliefDagConfig, LeafKind, OppWorldPolicy, SearchResult,
    SearchRoot,
};
use crate::mask::{extract_interior_actions, extract_public_root_actions};
use crate::cert::{certify_position, Cert};
use crate::cf_v8::CfV8WorldLut;
use crate::endgame_root::{
    cmp_visits_then_mean, reply_risk_and_mistake_ev, EndgameRegime, EndgameRootStats, SimEndSummary,
};
use crate::interior_policy::policy_priors_both_u16;
use crate::leaf_net::{
    get_global_vnet_alt_arc, get_global_vnet_arc, VnetWeights,
    VnetWorldLut,
};
use crate::nash::MAX_MAT;
use crate::physics::PhysicsWorldLut;
use crate::root_do::{
    apportion_wave_iters, build_world_shards, OppBrWorldDelta, PolishWorldDelta, RootDoConfig,
    RootDoOracle, RootDoResult, RootDoWaveCmd, RootDoWaveDelta, SteppedRootDo, WorldShardPlan,
};
use crate::threads;
use crate::world_builder::{WorldParticle, WorldSet};
use serde::{Deserialize, Serialize};

/// Configuration for `64 B`-native `IS-DUCT`.
#[derive(Clone, Copy, Debug)]
pub struct IsDuctConfig {
    /// Total number of decoupled UCT simulations per decision.
    pub iterations: u32,
    /// UCB1 exploration constant (default `0.40`, matching Gen 2 Castle tuned baseline).
    pub ucb_c: f64,
    /// Maximum rollout depth in plies before evaluating the leaf.
    pub max_depth: u16,
    /// Hard transposition-table node cap to bound memory under high budgets.
    pub max_tt_nodes: usize,
    /// Leaf evaluator selection.
    pub leaf_kind: LeafKind,
    /// Enable `O(1)` zero-false-positive `cert` checks at `min_alive == 1`.
    pub enable_cert: bool,
    /// Apply the interior action filter after the root.
    pub enable_interior_noop_mask: bool,
    /// Enable 1v1 endgame search. Hidden matchups share the first continuation decision.
    pub bound_work_budget: u32,
    /// When LP mixing is inactive, mix supported actions within this value
    /// margin of the best supported action. A nonpositive margin picks by visits.
    pub mix_margin: f64,
    /// Minimum root visit-share floor to participate in `mix_margin` mixing.
    pub mix_prob_floor: f64,
    /// HP bucket count for search statistics. Zero disables bucketing.
    /// Proofs and action eligibility retain their exact HP boundaries.
    pub hp_buckets: u16,
    /// Enable fast `O(1)` `VnetWorldLut`-powered interior PUCT priors (`depth >= 1`).
    pub use_interior_puct: bool,
    /// Interior PUCT exploration constant (default `1.0`).
    pub puct_c: f64,
    /// Interior PUCT FPU reduction relative to node mean reward (default `0.09`).
    pub puct_fpu_red: f64,
    /// Use the Bayesian game solution to guide root visits and mixing.
    pub use_root_bayes_lp: bool,
    /// Minimum LP equilibrium gain over pure `best_i` security to mix at the root.
    pub root_lp_mix_margin: f64,
    /// Delegate multi-world normal `1v1` roots to `BeliefDag(d_fold=1)` (`2bcb8e2`).
    /// When `false`, only exact closed `1v1` roots return early and unclosed roots stay in `IS-DUCT`.
    pub delegate_1v1_to_dag: bool,
    /// Use `52d4fcf` Root Bayesian LP (`prior_n=4.0`, full joint counts, all cols, no `0.92` cap).
    pub root_lp_v1: bool,
    /// Keep HP-bucketed `search_key` active at `min_alive == 1` while checking exact `certify_position`
    /// directly before TT probe (never caching `TT_CERT_*` into bucketed slots).
    pub bucket_cert_states: bool,
    /// Fold own Depth-1 action statistics across worlds emitting the same Turn-1 public observation
    /// (`d_fold = 1` InfoSet sharing inside `IS-DUCT`, eliminating Depth-1 PIMC strategy fusion).
    pub use_d1_infoset: bool,
    /// Safe-only early-stopping checkpoint interval in simulations (`0` = disabled / fixed budget).
    /// Stops strictly when the current visit leader is mathematically un-overtakable within the
    /// remaining budget (and guaranteed not to trigger root Bayesian LP mixing), guaranteeing the
    /// exact same `chosen_action` as running the full iteration budget.
    pub early_stop_interval: u32,
    /// Deprecated heuristic early-stop Q-gap threshold (retained for config compatibility; ignored
    /// by provably safe early stopping).
    pub early_stop_min_gap: f64,
    /// Enable slice-invariant Bayesian Root Double-Oracle (`SteppedRootDo`, `Stage C2`).
    /// Certifies pure-Nash `1×1` boards at ~1/3 budget and dynamically expands `2×2..|A|×|B|`
    /// subgames with exact Bayesian LP + 32-sample Bootstrap LCB mixing gate.
    pub use_root_do: bool,
    /// Enable `EndgameRootStats` (`FastWin` / `SafeWin` / `ComebackLoss`) post-search regime
    /// protection on fixed-budget `IS-DUCT` and `LegacyAdaptive` forced-switch roots.
    pub use_endgame_root: bool,
    /// Diagnostic switch to force single-threaded `SteppedRootDo` even when `threads > 1`
    /// (used for paired CRN parity audits against parallel world-partitioned `SteppedRootDo`).
    pub force_serial_root_do: bool,
}

impl Default for IsDuctConfig {
    fn default() -> Self {
        Self {
            iterations: 18_000,
            ucb_c: 0.40,
            max_depth: 64,
            max_tt_nodes: 65_536,
            leaf_kind: LeafKind::Vnet,
            enable_cert: true,
            enable_interior_noop_mask: true,
            bound_work_budget: 16_000,
            mix_margin: 0.0,
            mix_prob_floor: 0.05,
            hp_buckets: 16,
            use_interior_puct: true,
            puct_c: 1.0,
            puct_fpu_red: 0.09,
            use_root_bayes_lp: true,
            root_lp_mix_margin: 0.02,
            delegate_1v1_to_dag: true,
            root_lp_v1: false,
            bucket_cert_states: true,
            use_d1_infoset: false,
            early_stop_interval: 0,
            early_stop_min_gap: 0.010,
            use_root_do: false,
            use_endgame_root: true,
            force_serial_root_do: false,
        }
    }
}

/// Sentinel values stored in flat 64-byte cache-line 5-way `DuctTt`:
/// - `< TT_CERT_DRAW`: index into `nodes: Vec<DuctNode>` (expanded interior node; already known `Cert::Unknown`)
/// - `TT_CERT_DRAW`: proven `Cert::Draw` (0.5)
/// - `TT_CERT_LOSS`: proven loss for `own` (0.0)
/// - `TT_CERT_WIN`: proven win for `own` (1.0)
/// - `TT_SEEN`: visited once (already known `Cert::Unknown`); promoted to `DuctNode` only on 2nd visit!
/// - `TT_EMPTY`: empty slot
const TT_CERT_DRAW: u32 = u32::MAX - 5;
const TT_CERT_LOSS: u32 = u32::MAX - 4;
const TT_CERT_WIN: u32 = u32::MAX - 3;
const TT_SEEN_2: u32 = u32::MAX - 2;
const TT_SEEN: u32 = u32::MAX - 1;
const TT_EMPTY: u32 = u32::MAX;
const TT_WAYS: usize = 5;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct TtBucket {
    keys: [u64; TT_WAYS],
    vals: [u32; TT_WAYS],
    gen: u32,
}

const _: () = {
    assert!(std::mem::size_of::<TtBucket>() == 64);
    assert!(std::mem::align_of::<TtBucket>() == 64);
};

impl TtBucket {
    const EMPTY: Self = Self {
        keys: [0; TT_WAYS],
        vals: [TT_EMPTY; TT_WAYS],
        gen: 0,
    };
}

/// Flat 64-byte cache-line 5-way open-addressed transposition table (`P1`) with `O(1)`
/// generation-tagged clear (using the 4-byte padding word in `TtBucket`, zero extra RAM).
struct DuctTt {
    buckets: Vec<TtBucket>,
    mask: usize,
    len: usize,
    gen: u32,
}

impl DuctTt {
    fn with_capacity(entries: usize) -> Self {
        let need_buckets = ((entries.saturating_mul(4) / 3).saturating_add(TT_WAYS - 1) / TT_WAYS)
            .max(64)
            .next_power_of_two();
        Self {
            buckets: vec![TtBucket::EMPTY; need_buckets],
            mask: need_buckets - 1,
            len: 0,
            gen: 1,
        }
    }

    #[inline(always)]
    fn bucket_idx(key: u64, mask: usize) -> usize {
        let h = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        ((h >> 32) as usize) & mask
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.len = 0;
            self.gen = self.gen.wrapping_add(1);
            if self.gen == 0 {
                for b in &mut self.buckets {
                    b.gen = 0;
                    b.vals = [TT_EMPTY; TT_WAYS];
                }
                self.gen = 1;
            }
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[cold]
    fn grow(&mut self) {
        let new_len = self.buckets.len() * 2;
        let old = std::mem::replace(&mut self.buckets, vec![TtBucket::EMPTY; new_len]);
        self.mask = new_len - 1;
        let cur_gen = self.gen;
        for bucket in old {
            if bucket.gen != cur_gen {
                continue;
            }
            for j in 0..TT_WAYS {
                let value = bucket.vals[j];
                if value == TT_EMPTY {
                    break;
                }
                let key = bucket.keys[j];
                let (b, slot) = self.find_slot(key);
                let dst = &mut self.buckets[b];
                if dst.gen != cur_gen {
                    dst.gen = cur_gen;
                    dst.vals = [TT_EMPTY; TT_WAYS];
                }
                dst.keys[slot] = key;
                dst.vals[slot] = value;
            }
        }
    }

    // Slots are filled in order without deletion. The first stale bucket or empty slot
    // terminates the lookup and is also the insertion point on a miss.
    #[inline(always)]
    fn find_slot(&self, key: u64) -> (usize, usize) {
        let mut bi = Self::bucket_idx(key, self.mask);
        let cur_gen = self.gen;
        loop {
            let b = &self.buckets[bi];
            if b.gen != cur_gen {
                return (bi, 0);
            }
            for j in 0..TT_WAYS {
                if b.vals[j] == TT_EMPTY || b.keys[j] == key {
                    return (bi, j);
                }
            }
            bi = (bi + 1) & self.mask;
        }
    }

    #[inline]
    fn entry(&mut self, key: u64, limit: usize) -> Entry<'_> {
        let cur_gen = self.gen;
        let (mut bi, mut j) = self.find_slot(key);
        if self.buckets[bi].gen == cur_gen && self.buckets[bi].vals[j] != TT_EMPTY {
            return Entry::Occupied(&mut self.buckets[bi].vals[j]);
        }
        if self.len >= limit {
            return Entry::Vacant(None);
        }
        if (self.len + 1) * 4 > self.buckets.len() * TT_WAYS * 3 {
            self.grow();
            (bi, j) = self.find_slot(key);
        }
        self.len += 1;
        let b = &mut self.buckets[bi];
        if b.gen != cur_gen {
            b.gen = cur_gen;
            b.vals = [TT_EMPTY; TT_WAYS];
            j = 0;
        }
        b.keys[j] = key;
        b.vals[j] = TT_SEEN;
        Entry::Vacant(Some(&mut b.vals[j]))
    }
}

enum Entry<'a> {
    Occupied(&'a mut u32),
    Vacant(Option<&'a mut u32>),
}

/// Precomputed `1.0 / (k as f32)` for `k in 1..256` (eliminates `fdiv` & `f64` casts in `select_puct_compact`).
const INV_U32_F32: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = 1.0 / (i as f32);
        i += 1;
    }
    t
};

/// Each node stores both action lists inline. Counts must exceed 65,535 visits.
#[derive(Clone, Copy)]
struct DuctNode {
    own_acts: [Action; MAX_MAT],
    opp_acts: [Action; MAX_MAT],
    m: u8,
    n: u8,
    visits: u32,
    w_sum: f32,
    own_n: [u32; MAX_MAT],
    opp_n: [u32; MAX_MAT],
    own_w: [f32; MAX_MAT],
    opp_w: [f32; MAX_MAT],
    own_prior: [u16; MAX_MAT],
    opp_prior: [u16; MAX_MAT],
}

impl DuctNode {
    #[inline]
    fn new(
        own_acts: [Action; MAX_MAT],
        m: usize,
        opp_acts: [Action; MAX_MAT],
        n: usize,
        own_prior: [u16; MAX_MAT],
        opp_prior: [u16; MAX_MAT],
    ) -> Self {
        Self {
            own_acts,
            opp_acts,
            m: m as u8,
            n: n as u8,
            visits: 0,
            w_sum: 0.0,
            own_n: [0; MAX_MAT],
            opp_n: [0; MAX_MAT],
            own_w: [0.0; MAX_MAT],
            opp_w: [0.0; MAX_MAT],
            own_prior,
            opp_prior,
        }
    }
}

/// Compact shared Depth-1 own-action InfoSet node (`64 B`-friendly, zero opponent hidden info).
#[derive(Clone, Copy)]
struct D1OwnNode {
    own_acts: [Action; MAX_MAT],
    m: u8,
    visits: u32,
    w_sum: f32,
    own_n: [u32; MAX_MAT],
    own_w: [f32; MAX_MAT],
    own_prior: [u16; MAX_MAT],
}

impl D1OwnNode {
    #[inline]
    fn new(own_acts: [Action; MAX_MAT], m: usize, own_prior: [u16; MAX_MAT]) -> Self {
        Self {
            own_acts,
            m: m as u8,
            visits: 0,
            w_sum: 0.0,
            own_n: [0; MAX_MAT],
            own_w: [0.0; MAX_MAT],
            own_prior,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct D1TurnObs {
    opp_move_id: u8,
    opp_item_id: u8,
    opp_switched_species: u8,
    opp_fainted_species: u8,
    first_mover: u8,
    crit_mask: u8,
}

struct D1ObsRecorder<'a> {
    info: &'a BattleStatic,
    own_side: usize,
    obs: D1TurnObs,
}

impl<'a> D1ObsRecorder<'a> {
    #[inline(always)]
    fn new(info: &'a BattleStatic, own_side: usize) -> Self {
        Self {
            info,
            own_side: own_side & 1,
            obs: D1TurnObs::default(),
        }
    }
}

impl<'a> ObsSink for D1ObsRecorder<'a> {
    #[inline(always)]
    fn on_switch(&mut self, side: usize, slot: usize) {
        if side != self.own_side {
            self.obs.opp_switched_species = self.info.mon(side, slot).species;
        }
    }

    #[inline(always)]
    fn on_move(&mut self, side: usize, move_id: u8) {
        if self.obs.first_mover == 0 {
            self.obs.first_mover = if side == self.own_side { 1 } else { 2 };
        }
        if side != self.own_side && self.obs.opp_move_id == MOVE_NONE {
            self.obs.opp_move_id = move_id;
        }
    }

    #[inline(always)]
    fn on_damage(&mut self, target_side: usize, _dmg: u16, crit: bool) {
        if crit {
            let bit = if target_side == self.own_side { 1 } else { 2 };
            self.obs.crit_mask |= bit;
        }
    }

    #[inline(always)]
    fn on_item_trigger(&mut self, side: usize, item_id: u8) {
        if side != self.own_side && self.obs.opp_item_id == ITEM_NONE {
            self.obs.opp_item_id = item_id;
        }
    }

    #[inline(always)]
    fn on_faint(&mut self, side: usize, slot: usize) {
        if side != self.own_side {
            self.obs.opp_fainted_species = self.info.mon(side, slot).species;
        }
    }
}

#[inline(always)]
fn quantize_pub_hp(hp: u16, max_hp: u16, max_hp_recip32: u32, hp_buckets: u16) -> u16 {
    if hp_buckets == 0 {
        return hp;
    }
    let max = max_hp.max(1);
    let scale = (max_hp_recip32 as u64) * (hp_buckets as u64);
    let bucket = if hp >= max {
        hp_buckets
    } else {
        ((hp as u64 * scale) >> 32) as u16
    };
    let band = (hp != 0) as u16 + (hp > max / 4) as u16 + (hp > max / 2) as u16;
    bucket + band
}

#[inline(always)]
fn mix_d1_u64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn fold_d1_u64(h: &mut u64, v: u64) {
    *h = mix_d1_u64(h.wrapping_add(v.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
}

/// Strictly public Turn-1 observation hash for Depth-1 InfoSet folding (`zero` opponent hidden info).
#[inline]
fn compute_d1_public_key(
    root_own_act: Action,
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    pub_obs: D1TurnObs,
    max_hp: &[[u16; 3]; 2],
    max_hp_recip: &[[u32; 3]; 2],
    hp_buckets: u16,
) -> u64 {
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
    let mut h = 0x243F_6A88_85A3_08D3u64
        ^ (root_own_act.0 as u64)
        ^ (own_legal_mask << 16);

    // 1. Own full visible party state (excludes hidden `sleep_turns` / `confusion_turns` / `encore_turns`)
    for slot in 0..3 {
        let m = mons[own][slot];
        let qhp = quantize_pub_hp(
            m.hp(),
            max_hp[own][slot],
            max_hp_recip[own][slot],
            hp_buckets,
        ) as u64;
        let st_raw = m.status_raw() as u64;
        let pp_u32 = u32::from_le_bytes(m.pp) as u64;
        let item_id = st.mon_item(info, own, slot) as u64;
        let packed = qhp | (st_raw << 10) | (pp_u32 << 16) | (item_id << 48);
        fold_d1_u64(&mut h, packed ^ ((slot as u64 + 1) << 56));
    }
    let own_vol_pub = ((active_vol[own] & !0x3Fu32) as u64)
        | u64::from(st.confusion_turns(own) > 0)
        | (u64::from(st.encore_turns(own) > 0) << 1);
    fold_d1_u64(&mut h, (boosts_tc[own] as u64) | (own_vol_pub << 32));
    fold_d1_u64(
        &mut h,
        (side_ctrl[own] as u64) | (u64::from(sub_hp[own] > 0) << 16),
    );

    // 2. Opponent active mon strictly public visible state (excludes hidden bench/moves/item/DVs/active_idx)
    let opp_act = st.active_idx(opp);
    let opp_spec = info.mon(opp, opp_act);
    let opp_dyn = mons[opp][opp_act];
    let opp_qhp = quantize_pub_hp(
        opp_dyn.hp(),
        max_hp[opp][opp_act],
        max_hp_recip[opp][opp_act],
        hp_buckets,
    ) as u64;
    let opp_id_pub = (opp_spec.species as u64)
        | ((opp_spec.level() as u64) << 8)
        | ((opp_spec.gender() as u64) << 16)
        | (opp_qhp << 24)
        | ((opp_spec.max_hp() as u64) << 34)
        | ((opp_dyn.status_raw() as u64) << 44)
        | ((st.alive_count(opp) as u64) << 48)
        | (u64::from(sub_hp[opp] > 0) << 56);
    fold_d1_u64(&mut h, opp_id_pub);

    let opp_sctrl_pub = (side_ctrl[opp] & !0x3u16) as u64;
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
    fold_d1_u64(&mut h, (boosts_tc[opp] as u64) | (opp_sctrl_pub << 32));
    fold_d1_u64(&mut h, opp_vol_pub);

    // 3. Global public field & Turn-1 public events
    let field_pub = (((items_field >> 18) & 0x1F) as u64) | ((((items_field >> 28) & 0xF) as u64) << 5);
    let global_pub = (turn_phase_win as u64) | (field_pub << 16);
    let ev_pub = (pub_obs.opp_move_id as u64)
        | ((pub_obs.opp_item_id as u64) << 8)
        | ((pub_obs.opp_switched_species as u64) << 16)
        | ((pub_obs.opp_fainted_species as u64) << 24)
        | ((pub_obs.first_mover as u64) << 32)
        | ((pub_obs.crit_mask as u64) << 40);
    fold_d1_u64(&mut h, global_pub ^ ev_pub);
    h
}

struct RootShared {
    init_states: Vec<BattleState>,
    infos: Vec<BattleStatic>,
    root_weights: Vec<f64>,
    opp_picked: Vec<[usize; 3]>,
    cdf: Vec<f64>,
    world_luts: Vec<VnetWorldLut>,
    physics_luts: Vec<PhysicsWorldLut>,
    cf_luts: Vec<CfV8WorldLut>,
    world_max_hp: Vec<[[u16; 3]; 2]>,
    world_max_hp_recip: Vec<[[u32; 3]; 2]>,
    root_own_acts: [Action; MAX_MAT],
    root_m: usize,
    root_opp_acts: Vec<([Action; MAX_MAT], usize)>,
    vnet_w: Option<Arc<VnetWeights>>,
    own: usize,
    opp: usize,
    cfg: IsDuctConfig,
}

struct WorkerRootOut {
    root_own_n: [u32; MAX_MAT],
    root_own_w: [f64; MAX_MAT],
    root_opp_n: Vec<[u32; MAX_MAT]>,
    root_joint_n: Vec<[[u32; MAX_MAT]; MAX_MAT]>,
    root_joint_w: Vec<[[f64; MAX_MAT]; MAX_MAT]>,
    root_late_n: Vec<[[u32; MAX_MAT]; MAX_MAT]>,
    root_late_w: Vec<[[f64; MAX_MAT]; MAX_MAT]>,
    late_total: u32,
    tt_len: usize,
    max_depth_reached: u16,
    leaf_evals: usize,
    cert_hits: usize,
    depth_exp_counts: [u32; 13],
    iters_done: u32,
    early_stopped: bool,
    endgame: EndgameRootStats,
}

fn build_endgame_stats_for_shared(shared: &RootShared) -> EndgameRootStats {
    let k_cnt = shared.infos.len();
    let phys_refs: Vec<Option<&PhysicsWorldLut>> = (0..k_cnt)
        .map(|k| {
            shared
                .world_luts
                .get(k)
                .map(|l| &l.phys_lut)
                .or_else(|| shared.physics_luts.get(k))
        })
        .collect();
    EndgameRootStats::new(
        &shared.init_states,
        &shared.infos,
        &shared.root_weights,
        &phys_refs,
        shared.own,
        &shared.root_own_acts[..shared.root_m],
    )
}

fn build_opp_world_policies(
    shared: &RootShared,
    root_opp_n: &[[u32; MAX_MAT]],
) -> Vec<OppWorldPolicy> {
    let k_cnt = shared.infos.len();
    if k_cnt <= 1 || shared.init_states[0].phase() != Phase::Normal {
        return Vec::new();
    }
    let opp = shared.opp;
    let mut out = Vec::with_capacity(k_cnt);
    for k in 0..k_cnt {
        let (acts, n_acts) = shared.root_opp_acts[k];
        let visits = root_opp_n[k];
        let mut total_visits = 0u32;
        for j in 0..n_acts {
            total_visits = total_visits.saturating_add(visits[j]);
        }
        let act_pi = shared.init_states[k].active_idx(opp);
        let opp_spec = shared.infos[k].mon(opp, act_pi);
        out.push(OppWorldPolicy {
            opp_picked: shared.opp_picked[k],
            opp_active_moves: opp_spec.moves,
            opp_active_item: opp_spec.item,
            weight: shared.root_weights[k],
            total_visits,
            n_acts,
            acts,
            visits,
        });
    }
    out
}

fn solve_root_lp_helper(
    shared: &RootShared,
    r_own_n: &[u32; MAX_MAT],
    r_own_w: &[f64; MAX_MAT],
    r_opp_n: &[[u32; MAX_MAT]],
    r_jn: &[[[u32; MAX_MAT]; MAX_MAT]],
    r_jw: &[[[f64; MAX_MAT]; MAX_MAT]],
    r_ln: &[[[u32; MAX_MAT]; MAX_MAT]],
    r_lw: &[[[f64; MAX_MAT]; MAX_MAT]],
    late_tot: u32,
) -> crate::bayesian_lp::BayesianSolution {
    let root_m = shared.root_m;
    let k_cnt = shared.infos.len();
    let root_lp_v1 = shared.cfg.root_lp_v1;
    let use_late = !root_lp_v1 && late_tot >= 512;
    let prior_n = if root_lp_v1 { 4.0 } else { 12.0 };
    let mut own_q = [0.5f64; MAX_MAT];
    for i in 0..root_m {
        if use_late {
            let mut ln_i = 0u32;
            let mut lw_i = 0.0f64;
            for k in 0..k_cnt {
                let n_k = shared.root_opp_acts[k].1;
                for j in 0..n_k {
                    ln_i += r_ln[k][i][j];
                    lw_i += r_lw[k][i][j];
                }
            }
            if ln_i >= 8 {
                own_q[i] = (lw_i / (ln_i as f64)).clamp(0.0, 1.0);
                continue;
            }
        }
        if r_own_n[i] > 0 {
            own_q[i] = (r_own_w[i] / (r_own_n[i] as f64)).clamp(0.0, 1.0);
        }
    }
    let mut wps = Vec::with_capacity(k_cnt);
    for k in 0..k_cnt {
        let n_k = shared.root_opp_acts[k].1;
        let mut active_cols = [0usize; MAX_MAT];
        let mut n_cols = 0usize;
        if root_lp_v1 {
            for j in 0..n_k {
                active_cols[j] = j;
            }
            n_cols = n_k;
        } else {
            for j in 0..n_k {
                if r_opp_n[k][j] >= 8 {
                    active_cols[n_cols] = j;
                    n_cols += 1;
                }
            }
            if n_cols == 0 {
                for j in 0..n_k {
                    active_cols[j] = j;
                }
                n_cols = n_k;
            }
        }
        let mut pay = [[0.5f64; MAX_MAT]; MAX_MAT];
        for i in 0..root_m {
            for cj in 0..n_cols {
                let j = active_cols[cj];
                let (nij, wij) = if use_late && r_ln[k][i][j] > 0 {
                    (r_ln[k][i][j], r_lw[k][i][j])
                } else {
                    (r_jn[k][i][j], r_jw[k][i][j])
                };
                pay[i][cj] = if nij > 0 {
                    ((wij + prior_n * own_q[i]) / (nij as f64 + prior_n)).clamp(0.0, 1.0)
                } else {
                    own_q[i]
                };
            }
        }
        wps.push(WorldPayoff {
            weight: shared.root_weights[k],
            n: n_cols,
            payoff: pay,
        });
    }
    solve_bayesian_game(&wps, root_m)
}

/// Returns `true` iff the current root visit leader is mathematically guaranteed to remain
/// the final `chosen_action` under ANY outcome of the remaining `worker_iters - iters_done`
/// simulations (zero heuristic ratios, zero statistical SE tests, zero LP override risk).
#[inline]
fn is_leader_provably_safe(
    root_m: usize,
    r_own_n: &[u32; MAX_MAT],
    r_own_w: &[f64; MAX_MAT],
    iters_done: u32,
    worker_iters: u32,
    use_root_lp: bool,
    root_lp_v1: bool,
    mix_margin: f64,
) -> bool {
    if root_m <= 1 {
        return true;
    }
    if mix_margin > 0.0 || (use_root_lp && root_lp_v1) {
        return false;
    }
    let rem = worker_iters.saturating_sub(iters_done);
    let mut best_i = 0usize;
    let mut best_n = r_own_n[0];
    let mut best_w = r_own_w[0];
    for i in 1..root_m {
        if r_own_n[i] > best_n || (r_own_n[i] == best_n && r_own_w[i] > best_w) {
            best_i = i;
            best_n = r_own_n[i];
            best_w = r_own_w[i];
        }
    }
    let mut second_n = 0u32;
    for i in 0..root_m {
        if i != best_i && r_own_n[i] > second_n {
            second_n = r_own_n[i];
        }
    }
    // 1. Even if 100% of `rem` went to `second_i`, `second_n + rem < best_n`.
    if best_n <= second_n.saturating_add(rem) {
        return false;
    }
    // 2. With Bayesian Root LP (`!root_lp_v1`), LP is skipped iff `best_n / total > 0.92`.
    //    Requiring `best_n > 0.92 * worker_iters` guarantees LP cannot trigger at full budget
    //    either, so stopping early returns the exact same `chosen_action`.
    if use_root_lp && (best_n as u64).saturating_mul(100) <= (worker_iters as u64).saturating_mul(92)
    {
        return false;
    }
    true
}

fn run_is_duct_worker(
    shared: &RootShared,
    worker_iters: u32,
    worker_seed: u64,
    allow_elastic_break: bool,
    worker_early_stop_interval: u32,
) -> WorkerRootOut {
    #[cfg(target_arch = "x86_64")]
    if x86_has_hot_loop_isa() {
        return unsafe {
            run_is_duct_worker_avx2(
                shared,
                worker_iters,
                worker_seed,
                allow_elastic_break,
                worker_early_stop_interval,
            )
        };
    }
    run_is_duct_worker_impl(
        shared,
        worker_iters,
        worker_seed,
        allow_elastic_break,
        worker_early_stop_interval,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt,sse4.2")]
unsafe fn run_is_duct_worker_avx2(
    shared: &RootShared,
    worker_iters: u32,
    worker_seed: u64,
    allow_elastic_break: bool,
    worker_early_stop_interval: u32,
) -> WorkerRootOut {
    run_is_duct_worker_impl(
        shared,
        worker_iters,
        worker_seed,
        allow_elastic_break,
        worker_early_stop_interval,
    )
}

#[inline(always)]
fn run_is_duct_worker_impl(
    shared: &RootShared,
    worker_iters: u32,
    worker_seed: u64,
    allow_elastic_break: bool,
    worker_early_stop_interval: u32,
) -> WorkerRootOut {
    let cfg = &shared.cfg;
    let own = shared.own;
    let opp = shared.opp;
    let root_m = shared.root_m;
    let k_cnt = shared.infos.len();
    let hp_buckets = cfg.hp_buckets;
    let vnet_w_ref = shared.vnet_w.as_deref();
    let lp_warmup = (worker_iters / 12).clamp(256, 1024);
    let use_root_lp = cfg.use_root_bayes_lp && root_m > 1;
    let use_d1_fold = cfg.use_d1_infoset && k_cnt > 1;

    let mut root_own_n = [0u32; MAX_MAT];
    let mut root_own_w = [0.0f64; MAX_MAT];
    let mut root_opp_n = vec![[0u32; MAX_MAT]; k_cnt];
    let mut root_opp_w = vec![[0.0f64; MAX_MAT]; k_cnt];
    let mut root_opp_total = vec![0u32; k_cnt];
    let mut root_joint_n = if use_root_lp || cfg.use_endgame_root {
        vec![[[0u32; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_joint_w = if use_root_lp || cfg.use_endgame_root {
        vec![[[0.0f64; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_late_n = if use_root_lp {
        vec![[[0u32; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_late_w = if use_root_lp {
        vec![[[0.0f64; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_world_own_n = if use_root_lp {
        vec![[0u32; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut bayes_row_q: Option<[f64; MAX_MAT]> = None;

    let mut rng = FastRng::new(worker_seed);
    let u_lut = ucb_lut();
    let mut max_depth_reached = 0u16;
    let mut leaf_evals = 0usize;
    let mut cert_hits = 0usize;
    let mut depth_exp_counts = [0u32; 13];
    let c = cfg.ucb_c;
    let use_puct = cfg.use_interior_puct;
    let puct_c = cfg.puct_c;
    let puct_fpu_red = cfg.puct_fpu_red;
    // Defer `DuctNode` expansion to 3rd visit only when per-world budget is deep (`>= 16k`),
    // keeping full 2nd-visit PUCT prior guidance on shallow `K = 16` OOD trees.
    let defer_expand = (worker_iters / (k_cnt.max(1) as u32)) >= 16_000;
    let mut iters_done = 0u32;
    let mut early_stopped = false;
    let mut endgame = build_endgame_stats_for_shared(shared);
    let mut next_es_check = if worker_early_stop_interval > 0 {
        worker_early_stop_interval
    } else {
        u32::MAX
    };

    let tt_len = DUCT_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.nodes.clear();
        scratch.tt.clear();
        scratch.d1_nodes.clear();
        scratch.d1_tt.clear();
        scratch.cert_cache.clear();
        scratch.path.clear();
        let DuctScratch {
            ref mut nodes,
            ref mut tt,
            ref mut d1_nodes,
            ref mut d1_tt,
            ref mut cert_cache,
            ref mut path,
        } = *scratch;

        for iter_i in 0..worker_iters {
            if allow_elastic_break
                && iter_i > 0
                && (iter_i & 4095) == 0
                && worker_iters.saturating_sub(iter_i) >= 8192
                && threads::current_threads() > 1
            {
                break;
            }
            if use_root_lp && iter_i >= 2048 && (iter_i & 511) == 0 {
                let sol = solve_root_lp_helper(
                    shared,
                    &root_own_n,
                    &root_own_w,
                    &root_opp_n,
                    &root_joint_n,
                    &root_joint_w,
                    &root_late_n,
                    &root_late_w,
                    iter_i.saturating_sub(lp_warmup),
                );
                bayes_row_q = Some(sol.row_ev);
            }
            // 1. i.i.d. world draw `k ~ root_weights`
            let k = if k_cnt == 1 {
                0usize
            } else {
                let u = (rng.random(1_000_000) as f64) * 1e-6;
                let mut chosen = k_cnt - 1;
                for (idx, &cp) in shared.cdf.iter().enumerate() {
                    if u < cp {
                        chosen = idx;
                        break;
                    }
                }
                chosen
            };
            let world_salt = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

            let info = &shared.infos[k];
            let lut_ref = shared.world_luts.get(k);
            let phys_ref = lut_ref
                .map(|l| &l.phys_lut)
                .or_else(|| shared.physics_luts.get(k));
            let cf_ref = shared.cf_luts.get(k);
            let eval = |st: &BattleState| {
                eval_leaf_pov_ctx(
                    st,
                    info,
                    own,
                    cfg.leaf_kind,
                    vnet_w_ref,
                    lut_ref,
                    phys_ref,
                    cf_ref,
                )
            };
            let (ref opp_acts_k, n_opp_k) = shared.root_opp_acts[k];

            // 2. Root decoupled UCB1 (with optional Bayesian LP row-Q guidance & per-world floor)
            let ri = if use_root_lp && iter_i >= 512 {
                let w_floor = (root_opp_total[k] / (3 * root_m as u32)).min(32);
                let mut floor_pick: Option<usize> = None;
                let mut best_key = (u32::MAX, u32::MAX);
                for i in 0..root_m {
                    let wn = root_world_own_n[k][i];
                    if wn < w_floor {
                        let key_i = (wn, root_own_n[i]);
                        if key_i < best_key {
                            best_key = key_i;
                            floor_pick = Some(i);
                        }
                    }
                }
                if let Some(fp) = floor_pick {
                    fp
                } else if let Some(ref bq) = bayes_row_q {
                    let tot = iter_i.max(1) as usize;
                    let c_sqrt_ln = c * if tot < 1024 {
                        u_lut.sqrt_ln_n[tot]
                    } else {
                        (tot as f64).ln().sqrt()
                    };
                    let mut best_i = 0usize;
                    let mut best_sc = f64::NEG_INFINITY;
                    for i in 0..root_m {
                        let ni_u = root_own_n[i] as usize;
                        if ni_u == 0 {
                            best_i = i;
                            break;
                        }
                        let emp_q = root_own_w[i] / (ni_u as f64);
                        let q = 0.5 * emp_q + 0.5 * bq[i];
                        let inv_sq = if ni_u < 1024 {
                            u_lut.inv_sqrt[ni_u]
                        } else {
                            1.0 / (ni_u as f64).sqrt()
                        };
                        let sc = q + c_sqrt_ln * inv_sq;
                        if sc > best_sc {
                            best_sc = sc;
                            best_i = i;
                        }
                    }
                    best_i
                } else {
                    select_ucb(
                        &root_own_n[..root_m],
                        &root_own_w[..root_m],
                        iter_i,
                        c,
                        true,
                        &mut rng,
                        u_lut,
                    )
                }
            } else {
                select_ucb(
                    &root_own_n[..root_m],
                    &root_own_w[..root_m],
                    iter_i,
                    c,
                    true,
                    &mut rng,
                    u_lut,
                )
            };
            let rj = select_ucb(
                &root_opp_n[k][..n_opp_k],
                &root_opp_w[k][..n_opp_k],
                root_opp_total[k],
                c,
                false,
                &mut rng,
                u_lut,
            );
            let root_acts = if own == 0 {
                [shared.root_own_acts[ri], opp_acts_k[rj]]
            } else {
                [opp_acts_k[rj], shared.root_own_acts[ri]]
            };

            let mut st = shared.init_states[k];
            let d1_pub_key = if use_d1_fold {
                let mut rec = D1ObsRecorder::new(info, own);
                step(&mut st, info, root_acts, &mut rng, &mut rec);
                if st.winner() == Winner::Ongoing {
                    Some(compute_d1_public_key(
                        shared.root_own_acts[ri],
                        &st,
                        info,
                        own,
                        rec.obs,
                        &shared.world_max_hp[k],
                        &shared.world_max_hp_recip[k],
                        hp_buckets,
                    ))
                } else {
                    None
                }
            } else {
                step_noop(&mut st, info, root_acts, &mut rng);
                None
            };

            // 3. Descend until a terminal, a proof, or a new leaf.
            path.clear();
            let mut d1_step: Option<(u32, u8)> = None;
            let mut depth: u16 = 1;
            let tt_cap = cfg.max_tt_nodes.saturating_mul(2);
            let val = loop {
                match st.winner() {
                    Winner::P1 => break if own == 0 { 1.0 } else { 0.0 },
                    Winner::P2 => break if own == 0 { 0.0 } else { 1.0 },
                    Winner::Tie => break 0.5,
                    Winner::Ongoing => {}
                }
                // Never short-circuit a folded Depth-1 InfoSet node with an open-info per-world `cert`,
                // which would re-introduce Depth-1 strategy fusion (incompatible Turn-2 follow-ups).
                let can_cert = cfg.enable_cert
                    && !(depth == 1 && d1_pub_key.is_some())
                    && st.phase() == Phase::Normal
                    && st.alive_count(0).min(st.alive_count(1)) == 1;
                if depth >= cfg.max_depth {
                    if can_cert {
                        if let Some(cv) = cert_to_pov_val(certify_position(&st, info), own) {
                            cert_hits += 1;
                            break cv;
                        }
                    }
                    leaf_evals += 1;
                    break eval(&st);
                }

                let use_bucketed_cert = cfg.bucket_cert_states && can_cert && hp_buckets > 0;
                if use_bucketed_cert {
                    let exact_key = st.state_key() ^ world_salt;
                    if let Some(cv) = cert_cache.get_or_eval(exact_key, &st, info, own) {
                        cert_hits += 1;
                        break cv;
                    }
                }
                let key = if hp_buckets == 0 || (can_cert && !cfg.bucket_cert_states) {
                    st.state_key() ^ world_salt
                } else {
                    st.search_key(
                        &shared.world_max_hp[k],
                        &shared.world_max_hp_recip[k],
                        hp_buckets,
                    ) ^ world_salt
                };
                let entry = tt.entry(key, tt_cap);
                if let Entry::Occupied(slot) = entry {
                    let s_val = *slot;
                    let nid = if s_val < TT_CERT_DRAW {
                        s_val
                    } else if s_val == TT_SEEN && defer_expand {
                        *slot = TT_SEEN_2;
                        leaf_evals += 1;
                        break eval(&st);
                    } else if s_val == TT_SEEN || s_val == TT_SEEN_2 {
                        if nodes.len() >= cfg.max_tt_nodes {
                            leaf_evals += 1;
                            break eval(&st);
                        }
                        let (own_a, m) = if !cfg.enable_interior_noop_mask {
                            extract_actions(&st, info, own)
                        } else if depth == 1 && d1_pub_key.is_some() {
                            extract_public_root_actions(&[st], &[*info], own)
                        } else {
                            extract_interior_actions(&st, info, own)
                        };
                        let (opp_a, n) = if cfg.enable_interior_noop_mask {
                            extract_interior_actions(&st, info, opp)
                        } else {
                            extract_actions(&st, info, opp)
                        };
                        let (own_p, opp_p) = if use_puct {
                            policy_priors_both_u16(
                                &st, info, phys_ref, own, &own_a, m, &opp_a, n, false, false,
                                0.02,
                            )
                        } else {
                            ([0; MAX_MAT], [0; MAX_MAT])
                        };
                        let new_nid = nodes.len() as u32;
                        nodes.push(DuctNode::new(own_a, m, opp_a, n, own_p, opp_p));
                        *slot = new_nid;
                        new_nid
                    } else {
                        cert_hits += 1;
                        break if s_val == TT_CERT_WIN {
                            1.0
                        } else if s_val == TT_CERT_LOSS {
                            0.0
                        } else {
                            0.5
                        };
                    };
                    let nd = &nodes[nid as usize];
                    let m = nd.m as usize;
                    let n = nd.n as usize;

                    let d1_own_pick = if depth == 1 {
                        if let Some(pk) = d1_pub_key {
                            let d1_nid_opt = match d1_tt.entry(pk, cfg.max_tt_nodes) {
                                Entry::Occupied(sl) => {
                                    let sv = *sl;
                                    if sv < TT_CERT_DRAW {
                                        Some(sv)
                                    } else if d1_nodes.len() < cfg.max_tt_nodes {
                                        let id = d1_nodes.len() as u32;
                                        d1_nodes.push(D1OwnNode::new(nd.own_acts, m, nd.own_prior));
                                        *sl = id;
                                        Some(id)
                                    } else {
                                        None
                                    }
                                }
                                Entry::Vacant(Some(sl)) => {
                                    if d1_nodes.len() < cfg.max_tt_nodes {
                                        let id = d1_nodes.len() as u32;
                                        d1_nodes.push(D1OwnNode::new(nd.own_acts, m, nd.own_prior));
                                        *sl = id;
                                        Some(id)
                                    } else {
                                        None
                                    }
                                }
                                Entry::Vacant(None) => None,
                            };
                            d1_nid_opt.and_then(|d1_nid| {
                                let d1_nd = &d1_nodes[d1_nid as usize];
                                if d1_nd.m as usize == m && d1_nd.own_acts[..m] == nd.own_acts[..m] {
                                    let ii = if use_puct {
                                        select_puct_compact(
                                            &d1_nd.own_n[..m],
                                            &d1_nd.own_w[..m],
                                            &d1_nd.own_prior[..m],
                                            d1_nd.visits,
                                            d1_nd.w_sum,
                                            puct_c as f32,
                                            puct_fpu_red as f32,
                                            true,
                                            u_lut,
                                        )
                                    } else {
                                        let tot = d1_nd.visits.max(1) as usize;
                                        let c_sqrt_ln = c * if tot < 1024 {
                                            u_lut.sqrt_ln_n[tot]
                                        } else {
                                            (tot as f64).ln().sqrt()
                                        };
                                        select_ucb_compact(
                                            &d1_nd.own_n[..m],
                                            &d1_nd.own_w[..m],
                                            d1_nd.visits,
                                            c_sqrt_ln,
                                            true,
                                            &mut rng,
                                            u_lut,
                                        )
                                    };
                                    Some((d1_nid, ii))
                                } else {
                                    None
                                }
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let (ii, jj) = if let Some((d1_nid, d1_ii)) = d1_own_pick {
                        d1_step = Some((d1_nid, d1_ii as u8));
                        let opp_j = if use_puct {
                            select_puct_compact(
                                &nd.opp_n[..n],
                                &nd.opp_w[..n],
                                &nd.opp_prior[..n],
                                nd.visits,
                                nd.w_sum,
                                puct_c as f32,
                                puct_fpu_red as f32,
                                false,
                                u_lut,
                            )
                        } else {
                            let tot = nd.visits.max(1) as usize;
                            let c_sqrt_ln = c * if tot < 1024 {
                                u_lut.sqrt_ln_n[tot]
                            } else {
                                (tot as f64).ln().sqrt()
                            };
                            select_ucb_compact(
                                &nd.opp_n[..n],
                                &nd.opp_w[..n],
                                nd.visits,
                                c_sqrt_ln,
                                false,
                                &mut rng,
                                u_lut,
                            )
                        };
                        (d1_ii, opp_j)
                    } else if use_puct {
                        select_puct_pair(
                            &nd.own_n[..m],
                            &nd.own_w[..m],
                            &nd.own_prior[..m],
                            &nd.opp_n[..n],
                            &nd.opp_w[..n],
                            &nd.opp_prior[..n],
                            nd.visits,
                            nd.w_sum,
                            puct_c as f32,
                            puct_fpu_red as f32,
                            u_lut,
                        )
                    } else {
                        let tot = nd.visits.max(1) as usize;
                        let c_sqrt_ln = c * if tot < 1024 {
                            u_lut.sqrt_ln_n[tot]
                        } else {
                            (tot as f64).ln().sqrt()
                        };
                        (
                            select_ucb_compact(
                                &nd.own_n[..m],
                                &nd.own_w[..m],
                                nd.visits,
                                c_sqrt_ln,
                                true,
                                &mut rng,
                                u_lut,
                            ),
                            select_ucb_compact(
                                &nd.opp_n[..n],
                                &nd.opp_w[..n],
                                nd.visits,
                                c_sqrt_ln,
                                false,
                                &mut rng,
                                u_lut,
                            ),
                        )
                    };
                    let acts = if own == 0 {
                        [nd.own_acts[ii], nd.opp_acts[jj]]
                    } else {
                        [nd.opp_acts[jj], nd.own_acts[ii]]
                    };
                    path.push((nid, ii as u8, jj as u8));
                    step_noop(&mut st, info, acts, &mut rng);
                    depth = depth.saturating_add(1);
                    continue;
                }

                if can_cert && !use_bucketed_cert {
                    if let Some(cv) = cert_to_pov_val(certify_position(&st, info), own) {
                        if let Entry::Vacant(Some(slot)) = entry {
                            *slot = if cv > 0.75 {
                                TT_CERT_WIN
                            } else if cv < 0.25 {
                                TT_CERT_LOSS
                            } else {
                                TT_CERT_DRAW
                            };
                        }
                        cert_hits += 1;
                        break cv;
                    }
                }
                if let Entry::Vacant(Some(_)) = entry {
                    depth_exp_counts[(depth as usize).min(12)] += 1;
                }
                leaf_evals += 1;
                break eval(&st);
            };

            if depth > max_depth_reached {
                max_depth_reached = depth;
            }

            let val_f32 = val as f32;
            if let Some((d1_nid, d1_ii)) = d1_step {
                let d1_nd = &mut d1_nodes[d1_nid as usize];
                d1_nd.visits = d1_nd.visits.saturating_add(1);
                d1_nd.w_sum += val_f32;
                let i_u = d1_ii as usize;
                d1_nd.own_n[i_u] = d1_nd.own_n[i_u].saturating_add(1);
                d1_nd.own_w[i_u] += val_f32;
            }
            for &(nid, ii, jj) in path.iter() {
                let nd = &mut nodes[nid as usize];
                nd.visits = nd.visits.saturating_add(1);
                nd.w_sum += val_f32;
                let i_u = ii as usize;
                let j_u = jj as usize;
                nd.own_n[i_u] = nd.own_n[i_u].saturating_add(1);
                nd.own_w[i_u] += val_f32;
                nd.opp_n[j_u] = nd.opp_n[j_u].saturating_add(1);
                nd.opp_w[j_u] += val_f32;
            }
            if cfg.use_endgame_root {
                endgame.record(
                    own,
                    ri,
                    val,
                    SimEndSummary {
                        winner: st.winner(),
                        turn: st.turn(),
                        alive: [st.alive_count(0), st.alive_count(1)],
                    },
                );
            }
            root_own_n[ri] = root_own_n[ri].saturating_add(1);
            root_own_w[ri] += val;
            root_opp_total[k] = root_opp_total[k].saturating_add(1);
            root_opp_n[k][rj] = root_opp_n[k][rj].saturating_add(1);
            root_opp_w[k][rj] += val;
            if use_root_lp || cfg.use_endgame_root {
                root_joint_n[k][ri][rj] = root_joint_n[k][ri][rj].saturating_add(1);
                root_joint_w[k][ri][rj] += val;
                if use_root_lp {
                    root_world_own_n[k][ri] = root_world_own_n[k][ri].saturating_add(1);
                    if iter_i >= lp_warmup {
                        root_late_n[k][ri][rj] = root_late_n[k][ri][rj].saturating_add(1);
                        root_late_w[k][ri][rj] += val;
                    }
                }
            }
            iters_done = iter_i + 1;
            if iters_done >= next_es_check && iters_done < worker_iters {
                if is_leader_provably_safe(
                    root_m,
                    &root_own_n,
                    &root_own_w,
                    iters_done,
                    worker_iters,
                    use_root_lp,
                    cfg.root_lp_v1,
                    cfg.mix_margin,
                ) {
                    early_stopped = true;
                    break;
                }
                next_es_check = next_es_check.saturating_add(worker_early_stop_interval);
            }
        }
        tt.len()
    });

    WorkerRootOut {
        root_own_n,
        root_own_w,
        root_opp_n,
        root_joint_n,
        root_joint_w,
        root_late_n,
        root_late_w,
        late_total: iters_done.saturating_sub(lp_warmup),
        tt_len,
        max_depth_reached,
        leaf_evals,
        cert_hits,
        depth_exp_counts,
        iters_done,
        early_stopped,
        endgame,
    }
}

const CERT_CACHE_LEN: usize = 4096;

#[derive(Clone, Copy)]
struct CertSlot {
    key: u64,
    gen: u32,
    val: u8,
}

impl CertSlot {
    const EMPTY: Self = Self {
        key: 0,
        gen: 0,
        val: 0,
    };
}

/// Direct-mapped generation-tagged exact-state cache for `certify_position` (`bucket_cert_states`).
/// Eliminates redundant `certify_position` re-evaluations on interior visits while preserving
/// exact unbucketed HP boundaries with `O(1)` reset per search.
struct CertCache {
    slots: Vec<CertSlot>,
    gen: u32,
}

impl CertCache {
    fn new() -> Self {
        Self {
            slots: vec![CertSlot::EMPTY; CERT_CACHE_LEN],
            gen: 1,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.slots.fill(CertSlot::EMPTY);
            self.gen = 1;
        }
    }

    #[inline(always)]
    fn get_or_eval(
        &mut self,
        exact_key: u64,
        st: &BattleState,
        info: &BattleStatic,
        own: usize,
    ) -> Option<f64> {
        let h = (exact_key ^ (exact_key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        let idx = ((h >> 52) as usize) & (CERT_CACHE_LEN - 1);
        let slot = &mut self.slots[idx];
        if slot.gen == self.gen && slot.key == exact_key {
            return match slot.val {
                1 => Some(1.0),
                2 => Some(0.0),
                3 => Some(0.5),
                _ => None,
            };
        }
        let res = cert_to_pov_val(certify_position(st, info), own);
        slot.key = exact_key;
        slot.gen = self.gen;
        slot.val = match res {
            Some(v) if v > 0.75 => 1,
            Some(v) if v < 0.25 => 2,
            Some(_) => 3,
            None => 0,
        };
        res
    }
}

/// Reusable per-thread transposition table & arena buffers (eliminates per-move `2+ MB`
/// `mmap`/`munmap` page-fault overhead and hash-table rehashing).
struct DuctScratch {
    nodes: Vec<DuctNode>,
    tt: DuctTt,
    d1_nodes: Vec<D1OwnNode>,
    d1_tt: DuctTt,
    cert_cache: CertCache,
    path: Vec<(u32, u8, u8)>,
}

impl DuctScratch {
    fn new() -> Self {
        Self::with_capacity(32_768)
    }

    fn with_capacity(max_nodes: usize) -> Self {
        let cap_n = max_nodes.clamp(4_096, 131_072);
        Self {
            nodes: Vec::with_capacity(cap_n),
            tt: DuctTt::with_capacity(cap_n.saturating_mul(2)),
            d1_nodes: Vec::with_capacity(256),
            d1_tt: DuctTt::with_capacity(512),
            cert_cache: CertCache::new(),
            path: Vec::with_capacity(32),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.nodes.clear();
        self.tt.clear();
        self.d1_nodes.clear();
        self.d1_tt.clear();
        self.cert_cache.clear();
        self.path.clear();
    }
}

#[cfg(not(target_arch = "wasm32"))]
static SHARD_SCRATCH_POOL: std::sync::Mutex<Vec<DuctScratch>> = std::sync::Mutex::new(Vec::new());

#[cfg(not(target_arch = "wasm32"))]
fn checkout_shard_scratch(max_nodes: usize) -> DuctScratch {
    if let Ok(mut pool) = SHARD_SCRATCH_POOL.lock() {
        if let Some(mut s) = pool.pop() {
            s.clear();
            return s;
        }
    }
    DuctScratch::with_capacity(max_nodes)
}

#[cfg(not(target_arch = "wasm32"))]
fn return_shard_scratches(scratches: Vec<DuctScratch>) {
    if let Ok(mut pool) = SHARD_SCRATCH_POOL.lock() {
        for s in scratches {
            if pool.len() < 32 {
                pool.push(s);
            }
        }
    }
}

thread_local! {
    static DUCT_SCRATCH: RefCell<DuctScratch> = RefCell::new(DuctScratch::new());
}
/// Fast `OnceLock` lookup tables for `sqrt(ln(n))`, `1/sqrt(n)`, and `sqrt(n)` (`n < 1024`).
struct UcbLut {
    sqrt_ln_n: [f64; 1024],
    inv_sqrt: [f64; 1024],
    sqrt_f32: [f32; 1024],
}

fn ucb_lut() -> &'static UcbLut {
    static LUT: std::sync::OnceLock<UcbLut> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut sqrt_ln_n = [0.0f64; 1024];
        let mut inv_sqrt = [0.0f64; 1024];
        let mut sqrt_f32 = [0.0f32; 1024];
        for i in 1..1024 {
            let f = i as f64;
            sqrt_ln_n[i] = f.ln().sqrt();
            inv_sqrt[i] = 1.0 / f.sqrt();
            sqrt_f32[i] = (i as f32).sqrt();
        }
        UcbLut {
            sqrt_ln_n,
            inv_sqrt,
            sqrt_f32,
        }
    })
}

#[inline]
fn select_ucb(
    counts: &[u32],
    sums: &[f64],
    total: u32,
    c: f64,
    is_own: bool,
    rng: &mut FastRng,
    lut: &UcbLut,
) -> usize {
    let len = counts.len();
    if len <= 1 {
        return 0;
    }
    if (total as usize) < len {
        let start = rng.random(len as u32) as usize;
        for off in 0..len {
            let idx = (start + off) % len;
            if counts[idx] == 0 {
                return idx;
            }
        }
    }
    let tot = total.max(1) as usize;
    let c_sqrt_ln = c * if tot < 1024 {
        lut.sqrt_ln_n[tot]
    } else {
        (tot as f64).ln().sqrt()
    };
    let mut best_i = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..len {
        let ni_u = counts[i] as usize;
        if ni_u == 0 {
            return i;
        }
        let q = sums[i] / (ni_u as f64);
        let val = if is_own { q } else { 1.0 - q };
        let inv_sq = if ni_u < 1024 {
            lut.inv_sqrt[ni_u]
        } else {
            1.0 / (ni_u as f64).sqrt()
        };
        let score = val + c_sqrt_ln * inv_sq;
        if score > best_score {
            best_score = score;
            best_i = i;
        }
    }
    best_i
}

#[inline(always)]
fn select_puct_with_params(
    counts: &[u32],
    sums: &[f32],
    priors: &[u16],
    fpu: f32,
    scale: f32,
    is_own: bool,
) -> usize {
    let len = counts.len();
    let mut best_i = 0usize;
    let mut best_u = f32::NEG_INFINITY;
    for i in 0..len {
        let vi = counts[i] as usize;
        let (q, inv_v1) = if vi == 0 {
            (fpu, 1.0f32)
        } else if vi < INV_U32_F32.len() - 1 {
            let qo = sums[i] * INV_U32_F32[vi];
            (if is_own { qo } else { 1.0 - qo }, INV_U32_F32[vi + 1])
        } else {
            let vf = vi as f32;
            let qo = sums[i] / vf;
            (if is_own { qo } else { 1.0 - qo }, 1.0 / (vf + 1.0))
        };
        let u = q + scale * (priors[i] as f32) * inv_v1;
        if u > best_u {
            best_u = u;
            best_i = i;
        }
    }
    best_i
}

#[inline(always)]
fn argmax_u16(priors: &[u16]) -> usize {
    let mut best_i = 0usize;
    let mut best_p = priors[0];
    for i in 1..priors.len() {
        if priors[i] > best_p {
            best_p = priors[i];
            best_i = i;
        }
    }
    best_i
}

/// Pure `f32` PUCT selection for interior `DuctNode`s (`depth >= 1`) using cached `w_sum` and LUTs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn select_puct_compact(
    counts: &[u32],
    sums: &[f32],
    priors: &[u16],
    total: u32,
    w_sum: f32,
    c_puct: f32,
    fpu_red: f32,
    is_own: bool,
    lut: &UcbLut,
) -> usize {
    if counts.len() <= 1 {
        return 0;
    }
    if total == 0 {
        return argmax_u16(priors);
    }
    let tot = total as usize;
    let inv_tot = if tot < INV_U32_F32.len() {
        INV_U32_F32[tot]
    } else {
        1.0 / (total as f32)
    };
    let mean_own = w_sum * inv_tot;
    let r_bar = if is_own { mean_own } else { 1.0 - mean_own };
    let fpu = (r_bar - fpu_red).clamp(0.01, 0.99);
    let sqrt_t = if tot < 1024 {
        lut.sqrt_f32[tot]
    } else {
        (total as f32).sqrt()
    };
    let scale = c_puct * (1.0f32 / 65535.0f32) * sqrt_t;
    select_puct_with_params(counts, sums, priors, fpu, scale, is_own)
}

/// Joint `(own, opp)` interior PUCT selection computing `mean_own` and `sqrt(visits)` ONCE.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn select_puct_pair(
    own_n: &[u32],
    own_w: &[f32],
    own_p: &[u16],
    opp_n: &[u32],
    opp_w: &[f32],
    opp_p: &[u16],
    total: u32,
    w_sum: f32,
    c_puct: f32,
    fpu_red: f32,
    lut: &UcbLut,
) -> (usize, usize) {
    let m = own_n.len();
    let n = opp_n.len();
    if total == 0 {
        let ii = if m <= 1 { 0 } else { argmax_u16(own_p) };
        let jj = if n <= 1 { 0 } else { argmax_u16(opp_p) };
        return (ii, jj);
    }
    let tot = total as usize;
    let inv_tot = if tot < INV_U32_F32.len() {
        INV_U32_F32[tot]
    } else {
        1.0 / (total as f32)
    };
    let mean_own = w_sum * inv_tot;
    let sqrt_t = if tot < 1024 {
        lut.sqrt_f32[tot]
    } else {
        (total as f32).sqrt()
    };
    let scale = c_puct * (1.0f32 / 65535.0f32) * sqrt_t;
    let ii = if m <= 1 {
        0
    } else {
        let fpu_own = (mean_own - fpu_red).clamp(0.01, 0.99);
        select_puct_with_params(own_n, own_w, own_p, fpu_own, scale, true)
    };
    let jj = if n <= 1 {
        0
    } else {
        let fpu_opp = ((1.0 - mean_own) - fpu_red).clamp(0.01, 0.99);
        select_puct_with_params(opp_n, opp_w, opp_p, fpu_opp, scale, false)
    };
    (ii, jj)
}

#[inline]
fn select_ucb_compact(
    counts: &[u32],
    sums: &[f32],
    total: u32,
    c_sqrt_ln: f64,
    is_own: bool,
    rng: &mut FastRng,
    lut: &UcbLut,
) -> usize {
    let len = counts.len();
    if len <= 1 {
        return 0;
    }
    if (total as usize) < len {
        let start = rng.random(len as u32) as usize;
        for off in 0..len {
            let idx = (start + off) % len;
            if counts[idx] == 0 {
                return idx;
            }
        }
    }
    let mut best_i = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..len {
        let ni_u = counts[i] as usize;
        if ni_u == 0 {
            return i;
        }
        let q = (sums[i] as f64) / (ni_u as f64);
        let val = if is_own { q } else { 1.0 - q };
        let inv_sq = if ni_u < 1024 {
            lut.inv_sqrt[ni_u]
        } else {
            1.0 / (ni_u as f64).sqrt()
        };
        let score = val + c_sqrt_ln * inv_sq;
        if score > best_score {
            best_score = score;
            best_i = i;
        }
    }
    best_i
}

#[inline]
fn cert_to_pov_val(c: Cert, own_side: usize) -> Option<f64> {
    match c {
        Cert::P1Win => Some(if (own_side & 1) == 0 { 1.0 } else { 0.0 }),
        Cert::P2Win => Some(if (own_side & 1) == 0 { 0.0 } else { 1.0 }),
        Cert::Draw => Some(0.5),
        Cert::Unknown => None,
    }
}

/// Run `64 B`-native `IS-DUCT` on a single open-info world (`K = 1` convenience wrapper).
pub fn search_open_is_duct(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    cfg: &IsDuctConfig,
    seed: u64,
) -> SearchResult {
    search_open_is_duct_with_luts(st, info, own_side, cfg, seed, None, None, None)
}

/// Run `64 B`-native `IS-DUCT` on a single open-info world reusing caller-provided `0-ULP`
/// pre-sliced world LUTs (e.g. from `PreviewLut6x6` during Team Preview Stage 2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_open_is_duct_with_luts(
    st: &BattleState,
    info: &BattleStatic,
    own_side: usize,
    cfg: &IsDuctConfig,
    seed: u64,
    pre_cf: Option<CfV8WorldLut>,
    pre_vnet: Option<VnetWorldLut>,
    pre_phys: Option<PhysicsWorldLut>,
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
    search_worlds_is_duct_inner(&ws, own_side, cfg, seed, true, pre_cf, pre_vnet, pre_phys)
}

/// Run `64 B`-native Information-Set Decoupled UCT across `WorldSet` (`K = 1..=16`).
pub fn search_worlds_is_duct(
    worlds: &WorldSet,
    own_side: usize,
    cfg: &IsDuctConfig,
    seed: u64,
) -> SearchResult {
    search_worlds_is_duct_inner(worlds, own_side, cfg, seed, false, None, None, None)
}

#[allow(clippy::too_many_arguments)]
fn search_worlds_is_duct_inner(
    worlds: &WorldSet,
    own_side: usize,
    cfg: &IsDuctConfig,
    seed: u64,
    root_open_info: bool,
    pre_cf: Option<CfV8WorldLut>,
    pre_vnet: Option<VnetWorldLut>,
    pre_phys: Option<PhysicsWorldLut>,
) -> SearchResult {
    let own = own_side & 1;
    let opp = own ^ 1;
    threads::poll_threads_now();

    let root = prepare_root(worlds);
    if let Some(res) = root.terminal_result(own) {
        return res;
    }
    // Independent open continuations can require incompatible moves on
    // the next turn. Share a policy via `BeliefDag(d_fold=1)` when it soundly
    // closes the blind 1v1 root; if unclosed (e.g., long PP/recovery grinds),
    // fall through to full-budget `IS-DUCT` instead of returning a 256-node stub.
    if cfg.bound_work_budget > 0
        && cfg.delegate_1v1_to_dag
        && root.states.len() > 1
        && root.states.iter().all(is_normal_1v1)
    {
        let mut dag = BeliefDagConfig {
            leaf_kind: cfg.leaf_kind,
            bound_work_budget: cfg.bound_work_budget,
            enable_interior_noop_mask: cfg.enable_interior_noop_mask,
            ..BeliefDagConfig::default()
        };
        dag.node_budget = dag.node_budget.min(cfg.bound_work_budget as usize);
        dag.max_depth = dag.max_depth.min(cfg.max_depth.max(1));
        let dag_res = search_prepared(root.clone(), own, &dag, seed);
        if dag_res.v_hi - dag_res.v_lo <= 1e-4 {
            return dag_res;
        }
    }
    let SearchRoot { states: init_states, infos, weights: root_weights, opp_picked } = root;
    let k_cnt = infos.len();

    let (root_own_acts, root_m) = if cfg.enable_interior_noop_mask {
        if root_open_info {
            extract_interior_actions(&init_states[0], &infos[0], own)
        } else {
            extract_public_root_actions(&init_states, &infos, own)
        }
    } else {
        extract_actions(&init_states[0], &infos[0], own)
    };
    let root_own_slice = &root_own_acts[..root_m];

    // With a single world (or when `delegate_1v1_to_dag == false`) the per-world solver can close the root directly.
    if cfg.bound_work_budget > 0 && (k_cnt == 1 || !cfg.delegate_1v1_to_dag) {
        let dag_cfg = BeliefDagConfig {
            d_fold: 0,
            leaf_kind: cfg.leaf_kind,
            enable_endgame_solver: true,
            bound_work_budget: cfg.bound_work_budget,
            ..BeliefDagConfig::default()
        };
        if let Some(res) = try_solve_1v1_endgame_root(
            &init_states,
            &infos,
            &root_weights,
            own,
            root_own_slice,
            &dag_cfg,
            seed,
        ) {
            return res;
        }
    }

    // Build cumulative CDF for i.i.d. world sampling
    let mut cdf = Vec::with_capacity(k_cnt);
    let mut acc = 0.0;
    for &w in &root_weights {
        acc += w;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let vnet_w: Option<Arc<VnetWeights>> = match cfg.leaf_kind {
        LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
        LeafKind::VnetAlt => get_global_vnet_alt_arc(),
        _ => None,
    };
    let vnet_w_ref = vnet_w.as_deref();
    let init_threads = threads::poll_threads_now();
    let is_elastic = threads::is_elastic_active();
    // Build only the tables the selected evaluator will read. Physics-only
    // searches retain uniform priors, including when no network is loaded.
    let mut world_luts = Vec::new();
    let mut physics_luts = Vec::new();
    let mut cf_luts = Vec::new();
    if cfg.leaf_kind == LeafKind::CfV8 {
        if k_cnt == 1 && pre_cf.is_some() {
            cf_luts.push(pre_cf.unwrap());
            if vnet_w_ref.is_some() && (cfg.iterations as usize) >= 256 {
                if let Some(vl) = pre_vnet {
                    world_luts.push(vl);
                } else {
                    world_luts.push(VnetWorldLut::new_with_weights(&infos[0], vnet_w_ref.unwrap()));
                }
            } else if let Some(pl) = pre_phys {
                physics_luts.push(pl);
            } else if let Some(vl) = pre_vnet {
                physics_luts.push(vl.phys_lut);
            } else {
                physics_luts.push(PhysicsWorldLut::new(&infos[0]));
            }
        } else if init_threads > 1 && k_cnt > 1 {
            let need_vnet = vnet_w_ref.is_some() && (cfg.iterations as usize) >= 256 * k_cnt;
            let vw_cl = vnet_w.clone();
            let jobs: Vec<BattleStatic> = infos.clone();
            let built = threads::run_parallel_ordered(init_threads, jobs, move |inf| {
                let cf = CfV8WorldLut::new(&inf);
                if need_vnet {
                    let vl = VnetWorldLut::new_with_weights(&inf, vw_cl.as_deref().unwrap());
                    (cf, Some(vl), None)
                } else {
                    let pl = PhysicsWorldLut::new(&inf);
                    (cf, None, Some(pl))
                }
            });
            cf_luts.reserve(k_cnt);
            for (cf, vl, pl) in built {
                cf_luts.push(cf);
                if let Some(v) = vl {
                    world_luts.push(v);
                }
                if let Some(p) = pl {
                    physics_luts.push(p);
                }
            }
        } else {
            cf_luts = infos.iter().map(CfV8WorldLut::new).collect();
            if let Some(w) = vnet_w_ref.filter(|_| (cfg.iterations as usize) >= 256 * k_cnt) {
                world_luts = infos
                    .iter()
                    .map(|inf| VnetWorldLut::new_with_weights(inf, w))
                    .collect();
            } else {
                physics_luts = infos.iter().map(PhysicsWorldLut::new).collect();
            }
        }
    } else if let Some(w) = vnet_w_ref {
        if k_cnt == 1 && pre_vnet.is_some() {
            let mut lut = pre_vnet.unwrap();
            lut.prime_v10_root_bench_cache(&init_states[0], &infos[0], w);
            world_luts.push(lut);
        } else if init_threads > 1 && k_cnt > 1 {
            let vw_cl = vnet_w.clone();
            let jobs: Vec<(BattleState, BattleStatic)> = init_states
                .iter()
                .copied()
                .zip(infos.iter().copied())
                .collect();
            world_luts = threads::run_parallel_ordered(init_threads, jobs, move |(st, inf)| {
                let wref = vw_cl.as_deref().unwrap();
                let mut lut = VnetWorldLut::new_with_weights(&inf, wref);
                lut.prime_v10_root_bench_cache(&st, &inf, wref);
                lut
            });
        } else {
            world_luts = infos
                .iter()
                .enumerate()
                .map(|(k, inf)| {
                    let mut lut = VnetWorldLut::new_with_weights(inf, w);
                    lut.prime_v10_root_bench_cache(&init_states[k], inf, w);
                    lut
                })
                .collect();
        }
    } else if cfg.iterations as usize >= 32 * k_cnt {
        if k_cnt == 1 && pre_phys.is_some() {
            physics_luts.push(pre_phys.unwrap());
        } else {
            // Amortize the nine matchup calculations over repeated leaf evaluations.
            physics_luts = infos.iter().map(PhysicsWorldLut::new).collect();
        }
    }

    // Precompute per-world `(max_hp, ceil(2^32 / max_hp))` for fast O(1) bucketed `search_key`.
    let mut world_max_hp = vec![[[1u16; 3]; 2]; k_cnt];
    let mut world_max_hp_recip = vec![[[1u32; 3]; 2]; k_cnt];
    for (k, inf) in infos.iter().enumerate() {
        for s in 0..2 {
            for sl in 0..3 {
                let mhp = inf.mon(s, sl).max_hp().max(1);
                world_max_hp[k][s][sl] = mhp;
                world_max_hp_recip[k][s][sl] = (((1u64 << 32) + (mhp as u64) - 1) / (mhp as u64)) as u32;
            }
        }
    }

    let mut root_opp_acts = Vec::with_capacity(k_cnt);
    for k in 0..k_cnt {
        root_opp_acts.push(if cfg.enable_interior_noop_mask {
            extract_interior_actions(&init_states[k], &infos[k], opp)
        } else {
            extract_actions(&init_states[k], &infos[k], opp)
        });
    }

    let iters = cfg.iterations.max(1);
    let use_root_lp = cfg.use_root_bayes_lp && root_m > 1;

    let shared = Arc::new(RootShared {
        init_states,
        infos,
        root_weights,
        opp_picked,
        cdf,
        world_luts,
        physics_luts,
        cf_luts,
        world_max_hp,
        world_max_hp_recip,
        root_own_acts,
        root_m,
        root_opp_acts,
        vnet_w,
        own,
        opp,
        cfg: *cfg,
    });

    if cfg.use_root_do {
        let do_cfg = RootDoConfig::for_budget(iters);
        #[cfg(not(target_arch = "wasm32"))]
        if init_threads > 1 && !cfg.force_serial_root_do && iters >= 8_192 {
            return run_parallel_root_do(shared, seed, do_cfg, init_threads);
        }
        return DUCT_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.clear();
            let mut state = IsDuctDoState::new(&shared, seed);
            let mut runner = IsDuctDoRunner {
                shared: &shared,
                scratch: &mut scratch,
                state: &mut state,
            };
            let mut driver = SteppedRootDo::new(do_cfg);
            driver.step(&mut runner, do_cfg.total_cap);
            runner.build_search_result(driver.result())
        });
    }

    // Multi-World Root-Parallel with `0-ULP` serial fast path at `T = 1` and dynamic
    // `BARN_THREADS_FILE` elastic fan-out (every worker runs live `IS-DUCT` + `D1OwnNode`
    // across all `K` worlds with zero strategy fusion, zero frozen-Q bias, and balanced work).
    let min_per_worker: u32 = if iters >= 18_000 { 9_000 } else { 2_000 };
    let mut parts: Vec<WorkerRootOut> = Vec::new();
    let mut waves_run = 1usize;

    if init_threads > 1 && iters >= min_per_worker.saturating_mul(2) {
        let w_cnt = init_threads
            .min((iters / min_per_worker).max(1) as usize)
            .min(32);
        let base = iters / (w_cnt as u32);
        let rem = (iters % (w_cnt as u32)) as usize;
        // Disable independent per-worker early stopping on multi-worker waves so worker
        // visit weights never skew during reduction.
        let jobs: Vec<(usize, u32)> = (0..w_cnt)
            .map(|wi| (wi, base + u32::from(wi < rem)))
            .collect();
        let sh = Arc::clone(&shared);
        parts = threads::run_parallel_ordered(init_threads, jobs, move |(wi, w_it)| {
            let w_seed = seed
                ^ 0xA076_1D64_78BD_642F
                ^ ((wi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            run_is_duct_worker(&sh, w_it, w_seed, false, 0)
        });
        waves_run = w_cnt;
    } else {
        let first = run_is_duct_worker(
            &shared,
            iters,
            seed ^ 0xA076_1D64_78BD_642F,
            is_elastic && iters >= 12_288,
            cfg.early_stop_interval,
        );
        let done = first.iters_done;
        let stopped_early = first.early_stopped;
        parts.push(first);
        let rem_total = if stopped_early {
            0
        } else {
            iters.saturating_sub(done)
        };
        if rem_total > 0 {
            let cur_th = threads::current_threads().max(2);
            let w_cnt = cur_th
                .min((rem_total / 4_096).max(2) as usize)
                .min(32);
            let base = rem_total / (w_cnt as u32);
            let rem = (rem_total % (w_cnt as u32)) as usize;
            let jobs: Vec<(usize, u32)> = (0..w_cnt)
                .map(|wi| (wi, base + u32::from(wi < rem)))
                .collect();
            let sh = Arc::clone(&shared);
            let extra = threads::run_parallel_ordered(cur_th, jobs, move |(wi, w_it)| {
                let w_seed = seed
                    ^ 0xD1B5_4A32_D192_ED03
                    ^ ((wi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                run_is_duct_worker(&sh, w_it, w_seed, false, 0)
            });
            waves_run = 1 + w_cnt;
            parts.extend(extra);
        }
    }

    // Deterministic strict-order reduction of worker root statistics
    let mut root_own_n = [0u32; MAX_MAT];
    let mut root_own_w = [0.0f64; MAX_MAT];
    let mut root_opp_n = vec![[0u32; MAX_MAT]; k_cnt];
    let mut root_joint_n = if use_root_lp || cfg.use_endgame_root {
        vec![[[0u32; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_joint_w = if use_root_lp || cfg.use_endgame_root {
        vec![[[0.0f64; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_late_n = if use_root_lp {
        vec![[[0u32; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut root_late_w = if use_root_lp {
        vec![[[0.0f64; MAX_MAT]; MAX_MAT]; k_cnt]
    } else {
        Vec::new()
    };
    let mut late_total = 0u32;
    let mut actual_iters = 0u32;
    let mut total_tt_nodes = 0usize;
    let mut max_depth_reached = 0u16;
    let mut leaf_evals = 0usize;
    let mut cert_hits = 0usize;
    let mut depth_exp_counts = [0u32; 13];
    let mut endgame = build_endgame_stats_for_shared(&shared);
    for p in parts {
        actual_iters = actual_iters.saturating_add(p.iters_done);
        if cfg.use_endgame_root {
            endgame.merge_from(&p.endgame);
        }
        for i in 0..root_m {
            root_own_n[i] = root_own_n[i].saturating_add(p.root_own_n[i]);
            root_own_w[i] += p.root_own_w[i];
        }
        for k in 0..k_cnt {
            let n_k = shared.root_opp_acts[k].1;
            for j in 0..n_k {
                root_opp_n[k][j] = root_opp_n[k][j].saturating_add(p.root_opp_n[k][j]);
            }
            if use_root_lp || cfg.use_endgame_root {
                for i in 0..root_m {
                    for j in 0..n_k {
                        root_joint_n[k][i][j] =
                            root_joint_n[k][i][j].saturating_add(p.root_joint_n[k][i][j]);
                        root_joint_w[k][i][j] += p.root_joint_w[k][i][j];
                        if use_root_lp {
                            root_late_n[k][i][j] =
                                root_late_n[k][i][j].saturating_add(p.root_late_n[k][i][j]);
                            root_late_w[k][i][j] += p.root_late_w[k][i][j];
                        }
                    }
                }
            }
        }
        late_total = late_total.saturating_add(p.late_total);
        total_tt_nodes += p.tt_len;
        if p.max_depth_reached > max_depth_reached {
            max_depth_reached = p.max_depth_reached;
        }
        leaf_evals += p.leaf_evals;
        cert_hits += p.cert_hits;
        for d in 0..13 {
            depth_exp_counts[d] += p.depth_exp_counts[d];
        }
    }

    let actual_iters = actual_iters.max(1);
    let tot_f = actual_iters as f64;
    let mut pol = Vec::with_capacity(root_m);
    let mut act_q = Vec::with_capacity(root_m);
    let mut best_i = 0usize;
    let mut best_n = 0u32;
    let mut best_q = f64::NEG_INFINITY;
    let mut root_val = 0.0f64;

    for i in 0..root_m {
        let ni = root_own_n[i];
        let pi = ni as f64 / tot_f;
        let qi = if ni > 0 {
            (root_own_w[i] / ni as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        pol.push(pi);
        act_q.push(qi);
        root_val += pi * qi;
        if ni > best_n || (ni == best_n && qi > best_q) {
            best_n = ni;
            best_q = qi;
            best_i = i;
        }
    }
    let mut endgame_override_idx: Option<usize> = None;
    if cfg.use_endgame_root && root_m > 1 {
        let jn_ref = &root_joint_n;
        let jw_ref = &root_joint_w;
        if let Some(info) = endgame.analyze(
            root_own_slice,
            &root_own_n[..root_m],
            &root_own_w[..root_m],
            |i, n_i, mean_i| {
                let iter = (0..k_cnt).flat_map(|k| {
                    let n_k = shared.root_opp_acts[k].1;
                    (0..n_k).map(move |j| (jn_ref[k][i][j], jw_ref[k][i][j]))
                });
                reply_risk_and_mistake_ev(n_i, mean_i, iter)
            },
        ) {
            if matches!(
                info.regime,
                EndgameRegime::FastWin | EndgameRegime::SafeWin | EndgameRegime::ComebackLoss
            ) {
                endgame_override_idx = Some(info.chosen_idx);
            }
        }
    }
    let mut play_pol = vec![0.0; root_m];
    let mut chosen_i = best_i;
    if let Some(eg_i) = endgame_override_idx {
        chosen_i = eg_i;
        play_pol[eg_i] = 1.0;
    } else if use_root_lp && actual_iters >= 256 && (cfg.root_lp_v1 || (best_n as f64 / tot_f) <= 0.92) {
        let sol = solve_root_lp_helper(
            &shared,
            &root_own_n,
            &root_own_w,
            &root_opp_n,
            &root_joint_n,
            &root_joint_w,
            &root_late_n,
            &root_late_w,
            late_total,
        );
        if sol.value > sol.row_security[best_i] + cfg.root_lp_mix_margin {
            let floor = cfg.mix_prob_floor.clamp(0.0, 0.5);
            let mut p_sum = 0.0;
            for i in 0..root_m {
                if sol.row_strat[i] >= floor {
                    play_pol[i] = sol.row_strat[i];
                    p_sum += sol.row_strat[i];
                }
            }
            if p_sum > 1e-12 {
                for p in &mut play_pol {
                    *p /= p_sum;
                }
                let mut m_rng = FastRng::new(seed ^ 0x517C_C1B7_2722_0A95);
                let u = (m_rng.random(1_000_000) as f64) * 1e-6;
                let mut acc = 0.0;
                chosen_i = root_m - 1;
                for (i, &p) in play_pol.iter().enumerate() {
                    acc += p;
                    if u < acc && p > 0.0 {
                        chosen_i = i;
                        break;
                    }
                }
                if play_pol[chosen_i] <= 0.0 {
                    chosen_i = best_i;
                }
            } else {
                play_pol[best_i] = 1.0;
            }
        } else {
            play_pol[best_i] = 1.0;
        }
    } else if cfg.mix_margin > 0.0 && root_m > 1 {
        let floor = cfg.mix_prob_floor.clamp(0.0, 0.5);
        let max_q_supp = (0..root_m)
            .filter(|&i| pol[i] >= floor)
            .map(|i| act_q[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let q_ref = if max_q_supp.is_finite() {
            max_q_supp
        } else {
            act_q[best_i]
        };
        let mut p_sum = 0.0;
        for i in 0..root_m {
            if pol[i] >= floor && (q_ref - act_q[i]) <= cfg.mix_margin {
                play_pol[i] = pol[i];
                p_sum += pol[i];
            }
        }
        if p_sum > 1e-12 {
            for p in &mut play_pol {
                *p /= p_sum;
            }
            let mut m_rng = FastRng::new(seed ^ 0x517C_C1B7_2722_0A95);
            let u = (m_rng.random(1_000_000) as f64) * 1e-6;
            let mut acc = 0.0;
            chosen_i = root_m - 1;
            for (i, &p) in play_pol.iter().enumerate() {
                acc += p;
                if u < acc && p > 0.0 {
                    chosen_i = i;
                    break;
                }
            }
            if play_pol[chosen_i] <= 0.0 {
                chosen_i = best_i;
            }
        } else {
            play_pol[best_i] = 1.0;
        }
    } else {
        play_pol[best_i] = 1.0;
    }

    SearchResult {
        own_actions: root_own_slice.to_vec(),
        policy: pol,
        play_policy: play_pol,
        chosen_action: root_own_slice[chosen_i],
        value: root_val.clamp(0.0, 1.0),
        v_lo: 0.0,
        v_hi: 1.0,
        action_q: act_q.clone(),
        action_security: act_q,
        nodes_expanded: actual_iters as usize,
        total_nodes: total_tt_nodes + 1,
        waves: waves_run,
        max_depth_reached,
        leaf_evals,
        depth_exp_counts,
        used_bound_solver: false,
        cert_hits,
        threads_stats: threads::stats(),
        opp_world_policies: build_opp_world_policies(&shared, &root_opp_n),
    }
}

// =========================================================================
// Stage C2: Single-Tree `IsDuctDoRunner` + Slice-Invariant `IsDuctRootDoSession`
// =========================================================================

struct IsDuctDoState {
    rng: FastRng,
    decision_seed: u64,
    root_own_n: [u32; MAX_MAT],
    root_own_w: [f64; MAX_MAT],
    root_opp_n: Vec<[u32; MAX_MAT]>,
    root_opp_w: Vec<[f64; MAX_MAT]>,
    root_opp_total: Vec<u32>,
    root_joint_n: Vec<[[u32; MAX_MAT]; MAX_MAT]>,
    root_joint_w: Vec<[[f64; MAX_MAT]; MAX_MAT]>,
    root_late_n: Vec<[[u32; MAX_MAT]; MAX_MAT]>,
    root_late_w: Vec<[[f64; MAX_MAT]; MAX_MAT]>,
    root_world_own_n: Vec<[u32; MAX_MAT]>,
    world_replies: Vec<usize>,
    bayes_row_q: Option<[f64; MAX_MAT]>,
    endgame: EndgameRootStats,
    lp_warmup: u32,
    iters_done: u32,
    std_iters: u32,
    max_depth_reached: u16,
    leaf_evals: usize,
    cert_hits: usize,
    depth_exp_counts: [u32; 13],
}

impl IsDuctDoState {
    fn new(shared: &RootShared, seed: u64) -> Self {
        let k_cnt = shared.infos.len();
        let world_replies: Vec<usize> = shared.root_opp_acts.iter().map(|x| x.1).collect();
        let lp_warmup = (shared.cfg.iterations / 12).clamp(256, 1024);
        Self {
            rng: FastRng::new(seed ^ 0xA076_1D64_78BD_642F),
            decision_seed: seed,
            root_own_n: [0; MAX_MAT],
            root_own_w: [0.0; MAX_MAT],
            root_opp_n: vec![[0; MAX_MAT]; k_cnt],
            root_opp_w: vec![[0.0; MAX_MAT]; k_cnt],
            root_opp_total: vec![0; k_cnt],
            root_joint_n: vec![[[0; MAX_MAT]; MAX_MAT]; k_cnt],
            root_joint_w: vec![[[0.0; MAX_MAT]; MAX_MAT]; k_cnt],
            root_late_n: vec![[[0; MAX_MAT]; MAX_MAT]; k_cnt],
            root_late_w: vec![[[0.0; MAX_MAT]; MAX_MAT]; k_cnt],
            root_world_own_n: vec![[0; MAX_MAT]; k_cnt],
            world_replies,
            bayes_row_q: None,
            endgame: build_endgame_stats_for_shared(shared),
            lp_warmup,
            iters_done: 0,
            std_iters: 0,
            max_depth_reached: 0,
            leaf_evals: 0,
            cert_hits: 0,
            depth_exp_counts: [0; 13],
        }
    }

    fn run_one_sim(
        &mut self,
        shared: &RootShared,
        scratch: &mut DuctScratch,
        forced: Option<&mut dyn FnMut(usize, usize) -> (usize, Option<usize>)>,
    ) -> (usize, usize, f64) {
        let cfg = &shared.cfg;
        let own = shared.own;
        let opp = shared.opp;
        let root_m = shared.root_m;
        let k_cnt = shared.infos.len();
        let hp_buckets = cfg.hp_buckets;
        let vnet_w_ref = shared.vnet_w.as_deref();
        let use_root_lp = cfg.use_root_bayes_lp && root_m > 1;
        let use_d1_fold = cfg.use_d1_infoset && k_cnt > 1;
        let use_puct = cfg.use_interior_puct;
        let c = cfg.ucb_c;
        let puct_c = cfg.puct_c;
        let puct_fpu_red = cfg.puct_fpu_red;
        let u_lut = ucb_lut();

        let is_forced = forced.is_some();
        if !is_forced && use_root_lp && self.std_iters >= 2048 && (self.std_iters & 511) == 0 {
            let sol = solve_root_lp_helper(
                shared,
                &self.root_own_n,
                &self.root_own_w,
                &self.root_opp_n,
                &self.root_joint_n,
                &self.root_joint_w,
                &self.root_late_n,
                &self.root_late_w,
                self.std_iters.saturating_sub(self.lp_warmup),
            );
            self.bayes_row_q = Some(sol.row_ev);
        }

        let k = if k_cnt == 1 {
            0usize
        } else {
            let u = (self.rng.random(1_000_000) as f64) * 1e-6;
            let mut chosen = k_cnt - 1;
            for (idx, &cp) in shared.cdf.iter().enumerate() {
                if u < cp {
                    chosen = idx;
                    break;
                }
            }
            chosen
        };
        let world_salt = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

        let info = &shared.infos[k];
        let lut_ref = shared.world_luts.get(k);
        let phys_ref = lut_ref
            .map(|l| &l.phys_lut)
            .or_else(|| shared.physics_luts.get(k));
        let cf_ref = shared.cf_luts.get(k);
        let eval = |st: &BattleState| {
            eval_leaf_pov_ctx(
                st,
                info,
                own,
                cfg.leaf_kind,
                vnet_w_ref,
                lut_ref,
                phys_ref,
                cf_ref,
            )
        };
        let (ref opp_acts_k, n_opp_k) = shared.root_opp_acts[k];

        let (ri, rj) = if let Some(pick_fn) = forced {
            let (fi, fj_opt) = pick_fn(k, n_opp_k);
            let ri = fi.min(root_m - 1);
            let rj = match fj_opt {
                Some(j) if j < n_opp_k => j,
                _ => select_ucb(
                    &self.root_opp_n[k][..n_opp_k],
                    &self.root_opp_w[k][..n_opp_k],
                    self.root_opp_total[k],
                    c,
                    false,
                    &mut self.rng,
                    u_lut,
                ),
            };
            (ri, rj)
        } else {
            let iter_i = self.std_iters;
            let ri = if use_root_lp && iter_i >= 512 {
                let w_floor = (self.root_opp_total[k] / (3 * root_m as u32)).min(32);
                let mut floor_pick: Option<usize> = None;
                let mut best_key = (u32::MAX, u32::MAX);
                for i in 0..root_m {
                    let wn = self.root_world_own_n[k][i];
                    if wn < w_floor {
                        let key_i = (wn, self.root_own_n[i]);
                        if key_i < best_key {
                            best_key = key_i;
                            floor_pick = Some(i);
                        }
                    }
                }
                if let Some(fp) = floor_pick {
                    fp
                } else if let Some(ref bq) = self.bayes_row_q {
                    let tot = iter_i.max(1) as usize;
                    let c_sqrt_ln = c * if tot < 1024 {
                        u_lut.sqrt_ln_n[tot]
                    } else {
                        (tot as f64).ln().sqrt()
                    };
                    let mut best_i = 0usize;
                    let mut best_sc = f64::NEG_INFINITY;
                    for i in 0..root_m {
                        let ni_u = self.root_own_n[i] as usize;
                        if ni_u == 0 {
                            best_i = i;
                            break;
                        }
                        let emp_q = self.root_own_w[i] / (ni_u as f64);
                        let q = 0.5 * emp_q + 0.5 * bq[i];
                        let inv_sq = if ni_u < 1024 {
                            u_lut.inv_sqrt[ni_u]
                        } else {
                            1.0 / (ni_u as f64).sqrt()
                        };
                        let sc = q + c_sqrt_ln * inv_sq;
                        if sc > best_sc {
                            best_sc = sc;
                            best_i = i;
                        }
                    }
                    best_i
                } else {
                    select_ucb(
                        &self.root_own_n[..root_m],
                        &self.root_own_w[..root_m],
                        iter_i,
                        c,
                        true,
                        &mut self.rng,
                        u_lut,
                    )
                }
            } else {
                select_ucb(
                    &self.root_own_n[..root_m],
                    &self.root_own_w[..root_m],
                    iter_i,
                    c,
                    true,
                    &mut self.rng,
                    u_lut,
                )
            };
            let rj = select_ucb(
                &self.root_opp_n[k][..n_opp_k],
                &self.root_opp_w[k][..n_opp_k],
                self.root_opp_total[k],
                c,
                false,
                &mut self.rng,
                u_lut,
            );
            (ri, rj)
        };

        let root_acts = if own == 0 {
            [shared.root_own_acts[ri], opp_acts_k[rj]]
        } else {
            [opp_acts_k[rj], shared.root_own_acts[ri]]
        };

        let mut st = shared.init_states[k];
        let d1_pub_key = if use_d1_fold {
            let mut rec = D1ObsRecorder::new(info, own);
            step(&mut st, info, root_acts, &mut self.rng, &mut rec);
            if st.winner() == Winner::Ongoing {
                Some(compute_d1_public_key(
                    shared.root_own_acts[ri],
                    &st,
                    info,
                    own,
                    rec.obs,
                    &shared.world_max_hp[k],
                    &shared.world_max_hp_recip[k],
                    hp_buckets,
                ))
            } else {
                None
            }
        } else {
            step_noop(&mut st, info, root_acts, &mut self.rng);
            None
        };

        let DuctScratch {
            ref mut nodes,
            ref mut tt,
            ref mut d1_nodes,
            ref mut d1_tt,
            ref mut cert_cache,
            ref mut path,
        } = *scratch;

        path.clear();
        let mut d1_step: Option<(u32, u8)> = None;
        let mut depth: u16 = 1;
        let tt_cap = cfg.max_tt_nodes.saturating_mul(2);
        let val = loop {
            match st.winner() {
                Winner::P1 => break if own == 0 { 1.0 } else { 0.0 },
                Winner::P2 => break if own == 0 { 0.0 } else { 1.0 },
                Winner::Tie => break 0.5,
                Winner::Ongoing => {}
            }
            let can_cert = cfg.enable_cert
                && !(depth == 1 && d1_pub_key.is_some())
                && st.phase() == Phase::Normal
                && st.alive_count(0).min(st.alive_count(1)) == 1;
            if depth >= cfg.max_depth {
                if can_cert {
                    if let Some(cv) = cert_to_pov_val(certify_position(&st, info), own) {
                        self.cert_hits += 1;
                        break cv;
                    }
                }
                self.leaf_evals += 1;
                break eval(&st);
            }

            let use_bucketed_cert = cfg.bucket_cert_states && can_cert && hp_buckets > 0;
            if use_bucketed_cert {
                let exact_key = st.state_key() ^ world_salt;
                if let Some(cv) = cert_cache.get_or_eval(exact_key, &st, info, own) {
                    self.cert_hits += 1;
                    break cv;
                }
            }
            let key = if hp_buckets == 0 || (can_cert && !cfg.bucket_cert_states) {
                st.state_key() ^ world_salt
            } else {
                st.search_key(
                    &shared.world_max_hp[k],
                    &shared.world_max_hp_recip[k],
                    hp_buckets,
                ) ^ world_salt
            };
            let entry = tt.entry(key, tt_cap);
            if let Entry::Occupied(slot) = entry {
                let s_val = *slot;
                let defer_expand = (cfg.iterations / (k_cnt.max(1) as u32)) >= 16_000;
                let nid = if s_val < TT_CERT_DRAW {
                    s_val
                } else if s_val == TT_SEEN && defer_expand {
                    *slot = TT_SEEN_2;
                    self.leaf_evals += 1;
                    break eval(&st);
                } else if s_val == TT_SEEN || s_val == TT_SEEN_2 {
                    if nodes.len() >= cfg.max_tt_nodes {
                        self.leaf_evals += 1;
                        break eval(&st);
                    }
                    let (own_a, m) = if !cfg.enable_interior_noop_mask {
                        extract_actions(&st, info, own)
                    } else if depth == 1 && d1_pub_key.is_some() {
                        extract_public_root_actions(&[st], &[*info], own)
                    } else {
                        extract_interior_actions(&st, info, own)
                    };
                    let (opp_a, n) = if cfg.enable_interior_noop_mask {
                        extract_interior_actions(&st, info, opp)
                    } else {
                        extract_actions(&st, info, opp)
                    };
                    let (own_p, opp_p) = if use_puct {
                        policy_priors_both_u16(
                            &st, info, phys_ref, own, &own_a, m, &opp_a, n, false, false, 0.02,
                        )
                    } else {
                        ([0; MAX_MAT], [0; MAX_MAT])
                    };
                    let new_nid = nodes.len() as u32;
                    nodes.push(DuctNode::new(own_a, m, opp_a, n, own_p, opp_p));
                    *slot = new_nid;
                    new_nid
                } else {
                    self.cert_hits += 1;
                    break if s_val == TT_CERT_WIN {
                        1.0
                    } else if s_val == TT_CERT_LOSS {
                        0.0
                    } else {
                        0.5
                    };
                };
                let nd = &nodes[nid as usize];
                let m = nd.m as usize;
                let n = nd.n as usize;

                let d1_own_pick = if depth == 1 {
                    if let Some(pk) = d1_pub_key {
                        let d1_nid_opt = match d1_tt.entry(pk, cfg.max_tt_nodes) {
                            Entry::Occupied(sl) => {
                                let sv = *sl;
                                if sv < TT_CERT_DRAW {
                                    Some(sv)
                                } else if d1_nodes.len() < cfg.max_tt_nodes {
                                    let id = d1_nodes.len() as u32;
                                    d1_nodes.push(D1OwnNode::new(nd.own_acts, m, nd.own_prior));
                                    *sl = id;
                                    Some(id)
                                } else {
                                    None
                                }
                            }
                            Entry::Vacant(Some(sl)) => {
                                if d1_nodes.len() < cfg.max_tt_nodes {
                                    let id = d1_nodes.len() as u32;
                                    d1_nodes.push(D1OwnNode::new(nd.own_acts, m, nd.own_prior));
                                    *sl = id;
                                    Some(id)
                                } else {
                                    None
                                }
                            }
                            Entry::Vacant(None) => None,
                        };
                        d1_nid_opt.and_then(|d1_nid| {
                            let d1_nd = &d1_nodes[d1_nid as usize];
                            if d1_nd.m as usize == m && d1_nd.own_acts[..m] == nd.own_acts[..m] {
                                let ii = if use_puct {
                                    select_puct_compact(
                                        &d1_nd.own_n[..m],
                                        &d1_nd.own_w[..m],
                                        &d1_nd.own_prior[..m],
                                        d1_nd.visits,
                                        d1_nd.w_sum,
                                        puct_c as f32,
                                        puct_fpu_red as f32,
                                        true,
                                        u_lut,
                                    )
                                } else {
                                    let tot = d1_nd.visits.max(1) as usize;
                                    let c_sqrt_ln = c * if tot < 1024 {
                                        u_lut.sqrt_ln_n[tot]
                                    } else {
                                        (tot as f64).ln().sqrt()
                                    };
                                    select_ucb_compact(
                                        &d1_nd.own_n[..m],
                                        &d1_nd.own_w[..m],
                                        d1_nd.visits,
                                        c_sqrt_ln,
                                        true,
                                        &mut self.rng,
                                        u_lut,
                                    )
                                };
                                Some((d1_nid, ii))
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

                let (ii, jj) = if let Some((d1_nid, d1_ii)) = d1_own_pick {
                    d1_step = Some((d1_nid, d1_ii as u8));
                    let opp_j = if use_puct {
                        select_puct_compact(
                            &nd.opp_n[..n],
                            &nd.opp_w[..n],
                            &nd.opp_prior[..n],
                            nd.visits,
                            nd.w_sum,
                            puct_c as f32,
                            puct_fpu_red as f32,
                            false,
                            u_lut,
                        )
                    } else {
                        let tot = nd.visits.max(1) as usize;
                        let c_sqrt_ln = c * if tot < 1024 {
                            u_lut.sqrt_ln_n[tot]
                        } else {
                            (tot as f64).ln().sqrt()
                        };
                        select_ucb_compact(
                            &nd.opp_n[..n],
                            &nd.opp_w[..n],
                            nd.visits,
                            c_sqrt_ln,
                            false,
                            &mut self.rng,
                            u_lut,
                        )
                    };
                    (d1_ii, opp_j)
                } else if use_puct {
                    select_puct_pair(
                        &nd.own_n[..m],
                        &nd.own_w[..m],
                        &nd.own_prior[..m],
                        &nd.opp_n[..n],
                        &nd.opp_w[..n],
                        &nd.opp_prior[..n],
                        nd.visits,
                        nd.w_sum,
                        puct_c as f32,
                        puct_fpu_red as f32,
                        u_lut,
                    )
                } else {
                    let tot = nd.visits.max(1) as usize;
                    let c_sqrt_ln = c * if tot < 1024 {
                        u_lut.sqrt_ln_n[tot]
                    } else {
                        (tot as f64).ln().sqrt()
                    };
                    (
                        select_ucb_compact(
                            &nd.own_n[..m],
                            &nd.own_w[..m],
                            nd.visits,
                            c_sqrt_ln,
                            true,
                            &mut self.rng,
                            u_lut,
                        ),
                        select_ucb_compact(
                            &nd.opp_n[..n],
                            &nd.opp_w[..n],
                            nd.visits,
                            c_sqrt_ln,
                            false,
                            &mut self.rng,
                            u_lut,
                        ),
                    )
                };
                let acts = if own == 0 {
                    [nd.own_acts[ii], nd.opp_acts[jj]]
                } else {
                    [nd.opp_acts[jj], nd.own_acts[ii]]
                };
                path.push((nid, ii as u8, jj as u8));
                step_noop(&mut st, info, acts, &mut self.rng);
                depth = depth.saturating_add(1);
                continue;
            }

            if can_cert && !use_bucketed_cert {
                if let Some(cv) = cert_to_pov_val(certify_position(&st, info), own) {
                    if let Entry::Vacant(Some(slot)) = entry {
                        *slot = if cv > 0.75 {
                            TT_CERT_WIN
                        } else if cv < 0.25 {
                            TT_CERT_LOSS
                        } else {
                            TT_CERT_DRAW
                        };
                    }
                    self.cert_hits += 1;
                    break cv;
                }
            }
            if let Entry::Vacant(Some(_)) = entry {
                self.depth_exp_counts[(depth as usize).min(12)] += 1;
            }
            self.leaf_evals += 1;
            break eval(&st);
        };

        if depth > self.max_depth_reached {
            self.max_depth_reached = depth;
        }
        let val_f32 = val as f32;
        if let Some((d1_nid, d1_ii)) = d1_step {
            let d1_nd = &mut d1_nodes[d1_nid as usize];
            d1_nd.visits = d1_nd.visits.saturating_add(1);
            d1_nd.w_sum += val_f32;
            let i_u = d1_ii as usize;
            d1_nd.own_n[i_u] = d1_nd.own_n[i_u].saturating_add(1);
            d1_nd.own_w[i_u] += val_f32;
        }
        for &(nid, ii, jj) in path.iter() {
            let nd = &mut nodes[nid as usize];
            nd.visits = nd.visits.saturating_add(1);
            nd.w_sum += val_f32;
            let i_u = ii as usize;
            let j_u = jj as usize;
            nd.own_n[i_u] = nd.own_n[i_u].saturating_add(1);
            nd.own_w[i_u] += val_f32;
            nd.opp_n[j_u] = nd.opp_n[j_u].saturating_add(1);
            nd.opp_w[j_u] += val_f32;
        }
        if !is_forced {
            if cfg.use_endgame_root {
                self.endgame.record(
                    own,
                    ri,
                    val,
                    SimEndSummary {
                        winner: st.winner(),
                        turn: st.turn(),
                        alive: [st.alive_count(0), st.alive_count(1)],
                    },
                );
            }
            self.root_own_n[ri] = self.root_own_n[ri].saturating_add(1);
            self.root_own_w[ri] += val;
            self.root_opp_total[k] = self.root_opp_total[k].saturating_add(1);
            self.root_opp_n[k][rj] = self.root_opp_n[k][rj].saturating_add(1);
            self.root_opp_w[k][rj] += val;
            self.root_joint_n[k][ri][rj] = self.root_joint_n[k][ri][rj].saturating_add(1);
            self.root_joint_w[k][ri][rj] += val;
            self.root_world_own_n[k][ri] = self.root_world_own_n[k][ri].saturating_add(1);
            if self.std_iters >= self.lp_warmup {
                self.root_late_n[k][ri][rj] = self.root_late_n[k][ri][rj].saturating_add(1);
                self.root_late_w[k][ri][rj] += val;
            }
            self.std_iters = self.std_iters.saturating_add(1);
        }
        self.iters_done = self.iters_done.saturating_add(1);
        (k, rj, val)
    }

    fn endgame_best(&self, shared: &RootShared) -> Option<(usize, EndgameRegime)> {
        if !shared.cfg.use_endgame_root || shared.root_m <= 1 {
            return None;
        }
        let k_cnt = shared.infos.len();
        let info = self.endgame.analyze(
            &shared.root_own_acts[..shared.root_m],
            &self.root_own_n[..shared.root_m],
            &self.root_own_w[..shared.root_m],
            |i, n_i, mean_i| {
                let iter = (0..k_cnt).flat_map(|k| {
                    let n_k = shared.root_opp_acts[k].1;
                    (0..n_k).map(move |j| (self.root_joint_n[k][i][j], self.root_joint_w[k][i][j]))
                });
                reply_risk_and_mistake_ev(n_i, mean_i, iter)
            },
        )?;
        Some((info.chosen_idx, info.regime))
    }

    fn sole_candidate(&self, shared: &RootShared) -> Option<usize> {
        let m = shared.root_m;
        if m <= 1 {
            return Some(0);
        }
        let visits = &self.root_own_n[..m];
        let rewards = &self.root_own_w[..m];
        let leader = (0..m).max_by(|&a, &b| cmp_visits_then_mean(visits, rewards, a, b))?;
        let lead_n = visits[leader];
        if lead_n == 0 {
            return None;
        }
        let cutoff = ((lead_n as f64) * 0.125).ceil().max(16.0) as u32;
        let lead_q = rewards[leader] / f64::from(lead_n);
        for i in 0..m {
            if i == leader {
                continue;
            }
            let ni = visits[i];
            if ni == 0 || ni >= cutoff {
                return None;
            }
            let qi = rewards[i] / f64::from(ni);
            if lead_q - qi < 0.01 {
                return None;
            }
        }
        if let Some((eg_idx, _)) = self.endgame_best(shared) {
            if eg_idx != leader {
                return None;
            }
        }
        Some(leader)
    }

    fn build_fixed_search_result(
        &self,
        shared: &RootShared,
        tt_len: usize,
    ) -> SearchResult {
        let root_m = shared.root_m;
        let k_cnt = shared.infos.len();
        let cfg = &shared.cfg;
        let root_own_slice = &shared.root_own_acts[..root_m];
        let actual_iters = self.iters_done.max(1);
        let tot_f = actual_iters as f64;

        let mut pol = Vec::with_capacity(root_m);
        let mut act_q = Vec::with_capacity(root_m);
        let mut best_i = 0usize;
        let mut best_n = 0u32;
        let mut best_q = f64::NEG_INFINITY;
        let mut root_val = 0.0f64;
        for i in 0..root_m {
            let ni = self.root_own_n[i];
            let pi = ni as f64 / tot_f;
            let qi = if ni > 0 {
                (self.root_own_w[i] / f64::from(ni)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            pol.push(pi);
            act_q.push(qi);
            root_val += pi * qi;
            if ni > best_n || (ni == best_n && qi > best_q) {
                best_n = ni;
                best_q = qi;
                best_i = i;
            }
        }

        let mut endgame_override_idx: Option<usize> = None;
        if let Some((eg_i, regime)) = self.endgame_best(shared) {
            if matches!(
                regime,
                EndgameRegime::FastWin | EndgameRegime::SafeWin | EndgameRegime::ComebackLoss
            ) {
                endgame_override_idx = Some(eg_i);
            }
        }

        let use_root_lp = cfg.use_root_bayes_lp && root_m > 1;
        let late_total: u32 = self.std_iters.saturating_sub(self.lp_warmup);
        let mut play_pol = vec![0.0; root_m];
        let mut chosen_i = best_i;
        if let Some(eg_i) = endgame_override_idx {
            chosen_i = eg_i;
            play_pol[eg_i] = 1.0;
        } else if use_root_lp
            && actual_iters >= 256
            && (cfg.root_lp_v1 || (f64::from(best_n) / tot_f) <= 0.92)
        {
            let sol = solve_root_lp_helper(
                shared,
                &self.root_own_n,
                &self.root_own_w,
                &self.root_opp_n,
                &self.root_joint_n,
                &self.root_joint_w,
                &self.root_late_n,
                &self.root_late_w,
                late_total,
            );
            if sol.value > sol.row_security[best_i] + cfg.root_lp_mix_margin {
                let floor = cfg.mix_prob_floor.clamp(0.0, 0.5);
                let mut p_sum = 0.0;
                for i in 0..root_m {
                    if sol.row_strat[i] >= floor {
                        play_pol[i] = sol.row_strat[i];
                        p_sum += sol.row_strat[i];
                    }
                }
                if p_sum > 1e-12 {
                    for p in &mut play_pol {
                        *p /= p_sum;
                    }
                    let mut m_rng = FastRng::new(self.decision_seed ^ 0x517C_C1B7_2722_0A95);
                    let u = (m_rng.random(1_000_000) as f64) * 1e-6;
                    let mut acc = 0.0;
                    chosen_i = root_m - 1;
                    for (i, &p) in play_pol.iter().enumerate() {
                        acc += p;
                        if u < acc && p > 0.0 {
                            chosen_i = i;
                            break;
                        }
                    }
                    if play_pol[chosen_i] <= 0.0 {
                        chosen_i = best_i;
                    }
                } else {
                    play_pol[best_i] = 1.0;
                }
            } else {
                play_pol[best_i] = 1.0;
            }
        } else {
            play_pol[best_i] = 1.0;
        }

        let _ = k_cnt;
        SearchResult {
            own_actions: root_own_slice.to_vec(),
            policy: pol,
            play_policy: play_pol,
            chosen_action: root_own_slice[chosen_i],
            value: root_val.clamp(0.0, 1.0),
            v_lo: 0.0,
            v_hi: 1.0,
            action_q: act_q.clone(),
            action_security: act_q,
            nodes_expanded: actual_iters as usize,
            total_nodes: tt_len + 1,
            waves: 1,
            max_depth_reached: self.max_depth_reached,
            leaf_evals: self.leaf_evals,
            depth_exp_counts: self.depth_exp_counts,
            used_bound_solver: false,
            cert_hits: self.cert_hits,
            threads_stats: threads::stats(),
            opp_world_policies: build_opp_world_policies(shared, &self.root_opp_n),
        }
    }

    fn build_search_result(
        &self,
        shared: &RootShared,
        tt_len: usize,
        do_res: Option<&RootDoResult>,
    ) -> SearchResult {
        let root_m = shared.root_m;
        let root_own_slice = &shared.root_own_acts[..root_m];
        let std_tot = self.std_iters.max(1) as f64;
        let mut pol = Vec::with_capacity(root_m);
        let mut act_q = Vec::with_capacity(root_m);
        let mut best_i = 0usize;
        let mut best_n = 0u32;
        let mut best_q = f64::NEG_INFINITY;
        let mut root_val = 0.0f64;
        for i in 0..root_m {
            let ni = self.root_own_n[i];
            let pi = ni as f64 / std_tot;
            let qi = if ni > 0 {
                (self.root_own_w[i] / f64::from(ni)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            pol.push(pi);
            act_q.push(qi);
            root_val += pi * qi;
            if ni > best_n || (ni == best_n && qi > best_q) {
                best_n = ni;
                best_q = qi;
                best_i = i;
            }
        }
        let (chosen_action, play_pol, val, nodes_expanded) = if let Some(r) = do_res {
            let pp: Vec<f64> = r.policy[..root_m].to_vec();
            (
                r.chosen_action,
                pp,
                r.eq_val.clamp(0.0, 1.0),
                r.total_iters.max(self.iters_done) as usize,
            )
        } else {
            let mut pp = vec![0.0; root_m];
            pp[best_i] = 1.0;
            (
                root_own_slice[best_i],
                pp,
                root_val.clamp(0.0, 1.0),
                self.iters_done as usize,
            )
        };
        if self.std_iters == 0 {
            pol = play_pol.clone();
        }
        SearchResult {
            own_actions: root_own_slice.to_vec(),
            policy: pol,
            play_policy: play_pol,
            chosen_action,
            value: val,
            v_lo: 0.0,
            v_hi: 1.0,
            action_q: act_q.clone(),
            action_security: act_q,
            nodes_expanded,
            total_nodes: tt_len + 1,
            waves: 1,
            max_depth_reached: self.max_depth_reached,
            leaf_evals: self.leaf_evals,
            depth_exp_counts: self.depth_exp_counts,
            used_bound_solver: false,
            cert_hits: self.cert_hits,
            threads_stats: threads::stats(),
            opp_world_policies: build_opp_world_policies(shared, &self.root_opp_n),
        }
    }
}

struct IsDuctDoRunner<'a> {
    shared: &'a RootShared,
    scratch: &'a mut DuctScratch,
    state: &'a mut IsDuctDoState,
}

impl<'a> IsDuctDoRunner<'a> {
    fn build_search_result(&self, do_res: Option<&RootDoResult>) -> SearchResult {
        self.state
            .build_search_result(self.shared, self.scratch.tt.len(), do_res)
    }
}

impl<'a> RootDoOracle for IsDuctDoRunner<'a> {
    fn actions(&self) -> &[Action] {
        &self.shared.root_own_acts[..self.shared.root_m]
    }
    fn iterations(&self) -> u32 {
        self.state.iters_done
    }
    fn decision_seed(&self) -> u64 {
        self.state.decision_seed
    }
    fn root_visits(&self) -> &[u32] {
        &self.state.root_own_n[..self.shared.root_m]
    }
    fn root_rewards(&self) -> &[f64] {
        &self.state.root_own_w[..self.shared.root_m]
    }
    fn root_world_replies(&self) -> &[usize] {
        &self.state.world_replies
    }
    fn root_world_weights(&self) -> &[f64] {
        &self.shared.root_weights
    }
    fn root_world_fallback_reply(&self, world_k: usize, own_idx: usize) -> usize {
        let Some(&m) = self.state.world_replies.get(world_k) else {
            return 0;
        };
        (0..m)
            .filter(|&j| self.state.root_joint_n[world_k][own_idx][j] > 0)
            .min_by(|&a, &b| {
                let ma = self.state.root_joint_w[world_k][own_idx][a]
                    / f64::from(self.state.root_joint_n[world_k][own_idx][a]);
                let mb = self.state.root_joint_w[world_k][own_idx][b]
                    / f64::from(self.state.root_joint_n[world_k][own_idx][b]);
                ma.total_cmp(&mb)
            })
            .unwrap_or(0)
    }
    fn step_standard(&mut self, n: u32) -> u32 {
        for _ in 0..n {
            self.state.run_one_sim(self.shared, self.scratch, None);
        }
        self.state.iters_done
    }
    fn step_do_probe(
        &mut self,
        pick: &mut dyn FnMut(usize, usize) -> (usize, Option<usize>),
    ) -> (usize, usize, f64) {
        self.state
            .run_one_sim(self.shared, self.scratch, Some(pick))
    }
    fn endgame_best(&self) -> Option<(usize, EndgameRegime)> {
        self.state.endgame_best(self.shared)
    }
    fn sole_candidate(&self) -> Option<usize> {
        self.state.sole_candidate(self.shared)
    }
}

/// Aggregated root-level matrix & visit snapshot for position analysis (`EvalAnalyzer`).
#[derive(Clone, Debug)]
pub struct RootAnalysisCol {
    /// Representative engine action (moves identified by move ID, switches by target roster slot).
    pub action: Action,
    /// For move actions: canonical move ID (`gen2-castle-engine`).
    pub move_id: Option<u8>,
    /// For switch actions: opponent roster slot (`0..6`).
    pub switch_roster_slot: Option<usize>,
    /// World-weighted legality availability in `[0.0, 1.0]`.
    pub available: f64,
    /// Total visits to this opponent column across all own actions and worlds.
    pub total_visits: u32,
}

/// Complete root analysis snapshot exported by [`IsDuctRootDoSession::root_analysis_snapshot`].
#[derive(Clone, Debug)]
pub struct RootAnalysisSnapshot {
    pub own_actions: Vec<Action>,
    pub own_visits: Vec<u32>,
    pub own_means: Vec<f64>,
    pub opp_cols: Vec<RootAnalysisCol>,
    /// `cells[own_idx][opp_col_idx] = Some((visits, mean_winrate_for_own))`.
    pub cells: Vec<Vec<Option<(u32, f64)>>>,
    pub iterations: u32,
    pub top_world_state: BattleState,
    pub top_world_info: BattleStatic,
    pub top_opp_picked: [usize; 3],
    pub result: SearchResult,
}

/// Self-contained slice-invariant `IS-DUCT` / `SteppedRootDo` session (ideal for chunked
/// WASM frame-slicing, live CLI progress reporting, position analysis, and slice-invariance).
pub struct IsDuctRootDoSession {
    shared: RootShared,
    scratch: DuctScratch,
    state: IsDuctDoState,
    driver: Option<SteppedRootDo>,
    fixed_cap: u32,
    terminal_res: Option<SearchResult>,
}

impl IsDuctRootDoSession {
    pub fn new(
        worlds: &WorldSet,
        own_side: usize,
        cfg: &IsDuctConfig,
        seed: u64,
        do_cfg: RootDoConfig,
    ) -> Self {
        let own = own_side & 1;
        let opp = own ^ 1;
        let root = prepare_root(worlds);
        let mut terminal_res = root.terminal_result(own);

        // Match `search_worlds_is_duct`: soundly close multi-world 1v1 roots via `BeliefDag(d_fold=1)`.
        if terminal_res.is_none()
            && cfg.bound_work_budget > 0
            && cfg.delegate_1v1_to_dag
            && root.states.len() > 1
            && root.states.iter().all(is_normal_1v1)
        {
            let mut dag = BeliefDagConfig {
                leaf_kind: cfg.leaf_kind,
                bound_work_budget: cfg.bound_work_budget,
                enable_interior_noop_mask: cfg.enable_interior_noop_mask,
                ..BeliefDagConfig::default()
            };
            dag.node_budget = dag.node_budget.min(cfg.bound_work_budget as usize);
            dag.max_depth = dag.max_depth.min(cfg.max_depth.max(1));
            let dag_res = search_prepared(root.clone(), own, &dag, seed);
            if dag_res.v_hi - dag_res.v_lo <= 1e-4 {
                terminal_res = Some(dag_res);
            }
        }

        let SearchRoot {
            states: init_states,
            infos,
            weights: root_weights,
            opp_picked,
        } = root;
        let k_cnt = infos.len();
        let (root_own_acts, root_m) = if terminal_res.is_some() {
            ([Action::FIGHT; MAX_MAT], 1)
        } else if cfg.enable_interior_noop_mask {
            if k_cnt == 1 {
                extract_interior_actions(&init_states[0], &infos[0], own)
            } else {
                extract_public_root_actions(&init_states, &infos, own)
            }
        } else {
            extract_actions(&init_states[0], &infos[0], own)
        };

        // Match `search_worlds_is_duct`: close single-world (or non-delegated) 1v1 endgames directly.
        if terminal_res.is_none()
            && cfg.bound_work_budget > 0
            && (k_cnt == 1 || !cfg.delegate_1v1_to_dag)
        {
            let dag_cfg = BeliefDagConfig {
                d_fold: 0,
                leaf_kind: cfg.leaf_kind,
                enable_endgame_solver: true,
                bound_work_budget: cfg.bound_work_budget,
                ..BeliefDagConfig::default()
            };
            if let Some(res) = try_solve_1v1_endgame_root(
                &init_states,
                &infos,
                &root_weights,
                own,
                &root_own_acts[..root_m],
                &dag_cfg,
                seed,
            ) {
                terminal_res = Some(res);
            }
        }
        let mut cdf = Vec::with_capacity(k_cnt);
        let mut acc = 0.0;
        for &w in &root_weights {
            acc += w;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let vnet_w: Option<Arc<VnetWeights>> = match cfg.leaf_kind {
            LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
            LeafKind::VnetAlt => get_global_vnet_alt_arc(),
            _ => None,
        };
        let vnet_w_ref = vnet_w.as_deref();
        let mut world_luts = Vec::new();
        let mut physics_luts = Vec::new();
        let mut cf_luts = Vec::new();
        if cfg.leaf_kind == LeafKind::CfV8 {
            cf_luts = infos.iter().map(CfV8WorldLut::new).collect();
            if let Some(w) = vnet_w_ref.filter(|_| (do_cfg.total_cap as usize) >= 256 * k_cnt) {
                world_luts = infos
                    .iter()
                    .map(|inf| VnetWorldLut::new_with_weights(inf, w))
                    .collect();
            } else {
                physics_luts = infos.iter().map(PhysicsWorldLut::new).collect();
            }
        } else if let Some(w) = vnet_w_ref {
            world_luts = infos
                .iter()
                .enumerate()
                .map(|(k, inf)| {
                    let mut lut = VnetWorldLut::new_with_weights(inf, w);
                    lut.prime_v10_root_bench_cache(&init_states[k], inf, w);
                    lut
                })
                .collect();
        } else if do_cfg.total_cap as usize >= 32 * k_cnt {
            physics_luts = infos.iter().map(PhysicsWorldLut::new).collect();
        }
        let mut world_max_hp = vec![[[1u16; 3]; 2]; k_cnt];
        let mut world_max_hp_recip = vec![[[1u32; 3]; 2]; k_cnt];
        for (k, inf) in infos.iter().enumerate() {
            for s in 0..2 {
                for sl in 0..3 {
                    let mhp = inf.mon(s, sl).max_hp().max(1);
                    world_max_hp[k][s][sl] = mhp;
                    world_max_hp_recip[k][s][sl] =
                        (((1u64 << 32) + (mhp as u64) - 1) / (mhp as u64)) as u32;
                }
            }
        }
        let mut root_opp_acts = Vec::with_capacity(k_cnt);
        for k in 0..k_cnt {
            root_opp_acts.push(if terminal_res.is_some() {
                ([Action::FIGHT; MAX_MAT], 1)
            } else if cfg.enable_interior_noop_mask {
                extract_interior_actions(&init_states[k], &infos[k], opp)
            } else {
                extract_actions(&init_states[k], &infos[k], opp)
            });
        }
        let shared = RootShared {
            init_states,
            infos,
            root_weights,
            opp_picked,
            cdf,
            world_luts,
            physics_luts,
            cf_luts,
            world_max_hp,
            world_max_hp_recip,
            root_own_acts,
            root_m,
            root_opp_acts,
            vnet_w,
            own,
            opp,
            cfg: *cfg,
        };
        let state = IsDuctDoState::new(&shared, seed);
        let (driver, fixed_cap) = if cfg.use_root_do {
            (Some(SteppedRootDo::new(do_cfg)), do_cfg.total_cap)
        } else {
            (None, cfg.iterations.max(1))
        };
        Self {
            shared,
            scratch: DuctScratch::new(),
            state,
            driver,
            fixed_cap,
            terminal_res,
        }
    }

    pub fn step(&mut self, n: u32) -> u32 {
        if self.terminal_res.is_some() {
            return 0;
        }
        match self.driver {
            Some(ref mut drv) => {
                let mut runner = IsDuctDoRunner {
                    shared: &self.shared,
                    scratch: &mut self.scratch,
                    state: &mut self.state,
                };
                drv.step(&mut runner, n)
            }
            None => {
                let rem = self.fixed_cap.saturating_sub(self.state.iters_done);
                let chunk = n.min(rem);
                for _ in 0..chunk {
                    self.state.run_one_sim(&self.shared, &mut self.scratch, None);
                }
                self.state.iters_done
            }
        }
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.terminal_res.is_some()
            || match &self.driver {
                Some(drv) => drv.is_done(),
                None => self.state.iters_done >= self.fixed_cap,
            }
    }

    #[inline]
    pub fn iterations(&self) -> u32 {
        if let Some(ref tr) = self.terminal_res {
            tr.nodes_expanded as u32
        } else {
            self.state.iters_done
        }
    }

    #[inline]
    pub fn result(&self) -> Option<&RootDoResult> {
        self.driver.as_ref().and_then(|d| d.result())
    }

    pub fn to_search_result(&self) -> SearchResult {
        if let Some(ref tr) = self.terminal_res {
            return tr.clone();
        }
        match &self.driver {
            Some(drv) => self
                .state
                .build_search_result(&self.shared, self.scratch.tt.len(), drv.result()),
            None => self
                .state
                .build_fixed_search_result(&self.shared, self.scratch.tt.len()),
        }
    }

    /// Export root visits, joint payoff matrix across opponent actions, and top belief world
    /// for position-analysis UIs (`EvalAnalyzer`).
    pub fn root_analysis_snapshot(&self) -> RootAnalysisSnapshot {
        let res = self.to_search_result();
        let own_m = self.shared.root_m;
        let own_actions = self.shared.root_own_acts[..own_m].to_vec();
        let own_visits: Vec<u32> = if self.terminal_res.is_some() {
            let n_tot = res.nodes_expanded.max(1) as f64;
            res.policy
                .iter()
                .map(|&p| (p * n_tot).round() as u32)
                .collect()
        } else {
            self.state.root_own_n[..own_m].to_vec()
        };
        let own_means: Vec<f64> = if self.terminal_res.is_some() {
            res.action_q.clone()
        } else {
            (0..own_m)
                .map(|i| {
                    let ni = self.state.root_own_n[i];
                    if ni > 0 {
                        (self.state.root_own_w[i] / f64::from(ni)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    }
                })
                .collect()
        };

        // Group opponent actions across worlds by semantic identity:
        // - Moves by canonical move ID
        // - Switches by opponent roster slot `0..6`
        // - `Action::FIGHT` (Struggle) as a single column
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum OppColKey {
            Move(u8),
            Switch(usize),
            Fight,
        }
        let mut keys: Vec<OppColKey> = Vec::new();
        let mut cols: Vec<RootAnalysisCol> = Vec::new();
        let mut cell_n: Vec<Vec<u32>> = vec![Vec::new(); own_m];
        let mut cell_w: Vec<Vec<f64>> = vec![Vec::new(); own_m];

        let opp = self.shared.opp;
        for (k, info) in self.shared.infos.iter().enumerate() {
            let w_k = self.shared.root_weights[k];
            let opp_act_pi = self.shared.init_states[k].active_idx(opp);
            let opp_mon = info.mon(opp, opp_act_pi);
            let (opp_acts, n_k) = &self.shared.root_opp_acts[k];
            for j in 0..*n_k {
                let act = opp_acts[j];
                let (key, move_id, switch_roster_slot) = if act.is_switch() {
                    let pi = act.switch_target();
                    let r_slot = self.shared.opp_picked[k].get(pi).copied().unwrap_or(pi);
                    (OppColKey::Switch(r_slot), None, Some(r_slot))
                } else if act == Action::FIGHT {
                    (OppColKey::Fight, Some(gen2_castle_engine::dex_data::MOVE_STRUGGLE), None)
                } else if act.0 < 4 {
                    let mid = opp_mon.moves[act.0 as usize];
                    (OppColKey::Move(mid), Some(mid), None)
                } else {
                    continue;
                };
                let c_idx = if let Some(pos) = keys.iter().position(|&x| x == key) {
                    pos
                } else {
                    keys.push(key);
                    cols.push(RootAnalysisCol {
                        action: act,
                        move_id,
                        switch_roster_slot,
                        available: 0.0,
                        total_visits: 0,
                    });
                    for row in &mut cell_n {
                        row.push(0);
                    }
                    for row in &mut cell_w {
                        row.push(0.0);
                    }
                    cols.len() - 1
                };
                cols[c_idx].available += w_k;
                if self.terminal_res.is_none() {
                    for i in 0..own_m {
                        let nj = self.state.root_joint_n[k][i][j];
                        if nj > 0 {
                            cell_n[i][c_idx] = cell_n[i][c_idx].saturating_add(nj);
                            cell_w[i][c_idx] += self.state.root_joint_w[k][i][j];
                            cols[c_idx].total_visits = cols[c_idx].total_visits.saturating_add(nj);
                        }
                    }
                }
            }
        }
        for col in &mut cols {
            col.available = col.available.clamp(0.0, 1.0);
        }

        let mut col_order: Vec<usize> = (0..cols.len()).collect();
        col_order.sort_by(|&a, &b| {
            cols[b]
                .total_visits
                .cmp(&cols[a].total_visits)
                .then_with(|| cols[b].available.total_cmp(&cols[a].available))
        });

        let opp_cols: Vec<RootAnalysisCol> = col_order.iter().map(|&c| cols[c].clone()).collect();
        let cells: Vec<Vec<Option<(u32, f64)>>> = (0..own_m)
            .map(|i| {
                col_order
                    .iter()
                    .map(|&c| {
                        let n = cell_n[i][c];
                        if n > 0 {
                            Some((n, (cell_w[i][c] / f64::from(n)).clamp(0.0, 1.0)))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();

        RootAnalysisSnapshot {
            own_actions,
            own_visits,
            own_means,
            opp_cols,
            cells,
            iterations: self.iterations(),
            top_world_state: self.shared.init_states[0],
            top_world_info: self.shared.infos[0],
            top_opp_picked: self.shared.opp_picked[0],
            result: res,
        }
    }
}

// =========================================================================
// Wave-Synchronous World-Partitioned Parallel `SteppedRootDo` (Native & WASM)
// =========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StandardWorldDelta {
    pub world_k: usize,
    pub d_opp_n: [u32; MAX_MAT],
    pub d_opp_w: [f64; MAX_MAT],
    pub d_opp_total: u32,
    pub d_world_own_n: [u32; MAX_MAT],
    pub d_joint_n: [[u32; MAX_MAT]; MAX_MAT],
    pub d_joint_w: [[f64; MAX_MAT]; MAX_MAT],
    pub d_late_n: [[u32; MAX_MAT]; MAX_MAT],
    pub d_late_w: [[f64; MAX_MAT]; MAX_MAT],
}

/// Per-shard wave execution command (native zero-copy or WASM `MessagePort` JSON/bytes).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardWaveExecCmd {
    pub n_sims: u32,
    pub cmd: RootDoWaveCmd,
    pub std_iters_base: u32,
    pub lp_warmup: u32,
    pub root_own_n: [u32; MAX_MAT],
    pub root_own_w: [f64; MAX_MAT],
    pub bayes_row_q: Option<[f64; MAX_MAT]>,
    /// World-agnostic own-action sampling distribution computed by the coordinator from
    /// unbiased global statistics (`sum == 1.0` over active indices). Every shard follows
    /// this exact distribution via deficit scheduling so world-private rewards never bias
    /// own-action visit frequencies (eliminating clairvoyance / Simpson's paradox).
    #[serde(default)]
    pub action_probs: [f64; MAX_MAT],
}

/// Plan a world-agnostic action sampling distribution `p[0..m]` (`sum == 1.0`) for a coupled
/// wave (`Standard` or `OwnBr`) from unbiased global statistics `(global_n, global_w)`.
fn plan_world_agnostic_action_probs(
    m: usize,
    global_n: &[u32],
    global_w: &[f64],
    global_tot: u32,
    bayes_row_q: Option<&[f64; MAX_MAT]>,
    c: f64,
    n_wave: u32,
) -> [f64; MAX_MAT] {
    let mut probs = [0.0f64; MAX_MAT];
    let m_eff = m.min(MAX_MAT);
    if m_eff == 0 {
        return probs;
    }
    if m_eff == 1 {
        probs[0] = 1.0;
        return probs;
    }
    let any_zero = (0..m_eff).any(|i| global_n.get(i).copied().unwrap_or(0) == 0);
    if any_zero || global_tot == 0 {
        let u = 1.0 / (m_eff as f64);
        for p in &mut probs[..m_eff] {
            *p = u;
        }
        return probs;
    }

    let mut q = [0.5f64; MAX_MAT];
    let mut vn = [1u32; MAX_MAT];
    for i in 0..m_eff {
        let ni = global_n[i].max(1);
        vn[i] = ni;
        let emp = global_w[i] / f64::from(ni);
        q[i] = if let Some(bq) = bayes_row_q {
            0.5 * emp + 0.5 * bq[i]
        } else {
            emp
        };
    }

    let steps = n_wave.clamp(64, 4_096);
    let mut vtot = global_tot.max(m_eff as u32);
    let mut alloc = [0u32; MAX_MAT];
    for _ in 0..steps {
        let ln_t = f64::from(vtot).ln();
        let mut best_i = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        for i in 0..m_eff {
            let sc = q[i] + c * (ln_t / f64::from(vn[i])).sqrt();
            if sc > best_sc {
                best_sc = sc;
                best_i = i;
            }
        }
        vn[best_i] = vn[best_i].saturating_add(1);
        vtot = vtot.saturating_add(1);
        alloc[best_i] += 1;
    }
    let inv = 1.0 / f64::from(steps);
    for i in 0..m_eff {
        probs[i] = f64::from(alloc[i]) * inv;
    }
    probs
}

fn compute_wave_action_probs(
    shared: &RootShared,
    state: &IsDuctDoState,
    cmd: &RootDoWaveCmd,
) -> [f64; MAX_MAT] {
    match cmd {
        RootDoWaveCmd::Standard { n_sims } => {
            let bq = if shared.cfg.use_root_bayes_lp && state.std_iters >= 512 {
                state.bayes_row_q.as_ref()
            } else {
                None
            };
            plan_world_agnostic_action_probs(
                shared.root_m,
                &state.root_own_n,
                &state.root_own_w,
                state.std_iters,
                bq,
                shared.cfg.ucb_c,
                *n_sims,
            )
        }
        RootDoWaveCmd::OwnBr {
            n_sims,
            elig_idxs,
            o_n_base,
            o_w_base,
            done_base,
            ..
        } => plan_world_agnostic_action_probs(
            elig_idxs.len(),
            o_n_base,
            o_w_base,
            *done_base,
            None,
            0.4,
            *n_sims,
        ),
        RootDoWaveCmd::OppBr { .. } | RootDoWaveCmd::Polish { .. } => [0.0; MAX_MAT],
    }
}

/// Per-shard wave output returned to coordinator for deterministic `0..W` reduction.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardWaveExecOut {
    pub iters_done: u32,
    pub max_depth_reached: u16,
    pub leaf_evals: usize,
    pub cert_hits: usize,
    pub depth_exp_counts: [u32; 13],
    pub tt_len: usize,
    pub d_own_n: [u32; MAX_MAT],
    pub d_own_w: [f64; MAX_MAT],
    pub std_worlds: Vec<StandardWorldDelta>,
    pub endgame_w2: [f64; MAX_MAT],
    pub endgame_win_n: [u32; MAX_MAT],
    pub endgame_loss_n: [u32; MAX_MAT],
    pub endgame_win_turns: [f64; MAX_MAT],
    pub endgame_survive_turns: [f64; MAX_MAT],
    pub opp_br_worlds: Vec<OppBrWorldDelta>,
    pub polish_worlds: Vec<PolishWorldDelta>,
    pub own_br_d_n: Vec<u32>,
    pub own_br_d_w: Vec<f64>,
}

/// Persistent world-partitioned worker shard keeping its own `DuctScratch` (private `DuctTt`,
/// `Vec<DuctNode>`, `CertCache`) across all phases and waves of a battle decision.
pub struct BattleShardWorker {
    shared: Arc<RootShared>,
    plan: WorldShardPlan,
    shard_tt_cap: usize,
    rng: FastRng,
    scratch: DuctScratch,
    root_opp_n: Vec<[u32; MAX_MAT]>,
    root_opp_w: Vec<[f64; MAX_MAT]>,
    root_opp_total: Vec<u32>,
    root_world_own_n: Vec<[u32; MAX_MAT]>,
    own_br_phase_seq: u32,
    own_br_n_rep: Vec<Vec<Vec<u32>>>,
    own_br_n_rep_tot: Vec<Vec<u32>>,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_has_hot_loop_isa() -> bool {
    #[cfg(all(
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "popcnt",
        target_feature = "sse4.2"
    ))]
    {
        true
    }
    #[cfg(not(all(
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "popcnt",
        target_feature = "sse4.2"
    )))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static DETECTED: AtomicU8 = AtomicU8::new(0);
        let mut m = DETECTED.load(Ordering::Relaxed);
        if m == 0 {
            m = if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("popcnt")
                && std::arch::is_x86_feature_detected!("sse4.2")
            {
                2
            } else {
                1
            };
            DETECTED.store(m, Ordering::Relaxed);
        }
        m == 2
    }
}

impl BattleShardWorker {
    fn new(
        shared: Arc<RootShared>,
        plan: WorldShardPlan,
        seed: u64,
        scratch: DuctScratch,
    ) -> Self {
        let lw = plan.worlds.len();
        let shard_tt_cap = ((shared.cfg.max_tt_nodes as f64 * plan.weight * 1.5).ceil() as usize)
            .clamp(32_768, shared.cfg.max_tt_nodes);
        let w_seed = seed
            ^ 0xA076_1D64_78BD_642F
            ^ ((plan.shard_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self {
            shared,
            plan,
            shard_tt_cap,
            rng: FastRng::new(w_seed),
            scratch,
            root_opp_n: vec![[0; MAX_MAT]; lw],
            root_opp_w: vec![[0.0; MAX_MAT]; lw],
            root_opp_total: vec![0; lw],
            root_world_own_n: vec![[0; MAX_MAT]; lw],
            own_br_phase_seq: u32::MAX,
            own_br_n_rep: Vec::new(),
            own_br_n_rep_tot: Vec::new(),
        }
    }

    /// Build a standalone shard worker from a binary `init_blob` (for WASM multi-worker helpers).
    pub fn from_init_bytes(bytes: &[u8], plan: WorldShardPlan) -> Result<Self, String> {
        let (shared, seed) = decode_root_shared_bytes(bytes)?;
        let max_nodes = ((shared.cfg.max_tt_nodes as f64 * plan.weight * 1.5).ceil() as usize)
            .clamp(16_384, shared.cfg.max_tt_nodes);
        let scratch = DuctScratch::with_capacity(max_nodes);
        Ok(Self::new(Arc::new(shared), plan, seed, scratch))
    }

    #[inline(always)]
    fn draw_local_world(&mut self) -> usize {
        let lw = self.plan.worlds.len();
        if lw <= 1 {
            return 0;
        }
        let u = (self.rng.random(1_000_000) as f64) * 1e-6;
        for (idx, &cp) in self.plan.local_cdf.iter().enumerate() {
            if u < cp {
                return idx;
            }
        }
        lw - 1
    }

    #[inline(always)]
    fn sim_tree_descend(
        shared: &RootShared,
        scratch: &mut DuctScratch,
        rng: &mut FastRng,
        shard_tt_cap: usize,
        k: usize,
        ri: usize,
        rj: usize,
        max_depth_reached: &mut u16,
        leaf_evals: &mut usize,
        cert_hits: &mut usize,
        depth_exp_counts: &mut [u32; 13],
    ) -> (f64, SimEndSummary) {
        let cfg = &shared.cfg;
        let own = shared.own;
        let opp = shared.opp;
        let hp_buckets = cfg.hp_buckets;
        let vnet_w_ref = shared.vnet_w.as_deref();
        let use_puct = cfg.use_interior_puct;
        let c = cfg.ucb_c;
        let puct_c = cfg.puct_c;
        let puct_fpu_red = cfg.puct_fpu_red;
        let u_lut = ucb_lut();
        let k_cnt = shared.infos.len();
        let defer_expand = (cfg.iterations / (k_cnt.max(1) as u32)) >= 16_000;
        let world_salt = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

        let info = &shared.infos[k];
        let lut_ref = shared.world_luts.get(k);
        let phys_ref = lut_ref
            .map(|l| &l.phys_lut)
            .or_else(|| shared.physics_luts.get(k));
        let cf_ref = shared.cf_luts.get(k);
        let eval = |st: &BattleState| {
            eval_leaf_pov_ctx(
                st,
                info,
                own,
                cfg.leaf_kind,
                vnet_w_ref,
                lut_ref,
                phys_ref,
                cf_ref,
            )
        };
        let (ref opp_acts_k, _) = shared.root_opp_acts[k];
        let root_acts = if own == 0 {
            [shared.root_own_acts[ri], opp_acts_k[rj]]
        } else {
            [opp_acts_k[rj], shared.root_own_acts[ri]]
        };

        let mut st = shared.init_states[k];
        step_noop(&mut st, info, root_acts, rng);

        let DuctScratch {
            ref mut nodes,
            ref mut tt,
            ref mut cert_cache,
            ref mut path,
            ..
        } = *scratch;

        path.clear();
        let mut depth: u16 = 1;
        let tt_cap = shard_tt_cap.saturating_mul(2);
        let val = loop {
            match st.winner() {
                Winner::P1 => break if own == 0 { 1.0 } else { 0.0 },
                Winner::P2 => break if own == 0 { 0.0 } else { 1.0 },
                Winner::Tie => break 0.5,
                Winner::Ongoing => {}
            }
            let can_cert = cfg.enable_cert
                && st.phase() == Phase::Normal
                && st.alive_count(0).min(st.alive_count(1)) == 1;
            if depth >= cfg.max_depth {
                if can_cert {
                    if let Some(cv) = cert_to_pov_val(certify_position(&st, info), own) {
                        *cert_hits += 1;
                        break cv;
                    }
                }
                *leaf_evals += 1;
                break eval(&st);
            }
            let use_bucketed_cert = cfg.bucket_cert_states && can_cert && hp_buckets > 0;
            if use_bucketed_cert {
                let exact_key = st.state_key() ^ world_salt;
                if let Some(cv) = cert_cache.get_or_eval(exact_key, &st, info, own) {
                    *cert_hits += 1;
                    break cv;
                }
            }
            let key = if hp_buckets == 0 || (can_cert && !cfg.bucket_cert_states) {
                st.state_key() ^ world_salt
            } else {
                st.search_key(
                    &shared.world_max_hp[k],
                    &shared.world_max_hp_recip[k],
                    hp_buckets,
                ) ^ world_salt
            };
            let entry = tt.entry(key, tt_cap);
            if let Entry::Occupied(slot) = entry {
                let s_val = *slot;
                let nid = if s_val < TT_CERT_DRAW {
                    s_val
                } else if s_val == TT_SEEN && defer_expand {
                    *slot = TT_SEEN_2;
                    *leaf_evals += 1;
                    break eval(&st);
                } else if s_val == TT_SEEN || s_val == TT_SEEN_2 {
                    if nodes.len() >= shard_tt_cap {
                        *leaf_evals += 1;
                        break eval(&st);
                    }
                    let (own_a, m) = if cfg.enable_interior_noop_mask {
                        extract_interior_actions(&st, info, own)
                    } else {
                        extract_actions(&st, info, own)
                    };
                    let (opp_a, n) = if cfg.enable_interior_noop_mask {
                        extract_interior_actions(&st, info, opp)
                    } else {
                        extract_actions(&st, info, opp)
                    };
                    let (own_p, opp_p) = if use_puct {
                        policy_priors_both_u16(
                            &st, info, phys_ref, own, &own_a, m, &opp_a, n, false, false, 0.02,
                        )
                    } else {
                        ([0; MAX_MAT], [0; MAX_MAT])
                    };
                    let new_nid = nodes.len() as u32;
                    nodes.push(DuctNode::new(own_a, m, opp_a, n, own_p, opp_p));
                    *slot = new_nid;
                    new_nid
                } else {
                    *cert_hits += 1;
                    break if s_val == TT_CERT_WIN {
                        1.0
                    } else if s_val == TT_CERT_LOSS {
                        0.0
                    } else {
                        0.5
                    };
                };
                let nd = &nodes[nid as usize];
                let m = nd.m as usize;
                let n = nd.n as usize;
                let (ii, jj) = if use_puct {
                    select_puct_pair(
                        &nd.own_n[..m],
                        &nd.own_w[..m],
                        &nd.own_prior[..m],
                        &nd.opp_n[..n],
                        &nd.opp_w[..n],
                        &nd.opp_prior[..n],
                        nd.visits,
                        nd.w_sum,
                        puct_c as f32,
                        puct_fpu_red as f32,
                        u_lut,
                    )
                } else {
                    let tot = nd.visits.max(1) as usize;
                    let c_sqrt_ln = c * if tot < 1024 {
                        u_lut.sqrt_ln_n[tot]
                    } else {
                        (tot as f64).ln().sqrt()
                    };
                    (
                        select_ucb_compact(
                            &nd.own_n[..m],
                            &nd.own_w[..m],
                            nd.visits,
                            c_sqrt_ln,
                            true,
                            rng,
                            u_lut,
                        ),
                        select_ucb_compact(
                            &nd.opp_n[..n],
                            &nd.opp_w[..n],
                            nd.visits,
                            c_sqrt_ln,
                            false,
                            rng,
                            u_lut,
                        ),
                    )
                };
                let acts = if own == 0 {
                    [nd.own_acts[ii], nd.opp_acts[jj]]
                } else {
                    [nd.opp_acts[jj], nd.own_acts[ii]]
                };
                path.push((nid, ii as u8, jj as u8));
                step_noop(&mut st, info, acts, rng);
                depth = depth.saturating_add(1);
                continue;
            }
            if can_cert && !use_bucketed_cert {
                if let Some(cv) = cert_to_pov_val(certify_position(&st, info), own) {
                    if let Entry::Vacant(Some(slot)) = entry {
                        *slot = if cv > 0.75 {
                            TT_CERT_WIN
                        } else if cv < 0.25 {
                            TT_CERT_LOSS
                        } else {
                            TT_CERT_DRAW
                        };
                    }
                    *cert_hits += 1;
                    break cv;
                }
            }
            if let Entry::Vacant(Some(_)) = entry {
                depth_exp_counts[(depth as usize).min(12)] += 1;
            }
            *leaf_evals += 1;
            break eval(&st);
        };

        if depth > *max_depth_reached {
            *max_depth_reached = depth;
        }
        let val_f32 = val as f32;
        for &(nid, ii, jj) in path.iter() {
            let nd = &mut nodes[nid as usize];
            nd.visits = nd.visits.saturating_add(1);
            nd.w_sum += val_f32;
            let i_u = ii as usize;
            let j_u = jj as usize;
            nd.own_n[i_u] = nd.own_n[i_u].saturating_add(1);
            nd.own_w[i_u] += val_f32;
            nd.opp_n[j_u] = nd.opp_n[j_u].saturating_add(1);
            nd.opp_w[j_u] += val_f32;
        }
        (
            val,
            SimEndSummary {
                winner: st.winner(),
                turn: st.turn(),
                alive: [st.alive_count(0), st.alive_count(1)],
            },
        )
    }

    pub fn run_wave(&mut self, exec: &ShardWaveExecCmd) -> ShardWaveExecOut {
        #[cfg(target_arch = "x86_64")]
        if x86_has_hot_loop_isa() {
            return unsafe { self.run_wave_avx2(exec) };
        }
        self.run_wave_impl(exec)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt,sse4.2")]
    unsafe fn run_wave_avx2(&mut self, exec: &ShardWaveExecCmd) -> ShardWaveExecOut {
        self.run_wave_impl(exec)
    }

    #[inline(always)]
    fn run_wave_impl(&mut self, exec: &ShardWaveExecCmd) -> ShardWaveExecOut {
        let mut out = ShardWaveExecOut {
            iters_done: 0,
            max_depth_reached: 0,
            leaf_evals: 0,
            cert_hits: 0,
            depth_exp_counts: [0; 13],
            tt_len: self.scratch.tt.len(),
            d_own_n: [0; MAX_MAT],
            d_own_w: [0.0; MAX_MAT],
            std_worlds: Vec::new(),
            endgame_w2: [0.0; MAX_MAT],
            endgame_win_n: [0; MAX_MAT],
            endgame_loss_n: [0; MAX_MAT],
            endgame_win_turns: [0.0; MAX_MAT],
            endgame_survive_turns: [0.0; MAX_MAT],
            opp_br_worlds: Vec::new(),
            polish_worlds: Vec::new(),
            own_br_d_n: Vec::new(),
            own_br_d_w: Vec::new(),
        };
        let n_sims = exec.n_sims;
        if n_sims == 0 {
            return out;
        }
        let shared = Arc::clone(&self.shared);
        let cfg = &shared.cfg;
        let root_m = shared.root_m;
        let own = shared.own;
        let c = cfg.ucb_c;
        let use_root_lp = cfg.use_root_bayes_lp && root_m > 1;
        let u_lut = ucb_lut();
        let lw = self.plan.worlds.len();

        match &exec.cmd {
            RootDoWaveCmd::Standard { .. } => {
                let mut local_own_alloc = [0u32; MAX_MAT];
                let mut local_own_tot = 0u32;
                let tie_off = self.plan.shard_idx % root_m.max(1);
                let inv_w = (1.0 / self.plan.weight.max(1e-6)).min(32.0);
                let mut wd: Vec<StandardWorldDelta> = self
                    .plan
                    .worlds
                    .iter()
                    .map(|&k| StandardWorldDelta {
                        world_k: k,
                        d_opp_n: [0; MAX_MAT],
                        d_opp_w: [0.0; MAX_MAT],
                        d_opp_total: 0,
                        d_world_own_n: [0; MAX_MAT],
                        d_joint_n: [[0; MAX_MAT]; MAX_MAT],
                        d_joint_w: [[0.0; MAX_MAT]; MAX_MAT],
                        d_late_n: [[0; MAX_MAT]; MAX_MAT],
                        d_late_w: [[0.0; MAX_MAT]; MAX_MAT],
                    })
                    .collect();
                let mut eg = if cfg.use_endgame_root {
                    let st0 = &shared.init_states[0];
                    let base_off = u16::from(matches!(
                        st0.phase(),
                        Phase::ForceSwitchP1
                            | Phase::ForceSwitchP2
                            | Phase::ForceSwitchBoth
                            | Phase::BatonPassP1
                            | Phase::BatonPassP2
                    ));
                    Some(EndgameRootStats::empty_for_record(
                        root_m,
                        st0.turn(),
                        base_off,
                    ))
                } else {
                    None
                };

                for sim_i in 0..n_sims {
                    let lwi = self.draw_local_world();
                    let k = self.plan.worlds[lwi];
                    let n_opp_k = shared.root_opp_acts[k].1;
                    let approx_global_std =
                        exec.std_iters_base.saturating_add(((sim_i as f64) * inv_w) as u32);
                    let mut ri = tie_off;
                    let mut picked_floor = false;
                    if use_root_lp && approx_global_std >= 512 {
                        let w_floor = (self.root_opp_total[lwi] / (3 * root_m as u32)).min(32);
                        let mut best_key = (u32::MAX, u32::MAX);
                        for idx in 0..root_m {
                            let i = (idx + tie_off) % root_m;
                            let wn = self.root_world_own_n[lwi][i];
                            if wn < w_floor {
                                let key_i = (wn, local_own_alloc[i]);
                                if key_i < best_key {
                                    best_key = key_i;
                                    ri = i;
                                    picked_floor = true;
                                }
                            }
                        }
                    }
                    if !picked_floor {
                        // World-agnostic deficit scheduling over coordinator's unbiased global
                        // action distribution (zero clairvoyance / zero Simpson's paradox).
                        let next_n = f64::from(local_own_tot + 1);
                        let mut best_def = f64::NEG_INFINITY;
                        for idx in 0..root_m {
                            let i = (idx + tie_off) % root_m;
                            let p = exec.action_probs[i];
                            if p <= 0.0 {
                                continue;
                            }
                            let def = p * next_n - f64::from(local_own_alloc[i]);
                            if def > best_def {
                                best_def = def;
                                ri = i;
                            }
                        }
                    }
                    let rj = select_ucb(
                        &self.root_opp_n[lwi][..n_opp_k],
                        &self.root_opp_w[lwi][..n_opp_k],
                        self.root_opp_total[lwi],
                        c,
                        false,
                        &mut self.rng,
                        u_lut,
                    );
                    let (val, end_sum) = Self::sim_tree_descend(
                        &shared,
                        &mut self.scratch,
                        &mut self.rng,
                        self.shard_tt_cap,
                        k,
                        ri,
                        rj,
                        &mut out.max_depth_reached,
                        &mut out.leaf_evals,
                        &mut out.cert_hits,
                        &mut out.depth_exp_counts,
                    );
                    if let Some(ref mut e) = eg {
                        e.record(own, ri, val, end_sum);
                    }
                    local_own_alloc[ri] = local_own_alloc[ri].saturating_add(1);
                    local_own_tot = local_own_tot.saturating_add(1);
                    out.d_own_n[ri] = out.d_own_n[ri].saturating_add(1);
                    out.d_own_w[ri] += val;

                    self.root_opp_total[lwi] = self.root_opp_total[lwi].saturating_add(1);
                    self.root_opp_n[lwi][rj] = self.root_opp_n[lwi][rj].saturating_add(1);
                    self.root_opp_w[lwi][rj] += val;
                    self.root_world_own_n[lwi][ri] =
                        self.root_world_own_n[lwi][ri].saturating_add(1);

                    let w = &mut wd[lwi];
                    w.d_opp_total = w.d_opp_total.saturating_add(1);
                    w.d_opp_n[rj] = w.d_opp_n[rj].saturating_add(1);
                    w.d_opp_w[rj] += val;
                    w.d_world_own_n[ri] = w.d_world_own_n[ri].saturating_add(1);
                    w.d_joint_n[ri][rj] = w.d_joint_n[ri][rj].saturating_add(1);
                    w.d_joint_w[ri][rj] += val;
                    if approx_global_std >= exec.lp_warmup {
                        w.d_late_n[ri][rj] = w.d_late_n[ri][rj].saturating_add(1);
                        w.d_late_w[ri][rj] += val;
                    }
                }
                if let Some(e) = eg {
                    out.endgame_w2 = e.w2;
                    out.endgame_win_n = e.win_n;
                    out.endgame_loss_n = e.loss_n;
                    out.endgame_win_turns = e.win_turns;
                    out.endgame_survive_turns = e.survive_turns;
                }
                out.std_worlds = wd;
                out.iters_done = n_sims;
            }
            RootDoWaveCmd::OppBr {
                pos_entries,
                init_n_op,
                init_w_op,
                init_n_pair,
                init_w_pair,
                init_n_tot,
                ..
            } => {
                let k_pos = pos_entries.len().max(1);
                let mut loc_n_op: Vec<Vec<u32>> = self
                    .plan
                    .worlds
                    .iter()
                    .map(|&k| init_n_op.get(k).cloned().unwrap_or_default())
                    .collect();
                let mut loc_w_op: Vec<Vec<f64>> = self
                    .plan
                    .worlds
                    .iter()
                    .map(|&k| init_w_op.get(k).cloned().unwrap_or_default())
                    .collect();
                let mut loc_n_pair: Vec<Vec<Vec<u32>>> = self
                    .plan
                    .worlds
                    .iter()
                    .map(|&k| init_n_pair.get(k).cloned().unwrap_or_default())
                    .collect();
                let mut loc_n_tot: Vec<u32> = self
                    .plan
                    .worlds
                    .iter()
                    .map(|&k| init_n_tot.get(k).copied().unwrap_or(0))
                    .collect();
                let mut deltas: Vec<OppBrWorldDelta> = self
                    .plan
                    .worlds
                    .iter()
                    .enumerate()
                    .map(|(lwi, &k)| {
                        let m = loc_n_op[lwi].len();
                        OppBrWorldDelta {
                            world_k: k,
                            d_n_op: vec![0; m],
                            d_w_op: vec![0.0; m],
                            d_n_pair: vec![vec![0; k_pos]; m],
                            d_w_pair: vec![vec![0.0; k_pos]; m],
                            d_n_tot: 0,
                        }
                    })
                    .collect();
                let _ = init_w_pair;

                for _ in 0..n_sims {
                    let lwi = self.draw_local_world();
                    let k = self.plan.worlds[lwi];
                    let n_opp_k = shared.root_opp_acts[k].1;
                    let m = n_opp_k.min(loc_n_op[lwi].len());
                    let (chosen_pos, ri, rj) = if m == 0 {
                        let ri0 = pos_entries[0].0.min(root_m - 1);
                        let rj0 = select_ucb(
                            &self.root_opp_n[lwi][..n_opp_k],
                            &self.root_opp_w[lwi][..n_opp_k],
                            self.root_opp_total[lwi],
                            c,
                            false,
                            &mut self.rng,
                            u_lut,
                        );
                        (0usize, ri0, rj0)
                    } else {
                        let nt = loc_n_tot[lwi];
                        let pick_j = if m == 1 {
                            0
                        } else if (nt as usize) < m * k_pos.min(2) {
                            (nt as usize) % m
                        } else {
                            let ln_t = f64::from(nt).ln();
                            let mut best_j = 0usize;
                            let mut best_lcb = f64::INFINITY;
                            for j in 0..m {
                                let nj = f64::from(loc_n_op[lwi][j].max(1));
                                let lcb = (loc_w_op[lwi][j] / nj) - 0.4 * (ln_t / nj).sqrt();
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
                            let next_n = f64::from(loc_n_op[lwi][pick_j] + 1);
                            let mut best_p = 0usize;
                            let mut best_def = f64::NEG_INFINITY;
                            for (idx, &(_, p)) in pos_entries.iter().enumerate() {
                                let def = p * next_n - f64::from(loc_n_pair[lwi][pick_j][idx]);
                                if def > best_def {
                                    best_def = def;
                                    best_p = idx;
                                }
                            }
                            best_p
                        };
                        (pi, pos_entries[pi].0.min(root_m - 1), pick_j)
                    };
                    let (val, _) = Self::sim_tree_descend(
                        &shared,
                        &mut self.scratch,
                        &mut self.rng,
                        self.shard_tt_cap,
                        k,
                        ri,
                        rj,
                        &mut out.max_depth_reached,
                        &mut out.leaf_evals,
                        &mut out.cert_hits,
                        &mut out.depth_exp_counts,
                    );
                    if rj < loc_n_op[lwi].len() {
                        loc_n_op[lwi][rj] += 1;
                        loc_w_op[lwi][rj] += val;
                        loc_n_pair[lwi][rj][chosen_pos] += 1;
                        loc_n_tot[lwi] += 1;
                        let wd = &mut deltas[lwi];
                        wd.d_n_op[rj] += 1;
                        wd.d_w_op[rj] += val;
                        wd.d_n_pair[rj][chosen_pos] += 1;
                        wd.d_w_pair[rj][chosen_pos] += val;
                        wd.d_n_tot += 1;
                    }
                }
                out.opp_br_worlds = deltas;
                out.iters_done = n_sims;
            }
            RootDoWaveCmd::Polish {
                active_a,
                active_b,
                init_cell_n,
                ..
            } => {
                let mut loc_cell_n: Vec<Vec<u32>> = self
                    .plan
                    .worlds
                    .iter()
                    .map(|&k| init_cell_n.get(k).cloned().unwrap_or_default())
                    .collect();
                let mut deltas: Vec<PolishWorldDelta> = self
                    .plan
                    .worlds
                    .iter()
                    .enumerate()
                    .map(|(lwi, &k)| {
                        let len = loc_cell_n[lwi].len();
                        PolishWorldDelta {
                            world_k: k,
                            d_cell_n: vec![0; len],
                            d_cell_w: vec![0.0; len],
                        }
                    })
                    .collect();

                for _ in 0..n_sims {
                    let lwi = self.draw_local_world();
                    let k = self.plan.worlds[lwi];
                    let n_opp_k = shared.root_opp_acts[k].1;
                    let (chosen_own, chosen_rep) =
                        if n_opp_k == 0 || active_b.get(k).map_or(true, |v| v.is_empty()) {
                            let ri0 = active_a[0].min(root_m - 1);
                            let rj0 = if n_opp_k > 0 {
                                select_ucb(
                                    &self.root_opp_n[lwi][..n_opp_k],
                                    &self.root_opp_w[lwi][..n_opp_k],
                                    self.root_opp_total[lwi],
                                    c,
                                    false,
                                    &mut self.rng,
                                    u_lut,
                                )
                            } else {
                                0
                            };
                            (ri0, rj0)
                        } else {
                            let cols = &active_b[k];
                            let mut best_own = active_a[0];
                            let mut best_rep = cols[0].min(n_opp_k - 1);
                            let mut best_cnt = u32::MAX;
                            for &own_i in active_a {
                                for &raw_j in cols {
                                    let j = raw_j.min(n_opp_k - 1);
                                    let idx = own_i * n_opp_k + j;
                                    let cnt = loc_cell_n[lwi].get(idx).copied().unwrap_or(0);
                                    if cnt < best_cnt {
                                        best_cnt = cnt;
                                        best_own = own_i;
                                        best_rep = j;
                                    }
                                }
                            }
                            (best_own.min(root_m - 1), best_rep)
                        };
                    let (val, _) = Self::sim_tree_descend(
                        &shared,
                        &mut self.scratch,
                        &mut self.rng,
                        self.shard_tt_cap,
                        k,
                        chosen_own,
                        chosen_rep,
                        &mut out.max_depth_reached,
                        &mut out.leaf_evals,
                        &mut out.cert_hits,
                        &mut out.depth_exp_counts,
                    );
                    if n_opp_k > 0 && chosen_rep < n_opp_k {
                        let idx = chosen_own * n_opp_k + chosen_rep;
                        if idx < loc_cell_n[lwi].len() {
                            loc_cell_n[lwi][idx] += 1;
                            deltas[lwi].d_cell_n[idx] += 1;
                            deltas[lwi].d_cell_w[idx] += val;
                        }
                    }
                }
                out.polish_worlds = deltas;
                out.iters_done = n_sims;
            }
            RootDoWaveCmd::OwnBr {
                phase_seq,
                elig_idxs,
                active_b,
                opp_marginals,
                o_n_base,
                o_w_base,
                done_base,
                ..
            } => {
                let k_el = elig_idxs.len().max(1);
                if self.own_br_phase_seq != *phase_seq || self.own_br_n_rep.len() != k_el {
                    self.own_br_phase_seq = *phase_seq;
                    self.own_br_n_rep = (0..k_el)
                        .map(|_| {
                            self.plan
                                .worlds
                                .iter()
                                .map(|&k| vec![0u32; active_b.get(k).map_or(1, |v| v.len().max(1))])
                                .collect()
                        })
                        .collect();
                    self.own_br_n_rep_tot = vec![vec![0u32; lw]; k_el];
                }
                let _ = (o_n_base, o_w_base, done_base);
                let mut local_el_alloc = vec![0u32; k_el];
                let mut local_el_tot = 0u32;
                let tie_off = self.plan.shard_idx % k_el;
                let mut d_o_n = vec![0u32; k_el];
                let mut d_o_w = vec![0.0f64; k_el];

                for _ in 0..n_sims {
                    // World-agnostic deficit scheduling over coordinator's unbiased global
                    // OwnBr action distribution (zero clairvoyance / zero Simpson's paradox).
                    let next_n = f64::from(local_el_tot + 1);
                    let mut pick_k = tie_off;
                    let mut best_def = f64::NEG_INFINITY;
                    for idx in 0..k_el {
                        let kk = (idx + tie_off) % k_el;
                        let p = exec.action_probs[kk];
                        if p <= 0.0 {
                            continue;
                        }
                        let def = p * next_n - f64::from(local_el_alloc[kk]);
                        if def > best_def {
                            best_def = def;
                            pick_k = kk;
                        }
                    }
                    let own_idx = elig_idxs[pick_k].min(root_m - 1);
                    let lwi = self.draw_local_world();
                    let k = self.plan.worlds[lwi];
                    let n_opp_k = shared.root_opp_acts[k].1;
                    let (col_pos, rj) =
                        if n_opp_k == 0 || active_b.get(k).map_or(true, |v| v.is_empty()) {
                            let rj0 = if n_opp_k > 0 {
                                select_ucb(
                                    &self.root_opp_n[lwi][..n_opp_k],
                                    &self.root_opp_w[lwi][..n_opp_k],
                                    self.root_opp_total[lwi],
                                    c,
                                    false,
                                    &mut self.rng,
                                    u_lut,
                                )
                            } else {
                                0
                            };
                            (0usize, rj0)
                        } else {
                            let cols = &active_b[k];
                            let marg = &opp_marginals[k];
                            let cpos = if cols.len() == 1 {
                                0
                            } else {
                                let next_n = f64::from(self.own_br_n_rep_tot[pick_k][lwi] + 1);
                                let mut best_c = 0usize;
                                let mut best_def = f64::NEG_INFINITY;
                                for (c_idx, &p) in marg.iter().enumerate() {
                                    if p <= 1e-6 {
                                        continue;
                                    }
                                    let def = p * next_n
                                        - f64::from(self.own_br_n_rep[pick_k][lwi][c_idx]);
                                    if def > best_def {
                                        best_def = def;
                                        best_c = c_idx;
                                    }
                                }
                                best_c
                            };
                            let rep = cols[cpos];
                            let rj = if rep < n_opp_k {
                                rep
                            } else {
                                select_ucb(
                                    &self.root_opp_n[lwi][..n_opp_k],
                                    &self.root_opp_w[lwi][..n_opp_k],
                                    self.root_opp_total[lwi],
                                    c,
                                    false,
                                    &mut self.rng,
                                    u_lut,
                                )
                            };
                            (cpos, rj)
                        };
                    let (val, _) = Self::sim_tree_descend(
                        &shared,
                        &mut self.scratch,
                        &mut self.rng,
                        self.shard_tt_cap,
                        k,
                        own_idx,
                        rj,
                        &mut out.max_depth_reached,
                        &mut out.leaf_evals,
                        &mut out.cert_hits,
                        &mut out.depth_exp_counts,
                    );
                    local_el_alloc[pick_k] += 1;
                    local_el_tot += 1;
                    d_o_n[pick_k] += 1;
                    d_o_w[pick_k] += val;
                    if col_pos < self.own_br_n_rep[pick_k][lwi].len() {
                        self.own_br_n_rep[pick_k][lwi][col_pos] += 1;
                        self.own_br_n_rep_tot[pick_k][lwi] += 1;
                    }
                }
                out.own_br_d_n = d_o_n;
                out.own_br_d_w = d_o_w;
                out.iters_done = n_sims;
            }
        }
        out.tt_len = self.scratch.tt.len();
        out
    }
}

/// Merge shard wave outputs into `IsDuctDoState` and build the aggregated `RootDoWaveDelta`.
fn merge_shard_wave_outputs(
    shared: &RootShared,
    state: &mut IsDuctDoState,
    cmd: &RootDoWaveCmd,
    outs: &[ShardWaveExecOut],
) -> (RootDoWaveDelta, usize) {
    let root_m = shared.root_m;
    let mut sum_iters = 0u32;
    let mut sum_tt = 0usize;
    for o in outs {
        sum_iters = sum_iters.saturating_add(o.iters_done);
        sum_tt = sum_tt.saturating_add(o.tt_len);
        if o.max_depth_reached > state.max_depth_reached {
            state.max_depth_reached = o.max_depth_reached;
        }
        state.leaf_evals += o.leaf_evals;
        state.cert_hits += o.cert_hits;
        for d in 0..13 {
            state.depth_exp_counts[d] = state.depth_exp_counts[d].saturating_add(o.depth_exp_counts[d]);
        }
    }
    state.iters_done = state.iters_done.saturating_add(sum_iters);

    let wave_delta = match cmd {
        RootDoWaveCmd::Standard { .. } => {
            for o in outs {
                for i in 0..root_m {
                    state.root_own_n[i] = state.root_own_n[i].saturating_add(o.d_own_n[i]);
                    state.root_own_w[i] += o.d_own_w[i];
                    if shared.cfg.use_endgame_root {
                        state.endgame.w2[i] += o.endgame_w2[i];
                        state.endgame.win_n[i] =
                            state.endgame.win_n[i].saturating_add(o.endgame_win_n[i]);
                        state.endgame.loss_n[i] =
                            state.endgame.loss_n[i].saturating_add(o.endgame_loss_n[i]);
                        state.endgame.win_turns[i] += o.endgame_win_turns[i];
                        state.endgame.survive_turns[i] += o.endgame_survive_turns[i];
                    }
                }
                for wd in &o.std_worlds {
                    let k = wd.world_k;
                    let n_k = shared.root_opp_acts[k].1;
                    state.root_opp_total[k] = state.root_opp_total[k].saturating_add(wd.d_opp_total);
                    for j in 0..n_k {
                        state.root_opp_n[k][j] = state.root_opp_n[k][j].saturating_add(wd.d_opp_n[j]);
                        state.root_opp_w[k][j] += wd.d_opp_w[j];
                    }
                    for i in 0..root_m {
                        state.root_world_own_n[k][i] =
                            state.root_world_own_n[k][i].saturating_add(wd.d_world_own_n[i]);
                        for j in 0..n_k {
                            state.root_joint_n[k][i][j] =
                                state.root_joint_n[k][i][j].saturating_add(wd.d_joint_n[i][j]);
                            state.root_joint_w[k][i][j] += wd.d_joint_w[i][j];
                            state.root_late_n[k][i][j] =
                                state.root_late_n[k][i][j].saturating_add(wd.d_late_n[i][j]);
                            state.root_late_w[k][i][j] += wd.d_late_w[i][j];
                        }
                    }
                }
            }
            state.std_iters = state.std_iters.saturating_add(sum_iters);
            if shared.cfg.use_root_bayes_lp && root_m > 1 && state.std_iters >= 2048 {
                let sol = solve_root_lp_helper(
                    shared,
                    &state.root_own_n,
                    &state.root_own_w,
                    &state.root_opp_n,
                    &state.root_joint_n,
                    &state.root_joint_w,
                    &state.root_late_n,
                    &state.root_late_w,
                    state.std_iters.saturating_sub(state.lp_warmup),
                );
                state.bayes_row_q = Some(sol.row_ev);
            }
            RootDoWaveDelta::Standard {
                iters_done: sum_iters,
            }
        }
        RootDoWaveCmd::OppBr { .. } => {
            let mut worlds = Vec::new();
            for o in outs {
                worlds.extend(o.opp_br_worlds.iter().cloned());
            }
            RootDoWaveDelta::OppBr {
                iters_done: sum_iters,
                worlds,
            }
        }
        RootDoWaveCmd::Polish { .. } => {
            let mut worlds = Vec::new();
            for o in outs {
                worlds.extend(o.polish_worlds.iter().cloned());
            }
            RootDoWaveDelta::Polish {
                iters_done: sum_iters,
                worlds,
            }
        }
        RootDoWaveCmd::OwnBr { elig_idxs, .. } => {
            let k_el = elig_idxs.len();
            let mut d_o_n = vec![0u32; k_el];
            let mut d_o_w = vec![0.0f64; k_el];
            for o in outs {
                for kk in 0..k_el.min(o.own_br_d_n.len()) {
                    d_o_n[kk] = d_o_n[kk].saturating_add(o.own_br_d_n[kk]);
                    d_o_w[kk] += o.own_br_d_w[kk];
                }
            }
            RootDoWaveDelta::OwnBr {
                iters_done: sum_iters,
                d_o_n,
                d_o_w,
            }
        }
    };
    (wave_delta, sum_tt)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_parallel_root_do(
    shared: Arc<RootShared>,
    seed: u64,
    do_cfg: RootDoConfig,
    init_threads: usize,
) -> SearchResult {
    // Use `>= 2 * threads` fine-grained shards (at least `K` when `K <= 32`) so `threads.rs`
    // work-stealing automatically balances heterogeneous P+E cores (Intel 12th-15th gen / Apple Silicon)
    // while keeping non-dominant worlds 100% unsplit.
    let target_shards = (init_threads.saturating_mul(2))
        .max(shared.infos.len())
        .min((do_cfg.total_cap / 1_024).max(1) as usize)
        .min(32);
    let plans = build_world_shards(&shared.root_weights, target_shards);
    let actual_w = plans.len();
    let mut shards: Vec<BattleShardWorker> = plans
        .iter()
        .cloned()
        .map(|plan| {
            let cap = ((shared.cfg.max_tt_nodes as f64 * plan.weight * 1.5).ceil() as usize)
                .clamp(16_384, shared.cfg.max_tt_nodes);
            let sc = checkout_shard_scratch(cap);
            BattleShardWorker::new(Arc::clone(&shared), plan, seed, sc)
        })
        .collect();

    let mut state = IsDuctDoState::new(&shared, seed);
    let mut driver = SteppedRootDo::new(do_cfg);
    let mut dummy_scratch = DuctScratch::with_capacity(64);
    let coupled_cap = (1_536u32 * init_threads as u32).clamp(3_072, 16_384);
    let uncoupled_cap = u32::MAX;
    let mut total_tt = 0usize;
    let mut waves_run = 0usize;

    loop {
        let eff_coupled_cap = if state.std_iters == 0 {
            (128u32 * shared.root_m as u32).clamp(512, 2_048)
        } else {
            coupled_cap
        };
        let cmd_opt = {
            let runner = IsDuctDoRunner {
                shared: &shared,
                scratch: &mut dummy_scratch,
                state: &mut state,
            };
            driver.next_wave_cmd(&runner, eff_coupled_cap, uncoupled_cap)
        };
        let Some(cmd) = cmd_opt else {
            break;
        };
        let action_probs = compute_wave_action_probs(&shared, &state, &cmd);
        let counts = apportion_wave_iters(cmd.total_sims(), &plans);
        let cur_th = threads::current_threads().max(1);
        let jobs: Vec<(BattleShardWorker, ShardWaveExecCmd)> = shards
            .into_iter()
            .zip(counts.into_iter())
            .map(|(sh, n_s)| {
                let exec = ShardWaveExecCmd {
                    n_sims: n_s,
                    cmd: cmd.clone(),
                    std_iters_base: state.std_iters,
                    lp_warmup: state.lp_warmup,
                    root_own_n: state.root_own_n,
                    root_own_w: state.root_own_w,
                    bayes_row_q: state.bayes_row_q,
                    action_probs,
                };
                (sh, exec)
            })
            .collect();
        let results = threads::run_parallel_ordered(cur_th, jobs, |(mut sh, exec)| {
            let out = sh.run_wave(&exec);
            (sh, out)
        });
        let mut next_shards = Vec::with_capacity(actual_w);
        let mut outs = Vec::with_capacity(actual_w);
        for (sh, out) in results {
            next_shards.push(sh);
            outs.push(out);
        }
        shards = next_shards;
        let (delta, tt_sum) = merge_shard_wave_outputs(&shared, &mut state, &cmd, &outs);
        total_tt = tt_sum;
        waves_run += 1;
        let runner = IsDuctDoRunner {
            shared: &shared,
            scratch: &mut dummy_scratch,
            state: &mut state,
        };
        driver.ingest_wave_delta(&runner, &delta);
    }

    let returned: Vec<DuctScratch> = shards.into_iter().map(|s| s.scratch).collect();
    return_shard_scratches(returned);

    let mut res = state.build_search_result(&shared, total_tt, driver.result());
    res.waves = waves_run.max(1);
    res.threads_stats = threads::stats();
    res
}

// =========================================================================
// Portable little-endian binary codec for `RootShared` (WASM helper workers)
// =========================================================================

fn put_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_f64(b: &mut Vec<u8>, v: f64) {
    b.extend_from_slice(&v.to_le_bytes());
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        if self.pos + N > self.buf.len() {
            return Err("unexpected EOF decoding battle root blob".to_string());
        }
        let mut arr = [0u8; N];
        arr.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(arr)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take::<8>()?))
    }
}

fn encode_mon_static(b: &mut Vec<u8>, m: &gen2_castle_engine::MonStatic) {
    put_u64(b, m.stats_meta);
    b.extend_from_slice(&m.moves);
    b.push(m.species);
    b.push(m.item);
    b.push(m.hp_power);
    b.push(m.happiness);
}

fn decode_mon_static(r: &mut BinReader<'_>) -> Result<gen2_castle_engine::MonStatic, String> {
    let stats_meta = r.u64()?;
    let moves = r.take::<4>()?;
    let species = r.u8()?;
    let item = r.u8()?;
    let hp_power = r.u8()?;
    let happiness = r.u8()?;
    Ok(gen2_castle_engine::MonStatic {
        stats_meta,
        moves,
        species,
        item,
        hp_power,
        happiness,
    })
}

fn encode_battle_state(b: &mut Vec<u8>, s: &BattleState) {
    for side in 0..2 {
        for sl in 0..3 {
            let m = s.mons[side][sl];
            put_u16(b, m.hp_status);
            b.extend_from_slice(&m.pp);
        }
    }
    put_u32(b, s.boosts_tc[0]);
    put_u32(b, s.boosts_tc[1]);
    put_u32(b, s.active_vol[0]);
    put_u32(b, s.active_vol[1]);
    put_u16(b, s.side_ctrl[0]);
    put_u16(b, s.side_ctrl[1]);
    put_u16(b, s.turn_phase_win);
    b.push(s.sub_hp[0]);
    b.push(s.sub_hp[1]);
    put_u32(b, s.items_field);
}

fn decode_battle_state(r: &mut BinReader<'_>) -> Result<BattleState, String> {
    let mut mons = [[gen2_castle_engine::state::MonDyn::default(); 3]; 2];
    for side in 0..2 {
        for sl in 0..3 {
            let hp_status = r.u16()?;
            let pp = r.take::<4>()?;
            mons[side][sl] = gen2_castle_engine::state::MonDyn { hp_status, pp };
        }
    }
    let boosts_tc = [r.u32()?, r.u32()?];
    let active_vol = [r.u32()?, r.u32()?];
    let side_ctrl = [r.u16()?, r.u16()?];
    let turn_phase_win = r.u16()?;
    let sub_hp = [r.u8()?, r.u8()?];
    let items_field = r.u32()?;
    Ok(BattleState {
        mons,
        boosts_tc,
        active_vol,
        side_ctrl,
        turn_phase_win,
        sub_hp,
        items_field,
    })
}

fn leaf_kind_to_u8(k: LeafKind) -> u8 {
    match k {
        LeafKind::PhysicsFast => 0,
        LeafKind::PhysicsBellman => 1,
        LeafKind::PhysicsAuto => 2,
        LeafKind::Vnet => 3,
        LeafKind::VnetAlt => 4,
        LeafKind::CfV8 => 5,
    }
}

fn leaf_kind_from_u8(v: u8) -> LeafKind {
    match v {
        0 => LeafKind::PhysicsFast,
        1 => LeafKind::PhysicsBellman,
        2 => LeafKind::PhysicsAuto,
        3 => LeafKind::Vnet,
        4 => LeafKind::VnetAlt,
        _ => LeafKind::CfV8,
    }
}

fn encode_root_shared_bytes(shared: &RootShared, seed: u64) -> Vec<u8> {
    let k_cnt = shared.infos.len();
    let mut b = Vec::with_capacity(256 + k_cnt * 256);
    put_u32(&mut b, 0x4732_4352); // magic "G2CR"
    put_u64(&mut b, seed);
    b.push(shared.own as u8);
    put_u32(&mut b, shared.cfg.iterations);
    put_f64(&mut b, shared.cfg.ucb_c);
    put_u16(&mut b, shared.cfg.max_depth);
    put_u32(&mut b, shared.cfg.max_tt_nodes as u32);
    b.push(leaf_kind_to_u8(shared.cfg.leaf_kind));
    put_u16(&mut b, shared.cfg.hp_buckets);
    put_f64(&mut b, shared.cfg.puct_c);
    put_f64(&mut b, shared.cfg.puct_fpu_red);
    put_f64(&mut b, shared.cfg.root_lp_mix_margin);
    put_f64(&mut b, shared.cfg.mix_prob_floor);
    let flags: u16 = u16::from(shared.cfg.enable_cert)
        | (u16::from(shared.cfg.enable_interior_noop_mask) << 1)
        | (u16::from(shared.cfg.use_interior_puct) << 2)
        | (u16::from(shared.cfg.use_root_bayes_lp) << 3)
        | (u16::from(shared.cfg.root_lp_v1) << 4)
        | (u16::from(shared.cfg.bucket_cert_states) << 5)
        | (u16::from(shared.cfg.use_root_do) << 6)
        | (u16::from(shared.cfg.use_endgame_root) << 7);
    put_u16(&mut b, flags);

    b.push(shared.root_m as u8);
    for i in 0..shared.root_m {
        b.push(shared.root_own_acts[i].0);
    }
    put_u32(&mut b, k_cnt as u32);
    for k in 0..k_cnt {
        encode_battle_state(&mut b, &shared.init_states[k]);
        for s in 0..2 {
            for sl in 0..3 {
                encode_mon_static(&mut b, shared.infos[k].mon(s, sl));
            }
        }
        put_f64(&mut b, shared.root_weights[k]);
        for p in shared.opp_picked[k] {
            b.push(p as u8);
        }
        let (ref oa, n_k) = shared.root_opp_acts[k];
        b.push(n_k as u8);
        for j in 0..n_k {
            b.push(oa[j].0);
        }
    }
    b
}

fn decode_root_shared_bytes(bytes: &[u8]) -> Result<(RootShared, u64), String> {
    let mut r = BinReader::new(bytes);
    let magic = r.u32()?;
    if magic != 0x4732_4352 {
        return Err(format!("invalid battle root magic: {magic:#x}"));
    }
    let seed = r.u64()?;
    let own = (r.u8()? as usize) & 1;
    let opp = own ^ 1;
    let iterations = r.u32()?;
    let ucb_c = r.f64()?;
    let max_depth = r.u16()?;
    let max_tt_nodes = r.u32()? as usize;
    let leaf_kind = leaf_kind_from_u8(r.u8()?);
    let hp_buckets = r.u16()?;
    let puct_c = r.f64()?;
    let puct_fpu_red = r.f64()?;
    let root_lp_mix_margin = r.f64()?;
    let mix_prob_floor = r.f64()?;
    let flags = r.u16()?;
    let cfg = IsDuctConfig {
        iterations,
        ucb_c,
        max_depth,
        max_tt_nodes,
        leaf_kind,
        hp_buckets,
        puct_c,
        puct_fpu_red,
        root_lp_mix_margin,
        mix_prob_floor,
        enable_cert: (flags & (1 << 0)) != 0,
        enable_interior_noop_mask: (flags & (1 << 1)) != 0,
        use_interior_puct: (flags & (1 << 2)) != 0,
        use_root_bayes_lp: (flags & (1 << 3)) != 0,
        root_lp_v1: (flags & (1 << 4)) != 0,
        bucket_cert_states: (flags & (1 << 5)) != 0,
        use_root_do: (flags & (1 << 6)) != 0,
        use_endgame_root: (flags & (1 << 7)) != 0,
        ..IsDuctConfig::default()
    };

    let root_m = (r.u8()? as usize).min(MAX_MAT);
    let mut root_own_acts = [Action::FIGHT; MAX_MAT];
    for i in 0..root_m {
        root_own_acts[i] = Action(r.u8()?);
    }
    let k_cnt = r.u32()? as usize;
    let mut init_states = Vec::with_capacity(k_cnt);
    let mut infos = Vec::with_capacity(k_cnt);
    let mut root_weights = Vec::with_capacity(k_cnt);
    let mut opp_picked = Vec::with_capacity(k_cnt);
    let mut root_opp_acts = Vec::with_capacity(k_cnt);
    for _ in 0..k_cnt {
        init_states.push(decode_battle_state(&mut r)?);
        let mut teams = [[gen2_castle_engine::MonStatic::default(); 3]; 2];
        for s in 0..2 {
            for sl in 0..3 {
                teams[s][sl] = decode_mon_static(&mut r)?;
            }
        }
        infos.push(BattleStatic::new(teams[0], teams[1]));
        root_weights.push(r.f64()?);
        opp_picked.push([r.u8()? as usize, r.u8()? as usize, r.u8()? as usize]);
        let n_k = (r.u8()? as usize).min(MAX_MAT);
        let mut oa = [Action::FIGHT; MAX_MAT];
        for j in 0..n_k {
            oa[j] = Action(r.u8()?);
        }
        root_opp_acts.push((oa, n_k));
    }
    let mut cdf = Vec::with_capacity(k_cnt);
    let mut acc = 0.0;
    for &w in &root_weights {
        acc += w;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    let vnet_w: Option<Arc<VnetWeights>> = match cfg.leaf_kind {
        LeafKind::Vnet | LeafKind::CfV8 => get_global_vnet_arc(),
        LeafKind::VnetAlt => get_global_vnet_alt_arc(),
        _ => None,
    };
    let vnet_w_ref = vnet_w.as_deref();
    let mut world_luts = Vec::new();
    let mut physics_luts = Vec::new();
    let mut cf_luts = Vec::new();
    if cfg.leaf_kind == LeafKind::CfV8 {
        cf_luts = infos.iter().map(CfV8WorldLut::new).collect();
        if let Some(w) = vnet_w_ref.filter(|_| (cfg.iterations as usize) >= 256 * k_cnt) {
            world_luts = infos
                .iter()
                .map(|inf| VnetWorldLut::new_with_weights(inf, w))
                .collect();
        } else {
            physics_luts = infos.iter().map(PhysicsWorldLut::new).collect();
        }
    } else if let Some(w) = vnet_w_ref {
        world_luts = infos
            .iter()
            .enumerate()
            .map(|(k, inf)| {
                let mut lut = VnetWorldLut::new_with_weights(inf, w);
                lut.prime_v10_root_bench_cache(&init_states[k], inf, w);
                lut
            })
            .collect();
    } else if cfg.iterations as usize >= 32 * k_cnt {
        physics_luts = infos.iter().map(PhysicsWorldLut::new).collect();
    }
    let mut world_max_hp = vec![[[1u16; 3]; 2]; k_cnt];
    let mut world_max_hp_recip = vec![[[1u32; 3]; 2]; k_cnt];
    for (k, inf) in infos.iter().enumerate() {
        for s in 0..2 {
            for sl in 0..3 {
                let mhp = inf.mon(s, sl).max_hp().max(1);
                world_max_hp[k][s][sl] = mhp;
                world_max_hp_recip[k][s][sl] =
                    (((1u64 << 32) + (mhp as u64) - 1) / (mhp as u64)) as u32;
            }
        }
    }
    Ok((
        RootShared {
            init_states,
            infos,
            root_weights,
            opp_picked,
            cdf,
            world_luts,
            physics_luts,
            cf_luts,
            world_max_hp,
            world_max_hp_recip,
            root_own_acts,
            root_m,
            root_opp_acts,
            vnet_w,
            own,
            opp,
            cfg,
        },
        seed,
    ))
}

/// Wave-synchronous coordinator hooks on [`IsDuctRootDoSession`] for external multi-worker
/// execution (e.g. WASM Web Worker pool over `MessagePort`, zero `SharedArrayBuffer`).
impl IsDuctRootDoSession {
    /// Export binary `RootShared` init blob + shard plans for `n_workers` external shard workers.
    pub fn export_parallel_init(&self, n_workers: usize) -> Option<(Vec<u8>, Vec<WorldShardPlan>)> {
        if self.terminal_res.is_some() || self.is_done() {
            return None;
        }
        let plans = build_world_shards(&self.shared.root_weights, n_workers);
        let blob = encode_root_shared_bytes(&self.shared, self.state.decision_seed);
        Some((blob, plans))
    }

    /// Emit the next per-shard wave commands (`None` when search is complete).
    pub fn next_parallel_wave(
        &mut self,
        plans: &[WorldShardPlan],
        coupled_wave_cap: u32,
        uncoupled_wave_cap: u32,
    ) -> Option<(RootDoWaveCmd, Vec<ShardWaveExecCmd>)> {
        if self.terminal_res.is_some() {
            return None;
        }
        let eff_coupled_cap = if self.state.std_iters == 0 {
            (128u32 * self.shared.root_m as u32).clamp(512, coupled_wave_cap.max(512).min(2_048))
        } else {
            coupled_wave_cap
        };
        let cmd = match self.driver {
            Some(ref mut drv) => {
                let runner = IsDuctDoRunner {
                    shared: &self.shared,
                    scratch: &mut self.scratch,
                    state: &mut self.state,
                };
                drv.next_wave_cmd(&runner, eff_coupled_cap, uncoupled_wave_cap)?
            }
            None => {
                let rem = self.fixed_cap.saturating_sub(self.state.iters_done);
                if rem == 0 {
                    return None;
                }
                RootDoWaveCmd::Standard {
                    n_sims: rem.min(eff_coupled_cap.max(1)),
                }
            }
        };
        let action_probs = compute_wave_action_probs(&self.shared, &self.state, &cmd);
        let counts = apportion_wave_iters(cmd.total_sims(), plans);
        let cmds: Vec<ShardWaveExecCmd> = counts
            .into_iter()
            .map(|n_s| ShardWaveExecCmd {
                n_sims: n_s,
                cmd: cmd.clone(),
                std_iters_base: self.state.std_iters,
                lp_warmup: self.state.lp_warmup,
                root_own_n: self.state.root_own_n,
                root_own_w: self.state.root_own_w,
                bayes_row_q: self.state.bayes_row_q,
                action_probs,
            })
            .collect();
        Some((cmd, cmds))
    }

    /// Ingest the completed shard outputs for `cmd` and advance `SteppedRootDo` state.
    pub fn ingest_parallel_wave(&mut self, cmd: &RootDoWaveCmd, outs: &[ShardWaveExecOut]) {
        if self.terminal_res.is_some() {
            return;
        }
        let (delta, _) = merge_shard_wave_outputs(&self.shared, &mut self.state, cmd, outs);
        if let Some(ref mut drv) = self.driver {
            let runner = IsDuctDoRunner {
                shared: &self.shared,
                scratch: &mut self.scratch,
                state: &mut self.state,
            };
            drv.ingest_wave_delta(&runner, &delta);
        }
    }
}

#[cfg(test)]
mod parallel_do_tests {
    use super::*;
    use crate::belief::synthesize_mon_static;
    use gen2_castle_engine::dex_data::{
        move_from_name, species_from_name, ITEM_GOLDBERRY, ITEM_LEFTOVERS, ITEM_MIRACLEBERRY,
        ITEM_THICKCLUB,
    };
    use gen2_castle_engine::init_battle;

    fn mk_mon(sp: &str, lv: u8, it: u8, mvs: [&str; 4]) -> gen2_castle_engine::MonStatic {
        synthesize_mon_static(
            species_from_name(sp).unwrap(),
            lv,
            1,
            it,
            [
                move_from_name(mvs[0]).unwrap(),
                move_from_name(mvs[1]).unwrap(),
                move_from_name(mvs[2]).unwrap(),
                move_from_name(mvs[3]).unwrap(),
            ],
            None,
            0xFFFF,
            None,
        )
    }

    fn sample_16_worlds() -> WorldSet {
        let own = [
            mk_mon("snorlax", 55, ITEM_LEFTOVERS, ["doubleedge", "curse", "rest", "sleeptalk"]),
            mk_mon("zapdos", 50, ITEM_MIRACLEBERRY, ["thunder", "drillpeck", "rest", "sleeptalk"]),
            mk_mon("marowak", 50, ITEM_THICKCLUB, ["earthquake", "rockslide", "swordsdance", "bodyslam"]),
        ];
        let opp_pool = [
            mk_mon("zapdos", 55, ITEM_LEFTOVERS, ["thunderbolt", "hiddenpowerice", "rest", "sleeptalk"]),
            mk_mon("snorlax", 50, ITEM_GOLDBERRY, ["bodyslam", "earthquake", "curse", "selfdestruct"]),
            mk_mon("gengar", 50, ITEM_MIRACLEBERRY, ["thunderbolt", "icepunch", "hypnosis", "explosion"]),
            mk_mon("raikou", 50, ITEM_LEFTOVERS, ["thunderbolt", "crunch", "rest", "sleeptalk"]),
            mk_mon("cloyster", 50, ITEM_LEFTOVERS, ["surf", "icebeam", "spikes", "explosion"]),
            mk_mon("exeggutor", 50, ITEM_LEFTOVERS, ["psychic", "gigadrain", "sleeppowder", "explosion"]),
        ];
        let mut particles = Vec::new();
        let mut w_sum = 0.0;
        for k in 0..16usize {
            let b1 = 1 + (k % 5);
            let b2 = 1 + ((k / 5 + 1 + (k % 4)) % 5);
            let b2 = if b2 == b1 { 1 + (b1 % 5) } else { b2 };
            let opp = [opp_pool[0], opp_pool[b1], opp_pool[b2]];
            let info = BattleStatic::new(own, opp);
            let mut rng = FastRng::new(1000 + k as u64);
            let st = init_battle(&info, &mut rng);
            let w = 1.0 / (1.0 + 0.15 * (k as f64));
            w_sum += w;
            particles.push(WorldParticle {
                state: st,
                info,
                weight: w,
                raw_weight: w,
                opp_picked: [0, b1, b2],
                own_picked: [0, 1, 2],
                threat_mask: 0,
            });
        }
        for p in &mut particles {
            p.weight /= w_sum;
            p.raw_weight /= w_sum;
        }
        WorldSet {
            particles,
            exact_cartesian: false,
            legal_picks: 16,
        }
    }

    #[test]
    fn world_shards_and_apportionment_invariants() {
        for (weights, workers) in [
            (vec![1.0], 8usize),
            (vec![0.5, 0.5], 8),
            (vec![0.45, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05], 8),
            (vec![1.0 / 16.0; 16], 12),
        ] {
            let plans = build_world_shards(&weights, workers);
            assert_eq!(plans.len(), workers);
            let w_sum: f64 = plans.iter().map(|p| p.weight).sum();
            assert!((w_sum - 1.0).abs() < 1e-9);
            let counts = apportion_wave_iters(4096, &plans);
            assert_eq!(counts.iter().sum::<u32>(), 4096);
        }
    }

    #[test]
    fn parallel_root_do_is_deterministic_and_matches_external_worker_protocol() {
        let ws = sample_16_worlds();
        let cfg = IsDuctConfig {
            iterations: 24_000,
            ucb_c: 0.40,
            max_tt_nodes: 65_536,
            leaf_kind: LeafKind::CfV8,
            hp_buckets: 16,
            use_interior_puct: true,
            use_root_bayes_lp: true,
            delegate_1v1_to_dag: true,
            use_root_do: true,
            use_endgame_root: true,
            ..IsDuctConfig::default()
        };
        let do_cfg = RootDoConfig::for_budget(cfg.iterations);
        let sess_init = IsDuctRootDoSession::new(&ws, 0, &cfg, 7777, do_cfg);
        let shared = Arc::new(sess_init.shared);
        let r1 = run_parallel_root_do(Arc::clone(&shared), 7777, do_cfg, 4);
        let r2 = run_parallel_root_do(shared, 7777, do_cfg, 4);
        assert_eq!(r1.chosen_action, r2.chosen_action);
        assert_eq!(r1.nodes_expanded, r2.nodes_expanded);
        assert!((r1.value - r2.value).abs() == 0.0);

        // Exercise binary init + external shard worker protocol (identical to WASM Multi-Worker).
        let mut sess = IsDuctRootDoSession::new(&ws, 0, &cfg, 7777, do_cfg);
        let (blob, plans) = sess.export_parallel_init(4).expect("export init");
        let mut workers: Vec<BattleShardWorker> = plans
            .iter()
            .cloned()
            .map(|p| BattleShardWorker::from_init_bytes(&blob, p).expect("decode shard"))
            .collect();
        while let Some((cmd, cmds)) = sess.next_parallel_wave(&plans, 8192, u32::MAX) {
            let outs: Vec<ShardWaveExecOut> = workers
                .iter_mut()
                .zip(cmds.iter())
                .map(|(w, c)| w.run_wave(c))
                .collect();
            sess.ingest_parallel_wave(&cmd, &outs);
        }
        assert!(sess.is_done());
        let r_ext = sess.to_search_result();
        assert!(r_ext.nodes_expanded > 0);
        assert!(r_ext.value >= 0.0 && r_ext.value <= 1.0);
    }

    #[test]
    #[ignore]
    fn bench_parallel_root_do_scaling() {
        let ws = sample_16_worlds();
        for &budget in &[340_000u32, 1_000_000u32] {
            eprintln!("--- budget={budget} ---");
            let cfg = IsDuctConfig {
                iterations: budget,
                ucb_c: 0.40,
                max_tt_nodes: (budget as usize).clamp(262_144, 524_288),
                leaf_kind: LeafKind::CfV8,
                hp_buckets: 16,
                use_interior_puct: true,
                use_root_bayes_lp: true,
                delegate_1v1_to_dag: true,
                use_root_do: true,
                use_endgame_root: true,
                ..IsDuctConfig::default()
            };
            for &th in &[1usize, 2, 4, 6, 8, 12] {
                threads::set_default_threads(th);
                let _ = search_worlds_is_duct(&ws, 0, &cfg, 9000);
                let t0 = std::time::Instant::now();
                let res = search_worlds_is_duct(&ws, 0, &cfg, 9001);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let kips = (res.nodes_expanded as f64) / ms;
                eprintln!(
                    "T={th:2} iters={:6} waves={:3} ms={:7.1} kips={:7.1} act={:?} val={:.4}",
                    res.nodes_expanded, res.waves, ms, kips, res.chosen_action, res.value
                );
            }
        }
        threads::set_default_threads(1);
    }
}
