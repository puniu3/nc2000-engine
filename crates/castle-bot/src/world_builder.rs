//! VGC-Style `WorldBuilder` (`S2a`: `AGENTS.md` P2, `ARCHITECTURE.md §2 & §5`) for `gen2-castle`.
//!
//! Materializes a compact, diverse, hedged set of `K = 4..8` complete `64 B` `BattleState` +
//! `96 B` `BattleStatic` worlds from `&Observer` + `&OpponentBelief` + own private team:
//! - **Zero continuous DV splitting**: deduplicates per-slot candidates sharing identical
//!   `(moves, item, hp_type_if_hp, fast_flag)` before world construction.
//! - **Exact Joint Cartesian Mode**: whenever total legal Item-Clause-valid joint combinations
//!   `<= K`, enumerates EVERY legal world directly with exact weights (`K5`).
//! - **Discontinuous Binary-Threat Stratification**: apportions `K` across legal back-bench
//!   picks (`<= 4` when `rev == 2`, `1` when `rev == 3`) and discontinuous threat archetypes
//!   (`Boom`, `Curse/Setup`, `Rest/Heal`, `Perish/DBond/Trap`, `Sleep`, `BP/Phaze`, `Quick Claw`,
//!   `Focus Band/BrightPowder`, `Berries`, `HP-type`, `FastCreep`).
//! - **Hedged Search Mode vs. Unhedged Raw Mode**:
//!   - Search default (`search_temp = 1.8, threat_floor = 0.20`): hedges surprise OOD threats.
//!   - Raw unhedged (`search_temp = 1.0, threat_floor = 0.0`): exact calibrated posterior for
//!     Belief Canary (`K12`) auditing.
//! - **Exhaustive `BattleState` construction**: sets every field explicitly (`0` `..` wildcards).

use std::collections::BTreeMap;

use gen2_castle_engine::dex_data::{
    ITEM_NONE, MOVE_HIDDENPOWER, MOVE_NONE, MOVE_TABLE,
};
use gen2_castle_engine::state::{vol_flag, MonDyn, Phase, Status, Winner};
use gen2_castle_engine::{BattleState, BattleStatic, MonStatic};

use crate::bayesian_lp::MAX_BAYES_WORLDS;
use crate::belief::{
    apply_simplex_floor, classify_threats, is_candidate_legal, mon_canonical_key,
    satisfies_item_clause, threat_bit, BeliefEvalConfig, BeliefPool, MonCandidate, OpponentBelief,
};
use crate::observer::{Observer, SUBSETS_6_3};

/// Own private team & live state (strictly our own side; never reads opponent truth).
#[derive(Clone, Debug)]
pub struct OwnTeamState {
    /// Our full 6-mon preview roster (`MonStatic` for slots `0..6`).
    pub roster: [MonStatic; 6],
    /// Our brought 3-mon roster indices (`[lead, slot1, slot2]`, each in `0..6`).
    pub picked: [usize; 3],
    /// Optional exact live HP for our 3 brought mons (overrides `Observer` if present).
    pub live_hp: [Option<u16>; 3],
    /// Optional exact live PP for our 3 brought mons (overrides `Observer` if present).
    pub live_pp: [Option<[u8; 4]>; 3],
    /// Optional exact remaining sleep turns for our 3 brought mons.
    pub live_sleep_turns: [Option<u8>; 3],
}

impl OwnTeamState {
    pub fn from_roster_and_pick(roster: [MonStatic; 6], picked: [usize; 3]) -> Self {
        Self {
            roster,
            picked,
            live_hp: [None; 3],
            live_pp: [None; 3],
            live_sleep_turns: [None; 3],
        }
    }
}

/// Configuration for `WorldBuilder`.
#[derive(Clone, Copy, Debug)]
pub struct WorldBuilderConfig {
    /// Target particle budget (`K = 4..8`, default `8`, certified with Preview `opp_ev60`).
    pub k_worlds: usize,
    /// Temperature applied to particle weights in hedged search (`1.8` default; `1.0` for Canary).
    pub search_temp: f64,
    /// Minimum probability floor ratio (`floor_i >= threat_floor / K`; `0.20` default; `0.0` for Canary).
    pub threat_floor: f64,
    /// Minimum back-bench pick probability to receive guaranteed quota when `K` allows (`0.08`).
    pub backbench_min_prob: f64,
    /// Optional cap on particles allocated to a single pick in hedged OOD (`!shell_matched`) mode
    /// (`0` = uncapped legacy behavior; e.g. `4` prevents 16-world tail-set explosion when `n_legal_picks == 1`).
    pub ood_per_pick_cap: usize,
    /// Minimum relative weight (`j.raw_weight / map_w`) for secondary OOD worlds (`0.0` = uncapped).
    pub ood_min_rel_weight: f64,
    /// Underlying `BeliefEvalConfig` for `compute_opponent_belief`.
    pub belief_cfg: BeliefEvalConfig,
}

impl Default for WorldBuilderConfig {
    fn default() -> Self {
        Self {
            k_worlds: 8,
            search_temp: 1.8,
            threat_floor: 0.20,
            backbench_min_prob: 0.08,
            ood_per_pick_cap: 0,
            ood_min_rel_weight: 0.0,
            belief_cfg: BeliefEvalConfig::default(),
        }
    }
}

impl WorldBuilderConfig {
    /// Unhedged raw posterior config (`T = 1.0, floor = 0.0`) strictly for Belief Canary (`K12`).
    pub fn raw_unhedged(k_worlds: usize) -> Self {
        Self {
            k_worlds: k_worlds.max(1),
            search_temp: 1.0,
            threat_floor: 0.0,
            backbench_min_prob: 0.0,
            ood_per_pick_cap: 0,
            ood_min_rel_weight: 0.0,
            belief_cfg: BeliefEvalConfig {
                tier1_shell_share: 0.70,
                tier3_smooth_share: 0.03,
                pick_temp: 1.0,
                pick_floor_ratio: 0.0,
                action_pick_beta: 0.0,
                action_move_beta: 0.0,
            },
        }
    }
}

/// One materialized complete-information world particle (`64 B` `BattleState` + `96 B` `BattleStatic`).
#[derive(Clone, Debug)]
pub struct WorldParticle {
    pub state: BattleState,
    pub info: BattleStatic,
    /// Normalized world weight (`sum == 1.0` across `WorldSet.particles`).
    pub weight: f64,
    /// Raw unhedged joint posterior weight before search hedging.
    pub raw_weight: f64,
    /// Opponent roster slot indices `[0..6]` mapped into party slots `[0, 1, 2]`.
    pub opp_picked: [usize; 3],
    /// Own roster slot indices `[0..6]` mapped into party slots `[0, 1, 2]`.
    pub own_picked: [usize; 3],
    /// Combined discontinuous threat flags across opponent's 3 picked mons.
    pub threat_mask: u32,
}

/// Output of `WorldBuilder::build`.
#[derive(Clone, Debug)]
pub struct WorldSet {
    pub particles: Vec<WorldParticle>,
    /// True iff all legal Item-Clause-valid joint worlds fit inside `<= K` and were enumerated exactly.
    pub exact_cartesian: bool,
    /// Number of legal 3-of-6 opponent picks with non-zero weight.
    pub legal_picks: usize,
}

/// Deduplicate per-slot candidates sharing the same discontinuous archetype
/// `(moves, item, hp_type_if_hp, fast_flag)` — zero continuous DV splitting!
fn compress_slot_archetypes(cands: &[MonCandidate]) -> Vec<MonCandidate> {
    let mut map: BTreeMap<([u8; 4], u8, u8, bool), MonCandidate> = BTreeMap::new();
    for c in cands {
        let hp_t = if c.spec.moves.contains(&MOVE_HIDDENPOWER) {
            c.spec.hp_type()
        } else {
            0
        };
        let fast = (c.threat_mask & threat_bit::FAST_SPE) != 0;
        let key = (c.spec.moves, c.spec.item, hp_t, fast);
        map.entry(key)
            .and_modify(|e| {
                // Keep the highest-posterior concrete stat realization while summing archetype mass
                if c.weight > e.weight
                    || (c.weight.to_bits() == e.weight.to_bits()
                        && mon_canonical_key(&c.spec) < mon_canonical_key(&e.spec))
                {
                    let total = e.weight + c.weight;
                    *e = c.clone();
                    e.weight = total;
                } else {
                    e.weight += c.weight;
                }
            })
            .or_insert_with(|| c.clone());
    }
    let mut out: Vec<MonCandidate> = map.into_values().collect();
    let sum: f64 = out.iter().map(|c| c.weight).sum();
    if sum > 0.0 {
        for c in &mut out {
            c.weight /= sum;
        }
    }
    out.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| mon_canonical_key(&a.spec).cmp(&mon_canonical_key(&b.spec)))
    });
    out
}

/// Canonical deterministic party order for an opponent 3-mon subset:
/// active slot first, then remaining appeared slots in roster order, then unrevealed slots in roster order.
pub fn canonical_opp_party_order(obs: &Observer, sub: [u8; 3]) -> [usize; 3] {
    let opp = obs.opp();
    let mut slots = [sub[0] as usize, sub[1] as usize, sub[2] as usize];
    slots.sort_by_key(|&s| {
        let is_act = opp.active_slot == Some(s);
        let appeared = opp.roster.get(s).map(|m| m.appeared).unwrap_or(false);
        (if is_act { 0u8 } else if appeared { 1u8 } else { 2u8 }, s)
    });
    slots
}

#[derive(Clone, Debug)]
struct JointCandidate {
    opp_picked: [usize; 3],
    mons: [MonStatic; 3],
    raw_weight: f64,
    threat_mask: u32,
    active_threat_mask: u32,
}

fn joint_key(j: &JointCandidate) -> ([usize; 3], [(u8, u8, u8, u8, [u8; 4], u64, u8, u8); 3]) {
    (
        j.opp_picked,
        [
            mon_canonical_key(&j.mons[0]),
            mon_canonical_key(&j.mons[1]),
            mon_canonical_key(&j.mons[2]),
        ],
    )
}

/// Generate Item-Clause-valid joint 3-mon realizations for one opponent pick `opp_picked`.
///
/// Guarantees BOTH:
/// 1. Exact Cartesian counting strictly AFTER Item Clause filtering whenever total legal
///    Item-Clause-valid joints `<= k_worlds` (never dropping tail non-colliding candidates).
/// 2. Active-first coverage when the Cartesian product is large (`30×30×30`), so `c0s[0]`
///    never starves `c0s[1..]` out of the joint pool!
fn enumerate_pick_joints(
    obs: &Observer,
    opp_picked: [usize; 3],
    pick_prob: f64,
    slot_arch: &[Vec<MonCandidate>],
    k_worlds: usize,
    max_valid_joints: usize,
) -> (Vec<JointCandidate>, bool) {
    if opp_picked.iter().any(|&r| r >= slot_arch.len()) {
        return (Vec::new(), false);
    }
    let c0s = &slot_arch[opp_picked[0]];
    let c1s = &slot_arch[opp_picked[1]];
    let c2s = &slot_arch[opp_picked[2]];

    let mut exact_complete = true;
    let mut out = Vec::new();
    let mut total_valid_w = 0.0f64;

    // Fast exact-Cartesian check: first see whether total Item-Clause-valid joints `<= k_worlds`.
    // Stops immediately at `k_worlds + 1` valid joints so it's O(1) on large spaces while 100%
    // exact on small post-Item-Clause spaces!
    let mut exact_joints = Vec::new();
    let mut exceeded_k = false;
    'exact_chk: for a in c0s {
        for b in c1s {
            if a.spec.item != ITEM_NONE && a.spec.item == b.spec.item {
                continue;
            }
            for c in c2s {
                if !satisfies_item_clause([a.spec.item, b.spec.item, c.spec.item]) {
                    continue;
                }
                let w = a.weight * b.weight * c.weight;
                if w <= 0.0 {
                    continue;
                }
                if exact_joints.len() >= k_worlds {
                    exceeded_k = true;
                    break 'exact_chk;
                }
                exact_joints.push(JointCandidate {
                    opp_picked,
                    mons: [a.spec, b.spec, c.spec],
                    raw_weight: w,
                    threat_mask: a.threat_mask | b.threat_mask | c.threat_mask,
                    active_threat_mask: a.threat_mask,
                });
            }
        }
    }

    if !exceeded_k && !exact_joints.is_empty() {
        for j in &exact_joints {
            total_valid_w += j.raw_weight;
        }
        out = exact_joints;
    } else if exceeded_k {
        // Large joint space (`> k_worlds` legal joints): build a diverse active-first pool!
        // Allocate per-active-candidate budget so all top active archetypes (`c0s[0..16]`)
        // are paired with top legal Item-Clause-valid bench realizations instead of starving on `c0s[0]`.
        exact_complete = false;
        let max_act = c0s.len().min(16);
        let per_act_cap = (max_valid_joints / max_act.max(1)).clamp(4, 16);
        for a in c0s.iter().take(max_act) {
            let mut added_for_a = 0usize;
            'pair_loop: for b in c1s {
                if a.spec.item != ITEM_NONE && a.spec.item == b.spec.item {
                    continue;
                }
                let mut added_for_ab = 0usize;
                for c in c2s {
                    if !satisfies_item_clause([a.spec.item, b.spec.item, c.spec.item]) {
                        continue;
                    }
                    let w = a.weight * b.weight * c.weight;
                    if w <= 0.0 {
                        continue;
                    }
                    total_valid_w += w;
                    out.push(JointCandidate {
                        opp_picked,
                        mons: [a.spec, b.spec, c.spec],
                        raw_weight: w,
                        threat_mask: a.threat_mask | b.threat_mask | c.threat_mask,
                        active_threat_mask: a.threat_mask,
                    });
                    added_for_a += 1;
                    added_for_ab += 1;
                    if added_for_a >= per_act_cap {
                        break 'pair_loop;
                    }
                    if added_for_ab >= 2 {
                        break; // diversify across `b` instead of only varying `c`
                    }
                }
            }
        }
    }

    // Emergency Item-Clause repair if all candidates collided on the same item
    if out.is_empty() && !c0s.is_empty() && !c1s.is_empty() && !c2s.is_empty() {
        exact_complete = false;
        let opp = obs.opp();
        let mut m = [c0s[0].spec, c1s[0].spec, c2s[0].spec];
        let mut used_items = [ITEM_NONE; 3];
        for k in 0..3 {
            let r = opp_picked[k];
            if opp.roster[r].original_item.is_some() {
                used_items[k] = m[k].item;
            }
        }
        for k in 0..3 {
            let r = opp_picked[k];
            if opp.roster[r].original_item.is_none() && opp.roster[r].has_item {
                if m[k].item == ITEM_NONE || used_items.contains(&m[k].item) {
                    for it in 1..63u8 {
                        if !opp.roster[r].is_item_excluded(it) && !used_items.contains(&it) {
                            let mut cand = m[k];
                            cand.item = it;
                            if is_candidate_legal(&cand, &opp.roster[r]) {
                                m[k] = cand;
                                break;
                            }
                        }
                    }
                }
                used_items[k] = m[k].item;
            }
        }
        const ITEM_THREAT_BITS: u32 = threat_bit::QUICK_CLAW
            | threat_bit::RNG_DEF_ITEM
            | threat_bit::STATUS_BERRY
            | threat_bit::HEAL_BERRY
            | threat_bit::LEFTOVERS
            | threat_bit::DMG_BOOST;
        let orig_threats = [c0s[0].threat_mask, c1s[0].threat_mask, c2s[0].threat_mask];
        let mut repaired_threat = 0u32;
        let mut repaired_act_threat = 0u32;
        for k in 0..3 {
            let item_bits = classify_threats(&m[k], None) & ITEM_THREAT_BITS;
            let t_k = (orig_threats[k] & !ITEM_THREAT_BITS) | item_bits;
            repaired_threat |= t_k;
            if k == 0 {
                repaired_act_threat = t_k;
            }
        }
        total_valid_w = 1.0;
        out.push(JointCandidate {
            opp_picked,
            mons: m,
            raw_weight: 1.0,
            threat_mask: repaired_threat,
            active_threat_mask: repaired_act_threat,
        });
    }

    if total_valid_w > 0.0 {
        for j in &mut out {
            j.raw_weight = pick_prob * (j.raw_weight / total_valid_w);
        }
    }
    out.sort_by(|a, b| {
        b.raw_weight
            .total_cmp(&a.raw_weight)
            .then_with(|| joint_key(a).cmp(&joint_key(b)))
    });
    (out, exact_complete)
}

/// Allocate total `k` particles across legal picks:
/// - When `n <= k` (e.g., 2 opp mons revealed => `<= 4` legal back-bench picks with `K = 8`),
///   guarantee at least 1 particle to EVERY legal pick (`p > 0`) so no legal back-bench threat
///   (e.g., Ghost immunity to Explosion) is ever starved to `0` worlds.
/// - When `n > k`, guarantee 1 slot to top picks above `min(min_prob, 0.5 / n)` (up to `k`).
fn apportion_pick_quotas(pick_probs: &[(usize, f64)], k: usize, min_prob: f64) -> Vec<usize> {
    let n = pick_probs.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let mut quotas = vec![0usize; n];
    let mut rem = k;
    let eff_min = if n <= k {
        0.0
    } else {
        min_prob.min(0.5 / (n as f64))
    };

    // 1. Guarantee 1 slot to every legal pick when `n <= k`, or top picks above `eff_min`
    for (i, &(_, p)) in pick_probs.iter().enumerate() {
        if rem == 0 {
            break;
        }
        if i == 0 || (p > 0.0 && p >= eff_min) {
            quotas[i] = 1;
            rem -= 1;
        }
    }
    // 2. Distribute remaining quota by highest-remainder / D'Hondt proportional to `p / (q + 1)`
    while rem > 0 {
        let mut best_i = 0usize;
        let mut best_score = -1.0f64;
        for (i, &(_, p)) in pick_probs.iter().enumerate() {
            let sc = p / ((quotas[i] + 1) as f64);
            if sc > best_score {
                best_score = sc;
                best_i = i;
            }
        }
        quotas[best_i] += 1;
        rem -= 1;
    }
    quotas
}

#[inline]
fn active_archetype_key(m: &MonStatic) -> ([u8; 4], u8, u8) {
    let hp_t = if m.moves.contains(&MOVE_HIDDENPOWER) {
        m.hp_type()
    } else {
        0
    };
    (m.moves, m.item, hp_t)
}

/// Select `quota` diverse particles from one pick's sorted `joints`, prioritizing uncovered
/// **active-mon** discontinuous threats & archetypes across the whole `WorldSet` (so hedged
/// finite-`K` search never collapses all `K` worlds onto a single MAP active set while spreading
/// across back-bench picks!).
fn select_stratified_joints(
    joints: &[JointCandidate],
    quota: usize,
    hedged: bool,
    lock_map_first: bool,
    min_rel_weight: f64,
    global_active_threats: &mut u32,
    global_active_keys: &mut Vec<([u8; 4], u8, u8)>,
) -> Vec<(JointCandidate, f64)> {
    if joints.is_empty() || quota == 0 {
        return Vec::new();
    }
    let total_mass: f64 = joints.iter().map(|j| j.raw_weight).sum();
    if joints.len() <= quota {
        for j in joints {
            *global_active_threats |= j.active_threat_mask;
            let ak = active_archetype_key(&j.mons[0]);
            if !global_active_keys.contains(&ak) {
                global_active_keys.push(ak);
            }
        }
        return joints.iter().map(|j| (j.clone(), j.raw_weight)).collect();
    }

    let mut chosen_idx = Vec::with_capacity(quota);
    let mut used = vec![false; joints.len()];
    let mut covered_threats = 0u32;

    // Always lock in the MAP `joints[0]` for shell-matched picks, raw unhedged mode, or the
    // very first world overall (prevents novelty bonuses from dropping exact matching `bp3` shells!).
    if !hedged || lock_map_first || global_active_keys.is_empty() {
        chosen_idx.push(0usize);
        used[0] = true;
        covered_threats |= joints[0].threat_mask;
        *global_active_threats |= joints[0].active_threat_mask;
        let ak0 = active_archetype_key(&joints[0].mons[0]);
        if !global_active_keys.contains(&ak0) {
            global_active_keys.push(ak0);
        }
    }

    let map_w = joints[0].raw_weight.max(1e-15);
    while chosen_idx.len() < quota {
        let mut best_idx = None;
        let mut best_sc = -1.0f64;
        for (i, j) in joints.iter().enumerate() {
            if used[i] {
                continue;
            }
            let sc = if hedged {
                // Only promote genuinely plausible active variants (avoid absurdly low-prob tails)
                let rel_p = j.raw_weight / map_w;
                if min_rel_weight > 0.0 && !chosen_idx.is_empty() && rel_p < min_rel_weight {
                    continue;
                }
                let ak = active_archetype_key(&j.mons[0]);
                let is_new_active = !global_active_keys.contains(&ak);
                let new_act_bits = (j.active_threat_mask & !*global_active_threats).count_ones() as f64;
                let new_all_bits = (j.threat_mask & !covered_threats).count_ones() as f64;
                let novelty = if rel_p >= 0.08 {
                    1.0 + 2.5 * new_act_bits
                        + if is_new_active { 2.0 } else { 0.0 }
                        + 0.4 * new_all_bits
                } else {
                    1.0 + 0.5 * new_act_bits + 0.2 * new_all_bits
                };
                j.raw_weight * novelty
            } else {
                j.raw_weight
            };
            if sc > best_sc {
                best_sc = sc;
                best_idx = Some(i);
            }
        }
        let Some(bi) = best_idx else { break };
        used[bi] = true;
        chosen_idx.push(bi);
        covered_threats |= joints[bi].threat_mask;
        *global_active_threats |= joints[bi].active_threat_mask;
        let ak = active_archetype_key(&joints[bi].mons[0]);
        if !global_active_keys.contains(&ak) {
            global_active_keys.push(ak);
        }
    }

    // Assign stratum mass: partition pick mass proportionally among chosen representatives
    let chosen_raw_sum: f64 = chosen_idx.iter().map(|&i| joints[i].raw_weight).sum();
    chosen_idx
        .into_iter()
        .map(|i| {
            let j = joints[i].clone();
            let mass = if chosen_raw_sum > 0.0 {
                total_mass * (j.raw_weight / chosen_raw_sum)
            } else {
                total_mass / (quota as f64)
            };
            (j, mass)
        })
        .collect()
}

/// Exhaustively materialize a complete `64 B` `BattleState` + `96 B` `BattleStatic`
/// from `&Observer`, our own private `&OwnTeamState`, and one sampled opponent
/// `(opp_picked, opp_mons)`. Every single field of `BattleState` is set explicitly (`0` wildcards!).
pub fn materialize_world(
    obs: &Observer,
    own: &OwnTeamState,
    opp_picked: [usize; 3],
    opp_mons: [MonStatic; 3],
) -> (BattleState, BattleStatic) {
    let own_side = obs.side & 1;

    let own_mons = [
        own.roster[own.picked[0]],
        own.roster[own.picked[1]],
        own.roster[own.picked[2]],
    ];

    let teams = if own_side == 0 {
        [own_mons, opp_mons]
    } else {
        [opp_mons, own_mons]
    };
    let info = BattleStatic::new(teams[0], teams[1]);

    // Exhaustive `MonDyn` construction for both sides (`[0..2][0..3]`)
    let mut mons = [[MonDyn::default(); 3]; 2];
    let side_picked = if own_side == 0 {
        [own.picked, opp_picked]
    } else {
        [opp_picked, own.picked]
    };

    for s in 0..2 {
        let s_obs = &obs.sides[s];
        let is_own = s == own_side;
        for slot in 0..3 {
            let spec = info.teams[s][slot];
            let r_idx = side_picked[s][slot];
            let m_obs = s_obs.roster.get(r_idx);
            let max_hp = spec.max_hp();

            let hp = if max_hp == 0 {
                0
            } else if is_own {
                if let Some(exact) = own.live_hp[slot] {
                    exact.min(max_hp)
                } else if let Some(mo) = m_obs {
                    if mo.fainted {
                        0
                    } else if let Some(ex) = mo.hp_exact {
                        ex.min(max_hp)
                    } else {
                        let (lo, hi) = mo.hp_interval(max_hp);
                        ((lo as u32 + hi as u32) / 2).clamp(1, max_hp as u32) as u16
                    }
                } else {
                    max_hp
                }
            } else if let Some(mo) = m_obs {
                if mo.fainted {
                    0
                } else if let Some(ex) = mo.hp_exact {
                    ex.min(max_hp)
                } else {
                    let (lo, hi) = mo.hp_interval(max_hp);
                    ((lo as u32 + hi as u32) / 2).clamp(1, max_hp as u32) as u16
                }
            } else {
                max_hp
            };

            let status = if hp == 0 {
                Status::Fnt
            } else {
                m_obs.map(|mo| mo.status).unwrap_or(Status::None)
            };

            let sleep_turns = if status == Status::Slp {
                if is_own {
                    if let Some(st) = own.live_sleep_turns[slot] {
                        st.clamp(1, 6)
                    } else if let Some(mo) = m_obs {
                        estimate_rem_sleep_turns(mo.sleep_turns, mo.is_rest_sleep)
                    } else {
                        2
                    }
                } else if let Some(mo) = m_obs {
                    estimate_rem_sleep_turns(mo.sleep_turns, mo.is_rest_sleep)
                } else {
                    2
                }
            } else {
                0
            };

            let pp = if is_own && own.live_pp[slot].is_some() {
                own.live_pp[slot].unwrap()
            } else {
                let mut out_pp = [0u8; 4];
                let struggled = m_obs.map(|mo| mo.struggled).unwrap_or(false);
                if !struggled {
                    for mi in 0..4 {
                        let mv = spec.moves[mi];
                        if mv == MOVE_NONE {
                            out_pp[mi] = 0;
                        } else {
                            let max_pp = MOVE_TABLE[mv as usize].max_pp;
                            let used = m_obs
                                .and_then(|mo| {
                                    (0..mo.n_revealed_moves as usize)
                                        .find(|&k| mo.revealed_moves[k] == mv)
                                        .map(|k| mo.move_pp_used[k])
                                })
                                .unwrap_or(0);
                            out_pp[mi] = max_pp.saturating_sub(used);
                        }
                    }
                }
                out_pp
            };

            let mut md = MonDyn {
                hp_status: 0,
                pp,
            };
            md.set_hp(hp);
            md.set_status(status);
            if status == Status::Slp {
                md.set_sleep_turns(sleep_turns);
            }
            mons[s][slot] = md;
        }
    }

    // Start from explicit zeroed `BattleState` and populate every single field explicitly
    let mut state = BattleState {
        mons,
        boosts_tc: [gen2_castle_engine::state::NEUTRAL_BOOSTS_TC; 2],
        active_vol: [4u32 << 13; 2], // last_move_slot = 4 (None)
        side_ctrl: [0; 2],
        turn_phase_win: 0,
        sub_hp: [0; 2],
        items_field: 6u32 << 23, // pending_move = 6 (None)
    };

    for s in 0..2 {
        let s_obs = &obs.sides[s];
        // Active party index (`0..3`)
        let act_slot = s_obs
            .active_slot
            .and_then(|r| side_picked[s].iter().position(|&x| x == r))
            .unwrap_or(0);
        state.set_active_idx(s, act_slot);

        // Side conditions
        state.set_spikes(s, s_obs.spikes);
        state.set_reflect_turns(s, s_obs.reflect.min(7));
        state.set_lightscreen_turns(s, s_obs.lightscreen.min(7));
        state.set_safeguard_turns(s, s_obs.safeguard.min(7));
        state.set_mist(s, s_obs.mist);
        state.set_foresight(s, s_obs.foresight);
        state.set_must_recharge(s, s_obs.must_recharge);
        state.set_perish_caster(s, s_obs.perish_caster);

        // Boosts & Toxic counter
        for st_i in 0..7 {
            state.set_boost(s, st_i, s_obs.boosts[st_i]);
        }
        state.set_toxic_counter(s, s_obs.toxic_counter.min(15));

        // Active volatiles & timers
        state.set_confusion_turns(s, if s_obs.confusion { 2 } else { 0 });
        state.set_perish_turns(s, s_obs.perish_turns.min(7));
        state.set_stall_counter(s, s_obs.stall_counter.min(3));

        let act_spec = info.teams[s][act_slot];
        if s_obs.rollout_cnt > 0 && s_obs.rollout_move != MOVE_NONE {
            if let Some(r_slot) = act_spec.moves.iter().position(|&m| m == s_obs.rollout_move) {
                state.set_rollout_cnt(s, s_obs.rollout_cnt.min(5));
                state.set_rollout_slot(s, r_slot);
            } else {
                state.set_rollout_cnt(s, 0);
                state.set_rollout_slot(s, 0);
            }
        } else {
            state.set_rollout_cnt(s, 0);
            state.set_rollout_slot(s, 0);
        }

        let last_mv_slot = if s_obs.last_move != MOVE_NONE {
            act_spec
                .moves
                .iter()
                .position(|&m| m == s_obs.last_move)
                .map(|i| i as u8)
                .unwrap_or(4)
        } else {
            4
        };
        state.set_last_move_slot(s, last_mv_slot);
        if s_obs.spite_cleared {
            state.set_vol(s, vol_flag::SPITE_CLEARED);
        }
        if s_obs.encore && last_mv_slot < 4 {
            state.set_encore_turns(s, 2);
            state.set_encore_slot(s, last_mv_slot as usize);
        } else {
            state.set_encore_turns(s, 0);
            state.set_encore_slot(s, 0);
        }

        if s_obs.curse {
            state.set_vol(s, vol_flag::CURSE);
        }
        if s_obs.leech_seed {
            state.set_vol(s, vol_flag::LEECH_SEED);
        }
        if s_obs.trapped {
            state.set_vol(s, vol_flag::TRAPPED);
        }
        if s_obs.destiny_bond {
            state.set_vol(s, vol_flag::DESTINY_BOND);
        }
        if s_obs.attract {
            state.set_vol(s, vol_flag::ATTRACT);
        }
        if s_obs.defense_curl {
            state.set_vol(s, vol_flag::DEFENSE_CURL);
        }
        if s_obs.minimize {
            state.set_vol(s, vol_flag::MINIMIZE);
        }
        if s_obs.nightmare {
            state.set_vol(s, vol_flag::NIGHTMARE);
        }
        if s_obs.focus_energy {
            state.set_vol(s, vol_flag::FOCUS_ENERGY);
        }

        // Substitute HP (preserves Baton-Passed creator Substitute HP!)
        state.sub_hp[s] = if s_obs.sub_active {
            let hp_val = if s_obs.sub_hp > 0 {
                s_obs.sub_hp
            } else {
                act_spec.max_hp() / 4
            };
            hp_val.clamp(1, 255) as u8
        } else {
            0
        };

        // Items (`item_src[0..6]`, honoring consumed & Thief-stolen victim source!)
        for slot in 0..3 {
            let r_idx = side_picked[s][slot];
            let own_src = (s * 3 + slot + 1) as u8;
            let orig_item = info.teams[s][slot].item;
            let src = match s_obs.roster.get(r_idx) {
                Some(mo) => match mo.live_item {
                    Some(None) => 0,
                    Some(Some(cur_it)) if mo.gained_item => {
                        // Prefer exact Thief victim `(vs, vslot)` when tracked!
                        mo.stolen_from
                            .and_then(|(vs, vslot)| {
                                let vs_u = (vs as usize) & 1;
                                side_picked[vs_u]
                                    .iter()
                                    .position(|&r| r == vslot as usize)
                                    .map(|p_idx| (vs_u * 3 + p_idx + 1) as u8)
                            })
                            .or_else(|| {
                                (1u8..=6u8).find(|&cand_src| info.item_by_src(cand_src) == cur_it)
                            })
                            .unwrap_or(if orig_item != ITEM_NONE { own_src } else { 0 })
                    }
                    _ => {
                        if orig_item != ITEM_NONE {
                            own_src
                        } else {
                            0
                        }
                    }
                },
                None => {
                    if orig_item != ITEM_NONE {
                        own_src
                    } else {
                        0
                    }
                }
            };
            state.set_item_src(s, slot, src);
        }
    }

    // Weather, turn, winner, phase, residuals, rollout first-hit marker
    state.set_weather(obs.weather, obs.weather_turns.min(7));
    state.set_pending_move(6);
    state.set_rest_deferred(false);
    state.set_bp_pursuit(false);
    state.set_residuals_done(obs.residuals_done);
    state.clear_stalled_this_turn();
    state.set_locked_first_hit_recv(0, obs.sides[0].locked_first_hit_recv);
    state.set_locked_first_hit_recv(1, obs.sides[1].locked_first_hit_recv);
    state.set_turn(obs.turn.max(1));

    let a0 = state.alive_count(0);
    let a1 = state.alive_count(1);
    let winner = if let Some(w) = obs.winner {
        if w == 0 { Winner::P1 } else { Winner::P2 }
    } else if obs.finished {
        Winner::Tie
    } else if a0 == 0 && a1 == 0 {
        Winner::Tie
    } else if a1 == 0 {
        Winner::P1
    } else if a0 == 0 {
        Winner::P2
    } else {
        Winner::Ongoing
    };
    state.set_winner(winner);
    if winner == Winner::Ongoing {
        let phase = match obs.pending_bp_side {
            Some(0) => Phase::BatonPassP1,
            Some(1) => Phase::BatonPassP2,
            _ => {
                let f0 = !state.active_mon(0).is_alive();
                let f1 = !state.active_mon(1).is_alive();
                match (f0, f1) {
                    (true, true) => Phase::ForceSwitchBoth,
                    (true, false) => Phase::ForceSwitchP1,
                    (false, true) => Phase::ForceSwitchP2,
                    (false, false) => Phase::Normal,
                }
            }
        };
        state.set_phase(phase);
        if matches!(
            phase,
            Phase::ForceSwitchP1 | Phase::ForceSwitchP2 | Phase::ForceSwitchBoth
        ) && !obs.residuals_done
        {
            let tc_mask = obs.turn_cut_skipped_mask();
            if tc_mask != 0 {
                state.set_pending_move(tc_mask);
            }
        }
    }

    (state, info)
}

#[inline]
fn estimate_rem_sleep_turns(elapsed_cant_turns: u8, is_rest_sleep: bool) -> u8 {
    if is_rest_sleep {
        // Rest sleeps exactly 2 skipped turns (`counter = 3` initially; wakes at `counter == 1`)
        3u8.saturating_sub(elapsed_cant_turns).max(1)
    } else {
        // Castle #10: non-Rest sleep `1..=4` skipped turns (`counter ∈ 2..=5` initially)
        let hi = 5u8.saturating_sub(elapsed_cant_turns).max(1);
        ((1 + hi + 1) / 2).clamp(1, 5)
    }
}

/// Build a `WorldSet` of at most `cfg.k_worlds` complete-information worlds strictly from
/// `&Observer`, `&OpponentBelief`, and our own `&OwnTeamState`.
pub fn build_worlds(
    obs: &Observer,
    belief: &OpponentBelief,
    own: &OwnTeamState,
    cfg: &WorldBuilderConfig,
) -> WorldSet {
    let hedged = cfg.search_temp > 1.0 + 1e-9 || cfg.threat_floor > 1e-9;
    let shell_matched = belief.matching_shells >= 1;
    let k = if hedged && shell_matched {
        // When an authentic 6-mon `bp3` shell matches preview + all revealed evidence, avoid
        // filling extra slots with hallucinated non-shell Tier-2/3 sets (which dilute true-shell
        // mass and fragment per-world search depth!). Reserve `K = 16+` diversity for OOD (`0` shells).
        cfg.k_worlds.clamp(1, 8)
    } else {
        cfg.k_worlds.max(1)
    };

    // 1. Compress per-slot candidates by discontinuous archetype (zero continuous DV splitting!)
    let slot_arch: Vec<Vec<MonCandidate>> = belief
        .slot_cands
        .iter()
        .map(|c| compress_slot_archetypes(c))
        .collect();
    if slot_arch.len() < 3 {
        // Switch-only feed without `|poke|` preview has fewer than 3 known opponent roster slots.
        return WorldSet {
            particles: Vec::new(),
            exact_cartesian: false,
            legal_picks: 0,
        };
    }

    // 2. Collect legal 3-of-6 picks sorted by descending probability, tie-broken by subset index
    let mut legal_picks: Vec<(usize, f64)> = belief
        .pick_probs
        .iter()
        .enumerate()
        .filter(|&(i, &p)| {
            p > 0.0 && SUBSETS_6_3[i].iter().all(|&r| (r as usize) < slot_arch.len())
        })
        .map(|(i, &p)| (i, p))
        .collect();
    legal_picks.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let n_legal_picks = legal_picks.len();

    // 3. Enumerate Item-Clause-valid joints per legal pick & check exact Cartesian eligibility
    let mut all_exact = true;
    let mut total_exact_count = 0usize;
    let mut per_pick_joints: Vec<Vec<JointCandidate>> = Vec::with_capacity(legal_picks.len());
    let max_valid_joints = (k * 16).clamp(64, 512);

    for &(sub_idx, pick_p) in &legal_picks {
        let opp_picked = canonical_opp_party_order(obs, SUBSETS_6_3[sub_idx]);
        let (joints, exact) = enumerate_pick_joints(
            obs,
            opp_picked,
            pick_p,
            &slot_arch,
            k,
            max_valid_joints,
        );
        if !exact {
            all_exact = false;
        }
        total_exact_count = total_exact_count.saturating_add(joints.len());
        per_pick_joints.push(joints);
    }

    let mut exact_cartesian = all_exact && total_exact_count > 0 && total_exact_count <= k;
    let mut selected: Vec<(JointCandidate, f64)> = Vec::with_capacity(k);

    if exact_cartesian {
        for joints in per_pick_joints {
            for j in joints {
                let w = j.raw_weight;
                selected.push((j, w));
            }
        }
    } else {
        let mut quotas = apportion_pick_quotas(&legal_picks, k, cfg.backbench_min_prob);
        if hedged && shell_matched {
            // Cap per-pick particles when a 6-mon `bp3` shell matches:
            // 1 exact-shell world per legal pick (or at most `min(matching_shells + 1, 2)` when
            // all 3 opponent mons are revealed so 1 exact shell + 1 tech hedge stay deep!).
            let per_pick_cap = if n_legal_picks <= 1 {
                (belief.matching_shells + 1).min(3)
            } else {
                belief.matching_shells.min(2)
            };
            for q in &mut quotas {
                if *q > per_pick_cap {
                    *q = per_pick_cap;
                }
            }
        } else if hedged && !shell_matched && cfg.ood_per_pick_cap > 0 {
            let cap = if n_legal_picks <= 1 {
                cfg.ood_per_pick_cap
            } else {
                cfg.ood_per_pick_cap.min(3)
            };
            for q in &mut quotas {
                if *q > cap {
                    *q = cap;
                }
            }
        }
        let mut global_active_threats = 0u32;
        let mut global_active_keys: Vec<([u8; 4], u8, u8)> = Vec::with_capacity(k);
        let lock_map = shell_matched || cfg.ood_per_pick_cap > 0;
        let min_rel = if !shell_matched { cfg.ood_min_rel_weight } else { 0.0 };
        for (joints, q) in per_pick_joints.into_iter().zip(quotas) {
            if q == 0 {
                continue;
            }
            selected.extend(select_stratified_joints(
                &joints,
                q,
                hedged,
                lock_map,
                min_rel,
                &mut global_active_threats,
                &mut global_active_keys,
            ));
        }
    }

    // 4. Normalize raw weights & apply hedged search tempering/floor (strictly skipped when unhedged!)
    let raw_sum: f64 = selected.iter().map(|(_, w)| *w).sum();
    let n_sel = selected.len().max(1);
    for (_, w) in &mut selected {
        *w = if raw_sum > 0.0 {
            *w / raw_sum
        } else {
            1.0 / (n_sel as f64)
        };
    }
    let mut final_weights: Vec<f64> = if hedged {
        let temp = if shell_matched {
            cfg.search_temp.clamp(1.0, 1.25)
        } else {
            cfg.search_temp.max(1.0)
        };
        let floor_ratio = if shell_matched {
            cfg.threat_floor.clamp(0.0, 0.08)
        } else {
            cfg.threat_floor.clamp(0.0, 1.0)
        };
        let floor_w = floor_ratio / (n_sel as f64);
        let mut ws: Vec<f64> = selected
            .iter()
            .map(|(_, rw)| rw.max(1e-15).powf(1.0 / temp))
            .collect();
        apply_simplex_floor(&mut ws, floor_w);
        ws
    } else {
        selected.iter().map(|(_, rw)| *rw).collect()
    };

    // 5. Materialize 64B `BattleState` + 96B `BattleStatic` for every selected particle
    let mut particles = Vec::with_capacity(selected.len());
    for ((j, raw_w), w) in selected.into_iter().zip(final_weights.drain(..)) {
        let (state, info) = materialize_world(obs, own, j.opp_picked, j.mons);
        particles.push(WorldParticle {
            state,
            info,
            weight: w,
            raw_weight: raw_w,
            opp_picked: j.opp_picked,
            own_picked: own.picked,
            threat_mask: j.threat_mask,
        });
    }

    // Sort canonically descending by weight before optional active non-Rest sleep stratification
    particles.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.opp_picked.cmp(&b.opp_picked))
            .then_with(|| a.state.state_key().cmp(&b.state.state_key()))
    });

    // 6. Stratify uncertain active non-Rest sleep turns (Castle #10: initial counter ∈ {2,3,4,5},
    //    so after `e` skipped turns remaining counter is uniform over `lo..=hi` where
    //    `lo = if e == 0 { 2 } else { 1 }` and `hi = (5 - e).max(1)`).
    //    Collapsing `{1..=hi}` to a single point estimate sets `P(wake this turn) = 0`, causing
    //    false `cert` collapse and random move choice on the wake-up turn!
    let own_side = obs.side & 1;
    let opp_side = own_side ^ 1;
    for s in [own_side, opp_side] {
        let s_obs = &obs.sides[s];
        let Some(act_r) = s_obs.active_slot else {
            continue;
        };
        let Some(mo) = s_obs.roster.get(act_r) else {
            continue;
        };
        if mo.fainted || mo.status != Status::Slp || mo.is_rest_sleep {
            continue;
        }
        if s == own_side {
            let own_pi = own.picked.iter().position(|&r| r == act_r);
            if own_pi.and_then(|pi| own.live_sleep_turns[pi]).is_some() {
                continue;
            }
        }
        let e = mo.sleep_turns;
        let lo_rem = if e == 0 { 2u8 } else { 1u8 };
        let hi_rem = 5u8.saturating_sub(e).max(1);
        if lo_rem >= hi_rem {
            continue;
        }
        let n_rem = (hi_rem - lo_rem + 1) as usize;
        if particles.len() * n_rem <= MAX_BAYES_WORLDS {
            // Exact uniform expansion across every legal remaining sleep counter `lo_rem..=hi_rem`
            let mut expanded = Vec::with_capacity(particles.len() * n_rem);
            let frac = 1.0 / (n_rem as f64);
            for p in particles {
                let act_slot = p.state.active_idx(s);
                for rem in lo_rem..=hi_rem {
                    let mut np = p.clone();
                    np.state.mons[s][act_slot].set_sleep_turns(rem);
                    np.weight *= frac;
                    np.raw_weight *= frac;
                    expanded.push(np);
                }
            }
            particles = expanded;
        } else {
            // Two-point stratification preserving exact earliest-wake probability `1 / n_rem`
            // (crucially exact `P(wake this turn)` whenever `e >= 1`!)
            exact_cartesian = false;
            let max_base = MAX_BAYES_WORLDS / 2;
            if particles.len() > max_base {
                particles.truncate(max_base);
                let wsum: f64 = particles.iter().map(|p| p.weight).sum();
                let rsum: f64 = particles.iter().map(|p| p.raw_weight).sum();
                for p in &mut particles {
                    if wsum > 0.0 {
                        p.weight /= wsum;
                    }
                    if rsum > 0.0 {
                        p.raw_weight /= rsum;
                    }
                }
            }
            let p_lo = 1.0 / (n_rem as f64);
            let p_hi = 1.0 - p_lo;
            let hi_rep = ((lo_rem + 1) + hi_rem + 1) / 2;
            let mut expanded = Vec::with_capacity(particles.len() * 2);
            for p in particles {
                let act_slot = p.state.active_idx(s);
                let mut p1 = p.clone();
                p1.state.mons[s][act_slot].set_sleep_turns(lo_rem);
                p1.weight *= p_lo;
                p1.raw_weight *= p_lo;
                expanded.push(p1);

                let mut p2 = p;
                p2.state.mons[s][act_slot].set_sleep_turns(hi_rep);
                p2.weight *= p_hi;
                p2.raw_weight *= p_hi;
                expanded.push(p2);
            }
            particles = expanded;
        }
    }

    // Final canonical sort descending by weight (tie-broken by opp_picked + state_key for 0-ULP determinism)
    particles.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.opp_picked.cmp(&b.opp_picked))
            .then_with(|| a.state.state_key().cmp(&b.state.state_key()))
    });

    WorldSet {
        particles,
        exact_cartesian,
        legal_picks: n_legal_picks,
    }
}

/// Convenience one-shot wrapper: computes `OpponentBelief` and builds `WorldSet`.
pub fn build_worlds_from_obs(
    obs: &Observer,
    pool: &BeliefPool,
    own: &OwnTeamState,
    preview_opp_ev: Option<&[f64; 60]>,
    cfg: &WorldBuilderConfig,
) -> (OpponentBelief, WorldSet) {
    build_worlds_from_obs_with_actions(obs, pool, own, preview_opp_ev, None, cfg)
}

/// Same as [`build_worlds_from_obs_with_actions`], additionally incorporating optional rematch
/// prior `rematch = Some((prev_obs, same_prob))`. Returns `(belief, worlds, rematch_active)`.
pub fn build_worlds_from_obs_full(
    obs: &Observer,
    rematch: Option<(&Observer, f64)>,
    pool: &BeliefPool,
    own: &OwnTeamState,
    preview_opp_ev: Option<&[f64; 60]>,
    action_belief: Option<&crate::belief::ActionBeliefState>,
    cfg: &WorldBuilderConfig,
) -> (OpponentBelief, WorldSet, bool) {
    let (belief, rematch_active) = crate::belief::compute_opponent_belief_with_rematch(
        obs,
        rematch,
        pool,
        &own.roster,
        preview_opp_ev,
        action_belief,
        &cfg.belief_cfg,
    );
    let worlds = build_worlds(obs, &belief, own, cfg);
    (belief, worlds, rematch_active)
}

/// Same as [`build_worlds_from_obs`], incorporating optional online [`ActionBeliefState`].
pub fn build_worlds_from_obs_with_actions(
    obs: &Observer,
    pool: &BeliefPool,
    own: &OwnTeamState,
    preview_opp_ev: Option<&[f64; 60]>,
    action_belief: Option<&crate::belief::ActionBeliefState>,
    cfg: &WorldBuilderConfig,
) -> (OpponentBelief, WorldSet) {
    let belief = crate::belief::compute_opponent_belief_with_actions(
        obs,
        pool,
        &own.roster,
        preview_opp_ev,
        action_belief,
        &cfg.belief_cfg,
    );
    let worlds = build_worlds(obs, &belief, own, cfg);
    (belief, worlds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::synthesize_mon_static;
    use gen2_castle_engine::dex_data::{
        move_from_name, species_from_name, ITEM_BERRYJUICE, ITEM_GOLDBERRY, ITEM_LEFTOVERS,
        ITEM_MIRACLEBERRY, ITEM_QUICKCLAW, ITEM_THICKCLUB,
    };

    fn dummy_roster() -> [MonStatic; 6] {
        let mk = |sp: &str, lv: u8, g: u8, it: u8, mvs: [&str; 4]| {
            synthesize_mon_static(
                species_from_name(sp).unwrap(),
                lv,
                g,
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
        };
        [
            mk("snorlax", 55, 1, ITEM_LEFTOVERS, ["bodyslam", "curse", "rest", "earthquake"]),
            mk("zapdos", 50, 0, ITEM_MIRACLEBERRY, ["thunder", "drillpeck", "rest", "sleeptalk"]),
            mk("marowak", 50, 1, ITEM_THICKCLUB, ["earthquake", "rockslide", "swordsdance", "bodyslam"]),
            mk("gengar", 50, 2, ITEM_BERRYJUICE, ["thunderbolt", "icepunch", "explosion", "destinybond"]),
            mk("starmie", 50, 0, ITEM_GOLDBERRY, ["surf", "psychic", "recover", "thunderwave"]),
            mk("raikou", 50, 0, ITEM_QUICKCLAW, ["thunderbolt", "crunch", "rest", "sleeptalk"]),
        ]
    }

    #[test]
    fn exact_cartesian_triggers_when_legal_worlds_le_k() {
        let r = dummy_roster();
        let pool = BeliefPool::from_components(
            vec![crate::belief::PoolTeam {
                id: "only".into(),
                weight: 1.0,
                sets: r,
            }],
            vec![],
            vec![],
        );
        let mut obs = Observer::new(0);
        for m in &r {
            let sp = gen2_castle_engine::dex_data::SPECIES_KEYS[m.species as usize];
            let g = match m.gender() { 1 => ", M", 2 => ", F", _ => "" };
            obs.push_line(&format!("|poke|p1|{sp}, L{}{g}|item", m.level()));
            obs.push_line(&format!("|poke|p2|{sp}, L{}{g}|item", m.level()));
        }
        // Reveal all 3 opponent mons & all their moves + items so only 1 exact world exists!
        obs.push_line("|turn|1");
        obs.push_line("|switch|p1a: snorlax|snorlax, L55, M|100/100");
        obs.push_line("|switch|p2a: snorlax|snorlax, L55, M|100/100");
        obs.push_line("|-heal|p2a: snorlax|100/100|[from] item: Leftovers");
        for mv in ["Body Slam", "Curse", "Rest", "Earthquake"] {
            obs.push_line(&format!("|move|p2a: snorlax|{mv}|p1a: snorlax"));
        }
        obs.push_line("|switch|p2a: zapdos|zapdos, L50|100/100");
        for mv in ["Thunder", "Drill Peck", "Rest", "Sleep Talk"] {
            obs.push_line(&format!("|move|p2a: zapdos|{mv}|p1a: snorlax"));
        }
        obs.push_line("|-enditem|p2a: zapdos|Miracle Berry");
        obs.push_line("|switch|p2a: marowak|marowak, L50, M|100/100");
        for mv in ["Earthquake", "Rock Slide", "Swords Dance", "Body Slam"] {
            obs.push_line(&format!("|move|p2a: marowak|{mv}|p1a: snorlax"));
        }
        obs.push_line("|-item|p2a: marowak|Thick Club|[from] move: Thief"); // not thief-gained unless thief
        // Set exact original item on marowak directly for test clarity:
        obs.sides[1].roster[2].original_item = Some(Some(ITEM_THICKCLUB));
        obs.sides[1].roster[2].live_item = Some(Some(ITEM_THICKCLUB));
        obs.sides[1].roster[2].gained_item = false;

        let own = OwnTeamState::from_roster_and_pick(r, [0, 1, 2]);
        let cfg = WorldBuilderConfig::raw_unhedged(6);
        let (_bel, ws) = build_worlds_from_obs(&obs, &pool, &own, None, &cfg);
        assert!(ws.exact_cartesian, "expected exact Cartesian when 1 legal world <= K=6");
        assert_eq!(ws.particles.len(), 1);
        assert!((ws.particles[0].weight - 1.0).abs() < 1e-12);
        assert!(satisfies_item_clause([
            ws.particles[0].info.teams[1][0].item,
            ws.particles[0].info.teams[1][1].item,
            ws.particles[0].info.teams[1][2].item,
        ]));
    }
}
