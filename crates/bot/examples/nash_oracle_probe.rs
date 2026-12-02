//! Stage A Multi-Turn Matrix-LP Oracle Probe (`nash_oracle_probe`).
//!
//! Subcommands:
//!   - `duel`: Paired CRN open-picks duels comparing `oracle:D` (`D=0..4`) vs `oracle:D'`
//!     or `root-do:CAP` (open-picks `policy-v7`).
//!   - `br-duel`: Exact-Distribution Best Response exploitability against `oracle:D` or
//!     `root-do:CAP` (open-picks, identical BR attacker to `ceiling_audit br-duel`).
//!   - `audit`: Probe 2B — compares `D=0 (CF-V_net v3)`, `D=1`, `D=2`, `D=3` values,
//!     policies, interval widths, and latencies on real midgame (`3v3`/`3v2`/`2v2`) boards.
//!
//! M2M output: single compact JSON summary line on stdout; per-game/position JSONL to `--out`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use conformance::fixture::repo_root;
use conformance::load_dex;
use nc2000_bot::accounting::LeafSettlementMode;
use nc2000_bot::adaptive_budget::BATTLE_CAP;
use nc2000_bot::belief::Belief;
use nc2000_bot::blind::{BlindSearch, RootDoConfig};
use nc2000_bot::eval::turn_limit_outcome_value;
use nc2000_bot::exact::{solve_matrix, solve_matrix_full};
use nc2000_bot::nash_oracle::{NashOracle, NashOracleConfig, NashTree, NashTreeConfig};
use nc2000_bot::observe::Observer;
use nc2000_bot::player_state::LocalPlayer;
use nc2000_bot::preview::{action_index, load_meta_pool, preview_actions, MetaPool};
use nc2000_bot::preview_search::{SteppedCfPreview, TrajCalibConfig};
use nc2000_bot::smmcts::{dominated_actions, RmConfig, SelRule};
use nc2000_bot::SplitMix64;
use nc2000_engine::battle::{Outcome, PokemonSet, SearchChoice};
use nc2000_engine::compact::CompactBattle;
use nc2000_engine::dex::Dex;
use nc2000_engine::fxhash::FxHashMap;
use nc2000_engine::state::{Battle, RequestState};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct WeightedCatalog {
    teams: Vec<WeightedTeam>,
}

#[derive(Deserialize)]
struct WeightedTeam {
    sets: Vec<PokemonSet>,
    #[serde(rename = "drawWeight")]
    draw_weight: Option<f64>,
}

#[derive(Clone, Debug)]
enum ArmSpec {
    Oracle(NashOracleConfig),
    Tree(NashTreeConfig),
    RootDo {
        cap: u32,
        blind: bool,
        opp_pick_smoothing: Option<f64>,
        condition_on_lead: bool,
        decay_tau: f64,
        max_turn: u16,
    },
}

fn parse_arm(spec: &str) -> ArmSpec {
    if let Some(rest) = spec.strip_prefix("oracle:") {
        let mut parts = rest.split(',');
        let depth: u8 = parts
            .next()
            .expect("oracle:D")
            .parse()
            .expect("bad oracle depth");
        let mut cfg = NashOracleConfig::preset_for_depth(depth);
        for kv in parts {
            if kv == "no-mask" {
                cfg.use_interior_mask = false;
            } else if let Some(v) = kv.strip_prefix("kmax=") {
                cfg.k_max_root = v.parse().expect("bad kmax");
            } else if let Some(v) = kv.strip_prefix("kinner=") {
                cfg.k_max_inner = v.parse().expect("bad kinner");
            } else if let Some(v) = kv.strip_prefix("kinit=") {
                cfg.k_init_root = v.parse().expect("bad kinit");
            } else if let Some(v) = kv.strip_prefix("eps=") {
                cfg.eps_root = v.parse().expect("bad eps");
            } else if let Some(v) = kv.strip_prefix("epsi=") {
                cfg.eps_inner = v.parse().expect("bad epsi");
            } else if let Some(v) = kv.strip_prefix("hp=") {
                cfg.hp_buckets = v.parse().expect("bad hp");
            } else if let Some(v) = kv.strip_prefix("eg=") {
                cfg.endgame_rollouts = v.parse().expect("bad eg");
            } else if let Some(v) = kv.strip_prefix("z=") {
                cfg.z_conf = v.parse().expect("bad z");
            } else if !kv.is_empty() {
                panic!("unknown oracle option: {kv}");
            }
        }
        ArmSpec::Oracle(cfg)
    } else if let Some(rest) = spec.strip_prefix("tree:") {
        let mut parts = rest.split(',');
        let iters: u32 = parts
            .next()
            .expect("tree:ITERS")
            .parse()
            .expect("bad tree iters");
        let mut cfg = NashTreeConfig {
            iterations: iters,
            ..Default::default()
        };
        for kv in parts {
            if kv == "no-mask" {
                cfg.use_interior_mask = false;
            } else if let Some(v) = kv.strip_prefix("c=") {
                cfg.c_exp = v.parse().expect("bad c");
            } else if let Some(v) = kv.strip_prefix("cp=") {
                cfg.c_puct = v.parse().expect("bad cp");
            } else if let Some(v) = kv.strip_prefix("lpmin=") {
                cfg.lp_min_visits = v.parse().expect("bad lpmin");
            } else if let Some(v) = kv.strip_prefix("m=") {
                cfg.mix_margin = v.parse().expect("bad m");
            } else if let Some(v) = kv.strip_prefix("hp=") {
                cfg.hp_buckets = v.parse().expect("bad hp");
            } else if !kv.is_empty() {
                panic!("unknown tree option: {kv}");
            }
        }
        ArmSpec::Tree(cfg)
    } else if let Some(rest) = spec.strip_prefix("root-do:") {
        ArmSpec::RootDo {
            cap: rest.parse().expect("bad root-do cap"),
            blind: false,
            opp_pick_smoothing: None,
            condition_on_lead: false,
            decay_tau: 0.0,
            max_turn: 0,
        }
    } else if let Some(rest) = spec.strip_prefix("root-do-blind:") {
        ArmSpec::RootDo {
            cap: rest.parse().expect("bad root-do-blind cap"),
            blind: true,
            opp_pick_smoothing: None,
            condition_on_lead: false,
            decay_tau: 0.0,
            max_turn: 0,
        }
    } else if let Some(rest) = spec.strip_prefix("root-do-opp-lead:") {
        let mut parts = rest.split(',');
        let cap: u32 = parts
            .next()
            .expect("root-do-opp-lead:CAP")
            .parse()
            .expect("bad root-do-opp-lead cap");
        let mut smoothing = 0.35f64;
        let mut decay_tau = 0.0f64;
        let mut max_turn = 0u16;
        for kv in parts {
            if let Some(v) = kv.strip_prefix("s=") {
                smoothing = v.parse().expect("bad s");
            } else if let Some(v) = kv.strip_prefix("tau=") {
                decay_tau = v.parse().expect("bad tau");
            } else if let Some(v) = kv.strip_prefix("mt=") {
                max_turn = v.parse().expect("bad mt");
            } else if !kv.is_empty() {
                panic!("unknown root-do-opp-lead option: {kv}");
            }
        }
        ArmSpec::RootDo {
            cap,
            blind: true,
            opp_pick_smoothing: Some(smoothing),
            condition_on_lead: true,
            decay_tau,
            max_turn,
        }
    } else if let Some(rest) = spec.strip_prefix("root-do-opp:") {
        let mut parts = rest.split(',');
        let cap: u32 = parts
            .next()
            .expect("root-do-opp:CAP")
            .parse()
            .expect("bad root-do-opp cap");
        let mut smoothing = 0.15f64;
        for kv in parts {
            if let Some(v) = kv.strip_prefix("s=") {
                smoothing = v.parse().expect("bad s");
            } else if !kv.is_empty() {
                panic!("unknown root-do-opp option: {kv}");
            }
        }
        ArmSpec::RootDo {
            cap,
            blind: true,
            opp_pick_smoothing: Some(smoothing),
            condition_on_lead: false,
            decay_tau: 0.0,
            max_turn: 0,
        }
    } else {
        panic!("unknown arm spec {spec:?} (expected oracle:D[,opts] | tree:ITERS[,opts] | root-do:CAP | root-do-blind:CAP | root-do-opp:CAP[,s=0.15] | root-do-opp-lead:CAP[,s=0.35,tau=4,mt=8])");
    }
}

fn one_hot_preview_policy(triple: [u8; 3]) -> Option<Vec<f64>> {
    if triple[2] == 0 {
        return None;
    }
    let canon = if triple[1] > triple[2] {
        [triple[0], triple[2], triple[1]]
    } else {
        triple
    };
    let acts = preview_actions();
    let idx = action_index(&acts, canon)?;
    let mut pol = vec![0.0; acts.len()];
    pol[idx] = 1.0;
    Some(pol)
}

fn load_catalog_and_schedule(
    catalog_rel: &str,
    total_pairs: usize,
    seed: u64,
) -> (
    WeightedCatalog,
    Vec<(usize, usize, String, u64, u64, u64, u64)>,
) {
    let root = repo_root();
    let path = if std::path::Path::new(catalog_rel).is_absolute() {
        PathBuf::from(catalog_rel)
    } else {
        root.join(catalog_rel)
    };
    let raw = std::fs::read_to_string(&path).expect("read catalog");
    let catalog: WeightedCatalog = serde_json::from_str(&raw).expect("parse catalog");
    let n = catalog.teams.len();
    assert!(n > 0, "empty catalog");
    let weights: Vec<f64> = catalog
        .teams
        .iter()
        .map(|t| t.draw_weight.unwrap_or(1.0).max(0.0))
        .collect();
    let wsum: f64 = weights.iter().sum();
    let mut cdf = Vec::with_capacity(n);
    let mut acc = 0.0;
    for w in &weights {
        acc += *w / wsum;
        cdf.push(acc);
    }
    let mut rng = SplitMix64::new(seed);
    let mut pick = |r: &mut SplitMix64| -> usize {
        let u = r.next_f64();
        cdf.iter().position(|&c| u <= c).unwrap_or(n - 1)
    };
    let mut sched = Vec::with_capacity(total_pairs);
    for _ in 0..total_pairs {
        let ta = pick(&mut rng);
        let tb = pick(&mut rng);
        let bseed = format!(
            "{},{},{},{}",
            (rng.next() & 0xFFFF) as u16,
            (rng.next() & 0xFFFF) as u16,
            (rng.next() & 0xFFFF) as u16,
            (rng.next() & 0xFFFF) as u16,
        );
        let psa = rng.next();
        let psb = rng.next();
        let sp1 = rng.next();
        let sp2 = rng.next();
        sched.push((ta, tb, bseed, psa, psb, sp1, sp2));
    }
    (catalog, sched)
}

fn compute_shared_preview_triple_and_opp_pol(
    dex: &Dex,
    b: &Battle,
    side: usize,
    own_sets: &[PokemonSet],
    pool: &Arc<MetaPool>,
    iters: u32,
    use_live_cf: bool,
    seed: u64,
) -> ([u8; 3], Option<Vec<f64>>) {
    let mut rng = SplitMix64::new(seed);
    let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(b, dex, side, own_sets.to_vec()).unwrap();
    lp.observe(b, dex, &mut obs).unwrap();
    let mut bel = Belief::new(dex, pool, &obs);
    bel.sync(dex, &obs);
    let pos = lp.position(dex, &mut bel, &obs, &mut rng).unwrap();
    if use_live_cf {
        let mut probe = b.clone();
        let choices = probe.legal_choices(dex, side);
        let decision_seed = rng.next();
        if let Some(mut cfp) = SteppedCfPreview::try_new_with_budget_and_calib(
            pos.model(),
            dex,
            &bel,
            &obs,
            side,
            &choices,
            None,
            0.4,
            iters,
            Some(TrajCalibConfig::default()),
            &mut rng,
        ) {
            for _ in 0..iters {
                cfp.step_one(&mut rng);
            }
            let ch = cfp.best_choice(decision_seed, iters);
            let opp_pol60 = cfp.opp_canonical_policy60(iters);
            let triple = match ch {
                SearchChoice::Team(t) => t,
                _ => [1, 2, 3],
            };
            return (triple, Some(opp_pol60));
        }
    }
    let cfg = RmConfig {
        iterations: iters,
        rule: SelRule::Ucb,
        c: 0.4,
        settlement: LeafSettlementMode::CfValuePuct,
        ..Default::default()
    };
    let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, rng.next());
    bs.step(dex, &bel, &obs, iters);
    let triple = match bs.best() {
        Some(SearchChoice::Team(t)) => t,
        _ => [1, 2, 3],
    };
    (triple, None)
}

fn compute_shared_preview_triple(
    dex: &Dex,
    b: &Battle,
    side: usize,
    own_sets: &[PokemonSet],
    pool: &Arc<MetaPool>,
    iters: u32,
    seed: u64,
) -> [u8; 3] {
    compute_shared_preview_triple_and_opp_pol(dex, b, side, own_sets, pool, iters, false, seed).0
}

/// Effective smoothing at battle `turn` (`>= 1`) under optional turn cutoff `max_turn`
/// and exponential decay `decay_tau` toward uniform (`s -> 1.0`). Returns `None` once
/// the Turn-0 prior should be retired (reverting cleanly to bit-identical uniform `blind`).
#[inline]
fn effective_opp_smoothing(s0: f64, turn: u16, decay_tau: f64, max_turn: u16) -> Option<f64> {
    if max_turn > 0 && turn > max_turn {
        return None;
    }
    let s = if decay_tau > 0.0 && turn > 1 {
        1.0 - (1.0 - s0) * (-f64::from(turn - 1) / decay_tau).exp()
    } else {
        s0
    };
    if s >= 0.995 {
        None
    } else {
        Some(s.clamp(0.0, 1.0))
    }
}

/// Exact Bayes conditioning of a 60-action canonical preview policy on the publicly revealed
/// opponent Turn-1 lead (`lead_slot_1based` in `1..=6`). Zeroes out all triples with
/// `triple[0] != lead_slot_1based` and renormalizes. Returns `None` if `lead_mass < min_mass`
/// (caller falls back to uniform rather than hallucinating a bench on an unexpected lead).
fn condition_opp_pol60_on_lead(
    opp_pol60: &[f64],
    lead_slot_1based: u8,
    min_mass: f64,
) -> Option<Vec<f64>> {
    let acts = preview_actions();
    if opp_pol60.len() != acts.len() || !(1..=6).contains(&lead_slot_1based) {
        return None;
    }
    let mut out = vec![0.0f64; acts.len()];
    let mut lead_mass = 0.0f64;
    for (idx, &t) in acts.iter().enumerate() {
        if t[0] == lead_slot_1based && opp_pol60[idx] > 0.0 {
            out[idx] = opp_pol60[idx];
            lead_mass += opp_pol60[idx];
        }
    }
    if lead_mass < min_mass {
        return None;
    }
    for v in &mut out {
        *v /= lead_mass;
    }
    Some(out)
}

fn eval_opp_pick_prob_uncond_mask(opp_pol60: &[f64], actual_pick: [u8; 3]) -> f64 {
    let acts = preview_actions();
    let lead_bit = 1u8 << (actual_pick[0] - 1);
    let true_mask = (1u8 << (actual_pick[0] - 1))
        | (1u8 << (actual_pick[1] - 1))
        | (1u8 << (actual_pick[2] - 1));
    let mut compat_mass = 0.0;
    let mut true_mass = 0.0;
    for (idx, &t) in acts.iter().enumerate() {
        let p = opp_pol60.get(idx).copied().unwrap_or(0.0);
        let m = (1u8 << (t[0] - 1)) | (1u8 << (t[1] - 1)) | (1u8 << (t[2] - 1));
        if (m & lead_bit) != 0 {
            compat_mass += p;
            if m == true_mask {
                true_mass += p;
            }
        }
    }
    if compat_mass > 1e-12 {
        true_mass / compat_mass
    } else {
        0.1
    }
}

fn eval_opp_pick_prob_given_lead(opp_pol60: &[f64], actual_pick: [u8; 3]) -> f64 {
    let acts = preview_actions();
    let canon = if actual_pick[1] > actual_pick[2] {
        [actual_pick[0], actual_pick[2], actual_pick[1]]
    } else {
        actual_pick
    };
    let mut lead_mass = 0.0;
    let mut true_mass = 0.0;
    for (idx, &t) in acts.iter().enumerate() {
        let p = opp_pol60.get(idx).copied().unwrap_or(0.0);
        if t[0] == canon[0] {
            lead_mass += p;
            if t == canon {
                true_mass += p;
            }
        }
    }
    if lead_mass > 1e-12 {
        true_mass / lead_mass
    } else {
        0.1
    }
}

fn sample_dist(dist: &[(SearchChoice, f64)], rng: &mut SplitMix64) -> Option<SearchChoice> {
    if dist.is_empty() {
        return None;
    }
    if dist.len() == 1 {
        return Some(dist[0].0);
    }
    let u = rng.next_f64();
    let mut acc = 0.0;
    for &(ch, p) in dist {
        acc += p;
        if u <= acc {
            return Some(ch);
        }
    }
    Some(dist.last().unwrap().0)
}

fn r4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn outcome_score_for_side(outcome: Option<Outcome>, side: usize) -> f64 {
    match outcome {
        Some(Outcome::P1Win) => {
            if side == 0 { 1.0 } else { 0.0 }
        }
        Some(Outcome::P2Win) => {
            if side == 1 { 1.0 } else { 0.0 }
        }
        _ => 0.5,
    }
}

fn policy_l1_tv(a: &[(SearchChoice, f64)], b: &[(SearchChoice, f64)]) -> f64 {
    let mut choices: Vec<SearchChoice> = a.iter().map(|x| x.0).collect();
    for &(c, _) in b {
        if !choices.contains(&c) {
            choices.push(c);
        }
    }
    let mut l1 = 0.0;
    for c in choices {
        let pa = a.iter().find(|x| x.0 == c).map(|x| x.1).unwrap_or(0.0);
        let pb = b.iter().find(|x| x.0 == c).map(|x| x.1).unwrap_or(0.0);
        l1 += (pa - pb).abs();
    }
    0.5 * l1
}

struct PlayerRuntime {
    spec: ArmSpec,
    oracle: Option<NashOracle>,
    tree: Option<NashTree>,
    bel: Belief,
    opp_pol60: Option<Vec<f64>>,
    opp_lead_1based: Option<u8>,
    rng: SplitMix64,
    total_ms: f64,
    decisions: u32,
    contested: u32,
    mixed: u32,
    width_sum: f64,
    nodes_sum: u64,
}

impl PlayerRuntime {
    #[allow(clippy::too_many_arguments)]
    fn new(
        spec: ArmSpec,
        dex: &Dex,
        pool: &Arc<MetaPool>,
        opp_sets: &[PokemonSet],
        opp_pick: [u8; 3],
        opp_pol60: Option<Vec<f64>>,
        obs: &Observer,
        seed: u64,
    ) -> Self {
        let is_blind = matches!(spec, ArmSpec::RootDo { blind: true, .. });
        let (opp_smoothing, cond_lead) = match spec {
            ArmSpec::RootDo {
                opp_pick_smoothing,
                condition_on_lead,
                ..
            } => (opp_pick_smoothing, condition_on_lead),
            _ => (None, false),
        };
        let bel = if is_blind {
            let mut bb = Belief::new(dex, pool, obs);
            bb.sync(dex, obs);
            if !cond_lead {
                if let (Some(sm), Some(ref pol)) = (opp_smoothing, &opp_pol60) {
                    bb.condition_canonical_pick_policy(pol, sm, obs);
                }
            }
            bb
        } else {
            let mut ob = Belief::pinned_from_sets(dex, "open", opp_sets, obs).unwrap();
            ob.sync(dex, obs);
            if let Some(op) = one_hot_preview_policy(opp_pick) {
                ob.condition_canonical_pick_policy(&op, 0.0, obs);
            }
            ob
        };
        let oracle = match &spec {
            ArmSpec::Oracle(cfg) => {
                let mut c = cfg.clone();
                c.seed ^= seed;
                Some(NashOracle::new(c))
            }
            _ => None,
        };
        let tree = match &spec {
            ArmSpec::Tree(cfg) => {
                let mut c = cfg.clone();
                c.seed ^= seed;
                Some(NashTree::new(c))
            }
            _ => None,
        };
        Self {
            spec,
            oracle,
            tree,
            bel,
            opp_pol60,
            opp_lead_1based: None,
            rng: SplitMix64::new(seed),
            total_ms: 0.0,
            decisions: 0,
            contested: 0,
            mixed: 0,
            width_sum: 0.0,
            nodes_sum: 0,
        }
    }

    fn choose_with_dist(
        &mut self,
        b: &Battle,
        dex: &Dex,
        side: usize,
        opp_pick: [u8; 3],
        lp: &LocalPlayer,
        obs: &Observer,
        legal: &[SearchChoice],
        opp_contested: bool,
    ) -> (SearchChoice, Vec<(SearchChoice, f64)>) {
        // Record publicly revealed Turn-1 opponent lead slot (1-based `1..=6`) before early return.
        if self.opp_lead_1based.is_none() && b.turn == 1 {
            let opp = 1 - side;
            if let Some(&slot0) = b.sides[opp].party.first() {
                self.opp_lead_1based = Some(slot0 + 1);
            }
        }
        if legal.len() <= 1 {
            return (legal[0], vec![(legal[0], 1.0)]);
        }
        let is_blind = matches!(self.spec, ArmSpec::RootDo { blind: true, .. });
        let (opp_smoothing, cond_lead, decay_tau, max_turn) = match self.spec {
            ArmSpec::RootDo {
                opp_pick_smoothing,
                condition_on_lead,
                decay_tau,
                max_turn,
                ..
            } => (opp_pick_smoothing, condition_on_lead, decay_tau, max_turn),
            _ => (None, false, 0.0, 0),
        };
        self.bel.sync(dex, obs);
        if is_blind {
            if let (Some(sm0), Some(ref pol)) = (opp_smoothing, &self.opp_pol60) {
                if cond_lead {
                    if let Some(sm) = effective_opp_smoothing(sm0, b.turn, decay_tau, max_turn) {
                        if let Some(lead) = self.opp_lead_1based {
                            if let Some(cond_pol) = condition_opp_pol60_on_lead(pol, lead, 0.05) {
                                self.bel.condition_canonical_pick_policy(&cond_pol, sm, obs);
                            } else {
                                self.bel.clear_pick_draws();
                            }
                        }
                    } else {
                        self.bel.clear_pick_draws();
                    }
                } else {
                    self.bel.condition_canonical_pick_policy(pol, sm0, obs);
                }
            }
        } else if let Some(op) = one_hot_preview_policy(opp_pick) {
            self.bel.condition_canonical_pick_policy(&op, 0.0, obs);
        }
        let t0 = Instant::now();
        let (choice, dist, width, nodes) = match &self.spec {
            ArmSpec::Oracle(_) => {
                let oracle = self.oracle.as_mut().unwrap();
                let sol = oracle.solve_battle(b, dex);
                let dist = if sol.policy[side].is_empty() {
                    vec![(legal[0], 1.0)]
                } else {
                    sol.policy[side].clone()
                };
                let ch = sample_dist(&dist, &mut self.rng)
                    .filter(|c| legal.contains(c))
                    .unwrap_or(legal[0]);
                (ch, dist, sol.width(), sol.stats.nodes_solved)
            }
            ArmSpec::Tree(_) => {
                let tree = self.tree.as_mut().unwrap();
                tree.cfg.seed = tree.cfg.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let sol = tree.solve_battle(b, dex);
                let dist = if sol.policy[side].is_empty() {
                    vec![(legal[0], 1.0)]
                } else {
                    sol.policy[side].clone()
                };
                let ch = sample_dist(&dist, &mut self.rng)
                    .filter(|c| legal.contains(c))
                    .unwrap_or(legal[0]);
                (ch, dist, sol.width(), sol.stats.nodes_solved)
            }
            ArmSpec::RootDo { cap, .. } => {
                let pos = lp
                    .position(dex, &mut self.bel, obs, &mut self.rng)
                    .unwrap();
                let cfg = RmConfig {
                    iterations: *cap,
                    rule: SelRule::Ucb,
                    c: 0.4,
                    settlement: LeafSettlementMode::CfValuePuct,
                    ..Default::default()
                };
                let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, self.rng.next());
                let res = bs.run_root_double_oracle(
                    dex,
                    &self.bel,
                    obs,
                    RootDoConfig::for_budget(*cap),
                );
                (res.choice, res.policy, 0.0, u64::from(res.total_iters))
            }
        };
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.total_ms += dt_ms;
        self.decisions += 1;
        if opp_contested {
            self.contested += 1;
            if dist.len() >= 2 && dist.iter().all(|&(_, p)| p < 0.99) {
                self.mixed += 1;
            }
            self.width_sum += width;
            self.nodes_sum += nodes;
        }
        (choice, dist)
    }
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn run_duel(dex: &Dex, args: &[String]) {
    let arm_a_str = flag_val(args, "--arm-a").unwrap_or_else(|| "oracle:2".into());
    let arm_b_str = flag_val(args, "--arm-b").unwrap_or_else(|| "oracle:1".into());
    let arm_a = parse_arm(&arm_a_str);
    let arm_b = parse_arm(&arm_b_str);
    let catalog_path =
        flag_val(args, "--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let pair_start: usize = flag_val(args, "--pair-start").map_or(0, |v| v.parse().unwrap());
    let pairs: usize = flag_val(args, "--pairs").map_or(16, |v| v.parse().unwrap());
    let preview_iters: u32 = flag_val(args, "--preview-iters").map_or(27_000, |v| v.parse().unwrap());
    let live_preview = args.iter().any(|a| a == "--live-preview");
    let pick_source = flag_val(args, "--pick-source").unwrap_or_else(|| "live".into());
    assert!(matches!(pick_source.as_str(), "live" | "ucb27k" | "random"));
    let seed: u64 = flag_val(args, "--seed").map_or(2026120201, |v| v.parse().unwrap());
    let threads: usize = flag_val(args, "--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let max_turns: u16 = flag_val(args, "--max-turns").map_or(250, |v| v.parse().unwrap());
    let out_path = flag_val(args, "--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_pairs = pair_start + pairs;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_pairs, seed);
    let t0 = Instant::now();

    // Precompute shared previews once per pair (including each side's own blind `opp_pol60`).
    let prev_cursor = AtomicUsize::new(0);
    let previews: Vec<([u8; 3], [u8; 3], Option<Vec<f64>>, Option<Vec<f64>>)> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(pairs).max(1) {
            let (cat_r, pool_r, sch_r, cur_r, ps_r) =
                (&catalog, &pool, &scheds, &prev_cursor, &pick_source);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let k = cur_r.fetch_add(1, Ordering::Relaxed);
                    if k >= pairs {
                        break;
                    }
                    let pi = pair_start + k;
                    let (ta, tb, ref bseed, psa, psb, _, _) = sch_r[pi];
                    let mut b = Battle::from_fixture(
                        dex,
                        bseed,
                        &cat_r.teams[ta].sets,
                        &cat_r.teams[tb].sets,
                    )
                    .unwrap();
                    b.set_log_enabled(true);
                    let (mut pa, op_a) = compute_shared_preview_triple_and_opp_pol(
                        dex,
                        &b,
                        0,
                        &cat_r.teams[ta].sets,
                        pool_r,
                        preview_iters,
                        live_preview,
                        psa,
                    );
                    let (mut pb, op_b) = compute_shared_preview_triple_and_opp_pol(
                        dex,
                        &b,
                        1,
                        &cat_r.teams[tb].sets,
                        pool_r,
                        preview_iters,
                        live_preview,
                        psb,
                    );
                    if ps_r == "ucb27k" {
                        pa = compute_shared_preview_triple(
                            dex,
                            &b,
                            0,
                            &cat_r.teams[ta].sets,
                            pool_r,
                            27_000,
                            psa ^ 0x55AA_1234,
                        );
                        pb = compute_shared_preview_triple(
                            dex,
                            &b,
                            1,
                            &cat_r.teams[tb].sets,
                            pool_r,
                            27_000,
                            psb ^ 0x55AA_5678,
                        );
                    } else if ps_r == "random" {
                        let mut pr0 = SplitMix64::new(psa ^ 0xCAFE_1111);
                        let mut pr1 = SplitMix64::new(psb ^ 0xCAFE_2222);
                        let mut b0 = b.clone();
                        let c0 = b0.legal_choices(dex, 0);
                        let c1 = b0.legal_choices(dex, 1);
                        if let Some(SearchChoice::Team(t)) = c0.get(pr0.below(c0.len().max(1))).copied() {
                            pa = t;
                        }
                        if let Some(SearchChoice::Team(t)) = c1.get(pr1.below(c1.len().max(1))).copied() {
                            pb = t;
                        }
                    }
                    loc.push((k, (pa, pb, op_a, op_b)));
                }
                loc
            }));
        }
        let mut out = vec![([1, 2, 3], [1, 2, 3], None, None); pairs];
        for h in hs {
            for (k, v) in h.join().unwrap() {
                out[k] = v;
            }
        }
        out
    });
    let (opp_prob_given_lead_avg, opp_prob_uncond_avg, lead_hit_rate) = {
        let mut s_lead = 0.0;
        let mut s_uncond = 0.0;
        let mut hits = 0usize;
        let mut c = 0usize;
        for (pa, pb, op_a, op_b) in &previews {
            if let Some(p) = op_a {
                s_lead += eval_opp_pick_prob_given_lead(p, *pb);
                s_uncond += eval_opp_pick_prob_uncond_mask(p, *pb);
                if condition_opp_pol60_on_lead(p, pb[0], 0.05).is_some() {
                    hits += 1;
                }
                c += 1;
            }
            if let Some(p) = op_b {
                s_lead += eval_opp_pick_prob_given_lead(p, *pa);
                s_uncond += eval_opp_pick_prob_uncond_mask(p, *pa);
                if condition_opp_pol60_on_lead(p, pa[0], 0.05).is_some() {
                    hits += 1;
                }
                c += 1;
            }
        }
        if c > 0 {
            (s_lead / (c as f64), s_uncond / (c as f64), (hits as f64) / (c as f64))
        } else {
            (0.0, 0.0, 0.0)
        }
    };

    struct GameOut {
        pair_idx: usize,
        a_is_p1: bool,
        a_score: f64,
        turns: u16,
        ms_a: f64,
        ms_b: f64,
        dec_a: u32,
        dec_b: u32,
        cont_a: u32,
        mix_a: u32,
        mix_b: u32,
        width_a: f64,
        nodes_a: u64,
        nodes_b: u64,
    }

    let total_games = pairs * 2;
    let cursor = AtomicUsize::new(0);
    let results: Vec<GameOut> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(total_games).max(1) {
            let (cat_r, pool_r, sch_r, prev_r, cur_r, aa, ab) =
                (&catalog, &pool, &scheds, &previews, &cursor, &arm_a, &arm_b);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let gi = cur_r.fetch_add(1, Ordering::Relaxed);
                    if gi >= total_games {
                        break;
                    }
                    let k = gi / 2;
                    let pi = pair_start + k;
                    let a_is_p1 = gi % 2 == 0;
                    let a_side = if a_is_p1 { 0 } else { 1 };
                    let b_side = 1 - a_side;
                    let (ta, tb, ref bseed, _, _, sp1, sp2) = sch_r[pi];
                    let (pa, pb, ref op_a, ref op_b) = prev_r[k];
                    let picks = [pa, pb];
                    let opp_pols = [op_a.clone(), op_b.clone()];
                    let sets = [&cat_r.teams[ta].sets, &cat_r.teams[tb].sets];

                    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
                    b.set_log_enabled(true);
                    let (mut lp0, mut obs0) =
                        LocalPlayer::new_with_own_sets(&b, dex, 0, sets[0].clone()).unwrap();
                    let (mut lp1, mut obs1) =
                        LocalPlayer::new_with_own_sets(&b, dex, 1, sets[1].clone()).unwrap();
                    lp0.observe(&b, dex, &mut obs0).unwrap();
                    lp1.observe(&b, dex, &mut obs1).unwrap();

                    let mut rt_a = PlayerRuntime::new(
                        aa.clone(),
                        dex,
                        pool_r,
                        sets[b_side],
                        picks[b_side],
                        opp_pols[a_side].clone(),
                        if a_side == 0 { &obs0 } else { &obs1 },
                        if a_side == 0 { sp1 } else { sp2 },
                    );
                    let mut rt_b = PlayerRuntime::new(
                        ab.clone(),
                        dex,
                        pool_r,
                        sets[a_side],
                        picks[a_side],
                        opp_pols[b_side].clone(),
                        if b_side == 0 { &obs0 } else { &obs1 },
                        if b_side == 0 { sp1 } else { sp2 },
                    );

                    b.apply_choices(dex, [Some(SearchChoice::Team(pa)), Some(SearchChoice::Team(pb))])
                        .unwrap();
                    let mut lps = [lp0, lp1];
                    let mut obss = [obs0, obs1];

                    loop {
                        if b.outcome().is_some() || b.turn >= max_turns {
                            break;
                        }
                        let needs = b.needs_choice();
                        if !needs[0] && !needs[1] {
                            break;
                        }
                        for side in 0..2 {
                            lps[side].observe(&b, dex, &mut obss[side]).unwrap();
                        }
                        let leg0 = if needs[0] { b.legal_choices(dex, 0) } else { Vec::new() };
                        let leg1 = if needs[1] { b.legal_choices(dex, 1) } else { Vec::new() };
                        let opp_cont = needs[0] && needs[1] && leg0.len() >= 2 && leg1.len() >= 2;
                        let mut chs = [None, None];
                        if needs[a_side] {
                            let leg = if a_side == 0 { &leg0 } else { &leg1 };
                            let (c, _) = rt_a.choose_with_dist(
                                &b,
                                dex,
                                a_side,
                                picks[b_side],
                                &lps[a_side],
                                &obss[a_side],
                                leg,
                                opp_cont,
                            );
                            chs[a_side] = Some(c);
                        }
                        if needs[b_side] {
                            let leg = if b_side == 0 { &leg0 } else { &leg1 };
                            let (c, _) = rt_b.choose_with_dist(
                                &b,
                                dex,
                                b_side,
                                picks[a_side],
                                &lps[b_side],
                                &obss[b_side],
                                leg,
                                opp_cont,
                            );
                            chs[b_side] = Some(c);
                        }
                        b.apply_choices(dex, chs).unwrap();
                    }

                    let a_score = outcome_score_for_side(b.outcome(), a_side);
                    loc.push(GameOut {
                        pair_idx: pi,
                        a_is_p1,
                        a_score,
                        turns: b.turn,
                        ms_a: rt_a.total_ms,
                        ms_b: rt_b.total_ms,
                        dec_a: rt_a.decisions,
                        dec_b: rt_b.decisions,
                        cont_a: rt_a.contested,
                        mix_a: rt_a.mixed,
                        mix_b: rt_b.mixed,
                        width_a: rt_a.width_sum,
                        nodes_a: rt_a.nodes_sum,
                        nodes_b: rt_b.nodes_sum,
                    });
                }
                loc
            }));
        }
        let mut all = Vec::with_capacity(total_games);
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all.sort_by_key(|g| (g.pair_idx, !g.a_is_p1));
        all
    });

    if let Some(ref p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut w = BufWriter::new(File::create(p).expect("create --out"));
        for g in &results {
            writeln!(
                w,
                "{}",
                json!({
                    "pair_idx": g.pair_idx,
                    "a_is_p1": g.a_is_p1,
                    "a_score": g.a_score,
                    "turns": g.turns,
                    "ms_a": r4(g.ms_a),
                    "ms_b": r4(g.ms_b),
                    "dec_a": g.dec_a,
                    "dec_b": g.dec_b,
                    "mix_a": g.mix_a,
                    "mix_b": g.mix_b,
                })
            )
            .unwrap();
        }
    }

    let n_g = results.len() as f64;
    let a_sum: f64 = results.iter().map(|g| g.a_score).sum();
    let a_wr = a_sum / n_g;
    let mut pair_scores: Vec<f64> = Vec::with_capacity(pairs);
    let (mut pw, mut pt, mut pl) = (0usize, 0usize, 0usize);
    for chunk in results.chunks(2) {
        if chunk.len() == 2 {
            let ps = 0.5 * (chunk[0].a_score + chunk[1].a_score);
            pair_scores.push(ps);
            if ps > 0.5 + 1e-9 {
                pw += 1;
            } else if ps < 0.5 - 1e-9 {
                pl += 1;
            } else {
                pt += 1;
            }
        }
    }
    let pm = pair_scores.iter().sum::<f64>() / (pair_scores.len().max(1) as f64);
    let pvar = if pair_scores.len() > 1 {
        pair_scores.iter().map(|&x| (x - pm).powi(2)).sum::<f64>() / ((pair_scores.len() - 1) as f64)
    } else {
        0.0
    };
    let se = (pvar / (pair_scores.len().max(1) as f64)).sqrt();
    let z = if se > 1e-12 { (pm - 0.5) / se } else { 0.0 };
    let elo = if a_wr > 0.001 && a_wr < 0.999 {
        -400.0 * ((1.0 / a_wr) - 1.0).log10()
    } else if a_wr >= 0.999 {
        999.0
    } else {
        -999.0
    };
    let dec_a_tot: u32 = results.iter().map(|g| g.dec_a).sum();
    let dec_b_tot: u32 = results.iter().map(|g| g.dec_b).sum();
    let cont_a_tot: u32 = results.iter().map(|g| g.cont_a).sum();
    let mix_a_tot: u32 = results.iter().map(|g| g.mix_a).sum();
    let mix_b_tot: u32 = results.iter().map(|g| g.mix_b).sum();
    let ms_a_tot: f64 = results.iter().map(|g| g.ms_a).sum();
    let ms_b_tot: f64 = results.iter().map(|g| g.ms_b).sum();
    let w_a_tot: f64 = results.iter().map(|g| g.width_a).sum();
    let n_a_tot: u64 = results.iter().map(|g| g.nodes_a).sum();
    let avg_turns = results.iter().map(|g| f64::from(g.turns)).sum::<f64>() / n_g;

    println!(
        "{}",
        json!({
            "cmd": "duel",
            "arm_a": arm_a_str,
            "arm_b": arm_b_str,
            "catalog": catalog_path,
            "pairs": pairs,
            "games": results.len(),
            "a_wr": r4(a_wr),
            "elo": r4(elo),
            "se_pp": r4(se * 100.0),
            "z": r4(z),
            "pairs_wlt": [pw, pt, pl],
            "avg_ms_a": r4(ms_a_tot / f64::from(dec_a_tot.max(1))),
            "avg_ms_b": r4(ms_b_tot / f64::from(dec_b_tot.max(1))),
            "mix_rate_a": r4(f64::from(mix_a_tot) / f64::from(cont_a_tot.max(1))),
            "mix_rate_b": r4(f64::from(mix_b_tot) / f64::from(cont_a_tot.max(1))),
            "avg_width_a": r4(w_a_tot / f64::from(cont_a_tot.max(1))),
            "avg_nodes_a": r4(n_a_tot as f64 / f64::from(cont_a_tot.max(1))),
            "avg_turns": r4(avg_turns),
            "opp_bench_prob_given_lead": r4(opp_prob_given_lead_avg),
            "opp_bench_prob_uncond_mask": r4(opp_prob_uncond_avg),
            "lead_hit_rate": r4(lead_hit_rate),
            "wall_s": r4(t0.elapsed().as_secs_f64()),
        })
    );
}

fn run_br_duel(dex: &Dex, args: &[String]) {
    let def_str = flag_val(args, "--def").unwrap_or_else(|| "oracle:2".into());
    let def_spec = parse_arm(&def_str);
    let catalog_path =
        flag_val(args, "--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let pair_start: usize = flag_val(args, "--pair-start").map_or(0, |v| v.parse().unwrap());
    let pairs: usize = flag_val(args, "--pairs").map_or(16, |v| v.parse().unwrap());
    let br_iters: u32 = flag_val(args, "--br-iters").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let preview_iters: u32 = flag_val(args, "--preview-iters").map_or(27_000, |v| v.parse().unwrap());
    let live_preview = args.iter().any(|a| a == "--live-preview");
    let seed: u64 = flag_val(args, "--seed").map_or(2026120209, |v| v.parse().unwrap());
    let threads: usize = flag_val(args, "--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let max_turns: u16 = flag_val(args, "--max-turns").map_or(250, |v| v.parse().unwrap());
    let out_path = flag_val(args, "--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_pairs = pair_start + pairs;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_pairs, seed);
    let t0 = Instant::now();

    let prev_cursor = AtomicUsize::new(0);
    let previews: Vec<([u8; 3], [u8; 3], Option<Vec<f64>>, Option<Vec<f64>>)> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(pairs).max(1) {
            let (cat_r, pool_r, sch_r, cur_r) = (&catalog, &pool, &scheds, &prev_cursor);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let k = cur_r.fetch_add(1, Ordering::Relaxed);
                    if k >= pairs {
                        break;
                    }
                    let pi = pair_start + k;
                    let (ta, tb, ref bseed, psa, psb, _, _) = sch_r[pi];
                    let mut b = Battle::from_fixture(
                        dex,
                        bseed,
                        &cat_r.teams[ta].sets,
                        &cat_r.teams[tb].sets,
                    )
                    .unwrap();
                    b.set_log_enabled(true);
                    let (pa, op_a) = compute_shared_preview_triple_and_opp_pol(
                        dex,
                        &b,
                        0,
                        &cat_r.teams[ta].sets,
                        pool_r,
                        preview_iters,
                        live_preview,
                        psa,
                    );
                    let (pb, op_b) = compute_shared_preview_triple_and_opp_pol(
                        dex,
                        &b,
                        1,
                        &cat_r.teams[tb].sets,
                        pool_r,
                        preview_iters,
                        live_preview,
                        psb,
                    );
                    loc.push((k, (pa, pb, op_a, op_b)));
                }
                loc
            }));
        }
        let mut out = vec![([1, 2, 3], [1, 2, 3], None, None); pairs];
        for h in hs {
            for (k, v) in h.join().unwrap() {
                out[k] = v;
            }
        }
        out
    });
    let (opp_prob_given_lead_avg, opp_prob_uncond_avg, lead_hit_rate) = {
        let mut s_lead = 0.0;
        let mut s_uncond = 0.0;
        let mut hits = 0usize;
        let mut c = 0usize;
        for (pa, pb, op_a, op_b) in &previews {
            if let Some(p) = op_a {
                s_lead += eval_opp_pick_prob_given_lead(p, *pb);
                s_uncond += eval_opp_pick_prob_uncond_mask(p, *pb);
                if condition_opp_pol60_on_lead(p, pb[0], 0.05).is_some() {
                    hits += 1;
                }
                c += 1;
            }
            if let Some(p) = op_b {
                s_lead += eval_opp_pick_prob_given_lead(p, *pa);
                s_uncond += eval_opp_pick_prob_uncond_mask(p, *pa);
                if condition_opp_pol60_on_lead(p, pa[0], 0.05).is_some() {
                    hits += 1;
                }
                c += 1;
            }
        }
        if c > 0 {
            (s_lead / (c as f64), s_uncond / (c as f64), (hits as f64) / (c as f64))
        } else {
            (0.0, 0.0, 0.0)
        }
    };

    struct BrOut {
        pair_idx: usize,
        att_is_p1: bool,
        att_score: f64,
        turns: u16,
        def_ms: f64,
        def_dec: u32,
        contested: u32,
        def_mixed: u32,
        def_width: f64,
    }

    let total_games = pairs * 2;
    let cursor = AtomicUsize::new(0);
    let results: Vec<BrOut> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(total_games).max(1) {
            let (cat_r, pool_r, sch_r, prev_r, cur_r, ds) =
                (&catalog, &pool, &scheds, &previews, &cursor, &def_spec);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let gi = cur_r.fetch_add(1, Ordering::Relaxed);
                    if gi >= total_games {
                        break;
                    }
                    let k = gi / 2;
                    let pi = pair_start + k;
                    let att_is_p1 = gi % 2 == 0;
                    let att_side = if att_is_p1 { 0 } else { 1 };
                    let def_side = 1 - att_side;
                    let (ta, tb, ref bseed, _, _, sp1, sp2) = sch_r[pi];
                    let (pa, pb, ref op_a, ref op_b) = prev_r[k];
                    let picks = [pa, pb];
                    let opp_pols = [op_a.clone(), op_b.clone()];
                    let sets = [&cat_r.teams[ta].sets, &cat_r.teams[tb].sets];

                    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
                    b.set_log_enabled(true);
                    let (mut lp0, mut obs0) =
                        LocalPlayer::new_with_own_sets(&b, dex, 0, sets[0].clone()).unwrap();
                    let (mut lp1, mut obs1) =
                        LocalPlayer::new_with_own_sets(&b, dex, 1, sets[1].clone()).unwrap();
                    lp0.observe(&b, dex, &mut obs0).unwrap();
                    lp1.observe(&b, dex, &mut obs1).unwrap();

                    let mut rt_def = PlayerRuntime::new(
                        ds.clone(),
                        dex,
                        pool_r,
                        sets[att_side],
                        picks[att_side],
                        opp_pols[def_side].clone(),
                        if def_side == 0 { &obs0 } else { &obs1 },
                        if def_side == 0 { sp1 } else { sp2 },
                    );
                    let att_obs0 = if att_side == 0 { &obs0 } else { &obs1 };
                    let mut bel_att =
                        Belief::pinned_from_sets(dex, "open", sets[def_side], att_obs0).unwrap();
                    bel_att.sync(dex, att_obs0);
                    if let Some(op) = one_hot_preview_policy(picks[def_side]) {
                        bel_att.condition_canonical_pick_policy(&op, 0.0, att_obs0);
                    }
                    let mut rng_att = SplitMix64::new(if att_side == 0 { sp1 } else { sp2 });

                    b.apply_choices(dex, [Some(SearchChoice::Team(pa)), Some(SearchChoice::Team(pb))])
                        .unwrap();
                    let mut lps = [lp0, lp1];
                    let mut obss = [obs0, obs1];

                    loop {
                        if b.outcome().is_some() || b.turn >= max_turns {
                            break;
                        }
                        let needs = b.needs_choice();
                        if !needs[0] && !needs[1] {
                            break;
                        }
                        for side in 0..2 {
                            lps[side].observe(&b, dex, &mut obss[side]).unwrap();
                        }
                        bel_att.sync(dex, &obss[att_side]);
                        if let Some(op) = one_hot_preview_policy(picks[def_side]) {
                            bel_att.condition_canonical_pick_policy(&op, 0.0, &obss[att_side]);
                        }
                        let def_legal = if needs[def_side] {
                            b.legal_choices(dex, def_side)
                        } else {
                            Vec::new()
                        };
                        let att_legal = if needs[att_side] {
                            b.legal_choices(dex, att_side)
                        } else {
                            Vec::new()
                        };
                        let opp_cont =
                            needs[def_side] && needs[att_side] && def_legal.len() >= 2 && att_legal.len() >= 2;

                        let (def_choice, def_dist) = if needs[def_side] {
                            let (c, d) = rt_def.choose_with_dist(
                                &b,
                                dex,
                                def_side,
                                picks[att_side],
                                &lps[def_side],
                                &obss[def_side],
                                &def_legal,
                                opp_cont,
                            );
                            (Some(c), d)
                        } else {
                            (None, Vec::new())
                        };

                        let att_choice = if !needs[att_side] {
                            None
                        } else if att_legal.len() <= 1 {
                            Some(att_legal[0])
                        } else if !needs[def_side] || def_dist.is_empty() {
                            // Forced switch for attacker: standard UCB1.
                            let pos_att = lps[att_side]
                                .position(dex, &mut bel_att, &obss[att_side], &mut rng_att)
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: br_iters.min(81_000),
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs = BlindSearch::from_observation(
                                &pos_att,
                                dex,
                                cfg,
                                att_side,
                                rng_att.next(),
                            );
                            bs.step(dex, &bel_att, &obss[att_side], br_iters.min(27_000));
                            Some(bs.best().unwrap_or(att_legal[0]))
                        } else {
                            // Exact-Dist BR attacker (identical algorithm to ceiling_audit br-duel).
                            let pos_att = lps[att_side]
                                .position(dex, &mut bel_att, &obss[att_side], &mut rng_att)
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: br_iters,
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs = BlindSearch::from_observation(
                                &pos_att,
                                dex,
                                cfg,
                                att_side,
                                rng_att.next(),
                            );
                            let (elig, _) = bs.root_policy_evidence();
                            let elig_idxs: Vec<usize> =
                                (0..bs.actions().len()).filter(|&i| elig[i]).collect();
                            if elig_idxs.len() <= 1 {
                                Some(
                                    elig_idxs
                                        .first()
                                        .map(|&i| bs.actions()[i])
                                        .unwrap_or(att_legal[0]),
                                )
                            } else {
                                let k_el = elig_idxs.len();
                                let mut br_n = vec![0u32; k_el];
                                let mut br_w = vec![0.0f64; k_el];
                                let mut br_rng = SplitMix64::new(rng_att.next());
                                const BR_CHECK: u32 = 13_500;
                                let mut prev_lead: Option<(u32, usize)> = None;
                                for it in 1..=br_iters {
                                    let pick_k = if (it as usize) <= k_el {
                                        (it as usize) - 1
                                    } else {
                                        let ln_t = f64::from(it - 1).ln();
                                        let mut best_k = 0usize;
                                        let mut best_u = f64::NEG_INFINITY;
                                        for kk in 0..k_el {
                                            let nk = f64::from(br_n[kk]);
                                            let u = (br_w[kk] / nk) + 0.4 * (ln_t / nk).sqrt();
                                            if u > best_u {
                                                best_u = u;
                                                best_k = kk;
                                            }
                                        }
                                        best_k
                                    };
                                    let my_idx = elig_idxs[pick_k];
                                    let reply = sample_dist(&def_dist, &mut br_rng).unwrap();
                                    let r0 = bs.step_forced_joint(
                                        dex,
                                        &bel_att,
                                        &obss[att_side],
                                        my_idx,
                                        reply,
                                    );
                                    let r_mine = if att_side == 0 { r0 } else { 1.0 - r0 };
                                    br_n[pick_k] += 1;
                                    br_w[pick_k] += r_mine;
                                    if it < br_iters && it % BR_CHECK == 0 {
                                        let lead = (0..k_el).max_by_key(|&kk| br_n[kk]).unwrap();
                                        let vl = br_n[lead];
                                        let ml = br_w[lead] / f64::from(vl.max(1));
                                        let stable = (0..k_el).all(|kk| {
                                            kk == lead
                                                || (br_n[kk] < (vl / 8).max(4)
                                                    && ml - (br_w[kk] / f64::from(br_n[kk].max(1)))
                                                        >= 0.01)
                                        });
                                        if stable {
                                            if prev_lead == Some((it - BR_CHECK, lead)) {
                                                break;
                                            }
                                            prev_lead = Some((it, lead));
                                        } else {
                                            prev_lead = None;
                                        }
                                    }
                                }
                                let best_k = (0..k_el)
                                    .max_by(|&a, &b| {
                                        let ma = br_w[a] / f64::from(br_n[a].max(1));
                                        let mb = br_w[b] / f64::from(br_n[b].max(1));
                                        ma.total_cmp(&mb)
                                    })
                                    .unwrap();
                                Some(bs.actions()[elig_idxs[best_k]])
                            }
                        };

                        let mut chs = [None, None];
                        chs[def_side] = def_choice;
                        chs[att_side] = att_choice;
                        b.apply_choices(dex, chs).unwrap();
                    }

                    let att_score = outcome_score_for_side(b.outcome(), att_side);
                    loc.push(BrOut {
                        pair_idx: pi,
                        att_is_p1,
                        att_score,
                        turns: b.turn,
                        def_ms: rt_def.total_ms,
                        def_dec: rt_def.decisions,
                        contested: rt_def.contested,
                        def_mixed: rt_def.mixed,
                        def_width: rt_def.width_sum,
                    });
                }
                loc
            }));
        }
        let mut all = Vec::with_capacity(total_games);
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all.sort_by_key(|g| (g.pair_idx, !g.att_is_p1));
        all
    });

    if let Some(ref p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut w = BufWriter::new(File::create(p).expect("create --out"));
        for g in &results {
            writeln!(
                w,
                "{}",
                json!({
                    "pair_idx": g.pair_idx,
                    "att_is_p1": g.att_is_p1,
                    "att_score": g.att_score,
                    "turns": g.turns,
                    "def_ms": r4(g.def_ms),
                    "def_mixed": g.def_mixed,
                })
            )
            .unwrap();
        }
    }

    let n_g = results.len() as f64;
    let att_wr = results.iter().map(|g| g.att_score).sum::<f64>() / n_g;
    let mut pair_scores = Vec::with_capacity(pairs);
    for chunk in results.chunks(2) {
        if chunk.len() == 2 {
            pair_scores.push(0.5 * (chunk[0].att_score + chunk[1].att_score));
        }
    }
    let pm = pair_scores.iter().sum::<f64>() / (pair_scores.len().max(1) as f64);
    let pvar = if pair_scores.len() > 1 {
        pair_scores.iter().map(|&x| (x - pm).powi(2)).sum::<f64>() / ((pair_scores.len() - 1) as f64)
    } else {
        0.0
    };
    let se = (pvar / (pair_scores.len().max(1) as f64)).sqrt();
    let z = if se > 1e-12 { (pm - 0.5) / se } else { 0.0 };
    let elo = if att_wr > 0.001 && att_wr < 0.999 {
        -400.0 * ((1.0 / att_wr) - 1.0).log10()
    } else {
        0.0
    };
    let short: Vec<&BrOut> = results.iter().filter(|g| g.turns <= 12).collect();
    let long: Vec<&BrOut> = results.iter().filter(|g| g.turns >= 25).collect();
    let short_wr = if short.is_empty() {
        0.5
    } else {
        short.iter().map(|g| g.att_score).sum::<f64>() / (short.len() as f64)
    };
    let long_wr = if long.is_empty() {
        0.5
    } else {
        long.iter().map(|g| g.att_score).sum::<f64>() / (long.len() as f64)
    };
    let cont_tot: u32 = results.iter().map(|g| g.contested).sum();
    let mix_tot: u32 = results.iter().map(|g| g.def_mixed).sum();
    let dec_tot: u32 = results.iter().map(|g| g.def_dec).sum();
    let ms_tot: f64 = results.iter().map(|g| g.def_ms).sum();
    let w_tot: f64 = results.iter().map(|g| g.def_width).sum();

    println!(
        "{}",
        json!({
            "cmd": "br-duel",
            "def": def_str,
            "catalog": catalog_path,
            "pairs": pairs,
            "games": results.len(),
            "br_iters": br_iters,
            "att_wr": r4(att_wr),
            "att_elo": r4(elo),
            "se_pp": r4(se * 100.0),
            "z": r4(z),
            "short_le12_n": short.len(),
            "short_le12_wr": r4(short_wr),
            "long_ge25_n": long.len(),
            "long_ge25_wr": r4(long_wr),
            "def_mix_rate": r4(f64::from(mix_tot) / f64::from(cont_tot.max(1))),
            "def_avg_ms": r4(ms_tot / f64::from(dec_tot.max(1))),
            "def_avg_width": r4(w_tot / f64::from(cont_tot.max(1))),
            "opp_bench_prob_given_lead": r4(opp_prob_given_lead_avg),
            "wall_s": r4(t0.elapsed().as_secs_f64()),
        })
    );
}

fn run_audit(dex: &Dex, args: &[String]) {
    let catalog_path =
        flag_val(args, "--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let games: usize = flag_val(args, "--games").map_or(8, |v| v.parse().unwrap());
    let max_depth: u8 = flag_val(args, "--max-depth").map_or(3, |v| v.parse().unwrap()).min(4);
    let stride: u16 = flag_val(args, "--stride").map_or(3, |v| v.parse().unwrap()).max(1);
    let seed: u64 = flag_val(args, "--seed").map_or(2026120299, |v| v.parse().unwrap());
    let threads: usize = flag_val(args, "--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let out_path = flag_val(args, "--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, games, seed);
    let t0 = Instant::now();

    // Generate real midgame positions via oracle:1 play, then audit depths 0..=max_depth.
    let cursor = AtomicUsize::new(0);
    struct PosAudit {
        game_idx: usize,
        turn: u16,
        n_alive: u32,
        vals: Vec<f64>,
        widths: Vec<f64>,
        ms: Vec<f64>,
        nodes: Vec<u64>,
        tv_vs_max: Vec<f64>,
    }

    let rows: Vec<PosAudit> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(games).max(1) {
            let (cat_r, pool_r, sch_r, cur_r) = (&catalog, &pool, &scheds, &cursor);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let gi = cur_r.fetch_add(1, Ordering::Relaxed);
                    if gi >= games {
                        break;
                    }
                    let (ta, tb, ref bseed, psa, psb, sp1, sp2) = sch_r[gi];
                    let sets0 = &cat_r.teams[ta].sets;
                    let sets1 = &cat_r.teams[tb].sets;
                    let mut b = Battle::from_fixture(dex, bseed, sets0, sets1).unwrap();
                    b.set_log_enabled(true);
                    let pa = compute_shared_preview_triple(dex, &b, 0, sets0, pool_r, 9_000, psa);
                    let pb = compute_shared_preview_triple(dex, &b, 1, sets1, pool_r, 9_000, psb);
                    b.apply_choices(dex, [Some(SearchChoice::Team(pa)), Some(SearchChoice::Team(pb))])
                        .unwrap();

                    let mut driver = NashOracle::new(NashOracleConfig::preset_for_depth(1));
                    let mut rng = SplitMix64::new(sp1 ^ sp2);
                    let mut sampled: Vec<Battle> = Vec::new();
                    while b.outcome().is_none() && b.turn <= 40 {
                        let needs = b.needs_choice();
                        if !needs[0] && !needs[1] {
                            break;
                        }
                        let l0 = if needs[0] { b.legal_choices(dex, 0) } else { Vec::new() };
                        let l1 = if needs[1] { b.legal_choices(dex, 1) } else { Vec::new() };
                        let n_alive = b.sides[0]
                            .party
                            .iter()
                            .filter(|&&i| !b.sides[0].roster[i as usize].fainted)
                            .count()
                            + b.sides[1]
                                .party
                                .iter()
                                .filter(|&&i| !b.sides[1].roster[i as usize].fainted)
                                .count();
                        if needs[0]
                            && needs[1]
                            && l0.len() >= 2
                            && l1.len() >= 2
                            && n_alive >= 4
                            && b.turn % stride == 1
                        {
                            sampled.push(b.clone());
                        }
                        let sol = driver.solve_battle(&b, dex);
                        let c0 = if needs[0] {
                            sol.sample_choice(0, &mut rng).or_else(|| l0.first().copied())
                        } else {
                            None
                        };
                        let c1 = if needs[1] {
                            sol.sample_choice(1, &mut rng).or_else(|| l1.first().copied())
                        } else {
                            None
                        };
                        b.apply_choices(dex, [c0, c1]).unwrap();
                    }

                    for sb in sampled {
                        let n_alive = (sb.sides[0]
                            .party
                            .iter()
                            .filter(|&&i| !sb.sides[0].roster[i as usize].fainted)
                            .count()
                            + sb.sides[1]
                                .party
                                .iter()
                                .filter(|&&i| !sb.sides[1].roster[i as usize].fainted)
                                .count()) as u32;
                        let mut vals = Vec::new();
                        let mut widths = Vec::new();
                        let mut ms = Vec::new();
                        let mut nodes = Vec::new();
                        let mut pols: Vec<Vec<(SearchChoice, f64)>> = Vec::new();
                        for d in 0..=max_depth {
                            let mut cfg = NashOracleConfig::preset_for_depth(d);
                            cfg.seed ^= sp1;
                            let mut orc = NashOracle::new(cfg);
                            let ts = Instant::now();
                            let sol = orc.solve_battle(&sb, dex);
                            let dt = ts.elapsed().as_secs_f64() * 1000.0;
                            vals.push(sol.v_mid);
                            widths.push(sol.width());
                            ms.push(dt);
                            nodes.push(sol.stats.nodes_solved);
                            pols.push(sol.policy[0].clone());
                        }
                        let ref_pol = pols.last().unwrap();
                        let tv_vs_max: Vec<f64> =
                            pols.iter().map(|p| policy_l1_tv(p, ref_pol)).collect();
                        loc.push(PosAudit {
                            game_idx: gi,
                            turn: sb.turn,
                            n_alive,
                            vals,
                            widths,
                            ms,
                            nodes,
                            tv_vs_max,
                        });
                    }
                }
                loc
            }));
        }
        let mut all = Vec::new();
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all
    });

    if let Some(ref p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut w = BufWriter::new(File::create(p).expect("create --out"));
        for r in &rows {
            writeln!(
                w,
                "{}",
                json!({
                    "game_idx": r.game_idx,
                    "turn": r.turn,
                    "n_alive": r.n_alive,
                    "vals": r.vals.iter().map(|&v| r4(v)).collect::<Vec<_>>(),
                    "widths": r.widths.iter().map(|&v| r4(v)).collect::<Vec<_>>(),
                    "ms": r.ms.iter().map(|&v| r4(v)).collect::<Vec<_>>(),
                    "tv_vs_max": r.tv_vs_max.iter().map(|&v| r4(v)).collect::<Vec<_>>(),
                })
            )
            .unwrap();
        }
    }

    let n = rows.len().max(1) as f64;
    let d_max = max_depth as usize;
    let mut by_depth = Vec::new();
    for d in 0..=d_max {
        let mae = rows.iter().map(|r| (r.vals[d] - r.vals[d_max]).abs()).sum::<f64>() / n;
        let rmse = (rows
            .iter()
            .map(|r| (r.vals[d] - r.vals[d_max]).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        let avg_w = rows.iter().map(|r| r.widths[d]).sum::<f64>() / n;
        let avg_ms = rows.iter().map(|r| r.ms[d]).sum::<f64>() / n;
        let avg_nodes = rows.iter().map(|r| r.nodes[d] as f64).sum::<f64>() / n;
        let avg_tv = rows.iter().map(|r| r.tv_vs_max[d]).sum::<f64>() / n;
        by_depth.push(json!({
            "d": d,
            "mae_vs_dmax": r4(mae),
            "rmse_vs_dmax": r4(rmse),
            "avg_width": r4(avg_w),
            "avg_tv_vs_dmax": r4(avg_tv),
            "avg_ms": r4(avg_ms),
            "avg_nodes": r4(avg_nodes),
        }));
    }

    println!(
        "{}",
        json!({
            "cmd": "audit",
            "positions": rows.len(),
            "max_depth": max_depth,
            "by_depth": by_depth,
            "wall_s": r4(t0.elapsed().as_secs_f64()),
        })
    );
}

fn format_choice_short(b: &Battle, dex: &Dex, side: usize, ch: SearchChoice) -> String {
    match ch {
        SearchChoice::Move(id) => dex.moves.key(id).to_string(),
        SearchChoice::Switch(pos) => {
            let idx = (pos as usize).saturating_sub(1);
            if let Some(&slot) = b.sides[side].party.get(idx) {
                format!("sw:{}", dex.species.key(b.sides[side].roster[slot as usize].species))
            } else {
                format!("sw:{pos}")
            }
        }
        SearchChoice::Pass => "pass".to_string(),
        SearchChoice::Team(t) => format!("team:{}{}{}", t[0], t[1], t[2]),
    }
}

fn eligible_choices(b: &Battle, dex: &Dex, side: usize) -> Vec<SearchChoice> {
    let mut probe = b.clone();
    let all = probe.legal_choices(dex, side);
    if all.len() <= 1 {
        return all;
    }
    let dom = dominated_actions(b, dex, side);
    let elig: Vec<SearchChoice> = all
        .iter()
        .copied()
        .filter(|c| !dom.iter().any(|&(dc, _)| dc == *c))
        .collect();
    if elig.is_empty() { all } else { elig }
}

fn top1_choice(dist: &[(SearchChoice, f64)]) -> Option<SearchChoice> {
    dist.iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|x| x.0)
}

#[allow(clippy::too_many_arguments)]
fn run_open_root_do_on_battle(
    b: &Battle,
    dex: &Dex,
    side: usize,
    opp_sets: &[PokemonSet],
    opp_pick: [u8; 3],
    obs_base: &Observer,
    cap: u32,
    seed: u64,
) -> (Vec<(SearchChoice, f64)>, f64, bool, u32) {
    let mut obs = obs_base.clone();
    obs.observe(b, dex);
    let mut bel = Belief::pinned_from_sets(dex, "open", opp_sets, &obs).unwrap();
    bel.sync(dex, &obs);
    if let Some(op) = one_hot_preview_policy(opp_pick) {
        bel.condition_canonical_pick_policy(&op, 0.0, &obs);
    }
    let cfg = RmConfig {
        iterations: cap,
        rule: SelRule::Ucb,
        c: 0.4,
        settlement: LeafSettlementMode::CfValuePuct,
        ..Default::default()
    };
    let mut bs = BlindSearch::new(b, dex, cfg, side, seed);
    let res = bs.run_root_double_oracle(dex, &bel, &obs, RootDoConfig::for_budget(cap));
    (res.policy, res.eq_val, res.is_mix, res.total_iters)
}

#[allow(clippy::too_many_arguments)]
fn eval_nested_child_side0(
    child_b: &Battle,
    dex: &Dex,
    sets: &[Vec<PokemonSet>; 2],
    picks: [[u8; 3]; 2],
    obs_bases: &[Observer; 2],
    child_cap: u32,
    seed: u64,
    switch_depth: u8,
    cache: &mut FxHashMap<u64, f64>,
) -> f64 {
    if let Some(out) = child_b.outcome() {
        return outcome_score_for_side(Some(out), 0);
    }
    if let Some(v) = turn_limit_outcome_value(child_b) {
        return v;
    }
    let (tbl, cb) = CompactBattle::from_battle(child_b, dex);
    let skey = cb.search_key(&tbl, 16, !cb.quick_claw_observable(&tbl));
    if let Some(&v) = cache.get(&skey) {
        return v;
    }

    let needs = child_b.needs_choice();
    let is_switch = child_b.request_state == RequestState::Switch;
    let val = if is_switch && switch_depth < 2 {
        let mut probe = child_b.clone();
        let l0 = if needs[0] { probe.legal_choices(dex, 0) } else { Vec::new() };
        let l1 = if needs[1] { probe.legal_choices(dex, 1) } else { Vec::new() };
        if needs[0] && !needs[1] && !l0.is_empty() {
            let mut best = f64::NEG_INFINITY;
            for (idx, &c0) in l0.iter().enumerate() {
                let mut nb = child_b.clone();
                nb.reseed(seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                nb.apply_choices(dex, [Some(c0), None]).unwrap();
                let v = eval_nested_child_side0(
                    &nb,
                    dex,
                    sets,
                    picks,
                    obs_bases,
                    child_cap,
                    seed.wrapping_add(17 + idx as u64),
                    switch_depth + 1,
                    cache,
                );
                if v > best {
                    best = v;
                }
            }
            best
        } else if !needs[0] && needs[1] && !l1.is_empty() {
            let mut best = f64::INFINITY;
            for (idx, &c1) in l1.iter().enumerate() {
                let mut nb = child_b.clone();
                nb.reseed(seed ^ (idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                nb.apply_choices(dex, [None, Some(c1)]).unwrap();
                let v = eval_nested_child_side0(
                    &nb,
                    dex,
                    sets,
                    picks,
                    obs_bases,
                    child_cap,
                    seed.wrapping_add(31 + idx as u64),
                    switch_depth + 1,
                    cache,
                );
                if v < best {
                    best = v;
                }
            }
            best
        } else if needs[0] && needs[1] && !l0.is_empty() && !l1.is_empty() {
            let (nr, nc) = (l0.len(), l1.len());
            let mut mat = vec![0.5; nr * nc];
            for (i, &c0) in l0.iter().enumerate() {
                for (j, &c1) in l1.iter().enumerate() {
                    let mut nb = child_b.clone();
                    nb.reseed(seed ^ ((i * 8 + j) as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                    nb.apply_choices(dex, [Some(c0), Some(c1)]).unwrap();
                    mat[i * nc + j] = eval_nested_child_side0(
                        &nb,
                        dex,
                        sets,
                        picks,
                        obs_bases,
                        child_cap,
                        seed.wrapping_add(53 + (i * 8 + j) as u64),
                        switch_depth + 1,
                        cache,
                    );
                }
            }
            if nr == 1 && nc == 1 {
                mat[0]
            } else if nr == 1 {
                mat.iter().copied().fold(f64::INFINITY, f64::min)
            } else if nc == 1 {
                mat.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            } else {
                solve_matrix(&mat, nr, nc).0
            }
        } else {
            0.5
        }
    } else {
        let e0 = eligible_choices(child_b, dex, 0).len();
        let e1 = eligible_choices(child_b, dex, 1).len();
        if e0 >= 2 {
            let (_, v, _, _) = run_open_root_do_on_battle(
                child_b,
                dex,
                0,
                &sets[1],
                picks[1],
                &obs_bases[0],
                child_cap,
                seed,
            );
            v
        } else if e1 >= 2 {
            let (_, v1, _, _) = run_open_root_do_on_battle(
                child_b,
                dex,
                1,
                &sets[0],
                picks[0],
                &obs_bases[1],
                child_cap,
                seed,
            );
            1.0 - v1
        } else {
            let mut obs = obs_bases[0].clone();
            obs.observe(child_b, dex);
            let mut bel = Belief::pinned_from_sets(dex, "open", &sets[1], &obs).unwrap();
            bel.sync(dex, &obs);
            if let Some(op) = one_hot_preview_policy(picks[1]) {
                bel.condition_canonical_pick_policy(&op, 0.0, &obs);
            }
            let cfg = RmConfig {
                iterations: 4_096,
                rule: SelRule::Ucb,
                c: 0.4,
                settlement: LeafSettlementMode::CfValuePuct,
                ..Default::default()
            };
            let mut bs = BlindSearch::new(child_b, dex, cfg, 0, seed);
            bs.step(dex, &bel, &obs, 4_096);
            bs.means().first().copied().unwrap_or(0.5)
        }
    };

    let val = val.clamp(0.0, 1.0);
    cache.insert(skey, val);
    val
}

#[allow(clippy::too_many_arguments)]
fn run_crn_continuation_game(
    base_b: &Battle,
    dex: &Dex,
    sets: &[Vec<PokemonSet>; 2],
    picks: [[u8; 3]; 2],
    obs_bases: &[Observer; 2],
    c0: SearchChoice,
    c1: SearchChoice,
    cont_cap: u32,
    seed: u64,
) -> f64 {
    let mut b = base_b.clone();
    b.reseed(seed);
    b.apply_choices(dex, [Some(c0), Some(c1)]).unwrap();
    let mut rng = SplitMix64::new(seed ^ 0xCAFE_BABE_1234_5678);
    let mut obss = [obs_bases[0].clone(), obs_bases[1].clone()];
    let mut bels = [
        Belief::pinned_from_sets(dex, "open", &sets[1], &obss[0]).unwrap(),
        Belief::pinned_from_sets(dex, "open", &sets[0], &obss[1]).unwrap(),
    ];
    while b.outcome().is_none() && b.turn < 250 {
        let needs = b.needs_choice();
        if !needs[0] && !needs[1] {
            break;
        }
        let mut chs = [None, None];
        for side in 0..2 {
            if !needs[side] {
                continue;
            }
            let legal = b.legal_choices(dex, side);
            if legal.len() <= 1 {
                chs[side] = legal.first().copied();
                continue;
            }
            obss[side].observe(&b, dex);
            bels[side].sync(dex, &obss[side]);
            if let Some(op) = one_hot_preview_policy(picks[1 - side]) {
                bels[side].condition_canonical_pick_policy(&op, 0.0, &obss[side]);
            }
            let cfg = RmConfig {
                iterations: cont_cap,
                rule: SelRule::Ucb,
                c: 0.4,
                settlement: LeafSettlementMode::CfValuePuct,
                ..Default::default()
            };
            let mut bs = BlindSearch::new(&b, dex, cfg, side, rng.next());
            let res = bs.run_root_double_oracle(
                dex,
                &bels[side],
                &obss[side],
                RootDoConfig::for_budget(cont_cap),
            );
            chs[side] = Some(res.choice);
        }
        b.apply_choices(dex, chs).unwrap();
    }
    outcome_score_for_side(b.outcome(), 0)
}

fn run_nested_audit(dex: &Dex, args: &[String]) {
    let catalog_path =
        flag_val(args, "--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let games: usize = flag_val(args, "--games").map_or(16, |v| v.parse().unwrap());
    let pos_start: usize = flag_val(args, "--pos-start").map_or(0, |v| v.parse().unwrap());
    let max_pos: usize = flag_val(args, "--max-pos").map_or(32, |v| v.parse().unwrap());
    let stride: u16 = flag_val(args, "--stride").map_or(4, |v| v.parse().unwrap()).max(1);
    let cur_cap: u32 = flag_val(args, "--cur-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let child_cap: u32 = flag_val(args, "--child-cap").map_or(81_000, |v| v.parse().unwrap());
    let leaf_cap: usize = flag_val(args, "--leaf-cap").map_or(20, |v| v.parse().unwrap());
    let mix_margin: f64 = flag_val(args, "--mix-margin").map_or(0.01, |v| v.parse().unwrap());
    let cf_pairs: usize = flag_val(args, "--cf-pairs").map_or(16, |v| v.parse().unwrap());
    let cont_cap: u32 = flag_val(args, "--cont-cap").map_or(27_000, |v| v.parse().unwrap());
    let seed: u64 = flag_val(args, "--seed").map_or(2026120255, |v| v.parse().unwrap());
    let threads: usize = flag_val(args, "--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let out_path = flag_val(args, "--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, games, seed);
    let t0 = Instant::now();

    // Stage 1: Collect real contested midgame positions from `root-do:81k` open-picks play.
    struct SampledPos {
        game_idx: usize,
        turn: u16,
        n_alive: u32,
        battle: Battle,
        sets: [Vec<PokemonSet>; 2],
        picks: [[u8; 3]; 2],
        obs_bases: [Observer; 2],
        seed: u64,
    }

    let gen_cursor = AtomicUsize::new(0);
    let mut all_positions: Vec<SampledPos> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(games).max(1) {
            let (cat_r, pool_r, sch_r, cur_r) = (&catalog, &pool, &scheds, &gen_cursor);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let gi = cur_r.fetch_add(1, Ordering::Relaxed);
                    if gi >= games {
                        break;
                    }
                    let (ta, tb, ref bseed, psa, psb, sp1, sp2) = sch_r[gi];
                    let sets0 = &cat_r.teams[ta].sets;
                    let sets1 = &cat_r.teams[tb].sets;
                    let mut b = Battle::from_fixture(dex, bseed, sets0, sets1).unwrap();
                    b.set_log_enabled(true);
                    let pa = compute_shared_preview_triple(dex, &b, 0, sets0, pool_r, 27_000, psa);
                    let pb = compute_shared_preview_triple(dex, &b, 1, sets1, pool_r, 27_000, psb);
                    let picks = [pa, pb];

                    let mut obs0 = Observer::new(&b, 0);
                    let mut obs1 = Observer::new(&b, 1);
                    obs0.observe(&b, dex);
                    obs1.observe(&b, dex);

                    b.apply_choices(dex, [Some(SearchChoice::Team(pa)), Some(SearchChoice::Team(pb))])
                        .unwrap();
                    let mut obss = [obs0, obs1];
                    let mut rng = SplitMix64::new(sp1 ^ sp2);

                    while b.outcome().is_none() && b.turn <= 32 {
                        let needs = b.needs_choice();
                        if !needs[0] && !needs[1] {
                            break;
                        }
                        for side in 0..2 {
                            obss[side].observe(&b, dex);
                        }
                        let l0 = if needs[0] { b.legal_choices(dex, 0) } else { Vec::new() };
                        let l1 = if needs[1] { b.legal_choices(dex, 1) } else { Vec::new() };
                        let e0 = if needs[0] { eligible_choices(&b, dex, 0).len() } else { 0 };
                        let e1 = if needs[1] { eligible_choices(&b, dex, 1).len() } else { 0 };
                        let n_alive = (b.sides[0]
                            .party
                            .iter()
                            .filter(|&&i| !b.sides[0].roster[i as usize].fainted)
                            .count()
                            + b.sides[1]
                                .party
                                .iter()
                                .filter(|&&i| !b.sides[1].roster[i as usize].fainted)
                                .count()) as u32;

                        if needs[0]
                            && needs[1]
                            && b.request_state == RequestState::Move
                            && e0 >= 2
                            && e1 >= 2
                            && n_alive >= 4
                            && b.turn % stride == 1
                        {
                            loc.push(SampledPos {
                                game_idx: gi,
                                turn: b.turn,
                                n_alive,
                                battle: b.clone(),
                                sets: [sets0.clone(), sets1.clone()],
                                picks,
                                obs_bases: [obss[0].clone(), obss[1].clone()],
                                seed: rng.next(),
                            });
                        }

                        let mut chs = [None, None];
                        for side in 0..2 {
                            if !needs[side] {
                                continue;
                            }
                            let leg = if side == 0 { &l0 } else { &l1 };
                            if leg.len() <= 1 {
                                chs[side] = leg.first().copied();
                                continue;
                            }
                            let opp_s = if side == 0 { sets1 } else { sets0 };
                            let (pol, _, _, _) = run_open_root_do_on_battle(
                                &b,
                                dex,
                                side,
                                opp_s,
                                picks[1 - side],
                                &obss[side],
                                81_000,
                                rng.next(),
                            );
                            chs[side] = sample_dist(&pol, &mut rng).or_else(|| leg.first().copied());
                        }
                        b.apply_choices(dex, chs).unwrap();
                    }
                }
                loc
            }));
        }
        let mut out = Vec::new();
        for h in hs {
            out.extend(h.join().unwrap());
        }
        out.sort_by_key(|p| (p.game_idx, p.turn));
        out
    });

    let end_idx = (pos_start + max_pos).min(all_positions.len());
    let slice_positions: Vec<SampledPos> = if pos_start < end_idx {
        all_positions.drain(pos_start..end_idx).collect()
    } else {
        Vec::new()
    };

    // Stage 2: On each position, run cur_A (seed A), cur_B (seed B), Nested 2-Turn Nash,
    // and paired CRN continuations whenever TV(cur_A, nested_2t) >= 0.15!
    struct PosEval {
        pos_idx: usize,
        game_idx: usize,
        turn: u16,
        n_alive: u32,
        n0: usize,
        n1: usize,
        val_a: f64,
        val_b: f64,
        val_2t: f64,
        tv_ab: f64,
        tv_a_2t: f64,
        tv_a_2t_raw: f64,
        flip_ab: bool,
        flip_a_2t: bool,
        mix_a: bool,
        mix_b: bool,
        mix_2t: bool,
        ms_cur: f64,
        ms_2t: f64,
        unique_children: usize,
        avg_mass_cov: f64,
        cf_delta: Option<f64>,
        detail: Value,
    }

    let eval_cursor = AtomicUsize::new(0);
    let evals: Vec<PosEval> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(slice_positions.len()).max(1) {
            let (pos_r, cur_r) = (&slice_positions, &eval_cursor);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let idx = cur_r.fetch_add(1, Ordering::Relaxed);
                    if idx >= pos_r.len() {
                        break;
                    }
                    let sp = &pos_r[idx];
                    let b = &sp.battle;

                    let t_a = Instant::now();
                    let (pol_a, val_a, mix_a, _) = run_open_root_do_on_battle(
                        b,
                        dex,
                        0,
                        &sp.sets[1],
                        sp.picks[1],
                        &sp.obs_bases[0],
                        cur_cap,
                        sp.seed ^ 0x1111_2222_3333_4444,
                    );
                    let ms_cur = t_a.elapsed().as_secs_f64() * 1000.0;

                    let (pol_b, val_b, mix_b, _) = run_open_root_do_on_battle(
                        b,
                        dex,
                        0,
                        &sp.sets[1],
                        sp.picks[1],
                        &sp.obs_bases[0],
                        cur_cap,
                        sp.seed ^ 0xAAAA_BBBB_CCCC_DDDD,
                    );

                    // Compute True Unstarved Nested 2-Turn Nash:
                    let t_2t = Instant::now();
                    let a0 = eligible_choices(b, dex, 0);
                    let a1 = eligible_choices(b, dex, 1);
                    let (n0, n1) = (a0.len(), a1.len());

                    let mut child_cache: FxHashMap<u64, f64> = FxHashMap::default();
                    let mut mat = vec![0.5f64; n0 * n1];
                    let mass_sum = (n0 * n1) as f64;

                    for (i, &c0) in a0.iter().enumerate() {
                        for (j, &c1) in a1.iter().enumerate() {
                            let mut cell_val = 0.0f64;
                            for li in 0..leaf_cap {
                                let mut cb_leaf = b.clone();
                                let cseed = sp.seed
                                    ^ ((i * 1000 + j * 100 + li) as u64)
                                        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                cb_leaf.reseed(cseed);
                                cb_leaf.apply_choices(dex, [Some(c0), Some(c1)]).unwrap();
                                let v = eval_nested_child_side0(
                                    &cb_leaf,
                                    dex,
                                    &sp.sets,
                                    sp.picks,
                                    &sp.obs_bases,
                                    child_cap,
                                    cseed ^ 0x7777_8888,
                                    0,
                                    &mut child_cache,
                                );
                                cell_val += v;
                            }
                            mat[i * n1 + j] = cell_val / (leaf_cap.max(1) as f64);
                        }
                    }

                    let sol = solve_matrix_full(&mat, n0, n1);
                    let val_2t = sol.value.clamp(0.0, 1.0);
                    let pol_2t_raw: Vec<(SearchChoice, f64)> = a0
                        .iter()
                        .zip(sol.x.iter())
                        .filter(|&(_, &p)| p >= 1e-3)
                        .map(|(&c, &p)| (c, p))
                        .collect();

                    // Purified policy using the same `mix_margin` gate as `root-do`:
                    let mut best_pure_i = 0usize;
                    let mut best_pure_g = f64::NEG_INFINITY;
                    for i in 0..n0 {
                        let g = (0..n1)
                            .map(|j| mat[i * n1 + j])
                            .fold(f64::INFINITY, f64::min);
                        if g > best_pure_g {
                            best_pure_g = g;
                            best_pure_i = i;
                        }
                    }
                    let (pol_2t, mix_2t) = if val_2t > best_pure_g + mix_margin
                        && pol_2t_raw.len() >= 2
                        && pol_2t_raw.iter().all(|&(_, p)| p < 0.99)
                    {
                        (pol_2t_raw.clone(), true)
                    } else {
                        (vec![(a0[best_pure_i], 1.0)], false)
                    };
                    let pol_opp_2t: Vec<(SearchChoice, f64)> = a1
                        .iter()
                        .zip(sol.y.iter())
                        .filter(|&(_, &p)| p >= 1e-3)
                        .map(|(&c, &p)| (c, p))
                        .collect();
                    let ms_2t = t_2t.elapsed().as_secs_f64() * 1000.0;

                    let tv_ab = policy_l1_tv(&pol_a, &pol_b);
                    let tv_a_2t = policy_l1_tv(&pol_a, &pol_2t);
                    let tv_a_2t_raw = policy_l1_tv(&pol_a, &pol_2t_raw);
                    let flip_ab = top1_choice(&pol_a) != top1_choice(&pol_b);
                    let flip_a_2t = top1_choice(&pol_a) != top1_choice(&pol_2t);

                    // Paired CRN continuation check on genuine disagreements (`tv_a_2t >= 0.15`):
                    let cf_delta = if cf_pairs > 0 && tv_a_2t >= 0.15 {
                        let (opp_pol_cur, _, _, _) = run_open_root_do_on_battle(
                            b,
                            dex,
                            1,
                            &sp.sets[0],
                            sp.picks[0],
                            &sp.obs_bases[1],
                            81_000,
                            sp.seed ^ 0x5555_6666,
                        );
                        let opp_dist = if opp_pol_cur.is_empty() { &pol_opp_2t } else { &opp_pol_cur };
                        let mut crn_rng = SplitMix64::new(sp.seed ^ 0xDEAD_BEEF);
                        let mut diff_sum = 0.0f64;
                        for k in 0..cf_pairs {
                            let c_opp = sample_dist(opp_dist, &mut crn_rng).unwrap_or(a1[0]);
                            let c_2t = sample_dist(&pol_2t, &mut crn_rng).unwrap_or(a0[0]);
                            let c_cur = sample_dist(&pol_a, &mut crn_rng).unwrap_or(a0[0]);
                            if c_2t == c_cur {
                                continue;
                            }
                            let gseed = sp.seed
                                ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                ^ 0xBEEF_0001;
                            let s_2t = run_crn_continuation_game(
                                b,
                                dex,
                                &sp.sets,
                                sp.picks,
                                &sp.obs_bases,
                                c_2t,
                                c_opp,
                                cont_cap,
                                gseed,
                            );
                            let s_cur = run_crn_continuation_game(
                                b,
                                dex,
                                &sp.sets,
                                sp.picks,
                                &sp.obs_bases,
                                c_cur,
                                c_opp,
                                cont_cap,
                                gseed,
                            );
                            diff_sum += s_2t - s_cur;
                        }
                        Some(diff_sum / (cf_pairs as f64))
                    } else {
                        None
                    };

                    let fmt_pol = |dist: &[(SearchChoice, f64)]| -> Vec<Value> {
                        dist.iter()
                            .map(|&(c, p)| json!([format_choice_short(b, dex, 0, c), r4(p)]))
                            .collect()
                    };
                    let act0_name = dex
                        .species
                        .key(b.sides[0].roster[b.sides[0].party[0] as usize].species)
                        .to_string();
                    let act1_name = dex
                        .species
                        .key(b.sides[1].roster[b.sides[1].party[0] as usize].species)
                        .to_string();

                    let detail = json!({
                        "pos_idx": pos_start + idx,
                        "game_idx": sp.game_idx,
                        "turn": sp.turn,
                        "n_alive": sp.n_alive,
                        "matchup": format!("{act0_name} vs {act1_name}"),
                        "shape": format!("{n0}x{n1}"),
                        "val_a": r4(val_a),
                        "val_b": r4(val_b),
                        "val_2t": r4(val_2t),
                        "tv_ab": r4(tv_ab),
                        "tv_a_2t": r4(tv_a_2t),
                        "tv_a_2t_raw": r4(tv_a_2t_raw),
                        "flip_ab": flip_ab,
                        "flip_a_2t": flip_a_2t,
                        "pol_a": fmt_pol(&pol_a),
                        "pol_b": fmt_pol(&pol_b),
                        "pol_2t": fmt_pol(&pol_2t),
                        "pol_2t_raw": fmt_pol(&pol_2t_raw),
                        "unique_children": child_cache.len(),
                        "avg_mass_cov": r4(mass_sum / ((n0 * n1).max(1) as f64)),
                        "ms_cur": r4(ms_cur),
                        "ms_2t": r4(ms_2t),
                        "cf_delta": cf_delta.map(r4),
                    });

                    loc.push(PosEval {
                        pos_idx: pos_start + idx,
                        game_idx: sp.game_idx,
                        turn: sp.turn,
                        n_alive: sp.n_alive,
                        n0,
                        n1,
                        val_a,
                        val_b,
                        val_2t,
                        tv_ab,
                        tv_a_2t,
                        tv_a_2t_raw,
                        flip_ab,
                        flip_a_2t,
                        mix_a,
                        mix_b,
                        mix_2t,
                        ms_cur,
                        ms_2t,
                        unique_children: child_cache.len(),
                        avg_mass_cov: mass_sum / ((n0 * n1).max(1) as f64),
                        cf_delta,
                        detail,
                    });
                }
                loc
            }));
        }
        let mut all = Vec::with_capacity(slice_positions.len());
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all.sort_by_key(|e| e.pos_idx);
        all
    });

    if let Some(ref p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut w = BufWriter::new(File::create(p).expect("create --out"));
        for e in &evals {
            writeln!(w, "{}", e.detail).unwrap();
        }
    }

    let n = evals.len().max(1) as f64;
    let avg_tv_ab = evals.iter().map(|e| e.tv_ab).sum::<f64>() / n;
    let avg_tv_2t = evals.iter().map(|e| e.tv_a_2t).sum::<f64>() / n;
    let avg_tv_2t_raw = evals.iter().map(|e| e.tv_a_2t_raw).sum::<f64>() / n;
    let flip_ab_n = evals.iter().filter(|e| e.flip_ab).count();
    let flip_2t_n = evals.iter().filter(|e| e.flip_a_2t).count();
    let dis15_ab_n = evals.iter().filter(|e| e.tv_ab >= 0.15).count();
    let dis15_2t_n = evals.iter().filter(|e| e.tv_a_2t >= 0.15).count();
    let dis50_ab_n = evals.iter().filter(|e| e.tv_ab >= 0.50).count();
    let dis50_2t_n = evals.iter().filter(|e| e.tv_a_2t >= 0.50).count();
    let val_diff_ab = evals.iter().map(|e| (e.val_a - e.val_b).abs()).sum::<f64>() / n;
    let val_diff_2t = evals.iter().map(|e| (e.val_a - e.val_2t).abs()).sum::<f64>() / n;
    let val_signed_2t = evals.iter().map(|e| e.val_2t - e.val_a).sum::<f64>() / n;
    let mix_a_n = evals.iter().filter(|e| e.mix_a).count();
    let mix_b_n = evals.iter().filter(|e| e.mix_b).count();
    let mix_2t_n = evals.iter().filter(|e| e.mix_2t).count();
    let avg_ms_cur = evals.iter().map(|e| e.ms_cur).sum::<f64>() / n;
    let avg_ms_2t = evals.iter().map(|e| e.ms_2t).sum::<f64>() / n;
    let avg_uc = evals.iter().map(|e| e.unique_children as f64).sum::<f64>() / n;
    let avg_mc = evals.iter().map(|e| e.avg_mass_cov).sum::<f64>() / n;
    let cf_vals: Vec<f64> = evals.iter().filter_map(|e| e.cf_delta).collect();
    let cf_mean = if cf_vals.is_empty() {
        0.0
    } else {
        cf_vals.iter().sum::<f64>() / (cf_vals.len() as f64)
    };
    let cf_pos_n = cf_vals.iter().filter(|&&d| d > 1e-9).count();
    let cf_neg_n = cf_vals.iter().filter(|&&d| d < -1e-9).count();
    let _ = evals.first().map(|e| (e.game_idx, e.turn, e.n_alive, e.n0, e.n1));

    println!(
        "{}",
        json!({
            "cmd": "nested-audit",
            "positions": evals.len(),
            "cur_cap": cur_cap,
            "child_cap": child_cap,
            "leaf_cap": leaf_cap,
            "avg_tv_seed_noise": r4(avg_tv_ab),
            "avg_tv_2turn": r4(avg_tv_2t),
            "avg_tv_2turn_raw": r4(avg_tv_2t_raw),
            "top1_flip_seed_noise": format!("{flip_ab_n}/{}", evals.len()),
            "top1_flip_2turn": format!("{flip_2t_n}/{}", evals.len()),
            "tv_ge15_seed_noise": format!("{dis15_ab_n}/{}", evals.len()),
            "tv_ge15_2turn": format!("{dis15_2t_n}/{}", evals.len()),
            "tv_ge50_seed_noise": format!("{dis50_ab_n}/{}", evals.len()),
            "tv_ge50_2turn": format!("{dis50_2t_n}/{}", evals.len()),
            "val_mae_seed_noise": r4(val_diff_ab),
            "val_mae_2turn": r4(val_diff_2t),
            "val_signed_2t_minus_cur": r4(val_signed_2t),
            "mix_cur_a": mix_a_n,
            "mix_cur_b": mix_b_n,
            "mix_2t": mix_2t_n,
            "avg_unique_children": r4(avg_uc),
            "avg_mass_cov": r4(avg_mc),
            "avg_ms_cur": r4(avg_ms_cur),
            "avg_ms_2t": r4(avg_ms_2t),
            "cost_ratio": r4(avg_ms_2t / avg_ms_cur.max(1e-6)),
            "cf_disagree_n": cf_vals.len(),
            "cf_mean_delta_pp": r4(cf_mean * 100.0),
            "cf_wlt_pos_neg": [cf_pos_n, cf_neg_n],
            "wall_s": r4(t0.elapsed().as_secs_f64()),
        })
    );
}

/// Exact L133 Trigger-Conditioned Maximal-Coupling CRN Counterfactual evaluator
/// (`BOT-STRENGTH-HANDOFF.md` §5):
/// Plays `games` real `root-do-blind:243k` games with live `720k` `SteppedCfPreview`,
/// filters strictly on pre-outcome policy shift `tv >= tv_min` on hidden-bench turns,
/// evaluates only `supp(p_+) U supp(p_-)` via paired CRN `cont_cap` continuations against
/// the exact simultaneous opponent policy, and reports game-cluster-robust SEs and
/// first-order full-game Elo impact.
fn run_l133_cf(dex: &Dex, args: &[String]) {
    let catalog_path =
        flag_val(args, "--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let smoothing: f64 = flag_val(args, "--smoothing").map_or(0.35, |v| v.parse().unwrap());
    let decay_tau: f64 = flag_val(args, "--decay-tau").map_or(0.0, |v| v.parse().unwrap());
    let max_turn: u16 = flag_val(args, "--max-turn").map_or(0, |v| v.parse().unwrap());
    let game_start: usize = flag_val(args, "--game-start").map_or(0, |v| v.parse().unwrap());
    let games: usize = flag_val(args, "--games").map_or(32, |v| v.parse().unwrap());
    let battle_cap: u32 = flag_val(args, "--battle-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let preview_iters: u32 = flag_val(args, "--preview-iters").map_or(720_000, |v| v.parse().unwrap());
    let pick_source = flag_val(args, "--pick-source").unwrap_or_else(|| "live".into());
    assert!(matches!(pick_source.as_str(), "live" | "ucb27k" | "random"));
    let tv_min: f64 = flag_val(args, "--tv-min").map_or(0.02, |v| v.parse().unwrap());
    let cf_k: usize = flag_val(args, "--cf-k").map_or(16, |v| v.parse().unwrap());
    let cont_cap: u32 = flag_val(args, "--cont-cap").map_or(27_000, |v| v.parse().unwrap());
    let seed: u64 = flag_val(args, "--seed").map_or(2026120277, |v| v.parse().unwrap());
    let threads: usize = flag_val(args, "--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let out_path = flag_val(args, "--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_games = game_start + games;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_games, seed);
    let t0 = Instant::now();

    struct GameCfOut {
        game_idx: usize,
        total_decisions: u32,
        hidden_decisions: u32,
        triggers: u32,
        tv_trig_sum: f64,
        tv_skip_sum: f64,
        weighted_delta_sum: f64,
        cond_deltas: Vec<(f64, f64)>, // (tv, delta_cond)
    }

    let cursor = AtomicUsize::new(0);
    let results: Vec<GameCfOut> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(games).max(1) {
            let (cat_r, pool_r, sch_r, cur_r, ps_r) =
                (&catalog, &pool, &scheds, &cursor, &pick_source);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let k = cur_r.fetch_add(1, Ordering::Relaxed);
                    if k >= games {
                        break;
                    }
                    let gi = game_start + k;
                    let (ta, tb, ref bseed, psa, psb, sp1, sp2) = sch_r[gi];
                    let sets = [&cat_r.teams[ta].sets, &cat_r.teams[tb].sets];
                    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
                    b.set_log_enabled(true);

                    let (mut pa, op_a) = compute_shared_preview_triple_and_opp_pol(
                        dex,
                        &b,
                        0,
                        sets[0],
                        pool_r,
                        preview_iters,
                        true,
                        psa,
                    );
                    let (mut pb, op_b) = compute_shared_preview_triple_and_opp_pol(
                        dex,
                        &b,
                        1,
                        sets[1],
                        pool_r,
                        preview_iters,
                        true,
                        psb,
                    );
                    if ps_r == "ucb27k" {
                        pa = compute_shared_preview_triple(dex, &b, 0, sets[0], pool_r, 27_000, psa ^ 0x55AA_1234);
                        pb = compute_shared_preview_triple(dex, &b, 1, sets[1], pool_r, 27_000, psb ^ 0x55AA_5678);
                    } else if ps_r == "random" {
                        let mut pr0 = SplitMix64::new(psa ^ 0xCAFE_1111);
                        let mut pr1 = SplitMix64::new(psb ^ 0xCAFE_2222);
                        let mut b0 = b.clone();
                        let c0 = b0.legal_choices(dex, 0);
                        let c1 = b0.legal_choices(dex, 1);
                        if let Some(SearchChoice::Team(t)) = c0.get(pr0.below(c0.len().max(1))).copied() {
                            pa = t;
                        }
                        if let Some(SearchChoice::Team(t)) = c1.get(pr1.below(c1.len().max(1))).copied() {
                            pb = t;
                        }
                    }

                    let (mut lp0, mut obs0) =
                        LocalPlayer::new_with_own_sets(&b, dex, 0, sets[0].clone()).unwrap();
                    let (mut lp1, mut obs1) =
                        LocalPlayer::new_with_own_sets(&b, dex, 1, sets[1].clone()).unwrap();
                    lp0.observe(&b, dex, &mut obs0).unwrap();
                    lp1.observe(&b, dex, &mut obs1).unwrap();
                    let mut bel0 = Belief::new(dex, pool_r, &obs0);
                    let mut bel1 = Belief::new(dex, pool_r, &obs1);
                    bel0.sync(dex, &obs0);
                    bel1.sync(dex, &obs1);

                    b.apply_choices(dex, [Some(SearchChoice::Team(pa)), Some(SearchChoice::Team(pb))])
                        .unwrap();

                    let opp_leads = [pb[0], pa[0]]; // publicly revealed on Turn 1
                    let cond_pols = [
                        op_a.as_deref()
                            .and_then(|p| condition_opp_pol60_on_lead(p, opp_leads[0], 0.05)),
                        op_b.as_deref()
                            .and_then(|p| condition_opp_pol60_on_lead(p, opp_leads[1], 0.05)),
                    ];

                    let mut lps = [lp0, lp1];
                    let mut obss = [obs0, obs1];
                    let mut bels = [bel0, bel1];
                    let mut rngs = [SplitMix64::new(sp1), SplitMix64::new(sp2)];

                    let mut total_decisions = 0u32;
                    let mut hidden_decisions = 0u32;
                    let mut triggers = 0u32;
                    let mut tv_trig_sum = 0.0f64;
                    let mut tv_skip_sum = 0.0f64;
                    let mut weighted_delta_sum = 0.0f64;
                    let mut cond_deltas = Vec::new();

                    while b.outcome().is_none() && b.turn < 250 {
                        if max_turn > 0 && b.turn > max_turn {
                            break;
                        }
                        let needs = b.needs_choice();
                        if !needs[0] && !needs[1] {
                            break;
                        }
                        for side in 0..2 {
                            lps[side].observe(&b, dex, &mut obss[side]).unwrap();
                            bels[side].sync(dex, &obss[side]);
                        }
                        // Exact early exit once both sides have revealed all 3 opponent mons
                        // (zero further triggers possible).
                        let rev0 = obss[0].mons().iter().filter(|m| m.appeared).count();
                        let rev1 = obss[1].mons().iter().filter(|m| m.appeared).count();
                        if rev0 >= 3 && rev1 >= 3 {
                            break;
                        }
                        let leg0 = if needs[0] { b.legal_choices(dex, 0) } else { Vec::new() };
                        let leg1 = if needs[1] { b.legal_choices(dex, 1) } else { Vec::new() };
                        let legs = [&leg0, &leg1];

                        // Step 1: Compute baseline `blind` policies for both sides.
                        let mut base_pols: [Vec<(SearchChoice, f64)>; 2] = [Vec::new(), Vec::new()];
                        let mut base_choices: [Option<SearchChoice>; 2] = [None, None];
                        let mut dec_seeds = [0u64; 2];

                        for side in 0..2 {
                            if !needs[side] {
                                continue;
                            }
                            if legs[side].len() <= 1 {
                                base_choices[side] = legs[side].first().copied();
                                if let Some(c) = base_choices[side] {
                                    base_pols[side] = vec![(c, 1.0)];
                                }
                                continue;
                            }
                            total_decisions += 1;
                            let dseed = rngs[side].next();
                            dec_seeds[side] = dseed;
                            let mut pos_rng = SplitMix64::new(dseed ^ 0x1111_2222);
                            let pos = lps[side]
                                .position(dex, &mut bels[side], &obss[side], &mut pos_rng)
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: battle_cap,
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, dseed);
                            let res = bs.run_root_double_oracle(
                                dex,
                                &bels[side],
                                &obss[side],
                                RootDoConfig::for_budget(battle_cap),
                            );
                            base_choices[side] = Some(res.choice);
                            base_pols[side] = res.policy;
                        }

                        // Step 2: On each side with hidden opponent bench (`appeared < 3`) and
                        // an active lead-conditioned `opp_pol`, run counterfactual `opp_lead(s)`
                        // with the EXACT same `dseed` and evaluate `supp(p_+) U supp(p_-)` via CRN!
                        for side in 0..2 {
                            if !needs[side] || legs[side].len() <= 1 {
                                continue;
                            }
                            let revealed_opp = obss[side]
                                .mons()
                                .iter()
                                .filter(|m| m.appeared)
                                .count();
                            if revealed_opp >= 3 {
                                continue;
                            }
                            hidden_decisions += 1;
                            let Some(eff_sm) =
                                effective_opp_smoothing(smoothing, b.turn, decay_tau, max_turn)
                            else {
                                continue;
                            };
                            let Some(ref cpol) = cond_pols[side] else {
                                continue;
                            };
                            let dseed = dec_seeds[side];
                            let mut bel_after = Belief::new(dex, pool_r, &obss[side]);
                            bel_after.sync(dex, &obss[side]);
                            bel_after.condition_canonical_pick_policy(cpol, eff_sm, &obss[side]);

                            let mut pos_rng = SplitMix64::new(dseed ^ 0x1111_2222);
                            let pos = lps[side]
                                .position(dex, &mut bel_after, &obss[side], &mut pos_rng)
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: battle_cap,
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, dseed);
                            let res_after = bs.run_root_double_oracle(
                                dex,
                                &bel_after,
                                &obss[side],
                                RootDoConfig::for_budget(battle_cap),
                            );
                            let pol_before = &base_pols[side];
                            let pol_after = &res_after.policy;
                            let tv = policy_l1_tv(pol_after, pol_before);
                            if tv < tv_min {
                                tv_skip_sum += tv;
                                continue;
                            }
                            triggers += 1;
                            tv_trig_sum += tv;

                            // Build exact maximal-coupling residual distributions `p_+` and `p_-`.
                            let mut all_acts: Vec<SearchChoice> = Vec::new();
                            for &(c, _) in pol_after.iter().chain(pol_before.iter()) {
                                if !all_acts.contains(&c) {
                                    all_acts.push(c);
                                }
                            }
                            let mut p_plus: Vec<(SearchChoice, f64)> = Vec::new();
                            let mut p_minus: Vec<(SearchChoice, f64)> = Vec::new();
                            let mut eval_acts: Vec<SearchChoice> = Vec::new();
                            for &c in &all_acts {
                                let pa_c = pol_after.iter().find(|x| x.0 == c).map(|x| x.1).unwrap_or(0.0);
                                let pb_c = pol_before.iter().find(|x| x.0 == c).map(|x| x.1).unwrap_or(0.0);
                                if pa_c > pb_c + 1e-9 {
                                    p_plus.push((c, (pa_c - pb_c) / tv));
                                    eval_acts.push(c);
                                } else if pb_c > pa_c + 1e-9 {
                                    p_minus.push((c, (pb_c - pa_c) / tv));
                                    eval_acts.push(c);
                                }
                            }

                            // Paired CRN continuations across `eval_acts` against exact simultaneous `opp_pol`.
                            let opp = 1 - side;
                            let opp_pol = &base_pols[opp];
                            let mut act_scores = vec![0.0f64; eval_acts.len()];
                            let mut crn_rng = SplitMix64::new(
                                dseed ^ (u64::from(b.turn) << 32) ^ 0xC0FF_EE13_3001,
                            );
                            let obs_pair_base = [Observer::new(&b, 0), Observer::new(&b, 1)];
                            let sets_owned = [sets[0].clone(), sets[1].clone()];
                            let picks = [pa, pb];
                            for ck in 0..cf_k {
                                let opp_act = if needs[opp] {
                                    sample_dist(opp_pol, &mut crn_rng)
                                        .or_else(|| legs[opp].first().copied())
                                } else {
                                    None
                                };
                                let gseed = crn_rng.next()
                                    ^ (ck as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                for (ai, &my_act) in eval_acts.iter().enumerate() {
                                    let mut sim = b.clone();
                                    sim.reseed(gseed);
                                    let mut chs = [None, None];
                                    chs[side] = Some(my_act);
                                    chs[opp] = opp_act;
                                    sim.apply_choices(dex, chs).unwrap();
                                    // Finish game with fast blind `cont_cap` continuation (open-picks
                                    // `run_crn_continuation_game` continuation values are unbiased and
                                    // fast; we run symmetric `cont_cap` on both sides).
                                    let mut cont_rng = SplitMix64::new(gseed ^ 0xCAFE_BABE_1234_5678);
                                    let mut obss_c = [obs_pair_base[0].clone(), obs_pair_base[1].clone()];
                                    obss_c[0].observe(&sim, dex);
                                    obss_c[1].observe(&sim, dex);
                                    let mut bels_c = [
                                        Belief::pinned_from_sets(dex, "open", &sets_owned[1], &obss_c[0]).unwrap(),
                                        Belief::pinned_from_sets(dex, "open", &sets_owned[0], &obss_c[1]).unwrap(),
                                    ];
                                    while sim.outcome().is_none() && sim.turn < 250 {
                                        let ns = sim.needs_choice();
                                        if !ns[0] && !ns[1] {
                                            break;
                                        }
                                        let mut cs = [None, None];
                                        for s2 in 0..2 {
                                            if !ns[s2] {
                                                continue;
                                            }
                                            let lg = sim.legal_choices(dex, s2);
                                            if lg.len() <= 1 {
                                                cs[s2] = lg.first().copied();
                                                continue;
                                            }
                                            obss_c[s2].observe(&sim, dex);
                                            bels_c[s2].sync(dex, &obss_c[s2]);
                                            if let Some(op) = one_hot_preview_policy(picks[1 - s2]) {
                                                bels_c[s2].condition_canonical_pick_policy(&op, 0.0, &obss_c[s2]);
                                            }
                                            let ccfg = RmConfig {
                                                iterations: cont_cap,
                                                rule: SelRule::Ucb,
                                                c: 0.4,
                                                settlement: LeafSettlementMode::CfValuePuct,
                                                ..Default::default()
                                            };
                                            let mut cbs = BlindSearch::new(&sim, dex, ccfg, s2, cont_rng.next());
                                            cbs.step(dex, &bels_c[s2], &obss_c[s2], cont_cap);
                                            cs[s2] = Some(cbs.best().unwrap_or(lg[0]));
                                        }
                                        sim.apply_choices(dex, cs).unwrap();
                                    }
                                    act_scores[ai] += outcome_score_for_side(sim.outcome(), side);
                                }
                            }
                            for sc in &mut act_scores {
                                *sc /= cf_k.max(1) as f64;
                            }
                            let ev_plus: f64 = p_plus
                                .iter()
                                .map(|&(c, w)| {
                                    let idx = eval_acts.iter().position(|&x| x == c).unwrap();
                                    w * act_scores[idx]
                                })
                                .sum();
                            let ev_minus: f64 = p_minus
                                .iter()
                                .map(|&(c, w)| {
                                    let idx = eval_acts.iter().position(|&x| x == c).unwrap();
                                    w * act_scores[idx]
                                })
                                .sum();
                            let delta_cond = ev_plus - ev_minus;
                            weighted_delta_sum += tv * delta_cond;
                            cond_deltas.push((tv, delta_cond));
                        }

                        b.apply_choices(dex, base_choices).unwrap();
                    }

                    loc.push(GameCfOut {
                        game_idx: gi,
                        total_decisions,
                        hidden_decisions,
                        triggers,
                        tv_trig_sum,
                        tv_skip_sum,
                        weighted_delta_sum,
                        cond_deltas,
                    });
                }
                loc
            }));
        }
        let mut all = Vec::with_capacity(games);
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all.sort_by_key(|g| g.game_idx);
        all
    });

    if let Some(ref p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut w = BufWriter::new(File::create(p).expect("create --out"));
        for g in &results {
            writeln!(
                w,
                "{}",
                json!({
                    "game_idx": g.game_idx,
                    "total_decisions": g.total_decisions,
                    "hidden_decisions": g.hidden_decisions,
                    "triggers": g.triggers,
                    "tv_trig_sum": r4(g.tv_trig_sum),
                    "tv_skip_sum": r4(g.tv_skip_sum),
                    "weighted_delta_sum": r4(g.weighted_delta_sum),
                })
            )
            .unwrap();
        }
    }

    let n_g = results.len().max(1) as f64;
    let tot_dec: u32 = results.iter().map(|g| g.total_decisions).sum();
    let hid_dec: u32 = results.iter().map(|g| g.hidden_decisions).sum();
    let trigs: u32 = results.iter().map(|g| g.triggers).sum();
    let tv_trig: f64 = results.iter().map(|g| g.tv_trig_sum).sum();
    let tv_skip: f64 = results.iter().map(|g| g.tv_skip_sum).sum();
    // First-order full-game win-rate impact per player-game = sum(tv * delta_cond) / (2 * N).
    let per_game_wr: Vec<f64> = results.iter().map(|g| 0.5 * g.weighted_delta_sum).collect();
    let full_wr_delta = per_game_wr.iter().sum::<f64>() / n_g;
    let var_g = if per_game_wr.len() > 1 {
        per_game_wr
            .iter()
            .map(|&x| (x - full_wr_delta).powi(2))
            .sum::<f64>()
            / ((per_game_wr.len() - 1) as f64)
    } else {
        0.0
    };
    let full_se = (var_g / n_g).sqrt();
    let z = if full_se > 1e-12 { full_wr_delta / full_se } else { 0.0 };
    // First-order Elo scale near 50%: dElo/dWR = 400 / (0.25 * ln(10)) = 694.87 Elo per 1.0 WR.
    let elo_scale = 400.0 / (0.25 * 10.0f64.ln());
    let delta_cond_tv_weighted = if tv_trig > 1e-12 {
        results.iter().map(|g| g.weighted_delta_sum).sum::<f64>() / tv_trig
    } else {
        0.0
    };
    let skip_bound_elo = (0.5 * tv_skip / n_g) * elo_scale;

    println!(
        "{}",
        json!({
            "cmd": "l133-cf",
            "catalog": catalog_path,
            "smoothing": smoothing,
            "pick_source": pick_source,
            "games": results.len(),
            "total_decisions": tot_dec,
            "hidden_decisions": hid_dec,
            "triggers": trigs,
            "trig_rate_all": r4(f64::from(trigs) / f64::from(tot_dec.max(1))),
            "trig_rate_hidden": r4(f64::from(trigs) / f64::from(hid_dec.max(1))),
            "delta_cond_tv_pp": r4(delta_cond_tv_weighted * 100.0),
            "full_wr_delta_pp": r4(full_wr_delta * 100.0),
            "full_se_pp": r4(full_se * 100.0),
            "full_elo": r4(full_wr_delta * elo_scale),
            "full_elo_se": r4(full_se * elo_scale),
            "z": r4(z),
            "skip_tv_bound_elo": r4(skip_bound_elo),
            "wall_s": r4(t0.elapsed().as_secs_f64()),
        })
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dex = load_dex();
    match args.first().map(|s| s.as_str()) {
        Some("duel") => run_duel(&dex, &args[1..]),
        Some("br-duel") => run_br_duel(&dex, &args[1..]),
        Some("audit") => run_audit(&dex, &args[1..]),
        Some("nested-audit") => run_nested_audit(&dex, &args[1..]),
        Some("l133-cf") => run_l133_cf(&dex, &args[1..]),
        other => {
            panic!("unknown subcommand {other:?} (expected duel | br-duel | audit | nested-audit | l133-cf)");
        }
    }
}
