//! `policy-v4` Theoretical Ceiling Audit (`ceiling_audit`):
//!
//! Quantifies distance to the Bayes-Nash theoretical ceiling across 4 independent axes:
//!   1. `duel`: Search-budget scaling (`9k/27k/81k/fixed-243k/fixed-729k` vs `adaptive-243k`),
//!      independent evaluator (`8r BlindSpotLeaf`), and information/belief upper bounds
//!      (`Open-KnownSets`, `Open-ClairvoyantPicks`, `Blind-OffPool` vs production `policy-v4`).
//!   2. `endgame-audit`: Model-independent certified exact minimax/Nash regret (`BoundSolver`)
//!      on real `<= 2v2` (`1v1`, `2v1`, `2v2`) states reached in `policy-v4` (`adaptive 243k`) play.
//!   3. `br-duel`: In-battle unilateral exploitability against production `policy-v4` via
//!      fresh-RNG Live Policy-Oracle Best Response (`blind` zero-cheating & `clairvoyant`).
//!
//! Strict M2M output: single compact JSON summary line on stdout; per-game / per-state JSONL
//! written to `--out`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use conformance::fixture::repo_root;
use conformance::load_dex;
use nc2000_bot::accounting::LeafSettlementMode;
use nc2000_bot::adaptive_budget::BATTLE_CAP;
use nc2000_bot::belief::Belief;
use nc2000_bot::blind::{BlindSearch, OpenAgent, RootDoConfig};
use nc2000_bot::bounds::{BoundConfig, BoundSolver};
use nc2000_bot::observe::Observer;
use nc2000_bot::player_state::LocalPlayer;
use nc2000_bot::preview::{action_index, load_meta_pool, preview_actions, MetaPool};
use nc2000_bot::preview_search::{SteppedCfPreview, TrajCalibConfig};
use nc2000_bot::root_policy::MIN_MIX_MARGIN;
use nc2000_bot::runner::{play_game, GameResult};
use nc2000_bot::smmcts::{RmConfig, SelRule};
use nc2000_bot::{Agent, BlindAgent, SplitMix64};
use nc2000_engine::battle::{Outcome, PokemonSet, SearchChoice};
use nc2000_engine::dex::Dex;
use nc2000_engine::state::Battle;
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

fn public_shell(sets: &[PokemonSet]) -> Vec<(String, u8)> {
    let mut v: Vec<(String, u8)> = sets
        .iter()
        .map(|s| (s.species.to_ascii_lowercase(), s.level))
        .collect();
    v.sort_unstable();
    v
}

fn strip_opp_shell_pool(pool: &MetaPool, opp_sets: &[PokemonSet]) -> Arc<MetaPool> {
    let sh = public_shell(opp_sets);
    let filtered = pool
        .teams
        .iter()
        .filter(|t| public_shell(&t.sets) != sh)
        .cloned()
        .collect();
    Arc::new(MetaPool { teams: filtered })
}

fn step_adaptive_v4(
    search: &mut BlindSearch,
    dex: &Dex,
    belief: &Belief,
    obs: &Observer,
    cap: u32,
) -> u32 {
    const INTERVAL: u32 = 13_500;
    const MIN_GAP: f64 = 0.01;
    let (elig0, _) = search.root_policy_evidence();
    if elig0.iter().filter(|&&ok| ok).count() <= 1 {
        return 0;
    }
    let mut done = 0u32;
    let mut prev: Option<(u32, SearchChoice)> = None;
    while done < cap {
        let next = cap.min(done + INTERVAL - (done % INTERVAL));
        done = search.step(dex, belief, obs, next - done);
        if done < cap && done % INTERVAL == 0 {
            let (elig, _) = search.root_policy_evidence();
            let visits = search.visits();
            let eq = search.bayesian_equilibrium();
            let means = eq
                .as_ref()
                .map(|e| e.action_values.clone())
                .unwrap_or_else(|| search.means());
            let cand = (0..visits.len())
                .filter(|&i| elig[i])
                .max_by_key(|&i| visits[i])
                .and_then(|leader| {
                    let vl = visits[leader];
                    let cutoff = (vl / 8).max(4).min(vl);
                    for i in 0..visits.len() {
                        if i != leader
                            && elig[i]
                            && (visits[i] == 0
                                || visits[i] >= cutoff
                                || means[leader] - means[i] < MIN_GAP)
                        {
                            return None;
                        }
                    }
                    if let Some(eq) = eq.as_ref() {
                        let normal_regime = search.endgame_analysis().is_none_or(|info| {
                            matches!(info.regime, nc2000_bot::endgame_root::EndgameRegime::Normal)
                        });
                        if normal_regime
                            && leader < eq.pure_guarantees.len()
                            && eq.override_value > eq.pure_guarantees[leader] + MIN_MIX_MARGIN
                            && eq.policy[leader] < 0.99
                        {
                            return None;
                        }
                    }
                    let ch = search.actions()[leader];
                    (search.best() == Some(ch)).then_some(ch)
                });
            if cand.is_some() && prev == Some((done - INTERVAL, cand.unwrap())) {
                break;
            }
            prev = cand.map(|c| (done, c));
        }
    }
    done
}

/// Extract exact live execution probability distribution of a finished `BlindSearch`
/// (matching `BlindSearch::best()`'s `bayesian_equilibrium` override threshold,
/// or optional diagnostic `mix005` mode using `eq_val > pure_g + 0.005`).
fn extract_search_policy_mode(bs: &BlindSearch, mix005: bool) -> (Vec<(SearchChoice, f64)>, bool) {
    let acts = bs.actions();
    if acts.is_empty() {
        return (Vec::new(), false);
    }
    let best = bs.best().unwrap_or(acts[0]);
    let (elig, _) = bs.root_policy_evidence();
    let visits = bs.visits();
    let base_idx = (0..acts.len())
        .filter(|&i| elig[i])
        .max_by_key(|&i| visits[i])
        .unwrap_or(0);
    let normal_regime = bs.endgame_analysis().is_none_or(|info| {
        matches!(info.regime, nc2000_bot::endgame_root::EndgameRegime::Normal)
    });
    if normal_regime && bs.visits().iter().sum::<u32>() >= 64 {
        if let Some(eq) = bs.bayesian_equilibrium() {
            let trigger = if mix005 {
                base_idx < eq.pure_guarantees.len()
                    && eq.equilibrium_value > eq.pure_guarantees[base_idx] + 0.005
            } else {
                base_idx < eq.pure_guarantees.len()
                    && eq.override_value > eq.pure_guarantees[base_idx] + MIN_MIX_MARGIN
            };
            if trigger {
                let mut dist: Vec<(SearchChoice, f64)> = acts
                    .iter()
                    .copied()
                    .zip(eq.policy.iter().copied())
                    .filter(|&(_, p)| p > 1e-6)
                    .collect();
                let s: f64 = dist.iter().map(|x| x.1).sum();
                if s > 1e-12 && dist.len() > 1 {
                    for x in &mut dist {
                        x.1 /= s;
                    }
                    return (dist, true);
                }
            }
        }
    }
    (vec![(best, 1.0)], false)
}

fn extract_search_policy(bs: &BlindSearch) -> (Vec<(SearchChoice, f64)>, bool) {
    extract_search_policy_mode(bs, false)
}

fn sample_dist(dist: &[(SearchChoice, f64)], rng: &mut SplitMix64) -> Option<SearchChoice> {
    if dist.is_empty() {
        return None;
    }
    let mut r = rng.next_f64();
    for &(ch, p) in dist {
        r -= p;
        if r <= 0.0 {
            return Some(ch);
        }
    }
    Some(dist.last().unwrap().0)
}

fn bootstrap_ci(vals: &[f64], seed: u64) -> (f64, f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.5, 0.0, 1.0);
    }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
    const B: usize = 2000;
    let mut boot = Vec::with_capacity(B);
    for _ in 0..B {
        let mut s = 0.0;
        for _ in 0..n {
            s += vals[rng.below(n)];
        }
        boot.push(s / (n as f64));
    }
    boot.sort_by(|a, b| a.total_cmp(b));
    (mean, boot[B * 25 / 1000], boot[B * 975 / 1000])
}

fn percentile_ms(ns: &[u64], pct: usize) -> f64 {
    if ns.is_empty() {
        return 0.0;
    }
    let mut v = ns.to_vec();
    v.sort_unstable();
    let idx = ((v.len() - 1) * pct) / 100;
    (v[idx] as f64) / 1e6
}

fn elo_diff(score: f64) -> f64 {
    let p = score.clamp(1e-4, 1.0 - 1e-4);
    -400.0 * ((1.0 / p) - 1.0).log10()
}

fn r4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

struct TimedWrap {
    inner: Box<dyn Agent>,
    own_preview: Option<[u8; 3]>,
    preview_ns: u64,
    battle_ns: Vec<u64>,
}

impl TimedWrap {
    fn new(inner: Box<dyn Agent>, own_preview: Option<[u8; 3]>) -> Self {
        Self {
            inner,
            own_preview,
            preview_ns: 0,
            battle_ns: Vec::new(),
        }
    }
}

impl Agent for TimedWrap {
    fn name(&self) -> String {
        self.inner.name()
    }
    fn requires_player_log(&self) -> bool {
        self.inner.requires_player_log()
    }
    fn choose(
        &mut self,
        battle: &Battle,
        dex: &Dex,
        side: usize,
        choices: &[SearchChoice],
    ) -> SearchChoice {
        let is_preview = choices.first().is_some_and(|c| matches!(c, SearchChoice::Team(_)));
        let t0 = Instant::now();
        let ch = self.inner.choose(battle, dex, side, choices);
        let ns = t0.elapsed().as_nanos() as u64;
        if is_preview {
            self.preview_ns = ns;
            if let Some(triple) = self.own_preview {
                let target = SearchChoice::Team(triple);
                if choices.contains(&target) {
                    return target;
                }
            }
            return ch;
        }
        if choices.len() > 1 {
            self.battle_ns.push(ns);
        }
        ch
    }
}

fn scaled_root_do_config(cap: u32, margin: f64) -> RootDoConfig {
    let scale = f64::from(cap.max(9_000)) / 243_000.0;
    let q = |base: f64| ((base * scale).round() as u32).max(512);
    RootDoConfig {
        phase1a: q(40_500.0),
        oracle_iters: q(13_500.0),
        phase2: q(27_000.0),
        polish_unit: q(9_000.0),
        total_cap: cap,
        pure_gate_margin: margin,
        pure_gate_z: 1.28,
        expand_margin: margin,
        expand_z: 1.28,
        mix_margin: margin,
    }
}

struct RootDoBattleAgent {
    pool: Arc<MetaPool>,
    own_sets: Vec<PokemonSet>,
    label: String,
    do_cfg: RootDoConfig,
    own_preview: Option<[u8; 3]>,
    live_preview: Option<(u32, TrajCalibConfig)>,
    lp: Option<LocalPlayer>,
    obs: Option<Observer>,
    bel: Option<Belief>,
    rng: SplitMix64,
}

impl RootDoBattleAgent {
    fn new(
        pool: Arc<MetaPool>,
        own_sets: Vec<PokemonSet>,
        label: String,
        do_cfg: RootDoConfig,
        own_preview: Option<[u8; 3]>,
        live_preview: Option<(u32, TrajCalibConfig)>,
        seed: u64,
    ) -> Self {
        Self {
            pool,
            own_sets,
            label,
            do_cfg,
            own_preview,
            live_preview,
            lp: None,
            obs: None,
            bel: None,
            rng: SplitMix64::new(seed),
        }
    }
}

impl Agent for RootDoBattleAgent {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn requires_player_log(&self) -> bool {
        true
    }
    fn choose(
        &mut self,
        battle: &Battle,
        dex: &Dex,
        side: usize,
        choices: &[SearchChoice],
    ) -> SearchChoice {
        let is_preview = choices
            .first()
            .is_some_and(|c| matches!(c, SearchChoice::Team(_)));
        if is_preview && self.live_preview.is_none() {
            if let Some(t) = self.own_preview {
                let target = SearchChoice::Team(t);
                if choices.contains(&target) {
                    return target;
                }
            }
            return choices[0];
        }
        if choices.len() <= 1 {
            return choices[0];
        }
        if self.lp.is_none() {
            let (mut lp, mut obs) =
                LocalPlayer::new_with_own_sets(battle, dex, side, self.own_sets.clone()).unwrap();
            lp.observe(battle, dex, &mut obs).unwrap();
            let mut bel = Belief::new(dex, &self.pool, &obs);
            bel.sync(dex, &obs);
            self.lp = Some(lp);
            self.obs = Some(obs);
            self.bel = Some(bel);
        }
        let lp = self.lp.as_mut().unwrap();
        let obs = self.obs.as_mut().unwrap();
        let bel = self.bel.as_mut().unwrap();
        lp.observe(battle, dex, obs).unwrap();
        bel.sync(dex, obs);
        let pos = lp.position(dex, bel, obs, &mut self.rng).unwrap();
        if is_preview {
            let (prev_iters, ref calib_cfg) = self.live_preview.as_ref().unwrap();
            let decision_seed = self.rng.next();
            let mut prng = SplitMix64::new(decision_seed);
            if let Some(mut cfp) = SteppedCfPreview::try_new_with_budget_and_calib(
                pos.model(),
                dex,
                bel,
                obs,
                side,
                choices,
                None,
                0.4,
                *prev_iters,
                Some(calib_cfg.clone()),
                &mut prng,
            ) {
                for _ in 0..*prev_iters {
                    cfp.step_one(&mut prng);
                }
                let ch = cfp.best_choice(decision_seed, *prev_iters);
                return if choices.contains(&ch) { ch } else { choices[0] };
            }
            let cfg = RmConfig {
                iterations: *prev_iters,
                rule: SelRule::Ucb,
                c: 0.4,
                settlement: LeafSettlementMode::CfValuePuct,
                ..Default::default()
            };
            let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, decision_seed);
            bs.step(dex, bel, obs, *prev_iters);
            let ch = bs.best().unwrap_or(choices[0]);
            return if choices.contains(&ch) { ch } else { choices[0] };
        }
        let cfg = RmConfig {
            iterations: self.do_cfg.total_cap,
            rule: SelRule::Ucb,
            c: 0.4,
            settlement: LeafSettlementMode::CfValuePuct,
            ..Default::default()
        };
        let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, self.rng.next());
        let res = bs.run_root_double_oracle(dex, bel, obs, self.do_cfg.clone());
        if choices.contains(&res.choice) {
            res.choice
        } else {
            choices[0]
        }
    }
}

fn build_arm(
    spec: &str,
    pool: &Arc<MetaPool>,
    own_sets: &[PokemonSet],
    opp_sets: &[PokemonSet],
    own_triple: Option<[u8; 3]>,
    opp_triple: Option<[u8; 3]>,
    live_preview_iters: u32,
    seed: u64,
) -> Box<dyn Agent> {
    let pol_own = own_triple.and_then(one_hot_preview_policy);
    if let Some(rest) = spec.strip_prefix("prev-scale:") {
        // Format: prev-scale:<prev_iters>[:t<traj_turn_iters>][@<battle_cap>]
        let (prev_part, battle_cap) = match rest.split_once('@') {
            Some((p, b)) => (p, b.parse::<u32>().expect("bad battle cap")),
            None => (rest, BATTLE_CAP),
        };
        let mut parts = prev_part.split(':');
        let prev_iters: u32 = parts.next().unwrap().parse().expect("bad preview iters");
        let mut calib = TrajCalibConfig::default();
        for tok in parts {
            if let Some(t_str) = tok.strip_prefix('t') {
                let ti: u32 = t_str.parse().expect("bad traj turn iters");
                calib.turn1_iters = ti;
                calib.iters_per_turn = ti;
            } else {
                panic!("unknown prev-scale token: {tok}");
            }
        }
        Box::new(RootDoBattleAgent::new(
            pool.clone(),
            own_sets.to_vec(),
            spec.to_string(),
            RootDoConfig::for_budget(battle_cap),
            None,
            Some((prev_iters, calib)),
            seed,
        ))
    } else if let Some(rest) = spec.strip_prefix("root-do-scale:") {
        let mut parts = rest.split(':');
        let cap: u32 = parts.next().unwrap().parse().expect("bad root-do-scale cap");
        let margin: f64 = match parts.next() {
            Some(m_str) => {
                let ms: u32 = m_str
                    .strip_prefix('m')
                    .expect("expected m<millis>")
                    .parse()
                    .expect("bad margin millis");
                f64::from(ms) / 1000.0
            }
            None => 0.01,
        };
        Box::new(RootDoBattleAgent::new(
            pool.clone(),
            own_sets.to_vec(),
            spec.to_string(),
            scaled_root_do_config(cap, margin),
            own_triple,
            None,
            seed,
        ))
    } else if let Some(rest) = spec.strip_prefix("root-do:") {
        let cap: u32 = rest.parse().expect("bad root-do cap");
        Box::new(RootDoBattleAgent::new(
            pool.clone(),
            own_sets.to_vec(),
            spec.to_string(),
            RootDoConfig::for_budget(cap),
            own_triple,
            None,
            seed,
        ))
    } else if let Some(rest) = spec.strip_prefix("v4:") {
        let (iters, adaptive) = if rest == "adaptive" {
            (BATTLE_CAP, true)
        } else {
            (rest.parse::<u32>().expect("bad v4 iters"), false)
        };
        let cfg = RmConfig {
            iterations: iters,
            rule: SelRule::Ucb,
            c: 0.4,
            settlement: LeafSettlementMode::CfValuePuct,
            ..Default::default()
        };
        let mut ag = BlindAgent::new(cfg, pool.clone(), None, seed);
        if live_preview_iters > 0 {
            ag = ag.with_preview_iterations(live_preview_iters);
        }
        if adaptive {
            ag = ag.with_adaptive_battle_budget();
        }
        if let Some(p) = pol_own {
            ag = ag.with_own_preview_policy(p);
        }
        Box::new(ag)
    } else if let Some(rest) = spec.strip_prefix("v4-offpool:") {
        let (iters, adaptive) = if rest == "adaptive" {
            (BATTLE_CAP, true)
        } else {
            (rest.parse::<u32>().expect("bad v4-offpool iters"), false)
        };
        let stripped = strip_opp_shell_pool(pool, opp_sets);
        let cfg = RmConfig {
            iterations: iters,
            rule: SelRule::Ucb,
            c: 0.4,
            settlement: LeafSettlementMode::CfValuePuct,
            ..Default::default()
        };
        let mut ag = BlindAgent::new(cfg, stripped, None, seed);
        if live_preview_iters > 0 {
            ag = ag.with_preview_iterations(live_preview_iters);
        }
        if adaptive {
            ag = ag.with_adaptive_battle_budget();
        }
        if let Some(p) = pol_own {
            ag = ag.with_own_preview_policy(p);
        }
        Box::new(ag)
    } else if let Some(rest) = spec.strip_prefix("r8:") {
        let (iters, adaptive) = if rest == "adaptive" {
            (BATTLE_CAP, true)
        } else {
            (rest.parse::<u32>().expect("bad r8 iters"), false)
        };
        let cfg = RmConfig {
            iterations: iters,
            rule: SelRule::Ucb,
            c: 0.4,
            settlement: LeafSettlementMode::BlindSpotLeaf,
            ..Default::default()
        };
        let mut ag = BlindAgent::new(cfg, pool.clone(), None, seed);
        if live_preview_iters > 0 {
            ag = ag.with_preview_iterations(live_preview_iters);
        }
        if adaptive {
            ag = ag.with_adaptive_battle_budget();
        }
        if let Some(p) = pol_own {
            ag = ag.with_own_preview_policy(p);
        }
        Box::new(ag)
    } else if let Some(rest) = spec.strip_prefix("open-sets:") {
        let iters: u32 = rest.parse().expect("bad open-sets iters");
        let cfg = RmConfig {
            iterations: iters,
            rule: SelRule::Ucb,
            c: 0.4,
            settlement: LeafSettlementMode::CfValuePuct,
            ..Default::default()
        };
        let mut ag = OpenAgent::new(cfg, None, seed).with_opponent_sets(opp_sets.to_vec());
        if live_preview_iters > 0 {
            ag = ag.with_preview_iterations(live_preview_iters);
        }
        if let Some(p) = pol_own {
            ag = ag.with_own_preview_policy(p);
        }
        Box::new(ag)
    } else if let Some(rest) = spec.strip_prefix("open-picks:") {
        let iters: u32 = rest.parse().expect("bad open-picks iters");
        let cfg = RmConfig {
            iterations: iters,
            rule: SelRule::Ucb,
            c: 0.4,
            settlement: LeafSettlementMode::CfValuePuct,
            ..Default::default()
        };
        let mut ag = OpenAgent::new(cfg, None, seed).with_opponent_sets(opp_sets.to_vec());
        if live_preview_iters > 0 {
            ag = ag.with_preview_iterations(live_preview_iters);
        }
        if let Some(p) = pol_own {
            ag = ag.with_own_preview_policy(p);
        }
        if let Some(op) = opp_triple.and_then(one_hot_preview_policy) {
            ag = ag.with_opponent_pick_policy(op, 0.0);
        }
        Box::new(ag)
    } else {
        panic!("unknown arm spec: {spec}");
    }
}

fn compute_shared_preview_triple(
    dex: &Dex,
    b: &Battle,
    side: usize,
    own_sets: &[PokemonSet],
    pool: &Arc<MetaPool>,
    preview_iters: u32,
    seed: u64,
) -> [u8; 3] {
    let cfg = RmConfig {
        iterations: preview_iters,
        rule: SelRule::Ucb,
        c: 0.4,
        settlement: LeafSettlementMode::LegacyRollout,
        ..Default::default()
    };
    let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(b, dex, side, own_sets.to_vec()).unwrap();
    lp.observe(b, dex, &mut obs).unwrap();
    let mut belief = Belief::new(dex, pool, &obs);
    belief.sync(dex, &obs);
    let mut rng = SplitMix64::new(seed);
    let pos = lp.position(dex, &mut belief, &obs, &mut rng).unwrap();
    let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, rng.next());
    bs.prune_preview_aliases(dex);
    bs.step(dex, &belief, &obs, preview_iters);
    match bs.best().expect("preview choice") {
        SearchChoice::Team(t) => t,
        _ => [1, 2, 3],
    }
}

fn load_catalog_and_schedule(
    catalog_path: &str,
    total_pairs: usize,
    seed: u64,
) -> (WeightedCatalog, Vec<(usize, usize, String, u64, u64, u64, u64)>) {
    let root = repo_root();
    let cat_txt = std::fs::read_to_string(root.join(catalog_path))
        .unwrap_or_else(|e| panic!("read {catalog_path}: {e}"));
    let catalog: WeightedCatalog = serde_json::from_str(&cat_txt).unwrap();
    let weights: Vec<f64> = catalog
        .teams
        .iter()
        .map(|t| t.draw_weight.unwrap_or(1.0))
        .collect();
    let total_w: f64 = weights.iter().sum();
    let mut rng = SplitMix64::new(seed);
    let sample_w = |r_rng: &mut SplitMix64| -> usize {
        let mut r = r_rng.next_f64() * total_w;
        for (i, &w) in weights.iter().enumerate() {
            if r < w {
                return i;
            }
            r -= w;
        }
        weights.len() - 1
    };
    let mut scheds = Vec::with_capacity(total_pairs);
    for _ in 0..total_pairs {
        let ta = sample_w(&mut rng);
        let mut tb = sample_w(&mut rng);
        if tb == ta && catalog.teams.len() > 1 {
            tb = (ta + 1) % catalog.teams.len();
        }
        let bseed = rng.battle_seed();
        let pseed_a = rng.next();
        let pseed_b = rng.next();
        let sseed_p1 = rng.next();
        let sseed_p2 = rng.next();
        scheds.push((ta, tb, bseed, pseed_a, pseed_b, sseed_p1, sseed_p2));
    }
    (catalog, scheds)
}

fn run_duel(dex: &Dex, args: &[String]) {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let arm_a = flag("--arm-a").unwrap_or_else(|| "v4:729000".into());
    let arm_b = flag("--arm-b").unwrap_or_else(|| "v4:adaptive".into());
    let catalog_path = flag("--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let pair_start: usize = flag("--pair-start").map_or(0, |v| v.parse().unwrap());
    let pairs: usize = flag("--pairs").map_or(16, |v| v.parse().unwrap());
    let preview_iters: u32 = flag("--preview-iters").map_or(27_000, |v| v.parse().unwrap());
    let live_preview_iters: u32 = flag("--live-preview-iters").map_or(0, |v| v.parse().unwrap());
    let seed: u64 = flag("--seed").map_or(2026112801, |v| v.parse().unwrap());
    let threads: usize = flag("--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let max_turns: u16 = flag("--max-turns").map_or(500, |v| v.parse().unwrap());
    let out_path = flag("--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_pairs = pair_start + pairs;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_pairs, seed);

    let t0 = Instant::now();
    // Precompute shared previews ONLY for `pair_start..total_pairs` when `live_preview_iters == 0`.
    let prev_cursor = AtomicUsize::new(0);
    let previews: HashMap<usize, ([u8; 3], [u8; 3])> = if live_preview_iters > 0 {
        HashMap::new()
    } else {
        std::thread::scope(|s| {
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
                        let pa = compute_shared_preview_triple(
                            dex,
                            &b,
                            0,
                            &cat_r.teams[ta].sets,
                            pool_r,
                            preview_iters,
                            psa,
                        );
                        let pb = compute_shared_preview_triple(
                            dex,
                            &b,
                            1,
                            &cat_r.teams[tb].sets,
                            pool_r,
                            preview_iters,
                            psb,
                        );
                        loc.push((pi, (pa, pb)));
                    }
                    loc
                }));
            }
            let mut map = HashMap::with_capacity(pairs);
            for h in hs {
                for (k, v) in h.join().unwrap() {
                    map.insert(k, v);
                }
            }
            map
        })
    };

    struct GOut {
        game_idx: usize,
        pair_idx: usize,
        a_is_p1: bool,
        a_score: f64,
        turns: u16,
        turn_cap: bool,
        a_ns: Vec<u64>,
        b_ns: Vec<u64>,
    }

    let total_games = pairs * 2;
    let cursor = AtomicUsize::new(0);
    let results: Vec<GOut> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(total_games).max(1) {
            let (cat_r, pool_r, sch_r, prev_r, cur_r, aa, ab) =
                (&catalog, &pool, &scheds, &previews, &cursor, &arm_a, &arm_b);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let local_gi = cur_r.fetch_add(1, Ordering::Relaxed);
                    if local_gi >= total_games {
                        break;
                    }
                    let pi = pair_start + local_gi / 2;
                    let gi = pi * 2 + (local_gi % 2);
                    let a_is_p1 = gi % 2 == 0;
                    let (ta, tb, ref bseed, _, _, sp1, sp2) = sch_r[pi];
                    let (pa, pb) = if live_preview_iters > 0 {
                        (None, None)
                    } else {
                        let (a, b) = prev_r[&pi];
                        (Some(a), Some(b))
                    };
                    let sets1 = &cat_r.teams[ta].sets;
                    let sets2 = &cat_r.teams[tb].sets;
                    let mut b = Battle::from_fixture(dex, bseed, sets1, sets2).unwrap();
                    b.set_log_enabled(true);

                    let (spec1, spec2) = if a_is_p1 {
                        (aa.as_str(), ab.as_str())
                    } else {
                        (ab.as_str(), aa.as_str())
                    };
                    let mut p1 = TimedWrap::new(
                        build_arm(spec1, pool_r, sets1, sets2, pa, pb, live_preview_iters, sp1),
                        pa,
                    );
                    let mut p2 = TimedWrap::new(
                        build_arm(spec2, pool_r, sets2, sets1, pb, pa, live_preview_iters, sp2),
                        pb,
                    );
                    let res = play_game(dex, &mut b, &mut [&mut p1, &mut p2], max_turns).unwrap();
                    let p1_score = match res {
                        GameResult::Outcome(Outcome::P1Win) => 1.0,
                        GameResult::Outcome(Outcome::P2Win) => 0.0,
                        _ => 0.5,
                    };
                    let a_score = if a_is_p1 { p1_score } else { 1.0 - p1_score };
                    let (a_ns, b_ns) = if a_is_p1 {
                        (p1.battle_ns, p2.battle_ns)
                    } else {
                        (p2.battle_ns, p1.battle_ns)
                    };
                    loc.push(GOut {
                        game_idx: gi,
                        pair_idx: pi,
                        a_is_p1,
                        a_score,
                        turns: b.turn,
                        turn_cap: matches!(res, GameResult::TurnCapped),
                        a_ns,
                        b_ns,
                    });
                }
                loc
            }));
        }
        let mut merged = Vec::with_capacity(total_games);
        for h in hs {
            merged.extend(h.join().unwrap());
        }
        merged
    });

    let by_idx: HashMap<usize, GOut> = results.into_iter().map(|r| (r.game_idx, r)).collect();
    if let Some(ref op) = out_path {
        if let Some(parent) = op.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap();
            }
        }
        let mut f = BufWriter::new(File::create(op).unwrap());
        for pi in pair_start..total_pairs {
            for gi in [pi * 2, pi * 2 + 1] {
                let g = &by_idx[&gi];
                let row = json!({
                    "game_idx": g.game_idx,
                    "pair_idx": g.pair_idx,
                    "a_is_p1": g.a_is_p1,
                    "a_score": g.a_score,
                    "turns": g.turns,
                    "turn_cap": g.turn_cap,
                    "a_ns": g.a_ns,
                    "b_ns": g.b_ns,
                });
                serde_json::to_writer(&mut f, &row).unwrap();
                writeln!(f).unwrap();
            }
        }
        f.flush().unwrap();
    }

    let mut pair_scores = Vec::with_capacity(pairs);
    let (mut wins, mut losses, mut ties, mut caps, mut turns_sum) = (0usize, 0usize, 0usize, 0usize, 0u64);
    let mut a_ns_all = Vec::new();
    let mut b_ns_all = Vec::new();
    for pi in pair_start..total_pairs {
        let g0 = &by_idx[&(pi * 2)];
        let g1 = &by_idx[&(pi * 2 + 1)];
        pair_scores.push(0.5 * (g0.a_score + g1.a_score));
        for g in [g0, g1] {
            if g.a_score == 1.0 {
                wins += 1;
            } else if g.a_score == 0.0 {
                losses += 1;
            } else {
                ties += 1;
            }
            if g.turn_cap {
                caps += 1;
            }
            turns_sum += u64::from(g.turns);
            a_ns_all.extend_from_slice(&g.a_ns);
            b_ns_all.extend_from_slice(&g.b_ns);
        }
    }
    let (mean, lo, hi) = bootstrap_ci(&pair_scores, seed);
    let ma = percentile_ms(&a_ns_all, 50);
    let mb = percentile_ms(&b_ns_all, 50);
    println!(
        "{}",
        json!({
            "cmd": "duel",
            "arm_a": arm_a,
            "arm_b": arm_b,
            "pairs": pairs,
            "games": total_games,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "turn_caps": caps,
            "score": r4(mean),
            "ci95": [r4(lo), r4(hi)],
            "elo_diff": (elo_diff(mean) * 10.0).round() / 10.0,
            "avg_turns": (turns_sum as f64 / total_games.max(1) as f64 * 10.0).round() / 10.0,
            "a_med_ms": r2(ma),
            "b_med_ms": r2(mb),
            "time_ratio": (ma / mb.max(0.01) * 1000.0).round() / 1000.0,
            "wall_s": r2(t0.elapsed().as_secs_f64()),
        })
    );
}

fn alive_count(b: &Battle, side: usize) -> usize {
    b.sides[side]
        .party
        .iter()
        .filter(|&&slot| {
            let p = &b.sides[side].roster[slot as usize];
            !p.fainted && p.hp > 0
        })
        .count()
}

/// Probe 2A: Certified exact `BoundSolver` endgame regret on real `<= 2v2` states reached
/// in `policy-v4` (`adaptive 243k`) self-play!
fn run_endgame_audit(dex: &Dex, args: &[String]) {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let catalog_path = flag("--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let game_start: usize = flag("--game-start").map_or(0, |v| v.parse().unwrap());
    let games: usize = flag("--games").map_or(8, |v| v.parse().unwrap());
    let max_per_game: usize = flag("--max-per-game").map_or(3, |v| v.parse().unwrap());
    let play_iters: u32 = flag("--play-iters").map_or(27_000, |v| v.parse().unwrap());
    let eval_cap: u32 = flag("--eval-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let k_seeds: usize = flag("--k-seeds").map_or(4, |v| v.parse().unwrap());
    let solver_ms: u64 = flag("--solver-ms").map_or(2500, |v| v.parse().unwrap());
    let seed: u64 = flag("--seed").map_or(2026112820, |v| v.parse().unwrap());
    let threads: usize = flag("--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let out_path = flag("--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_games = game_start + games;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_games, seed);

    let t0 = Instant::now();
    let cursor = AtomicUsize::new(0);
    let records: Vec<Value> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(games).max(1) {
            let (cat_r, pool_r, sch_r, cur_r) = (&catalog, &pool, &scheds, &cursor);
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

                    let pa = compute_shared_preview_triple(dex, &b, 0, sets[0], pool_r, 27_000, psa);
                    let pb = compute_shared_preview_triple(dex, &b, 1, sets[1], pool_r, 27_000, psb);
                    let picks = [pa, pb];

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

                    let mut lps = [lp0, lp1];
                    let mut obss = [obs0, obs1];
                    let mut bels = [bel0, bel1];
                    let mut rngs = [SplitMix64::new(sp1), SplitMix64::new(sp2)];
                    let mut sampled = 0usize;
                    let mut last_sampled_turn = 0u16;

                    for _step in 0..400usize {
                        if b.outcome().is_some() || b.turn >= 450 {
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
                        let a0 = alive_count(&b, 0);
                        let a1 = alive_count(&b, 1);

                        // Sample real reached `<= 2v1` (`a0 + a1 <= 3`) endgame states (spaced >= 2 turns apart).
                        if a0 + a1 <= 3
                            && a0 > 0
                            && a1 > 0
                            && sampled < max_per_game
                            && b.turn >= last_sampled_turn.saturating_add(2)
                        {
                            let audit_side = (gi + sampled) % 2;
                            if needs[audit_side] {
                                let mut b_snap = b.clone();
                                b_snap.set_log_enabled(false);
                                let legal = b_snap.legal_choices(dex, audit_side);
                                if legal.len() >= 2 {
                                    // 1. Evaluate production `policy-v4` (`adaptive 243k`) over `k_seeds` fresh seeds!
                                    let mut v4_pol = vec![0.0f64; legal.len()];
                                    let mut open_pol = vec![0.0f64; legal.len()];
                                    let mut seed_top = Vec::with_capacity(k_seeds);
                                    let mut mixed_cnt = 0usize;
                                    let opp = 1 - audit_side;

                                    let mut open_bel = Belief::pinned_from_sets(
                                        dex,
                                        "open",
                                        sets[opp],
                                        &obss[audit_side],
                                    )
                                    .unwrap();
                                    open_bel.sync(dex, &obss[audit_side]);
                                    if let Some(op_pol) = one_hot_preview_policy(picks[opp]) {
                                        open_bel.condition_canonical_pick_policy(
                                            &op_pol,
                                            0.0,
                                            &obss[audit_side],
                                        );
                                    }

                                    let mut valid = true;
                                    for si in 0..k_seeds {
                                        let s_seed = seed
                                            ^ ((gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                            ^ ((sampled as u64).wrapping_mul(0xBF58_476D))
                                            ^ (si as u64);
                                        let mut prng = SplitMix64::new(s_seed);
                                        let pos_v4 = lps[audit_side]
                                            .position(dex, &mut bels[audit_side], &obss[audit_side], &mut prng)
                                            .unwrap();
                                        let cfg = RmConfig {
                                            iterations: eval_cap,
                                            rule: SelRule::Ucb,
                                            c: 0.4,
                                            settlement: LeafSettlementMode::CfValuePuct,
                                            ..Default::default()
                                        };
                                        let mut bs = BlindSearch::from_observation(
                                            &pos_v4,
                                            dex,
                                            cfg.clone(),
                                            audit_side,
                                            prng.next(),
                                        );
                                        if bs.actions() != legal.as_slice() {
                                            valid = false;
                                            break;
                                        }
                                        step_adaptive_v4(
                                            &mut bs,
                                            dex,
                                            &bels[audit_side],
                                            &obss[audit_side],
                                            eval_cap,
                                        );
                                        let (dist, is_mix) = extract_search_policy(&bs);
                                        if is_mix {
                                            mixed_cnt += 1;
                                        }
                                        let top_ch = dist
                                            .iter()
                                            .max_by(|a, b| a.1.total_cmp(&b.1))
                                            .map(|x| x.0)
                                            .unwrap();
                                        seed_top.push(top_ch);
                                        for (ch, p) in dist {
                                            if let Some(idx) = legal.iter().position(|&c| c == ch) {
                                                v4_pol[idx] += p / (k_seeds as f64);
                                            }
                                        }

                                        // Open-Picks 243k on the exact same board!
                                        let mut orng = SplitMix64::new(s_seed ^ 0x517C_C1B7);
                                        let pos_op = lps[audit_side]
                                            .position(dex, &mut open_bel, &obss[audit_side], &mut orng)
                                            .unwrap();
                                        let mut bs_op = BlindSearch::from_observation(
                                            &pos_op,
                                            dex,
                                            cfg,
                                            audit_side,
                                            orng.next(),
                                        );
                                        if bs_op.actions() == legal.as_slice() {
                                            step_adaptive_v4(
                                                &mut bs_op,
                                                dex,
                                                &open_bel,
                                                &obss[audit_side],
                                                eval_cap,
                                            );
                                            let (odist, _) = extract_search_policy(&bs_op);
                                            for (ch, p) in odist {
                                                if let Some(idx) = legal.iter().position(|&c| c == ch) {
                                                    open_pol[idx] += p / (k_seeds as f64);
                                                }
                                            }
                                        }
                                    }

                                    if valid && open_pol.iter().sum::<f64>() > 0.99 {
                                        let mut solver = BoundSolver::new(
                                            dex,
                                            BoundConfig {
                                                time_budget: Some(Duration::from_millis(solver_ms)),
                                                work_budget: 400_000,
                                                node_budget: 120_000,
                                                trial_depth: 24,
                                                cell_cap: 4096,
                                                resource_closure_nodes: Some(9000),
                                                eps: 0.005,
                                                ..Default::default()
                                            },
                                        );
                                        let targets = vec![
                                            (audit_side, v4_pol.clone()),
                                            (audit_side, open_pol.clone()),
                                        ];
                                        let rep = solver.solve_policy_losses(&b_snap, &targets, 0.005);
                                        if let Some(mat) = solver.root_payoffs(&b_snap) {
                                            if mat.actions[audit_side].len() == legal.len() {
                                                let lv4 = mat.policy_loss(audit_side, &v4_pol);
                                                let lop = mat.policy_loss(audit_side, &open_pol);
                                                let agree = if seed_top.len() > 1 {
                                                    let first = seed_top[0];
                                                    seed_top.iter().filter(|&&c| c == first).count() as f64
                                                        / (seed_top.len() as f64)
                                                } else {
                                                    1.0
                                                };
                                                loc.push(json!({
                                                    "game_idx": gi,
                                                    "sample_idx": sampled,
                                                    "turn": b.turn,
                                                    "side": audit_side,
                                                    "alive": [a0, a1],
                                                    "n_legal": legal.len(),
                                                    "val_lo": r4(mat.value.lo),
                                                    "val_hi": r4(mat.value.hi),
                                                    "val_width": r4(mat.value.width()),
                                                    "v4_loss_lo": r4(lv4.lo),
                                                    "v4_loss_hi": r4(lv4.hi),
                                                    "v4_loss_mid": r4(lv4.mid()),
                                                    "open_loss_lo": r4(lop.lo),
                                                    "open_loss_hi": r4(lop.hi),
                                                    "open_loss_mid": r4(lop.mid()),
                                                    "v4_seed_agree": r4(agree),
                                                    "v4_mixed_frac": r4(mixed_cnt as f64 / (k_seeds as f64)),
                                                    "solver_runs": rep.runs,
                                                    "solver_stop": format!("{:?}", rep.stop),
                                                }));
                                                sampled += 1;
                                                last_sampled_turn = b.turn;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Advance game with fast `policy-v4` (`play_iters`).
                        let mut joint = [None, None];
                        for side in 0..2 {
                            if !needs[side] {
                                continue;
                            }
                            let legal = b.legal_choices(dex, side);
                            if legal.len() == 1 {
                                joint[side] = Some(legal[0]);
                                continue;
                            }
                            let pos = lps[side]
                                .position(dex, &mut bels[side], &obss[side], &mut rngs[side])
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: play_iters,
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs =
                                BlindSearch::from_observation(&pos, dex, cfg, side, rngs[side].next());
                            bs.step(dex, &bels[side], &obss[side], play_iters);
                            joint[side] = Some(bs.best().unwrap_or(legal[0]));
                        }
                        if b.apply_choices(dex, joint).is_err() {
                            break;
                        }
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

    if let Some(ref op) = out_path {
        if let Some(parent) = op.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap();
            }
        }
        let mut f = BufWriter::new(File::create(op).unwrap());
        for r in &records {
            serde_json::to_writer(&mut f, r).unwrap();
            writeln!(f).unwrap();
        }
        f.flush().unwrap();
    }

    let n = records.len();
    let tight: Vec<&Value> = records
        .iter()
        .filter(|r| r["val_width"].as_f64().unwrap_or(1.0) <= 0.05)
        .collect();
    let avg = |arr: &[&Value], key: &str| -> f64 {
        if arr.is_empty() {
            return 0.0;
        }
        arr.iter().filter_map(|r| r[key].as_f64()).sum::<f64>() / (arr.len() as f64)
    };
    let all_refs: Vec<&Value> = records.iter().collect();
    println!(
        "{}",
        json!({
            "cmd": "endgame-audit",
            "games": games,
            "states": n,
            "tight_w05": tight.len(),
            "avg_val_width": r4(avg(&all_refs, "val_width")),
            "tight_v4_loss_lo": r4(avg(&tight, "v4_loss_lo")),
            "tight_v4_loss_mid": r4(avg(&tight, "v4_loss_mid")),
            "tight_v4_loss_hi": r4(avg(&tight, "v4_loss_hi")),
            "tight_open_loss_mid": r4(avg(&tight, "open_loss_mid")),
            "v4_seed_agree": r4(avg(&all_refs, "v4_seed_agree")),
            "v4_mixed_frac": r4(avg(&all_refs, "v4_mixed_frac")),
            "wall_s": r2(t0.elapsed().as_secs_f64()),
        })
    );
}

/// Probe 4A & 4B: In-battle Unilateral Exploitability via Live Policy-Oracle Best Response!
fn run_br_duel(dex: &Dex, args: &[String]) {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let br_mode = flag("--br-mode").unwrap_or_else(|| "blind".into()); // "blind" | "clairvoyant" | "exact_dist"
    assert!(matches!(br_mode.as_str(), "blind" | "clairvoyant" | "exact_dist"));
    let def_policy = flag("--def-policy").unwrap_or_else(|| "v5".into()); // "v5" | "fixed243k" | "mix005" | "c08_mix005" | "root_do" | "root_do_scale" | "root_do_scale_m005"
    assert!(matches!(
        def_policy.as_str(),
        "v5" | "fixed243k" | "mix005" | "c08_mix005" | "root_do" | "root_do_scale" | "root_do_scale_m005"
    ));
    let def_fixed = def_policy == "fixed243k";
    let def_mix005 = def_policy == "mix005" || def_policy == "c08_mix005";
    let def_root_do = matches!(
        def_policy.as_str(),
        "root_do" | "root_do_scale" | "root_do_scale_m005"
    );
    let def_c: f64 = if def_policy == "c08_mix005" { 0.8 } else { 0.4 };
    let catalog_path = flag("--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let pair_start: usize = flag("--pair-start").map_or(0, |v| v.parse().unwrap());
    let pairs: usize = flag("--pairs").map_or(8, |v| v.parse().unwrap());
    let def_cap: u32 = flag("--def-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let br_iters: u32 = flag("--br-iters").map_or(243_000, |v| v.parse().unwrap());
    let shadow_cap: u32 = flag("--shadow-cap").map_or(81_000, |v| v.parse().unwrap());
    let def_do_cfg = match def_policy.as_str() {
        "root_do_scale" => scaled_root_do_config(def_cap, 0.01),
        "root_do_scale_m005" => scaled_root_do_config(def_cap, 0.005),
        _ => RootDoConfig::for_budget(def_cap),
    };
    let shadow_do_cfg = match def_policy.as_str() {
        "root_do_scale" => scaled_root_do_config(shadow_cap, 0.01),
        "root_do_scale_m005" => scaled_root_do_config(shadow_cap, 0.005),
        _ => RootDoConfig::for_budget(shadow_cap),
    };
    let preview_iters: u32 = flag("--preview-iters").map_or(27_000, |v| v.parse().unwrap());
    let seed: u64 = flag("--seed").map_or(2026112840, |v| v.parse().unwrap());
    let threads: usize = flag("--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let max_turns: u16 = flag("--max-turns").map_or(500, |v| v.parse().unwrap());
    let out_path = flag("--out").map(PathBuf::from);
    let trace_out_path = flag("--trace-out").map(PathBuf::from);
    let want_trace = trace_out_path.is_some();

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_pairs = pair_start + pairs;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_pairs, seed);
    let t0 = Instant::now();

    let prev_cursor = AtomicUsize::new(0);
    let previews: HashMap<usize, ([u8; 3], [u8; 3])> = std::thread::scope(|s| {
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
                    let pa = compute_shared_preview_triple(
                        dex,
                        &b,
                        0,
                        &cat_r.teams[ta].sets,
                        pool_r,
                        preview_iters,
                        psa,
                    );
                    let pb = compute_shared_preview_triple(
                        dex,
                        &b,
                        1,
                        &cat_r.teams[tb].sets,
                        pool_r,
                        preview_iters,
                        psb,
                    );
                    loc.push((pi, (pa, pb)));
                }
                loc
            }));
        }
        let mut map = HashMap::with_capacity(pairs);
        for h in hs {
            for (k, v) in h.join().unwrap() {
                map.insert(k, v);
            }
        }
        map
    });

    struct BrGameOut {
        game_idx: usize,
        pair_idx: usize,
        att_is_p1: bool,
        att_score: f64,
        turns: u16,
        turn_cap: bool,
        contested_turns: u32,
        def_mixed_turns: u32,
        pred_top1_hits: u32,
        pred_prob_sum: f64,
        do_shapes: std::collections::BTreeMap<String, u32>,
        do_policy_sup: std::collections::BTreeMap<usize, u32>,
        do_converged: u32,
        do_capped: u32,
        def_iters_sum: u64,
        trace_rows: Vec<Value>,
    }

    let total_games = pairs * 2;
    let cursor = AtomicUsize::new(0);
    let results: Vec<BrGameOut> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(total_games).max(1) {
            let (cat_r, pool_r, sch_r, prev_r, cur_r, mode_r) =
                (&catalog, &pool, &scheds, &previews, &cursor, &br_mode);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                let is_exact_dist = mode_r == "exact_dist";
                let is_clairvoyant = mode_r == "clairvoyant" || is_exact_dist;
                loop {
                    let local_gi = cur_r.fetch_add(1, Ordering::Relaxed);
                    if local_gi >= total_games {
                        break;
                    }
                    let pi = pair_start + local_gi / 2;
                    let gi = pi * 2 + (local_gi % 2);
                    let att_is_p1 = gi % 2 == 0;
                    let att_side = if att_is_p1 { 0 } else { 1 };
                    let def_side = 1 - att_side;
                    let (ta, tb, ref bseed, _, _, sp1, sp2) = sch_r[pi];
                    let (pa, pb) = prev_r[&pi];
                    let picks = [pa, pb];
                    let sets = [&cat_r.teams[ta].sets, &cat_r.teams[tb].sets];

                    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
                    b.set_log_enabled(true);

                    let (mut lp0, mut obs0) =
                        LocalPlayer::new_with_own_sets(&b, dex, 0, sets[0].clone()).unwrap();
                    let (mut lp1, mut obs1) =
                        LocalPlayer::new_with_own_sets(&b, dex, 1, sets[1].clone()).unwrap();
                    lp0.observe(&b, dex, &mut obs0).unwrap();
                    lp1.observe(&b, dex, &mut obs1).unwrap();

                    let mut bel_def = Belief::new(dex, pool_r, if def_side == 0 { &obs0 } else { &obs1 });
                    bel_def.sync(dex, if def_side == 0 { &obs0 } else { &obs1 });

                    let mut bel_att = if is_clairvoyant {
                        let att_obs = if att_side == 0 { &obs0 } else { &obs1 };
                        let mut ob =
                            Belief::pinned_from_sets(dex, "open", sets[def_side], att_obs).unwrap();
                        ob.sync(dex, att_obs);
                        if let Some(op) = one_hot_preview_policy(picks[def_side]) {
                            ob.condition_canonical_pick_policy(&op, 0.0, att_obs);
                        }
                        ob
                    } else {
                        let att_obs = if att_side == 0 { &obs0 } else { &obs1 };
                        let mut bb = Belief::new(dex, pool_r, att_obs);
                        bb.sync(dex, att_obs);
                        bb
                    };

                    b.apply_choices(dex, [Some(SearchChoice::Team(pa)), Some(SearchChoice::Team(pb))])
                        .unwrap();

                    let mut lps = [lp0, lp1];
                    let mut obss = [obs0, obs1];
                    let mut rng_def = SplitMix64::new(if def_side == 0 { sp1 } else { sp2 });
                    let mut rng_att = SplitMix64::new(if att_side == 0 { sp1 } else { sp2 });
                    let mut rng_shadow = SplitMix64::new((sp1 ^ sp2).wrapping_add(0x9E37_79B9_7F4A_7C15));

                    let mut contested_turns = 0u32;
                    let mut def_mixed_turns = 0u32;
                    let mut pred_top1_hits = 0u32;
                    let mut pred_prob_sum = 0.0f64;
                    let mut do_shapes: std::collections::BTreeMap<String, u32> =
                        std::collections::BTreeMap::new();
                    let mut do_policy_sup: std::collections::BTreeMap<usize, u32> =
                        std::collections::BTreeMap::new();
                    let mut do_converged = 0u32;
                    let mut do_capped = 0u32;
                    let mut def_iters_sum = 0u64;
                    let mut trace_rows: Vec<Value> = Vec::new();

                    let mut turn_cap_hit = false;
                    loop {
                        if b.outcome().is_some() {
                            break;
                        }
                        if b.turn >= max_turns {
                            turn_cap_hit = true;
                            break;
                        }
                        let needs = b.needs_choice();
                        if !needs[0] && !needs[1] {
                            break;
                        }
                        for side in 0..2 {
                            lps[side].observe(&b, dex, &mut obss[side]).unwrap();
                        }
                        bel_def.sync(dex, &obss[def_side]);
                        bel_att.sync(dex, &obss[att_side]);
                        if is_clairvoyant {
                            if let Some(op) = one_hot_preview_policy(picks[def_side]) {
                                bel_att.condition_canonical_pick_policy(&op, 0.0, &obss[att_side]);
                            }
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

                        // 1. Defender chooses via exact production `policy-v6` (`adaptive 243k`) or `def_policy`.
                        let mut def_trace_snap: Option<Value> = None;
                        let mut def_exact_dist: Vec<(SearchChoice, f64)> = Vec::new();
                        let def_choice = if !needs[def_side] {
                            None
                        } else if def_legal.len() == 1 {
                            def_exact_dist.push((def_legal[0], 1.0));
                            Some(def_legal[0])
                        } else {
                            let pos_def = lps[def_side]
                                .position(dex, &mut bel_def, &obss[def_side], &mut rng_def)
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: def_cap,
                                rule: SelRule::Ucb,
                                c: def_c,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs = BlindSearch::from_observation(
                                &pos_def,
                                dex,
                                cfg,
                                def_side,
                                rng_def.next(),
                            );
                            let (done_def, chosen_def, is_mix, do_phase, live_dist, do_meta) = if def_root_do {
                                let res = bs.run_root_double_oracle(
                                    dex,
                                    &bel_def,
                                    &obss[def_side],
                                    def_do_cfg,
                                );
                                if needs[att_side] && att_legal.len() >= 2 {
                                    let shape = format!("{}x{}", res.support_a, res.max_support_b);
                                    *do_shapes.entry(shape).or_insert(0) += 1;
                                    *do_policy_sup.entry(res.policy_support).or_insert(0) += 1;
                                    if res.converged {
                                        do_converged += 1;
                                    } else {
                                        do_capped += 1;
                                    }
                                    def_iters_sum += u64::from(res.total_iters);
                                }
                                (
                                    res.total_iters,
                                    res.choice,
                                    res.is_mix,
                                    res.phase_reached,
                                    res.policy,
                                    Some((res.support_a, res.max_support_b, res.policy_support, res.do_rounds, res.converged)),
                                )
                            } else {
                                let done_def = if def_fixed {
                                    bs.step(dex, &bel_def, &obss[def_side], def_cap)
                                } else {
                                    step_adaptive_v4(&mut bs, dex, &bel_def, &obss[def_side], def_cap)
                                };
                                if needs[att_side] && att_legal.len() >= 2 {
                                    def_iters_sum += u64::from(done_def);
                                }
                                let (def_dist, is_mix) = extract_search_policy_mode(&bs, def_mix005);
                                let chosen_def = if def_mix005 && is_mix {
                                    sample_dist(&def_dist, &mut rng_def).unwrap_or(def_legal[0])
                                } else {
                                    bs.best().unwrap_or(def_legal[0])
                                };
                                (done_def, chosen_def, is_mix, 0u8, def_dist, None)
                            };
                            def_exact_dist = live_dist;
                            if needs[att_side] && att_legal.len() >= 2 && is_mix {
                                def_mixed_turns += 1;
                            }
                            if want_trace && needs[att_side] && att_legal.len() >= 2 {
                                let acts_lbl: Vec<String> = bs
                                    .actions()
                                    .iter()
                                    .map(|&a| format_choice_short(&b, dex, def_side, a))
                                    .collect();
                                let def_acts_v: Vec<Value> = acts_lbl
                                    .iter()
                                    .enumerate()
                                    .map(|(i, lbl)| {
                                        json!({"act": lbl, "n": bs.visits()[i], "mean": r4(bs.means()[i])})
                                    })
                                    .collect();
                                let eq_v = bs.bayesian_equilibrium().map(|e| {
                                    json!({
                                        "eq_val": r4(e.equilibrium_value),
                                        "override_val": r4(e.override_value),
                                        "best_pure": acts_lbl[e.best_pure_action],
                                        "best_pure_val": r4(e.best_pure_value),
                                        "policy": acts_lbl.iter().zip(e.policy.iter()).filter(|(_, &p)| p > 1e-4).map(|(a, &p)| (a.clone(), r4(p))).collect::<Vec<_>>(),
                                        "pure_g": acts_lbl.iter().zip(e.pure_guarantees.iter()).map(|(a, &g)| (a.clone(), r4(g))).collect::<Vec<_>>(),
                                    })
                                });
                                def_trace_snap = Some(json!({
                                    "def_done": done_def,
                                    "def_choice": format_choice_short(&b, dex, def_side, chosen_def),
                                    "def_is_mix": is_mix,
                                    "do_phase": do_phase,
                                    "do_meta": do_meta.map(|(sa, sb, ps, rd, cv)| json!({
                                        "support_a": sa, "max_support_b": sb, "policy_support": ps, "rounds": rd, "converged": cv
                                    })),
                                    "def_acts": def_acts_v,
                                    "def_eq": eq_v,
                                }));
                            }
                            Some(chosen_def)
                        };

                        // 2. Attacker chooses via Best Response against fresh-RNG shadow prediction of `policy-v4`!
                        let att_choice = if !needs[att_side] {
                            None
                        } else if att_legal.len() == 1 {
                            Some(att_legal[0])
                        } else if !needs[def_side] || def_legal.len() <= 1 {
                            // Forced switch / single opp move: ordinary `adaptive 243k` search.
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
                            step_adaptive_v4(&mut bs, dex, &bel_att, &obss[att_side], br_iters);
                            Some(bs.best().unwrap_or(att_legal[0]))
                        } else {
                            contested_turns += 1;
                            // Step 2a: Obtain Defender's probability distribution (exact vector in
                            // `exact_dist` mode, or fresh-RNG shadow prediction otherwise).
                            let mut pred_map: HashMap<SearchChoice, f64> = HashMap::new();
                            if is_exact_dist {
                                for &(ch, p) in &def_exact_dist {
                                    *pred_map.entry(ch).or_insert(0.0) += p;
                                }
                            } else {
                            let n_worlds = if is_clairvoyant { 1usize } else { 2usize };
                            for _ in 0..n_worlds {
                                let sh_cfg = RmConfig {
                                    iterations: shadow_cap,
                                    rule: SelRule::Ucb,
                                    c: def_c,
                                    settlement: LeafSettlementMode::CfValuePuct,
                                    ..Default::default()
                                };
                                let mut sh_bs = if is_clairvoyant {
                                    // True Defender observation, FRESH independent RNG seed!
                                    let pos_d = lps[def_side]
                                        .position(dex, &mut bel_def, &obss[def_side], &mut rng_shadow)
                                        .unwrap();
                                    BlindSearch::from_observation(
                                        &pos_d,
                                        dex,
                                        sh_cfg,
                                        def_side,
                                        rng_shadow.next(),
                                    )
                                } else {
                                    // 100% ZERO-CHEATING: determinize Defender's hidden bench/sets
                                    // strictly from Attacker's OWN `bel_att` + `obss[att_side]`!
                                    let pos_a = lps[att_side]
                                        .position(dex, &mut bel_att, &obss[att_side], &mut rng_shadow)
                                        .unwrap();
                                    let mut model_b = pos_a.model().clone();
                                    model_b.set_log_enabled(false);
                                    BlindSearch::new(&model_b, dex, sh_cfg, def_side, rng_shadow.next())
                                };
                                let dist = if def_root_do {
                                    let res = sh_bs.run_root_double_oracle(
                                        dex,
                                        &bel_def,
                                        &obss[def_side],
                                        shadow_do_cfg,
                                    );
                                    res.policy
                                } else {
                                    if def_fixed {
                                        sh_bs.step(dex, &bel_def, &obss[def_side], shadow_cap);
                                    } else {
                                        step_adaptive_v4(
                                            &mut sh_bs,
                                            dex,
                                            &bel_def,
                                            &obss[def_side],
                                            shadow_cap,
                                        );
                                    }
                                    extract_search_policy_mode(&sh_bs, def_mix005).0
                                };
                                for (ch, p) in dist {
                                    *pred_map.entry(ch).or_insert(0.0) += p / (n_worlds as f64);
                                }
                            }
                            }
                            let mut pred_dist: Vec<(SearchChoice, f64)> = pred_map.into_iter().collect();
                            let psum: f64 = pred_dist.iter().map(|x| x.1).sum();
                            if psum > 1e-12 {
                                for x in &mut pred_dist {
                                    x.1 /= psum;
                                }
                            }
                            if let Some(dc) = def_choice {
                                let top_pred = pred_dist
                                    .iter()
                                    .max_by(|a, b| a.1.total_cmp(&b.1))
                                    .map(|x| x.0);
                                if top_pred == Some(dc) {
                                    pred_top1_hits += 1;
                                }
                                let p_on_actual = pred_dist
                                    .iter()
                                    .find(|&&(c, _)| c == dc)
                                    .map(|x| x.1)
                                    .unwrap_or(0.0);
                                pred_prob_sum += p_on_actual;
                            }

                            // Step 2b: Attacker runs UCB1 Best-Response forcing Defender reply ~ pred_dist!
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
                            let elig_idxs: Vec<usize> = (0..bs.actions().len())
                                .filter(|&i| elig[i])
                                .collect();
                            if elig_idxs.len() <= 1 || pred_dist.is_empty() {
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
                                    let reply = sample_dist(&pred_dist, &mut br_rng).unwrap();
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

                                    // Early stop identically to adaptive budget once BR leader is clear.
                                    if it < br_iters && it % BR_CHECK == 0 && it >= 2 * BR_CHECK {
                                        let lead = (0..k_el)
                                            .max_by_key(|&kk| br_n[kk])
                                            .unwrap();
                                        let ml = br_w[lead] / f64::from(br_n[lead].max(1));
                                        let clear = (0..k_el).all(|kk| {
                                            kk == lead
                                                || (br_n[kk] > 0
                                                    && br_n[kk] < (br_n[lead] / 8).max(4)
                                                    && ml - (br_w[kk] / f64::from(br_n[kk])) >= 0.01)
                                        });
                                        if clear && prev_lead == Some((it - BR_CHECK, lead)) {
                                            break;
                                        }
                                        prev_lead = if clear { Some((it, lead)) } else { None };
                                    }
                                }
                                let best_k = (0..k_el)
                                    .max_by(|&a, &b| {
                                        let ma = br_w[a] / f64::from(br_n[a].max(1));
                                        let mb = br_w[b] / f64::from(br_n[b].max(1));
                                        ma.total_cmp(&mb)
                                    })
                                    .unwrap();
                                let chosen_att = bs.actions()[elig_idxs[best_k]];
                                if want_trace {
                                    let active_str = |side: usize| -> String {
                                        b.active_id(side).map_or_else(
                                            || "none".to_string(),
                                            |id| {
                                                let m = &b.sides[side].roster[id.slot as usize];
                                                let hp = (100 * m.hp.max(0)) / m.maxhp.max(1);
                                                format!("{}({}%)", dex.species.get(m.species).name, hp)
                                            },
                                        )
                                    };
                                    let alive_cnt = |side: usize| -> usize { alive_count(&b, side) };
                                    let br_acts_v: Vec<Value> = (0..k_el)
                                        .map(|kk| {
                                            let ch = bs.actions()[elig_idxs[kk]];
                                            let m = br_w[kk] / f64::from(br_n[kk].max(1));
                                            json!({"act": format_choice_short(&b, dex, att_side, ch), "n": br_n[kk], "mean": r4(m)})
                                        })
                                        .collect();
                                    let pred_v: Vec<(String, f64)> = pred_dist
                                        .iter()
                                        .map(|&(ch, p)| (format_choice_short(&b, dex, def_side, ch), r4(p)))
                                        .collect();
                                    trace_rows.push(json!({
                                        "game_idx": gi,
                                        "pair_idx": pi,
                                        "att_is_p1": att_is_p1,
                                        "turn": b.turn,
                                        "def_active": active_str(def_side),
                                        "att_active": active_str(att_side),
                                        "def_alive": alive_cnt(def_side),
                                        "att_alive": alive_cnt(att_side),
                                        "def": def_trace_snap,
                                        "pred": pred_v,
                                        "att_choice": format_choice_short(&b, dex, att_side, chosen_att),
                                        "att_br_val": r4(br_w[best_k] / f64::from(br_n[best_k].max(1))),
                                        "att_br_acts": br_acts_v,
                                    }));
                                }
                                Some(chosen_att)
                            }
                        };

                        let mut joint = [None, None];
                        joint[def_side] = def_choice;
                        joint[att_side] = att_choice;
                        if b.apply_choices(dex, joint).is_err() {
                            break;
                        }
                    }

                    let p1_score = match b.outcome() {
                        Some(Outcome::P1Win) => 1.0,
                        Some(Outcome::P2Win) => 0.0,
                        _ => 0.5,
                    };
                    let att_score = if att_is_p1 { p1_score } else { 1.0 - p1_score };
                    loc.push(BrGameOut {
                        game_idx: gi,
                        pair_idx: pi,
                        att_is_p1,
                        att_score,
                        turns: b.turn,
                        turn_cap: turn_cap_hit,
                        contested_turns,
                        def_mixed_turns,
                        pred_top1_hits,
                        pred_prob_sum,
                        do_shapes,
                        do_policy_sup,
                        do_converged,
                        do_capped,
                        def_iters_sum,
                        trace_rows,
                    });
                }
                loc
            }));
        }
        let mut merged = Vec::with_capacity(total_games);
        for h in hs {
            merged.extend(h.join().unwrap());
        }
        merged
    });

    let by_idx: HashMap<usize, BrGameOut> = results.into_iter().map(|r| (r.game_idx, r)).collect();
    if let Some(ref op) = out_path {
        if let Some(parent) = op.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap();
            }
        }
        let mut f = BufWriter::new(File::create(op).unwrap());
        for pi in pair_start..total_pairs {
            for gi in [pi * 2, pi * 2 + 1] {
                let g = &by_idx[&gi];
                let row = json!({
                    "game_idx": g.game_idx,
                    "pair_idx": g.pair_idx,
                    "att_is_p1": g.att_is_p1,
                    "att_score": g.att_score,
                    "turns": g.turns,
                    "turn_cap": g.turn_cap,
                    "contested_turns": g.contested_turns,
                    "def_mixed_turns": g.def_mixed_turns,
                    "pred_top1_hits": g.pred_top1_hits,
                    "pred_prob_sum": g.pred_prob_sum,
                    "do_shapes": g.do_shapes,
                    "do_policy_sup": g.do_policy_sup,
                    "do_converged": g.do_converged,
                    "do_capped": g.do_capped,
                    "def_iters_sum": g.def_iters_sum,
                });
                serde_json::to_writer(&mut f, &row).unwrap();
                writeln!(f).unwrap();
            }
        }
        f.flush().unwrap();
    }
    if let Some(ref tp) = trace_out_path {
        if let Some(parent) = tp.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap();
            }
        }
        let mut f = BufWriter::new(File::create(tp).unwrap());
        for pi in pair_start..total_pairs {
            for gi in [pi * 2, pi * 2 + 1] {
                let g = &by_idx[&gi];
                for tr in &g.trace_rows {
                    let mut row = tr.clone();
                    row["att_score"] = json!(g.att_score);
                    serde_json::to_writer(&mut f, &row).unwrap();
                    writeln!(f).unwrap();
                }
            }
        }
        f.flush().unwrap();
    }

    let mut pair_scores = Vec::with_capacity(pairs);
    let (mut wins, mut losses, mut ties, mut ct, mut mt, mut hits) = (0usize, 0usize, 0usize, 0u64, 0u64, 0u64);
    let mut psum = 0.0f64;
    for pi in pair_start..total_pairs {
        let g0 = &by_idx[&(pi * 2)];
        let g1 = &by_idx[&(pi * 2 + 1)];
        pair_scores.push(0.5 * (g0.att_score + g1.att_score));
        for g in [g0, g1] {
            if g.att_score == 1.0 {
                wins += 1;
            } else if g.att_score == 0.0 {
                losses += 1;
            } else {
                ties += 1;
            }
            ct += u64::from(g.contested_turns);
            mt += u64::from(g.def_mixed_turns);
            hits += u64::from(g.pred_top1_hits);
            psum += g.pred_prob_sum;
        }
    }
    let (mean, lo, hi) = bootstrap_ci(&pair_scores, seed);
    let ct_f = ct.max(1) as f64;
    println!(
        "{}",
        json!({
            "cmd": "br-duel",
            "br_mode": br_mode,
            "pairs": pairs,
            "games": total_games,
            "att_wins": wins,
            "att_losses": losses,
            "ties": ties,
            "att_score": r4(mean),
            "ci95": [r4(lo), r4(hi)],
            "att_elo": (elo_diff(mean) * 10.0).round() / 10.0,
            "contested_turns": ct,
            "def_mix_rate": r4(mt as f64 / ct_f),
            "pred_top1_hit_rate": r4(hits as f64 / ct_f),
            "pred_prob_on_actual": r4(psum / ct_f),
            "wall_s": r2(t0.elapsed().as_secs_f64()),
        })
    );
}

fn format_choice_short(b: &Battle, dex: &Dex, side: usize, c: SearchChoice) -> String {
    match c {
        SearchChoice::Move(id) => dex.move_static(id).name.clone(),
        SearchChoice::Switch(pos) => {
            let s = &b.sides[side];
            let p = &s.roster[s.party[(pos - 1) as usize] as usize];
            format!("switch:{}", p.name)
        }
        SearchChoice::Pass => "pass".into(),
        SearchChoice::Team(t) => format!("team:{}{}{}", t[0], t[1], t[2]),
    }
}

fn snapshot_side_state(b: &Battle, dex: &Dex, side: usize) -> Value {
    let s = &b.sides[side];
    let active = b.active_id(side).map(|aid| {
        let p = b.poke(aid);
        let boosts: Vec<String> = p
            .boosts
            .iter()
            .zip(["Atk", "Def", "SpA", "SpD", "Spe", "Acc", "Eva"])
            .filter(|(&v, _)| v != 0)
            .map(|(&v, k)| format!("{k}{v:+}"))
            .collect();
        let vols: Vec<&str> = p.volatiles.iter().map(|&(cid, _)| dex.conds_key(cid)).collect();
        let moves: Vec<String> = p
            .move_slots
            .iter()
            .map(|m| format!("{}({}/{})", dex.move_static(m.id).name, m.pp, m.maxpp))
            .collect();
        let item = p.item.map(|it| dex.items.get(it).name.as_str()).unwrap_or("none");
        json!({
            "name": p.name.as_str(),
            "level": p.level,
            "hp": p.hp,
            "maxhp": p.maxhp,
            "hp_pct": r2(100.0 * (p.hp.max(0) as f64) / (p.maxhp.max(1) as f64)),
            "status": format!("{:?}", p.status),
            "item": item,
            "boosts": boosts,
            "volatiles": vols,
            "moves": moves,
        })
    });
    let bench: Vec<Value> = s
        .party
        .iter()
        .skip(1)
        .map(|&slot| {
            let p = &s.roster[slot as usize];
            json!({
                "name": p.name.as_str(),
                "level": p.level,
                "hp": p.hp,
                "maxhp": p.maxhp,
                "hp_pct": r2(100.0 * (p.hp.max(0) as f64) / (p.maxhp.max(1) as f64)),
                "status": format!("{:?}", p.status),
                "fainted": p.fainted,
                "item": p.item.map(|it| dex.items.get(it).name.as_str()).unwrap_or("none"),
            })
        })
        .collect();
    let sc: Vec<&str> = s.side_conditions.iter().map(|&(cid, _)| dex.conds_key(cid)).collect();
    json!({
        "alive": s.pokemon_left,
        "active": active,
        "bench": bench,
        "side_conditions": sc,
    })
}

fn run_v4_preview(
    dex: &Dex,
    b: &Battle,
    side: usize,
    lp: &mut LocalPlayer,
    bel: &mut Belief,
    obs: &mut Observer,
    rng: &mut SplitMix64,
    preview_iters: u32,
) -> (SearchChoice, Vec<Value>) {
    lp.observe(b, dex, obs).unwrap();
    bel.sync(dex, obs);
    let pos = lp.position(dex, bel, obs, rng).unwrap();
    let cfg = RmConfig {
        iterations: preview_iters,
        rule: SelRule::Ucb,
        c: 0.4,
        settlement: LeafSettlementMode::CfValuePuct,
        ..Default::default()
    };
    let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, rng.next());
    bs.prune_preview_aliases(dex);
    bs.step(dex, bel, obs, preview_iters);
    let chosen = bs.best().expect("preview choice");
    let mut top: Vec<(String, u32, f64)> = bs
        .actions()
        .iter()
        .zip(bs.visits().iter())
        .zip(bs.means().iter())
        .filter(|&((_, &v), _)| v > 0)
        .map(|((&c, &v), &m)| (format_choice_short(b, dex, side, c), v, r4(m)))
        .collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    top.truncate(5);
    let top_v: Vec<Value> = top
        .into_iter()
        .map(|(l, v, m)| json!({"choice": l, "visits": v, "mean_q": m}))
        .collect();
    (chosen, top_v)
}

/// Trace real production `policy-v4` (`720k SteppedCfPreview` + `adaptive 243k`) self-play games
/// with full per-turn board state, root action Q-values/visits, and battle log for blunder hunting.
fn run_trace_selfplay(dex: &Dex, args: &[String]) {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let catalog_path = flag("--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let games: usize = flag("--games").map_or(24, |v| v.parse().unwrap());
    let preview_iters: u32 = flag("--preview-iters").map_or(720_000, |v| v.parse().unwrap());
    let battle_cap: u32 = flag("--battle-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let seed: u64 = flag("--seed").map_or(2026112901, |v| v.parse().unwrap());
    let threads: usize = flag("--threads").map_or(10, |v| v.parse().unwrap()).max(1);
    let max_turns: u16 = flag("--max-turns").map_or(200, |v| v.parse().unwrap());
    let out_path = flag("--out").unwrap_or_else(|| "/tmp/v4_selfplay_trace.jsonl".into());

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, games, seed);
    let t0 = Instant::now();

    let cursor = AtomicUsize::new(0);
    let all_records: Vec<Value> = std::thread::scope(|s| {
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
                    let sets = [&cat_r.teams[ta].sets, &cat_r.teams[tb].sets];
                    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
                    b.set_log_enabled(true);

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

                    let mut lps = [lp0, lp1];
                    let mut obss = [obs0, obs1];
                    let mut bels = [bel0, bel1];
                    let mut rngs = [SplitMix64::new(psa), SplitMix64::new(psb)];

                    let (ch0, top0) = run_v4_preview(
                        dex, &b, 0, &mut lps[0], &mut bels[0], &mut obss[0], &mut rngs[0], preview_iters,
                    );
                    let (ch1, top1) = run_v4_preview(
                        dex, &b, 1, &mut lps[1], &mut bels[1], &mut obss[1], &mut rngs[1], preview_iters,
                    );
                    let p1_team: Vec<String> = sets[0].iter().map(|p| format!("{} L{}", p.species, p.level)).collect();
                    let p2_team: Vec<String> = sets[1].iter().map(|p| format!("{} L{}", p.species, p.level)).collect();

                    b.apply_choices(dex, [Some(ch0), Some(ch1)]).unwrap();
                    rngs = [SplitMix64::new(sp1), SplitMix64::new(sp2)];

                    let mut game_rows: Vec<Value> = Vec::new();
                    let mut step_idx = 0usize;
                    let mut prev_log_len = b.log.len();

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
                            bels[side].sync(dex, &obss[side]);
                        }

                        let p1_state = snapshot_side_state(&b, dex, 0);
                        let p2_state = snapshot_side_state(&b, dex, 1);
                        let alive = [b.sides[0].pokemon_left, b.sides[1].pokemon_left];
                        let turn_now = b.turn;

                        let mut joint = [None, None];
                        let mut step_decisions: Vec<Value> = Vec::new();

                        for side in 0..2 {
                            if !needs[side] {
                                continue;
                            }
                            let legal = b.legal_choices(dex, side);
                            if legal.len() == 1 {
                                joint[side] = Some(legal[0]);
                                continue;
                            }
                            let pos = lps[side]
                                .position(dex, &mut bels[side], &obss[side], &mut rngs[side])
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: battle_cap,
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs = BlindSearch::from_observation(
                                &pos,
                                dex,
                                cfg,
                                side,
                                rngs[side].next(),
                            );
                            let done_iters = step_adaptive_v4(
                                &mut bs,
                                dex,
                                &bels[side],
                                &obss[side],
                                battle_cap,
                            );
                            let (_, is_mix) = extract_search_policy(&bs);
                            let chosen = bs.best().unwrap_or(legal[0]);
                            joint[side] = Some(chosen);

                            let (elig, _) = bs.root_policy_evidence();
                            let acts = bs.actions();
                            let visits = bs.visits();
                            let means = bs.means();
                            let mut act_rows: Vec<(usize, Value)> = (0..acts.len())
                                .map(|i| {
                                    (
                                        visits[i] as usize,
                                        json!({
                                            "label": format_choice_short(&b, dex, side, acts[i]),
                                            "visits": visits[i],
                                            "mean_q": r4(means[i]),
                                            "eligible": elig[i],
                                        }),
                                    )
                                })
                                .collect();
                            act_rows.sort_by(|a, b| b.0.cmp(&a.0));
                            let chosen_idx = acts.iter().position(|&c| c == chosen).unwrap_or(0);
                            let best_q = (0..acts.len())
                                .filter(|&i| elig[i] && visits[i] > 0)
                                .map(|i| means[i])
                                .fold(f64::NEG_INFINITY, f64::max);
                            let chosen_q = means[chosen_idx];
                            let revealed_opp: Vec<Value> = obss[side]
                                .mons()
                                .iter()
                                .filter(|m| m.appeared)
                                .map(|m| {
                                    let rms: Vec<&str> = m
                                        .revealed_moves
                                        .iter()
                                        .map(|&id| dex.move_static(id).name.as_str())
                                        .collect();
                                    json!({"name": m.name, "revealed_moves": rms})
                                })
                                .collect();

                            step_decisions.push(json!({
                                "side": side,
                                "forced_switch": !needs[1 - side],
                                "chosen": format_choice_short(&b, dex, side, chosen),
                                "chosen_q": r4(chosen_q),
                                "best_q": r4(if best_q.is_finite() { best_q } else { chosen_q }),
                                "is_mixed": is_mix,
                                "iters": done_iters,
                                "actions": act_rows.into_iter().map(|x| x.1).collect::<Vec<_>>(),
                                "revealed_opp": revealed_opp,
                            }));
                        }

                        let p1_ch_lbl = joint[0].map(|c| format_choice_short(&b, dex, 0, c));
                        let p2_ch_lbl = joint[1].map(|c| format_choice_short(&b, dex, 1, c));
                        if b.apply_choices(dex, joint).is_err() {
                            break;
                        }
                        let new_log: Vec<String> = b.log[prev_log_len..]
                            .iter()
                            .filter(|l| !l.starts_with("|split|"))
                            .cloned()
                            .collect();
                        prev_log_len = b.log.len();

                        for mut dec in step_decisions {
                            dec["game_idx"] = json!(gi);
                            dec["step_idx"] = json!(step_idx);
                            dec["turn"] = json!(turn_now);
                            dec["alive"] = json!(alive);
                            dec["p1_state"] = p1_state.clone();
                            dec["p2_state"] = p2_state.clone();
                            dec["p1_choice"] = json!(p1_ch_lbl);
                            dec["p2_choice"] = json!(p2_ch_lbl);
                            dec["turn_log"] = json!(new_log);
                            game_rows.push(dec);
                        }
                        step_idx += 1;
                    }

                    let outcome_str = match b.outcome() {
                        Some(Outcome::P1Win) => "P1Win",
                        Some(Outcome::P2Win) => "P2Win",
                        _ => "Tie",
                    };
                    let header = json!({
                        "record_type": "game_summary",
                        "game_idx": gi,
                        "team_a": ta,
                        "team_b": tb,
                        "p1_team": p1_team,
                        "p2_team": p2_team,
                        "p1_pick": format_choice_short(&b, dex, 0, ch0),
                        "p2_pick": format_choice_short(&b, dex, 1, ch1),
                        "p1_preview_top": top0,
                        "p2_preview_top": top1,
                        "outcome": outcome_str,
                        "turns": b.turn,
                    });
                    loc.push(header);
                    for mut r in game_rows {
                        r["record_type"] = json!("decision");
                        r["outcome"] = json!(outcome_str);
                        loc.push(r);
                    }
                }
                loc
            }));
        }
        let mut merged = Vec::new();
        for h in hs {
            merged.extend(h.join().unwrap());
        }
        merged
    });

    let mut f = BufWriter::new(File::create(&out_path).unwrap());
    let mut n_dec = 0usize;
    for r in &all_records {
        if r["record_type"] == "decision" {
            n_dec += 1;
        }
        serde_json::to_writer(&mut f, r).unwrap();
        writeln!(f).unwrap();
    }
    f.flush().unwrap();
    println!(
        "{}",
        json!({
            "cmd": "trace-selfplay",
            "games": games,
            "decisions": n_dec,
            "out": out_path,
            "wall_s": r2(t0.elapsed().as_secs_f64()),
        })
    );
}

fn parse_choice_label(b: &mut Battle, dex: &Dex, side: usize, label: &str) -> SearchChoice {
    if let Some(rest) = label.strip_prefix("team:") {
        let bs = rest.as_bytes();
        return SearchChoice::Team([bs[0] - b'0', bs[1] - b'0', bs[2] - b'0']);
    }
    for c in b.legal_choices(dex, side) {
        if format_choice_short(b, dex, side, c) == label {
            return c;
        }
    }
    panic!("could not match choice label {label:?} on side {side} turn {}", b.turn);
}

/// Exact paired counterfactual continuation test on any single `(game_idx, step_idx, side)`
/// from `trace-selfplay`, testing EVERY legal move under CRN `policy-v4` self-play continuations!
fn run_fork_check(dex: &Dex, args: &[String]) {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let catalog_path = flag("--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let trace_path = flag("--trace");
    let game_idx: usize = flag("--game-idx").expect("--game-idx required").parse().unwrap();
    let target_step: usize = flag("--step-idx").expect("--step-idx required").parse().unwrap();
    let target_side: usize = flag("--side").expect("--side required").parse().unwrap();
    let preview_iters: u32 = flag("--preview-iters").map_or(720_000, |v| v.parse().unwrap());
    let battle_cap: u32 = flag("--battle-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let cont_cap: u32 = flag("--cont-cap").map_or(27_000, |v| v.parse().unwrap());
    let trials: usize = flag("--trials").map_or(64, |v| v.parse().unwrap());
    let seed: u64 = flag("--seed").map_or(2026112901, |v| v.parse().unwrap());
    let threads: usize = flag("--threads").map_or(10, |v| v.parse().unwrap()).max(1);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, game_idx + 1, seed);
    let t0 = Instant::now();

    let (ta, tb, ref bseed, psa, psb, sp1, sp2) = scheds[game_idx];
    let sets = [&catalog.teams[ta].sets, &catalog.teams[tb].sets];
    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
    b.set_log_enabled(true);

    let (mut lp0, mut obs0) = LocalPlayer::new_with_own_sets(&b, dex, 0, sets[0].clone()).unwrap();
    let (mut lp1, mut obs1) = LocalPlayer::new_with_own_sets(&b, dex, 1, sets[1].clone()).unwrap();
    lp0.observe(&b, dex, &mut obs0).unwrap();
    lp1.observe(&b, dex, &mut obs1).unwrap();
    let mut bel0 = Belief::new(dex, &pool, &obs0);
    let mut bel1 = Belief::new(dex, &pool, &obs1);
    bel0.sync(dex, &obs0);
    bel1.sync(dex, &obs1);

    let mut lps = [lp0, lp1];
    let mut obss = [obs0, obs1];
    let mut bels = [bel0, bel1];
    let mut rngs = [SplitMix64::new(psa), SplitMix64::new(psb)];

    let mut history: Vec<[Option<SearchChoice>; 2]> = Vec::new();
    let mut chosen_at_target = None;
    let mut opp_choice_at_target = None;

    if let Some(ref tp) = trace_path {
        let txt = std::fs::read_to_string(tp).unwrap();
        let mut gsum: Option<Value> = None;
        let mut by_step: HashMap<usize, [Option<String>; 2]> = HashMap::new();
        for line in txt.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(line).unwrap();
            if v["game_idx"].as_u64() != Some(game_idx as u64) {
                continue;
            }
            if v["record_type"] == "game_summary" {
                gsum = Some(v);
            } else if v["record_type"] == "decision" {
                let si = v["step_idx"].as_u64().unwrap() as usize;
                let sd = v["side"].as_u64().unwrap() as usize;
                let ch = v["chosen"].as_str().map(|s| s.to_string());
                by_step.entry(si).or_insert([None, None])[sd] = ch;
            }
        }
        let gs = gsum.expect("game_summary not found in trace");
        let ch0 = parse_choice_label(&mut b, dex, 0, gs["p1_pick"].as_str().unwrap());
        let ch1 = parse_choice_label(&mut b, dex, 1, gs["p2_pick"].as_str().unwrap());
        history.push([Some(ch0), Some(ch1)]);
        b.apply_choices(dex, [Some(ch0), Some(ch1)]).unwrap();
        for step_idx in 0..=target_step {
            for side in 0..2 {
                lps[side].observe(&b, dex, &mut obss[side]).unwrap();
                bels[side].sync(dex, &obss[side]);
            }
            let needs = b.needs_choice();
            let mut joint = [None, None];
            let rec = by_step.get(&step_idx);
            for side in 0..2 {
                if !needs[side] {
                    continue;
                }
                if let Some(lbl) = rec.and_then(|r| r[side].as_deref()) {
                    joint[side] = Some(parse_choice_label(&mut b, dex, side, lbl));
                } else {
                    let lg = b.legal_choices(dex, side);
                    assert_eq!(lg.len(), 1, "missing non-trivial step {step_idx} side {side} in trace");
                    joint[side] = Some(lg[0]);
                }
            }
            if step_idx == target_step {
                chosen_at_target = joint[target_side];
                opp_choice_at_target = joint[1 - target_side];
                break;
            }
            history.push(joint);
            b.apply_choices(dex, joint).unwrap();
        }
    } else {
        let (ch0, _) = run_v4_preview(
            dex, &b, 0, &mut lps[0], &mut bels[0], &mut obss[0], &mut rngs[0], preview_iters,
        );
        let (ch1, _) = run_v4_preview(
            dex, &b, 1, &mut lps[1], &mut bels[1], &mut obss[1], &mut rngs[1], preview_iters,
        );
        history.push([Some(ch0), Some(ch1)]);
        b.apply_choices(dex, [Some(ch0), Some(ch1)]).unwrap();
        rngs = [SplitMix64::new(sp1), SplitMix64::new(sp2)];

        let mut step_idx = 0usize;
        loop {
            if b.outcome().is_some() {
                panic!("game ended before step {target_step}");
            }
            let needs = b.needs_choice();
            for side in 0..2 {
                lps[side].observe(&b, dex, &mut obss[side]).unwrap();
                bels[side].sync(dex, &obss[side]);
            }
            if step_idx == target_step {
                for side in 0..2 {
                    if !needs[side] {
                        continue;
                    }
                    let legal = b.legal_choices(dex, side);
                    let ch = if legal.len() == 1 {
                        legal[0]
                    } else {
                        let pos = lps[side]
                            .position(dex, &mut bels[side], &obss[side], &mut rngs[side])
                            .unwrap();
                        let cfg = RmConfig {
                            iterations: battle_cap,
                            rule: SelRule::Ucb,
                            c: 0.4,
                            settlement: LeafSettlementMode::CfValuePuct,
                            ..Default::default()
                        };
                        let mut bs =
                            BlindSearch::from_observation(&pos, dex, cfg, side, rngs[side].next());
                        step_adaptive_v4(&mut bs, dex, &bels[side], &obss[side], battle_cap);
                        bs.best().unwrap_or(legal[0])
                    };
                    if side == target_side {
                        chosen_at_target = Some(ch);
                    } else {
                        opp_choice_at_target = Some(ch);
                    }
                }
                break;
            }
            let mut joint = [None, None];
            for side in 0..2 {
                if !needs[side] {
                    continue;
                }
                let legal = b.legal_choices(dex, side);
                if legal.len() == 1 {
                    joint[side] = Some(legal[0]);
                } else {
                    let pos = lps[side]
                        .position(dex, &mut bels[side], &obss[side], &mut rngs[side])
                        .unwrap();
                    let cfg = RmConfig {
                        iterations: battle_cap,
                        rule: SelRule::Ucb,
                        c: 0.4,
                        settlement: LeafSettlementMode::CfValuePuct,
                        ..Default::default()
                    };
                    let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, rngs[side].next());
                    step_adaptive_v4(&mut bs, dex, &bels[side], &obss[side], battle_cap);
                    joint[side] = Some(bs.best().unwrap_or(legal[0]));
                }
            }
            history.push(joint);
            b.apply_choices(dex, joint).unwrap();
            step_idx += 1;
        }
    }

    let arms = b.legal_choices(dex, target_side);
    let chosen_ch = chosen_at_target.expect("target_side did not need choice at step");
    let opp_side = 1 - target_side;
    let opp_needs = b.needs_choice()[opp_side];
    let arm_labels: Vec<String> = arms
        .iter()
        .map(|&c| format_choice_short(&b, dex, target_side, c))
        .collect();
    let target_turn = b.turn;
    let opp_orig_label = opp_choice_at_target.map(|c| format_choice_short(&b, dex, opp_side, c));

    let rebuild_at_target = || -> (Battle, [LocalPlayer; 2], [Observer; 2], [Belief; 2]) {
        let mut sim = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
        sim.set_log_enabled(true);
        let (mut lp0, mut obs0) =
            LocalPlayer::new_with_own_sets(&sim, dex, 0, sets[0].clone()).unwrap();
        let (mut lp1, mut obs1) =
            LocalPlayer::new_with_own_sets(&sim, dex, 1, sets[1].clone()).unwrap();
        lp0.observe(&sim, dex, &mut obs0).unwrap();
        lp1.observe(&sim, dex, &mut obs1).unwrap();
        let mut bel0 = Belief::new(dex, &pool, &obs0);
        let mut bel1 = Belief::new(dex, &pool, &obs1);
        bel0.sync(dex, &obs0);
        bel1.sync(dex, &obs1);
        let mut rlps = [lp0, lp1];
        let mut robss = [obs0, obs1];
        let mut rbels = [bel0, bel1];
        for &jt in &history {
            sim.apply_choices(dex, jt).unwrap();
            for side in 0..2 {
                rlps[side].observe(&sim, dex, &mut robss[side]).unwrap();
                rbels[side].sync(dex, &robss[side]);
            }
        }
        (sim, rlps, robss, rbels)
    };

    let cursor = AtomicUsize::new(0);
    let trial_scores: Vec<Vec<f64>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(trials).max(1) {
            let (arms_r, cur_r, rb) = (&arms, &cursor, &rebuild_at_target);
            hs.push(s.spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let ti = cur_r.fetch_add(1, Ordering::Relaxed);
                    if ti >= trials {
                        break;
                    }
                    let mut trng = SplitMix64::new(
                        seed.wrapping_add((game_idx as u64) * 1_000_003)
                            .wrapping_add((target_step as u64) * 10_007)
                            .wrapping_add((ti as u64) * 0x9E37_79B9_7F4A_7C15),
                    );
                    let prng_seed = trng.next();
                    let s0_base = trng.next();
                    let s1_base = trng.next();

                    // Opponent's simultaneous move at `target_step` (independent of `target_side`'s arm!).
                    let opp_first = if !opp_needs {
                        None
                    } else {
                        let (mut sim0, mut slps0, sobss0, mut sbels0) = rb();
                        let olegal = sim0.legal_choices(dex, opp_side);
                        if olegal.len() == 1 {
                            Some(olegal[0])
                        } else {
                            let mut orng = SplitMix64::new(if opp_side == 0 { s0_base } else { s1_base });
                            let pos = slps0[opp_side]
                                .position(dex, &mut sbels0[opp_side], &sobss0[opp_side], &mut orng)
                                .unwrap();
                            let cfg = RmConfig {
                                iterations: cont_cap,
                                rule: SelRule::Ucb,
                                c: 0.4,
                                settlement: LeafSettlementMode::CfValuePuct,
                                ..Default::default()
                            };
                            let mut bs =
                                BlindSearch::from_observation(&pos, dex, cfg, opp_side, orng.next());
                            step_adaptive_v4(&mut bs, dex, &sbels0[opp_side], &sobss0[opp_side], cont_cap);
                            Some(bs.best().unwrap_or(olegal[0]))
                        }
                    };

                    let mut scores = Vec::with_capacity(arms_r.len());
                    for &arm in arms_r {
                        let (mut sim, mut slps, mut sobss, mut sbels) = rb();
                        sim.prng = nc2000_engine::prng::BattleRng::seeded(
                            nc2000_engine::prng::Prng::new(prng_seed),
                        );
                        let mut srngs = [
                            SplitMix64::new(s0_base ^ 0xA5A5_5A5A),
                            SplitMix64::new(s1_base ^ 0x5A5A_A5A5),
                        ];

                        let mut first_joint = [None, None];
                        first_joint[target_side] = Some(arm);
                        first_joint[opp_side] = opp_first;
                        if sim.apply_choices(dex, first_joint).is_ok() {
                            while sim.outcome().is_none() && sim.turn < 250 {
                                let ns = sim.needs_choice();
                                if !ns[0] && !ns[1] {
                                    break;
                                }
                                for side in 0..2 {
                                    slps[side].observe(&sim, dex, &mut sobss[side]).unwrap();
                                    sbels[side].sync(dex, &sobss[side]);
                                }
                                let mut jt = [None, None];
                                for side in 0..2 {
                                    if !ns[side] {
                                        continue;
                                    }
                                    let lg = sim.legal_choices(dex, side);
                                    if lg.len() == 1 {
                                        jt[side] = Some(lg[0]);
                                    } else {
                                        let pos = slps[side]
                                            .position(dex, &mut sbels[side], &sobss[side], &mut srngs[side])
                                            .unwrap();
                                        let cfg = RmConfig {
                                            iterations: cont_cap,
                                            rule: SelRule::Ucb,
                                            c: 0.4,
                                            settlement: LeafSettlementMode::CfValuePuct,
                                            ..Default::default()
                                        };
                                        let mut bs = BlindSearch::from_observation(
                                            &pos,
                                            dex,
                                            cfg,
                                            side,
                                            srngs[side].next(),
                                        );
                                        step_adaptive_v4(
                                            &mut bs,
                                            dex,
                                            &sbels[side],
                                            &sobss[side],
                                            cont_cap,
                                        );
                                        jt[side] = Some(bs.best().unwrap_or(lg[0]));
                                    }
                                }
                                if sim.apply_choices(dex, jt).is_err() {
                                    break;
                                }
                            }
                        }
                        let p1s = match sim.outcome() {
                            Some(Outcome::P1Win) => 1.0,
                            Some(Outcome::P2Win) => 0.0,
                            _ => 0.5,
                        };
                        scores.push(if target_side == 0 { p1s } else { 1.0 - p1s });
                    }
                    loc.push(scores);
                }
                loc
            }));
        }
        let mut all = Vec::with_capacity(trials);
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all
    });

    let chosen_idx = arms.iter().position(|&c| c == chosen_ch).unwrap_or(0);
    let mut arm_stats = Vec::new();
    for i in 0..arms.len() {
        let xs: Vec<f64> = trial_scores.iter().map(|row| row[i]).collect();
        let mean = xs.iter().sum::<f64>() / (trials as f64);
        let diffs: Vec<f64> = trial_scores.iter().map(|row| row[i] - row[chosen_idx]).collect();
        let dm = diffs.iter().sum::<f64>() / (trials as f64);
        let dvar = diffs.iter().map(|&d| (d - dm).powi(2)).sum::<f64>() / ((trials.max(2) - 1) as f64);
        let dse = (dvar / (trials as f64)).sqrt();
        let z = if dse > 1e-9 { dm / dse } else { 0.0 };
        arm_stats.push(json!({
            "arm": arm_labels[i],
            "is_chosen": i == chosen_idx,
            "win_rate": r4(mean),
            "delta_vs_chosen": r4(dm),
            "se_delta": r4(dse),
            "z": r2(z),
        }));
    }
    arm_stats.sort_by(|a, b| {
        b["win_rate"]
            .as_f64()
            .unwrap()
            .total_cmp(&a["win_rate"].as_f64().unwrap())
    });
    println!(
        "{}",
        json!({
            "cmd": "fork-check",
            "game_idx": game_idx,
            "step_idx": target_step,
            "turn": target_turn,
            "side": target_side,
            "chosen": arm_labels[chosen_idx],
            "opp_orig": opp_orig_label,
            "trials": trials,
            "cont_cap": cont_cap,
            "arms": arm_stats,
            "wall_s": r2(t0.elapsed().as_secs_f64()),
        })
    );
}

/// X-ray diagnostic for a single `(game_idx, step_idx, side)` from `trace-selfplay`:
/// prints the exact `BlindSearch` root matrix `(own, opp_reply) -> (n, mean)` and
/// `bayesian_equilibrium()` (`pure_guarantees`, `action_values`, `policy`, `override_value`).
fn run_inspect_root(dex: &Dex, args: &[String]) {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let catalog_path = flag("--catalog").unwrap_or_else(|| "data/team-pool-v4/team-pool.json".into());
    let trace_path = flag("--trace").expect("--trace required");
    let game_idx: usize = flag("--game-idx").expect("--game-idx required").parse().unwrap();
    let target_step: usize = flag("--step-idx").expect("--step-idx required").parse().unwrap();
    let target_side: usize = flag("--side").expect("--side required").parse().unwrap();
    let battle_cap: u32 = flag("--battle-cap").map_or(BATTLE_CAP, |v| v.parse().unwrap());
    let seed: u64 = flag("--seed").map_or(2026112901, |v| v.parse().unwrap());

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, game_idx + 1, seed);
    let (ta, tb, ref bseed, _, _, sp1, sp2) = scheds[game_idx];
    let sets = [&catalog.teams[ta].sets, &catalog.teams[tb].sets];
    let mut b = Battle::from_fixture(dex, bseed, sets[0], sets[1]).unwrap();
    b.set_log_enabled(true);

    let (mut lp0, mut obs0) = LocalPlayer::new_with_own_sets(&b, dex, 0, sets[0].clone()).unwrap();
    let (mut lp1, mut obs1) = LocalPlayer::new_with_own_sets(&b, dex, 1, sets[1].clone()).unwrap();
    lp0.observe(&b, dex, &mut obs0).unwrap();
    lp1.observe(&b, dex, &mut obs1).unwrap();
    let mut bel0 = Belief::new(dex, &pool, &obs0);
    let mut bel1 = Belief::new(dex, &pool, &obs1);
    bel0.sync(dex, &obs0);
    bel1.sync(dex, &obs1);
    let mut lps = [lp0, lp1];
    let mut obss = [obs0, obs1];
    let mut bels = [bel0, bel1];

    let txt = std::fs::read_to_string(&trace_path).unwrap();
    let mut gsum: Option<Value> = None;
    let mut by_step: HashMap<usize, [Option<String>; 2]> = HashMap::new();
    for line in txt.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).unwrap();
        if v["game_idx"].as_u64() != Some(game_idx as u64) {
            continue;
        }
        if v["record_type"] == "game_summary" {
            gsum = Some(v);
        } else if v["record_type"] == "decision" {
            let si = v["step_idx"].as_u64().unwrap() as usize;
            let sd = v["side"].as_u64().unwrap() as usize;
            by_step.entry(si).or_insert([None, None])[sd] =
                v["chosen"].as_str().map(|s| s.to_string());
        }
    }
    let gs = gsum.expect("game_summary not found");
    let ch0 = parse_choice_label(&mut b, dex, 0, gs["p1_pick"].as_str().unwrap());
    let ch1 = parse_choice_label(&mut b, dex, 1, gs["p2_pick"].as_str().unwrap());
    b.apply_choices(dex, [Some(ch0), Some(ch1)]).unwrap();
    for step_idx in 0..=target_step {
        for side in 0..2 {
            lps[side].observe(&b, dex, &mut obss[side]).unwrap();
            bels[side].sync(dex, &obss[side]);
        }
        if step_idx == target_step {
            break;
        }
        let needs = b.needs_choice();
        let mut joint = [None, None];
        let rec = by_step.get(&step_idx);
        for side in 0..2 {
            if !needs[side] {
                continue;
            }
            if let Some(lbl) = rec.and_then(|r| r[side].as_deref()) {
                joint[side] = Some(parse_choice_label(&mut b, dex, side, lbl));
            } else {
                joint[side] = Some(b.legal_choices(dex, side)[0]);
            }
        }
        b.apply_choices(dex, joint).unwrap();
    }

    let mut rng = SplitMix64::new(if target_side == 0 { sp1 } else { sp2 } ^ (target_step as u64));
    let pos = lps[target_side]
        .position(dex, &mut bels[target_side], &obss[target_side], &mut rng)
        .unwrap();
    let cfg = RmConfig {
        iterations: battle_cap,
        rule: SelRule::Ucb,
        c: 0.4,
        settlement: LeafSettlementMode::CfValuePuct,
        ..Default::default()
    };
    let mut bs = BlindSearch::from_observation(&pos, dex, cfg, target_side, rng.next());
    let done = step_adaptive_v4(&mut bs, dex, &bels[target_side], &obss[target_side], battle_cap);
    let chosen = bs.best().unwrap();
    let acts: Vec<String> = bs
        .actions()
        .iter()
        .map(|&c| format_choice_short(&b, dex, target_side, c))
        .collect();
    let opp_side = 1 - target_side;
    let mut mat_rows: Vec<Value> = bs
        .root_matrix()
        .into_iter()
        .filter(|&(_, _, n, _)| n >= 50)
        .map(|(oi, rc, n, m)| {
            let rlbl = match rc {
                SearchChoice::Move(id) => dex.move_static(id).name.clone(),
                SearchChoice::Switch(pos) => format!("switch#{pos}"),
                SearchChoice::Pass => "pass".into(),
                SearchChoice::Team(t) => format!("team:{}{}{}", t[0], t[1], t[2]),
            };
            json!({"own": acts[oi], "opp": rlbl, "n": n, "mean": r4(m)})
        })
        .collect();
    mat_rows.sort_by(|a, b| b["n"].as_u64().cmp(&a["n"].as_u64()));
    let eq = bs.bayesian_equilibrium().map(|e| {
        json!({
            "policy": acts.iter().zip(e.policy.iter()).map(|(a, &p)| (a.clone(), r4(p))).collect::<Vec<_>>(),
            "pure_guarantees": acts.iter().zip(e.pure_guarantees.iter()).map(|(a, &p)| (a.clone(), r4(p))).collect::<Vec<_>>(),
            "action_values": acts.iter().zip(e.action_values.iter()).map(|(a, &p)| (a.clone(), r4(p))).collect::<Vec<_>>(),
            "eq_val": r4(e.equilibrium_value),
            "override_val": r4(e.override_value),
            "best_pure": acts[e.best_pure_action],
            "best_pure_val": r4(e.best_pure_value),
        })
    });
    let summary_acts: Vec<Value> = acts
        .iter()
        .enumerate()
        .map(|(i, a)| json!({"act": a, "n": bs.visits()[i], "mean": r4(bs.means()[i])}))
        .collect();
    println!(
        "{}",
        json!({
            "cmd": "inspect-root",
            "game_idx": game_idx,
            "step_idx": target_step,
            "turn": b.turn,
            "side": target_side,
            "opp_side": opp_side,
            "done": done,
            "chosen": format_choice_short(&b, dex, target_side, chosen),
            "acts": summary_acts,
            "eq": eq,
            "matrix_top": mat_rows.into_iter().take(24).collect::<Vec<_>>(),
        })
    );
}

fn dispatch_subcmd(dex: &Dex, args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        Some("duel") => run_duel(dex, &args[1..]),
        Some("endgame-audit") => run_endgame_audit(dex, &args[1..]),
        Some("br-duel") => run_br_duel(dex, &args[1..]),
        Some("trace-selfplay") => run_trace_selfplay(dex, &args[1..]),
        Some("fork-check") => run_fork_check(dex, &args[1..]),
        Some("inspect-root") => run_inspect_root(dex, &args[1..]),
        other => panic!(
            "unknown subcommand {:?} (expected duel | endgame-audit | br-duel | trace-selfplay | fork-check | inspect-root | run-spec)",
            other
        ),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dex = load_dex();
    if args.first().map(|s| s.as_str()) == Some("run-spec") {
        let spec_path = args.get(1).expect("run-spec requires <spec.json>");
        let txt = std::fs::read_to_string(spec_path)
            .unwrap_or_else(|e| panic!("read spec {spec_path}: {e}"));
        let v: Value = serde_json::from_str(&txt).unwrap();
        let mut full: Vec<String> = v["args"]
            .as_array()
            .expect("spec.args array")
            .iter()
            .map(|x| x.as_str().expect("arg str").to_string())
            .collect();
        full.extend_from_slice(&args[2..]);
        dispatch_subcmd(&dex, &full);
    } else {
        dispatch_subcmd(&dex, &args);
    }
}
