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
use nc2000_bot::nash_oracle::{NashOracle, NashOracleConfig, NashTree, NashTreeConfig};
use nc2000_bot::observe::Observer;
use nc2000_bot::player_state::LocalPlayer;
use nc2000_bot::preview::{action_index, load_meta_pool, preview_actions, MetaPool};
use nc2000_bot::smmcts::{RmConfig, SelRule};
use nc2000_bot::SplitMix64;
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

#[derive(Clone, Debug)]
enum ArmSpec {
    Oracle(NashOracleConfig),
    Tree(NashTreeConfig),
    RootDo { cap: u32, blind: bool },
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
        }
    } else if let Some(rest) = spec.strip_prefix("root-do-blind:") {
        ArmSpec::RootDo {
            cap: rest.parse().expect("bad root-do-blind cap"),
            blind: true,
        }
    } else {
        panic!("unknown arm spec {spec:?} (expected oracle:D[,opts] | tree:ITERS[,opts] | root-do:CAP | root-do-blind:CAP)");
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

fn compute_shared_preview_triple(
    dex: &Dex,
    b: &Battle,
    side: usize,
    own_sets: &[PokemonSet],
    pool: &Arc<MetaPool>,
    iters: u32,
    seed: u64,
) -> [u8; 3] {
    let mut rng = SplitMix64::new(seed);
    let (mut lp, mut obs) = LocalPlayer::new_with_own_sets(b, dex, side, own_sets.to_vec()).unwrap();
    lp.observe(b, dex, &mut obs).unwrap();
    let mut bel = Belief::new(dex, pool, &obs);
    bel.sync(dex, &obs);
    let pos = lp.position(dex, &mut bel, &obs, &mut rng).unwrap();
    let cfg = RmConfig {
        iterations: iters,
        rule: SelRule::Ucb,
        c: 0.4,
        settlement: LeafSettlementMode::CfValuePuct,
        ..Default::default()
    };
    let mut bs = BlindSearch::from_observation(&pos, dex, cfg, side, rng.next());
    bs.step(dex, &bel, &obs, iters);
    match bs.best() {
        Some(SearchChoice::Team(t)) => t,
        _ => [1, 2, 3],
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
        obs: &Observer,
        seed: u64,
    ) -> Self {
        let is_blind = matches!(spec, ArmSpec::RootDo { blind: true, .. });
        let bel = if is_blind {
            let mut bb = Belief::new(dex, pool, obs);
            bb.sync(dex, obs);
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
        if legal.len() <= 1 {
            return (legal[0], vec![(legal[0], 1.0)]);
        }
        let is_blind = matches!(self.spec, ArmSpec::RootDo { blind: true, .. });
        self.bel.sync(dex, obs);
        if !is_blind {
            if let Some(op) = one_hot_preview_policy(opp_pick) {
                self.bel.condition_canonical_pick_policy(&op, 0.0, obs);
            }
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
    let seed: u64 = flag_val(args, "--seed").map_or(2026120201, |v| v.parse().unwrap());
    let threads: usize = flag_val(args, "--threads").map_or(8, |v| v.parse().unwrap()).max(1);
    let max_turns: u16 = flag_val(args, "--max-turns").map_or(250, |v| v.parse().unwrap());
    let out_path = flag_val(args, "--out").map(PathBuf::from);

    let root = repo_root();
    let pool = Arc::new(load_meta_pool(&root.join("data/belief-pool-v3/belief-pool.json")));
    let total_pairs = pair_start + pairs;
    let (catalog, scheds) = load_catalog_and_schedule(&catalog_path, total_pairs, seed);
    let t0 = Instant::now();

    // Precompute shared previews once per pair.
    let prev_cursor = AtomicUsize::new(0);
    let previews: Vec<([u8; 3], [u8; 3])> = std::thread::scope(|s| {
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
                    loc.push((k, (pa, pb)));
                }
                loc
            }));
        }
        let mut out = vec![([1, 2, 3], [1, 2, 3]); pairs];
        for h in hs {
            for (k, v) in h.join().unwrap() {
                out[k] = v;
            }
        }
        out
    });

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
                    let (pa, pb) = prev_r[k];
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

                    let mut rt_a = PlayerRuntime::new(
                        aa.clone(),
                        dex,
                        pool_r,
                        sets[b_side],
                        picks[b_side],
                        if a_side == 0 { &obs0 } else { &obs1 },
                        if a_side == 0 { sp1 } else { sp2 },
                    );
                    let mut rt_b = PlayerRuntime::new(
                        ab.clone(),
                        dex,
                        pool_r,
                        sets[a_side],
                        picks[a_side],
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
    let previews: Vec<([u8; 3], [u8; 3])> = std::thread::scope(|s| {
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
                    loc.push((k, (pa, pb)));
                }
                loc
            }));
        }
        let mut out = vec![([1, 2, 3], [1, 2, 3]); pairs];
        for h in hs {
            for (k, v) in h.join().unwrap() {
                out[k] = v;
            }
        }
        out
    });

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
                    let (pa, pb) = prev_r[k];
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

                    let mut rt_def = PlayerRuntime::new(
                        ds.clone(),
                        dex,
                        pool_r,
                        sets[att_side],
                        picks[att_side],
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dex = load_dex();
    match args.first().map(|s| s.as_str()) {
        Some("duel") => run_duel(&dex, &args[1..]),
        Some("br-duel") => run_br_duel(&dex, &args[1..]),
        Some("audit") => run_audit(&dex, &args[1..]),
        other => {
            panic!("unknown subcommand {other:?} (expected duel | br-duel | audit)");
        }
    }
}
