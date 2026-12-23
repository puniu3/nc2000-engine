//! Root double-oracle regression tests. Real battles exercise the public APIs.
//! Deterministic matrix games below isolate the controller and its confidence gates.
use gen2_castle_bot::{
    bayesian_lp,
    endgame_root::{reply_risk_and_mistake_ev, SimEndSummary},
    nash, search_open_is_duct, search_worlds_is_duct, EndgameDecisionInfo, EndgameRegime,
    EndgameRootStats, IsDuctConfig, IsDuctRootDoSession, LeafKind, RootDoConfig, RootDoResult,
    SearchResult, WorldParticle, WorldSet,
};
use gen2_castle_engine::{
    dex_data::{move_from_name, species_from_name, ITEM_NONE, TYPE_DARK},
    legal_actions, Action, BattleState, BattleStatic, MonStatic, Phase, Winner,
};

const SEED: u64 = 0xba5e_94a1;
const SLICES: &[&[u32]] = &[
    &[1],
    &[17],
    &[512],
    &[7777],
    &[u32::MAX],
    &[17, 1, 512, 7777, u32::MAX],
];

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x:?} != {y:?}");
}

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

macro_rules! same_fields {
    ($a:ident, $b:ident, $($field:ident),+ $(,)?) => {
        $(assert_eq!($a.$field, $b.$field, stringify!($field));)+
    }
}

// Both the public session and the controller harness return these fields.
macro_rules! same_decision {
    ($a:ident, $b:ident) => {{
        same_fields!(
            $a,
            $b,
            chosen_idx,
            chosen_action,
            total_iters,
            phase_reached,
            is_mix,
            support_a,
            max_support_b,
            policy_support,
            do_rounds,
            converged
        );
        assert_eq!(bits(&$a.policy), bits(&$b.policy));
        assert_eq!($a.eq_val.to_bits(), $b.eq_val.to_bits());
        assert_eq!($a.pure1_val.to_bits(), $b.pure1_val.to_bits());
        assert_eq!($a.pure2_val.to_bits(), $b.pure2_val.to_bits());
    }};
}

fn same_search(a: &SearchResult, b: &SearchResult) {
    // Thread pool telemetry is process-global and can change during concurrent tests.
    same_fields!(
        a,
        b,
        own_actions,
        chosen_action,
        nodes_expanded,
        total_nodes,
        waves,
        max_depth_reached,
        leaf_evals,
        depth_exp_counts,
        used_bound_solver,
        cert_hits
    );
    assert_eq!(bits(&a.policy), bits(&b.policy));
    assert_eq!(bits(&a.play_policy), bits(&b.play_policy));
    assert_eq!(bits(&a.action_q), bits(&b.action_q));
    assert_eq!(bits(&a.action_security), bits(&b.action_security));
    assert_eq!(
        bits(&[a.value, a.v_lo, a.v_hi]),
        bits(&[b.value, b.v_lo, b.v_hi])
    );
}

fn mon(species: &str, speed: u16, moves: &[&str]) -> MonStatic {
    let mut slots = [0; 4];
    for (i, name) in moves.iter().enumerate() {
        slots[i] = move_from_name(name).unwrap();
    }
    MonStatic::new(
        species_from_name(species).unwrap(),
        50,
        160,
        [130, 110, 125, 110, speed],
        slots,
        ITEM_NONE,
        1,
        TYPE_DARK,
        70,
        255,
    )
}

fn particle(info: BattleStatic, weight: f64) -> WorldParticle {
    WorldParticle {
        state: BattleState::new(&info),
        info,
        weight,
        raw_weight: weight,
        opp_picked: [0, 1, 2],
        own_picked: [0, 1, 2],
        threat_mask: 0,
    }
}

fn worlds(particles: Vec<WorldParticle>) -> WorldSet {
    WorldSet {
        legal_picks: particles.len(),
        particles,
        exact_cartesian: true,
    }
}

fn blind(k: usize) -> WorldSet {
    let team = [
        mon(
            "Zapdos",
            145,
            &["Thunderbolt", "Drill Peck", "Rest", "Hidden Power"],
        ),
        mon("Snorlax", 70, &["Body Slam", "Rest"]),
        mon("Starmie", 160, &["Surf", "Psychic"]),
    ];
    worlds(
        (0..k)
            .map(|i| {
                let moves: &[&str] = match i % 3 {
                    0 => &["Surf", "Ice Beam", "Rest", "Sleep Talk"],
                    1 => &["Surf", "Toxic"],
                    _ => &["Surf", "Roar", "Rest"],
                };
                let foe = [
                    mon("Suicune", 105 + i as u16, moves),
                    mon("Rhydon", 75, &["Earthquake", "Rock Slide"]),
                    mon("Raikou", 155, &["Thunderbolt", "Crunch"]),
                ];
                particle(BattleStatic::new(team, foe), (i + 1) as f64)
            })
            .collect(),
    )
}

fn duel(a: &[&str], b: &[&str]) -> WorldSet {
    let empty = MonStatic::default();
    let mut p = particle(
        BattleStatic::new(
            [mon("Jolteon", 170, a), empty, empty],
            [mon("Vaporeon", 100, b), empty, empty],
        ),
        1.0,
    );
    p.state.mons[1][0].set_hp(1);
    worlds(vec![p])
}

fn config(iterations: u32) -> IsDuctConfig {
    IsDuctConfig {
        iterations,
        max_depth: 3,
        max_tt_nodes: 8192,
        leaf_kind: LeafKind::PhysicsFast,
        use_root_do: true,
        enable_cert: false,
        bound_work_budget: 0,
        ..Default::default()
    }
}

fn sound(ws: &WorldSet, side: usize, r: &SearchResult) {
    let m = r.own_actions.len();
    assert!(m > 0);
    for (i, &act) in r.own_actions.iter().enumerate() {
        assert!(!r.own_actions[..i].contains(&act));
        for p in ws
            .particles
            .iter()
            .filter(|p| p.weight > 0.0 && p.state.winner() == Winner::Ongoing)
        {
            let legal = legal_actions(&p.state, &p.info, side);
            assert!(
                legal.contains(act) || (legal.is_empty() && act == Action::PASS),
                "illegal {act:?} for {legal:?}"
            );
        }
    }
    for v in [&r.policy, &r.play_policy, &r.action_q, &r.action_security] {
        assert_eq!(v.len(), m);
        assert!(v.iter().all(|x| (0.0..=1.0).contains(x)), "{v:?}");
    }
    assert!(0.0 <= r.v_lo && r.v_lo <= r.value && r.value <= r.v_hi && r.v_hi <= 1.0);
    close(r.play_policy.iter().sum(), 1.0);
    let i = r
        .own_actions
        .iter()
        .position(|&a| a == r.chosen_action)
        .unwrap();
    assert!(r.play_policy[i] > 0.0);
    assert!(
        (r.policy.iter().sum::<f64>() - 1.0).abs() < 1e-12,
        "unnormalized policy {:?} for {:?} after {} iterations",
        r.policy,
        r.own_actions,
        r.nodes_expanded
    );
}

fn run(
    ws: &WorldSet,
    side: usize,
    cfg: &IsDuctConfig,
    budget: RootDoConfig,
    slices: &[u32],
) -> (RootDoResult, SearchResult) {
    let mut s = IsDuctRootDoSession::new(ws, side, cfg, SEED, budget);
    assert!(!s.is_done() && s.result().is_none());
    for &n in slices.iter().cycle() {
        let prev = s.iterations();
        let done = s.step(n);
        assert_eq!(done, s.iterations());
        assert!(done >= prev && done - prev <= n && done <= budget.total_cap);
        if s.is_done() {
            break;
        }
        assert!(done > prev && s.result().is_none(), "stalled at {done}");
    }
    let d = s.result().unwrap().clone();
    let r = s.to_search_result();
    assert_eq!(d.total_iters, s.iterations());
    assert_eq!(r.nodes_expanded, d.total_iters as usize);
    assert_eq!(d.chosen_action, r.own_actions[d.chosen_idx]);
    assert_eq!(d.chosen_action, r.chosen_action);
    assert_eq!(d.eq_val.to_bits(), r.value.to_bits());
    assert_eq!(bits(&d.policy[..r.own_actions.len()]), bits(&r.play_policy));
    assert!(d.policy[r.own_actions.len()..].iter().all(|&p| p == 0.0));
    assert_eq!(
        d.policy_support,
        d.policy.iter().filter(|&&p| p > 0.0).count()
    );
    assert_eq!(d.is_mix, d.policy_support > 1);
    assert_eq!(s.step(u32::MAX), d.total_iters);
    let after = s.result().unwrap();
    same_decision!(d, after);
    same_search(&r, &s.to_search_result());
    (d, r)
}

fn invariant(ws: &WorldSet, side: usize, cfg: IsDuctConfig) -> (RootDoResult, SearchResult) {
    let budget = RootDoConfig::for_budget(cfg.iterations);
    let (d, r) = run(ws, side, &cfg, budget, &[u32::MAX]);
    for &slices in SLICES.iter().filter(|&&s| s != [u32::MAX]) {
        let (other, search) = run(ws, side, &cfg, budget, slices);
        same_decision!(d, other);
        same_search(&r, &search);
    }
    let direct = if ws.particles.len() == 1 {
        let p = &ws.particles[0];
        search_open_is_duct(&p.state, &p.info, side, &cfg, SEED)
    } else {
        search_worlds_is_duct(ws, side, &cfg, SEED)
    };
    same_search(&r, &direct);
    sound(ws, side, &r);
    (d, r)
}

#[test]
fn blind_24_distinct_worlds_cross_lp_and_phase_boundaries() {
    let mut cfg = config(24_576);
    cfg.use_d1_infoset = true;
    let (d, r) = invariant(&blind(24), 0, cfg);
    assert!(d.total_iters > 7777 && d.phase_reached >= 2);
    assert!(r.total_nodes > 1 && r.leaf_evals > 0);
}

#[test]
fn open_p2_contested_root_is_slice_invariant() {
    let (d, r) = invariant(&blind(1), 1, config(24_576));
    assert!(d.total_iters > 7777 && d.phase_reached >= 2);
    assert!(r.own_actions.iter().any(|a| a.is_switch()));
}

#[test]
fn single_side_switch_is_slice_invariant_for_both_seats() {
    for side in 0..2 {
        let mut ws = blind(1);
        let st = &mut ws.particles[0].state;
        st.set_phase([Phase::ForceSwitchP1, Phase::ForceSwitchP2][side]);
        st.mons[side][0].set_hp(0);
        let (d, r) = invariant(&ws, side, config(8192));
        assert_eq!(d.phase_reached, 1);
        assert_eq!(
            r.own_actions,
            [Action::switch_slot(1), Action::switch_slot(2)]
        );
        assert!(d.total_iters == 8192 || (d.total_iters >= 2048 && d.total_iters % 1024 == 0));
    }
}

#[test]
fn lone_legal_action_has_unit_mass_even_without_rollouts() {
    let ws = duel(&["Swift"], &["Surf", "Ice Beam"]);
    let (d, r) = invariant(&ws, 0, config(4096));
    assert_eq!(d.total_iters, 0);
    assert_eq!(r.chosen_action, Action::move_slot(0));
}

#[test]
fn terminal_mixture_is_exact_from_both_sides() {
    let mut ws = blind(3);
    for (p, winner) in ws
        .particles
        .iter_mut()
        .zip([Winner::P1, Winner::Tie, Winner::P2])
    {
        p.state.set_phase(Phase::Done);
        p.state.set_winner(winner);
    }
    let cfg = config(4096);
    for side in 0..2 {
        let mut s = IsDuctRootDoSession::new(&ws, side, &cfg, SEED, RootDoConfig::for_budget(4096));
        assert!(s.is_done());
        for &slice in SLICES {
            assert_eq!(s.step(slice[0]), 0);
            assert_eq!(s.iterations(), 0);
        }
        let r = s.to_search_result();
        assert_eq!(r.own_actions, [Action::PASS]);
        assert_eq!(r.nodes_expanded, 0);
        close(r.value, [1.0 / 3.0, 2.0 / 3.0][side]);
        assert_eq!((r.v_lo, r.v_hi), (r.value, r.value));
        sound(&ws, side, &r);
        same_search(&r, &search_worlds_is_duct(&ws, side, &cfg, SEED));
    }
}

#[test]
fn zero_mass_is_invisible_and_all_zero_falls_back_to_uniform() {
    let cfg = config(3072);
    let solve = |ws: &WorldSet| run(ws, 0, &cfg, RootDoConfig::for_budget(cfg.iterations), &[17]);
    let mut ws = blind(3);
    let (a, ra) = solve(&ws);
    let mut dead = blind(1).particles.remove(0);
    dead.weight = 0.0;
    dead.state.set_phase(Phase::Done);
    dead.state.set_winner(Winner::P2);
    ws.particles.insert(0, dead);
    let (b, rb) = solve(&ws);
    same_decision!(a, b);
    same_search(&ra, &rb);
    ws.particles.remove(0);
    for p in &mut ws.particles {
        p.weight = 0.0;
    }
    let (c, rc) = solve(&ws);
    for p in &mut ws.particles {
        p.weight = 1.0;
    }
    let (d, rd) = solve(&ws);
    same_decision!(c, d);
    same_search(&rc, &rd);
    sound(&ws, 0, &rc);
}

#[test]
fn explicit_tiny_caps_stop_in_phase_one_or_two() {
    let ws = blind(2);
    for cap in [1, 2, 17, 511, 512, 513, 767, 768, 769, 800] {
        let cfg = config(cap);
        let budget = RootDoConfig {
            total_cap: cap,
            ..RootDoConfig::for_budget(cap)
        };
        let (a, r) = run(&ws, 0, &cfg, budget, &[1, 17]);
        let (b, t) = run(&ws, 0, &cfg, budget, &[u32::MAX]);
        assert_eq!(a.total_iters, cap);
        same_decision!(a, b);
        same_search(&r, &t);
        sound(&ws, 0, &r);
    }
}

#[test]
fn root_do_respects_the_public_simulation_budget() {
    let ws = blind(1);
    let runs = [1, 17, 512].map(|cap| {
        let r = search_worlds_is_duct(&ws, 0, &config(cap), SEED);
        (cap as usize, r.nodes_expanded)
    });
    assert!(
        runs.iter().all(|(cap, actual)| actual <= cap),
        "(requested, actual) = {runs:?}"
    );
}

// The oracle trait is crate-private. Compile the unmodified controller here with
// the library's Bayesian LP. The only other private dependency is the visit
// comparator. Give the fixture a unique leader so no tie-breaking is needed.
#[rustfmt::skip]
#[path = "../src/root_do.rs"]
mod root_do;
mod endgame_root {
    pub use gen2_castle_bot::EndgameRegime;
    pub fn cmp_visits_then_mean(n: &[u32], _: &[f64], i: usize, j: usize) -> std::cmp::Ordering {
        assert_ne!(n[i], n[j]);
        n[i].cmp(&n[j])
    }
}

mod matrix {
    use super::{bits, close, root_do::*, Action, EndgameRegime, SEED, SLICES};
    use gen2_castle_engine::{BattleRng, Gen5Rng};

    struct Game<'a> {
        // One row-major payoff table per hidden world.
        pay: &'a [&'a [f64]],
        actions: Vec<Action>,
        columns: Vec<usize>,
        weights: Vec<f64>,
        visits: Vec<u32>,
        rewards: Vec<f64>,
        iterations: u32,
        rng: Gen5Rng,
        probes: Vec<(usize, usize, usize)>,
    }

    impl RootDoOracle for Game<'_> {
        fn actions(&self) -> &[Action] {
            &self.actions
        }
        fn iterations(&self) -> u32 {
            self.iterations
        }
        fn decision_seed(&self) -> u64 {
            SEED
        }
        fn root_visits(&self) -> &[u32] {
            &self.visits
        }
        fn root_rewards(&self) -> &[f64] {
            &self.rewards
        }
        fn root_world_replies(&self) -> &[usize] {
            &self.columns
        }
        fn root_world_weights(&self) -> &[f64] {
            &self.weights
        }
        fn root_world_fallback_reply(&self, _: usize, _: usize) -> usize {
            0
        }
        fn step_standard(&mut self, n: u32) -> u32 {
            // Deliberately start with row zero, even when it is exploitable.
            self.visits[0] += n;
            self.rewards[0] += 0.5 * f64::from(n);
            self.iterations += n;
            self.iterations
        }
        fn step_do_probe(
            &mut self,
            pick: &mut dyn FnMut(usize, usize) -> (usize, Option<usize>),
        ) -> (usize, usize, f64) {
            let k = if self.pay.len() == 1 || self.rng.random(4) < 3 {
                0
            } else {
                1
            };
            let cols = self.columns[k];
            let (i, j) = pick(k, cols);
            let j = j.expect("no reply requested in a complete matrix");
            assert!(i < self.actions.len() && j < cols);
            self.probes.push((k, i, j));
            self.iterations += 1;
            (k, j, self.pay[k][i * cols + j])
        }
        fn endgame_best(&self) -> Option<(usize, EndgameRegime)> {
            None
        }
        fn sole_candidate(&self) -> Option<usize> {
            None
        }
    }

    fn solve(m: usize, pay: &[&[f64]], cfg: RootDoConfig) -> RootDoResult {
        assert!(matches!(pay.len(), 1 | 2));
        let mut expected: Option<(RootDoResult, Vec<_>)> = None;
        for &slices in SLICES {
            let mut g = Game {
                pay,
                actions: (0..m).map(Action::move_slot).collect(),
                columns: pay.iter().map(|w| w.len() / m).collect(),
                weights: vec![3.0, 1.0][..pay.len()].to_vec(),
                visits: vec![0; m],
                rewards: vec![0.0; m],
                iterations: 0,
                rng: Gen5Rng::new(SEED),
                probes: vec![],
            };
            let mut driver = SteppedRootDo::new(cfg);
            for &slice in slices.iter().cycle() {
                let prev = g.iterations;
                let done = driver.step(&mut g, slice);
                assert_eq!(done, g.iterations);
                assert!(done <= cfg.total_cap && done - prev <= slice);
                if driver.is_done() {
                    break;
                }
                assert!(done > prev);
            }
            let d = driver.result().unwrap().clone();
            assert_eq!(d.total_iters, g.iterations);
            assert_eq!(d.chosen_action, g.actions[d.chosen_idx]);
            assert!(d.policy[d.chosen_idx] > 0.0);
            close(d.policy.iter().sum(), 1.0);
            if let Some((ref first, ref trace)) = expected {
                same_decision!(first, d);
                assert_eq!(trace.len(), g.probes.len());
                assert!(
                    trace.iter().eq(&g.probes),
                    "probe sequence changed with {slices:?}"
                );
            } else {
                expected = Some((d, g.probes));
            }
        }
        expected.unwrap().0
    }

    #[test]
    fn strict_saddle_stops_after_both_best_responses() {
        let cfg = RootDoConfig::for_budget(24_576);
        let r = solve(2, &[&[1.0, 0.75, 0.25, 0.5]], cfg);
        assert_eq!(r.total_iters, cfg.phase1a + cfg.oracle_iters + cfg.phase2);
        assert_eq!(r.total_iters, cfg.total_cap / 3);
        assert!(r.converged && !r.is_mix);
        assert_eq!(
            (r.phase_reached, r.do_rounds, r.support_a, r.max_support_b),
            (2, 0, 1, 1)
        );
        assert_eq!((r.chosen_idx, r.eq_val, r.pure2_val), (0, 0.75, 0.5));
    }

    #[test]
    fn no_pure_certificate_with_one_probe_and_an_unseen_refutation() {
        let mut cfg = RootDoConfig::for_budget(4096);
        cfg.total_cap = cfg.phase1a + cfg.oracle_iters + 1;
        let r = solve(2, &[&[1.0, 0.0, 0.0, 1.0]], cfg);
        assert_eq!(r.total_iters, cfg.total_cap);
        assert!(
            !r.converged,
            "only row zero was probed against its counter, {r:?}"
        );
    }

    #[test]
    fn hidden_world_can_reverse_the_best_reply() {
        // With x on row 0, maximize .75 min(x,1-x) + .25 min(1-x,x/2).
        // Each pure row guarantees zero even though the averaged matrix does not.
        let r = solve(
            2,
            &[&[1.0, 0.0, 0.0, 1.0], &[0.0, 0.5, 1.0, 0.0]],
            RootDoConfig::for_budget(24_576),
        );
        assert!(r.converged && r.is_mix, "{r:?}");
        assert_eq!((r.support_a, r.max_support_b, r.policy_support), (2, 2, 2));
        close(r.policy[0], 0.5);
        close(r.eq_val, 7.0 / 16.0);
        assert_eq!((r.pure1_val, r.pure2_val), (0.0, 0.0));
    }

    #[test]
    fn both_players_expand_past_the_initial_two_by_two() {
        // Column 2 caps the initial mix at 1/4. Row 2 then punishes that column.
        let r = solve(
            3,
            &[&[1.0, 0.0, 0.25, 0.0, 1.0, 0.25, 0.4, 0.4, 1.0]],
            RootDoConfig::for_budget(48_600),
        );
        assert!(r.converged && r.is_mix, "{r:?}");
        assert_eq!((r.support_a, r.max_support_b, r.do_rounds), (3, 3, 2));
        close(r.policy[0], 6.0 / 17.0);
        close(r.policy[1], 6.0 / 17.0);
        close(r.policy[2], 5.0 / 17.0);
        close(r.eq_val, 8.0 / 17.0);
    }

    #[test]
    fn bootstrap_vetoes_an_under_sampled_mix_despite_positive_lp_margin() {
        // Binary fractions keep the empirical matrix identical across budgets.
        // The raw gain 1/16 clears the .03 margin even at one sample per cell.
        let pay: &[&[f64]] = &[&[0.5625, 0.4375, 0.4375, 0.5625]];
        let mut cfg = RootDoConfig::for_budget(48_600);
        cfg.pure_gate_z = 0.0;
        let rich = solve(2, pay, cfg);
        assert!(rich.is_mix);
        close(rich.eq_val, 0.5);
        let mut low = cfg;
        low.total_cap = cfg.phase1a + 2 * cfg.oracle_iters + cfg.phase2 + 4;
        let sparse = solve(2, pay, low);
        assert_eq!(sparse.total_iters, low.total_cap);
        assert_eq!((sparse.support_a, sparse.max_support_b), (2, 2));
        assert!(sparse.converged && !sparse.is_mix, "{sparse:?}");
        assert_eq!(sparse.eq_val, 0.4375);
        cfg.mix_margin = 0.0625;
        let cutoff = solve(2, pay, cfg);
        assert!(!cutoff.is_mix);
        assert_eq!(cutoff.chosen_idx, 0);
    }

    #[test]
    fn bootstrap_also_protects_the_incumbent_against_a_pure_switch() {
        let pay: &[&[f64]] = &[&[0.5, 0.375, 0.75, 0.5]];
        let mut cfg = RootDoConfig::for_budget(48_600);
        cfg.pure_gate_z = 0.0;
        let rich = solve(2, pay, cfg);
        assert!(!rich.is_mix && rich.converged);
        assert_eq!((rich.chosen_idx, rich.eq_val), (1, 0.5));
        let mut low = cfg;
        low.total_cap = cfg.phase1a + 2 * cfg.oracle_iters + cfg.phase2 + 2;
        let sparse = solve(2, pay, low);
        assert_eq!((sparse.pure1_val, sparse.pure2_val), (0.375, 0.5));
        assert_eq!(sparse.chosen_idx, 0);
        cfg.pure_switch_margin = 0.125;
        assert_eq!(solve(2, pay, cfg).chosen_idx, 0);
    }
}

#[test]
fn sole_reply_waits_for_two_checkpoints_before_stopping() {
    let mut ws = duel(&["Splash", "Swift"], &["Swift"]);
    ws.particles[0].state.mons[0][0].set_hp(1);
    let mut cfg = config(8192);
    cfg.enable_interior_noop_mask = false;
    let (d, _) = invariant(&ws, 0, cfg);
    assert_eq!(d.phase_reached, 1);
    assert_eq!(
        d.total_iters,
        2 * RootDoConfig::for_budget(cfg.iterations).adaptive_interval
    );
    assert_eq!(d.chosen_action, Action::move_slot(1));
    assert_eq!(d.eq_val, 1.0);
    cfg.use_root_do = false;
    let fixed = search_worlds_is_duct(&ws, 0, &cfg, SEED);
    assert_eq!(fixed.nodes_expanded, cfg.iterations as usize);
    assert_eq!(fixed.chosen_action, d.chosen_action);
}

#[test]
fn endgame_flag_breaks_a_flat_loss_tie_without_perturbing_the_tree() {
    // Both moves lose before acting. Thunder Wave carries desperation credit.
    let empty = MonStatic::default();
    let mut p = particle(
        BattleStatic::new(
            [
                mon("Jolteon", 120, &["Splash", "Thunder Wave"]),
                empty,
                empty,
            ],
            [mon("Starmie", 160, &["Swift"]), empty, empty],
        ),
        1.0,
    );
    p.state.mons[0][0].set_hp(1);
    let ws = worlds(vec![p]);
    for use_root_do in [false, true] {
        let mut cfg = IsDuctConfig {
            use_root_do,
            use_root_bayes_lp: false,
            use_endgame_root: false,
            enable_interior_noop_mask: false,
            ..config(2048)
        };
        let mut off = search_worlds_is_duct(&ws, 0, &cfg, SEED);
        cfg.use_endgame_root = true;
        let on = search_worlds_is_duct(&ws, 0, &cfg, SEED);
        sound(&ws, 0, &off);
        sound(&ws, 0, &on);
        assert_eq!(off.policy, [0.5, 0.5]);
        assert_eq!(off.action_q, [0.0, 0.0]);
        assert_eq!(off.chosen_action, Action::move_slot(0));
        assert_eq!(on.chosen_action, Action::move_slot(1), "DO={use_root_do}");
        assert_eq!(on.play_policy, [0.0, 1.0]);
        off.play_policy = on.play_policy.clone();
        off.chosen_action = on.chosen_action;
        same_search(&off, &on);
    }
}

const ACTS: [Action; 2] = [Action::move_slot(0), Action::move_slot(1)];

fn stats() -> EndgameRootStats {
    EndgameRootStats::new(&[], &[], &[], &[], 0, &ACTS)
}

// (repetitions, reward, elapsed turns). Build both moments and terminal
// statistics from the same realizable distribution, including horizon leaves.
type Batch = (u32, f64, u16);
fn analyze(rows: [&[Batch]; 2], traps: [f64; 2], mistakes: [f64; 2]) -> EndgameDecisionInfo {
    let mut s = stats();
    let mut n = [0; 2];
    let mut w = [0.0; 2];
    for (i, row) in rows.into_iter().enumerate() {
        for &(count, x, elapsed) in row {
            let (winner, alive) = if x == 1.0 {
                (Winner::P1, [1, 0])
            } else if x == 0.0 {
                (Winner::P2, [0, 1])
            } else {
                (Winner::Ongoing, [1, 1])
            };
            for _ in 0..count {
                n[i] += 1;
                w[i] += x;
                s.record(
                    0,
                    i,
                    x,
                    SimEndSummary {
                        winner,
                        turn: s.root_turn + elapsed,
                        alive,
                    },
                );
            }
        }
    }
    let d = s
        .analyze(&ACTS, &n, &w, |i, _, _| (traps[i], mistakes[i]))
        .unwrap();
    for (i, a) in d.actions.iter().enumerate() {
        assert!(a.score.is_finite());
        if n[i] == 0 {
            continue;
        }
        // Jensen on X and 1-X, plus the upper bounds for X in [0,1].
        let m2 = s.w2[i] / f64::from(n[i]);
        assert!(a.mean.powi(2) <= m2 + 1e-12 && m2 <= a.mean + 1e-12);
        assert!((1.0 - a.mean).powi(2) <= a.downside + 1e-12 && a.downside <= 1.0 - a.mean + 1e-12);
        let direct = rows[i]
            .iter()
            .map(|&(count, x, _)| f64::from(count) * (1.0 - x).powi(2))
            .sum::<f64>();
        close(a.downside, direct / f64::from(n[i]));
    }
    d
}

#[test]
fn fast_win_shortens_a_win_but_rejects_traps_and_rare_losses() {
    let rows: [&[Batch]; 2] = [&[(256, 1.0, 9)], &[(128, 1.0, 1)]];
    let d = analyze(rows, [0.0; 2], [1.0; 2]);
    assert_eq!(d.regime, EndgameRegime::FastWin);
    assert_eq!((d.legacy_idx, d.chosen_idx), (0, 1));
    let trap = analyze(rows, [0.0, 0.021], [1.0; 2]);
    assert_eq!(trap.regime, EndgameRegime::FastWin);
    assert_eq!(trap.chosen_idx, 0);
    let loss = analyze([rows[0], &[(127, 1.0, 1), (1, 0.0, 1)]], [0.0; 2], [1.0; 2]);
    assert_eq!(loss.regime, EndgameRegime::FastWin);
    assert!(loss.actions[1].score > loss.actions[0].score);
    assert_eq!(loss.chosen_idx, 0);
}

#[test]
fn safe_win_prefers_fewer_losses_at_equal_mean_but_requires_evidence() {
    let legacy: &[Batch] = &[(160, 1.0, 2), (32, 0.0, 2), (64, 0.5, 2)];
    for (n, expected) in [(4, 0), (8, 1)] {
        // Both rows average .75 and win 5/8 outright. Only the legacy row
        // loses outright. The alternative has 32 or 64 visits (minimum 64).
        let d = analyze(
            [legacy, &[(5 * n, 1.0, 2), (2 * n, 0.25, 2), (n, 0.5, 2)]],
            [0.0; 2],
            [0.75; 2],
        );
        assert_eq!(d.regime, EndgameRegime::SafeWin);
        close(d.mu_star, 0.75);
        assert_eq!(d.chosen_idx, expected);
    }
}

#[test]
fn comeback_rewards_reply_mistakes_but_preserves_the_last_winning_out() {
    let legacy: &[Batch] = &[(4, 1.0, 2), (124, 0.0, 2)];
    let d = analyze([legacy, legacy], [0.0; 2], [0.04, 0.30]);
    assert_eq!(d.regime, EndgameRegime::ComebackLoss);
    assert_eq!((d.legacy_idx, d.chosen_idx), (0, 1));
    let veto = analyze([legacy, &[(128, 0.03125, 14)]], [0.0; 2], [0.04, 0.95]);
    assert_eq!(veto.regime, EndgameRegime::ComebackLoss);
    assert!(veto.actions[1].score > veto.actions[0].score);
    assert_eq!(veto.chosen_idx, 0);
    let flat = analyze([&[(128, 0.0, 1)], &[(64, 0.0, 5)]], [0.0; 2], [0.0; 2]);
    assert_eq!(flat.regime, EndgameRegime::ComebackLoss);
    assert_eq!(flat.chosen_idx, 1);
}

#[test]
fn normal_distinguishes_second_moments_and_discounts_sparse_outliers() {
    let d = analyze(
        [&[(64, 0.5, 1)], &[(32, 1.0, 1), (32, 0.0, 1)]],
        [0.5, 0.0],
        [0.0, 1.0],
    );
    assert_eq!(d.regime, EndgameRegime::Normal);
    assert_eq!(d.chosen_idx, 0);
    assert_eq!((d.actions[0].downside, d.actions[1].downside), (0.25, 0.5));
    let thin = analyze([&[(128, 0.625, 1)], &[(1, 1.0, 1)]], [0.0; 2], [0.0; 2]);
    assert_eq!(
        (thin.regime, thin.mu_star, thin.chosen_idx),
        (EndgameRegime::Normal, 0.625, 0)
    );
    let empty = stats()
        .analyze(&ACTS, &[0; 2], &[0.0; 2], |_, _, _| unreachable!())
        .unwrap();
    assert_eq!(
        (empty.regime, empty.mu_star, empty.chosen_idx),
        (EndgameRegime::Normal, 0.5, 0)
    );
}

#[test]
fn merging_moments_respects_side_and_forced_switch_turn_offset() {
    let mut p = blind(1).particles.remove(0);
    p.state.set_phase(Phase::ForceSwitchP2);
    p.state.set_turn(77);
    p.state.mons[1][0].set_hp(0);
    let acts = [Action::switch_slot(1), Action::switch_slot(2)];
    let mut a = EndgameRootStats::new(&[p.state], &[p.info], &[1.0], &[], 1, &acts);
    let mut b = a.clone();
    a.record(
        1,
        0,
        1.0,
        SimEndSummary {
            winner: Winner::P2,
            turn: 80,
            alive: [0, 2],
        },
    );
    b.record(
        1,
        0,
        0.0,
        SimEndSummary {
            winner: Winner::P1,
            turn: 81,
            alive: [1, 0],
        },
    );
    b.record(
        1,
        1,
        0.25,
        SimEndSummary {
            winner: Winner::Ongoing,
            turn: 78,
            alive: [3, 1],
        },
    );
    a.merge_from(&b);
    assert_eq!((a.win_n[0], a.loss_n[0]), (1, 1));
    assert_eq!(&a.w2[..2], &[1.0, 0.0625]);
    assert_eq!(&a.win_turns[..2], &[3.0 + 14.0, 15.5]);
    assert_eq!(&a.survive_turns[..2], &[16.0 + 4.0, 6.5]);
}

#[test]
fn reply_metrics_shrink_sparse_traps_and_exclude_the_best_defense() {
    let measure = |cells: &[(u32, f64)]| reply_risk_and_mistake_ev(10, 0.5, cells.iter().copied());
    assert_eq!(measure(&[(0, 0.0), (10, 5.0)]), (0.0, 0.5));
    assert_eq!(measure(&[(4, 0.0), (6, 5.0)]).0, 0.0);
    let (risk, mistake) = measure(&[(5, 0.0), (0, 0.0), (5, 5.0)]);
    close(risk, 0.5 - 2.0 / 9.0);
    close(mistake, 6.25 / 7.5);
}

#[test]
fn simultaneous_replacements_play_a_real_mixed_policy() {
    // Thunderbolt threatens Gyarados and fails into Rhydon. Surf punishes
    // Rhydon while Gyarados resists Surf and threatens Starmie with Thunderbolt.
    let lead = mon("Snorlax", 70, &["Body Slam"]);
    let mut p = particle(
        BattleStatic::new(
            [
                lead,
                mon("Jolteon", 170, &["Thunderbolt"]),
                mon("Starmie", 160, &["Surf"]),
            ],
            [
                lead,
                mon("Rhydon", 80, &["Earthquake"]),
                mon("Gyarados", 120, &["Thunderbolt"]),
            ],
        ),
        1.0,
    );
    for side in 0..2 {
        p.state.mons[side][0].set_hp(0);
    }
    p.state.set_phase(Phase::ForceSwitchBoth);
    p.state.mons[0][2].set_hp(80);
    let mut cfg = config(24_576);
    cfg.max_depth = 1;
    let (d, r) = invariant(&worlds(vec![p]), 0, cfg);
    assert!(d.is_mix && d.converged, "{d:?}");
    assert_eq!(
        r.own_actions,
        [Action::switch_slot(1), Action::switch_slot(2)]
    );
    assert!(d.eq_val > d.pure1_val.max(d.pure2_val) + 0.03);
}
