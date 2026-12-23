//! Regression checks for Castle search and Bayesian LP bounds.
//! Reference duels use exact chance expansion against a single legal
//! reply. The LP checks recompute payoffs against every pure deviation.
use gen2_castle_bot::{
    expand_cell_chance, nash::MAX_MAT, search_open, search_worlds, solve_bayesian_game,
    swap_battle_sides, threads, BeliefDagConfig, DamageRollMode, SearchResult, WorldParticle,
    WorldPayoff, WorldSet,
};
use gen2_castle_engine::{
    dex_data::{item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK},
    init_battle, legal_actions, step_noop, Action, BattleRng, BattleState, BattleStatic, FastRng,
    Gen5Rng, MonStatic, Status, Winner,
};

// -------------------------------------------------------------------------
// Fixtures
// -------------------------------------------------------------------------

fn mon(name: &str, hp: u16, stats: [u16; 5], moves: &[&str]) -> MonStatic {
    let mut ids = [0; 4];
    for (slot, name) in moves.iter().enumerate() {
        ids[slot] = move_from_name(name).unwrap_or_else(|| panic!("move {name}"));
    }
    MonStatic::new(
        species_from_name(name).unwrap(),
        50,
        hp,
        stats,
        ids,
        ITEM_NONE,
        1,
        TYPE_DARK,
        70,
        255,
    )
}

fn machamp(moves: &[&str]) -> MonStatic {
    mon("Machamp", 196, [181, 131, 116, 136, 106], moves)
}

fn alakazam(moves: &[&str]) -> MonStatic {
    mon("Alakazam", 161, [101, 96, 186, 136, 171], moves)
}

fn duel(a: MonStatic, b: MonStatic, hp: [u16; 2]) -> (BattleState, BattleStatic) {
    let empty = MonStatic::default();
    let info = BattleStatic::new([a, empty, empty], [b, empty, empty]);
    let mut state = init_battle(&info, &mut Gen5Rng::new(1));
    for (side, h) in hp.into_iter().enumerate() {
        assert!(h <= state.active_mon(side).hp());
        state.active_mon_mut(side).set_hp(h);
    }
    (state, info)
}

fn worlds(list: &[(BattleState, BattleStatic, f64)]) -> WorldSet {
    WorldSet {
        particles: list
            .iter()
            .map(|&(state, info, weight)| WorldParticle {
                state,
                info,
                weight,
                raw_weight: weight,
                opp_picked: [0, 1, 2],
                own_picked: [0, 1, 2],
                threat_mask: 0,
            })
            .collect(),
        exact_cartesian: true,
        legal_picks: 1,
    }
}

fn win_value(s: &BattleState) -> Option<f64> {
    match s.winner() {
        Winner::P1 => Some(1.0),
        Winner::P2 => Some(0.0),
        Winner::Tie => Some(0.5),
        Winner::Ongoing => None,
    }
}

/// Exact P1 value interval of a game where P2 has exactly one legal action
/// every turn (so the simultaneous game is a one-player MDP). Unresolved mass
/// at the depth cap is bracketed as `[0, 1]`.
fn expectimax(s: &BattleState, info: &BattleStatic, depth: u32) -> (f64, f64) {
    if let Some(v) = win_value(s) {
        return (v, v);
    }
    if depth == 0 {
        return (0.0, 1.0);
    }
    let opp = legal_actions(s, info, 1);
    assert_eq!(opp.count(), 1, "fixture: opponent must have one action");
    let own = legal_actions(s, info, 0);
    let mut best = (0.0f64, 0.0f64);
    for i in 0..own.count() {
        let ex = expand_cell_chance(
            s,
            info,
            [own.nth(i), opp.first()],
            DamageRollMode::Exact39,
            1 << 14,
            1.0,
        );
        let (mut lo, mut hi) = (0.0, ex.pending_mass);
        for (p, next) in &ex.outcomes {
            let (l, h) = expectimax(next, info, depth - 1);
            lo += p * l;
            hi += p * h;
        }
        best.0 = best.0.max(lo);
        best.1 = best.1.max(hi);
    }
    best
}

/// One-turn payoff of a pure own action when every outcome is terminal.
fn one_turn_payoff(s: &BattleState, info: &BattleStatic, a: Action) -> f64 {
    let opp = legal_actions(s, info, 1);
    assert_eq!(opp.count(), 1);
    let ex = expand_cell_chance(
        s,
        info,
        [a, opp.first()],
        DamageRollMode::Exact39,
        8192,
        1.0,
    );
    assert!(ex.pending_mass < 1e-10);
    ex.outcomes
        .iter()
        .map(|(p, n)| p * win_value(n).expect("fixture must finish this turn"))
        .sum()
}

fn contains(r: &SearchResult, exact: f64) -> bool {
    r.v_lo <= exact + 1e-9 && exact <= r.v_hi + 1e-9
}

fn show(r: &SearchResult) -> String {
    format!(
        "value {:.6} in [{:.6}, {:.6}], policy {:?}, sec {:?}, nodes {}/{}",
        r.value, r.v_lo, r.v_hi, r.policy, r.action_security, r.nodes_expanded, r.total_nodes
    )
}

// -------------------------------------------------------------------------
// 1. Hidden chance outcomes within a single world.
// -------------------------------------------------------------------------

/// Fast 1-HP Alakazam with Spore + Seismic Toss vs 100-HP Machamp whose
/// Seismic Toss always KOs. Two Tosses are needed, so Alakazam wins iff the
/// sleep counter (uniform 2..=5) is at least 3: exact value 3/4.
fn spore_duel() -> (BattleState, BattleStatic) {
    duel(
        alakazam(&["Spore", "Seismic Toss"]),
        machamp(&["Seismic Toss"]),
        [1, 100],
    )
}

#[test]
fn folded_infoset_keeps_every_hidden_sleep_duration() {
    let (s, info) = spore_duel();
    let (lo, hi) = expectimax(&s, &info, 7);
    assert!(hi - lo < 1e-3, "reference not resolved: [{lo}, {hi}]");
    let exact = 0.5 * (lo + hi);
    assert!((exact - 0.75).abs() < 1e-3, "reference {exact}");

    // Duplicating the initial state must preserve the sleep distribution.
    let ws = worlds(&[(s, info, 0.5), (s, info, 0.5)]);
    let base = BeliefDagConfig {
        enable_endgame_solver: false,
        node_budget: 256,
        ..Default::default()
    };

    // Control: no folding below the root reproduces the reference.
    let open = search_worlds(&ws, 0, &BeliefDagConfig { d_fold: 0, ..base }, 1);
    assert!(
        contains(&open, exact),
        "control d_fold=0: exact {exact}, {}",
        show(&open)
    );

    // All four sleep counters produce the same public observation.
    let folded = search_worlds(&ws, 0, &BeliefDagConfig { d_fold: 1, ..base }, 1);
    assert!(
        contains(&folded, exact) && (folded.value - exact).abs() < 0.1,
        "d_fold=1 on duplicated world: exact {exact}, {}",
        show(&folded)
    );
}

// -------------------------------------------------------------------------
// 2. Sound bounds below the fold depth (clairvoyance at depth > d_fold).
// -------------------------------------------------------------------------

/// Scyther 1-HP duel: fast/frail foe dies only to Quick Attack, slow/bulky foe
/// survives Quick Attack but is outsped by Return. Both sides sleep through
/// two turns (counter 3), so the blind decision happens at depth 2.
fn sleepy_scyther_worlds() -> (WorldSet, f64) {
    let own = mon(
        "Scyther",
        176,
        [161, 131, 106, 131, 145],
        &["Quick Attack", "Return"],
    );
    let foe = |def, spe| mon("Scyther", 176, [161, def, 106, 131, spe], &["Return"]);
    let mut list = Vec::new();
    let mut rows = [0.0f64; 2];
    for (def, spe) in [(86, 156), (131, 120)] {
        let (mut s, info) = duel(own, foe(def, spe), [1, 26]);
        for side in 0..2 {
            s.active_mon_mut(side).set_status(Status::Slp);
            s.active_mon_mut(side).set_sleep_turns(3);
        }
        // Two deterministic sleeping turns, identical for both worlds.
        let mut t = s;
        for turn in 0..2 {
            let mut a = t;
            let mut b = t;
            step_noop(
                &mut a,
                &info,
                [Action(0), Action(0)],
                &mut Gen5Rng::new(7 + turn),
            );
            step_noop(
                &mut b,
                &info,
                [Action(1), Action(0)],
                &mut Gen5Rng::new(99 + turn),
            );
            assert_eq!(a, b, "sleeping turn must be deterministic and action-free");
            t = a;
        }
        assert_eq!(t.active_mon(0).status(), Status::Slp);
        for (i, v) in rows.iter_mut().enumerate() {
            *v += 0.5 * one_turn_payoff(&t, &info, Action(i as u8));
        }
        list.push((s, info, 0.5));
    }
    let exact = rows[0].max(rows[1]);
    assert!(
        exact < 0.99,
        "fixture must be a genuine blind guess: {rows:?}"
    );
    (worlds(&list), exact)
}

#[test]
fn full_folding_bounds_contain_the_blind_value() {
    let (ws, exact) = sleepy_scyther_worlds();
    let cfg = BeliefDagConfig {
        d_fold: usize::MAX,
        ..Default::default()
    };
    let r = search_worlds(&ws, 0, &cfg, 1);
    assert!(
        contains(&r, exact),
        "d_fold=MAX: exact {exact}, {}",
        show(&r)
    );
}

#[test]
fn default_config_bounds_contain_the_blind_value() {
    // Per-world winning moves at depth 2 cannot certify a shared blind win.
    let (ws, exact) = sleepy_scyther_worlds();
    let r = search_worlds(&ws, 0, &BeliefDagConfig::default(), 1);
    assert!(
        contains(&r, exact),
        "default d_fold=1: exact {exact}, {}",
        show(&r)
    );
}

// -------------------------------------------------------------------------
// 3. Roll-dependent RNG ordering.
// -------------------------------------------------------------------------

#[test]
fn focus_band_branch_value_is_not_replayed_from_the_enemy_accuracy_draw() {
    // A KO roll triggers Focus Band before Machamp can attack. Replaying
    // a non-KO path must keep its accuracy draw separate from the item roll.
    let mut foe = machamp(&["Seismic Toss"]);
    foe.item = item_from_name("Focus Band").unwrap();
    let tauros = mon(
        "Tauros",
        181,
        [151, 146, 91, 121, 161],
        &["Return", "Tail Whip"],
    );
    let (s, info) = duel(tauros, foe, [1, 75]);
    let exact = one_turn_payoff(&s, &info, Action(0));
    assert_eq!(one_turn_payoff(&s, &info, Action(1)), 0.0);
    let cfg = BeliefDagConfig {
        enable_endgame_solver: false,
        node_budget: 1,
        max_depth: 2,
        ..Default::default()
    };
    let r = search_open(&s, &info, 0, &cfg, 1);
    assert!(contains(&r, exact), "exact {exact}, {}", show(&r));
    assert!(
        (r.value - exact).abs() < 0.05,
        "point estimate off by {:.3}: exact {exact}, {}",
        r.value - exact,
        show(&r)
    );
}

// -------------------------------------------------------------------------
// 4. Root weight normalization.
// -------------------------------------------------------------------------

#[test]
fn huge_finite_particle_weights_behave_like_their_normalization() {
    let (ws, _) = sleepy_scyther_worlds();
    let mut big = ws.clone();
    for p in &mut big.particles {
        p.weight = 1.0e308; // finite, but the sum overflows to +inf
    }
    let cfg = BeliefDagConfig {
        d_fold: usize::MAX,
        ..Default::default()
    };
    let a = search_worlds(&ws, 0, &cfg, 1);
    let b = search_worlds(&big, 0, &cfg, 1);
    assert!(
        (a.value - b.value).abs() < 1e-9
            && (a.v_lo - b.v_lo).abs() < 1e-9
            && (a.v_hi - b.v_hi).abs() < 1e-9,
        "normalized: {}\nhuge:       {}",
        show(&a),
        show(&b)
    );
}

// -------------------------------------------------------------------------
// 5. Metamorphic invariances of the DAG search.
// -------------------------------------------------------------------------

fn trio_info() -> BattleStatic {
    let p1 = [
        alakazam(&["Psychic", "Seismic Toss", "Thunder Wave", "Reflect"]),
        machamp(&["Cross Chop", "Rock Slide", "Earthquake", "Seismic Toss"]),
        mon(
            "Snorlax",
            266,
            [161, 116, 116, 161, 81],
            &["Return", "Earthquake", "Rest", "Curse"],
        ),
    ];
    let p2 = [
        mon(
            "Snorlax",
            266,
            [161, 116, 116, 161, 81],
            &["Double-Edge", "Earthquake", "Rest", "Curse"],
        ),
        mon(
            "Jolteon",
            171,
            [116, 111, 161, 146, 181],
            &["Thunderbolt", "Double Kick", "Agility", "Baton Pass"],
        ),
        mon(
            "Gengar",
            166,
            [116, 111, 181, 126, 161],
            &["Thunderbolt", "Ice Punch", "Confuse Ray", "Hypnosis"],
        ),
    ];
    BattleStatic::new(p1, p2)
}

fn small_cfg() -> BeliefDagConfig {
    BeliefDagConfig {
        node_budget: 24,
        wave_batch: 4,
        max_depth: 3,
        enable_endgame_solver: false,
        ..Default::default()
    }
}

fn same(a: &SearchResult, b: &SearchResult, tol: f64) -> bool {
    a.policy.len() == b.policy.len()
        && (a.value - b.value).abs() <= tol
        && (a.v_lo - b.v_lo).abs() <= tol
        && (a.v_hi - b.v_hi).abs() <= tol
        && a.policy
            .iter()
            .zip(&b.policy)
            .all(|(x, y)| (x - y).abs() <= tol.max(1e-6))
}

#[test]
fn folded_infoset_keeps_every_hidden_own_confusion_duration() {
    // Fast 1-HP Alakazam needs three Tosses on a 150-HP Machamp whose only
    // move is Confuse Ray, so every confused turn is a 50% self-KO. Counter 2
    // risks one self-hit; counters 3..=5 risk two (exact 0.3125). Folding keeps
    // only the first (counter-2) state.
    let (s, info) = duel(
        alakazam(&["Seismic Toss", "Reflect"]),
        machamp(&["Confuse Ray"]),
        [1, 150],
    );
    let (lo, hi) = expectimax(&s, &info, 6);
    assert!(hi - lo < 1e-3, "reference not resolved: [{lo}, {hi}]");
    let exact = 0.5 * (lo + hi);
    assert!(
        exact < 0.9,
        "fixture must depend on the confusion counter: {exact}"
    );
    let ws = worlds(&[(s, info, 0.5), (s, info, 0.5)]);
    for d_fold in [0usize, 1] {
        let cfg = BeliefDagConfig {
            enable_endgame_solver: false,
            node_budget: 256,
            d_fold,
            ..Default::default()
        };
        let r = search_worlds(&ws, 0, &cfg, 1);
        assert!(
            contains(&r, exact) && (r.value - exact).abs() < 0.1,
            "d_fold={d_fold} on duplicated world: exact {exact}, {}",
            show(&r)
        );
    }
}

#[test]
fn spore_duplicate_world_is_a_no_op_at_every_fold_depth() {
    let (s, info) = spore_duel();
    for d_fold in [0usize, 1, 2, usize::MAX] {
        let cfg = BeliefDagConfig {
            enable_endgame_solver: false,
            node_budget: 64,
            d_fold,
            ..Default::default()
        };
        let one = search_open(&s, &info, 0, &cfg, 5);
        let two = search_worlds(&worlds(&[(s, info, 0.5), (s, info, 0.5)]), 0, &cfg, 5);
        assert!(
            same(&one, &two, 1e-6),
            "d_fold={d_fold}\nK=1: {}\nK=2: {}",
            show(&one),
            show(&two)
        );
    }
}

#[test]
fn world_order_does_not_change_the_answer() {
    let (ws, _) = sleepy_scyther_worlds();
    let mut rev = ws.clone();
    rev.particles.reverse();
    let cfg = BeliefDagConfig {
        d_fold: usize::MAX,
        enable_endgame_solver: false,
        ..Default::default()
    };
    let a = search_worlds(&ws, 0, &cfg, 1);
    let b = search_worlds(&rev, 0, &cfg, 1);
    assert!(
        same(&a, &b, 1e-9),
        "order AB: {}\norder BA: {}",
        show(&a),
        show(&b)
    );
}

#[test]
fn side_swap_is_a_no_op() {
    let info = trio_info();
    let s = init_battle(&info, &mut Gen5Rng::new(3));
    let (s2, info2) = swap_battle_sides(&s, &info);
    let cfg = small_cfg();
    let a = search_open(&s, &info, 0, &cfg, 5);
    let b = search_open(&s2, &info2, 1, &cfg, 5);
    assert!(
        same(&a, &b, 1e-6),
        "side 0: {}\nside 1: {}",
        show(&a),
        show(&b)
    );
}

#[test]
fn thread_count_is_zero_ulp_invariant() {
    let info = trio_info();
    let s = init_battle(&info, &mut Gen5Rng::new(3));
    let mut info_b = info;
    info_b.teams[1][1] = mon(
        "Jolteon",
        171,
        [116, 111, 161, 146, 181],
        &["Thunderbolt", "Hidden Power", "Substitute", "Roar"],
    );
    let ws = worlds(&[(s, info, 0.6), (s, info_b, 0.4)]);
    let cfg = small_cfg();
    threads::set_default_threads(1);
    let a = search_worlds(&ws, 0, &cfg, 9);
    threads::set_default_threads(4);
    let b = search_worlds(&ws, 0, &cfg, 9);
    threads::set_default_threads(0);
    assert!(
        a.value.to_bits() == b.value.to_bits()
            && a.v_lo.to_bits() == b.v_lo.to_bits()
            && a.v_hi.to_bits() == b.v_hi.to_bits()
            && a.chosen_action == b.chosen_action
            && a.total_nodes == b.total_nodes,
        "1T: {}\n4T: {}",
        show(&a),
        show(&b)
    );
}

// -------------------------------------------------------------------------
// 6. Harsanyi Bayesian LP certificates (fuzz).
// -------------------------------------------------------------------------

fn certify(
    worlds: &[WorldPayoff],
    m: usize,
    p: &[f64; MAX_MAT],
    qs: &[[f64; MAX_MAT]],
) -> (f64, f64) {
    let ws: f64 = worlds.iter().map(|w| w.weight.max(0.0)).sum();
    let mut lo = 0.0;
    for w in worlds {
        let mn = (0..w.n)
            .map(|j| (0..m).map(|i| p[i] * w.payoff[i][j]).sum::<f64>())
            .fold(f64::INFINITY, f64::min);
        lo += w.weight.max(0.0) / ws * mn;
    }
    let mut hi = f64::NEG_INFINITY;
    for i in 0..m {
        let mut e = 0.0;
        for (k, w) in worlds.iter().enumerate() {
            e += w.weight.max(0.0) / ws * (0..w.n).map(|j| w.payoff[i][j] * qs[k][j]).sum::<f64>();
        }
        hi = hi.max(e);
    }
    (lo, hi)
}

fn is_dist(v: &[f64]) -> bool {
    v.iter().all(|&x| x >= -1e-12) && (v.iter().sum::<f64>() - 1.0).abs() < 1e-9
}

#[test]
fn bayesian_lp_fuzz_certifies_its_own_equilibrium() {
    let mut rng = FastRng::new(0x5EED);
    let mut worst = (0.0f64, String::new());
    for case in 0..3000 {
        let k = 2 + rng.random(15) as usize;
        let m = 2 + rng.random(6) as usize;
        // Quantized payoffs ({0, 1/2, 1} or 1/8 grid) provoke LP degeneracy.
        let grid = [2u32, 8, 1000][rng.random(3) as usize];
        let mut ws = Vec::with_capacity(k);
        for _ in 0..k {
            let n = 1 + rng.random(7) as usize;
            let mut payoff = [[0.0; MAX_MAT]; MAX_MAT];
            for row in payoff.iter_mut().take(m) {
                for x in row.iter_mut().take(n) {
                    *x = rng.random(grid + 1) as f64 / grid as f64;
                }
            }
            let weight = match rng.random(4) {
                0 => 0.0,
                _ => (1 + rng.random(100)) as f64,
            };
            ws.push(WorldPayoff { weight, n, payoff });
        }
        if ws.iter().all(|w| w.weight == 0.0) {
            ws[0].weight = 1.0;
        }
        let sol = solve_bayesian_game(&ws, m);
        assert!(
            is_dist(&sol.row_strat[..m]),
            "case {case}: p {:?}",
            &sol.row_strat[..m]
        );
        for (kk, q) in sol.col_strats.iter().enumerate() {
            assert!(
                is_dist(&q[..ws[kk].n]),
                "case {case}: q_{kk} {:?}",
                &q[..ws[kk].n]
            );
        }
        let (lo, hi) = certify(&ws, m, &sol.row_strat, &sol.col_strats);
        assert!(
            (sol.v_lo - lo).abs() < 1e-9 && (sol.v_hi - hi).abs() < 1e-9,
            "case {case}: reported [{}, {}] but certificates give [{lo}, {hi}]",
            sol.v_lo,
            sol.v_hi
        );
        if hi - lo > worst.0 {
            worst = (hi - lo, format!("case {case} k={k} m={m} grid={grid}"));
        }
    }
    assert!(
        worst.0 <= 1e-6,
        "LP left a certified gap of {:.3e} ({})",
        worst.0,
        worst.1
    );
}

#[test]
fn bayesian_lp_with_identical_worlds_matches_one_world() {
    let mut rng = FastRng::new(77);
    for case in 0..500 {
        let m = 2 + rng.random(6) as usize;
        let n = 1 + rng.random(7) as usize;
        let mut payoff = [[0.0; MAX_MAT]; MAX_MAT];
        for row in payoff.iter_mut().take(m) {
            for x in row.iter_mut().take(n) {
                *x = rng.random(1001) as f64 / 1000.0;
            }
        }
        let one = solve_bayesian_game(
            &[WorldPayoff {
                weight: 1.0,
                n,
                payoff,
            }],
            m,
        );
        let k = 2 + rng.random(15) as usize;
        let many = solve_bayesian_game(
            &vec![
                WorldPayoff {
                    weight: 1.0,
                    n,
                    payoff
                };
                k
            ],
            m,
        );
        assert!(
            (one.value - many.value).abs() < 1e-7,
            "case {case}: K=1 {} vs K={k} {}",
            one.value,
            many.value
        );
    }
}
