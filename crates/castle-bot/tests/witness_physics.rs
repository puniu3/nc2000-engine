//! Public API regressions for certificates, graph persistence, and physics.
use gen2_castle_bot::{
    certify_with_witness, eval_physics_detailed, eval_s0, eval_s0_bellman, eval_s0_masked,
    expand_cell_chance, swap_battle_sides, swap_bench_slots, BoundConfig, BoundSolver, BoundStop,
    Cert, DamageRollMode,
};
use gen2_castle_engine::{
    dex_data::{item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK},
    init_battle, legal_actions, step_noop, Action, BattleState, BattleStatic, Gen5Rng, MonStatic,
    Phase, Status, Weather, Winner,
};

fn mon(name: &str, moves: &[&str], item: &str) -> MonStatic {
    let (hp, stats) = match name {
        "Alakazam" => (161, [101, 96, 186, 136, 171]),
        "Primeape" => (171, [156, 111, 111, 121, 146]),
        "Machamp" => (196, [181, 131, 116, 136, 106]),
        "Jolteon" => (171, [116, 111, 161, 146, 181]),
        "Electrode" => (166, [101, 121, 131, 131, 191]),
        "Gengar" => (166, [116, 111, 181, 126, 161]),
        "Raticate" => (161, [132, 111, 101, 121, 148]),
        "Blissey" => (361, [61, 61, 126, 186, 106]),
        "Magikarp" => (126, [61, 106, 66, 71, 131]),
        _ => panic!("missing stats for {name}"),
    };
    let mut ids = [0; 4];
    for (slot, name) in moves.iter().enumerate() {
        ids[slot] = move_from_name(name).unwrap();
    }
    let item = if item.is_empty() {
        ITEM_NONE
    } else {
        item_from_name(item).unwrap()
    };
    MonStatic::new(
        species_from_name(name).unwrap(),
        50,
        hp,
        stats,
        ids,
        item,
        1,
        TYPE_DARK,
        70,
        255,
    )
}

fn toss(name: &str) -> MonStatic {
    mon(name, &["Seismic Toss"], "")
}
fn battle(p1: &[MonStatic], p2: &[MonStatic]) -> (BattleState, BattleStatic) {
    let mut teams = [[MonStatic::default(); 3]; 2];
    teams[0][..p1.len()].copy_from_slice(p1);
    teams[1][..p2.len()].copy_from_slice(p2);
    let info = BattleStatic::new(teams[0], teams[1]);
    (init_battle(&info, &mut Gen5Rng::new(1)), info)
}

fn choice(s: &mut BattleState, i: &BattleStatic, a: [Action; 2]) {
    for side in 0..2 {
        let legal = legal_actions(s, i, side);
        assert!(legal.contains(a[side]) || (legal.is_empty() && a[side] == Action::PASS));
    }
    step_noop(s, i, a, &mut Gen5Rng::new(3));
}

#[test]
fn chip_witness_must_survive_sand_on_free_replacement() {
    // Both legal actions lose to the only reply, with no random damage rolls.
    let (mut s, i) = battle(&[toss("Alakazam"), toss("Primeape")], &[toss("Machamp")]);
    s.mons[0][0].set_hp(1);
    s.mons[0][1].set_hp(1);
    s.mons[1][0].set_hp(90);
    s.set_weather(Weather::Sandstorm, 3);
    let legal = legal_actions(&s, &i, 0);
    assert_eq!(legal.count(), 2);
    for k in 0..legal.count() {
        let mut t = s;
        choice(&mut t, &i, [legal.nth(k), Action(0)]);
        assert_eq!(t.winner(), Winner::P2);
    }
    let cert = certify_with_witness(&s, &i);
    let r = BoundSolver::new().solve(&s, &i, 0, &BoundConfig::default());
    assert!(cert.0 != Cert::P1Win && r.v_lo == 0.0, "{cert:?} {r:?}");
}

fn check_policy_reuse(side: usize) {
    let (mut s, i) = battle(
        &[mon("Alakazam", &["Reflect", "Seismic Toss"], "")],
        &[toss("Machamp")],
    );
    s.mons[0][0].set_hp(1);
    s.mons[1][0].set_hp(1);
    let (s, i) = if side == 1 {
        swap_battle_sides(&s, &i)
    } else {
        (s, i)
    };
    let mut t = s;
    choice(&mut t, &i, [Action(0); 2]);
    assert_eq!(t.winner(), if side == 0 { Winner::P2 } else { Winner::P1 });
    let mut solver = BoundSolver::new();
    let cfg = BoundConfig::default();
    let before = solver.solve(&s, &i, side, &cfg);
    assert_eq!(certify_with_witness(&s, &i).1, Some(Action(1)));
    assert_eq!(
        if side == 0 {
            &before.p1_lo_strat
        } else {
            &before.p2_hi_strat
        },
        &[0., 1.]
    );
    let report = solver.solve_policy_loss_threshold(&s, &i, side, &[1., 0.], 0.01, &cfg);
    assert!(report.policy_loss.lo > 0.99);
    let after = solver.solve(&s, &i, side, &cfg);
    assert_eq!(after.stop, BoundStop::ExactClosed);
    assert_eq!(after.bounds(), before.bounds());
    let policy = if side == 0 {
        &after.p1_lo_strat
    } else {
        &after.p2_hi_strat
    };
    assert_eq!(policy, &[0., 1.], "{after:?}");
}

#[test]
fn p1_policy_query_keeps_winning_witness() {
    check_policy_reuse(0)
}
#[test]
fn p2_policy_query_keeps_winning_witness() {
    check_policy_reuse(1)
}

#[test]
fn graph_watermark_reuses_canonical_and_closed_roots_then_resets() {
    let (mut s, i) = battle(&[toss("Alakazam")], &[toss("Machamp")]);
    let cfg = BoundConfig {
        node_budget: 4,
        work_budget: 0,
        ..Default::default()
    };
    let mut solver = BoundSolver::new();
    for hp in 1..=3 {
        s.mons[1][0].set_hp(hp);
        assert_eq!(solver.solve(&s, &i, 0, &cfg).nodes, hp as usize);
    }
    s.set_turn(500);
    s.set_last_move_slot(1, 0);
    assert_eq!(solver.solve(&s, &i, 0, &cfg).nodes, 3);
    s.mons[1][0].set_hp(1);
    let cached = solver.solve(&s, &i, 0, &cfg);
    assert_eq!(
        (cached.nodes, cached.work_spent, cached.cert_hits),
        (3, 0, 3)
    );
    s.mons[1][0].set_hp(4);
    let new = solver.solve(&s, &i, 0, &cfg);
    assert_eq!((new.nodes, new.cert_hits), (1, 1));
    solver.clear();
    assert_eq!(solver.node_count(), 0);
}

#[test]
fn hard_switch_witness_maps_nonzero_slot_and_both_seats() {
    let (mut s, i) = battle(
        &[
            mon("Magikarp", &["Splash"], ""),
            MonStatic::default(),
            toss("Alakazam"),
        ],
        &[toss("Machamp")],
    );
    s.mons[1][0].set_hp(1);
    for side in 0..2 {
        let (s, i) = if side == 1 {
            swap_battle_sides(&s, &i)
        } else {
            (s, i)
        };
        let w = Action::switch_slot(2);
        assert_eq!(certify_with_witness(&s, &i).1, Some(w));
        let r = BoundSolver::new().solve(&s, &i, side, &BoundConfig::default());
        let (a, p) = if side == 0 {
            (r.p1_actions, r.p1_lo_strat)
        } else {
            (r.p2_actions, r.p2_hi_strat)
        };
        assert_eq!((a, p), (vec![Action(0), w], vec![0., 1.]));
        let mut t = s;
        let mut acts = [Action(0); 2];
        acts[side] = w;
        choice(&mut t, &i, acts);
        choice(&mut t, &i, [Action(0); 2]);
        assert_eq!(t.winner(), if side == 0 { Winner::P1 } else { Winner::P2 });
    }
}

fn baton() -> (BattleState, BattleStatic) {
    let (mut s, i) = battle(
        &[
            mon("Jolteon", &["Baton Pass"], ""),
            toss("Primeape"),
            toss("Alakazam"),
        ],
        &[mon("Machamp", &["Protect"], "")],
    );
    choice(&mut s, &i, [Action(0); 2]);
    assert_eq!(s.phase(), Phase::BatonPassP1);
    assert!(s.stalled_this_turn(1));
    (s, i)
}

#[test]
fn swap_baton_pass_preserves_choice_owner() {
    let (s, i) = baton();
    let (t, j) = swap_battle_sides(&s, &i);
    assert_eq!(
        legal_actions(&t, &j, 1),
        legal_actions(&s, &i, 0),
        "{:?}",
        t.phase()
    );
}

#[test]
fn swap_protect_success_during_baton_pass() {
    let (s, i) = baton();
    let (t, _) = swap_battle_sides(&s, &i);
    assert_eq!(
        [t.stalled_this_turn(0), t.stalled_this_turn(1)],
        [true, false]
    );
}

#[test]
fn swap_turn_cut_clears_recharge_after_replacement() {
    let (mut s, i) = battle(
        &[
            mon("Electrode", &["Explosion"], ""),
            toss("Primeape"),
            toss("Alakazam"),
        ],
        &[mon("Machamp", &["Hyper Beam"], "")],
    );
    s.mons[0][0].set_hp(1);
    s.set_must_recharge(1, true);
    s.set_last_move_slot(1, 0);
    s.mons[1][0].pp[0] -= 1;
    s.set_reflect_turns(1, 3);
    choice(&mut s, &i, [Action(0), Action::FIGHT]);
    assert_eq!(s.phase(), Phase::ForceSwitchP1);
    assert_eq!(s.pending_move(), 2);
    let (mut t, j) = swap_battle_sides(&s, &i);
    choice(&mut s, &i, [Action::switch_slot(1), Action::PASS]);
    choice(&mut t, &j, [Action::PASS, Action::switch_slot(1)]);
    assert!(!s.must_recharge(1));
    assert!(!t.must_recharge(0), "swapped skipped mover still locked");
}

#[test]
fn heal_first_witness_keeps_the_only_win() {
    let (mut s, i) = battle(
        &[mon("Alakazam", &["Seismic Toss", "Recover"], "")],
        &[toss("Blissey")],
    );
    s.mons[0][0].set_hp(21);
    s.mons[1][0].set_hp(90);
    let mut t = s;
    choice(&mut t, &i, [Action(0); 2]);
    assert_eq!(t.winner(), Winner::P2);
    assert_eq!(certify_with_witness(&s, &i), (Cert::P1Win, Some(Action(1))));
    choice(&mut s, &i, [Action(1), Action(0)]);
    for _ in 0..2 {
        choice(&mut s, &i, [Action(0); 2]);
    }
    assert_eq!(s.winner(), Winner::P1);
}

#[test]
fn quick_claws_break_a_double_activation_tie_even_with_unequal_speeds() {
    let (mut s, i) = battle(
        &[mon("Alakazam", &["Seismic Toss"], "Quick Claw")],
        &[mon("Machamp", &["Seismic Toss"], "Quick Claw")],
    );
    for side in 0..2 {
        s.mons[side][0].set_hp(1);
    }
    // Guaranteed KOs in either direction make P1 win probability exactly P(P1 first).
    let ex = expand_cell_chance(&s, &i, [Action(0); 2], DamageRollMode::Exact39, 100, 1.0);
    assert_eq!(ex.pending_mass, 0.);
    assert!(ex
        .outcomes
        .iter()
        .all(|(_, t)| matches!(t.winner(), Winner::P1 | Winner::P2)));
    let p: f64 = ex
        .outcomes
        .iter()
        .filter(|(_, t)| t.winner() == Winner::P1)
        .map(|(mass, _)| mass)
        .sum();
    let q = 60. / 256.;
    assert_eq!(p, 1. - q + 0.5 * q * q);
    assert_eq!(
        eval_physics_detailed(&s, &i, [7; 2], false).speed_diff,
        2. * p - 1.
    );
}

#[test]
fn priority_beats_raw_speed() {
    let (mut s, i) = battle(
        &[mon("Jolteon", &["Thunderbolt"], "")],
        &[mon("Raticate", &["Quick Attack"], "")],
    );
    for side in 0..2 {
        s.mons[side][0].set_hp(1);
    }
    let mut t = s;
    choice(&mut t, &i, [Action(0); 2]);
    assert_eq!(t.winner(), Winner::P2);
    assert_eq!(eval_physics_detailed(&s, &i, [7; 2], false).speed_diff, -1.);
}

#[test]
fn waking_this_turn_does_not_skip_a_guaranteed_ko() {
    let (mut s, i) = battle(&[toss("Alakazam")], &[toss("Machamp")]);
    for side in 0..2 {
        s.mons[side][0].set_hp(1);
    }
    s.mons[0][0].set_status(Status::Slp);
    s.mons[0][0].set_sleep_turns(1);
    let mut t = s;
    choice(&mut t, &i, [Action(0); 2]);
    assert_eq!(t.winner(), Winner::P1);
    let e = eval_physics_detailed(&s, &i, [7; 2], false);
    assert!(e.race_margin > 0., "{e:?}");
}

#[test]
fn fainting_does_not_improve_a_losing_matchup() {
    let (mut s, i) = battle(
        &[
            mon("Magikarp", &["Splash"], ""),
            toss("Primeape"),
            toss("Alakazam"),
        ],
        &[mon("Jolteon", &["Thunderbolt"], "")],
    );
    s.mons[0][0].set_hp(1);
    s.set_boost(1, gen2_castle_engine::state::stat_idx::SPA, 3);
    // Reproduce leaf_audit's isolated faint intervention.
    let mut t = s;
    t.mons[0][0].set_hp(0);
    t.mons[0][0].set_status(Status::Fnt);
    t.set_phase(Phase::ForceSwitchP1);
    let v = eval_s0(&s, &i);
    let dead = eval_s0(&t, &i);
    assert!(dead < v, "{v} -> {dead}");
}

#[test]
fn more_hp_against_super_fang() {
    let (mut s, i) = battle(
        &[mon("Alakazam", &["Seismic Toss", "Recover"], "")],
        &[mon("Raticate", &["Super Fang"], "")],
    );
    // Both hits leave 11 HP. An extra HP cannot worsen this matchup.
    let [prev, v] = [21, 22].map(|hp| {
        s.mons[0][0].set_hp(hp);
        [eval_s0(&s, &i), eval_s0_bellman(&s, &i)]
    });
    assert!(v[0] >= prev[0] && v[1] >= prev[1], "{prev:?} -> {v:?}");
}

#[test]
fn fixed_damage_has_no_critical_roll() {
    let (s, i) = battle(&[toss("Alakazam")], &[mon("Magikarp", &["Splash"], "")]);
    let mut t = s;
    choice(&mut t, &i, [Action(0); 2]);
    assert_eq!(s.active_mon(1).hp() - t.active_mon(1).hp(), 50);
    let dps = eval_physics_detailed(&s, &i, [7; 2], false).dps_diff;
    assert!((dps - 50. / 126.).abs() < 1e-12, "{dps}");
}

#[test]
fn thunder_accuracy_tracks_weather() {
    let (mut s, i) = battle(
        &[mon("Jolteon", &["Thunder"], "")],
        &[mon("Blissey", &["Softboiled"], "")],
    );
    let dps = |s: &BattleState| eval_physics_detailed(s, &i, [7; 2], false).dps_diff;
    let clear = dps(&s);
    s.set_weather(Weather::Rain, 3);
    let rain = dps(&s);
    s.set_weather(Weather::Sun, 3);
    let sun = dps(&s);
    assert!(rain > clear && clear > sun, "{rain} {clear} {sun}");
}

fn no_damage(a: MonStatic, b: MonStatic, sub: u8) {
    let (mut s, i) = battle(&[a], &[b]);
    s.sub_hp[1] = sub;
    let ex = expand_cell_chance(&s, &i, [Action(0); 2], DamageRollMode::Exact39, 256, 1.);
    assert!(ex.pending_mass < 1e-12 && !ex.outcomes.is_empty());
    for (_, t) in ex.outcomes {
        assert_eq!(t.active_mon(1).hp(), s.active_mon(1).hp());
        assert_eq!(t.sub_hp[1], sub);
    }
    assert_eq!(eval_physics_detailed(&s, &i, [7; 2], false).dps_diff, 0.);
}

#[test]
fn awake_snore_cannot_damage() {
    no_damage(
        mon("Primeape", &["Snore"], ""),
        mon("Magikarp", &["Splash"], ""),
        0,
    );
}
#[test]
fn dream_eater_cannot_damage_awake_target() {
    no_damage(
        mon("Gengar", &["Dream Eater"], ""),
        mon("Magikarp", &["Splash"], ""),
        0,
    );
}
#[test]
fn substitute_blocks_drain() {
    no_damage(
        mon("Gengar", &["Giga Drain"], ""),
        mon("Blissey", &["Softboiled"], ""),
        35,
    );
}
#[test]
fn double_kick_respects_ghost_immunity() {
    no_damage(
        mon("Jolteon", &["Double Kick"], ""),
        mon("Gengar", &["Confuse Ray"], ""),
        0,
    );
}
#[test]
fn super_fang_respects_ghost_immunity() {
    no_damage(
        mon("Raticate", &["Super Fang"], ""),
        mon("Gengar", &["Confuse Ray"], ""),
        0,
    );
}

#[test]
fn masked_evaluations_and_swaps_with_consumed_and_stolen_items() {
    let (mut s, i) = battle(
        &[
            mon("Gengar", &["Thief"], ""),
            mon("Jolteon", &["Thunder"], "Quick Claw"),
            toss("Machamp"),
        ],
        &[
            mon("Blissey", &["Softboiled"], "Leftovers"),
            mon("Magikarp", &["Splash"], "Gold Berry"),
            toss("Primeape"),
        ],
    );
    s.set_item_src(0, 0, 4);
    s.set_item_src(1, 0, 0);
    s.set_item_src(1, 1, 0);
    s.set_active_idx(1, 2);
    let (t, j) = swap_battle_sides(&s, &i);
    assert_eq!(swap_battle_sides(&t, &j), (s, i));
    let (b, k) = swap_bench_slots(&s, &i, 1);
    assert_eq!(swap_bench_slots(&b, &k, 1), (s, i));
    for mode in [false, true] {
        let v = eval_s0_masked(&s, &i, [1, 5], mode);
        assert_eq!(
            eval_s0_masked(&t, &j, [5, 1], mode).to_bits(),
            (1. - v).to_bits()
        );
        assert_eq!(eval_s0_masked(&b, &k, [1, 6], mode).to_bits(), v.to_bits());
        let mut teams = i.teams;
        teams[0][1] = mon("Alakazam", &["Recover"], "Leftovers");
        let mut u = s;
        u.mons[0][1].set_status(Status::Frz);
        u.mons[0][1].set_hp(1);
        assert_eq!(
            eval_s0_masked(&u, &BattleStatic::new(teams[0], teams[1]), [1, 5], mode).to_bits(),
            v.to_bits()
        );
    }
}

// Prove every continuation has a positive-probability losing line against
// the same opposing move. All chosen attacks hit, crit and roll 255.
fn forced_loss(s: BattleState, i: &BattleStatic, reply: Action, depth: usize) {
    if s.winner() == Winner::P2 {
        return;
    }
    assert!(depth > 0 && s.winner() == Winner::Ongoing, "{s:?}");
    let a = legal_actions(&s, i, 0);
    assert!(!a.is_empty());
    for k in 0..a.count() {
        forced_loss(critical_step(s, i, [a.nth(k), reply]), i, reply, depth - 1);
    }
}

fn critical_step(mut s: BattleState, i: &BattleStatic, acts: [Action; 2]) -> BattleState {
    struct Crit;
    impl gen2_castle_engine::BattleRng for Crit {
        fn random(&mut self, _: u32) -> u32 {
            0
        }
        fn damage_roll(&mut self) -> u32 {
            255
        }
    }
    for side in 0..2 {
        assert!(legal_actions(&s, i, side).contains(acts[side]));
    }
    step_noop(&mut s, i, acts, &mut Crit);
    s
}

#[test]
fn switching_does_not_extend_encore_into_the_next_turn() {
    let (mut s, i) = battle(
        &[
            mon("Alakazam", &["Encore"], ""),
            mon("Jolteon", &["Thunderbolt"], ""),
        ],
        &[mon("Raticate", &["Return", "Quick Attack"], "")],
    );
    s.mons[0][0].set_hp(1);
    s.mons[1][0].set_hp(1);
    s.set_encore_slot(1, 0);
    s.set_encore_turns(1, 1);
    s.set_last_move_slot(1, 0);
    let switch = Action::switch_slot(1);
    let t = critical_step(s, &i, [switch, Action(0)]);
    assert_eq!(t.encore_turns(1), 0);
    assert_eq!(t.active_idx(0), 1);
    forced_loss(t, &i, Action(1), 2);
    assert_ne!(certify_with_witness(&s, &i), (Cert::P1Win, Some(switch)));
}

// Both use their last Seismic Toss, leaving a 1 HP Struggle duel.
fn last_toss() -> (BattleState, BattleStatic) {
    let (mut s, i) = battle(&[toss("Alakazam")], &[toss("Machamp")]);
    for side in 0..2 {
        s.mons[side][0].set_hp(51);
        s.mons[side][0].pp[0] = 1;
    }
    (s, i)
}

#[test]
fn a_larger_node_budget_can_resume_the_same_root() {
    let (s, i) = last_toss();
    let cfg = BoundConfig {
        node_budget: 16,
        work_budget: 512,
        ..Default::default()
    };
    let mut solver = BoundSolver::new();
    let capped = solver.solve(
        &s,
        &i,
        0,
        &BoundConfig {
            node_budget: 1,
            ..cfg
        },
    );
    assert_eq!(capped.stop, BoundStop::NodeBudget);
    let fresh = BoundSolver::new().solve(&s, &i, 0, &cfg);
    assert_eq!(fresh.stop, BoundStop::ExactClosed);
    let resumed = solver.solve(&s, &i, 0, &cfg);
    assert_eq!(resumed.bounds(), fresh.bounds(), "{resumed:?} vs {fresh:?}");
}

#[test]
fn same_unfinished_root_keeps_progress_at_watermark() {
    let (mut s, i) = last_toss();
    let mut solver = BoundSolver::new();
    let cfg = BoundConfig {
        node_budget: 3,
        work_budget: 1,
        ..Default::default()
    };
    let mut closed = s;
    closed.mons[1][0].set_hp(1);
    solver.solve(&closed, &i, 0, &cfg);
    let r = solver.solve(&s, &i, 0, &cfg);
    assert_eq!(r.nodes, 3);
    s.set_turn(1023);
    let r = solver.solve(&s, &i, 0, &cfg);
    assert_eq!((r.nodes, r.work_spent), (3, 0));
    let mut new = s;
    new.mons[1][0].set_hp(52);
    let r = solver.solve(&new, &i, 0, &cfg);
    assert_eq!(r.nodes, 2);
}

#[test]
fn terminal_values_have_no_witness_or_legal_actions() {
    let (mut s, i) = battle(&[toss("Alakazam")], &[toss("Machamp")]);
    let mut solver = BoundSolver::new();
    for (w, c, v) in [
        (Winner::P1, Cert::P1Win, 1.),
        (Winner::P2, Cert::P2Win, 0.),
        (Winner::Tie, Cert::Draw, 0.5),
    ] {
        s.set_winner(w);
        let (t, j) = swap_battle_sides(&s, &i);
        assert_eq!(certify_with_witness(&s, &i), (c, None));
        assert_eq!(eval_s0(&s, &i), v);
        assert_eq!(eval_s0_bellman(&t, &j), 1. - v);
        let r = solver.solve(&s, &i, 0, &BoundConfig::default());
        assert_eq!((r.v_lo, r.v_hi, r.work_spent), (v, v, 0));
        assert!(r.p1_actions.is_empty() && r.p2_actions.is_empty());
    }
}
