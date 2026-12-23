//! S2b counterexamples. Use the engine's exact chance expansion to evaluate
//! one-turn games independently of both DAG compression and the Bayesian LP.
use gen2_castle_bot::{
    certify_with_witness, compute_public_obs_key, expand_cell_chance, nash::MAX_MAT, search_open,
    search_worlds, solve_bayesian_game, swap_bench_slots, BeliefDagBot, BeliefDagConfig, Cert,
    DamageRollMode, PublicTurnObs, SearchResult, WorldParticle, WorldPayoff, WorldSet,
};
use gen2_castle_engine::{
    dex_data::{item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK},
    init_battle, legal_actions, step_noop, Action, BattleState, BattleStatic, Gen5Rng, MonStatic,
    Phase, Winner,
};

fn mon(name: &str, hp: u16, stats: [u16; 5], moves: &[&str]) -> MonStatic {
    let mut ids = [0; 4];
    for (slot, name) in moves.iter().enumerate() {
        ids[slot] = move_from_name(name).unwrap();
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

fn machamp() -> MonStatic {
    mon("Machamp", 196, [181, 131, 116, 136, 106], &["Seismic Toss"])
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

fn pair(a: (BattleState, BattleStatic), b: (BattleState, BattleStatic)) -> WorldSet {
    let particles = [a, b]
        .into_iter()
        .map(|(state, info)| WorldParticle {
            state,
            info,
            weight: 0.5,
            raw_weight: 0.5,
            opp_picked: [0, 1, 2],
            own_picked: [0, 1, 2],
            threat_mask: 0,
        })
        .collect();
    WorldSet {
        particles,
        exact_cartesian: true,
        legal_picks: 1,
    }
}

// With one opponent reply and every outcome terminal, the best shared
// pure move attains the Bayesian value. No minimax solver is needed.
fn payoff(s: &BattleState, info: &BattleStatic, action: Action) -> f64 {
    let opp = legal_actions(s, info, 1);
    assert_eq!(opp.count(), 1);
    assert!(legal_actions(s, info, 0).contains(action));
    let ex = expand_cell_chance(
        s,
        info,
        [action, opp.first()],
        DamageRollMode::Exact39,
        8192,
        1.0,
    );
    assert!(ex.pending_mass < 1e-10);
    ex.outcomes
        .iter()
        .map(|(p, next)| {
            p * match next.winner() {
                Winner::P1 => 1.0,
                Winner::P2 => 0.0,
                Winner::Tie => 0.5,
                Winner::Ongoing => panic!("fixture must finish this turn"),
            }
        })
        .sum()
}

fn assert_bounds_contain(r: &SearchResult, exact: f64) {
    assert!(
        r.v_lo <= exact + 1e-9 && exact <= r.v_hi + 1e-9,
        "exact value {exact} outside [{}, {}], estimate {}",
        r.v_lo,
        r.v_hi,
        r.value
    );
}

fn wave() -> BeliefDagConfig {
    BeliefDagConfig {
        enable_endgame_solver: false,
        node_budget: 8,
        max_depth: 2,
        ..Default::default()
    }
}

#[test]
fn baton_pass_receiver_cannot_see_the_pending_enemy_move() {
    let passer = mon("Jolteon", 171, [116, 111, 161, 146, 181], &["Baton Pass"]);
    let foe = mon(
        "Snorlax",
        266,
        [161, 116, 116, 161, 81],
        &["Earthquake", "Return"],
    );
    let info = BattleStatic::new(
        [passer, machamp(), alakazam(&["Psychic"])],
        [foe, MonStatic::default(), MonStatic::default()],
    );
    let after = |slot| {
        let mut s = init_battle(&info, &mut Gen5Rng::new(1));
        step_noop(
            &mut s,
            &info,
            [Action(0), Action(slot)],
            &mut Gen5Rng::new(2),
        );
        assert_eq!(s.phase(), Phase::BatonPassP1);
        assert_eq!(s.pending_move(), slot);
        assert_eq!(legal_actions(&s, &info, 0).count(), 2);
        compute_public_obs_key(
            1,
            Action(0),
            &s,
            &info,
            0,
            PublicTurnObs {
                first_mover: 1,
                ..Default::default()
            },
        )
    };
    assert_eq!(after(0), after(1));
}

#[test]
fn open_certified_win_does_not_play_an_inaccurate_move() {
    let (s, info) = duel(alakazam(&["Psywave", "Psychic"]), machamp(), [1, 1]);
    assert_eq!(
        certify_with_witness(&s, &info),
        (Cert::P1Win, Some(Action(1)))
    );
    let r = search_open(&s, &info, 0, &Default::default(), 1);
    let actual = payoff(&s, &info, r.chosen_action);
    assert!(
        (actual - 1.0).abs() < 1e-9,
        "selected {:?} wins with probability {actual}",
        r.chosen_action
    );
}

#[test]
fn folded_certified_win_executes_the_common_witness() {
    let a = alakazam(&["Reflect", "Psychic"]);
    let mut other = machamp();
    other.item = item_from_name("Black Belt").unwrap();
    let mut first = machamp();
    first.item = item_from_name("Leftovers").unwrap();
    let ws = pair(duel(a, first, [1, 1]), duel(a, other, [1, 1]));
    for p in &ws.particles {
        assert_eq!(
            certify_with_witness(&p.state, &p.info),
            (Cert::P1Win, Some(Action(1)))
        );
        assert_eq!(payoff(&p.state, &p.info, Action(0)), 0.0);
    }
    let r = search_worlds(&ws, 0, &Default::default(), 1);
    assert_eq!(
        r.chosen_action,
        Action(1),
        "policy {:?}, security {:?}",
        r.policy,
        r.action_security
    );
}

fn scyther_game(hp: u16) -> (WorldSet, f64) {
    // Fast, frail Scyther must be hit with priority. Slow, bulky Scyther
    // can survive Quick Attack but cannot outrun Return.
    let own = mon(
        "Scyther",
        176,
        [161, 131, 106, 131, 145],
        &["Quick Attack", "Return"],
    );
    let foe = |def, spe| mon("Scyther", 176, [161, def, 106, 131, spe], &["Return"]);
    let ws = pair(
        duel(own, foe(86, 156), [1, hp]),
        duel(own, foe(131, 120), [1, hp]),
    );
    let mut rows = [0.0; 2];
    for (k, p) in ws.particles.iter().enumerate() {
        assert_eq!(
            certify_with_witness(&p.state, &p.info),
            (Cert::P1Win, Some(Action(k as u8)))
        );
        for (i, v) in rows.iter_mut().enumerate() {
            *v += p.weight * payoff(&p.state, &p.info, Action(i as u8));
        }
    }
    let exact = rows[0].max(rows[1]);
    assert!(exact < 1.0);
    (ws, exact)
}

#[test]
fn different_witnesses_do_not_prove_a_blind_win() {
    let (ws, exact) = scyther_game(26);
    assert_bounds_contain(&search_worlds(&ws, 0, &Default::default(), 1), exact);
}

fn check_wave(s: BattleState, info: BattleStatic) {
    let exact = payoff(&s, &info, Action(0));
    assert!(0.0 < exact && exact < 1.0);
    assert_eq!(payoff(&s, &info, Action(1)), 0.0);
    assert_bounds_contain(&search_open(&s, &info, 0, &wave(), 1), exact);
}

#[test]
fn psywave_uniform_damage_is_not_a_guaranteed_ko_on_hit() {
    let (s, info) = duel(alakazam(&["Psywave", "Reflect"]), machamp(), [1, 37]);
    check_wave(s, info);
}

#[test]
fn high_roll_ko_must_branch_on_focus_band_even_if_midroll_survives() {
    let mut foe = machamp();
    foe.item = item_from_name("Focus Band").unwrap();
    let tauros = mon(
        "Tauros",
        181,
        [151, 146, 91, 121, 161],
        &["Return", "Tail Whip"],
    );
    let (s, info) = duel(tauros, foe, [1, 75]);
    check_wave(s, info);
}

#[test]
fn depth_limit_on_best_line_does_not_starve_its_sibling() {
    let (s, info) = duel(
        alakazam(&["Seismic Toss", "Reflect"]),
        machamp(),
        [161, 135],
    );
    // Two distinct deterministic and nonterminal children, each expandable
    // once. A serial wave should reach both just as a two-node wave does.
    let run = |wave_batch| {
        search_open(
            &s,
            &info,
            0,
            &BeliefDagConfig {
                wave_batch,
                ..wave()
            },
            1,
        )
    };
    assert_eq!(run(2).nodes_expanded, 3);
    let serial = run(1);
    assert!(serial.v_hi - serial.v_lo > 0.99);
    assert_eq!(serial.nodes_expanded, 3);
}

#[test]
fn double_kick_damage_rolls_are_independent() {
    let jolteon = mon(
        "Jolteon",
        171,
        [116, 111, 161, 146, 181],
        &["Double Kick", "Agility"],
    );
    let (s, info) = duel(jolteon, machamp(), [1, 24]);
    check_wave(s, info);
}

#[test]
fn unfolded_root_cannot_assume_a_midpoint_ko_is_certain() {
    // The bulky Scyther falls to a midpoint Quick Attack but survives low rolls.
    let (ws, exact) = scyther_game(21);
    let cfg = BeliefDagConfig {
        d_fold: 0,
        ..Default::default()
    };
    assert_bounds_contain(&search_worlds(&ws, 0, &cfg, 1), exact);
}

#[test]
fn newly_confused_player_does_not_know_the_duration() {
    let gengar = mon("Gengar", 166, [116, 111, 181, 126, 161], &["Confuse Ray"]);
    let (s, info) = duel(alakazam(&["Reflect"]), gengar, [161, 166]);
    let ex = expand_cell_chance(&s, &info, [Action(0); 2], DamageRollMode::Exact39, 16, 1.0);
    assert_eq!(ex.outcomes.len(), 4);
    let key = |state: &BattleState| {
        compute_public_obs_key(
            1,
            Action(0),
            state,
            &info,
            0,
            PublicTurnObs {
                first_mover: 1,
                opp_move_id: gengar.moves[0],
                ..Default::default()
            },
        )
    };
    for (_, next) in &ex.outcomes {
        assert!(next.confusion_turns(0) > 0);
        assert_eq!(
            key(next),
            key(&ex.outcomes[0].1),
            "the same Confuse Ray emitted the same events"
        );
    }
}

#[test]
fn stolen_item_cannot_reveal_the_victims_bench_index() {
    let mut victim = machamp();
    victim.item = item_from_name("Leftovers").unwrap();
    let info = BattleStatic::new(
        [
            alakazam(&["Thief"]),
            MonStatic::default(),
            MonStatic::default(),
        ],
        [
            mon("Snorlax", 266, [161, 116, 116, 161, 81], &["Return"]),
            victim,
            alakazam(&["Psychic"]),
        ],
    );
    // Machamp switched out for Snorlax after Alakazam stole its Leftovers.
    let mut s = init_battle(&info, &mut Gen5Rng::new(1));
    s.set_item_src(0, 0, 5);
    s.set_item_src(1, 1, 0);
    let (other, other_info) = swap_bench_slots(&s, &info, 1);
    assert_ne!(s.item_src(0, 0), other.item_src(0, 0));
    assert_eq!(s.mon_item(&info, 0, 0), other.mon_item(&other_info, 0, 0));
    let key = |s, info| compute_public_obs_key(2, Action(0), s, info, 0, PublicTurnObs::default());
    assert_eq!(key(&s, &info), key(&other, &other_info));
}

#[test]
fn stolen_item_identity_is_visible_even_with_identical_source_slot() {
    let key = |name| {
        let mut foe = machamp();
        foe.item = item_from_name(name).unwrap();
        let (mut s, info) = duel(alakazam(&["Thief"]), foe, [161, 196]);
        step_noop(&mut s, &info, [Action(0); 2], &mut Gen5Rng::new(2));
        assert_eq!(s.item_src(0, 0), 4);
        assert_eq!(s.mon_item(&info, 0, 0), foe.item);
        compute_public_obs_key(
            1,
            Action(0),
            &s,
            &info,
            0,
            PublicTurnObs {
                first_mover: 1,
                opp_move_id: foe.moves[0],
                ..Default::default()
            },
        )
    };
    assert_ne!(key("Black Belt"), key("Pink Bow"));
}

#[test]
fn lp_requires_one_shared_mix_but_independent_enemy_replies() {
    // At p = P(row 0), the value is (3 min(p,1-p) + p) / 4.
    // Unique maximum at 1/2. World B has just one enemy move.
    let mut a = WorldPayoff {
        weight: 0.75,
        n: 2,
        payoff: [[0.0; MAX_MAT]; MAX_MAT],
    };
    a.payoff[0][0] = 1.0;
    a.payoff[1][1] = 1.0;
    let mut b = WorldPayoff {
        weight: 0.25,
        n: 1,
        payoff: [[0.0; MAX_MAT]; MAX_MAT],
    };
    b.payoff[0][0] = 1.0;
    let sol = solve_bayesian_game(&[a, b], 2);
    assert!((sol.row_strat[0] - 0.5).abs() < 1e-10);
    assert!((sol.col_strats[0][0] - 1.0 / 3.0).abs() < 1e-10);
    assert!((sol.col_strats[1][0] - 1.0).abs() < 1e-10);
    assert!((sol.v_lo - 0.5).abs() < 1e-10 && (sol.v_hi - 0.5).abs() < 1e-10);
}

#[test]
fn unseen_enemy_pp_and_timer_changes_preserve_the_key() {
    let (mut s, info) = duel(alakazam(&["Reflect"]), machamp(), [161, 196]);
    s.set_confusion_turns(1, 2);
    let key = |st: &BattleState| {
        compute_public_obs_key(1, Action(0), st, &info, 0, PublicTurnObs::default())
    };
    let before = key(&s);
    s.active_mon_mut(1).pp[0] -= 1;
    s.set_confusion_turns(1, 4);
    assert_eq!(key(&s), before);
    s.set_confusion_turns(1, 0);
    assert_ne!(key(&s), before);
}

#[test]
fn scope_exit_on_wait_stays_inside_the_next_authoritative_action_list() {
    let mut bot = BeliefDagBot::new(0, 1);
    for line in [
        "|poke|p1|Machamp, L50, M",
        "|poke|p2|Alakazam, L50, M",
        "|switch|p1a: Machamp|Machamp, L50, M|196/196",
        "|switch|p2a: Alakazam|Alakazam, L50, M|161/161",
        "|turn|1",
        "|move|p2a: Alakazam|Future Sight|p1a: Machamp",
    ] {
        bot.push_line(line);
    }
    let wait = bot
        .choose(&serde_json::json!({"wait":true}), &[], false)
        .unwrap();
    assert!(wait.choice.is_none());
    assert!(bot.observer().out_of_scope);
    let allowed = ["switch 2".to_owned(), "switch 3".to_owned()];
    let decision = bot
        .choose(&serde_json::json!({"forceSwitch":[true]}), &allowed, true)
        .unwrap();
    assert!(allowed.contains(&decision.choice.unwrap()));
    assert_eq!(decision.iters, 0);
}
