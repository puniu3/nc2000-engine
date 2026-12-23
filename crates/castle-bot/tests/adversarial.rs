//! Refutations cover every legal P1 choice under a fixed opposing response.
//! One positive-probability refutation suffices to disprove a guaranteed win.
use gen2_castle_bot::{
    certify_position, expand_cell_chance, BoundConfig, BoundSolver, Cert, DamageRollMode,
};
use gen2_castle_engine::{
    dex_data::{item_from_name, move_from_name, species_from_name, ITEM_NONE, TYPE_DARK},
    init_battle, legal_actions, step_noop, Action, BattleRng, BattleState, BattleStatic, Gen5Rng,
    MonStatic, Winner,
};

fn mon(name: &str, hp: u16, stats: [u16; 5], moves: &[&str], item: &str) -> MonStatic {
    let mut ids = [0; 4];
    for (i, m) in moves.iter().enumerate() {
        ids[i] = move_from_name(m).unwrap();
    }
    MonStatic::new(
        species_from_name(name).unwrap(),
        50,
        hp,
        stats,
        ids,
        if item.is_empty() {
            ITEM_NONE
        } else {
            item_from_name(item).unwrap()
        },
        1,
        TYPE_DARK,
        70,
        255,
    )
}

fn duel(a: MonStatic, b: MonStatic, hp: [u16; 2]) -> (BattleStatic, BattleState) {
    let empty = MonStatic::default();
    let info = BattleStatic::new([a, empty, empty], [b, empty, empty]);
    let mut s = init_battle(&info, &mut Gen5Rng::new(1));
    for (side, h) in hp.into_iter().enumerate() {
        assert!(h <= s.active_mon(side).hp());
        s.mons[side][0].set_hp(h);
    }
    (info, s)
}

// Hit on all ordinary accuracy checks, no crit or secondary.
struct Hit(u32);
impl BattleRng for Hit {
    fn random(&mut self, n: u32) -> u32 {
        n / 2
    }
    fn damage_roll(&mut self) -> u32 {
        self.0
    }
}

fn refute(info: &BattleStatic, root: BattleState, line: &[(Action, u32)]) {
    let mut s = root;
    for &(reply, roll) in line {
        let own = legal_actions(&s, info, 0);
        assert_eq!(own.count(), 1);
        assert!(legal_actions(&s, info, 1).contains(reply));
        step_noop(&mut s, info, [own.first(), reply], &mut Hit(roll));
    }
    assert_eq!(
        s.winner(),
        Winner::P2,
        "remaining HP {:?}",
        [s.active_mon(0).hp(), s.active_mon(1).hp()]
    );
    assert_ne!(certify_position(&root, info), Cert::P1Win);
}

fn machamp() -> MonStatic {
    mon(
        "Machamp",
        196,
        [181, 131, 116, 136, 106],
        &["Seismic Toss"],
        "",
    )
}
fn tauros(moves: &[&str]) -> MonStatic {
    mon("Tauros", 181, [151, 146, 91, 121, 161], moves, "")
}

#[test]
fn snore_while_awake() {
    let (info, s) = duel(tauros(&["Snore"]), machamp(), [50, 1]);
    refute(&info, s, &[(Action(0), 217)]);
}

#[test]
fn forced_fight_is_rollout_not_struggle() {
    let (info, mut s) = duel(
        mon("Articuno", 196, [136, 151, 146, 176, 136], &["Return"], ""),
        mon("Miltank", 201, [131, 156, 91, 121, 151], &["Rollout"], ""),
        [60, 10],
    );
    s.set_last_move_slot(1, 0);
    s.set_rollout_slot(1, 0);
    s.set_rollout_cnt(1, 1);
    s.set_locked_first_hit_recv(0, true);
    s.mons[1][0].pp[0] -= 1;
    refute(&info, s, &[(Action::FIGHT, 255)]);
}

#[test]
fn hyper_beam_recharge_expires() {
    let (info, mut s) = duel(
        machamp(),
        mon(
            "Alakazam",
            161,
            [101, 96, 186, 136, 171],
            &["Hyper Beam", "Psychic"],
            "",
        ),
        [80, 80],
    );
    s.set_last_move_slot(1, 0);
    s.set_must_recharge(1, true);
    s.mons[1][0].pp[0] -= 1;
    refute(&info, s, &[(Action::FIGHT, 217), (Action(1), 255)]);
}

#[test]
fn encore_expires_before_second_hit() {
    let (info, mut s) = duel(
        machamp(),
        mon(
            "Alakazam",
            161,
            [101, 96, 186, 136, 171],
            &["Seismic Toss", "Psychic"],
            "",
        ),
        [110, 80],
    );
    s.set_encore_slot(1, 0);
    s.set_encore_turns(1, 1);
    s.set_last_move_slot(1, 0);
    refute(&info, s, &[(Action(0), 217), (Action(1), 217)]);
}

#[test]
fn stronger_first_hit_triggers_gold_berry() {
    // Min Return does exactly 85/170. A slightly higher roll enables the heal.
    let (info, s) = duel(
        tauros(&["Return"]),
        mon(
            "Primeape",
            170,
            [156, 103, 111, 121, 146],
            &["Seismic Toss"],
            "Gold Berry",
        ),
        [75, 170],
    );
    refute(&info, s, &[(Action(0), 220), (Action(0), 217)]);
}

#[test]
fn threshold_on_certified_nonterminal_root() {
    let (info, s) = duel(tauros(&["Return", "Hyper Beam"]), machamp(), [1, 1]);
    assert_eq!(certify_position(&s, &info), Cert::P1Win);
    // Hyper Beam misses with positive probability and Seismic Toss punishes it.
    let r = BoundSolver::new().solve_policy_loss_threshold(
        &s,
        &info,
        0,
        &[0., 1.],
        0.01,
        &BoundConfig::default(),
    );
    assert!(r.policy_loss.lo > 0.01, "{r:?}");
}

fn damage_race() -> (BattleStatic, BattleState) {
    duel(tauros(&["Return"]), machamp(), [50, 75])
}

#[test]
fn exact_query_after_screening() {
    let (info, s) = damage_race();
    let mut solver = BoundSolver::new();
    let cfg = BoundConfig {
        eps: 0.,
        ..Default::default()
    };
    let approx = solver.solve(
        &s,
        &info,
        0,
        &BoundConfig {
            roll_mode: DamageRollMode::Mid1,
            ..cfg.clone()
        },
    );
    let exact = solver.solve(&s, &info, 0, &cfg);
    let fresh = BoundSolver::new().solve(&s, &info, 0, &cfg);
    let ex = expand_cell_chance(&s, &info, [Action(0); 2], DamageRollMode::Exact39, 1000, 1.);
    let p = ex
        .outcomes
        .iter()
        .filter(|(_, st)| st.winner() == Winner::P1)
        .map(|(p, _)| p)
        .sum::<f64>();
    assert!(p > 0. && p < 1. && ex.pending_mass < 1e-12);
    assert!((fresh.mid() - p).abs() < 1e-10);
    assert!(
        exact.v_lo <= p + 1e-10 && exact.v_hi >= p - 1e-10,
        "p={p} screening={} reused={exact:?}",
        approx.mid()
    );
}

#[test]
fn work_budget_limits_initial_expansion() {
    let (info, s) = damage_race();
    let cfg = BoundConfig {
        work_budget: 1,
        ..Default::default()
    };
    let r = BoundSolver::new().solve(&s, &info, 0, &cfg);
    assert!(r.work_spent <= cfg.work_budget, "{r:?}");
}

// Independent of all certificates, graph pruning and corner selection. Each move
// pair is forced. Expand every roll until KO, checking conservation at each ply.
fn forced_value(s: &BattleState, info: &BattleStatic, depth: usize) -> f64 {
    match s.winner() {
        Winner::P1 => return 1.,
        Winner::P2 => return 0.,
        Winner::Tie => return 0.5,
        Winner::Ongoing => {}
    }
    assert!(depth > 0);
    let acts = [0, 1].map(|side| {
        let mask = legal_actions(s, info, side);
        assert_eq!(mask.count(), 1);
        mask.first()
    });
    let ex = expand_cell_chance(s, info, acts, DamageRollMode::Exact39, 1000, 1.);
    assert!(ex.pending_mass < 1e-12);
    assert!((ex.outcomes.iter().map(|(p, _)| p).sum::<f64>() - 1.).abs() < 1e-12);
    ex.outcomes
        .iter()
        .map(|(p, st)| p * forced_value(st, info, depth - 1))
        .sum()
}

#[test]
fn hp_bracket_across_future_berry_trigger() {
    // Two Returns into Reflect, then an unscreened Return. Taking more
    // damage on turn one can buy Machamp a Gold Berry heal on turn two.
    let (info, mut s) = duel(
        tauros(&["Return"]),
        mon(
            "Machamp",
            190,
            [181, 96, 116, 136, 106],
            &["Seismic Toss"],
            "Gold Berry",
        ),
        [130, 190],
    );
    s.set_reflect_turns(1, 2);
    let p = forced_value(&s, &info, 3);
    let cfg = BoundConfig {
        eps: 0.,
        ..Default::default()
    };
    let full = BoundSolver::new().solve(
        &s,
        &info,
        0,
        &BoundConfig {
            monotone_roll_bracket: false,
            ..cfg.clone()
        },
    );
    assert!((full.mid() - p).abs() < 1e-9, "p={p} full={full:?}");
    let r = BoundSolver::new().solve(&s, &info, 0, &cfg);
    assert!(
        r.v_lo <= p + 1e-9 && r.v_hi >= p - 1e-9,
        "p={p} bracketed={r:?}"
    );
}

#[test]
fn struggle_can_flinch_with_kings_rock() {
    struct CritFlinch;
    impl BattleRng for CritFlinch {
        fn random(&mut self, _: u32) -> u32 {
            0
        }
        fn damage_roll(&mut self) -> u32 {
            255
        }
    }
    let (info, mut root) = duel(
        machamp(),
        mon(
            "Primeape",
            171,
            [156, 111, 111, 121, 146],
            &["Return"],
            "Kings Rock",
        ),
        [65, 50],
    );
    root.mons[1][0].pp = [0; 4];
    let mut s = root;
    for _ in 0..2 {
        assert_eq!(
            legal_actions(&s, &info, 1).first(),
            Action::FIGHT,
            "winner={:?} hp={:?}",
            s.winner(),
            [s.active_mon(0).hp(), s.active_mon(1).hp()]
        );
        step_noop(&mut s, &info, [Action(0), Action::FIGHT], &mut CritFlinch);
    }
    assert_eq!(s.winner(), Winner::P2);
    assert_ne!(certify_position(&root, &info), Cert::P1Win);
}

// The foe always uses slot 0. Check even repeated switches and sacrifices.
fn refute_all(s: BattleState, info: &BattleStatic, depth: usize) {
    if s.winner() != Winner::Ongoing {
        assert_eq!(s.winner(), Winner::P2);
        return;
    }
    assert!(depth > 0);
    let mask = legal_actions(&s, info, 0);
    assert!(!mask.is_empty());
    assert!(legal_actions(&s, info, 1).contains(Action(0)));
    for i in 0..mask.count() {
        let mut child = s;
        step_noop(&mut child, info, [mask.nth(i), Action(0)], &mut Hit(217));
        refute_all(child, info, depth - 1);
    }
}

#[test]
fn switch_loses_foresight_on_ghost() {
    let empty = MonStatic::default();
    let info = BattleStatic::new(
        [
            mon(
                "Hitmonlee",
                156,
                [171, 104, 86, 161, 138],
                &["Foresight"],
                "",
            ),
            machamp(),
            empty,
        ],
        [
            mon(
                "Gengar",
                166,
                [116, 111, 181, 126, 161],
                &["Night Shade"],
                "",
            ),
            empty,
            empty,
        ],
    );
    let mut s = init_battle(&info, &mut Gen5Rng::new(1));
    s.mons[1][0].set_hp(40);
    step_noop(&mut s, &info, [Action(0); 2], &mut Hit(217));
    assert!(s.has_foresight(1));
    refute_all(s, &info, 8);
    assert_ne!(certify_position(&s, &info), Cert::P1Win);
}

#[test]
fn rain_expires_on_switch_turn() {
    let empty = MonStatic::default();
    let info = BattleStatic::new(
        [
            mon("Magikarp", 126, [61, 106, 66, 71, 131], &["Splash"], ""),
            mon("Starmie", 166, [126, 136, 151, 136, 166], &["Surf"], ""),
            empty,
        ],
        [machamp(), empty, empty],
    );
    let mut s = init_battle(&info, &mut Gen5Rng::new(1));
    s.mons[0][0].set_hp(1);
    s.mons[0][1].set_hp(65);
    s.mons[0][1].pp[0] = 1;
    s.mons[1][0].set_hp(90);
    s.set_weather(gen2_castle_engine::Weather::Rain, 1);
    refute_all(s, &info, 5);
    assert_ne!(certify_position(&s, &info), Cert::P1Win);
}

#[test]
fn pursuit_on_switch_exceeds_reported_damage_bound() {
    use gen2_castle_engine::{dex_data::MOVE_PURSUIT, step::exact_single_hit_bounds};
    let empty = MonStatic::default();
    let info = BattleStatic::new(
        [
            mon("Umbreon", 201, [116, 161, 111, 181, 116], &["Pursuit"], ""),
            empty,
            empty,
        ],
        [tauros(&["Return"]), machamp(), empty],
    );
    let mut s = init_battle(&info, &mut Gen5Rng::new(1));
    let bounds = exact_single_hit_bounds(&s, &info, 0, MOVE_PURSUIT, false, None);
    let hp = s.active_mon(1).hp();
    step_noop(
        &mut s,
        &info,
        [Action(0), Action::switch_slot(1)],
        &mut Hit(255),
    );
    let damage = hp - s.mons[1][0].hp();
    assert!(damage > 0);
    if let Some((_, max_nc, _)) = bounds {
        assert!(
            damage <= max_nc,
            "actual noncrit {damage}, upper bound {max_nc}"
        );
    }
}

#[test]
fn pain_split_can_heal_non_healer() {
    use gen2_castle_bot::{classify_stall, StallClass};
    let (info, s) = duel(
        mon(
            "Misdreavus",
            166,
            [111, 111, 136, 136, 136],
            &["Pain Split"],
            "",
        ),
        machamp(),
        [166, 20],
    );
    let mut child = s;
    step_noop(&mut child, &info, [Action(0); 2], &mut Hit(217));
    assert!(child.active_mon(1).hp() > s.active_mon(1).hp());
    if let Some(c @ StallClass::OneSided(_)) = classify_stall(&s, &info) {
        assert!(
            c.check_edge(&s, &child),
            "classified {c:?}, HP 20 -> {}",
            child.active_mon(1).hp()
        );
    }
}

// Castle #42 applies same-type bonus and Pink Bow despite neutral matchups.
#[test]
fn normal_struggle_can_ko_before_seismic_toss() {
    let (info, mut s) = duel(machamp(), tauros(&["Return"]), [60, 50]);
    s.mons[1][0].pp = [0; 4];
    let p = forced_value(&s, &info, 1);
    assert!(p < 1.);
    assert_ne!(
        certify_position(&s, &info),
        Cert::P1Win,
        "actual win probability {p}"
    );
}

#[test]
fn struggle_damage_matches_step_with_normal_bonuses() {
    use gen2_castle_engine::{dex_data::MOVE_STRUGGLE, step::exact_single_hit_bounds};
    let mut discrepancies = Vec::new();
    for (name, hp, stats, item) in [
        ("Tauros", 181, [151, 146, 91, 121, 161], ""),
        ("Primeape", 171, [156, 111, 111, 121, 146], "Pink Bow"),
        ("Tauros", 181, [151, 146, 91, 121, 161], "Pink Bow"),
    ] {
        let (info, mut s) = duel(
            mon(name, hp, stats, &["Return"], item),
            machamp(),
            [hp, 196],
        );
        s.mons[0][0].pp = [0; 4];
        let bounds = exact_single_hit_bounds(&s, &info, 0, MOVE_STRUGGLE, false, None);
        step_noop(&mut s, &info, [Action::FIGHT, Action(0)], &mut Hit(255));
        let actual = 196 - s.active_mon(1).hp();
        if let Some((_, maximum, _)) = bounds {
            if maximum != actual {
                discrepancies.push((name, item, maximum, actual));
            }
        }
    }
    assert!(
        discrepancies.is_empty(),
        "(species, item, reported, actual) {discrepancies:?}"
    );
}

#[test]
fn incremental_joint_roll_mass_and_deduplication() {
    use gen2_castle_bot::LazyCellChance;
    let (info, s) = duel(tauros(&["Return"]), tauros(&["Return"]), [181, 181]);
    let mut lazy = LazyCellChance::new(DamageRollMode::Exact39);
    for runs in [1, 24, 113, 997, 15000] {
        lazy.expand_more(&s, &info, [Action(0); 2], runs, 0.);
        let mass = lazy.outcomes.iter().map(|(_, p, _)| *p).sum::<f64>();
        assert!((mass + lazy.pending_mass() - 1.).abs() < 1e-10);
    }
    // Speed tie, two independent crit checks and two rolls. No crit can KO.
    assert_eq!(lazy.total_runs, 2 * 2 * 2 * 39 * 39);
    assert!(lazy.is_exhausted());
    let mut keys = std::collections::HashSet::new();
    let mut double_crit = 0.;
    for (key, p, child) in &lazy.outcomes {
        assert!(keys.insert(*key));
        if child.active_mon(0).hp() < 100 && child.active_mon(1).hp() < 100 {
            double_crit += p;
        }
    }
    assert!((double_crit - (17. / 256_f64).powi(2)).abs() < 1e-10);
}

#[test]
fn closed_game_still_requires_policy_refinement() {
    // Return guarantees the win. The game value closes immediately even
    // though Hyper Beam's first trace has not yet explored its miss.
    let (info, s) = duel(
        mon(
            "Tauros",
            181,
            [151, 146, 91, 121, 161],
            &["Return", "Hyper Beam"],
            "Quick Claw",
        ),
        mon("Slowbro", 201, [126, 161, 151, 131, 81], &["Psychic"], ""),
        [1, 1],
    );
    let cfg = BoundConfig {
        init_cell_runs: 1,
        ..Default::default()
    };
    let mut solver = BoundSolver::new();
    let r = solver.solve_policy_loss_threshold(&s, &info, 0, &[0., 1.], 0.01, &cfg);
    let ex = expand_cell_chance(
        &s,
        &info,
        [Action(1), Action(0)],
        DamageRollMode::Exact39,
        1000,
        1.,
    );
    let loss = ex
        .outcomes
        .iter()
        .filter(|(_, st)| st.winner() == Winner::P2)
        .map(|(p, _)| p)
        .sum::<f64>();
    assert!(loss > 0.01 && ex.pending_mass < 1e-12);
    let eager = BoundSolver::new().solve_policy_loss_threshold(
        &s,
        &info,
        0,
        &[0., 1.],
        0.01,
        &BoundConfig {
            init_cell_runs: 500,
            ..cfg
        },
    );
    assert!(eager.policy_loss.lo > 0.01, "{eager:?}");
    assert!(r.policy_loss.lo > 0.01, "loss={loss} {r:?}");
}

#[test]
fn berry_split_conserves_probability_by_item_state() {
    use gen2_castle_bot::chance::{cell_monotone_bracket_mask, BracketEval, LazyBracketChance};
    let (info, s) = duel(
        tauros(&["Return"]),
        mon(
            "Machamp",
            196,
            [181, 131, 116, 136, 106],
            &["Seismic Toss"],
            "Gold Berry",
        ),
        [181, 170],
    );
    let actions = [Action(0); 2];
    let mask = cell_monotone_bracket_mask(&s, &info, actions);
    if mask & 2 == 0 {
        return;
    } // Full enumeration is also sound.
    let mut br = LazyBracketChance::new(mask, 0);
    let mut out = vec![];
    let (_, fallback) = br.expand_more(&s, &info, actions, 1000, &mut out);
    if fallback {
        return;
    }
    assert!(br.is_exhausted());
    let ex = expand_cell_chance(&s, &info, actions, DamageRollMode::Exact39, 1000, 1.);
    let mut masses = [0.; 2];
    for ev in out {
        let (p, st) = match ev {
            BracketEval::Single { prob, state, .. } => (prob, state),
            BracketEval::SoundBracket {
                prob,
                s_worst,
                s_best,
                ..
            } => {
                assert_eq!(s_worst.mon_item(&info, 1, 0), s_best.mon_item(&info, 1, 0));
                (prob, s_worst)
            }
            _ => panic!("unresolved box"),
        };
        masses[usize::from(st.mon_item(&info, 1, 0) == ITEM_NONE)] += p;
    }
    assert!((masses.iter().sum::<f64>() - 1.).abs() < 1e-12);
    let consumed = ex
        .outcomes
        .iter()
        .filter(|(_, st)| st.mon_item(&info, 1, 0) == ITEM_NONE)
        .map(|(p, _)| p)
        .sum::<f64>();
    assert!(consumed > 0. && consumed < 1.);
    assert!((masses[1] - consumed).abs() < 1e-12);
}
