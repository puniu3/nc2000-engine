//! Round-trip live Castle decisions through the same public feed as blind self-play.
//! Only compare publicly determined quantities. Give the builder the true sets to
//! separate tracking errors from uncertainty about the opponent's moves or picks.
use gen2_castle_bot::{
    castle_engine_observer_config, init_battle_with_observers, materialize_world,
    step_with_observers, synthesize_mon_static, Observer, OwnTeamState,
};
use gen2_castle_engine::{
    dex_data::{move_from_name, species_from_name, ITEM_MYSTERYBERRY, ITEM_NONE, MOVE_NONE},
    legal_actions,
    state::vol_flag,
    Action, BattleRng, BattleState, BattleStatic, MonStatic, Phase,
};

const PICK: [usize; 3] = [0, 1, 2];
const FIRST: Action = Action::move_slot(0);
const SECOND: Action = Action::move_slot(1);

struct Mid;
impl BattleRng for Mid {
    fn random(&mut self, n: u32) -> u32 {
        n / 2
    }
}

fn mon(name: &str, moves: &[&str]) -> MonStatic {
    let mut ids = [MOVE_NONE; 4];
    for (slot, name) in ids.iter_mut().zip(moves) {
        *slot = move_from_name(name).unwrap();
    }
    let mut m = synthesize_mon_static(
        species_from_name(name).unwrap(),
        50,
        1,
        ITEM_NONE,
        ids,
        None,
        u16::MAX,
        None,
    );
    m.moves = ids; // Preserve test slot order after synthesis.
    m
}

struct Game {
    teams: [[MonStatic; 6]; 2],
    state: BattleState,
    info: BattleStatic,
    obs: [Observer; 2],
    log: Vec<String>,
}

impl Game {
    fn new(a: MonStatic, b: MonStatic) -> Self {
        let teams = [a, b].map(|lead| {
            [
                lead,
                mon("Marowak", &["Earthquake"]),
                fighting_hidden_power(),
                mon("Jolteon", &["Thunderbolt"]),
                mon("Cloyster", &["Surf"]),
                mon("Skarmory", &["Drill Peck"]),
            ]
        });
        let (state, info, obs) = init_battle_with_observers(
            &teams,
            &[PICK; 2],
            &mut Mid,
            castle_engine_observer_config(),
        );
        Self {
            teams,
            state,
            info,
            obs,
            log: vec![],
        }
    }

    fn play(&mut self, a: Action, b: Action) {
        for (s, act) in [a, b].into_iter().enumerate() {
            let legal = legal_actions(&self.state, &self.info, s);
            assert!(
                if legal.is_empty() {
                    act == Action::PASS
                } else {
                    legal.contains(act)
                },
                "side {s} chose {act:?}, legal {legal:?}, log {:?}",
                self.log
            );
        }
        self.log.extend(step_with_observers(
            &mut self.state,
            &self.info,
            [a, b],
            &mut Mid,
            &mut self.obs,
        ));
        let errors = [0, 1].map(|pov| {
            let o = &self.obs[pov];
            assert!(!o.out_of_scope, "{:?}", self.log);
            o.verify_against_truth(&self.teams[pov ^ 1], &PICK)
        });
        assert!(
            errors.iter().all(Vec::is_empty),
            "{errors:?}, log {:?}",
            self.log
        );
    }

    fn own(&self, pov: usize) -> OwnTeamState {
        let mut own = OwnTeamState::from_roster_and_pick(self.teams[pov], PICK);
        for i in PICK {
            own.live_hp[i] = Some(self.state.mons[pov][i].hp());
            own.live_pp[i] = Some(self.state.mons[pov][i].pp);
        }
        own
    }

    fn rebuild(&self, pov: usize) -> (BattleState, BattleStatic) {
        materialize_world(
            &self.obs[pov],
            &self.own(pov),
            PICK,
            PICK.map(|i| self.teams[pov ^ 1][i]),
        )
    }

    fn check_actions(&self, side: usize) {
        for pov in 0..2 {
            let (st, info) = self.rebuild(pov);
            assert_eq!(
                legal_actions(&st, &info, side),
                legal_actions(&self.state, &self.info, side),
                "pov {pov}, side {side}, observed Rollout {}, actual {}, log {:?}",
                st.rollout_cnt(side),
                self.state.rollout_cnt(side),
                self.log
            );
        }
    }
}

#[test]
fn rollout_into_substitute_still_locks_attacker() {
    let mut g = Game::new(
        mon("Snorlax", &["Rollout", "Rest"]),
        mon("Starmie", &["Substitute"]),
    );
    g.play(FIRST, FIRST);
    assert_eq!(g.state.rollout_cnt(0), 1);
    assert!(!g.state.locked_first_hit_recv(1));
    g.check_actions(0);
}

#[test]
fn protect_cancels_a_rollout_continuation() {
    use gen2_castle_bot::{
        build_worlds_from_obs, search_worlds, BeliefDagConfig, BeliefPool, WorldBuilderConfig,
    };
    let mut g = Game::new(
        mon("Snorlax", &["Rollout", "Rest"]),
        mon("Blastoise", &["Rain Dance", "Protect"]),
    );
    g.play(FIRST, FIRST);
    assert_eq!(g.state.rollout_cnt(0), 1);
    g.check_actions(0);
    g.play(Action::FIGHT, SECOND);
    assert_eq!(g.state.rollout_cnt(0), 0);
    // Exercise the blind probe's decision path with no access to opponent sets.
    let (_, ws) = build_worlds_from_obs(
        &g.obs[0],
        &BeliefPool::empty(),
        &g.own(0),
        None,
        &WorldBuilderConfig::default(),
    );
    assert!(!ws.particles.is_empty());
    let cfg = BeliefDagConfig {
        node_budget: 1,
        ..BeliefDagConfig::default()
    };
    let result = search_worlds(&ws, 0, &cfg, 42);
    let legal = legal_actions(&g.state, &g.info, 0);
    assert!(
        legal.contains(result.chosen_action),
        "blind search chose {:?} from {:?}, legal {legal:?}, log {:?}",
        result.chosen_action,
        result.own_actions,
        g.log
    );
    g.check_actions(0);
}

#[test]
fn sleep_talk_rollout_does_not_force_fight() {
    let mut g = Game::new(
        mon("Snorlax", &["Sleep Talk", "Rollout"]),
        mon("Jynx", &["Lovely Kiss"]),
    );
    g.play(FIRST, FIRST);
    assert!(
        g.log
            .iter()
            .any(|l| l.contains("|rollout|") && l.contains("[from] move: Sleep Talk")),
        "{:?}",
        g.log
    );
    assert_eq!(g.state.rollout_cnt(0), 0);
    g.check_actions(0);
}

#[test]
fn rapid_spin_removes_seed_from_rebuilt_world() {
    let mut g = Game::new(
        mon("Venusaur", &["Leech Seed"]),
        mon("Donphan", &["Rapid Spin"]),
    );
    g.play(FIRST, FIRST);
    assert!(
        g.log
            .iter()
            .any(|l| l.starts_with("|-start|") && l.ends_with("|Leech Seed")),
        "{:?}",
        g.log
    );
    assert!(!g.state.has_vol(1, vol_flag::LEECH_SEED));
    for pov in 0..2 {
        assert!(
            !g.rebuild(pov).0.has_vol(1, vol_flag::LEECH_SEED),
            "{:?}",
            g.log
        );
    }
}

#[test]
fn failed_second_perish_song_does_not_steal_caster_credit() {
    let mut g = Game::new(
        mon("Gengar", &["Perish Song"]),
        mon("Lapras", &["Perish Song"]),
    );
    g.play(FIRST, FIRST);
    let actual = [0, 1].map(|s| g.state.perish_caster(s));
    assert_eq!(actual, [true, false]);
    for o in &g.obs {
        assert_eq!(
            [0, 1].map(|s| o.sides[s].perish_caster),
            actual,
            "{:?}",
            g.log
        );
    }
}

#[test]
fn spite_overkill_cannot_reduce_mystery_berry_restoration() {
    let mut lead = mon("Starmie", &["Rain Dance"]);
    lead.item = ITEM_MYSTERYBERRY;
    let mut g = Game::new(lead, mon("Gengar", &["Spite"]));
    // 8 PP -> 7 -> 3 -> 2 -> 0. The second Spite rolls 4 but can only drain 2.
    g.play(FIRST, FIRST);
    assert_eq!(g.state.active_mon(0).pp[0], 3);
    g.play(FIRST, FIRST);
    assert_eq!(g.state.active_mon(0).pp[0], 5);
    assert_eq!(g.rebuild(1).0.active_mon(0).pp[0], 5, "{:?}", g.log);
}

#[test]
fn weather_ticks_when_a_ko_turn_resumes_after_replacement() {
    let mut g = Game::new(
        mon("Starmie", &["Rain Dance"]),
        mon("Gengar", &["Explosion"]),
    );
    g.play(FIRST, FIRST);
    assert_eq!(g.state.phase(), Phase::ForceSwitchBoth, "{:?}", g.log);
    g.play(Action::switch_slot(1), Action::switch_slot(1));
    assert_eq!(g.state.weather_turns(), 4);
    for o in &g.obs {
        assert_eq!(o.weather_turns, g.state.weather_turns(), "{:?}", g.log);
    }
}

fn fighting_hidden_power() -> MonStatic {
    use gen2_castle_engine::dex_data::TYPE_FIGHTING;
    let m = mon("Machamp", &["Hidden Power"]);
    synthesize_mon_static(
        m.species,
        50,
        1,
        ITEM_NONE,
        m.moves,
        Some(TYPE_FIGHTING),
        u16::MAX,
        None,
    )
}

#[test]
fn switching_out_foresight_user_must_not_rule_out_true_hidden_power() {
    let mut g = Game::new(mon("Noctowl", &["Foresight"]), mon("Gengar", &["Rest"]));
    g.play(FIRST, FIRST);
    assert!(g.state.has_foresight(1));
    g.play(Action::switch_slot(2), FIRST);
    assert!(!g.state.has_foresight(1));
    // The immunity must remain consistent with Machamp's real Hidden Power type.
    g.play(FIRST, FIRST);
    assert!(!g.obs[1].sides[1].foresight);
}

#[test]
fn destiny_bond_expires_after_foes_nonlethal_action() {
    let mut g = Game::new(mon("Gengar", &["Destiny Bond"]), mon("Snorlax", &["Curse"]));
    g.play(FIRST, FIRST);
    assert!(g.log.iter().any(|l| l.ends_with("|Destiny Bond")));
    assert!(!g.state.has_vol(0, vol_flag::DESTINY_BOND));
    for pov in 0..2 {
        assert!(
            !g.rebuild(pov).0.has_vol(0, vol_flag::DESTINY_BOND),
            "{:?}",
            g.log
        );
    }
}

#[test]
fn skipped_recharge_expires_even_when_search_starts_at_replacement() {
    use gen2_castle_engine::step_noop;
    let mut g = Game::new(
        mon("Snorlax", &["Hyper Beam", "Rest"]),
        mon("Electrode", &["Reflect", "Explosion"]),
    );
    g.play(FIRST, FIRST);
    assert!(g.state.must_recharge(0));
    g.check_actions(0);
    g.play(Action::FIGHT, SECOND);
    assert_eq!(g.state.phase(), Phase::ForceSwitchP2, "{:?}", g.log);
    // P2 must evaluate a replacement now, before the next |turn| line is available.
    let (mut at_choice, info) = g.rebuild(1);
    let switch = Action::switch_slot(1);
    step_noop(&mut at_choice, &info, [Action::PASS, switch], &mut Mid);
    g.play(Action::PASS, switch);
    assert!(!g.state.must_recharge(0));
    g.check_actions(0);
    assert_eq!(
        legal_actions(&at_choice, &info, 0),
        legal_actions(&g.state, &g.info, 0),
        "{:?}",
        g.log
    );
}

#[test]
fn perish_replacement_does_not_run_end_of_turn_twice() {
    use gen2_castle_engine::step_noop;
    let mut g = Game::new(
        mon("Lapras", &["Perish Song", "Rest"]),
        mon("Rhydon", &["Rest", "Sandstorm"]),
    );
    g.play(FIRST, FIRST);
    g.play(SECOND, FIRST);
    g.play(SECOND, FIRST);
    // Marowak and Rhydon are both immune, so there's no sand damage line
    // to hint that the weather phase already ran before Perish Song.
    g.play(Action::switch_slot(1), SECOND);
    assert_eq!(g.state.phase(), Phase::ForceSwitchP2, "{:?}", g.log);
    assert!(g.state.residuals_done());
    let (mut at_choice, info) = g.rebuild(1);
    let switch = Action::switch_slot(2);
    step_noop(&mut at_choice, &info, [Action::PASS, switch], &mut Mid);
    g.play(Action::PASS, switch);
    assert_eq!(g.state.active_mon(1).hp(), g.teams[1][2].max_hp());
    assert_eq!(
        at_choice.active_mon(1).hp(),
        g.state.active_mon(1).hp(),
        "{:?}",
        g.log
    );
}

#[test]
fn hyper_beam_ko_retains_recharge_through_replacement() {
    let mut g = Game::new(
        mon("Snorlax", &["Hyper Beam", "Rest"]),
        mon("Pikachu", &["Agility"]),
    );
    g.play(FIRST, FIRST);
    assert_eq!(g.state.phase(), Phase::ForceSwitchP2, "{:?}", g.log);
    g.play(Action::PASS, Action::switch_slot(1));
    assert!(g.state.must_recharge(0));
    g.check_actions(0);
}

#[test]
fn action_q_covers_tied_kos_and_a_losing_move_in_both_search_paths() {
    use gen2_castle_bot::{search_open, BeliefDagConfig};
    let empty = MonStatic::default();
    let info = BattleStatic::new(
        [
            mon("Alakazam", &["Psychic", "Substitute", "Thunder Punch"]),
            empty,
            empty,
        ],
        [mon("Snorlax", &["Body Slam"]), empty, empty],
    );
    let mut st = BattleState::new(&info);
    for side in 0..2 {
        st.active_mon_mut(side).set_hp(1);
    }
    for solver in [false, true] {
        let cfg = BeliefDagConfig {
            node_budget: 1,
            enable_endgame_solver: solver,
            bound_work_budget: 256,
            ..BeliefDagConfig::default()
        };
        let result = search_open(&st, &info, 0, &cfg, 1);
        assert_eq!(result.own_actions, [FIRST, SECOND, Action::move_slot(2)]);
        assert_eq!(result.action_q.len(), 3);
        for (&q, expected) in result.action_q.iter().zip([1., 0., 1.]) {
            assert!(
                (q - expected).abs() < 1e-10,
                "solver={solver}, {:?}",
                result.action_q
            );
        }
    }
}

#[test]
fn bayesian_row_ev_prices_off_support_moves_against_mixed_replies() {
    use gen2_castle_bot::{nash::MAX_MAT, solve_bayesian_game, WorldPayoff};
    let mut a = WorldPayoff {
        weight: 3.,
        n: 2,
        payoff: [[0.; MAX_MAT]; MAX_MAT],
    };
    let mut b = WorldPayoff {
        weight: 1.,
        n: 1,
        payoff: [[0.; MAX_MAT]; MAX_MAT],
    };
    // A's first two rows force a 50/50 reply. B has a single legal reply.
    a.payoff[0][0] = 1.;
    a.payoff[1][1] = 1.;
    a.payoff[2][..2].copy_from_slice(&[0.1, 0.3]);
    b.payoff[0][0] = 0.5;
    b.payoff[1][0] = 0.5;
    b.payoff[2][0] = 0.25;
    let sol = solve_bayesian_game(&[a, b], 3);
    for (i, expected) in [0.5, 0.5, 0.75 * 0.2 + 0.25 * 0.25].into_iter().enumerate() {
        assert!((sol.row_ev[i] - expected).abs() < 1e-10, "{sol:?}");
    }
    assert!((sol.row_security[2] - (0.75 * 0.1 + 0.25 * 0.25)).abs() < 1e-10);
}
