use std::sync::Arc;

use nc2000_bot::{
    adaptive_budget::BATTLE_CAP,
    preview::{MetaPool, MetaTeam},
    Agent, BlindAgent, RmConfig,
};
use nc2000_engine::{
    battle::{PokemonSet, SearchChoice},
    dex::Dex,
    state::Battle,
};

fn fixture() -> (Dex, Battle, Arc<MetaPool>) {
    let dex = conformance::load_dex();
    let team: Vec<PokemonSet> = [
        ("Snorlax", ["Return", "Earthquake", "Curse", "Rest"]),
        (
            "Zapdos",
            ["Thunderbolt", "Drill Peck", "Rest", "Sleep Talk"],
        ),
        ("Cloyster", ["Surf", "Ice Beam", "Spikes", "Explosion"]),
    ]
    .into_iter()
    .map(|(species, moves)| {
        serde_json::from_value(serde_json::json!({
            "name": species, "species": species, "level": 50, "moves": moves,
        }))
        .unwrap()
    })
    .collect();
    let battle = Battle::from_fixture(&dex, "1,2,3,4", &team, &team).unwrap();
    let pool = Arc::new(MetaPool {
        teams: vec![MetaTeam {
            id: "mirror".into(),
            sets: team,
            weight: None,
        }],
    });
    (dex, battle, pool)
}

fn agent(pool: &Arc<MetaPool>, iterations: u32) -> BlindAgent {
    BlindAgent::new(
        RmConfig {
            iterations,
            ..RmConfig::default()
        },
        Arc::clone(pool),
        0x7e57_1de5,
    )
}

fn enter_battle(battle: &mut Battle, dex: &Dex) {
    battle
        .apply_choices(dex, [Some(SearchChoice::Team([1, 2, 3])); 2])
        .unwrap();
}

#[test]
fn pondering_slice_boundaries_preserve_policy_rng_and_stats() {
    let (dex, mut battle, pool) = fixture();
    let preview = battle.clone();
    enter_battle(&mut battle, &dex);

    for (position, side, iterations, adaptive, is_preview) in [
        (preview, 0, 701, false, true),
        (battle.clone(), 1, 777, false, false),
        (battle, 0, 3517, true, false),
    ] {
        let choices = position.clone().legal_choices(&dex, side);
        assert!(choices.len() > 1);
        let make_agent = || {
            let agent = agent(&pool, iterations);
            if adaptive {
                agent.with_adaptive_battle_budget()
            } else {
                agent
            }
        };
        let mut cold = make_agent();
        let policy_bits =
            |policy: Vec<f64>| policy.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let expected = policy_bits(cold.root_policy(&position, &dex, side, &choices));

        // Finish synchronously from a partial slice or consume a previously finalized result.
        for last_slice in [7, u32::MAX] {
            let mut hot = make_agent();
            let initial_rng = hot.search_rng_state();
            let initial_stats = hot.root_search_stats();
            let initial = hot.prepare_decision(&position, &dex, side, &choices);
            assert_eq!(
                (initial.iterations, initial.target, initial.is_preview),
                (0, iterations, is_preview)
            );
            assert_eq!(hot.step_decision(&dex, 0), initial);
            let mut previous = initial;
            for budget in [1, 17, 0, 255, 2, last_slice] {
                let status = hot.step_decision(&dex, budget);
                assert!(status.iterations >= previous.iterations);
                assert!(status.iterations - previous.iterations <= budget);
                assert!(status.iterations <= status.target);
                assert_eq!(
                    hot.prepare_decision(&position, &dex, side, &choices),
                    status
                );
                previous = status;
            }
            assert_eq!(previous.done, last_slice == u32::MAX);
            if previous.done {
                assert_eq!(hot.step_decision(&dex, u32::MAX), previous);
            }
            assert_eq!(
                hot.search_rng_state(),
                initial_rng,
                "pondering committed RNG"
            );
            assert_eq!(
                hot.root_search_stats(),
                initial_stats,
                "pondering counted an unplayed decision"
            );
            assert_eq!(
                policy_bits(hot.root_policy(&position, &dex, side, &choices)),
                expected
            );
            assert_eq!(hot.search_rng_state(), cold.search_rng_state());
            assert_eq!(hot.root_search_stats(), cold.root_search_stats());
            assert!(hot.ponder_status().done);
            assert_eq!(hot.ponder_status().target, 0);
        }
    }
}

#[test]
fn pondering_cancel_restarts_and_does_not_commit_rng() {
    let (dex, mut battle, pool) = fixture();
    let preview = battle.legal_choices(&dex, 0);
    let mut hot = agent(&pool, 541);
    let mut cold = agent(&pool, 541);
    let initial_rng = hot.search_rng_state();

    hot.prepare_decision(&battle, &dex, 0, &preview);
    assert!(hot.step_decision(&dex, u32::MAX).done);
    hot.cancel_decision();
    assert_eq!(hot.search_rng_state(), initial_rng);
    assert_eq!(hot.step_decision(&dex, 10), hot.ponder_status());
    assert_eq!(hot.ponder_status().iterations, 0);
    assert_eq!(
        hot.prepare_decision(&battle, &dex, 0, &preview).iterations,
        0
    );

    // Supersede pending preview without consuming it through choose.
    hot.step_decision(&dex, 100);
    enter_battle(&mut battle, &dex);
    let choices = battle.legal_choices(&dex, 0);
    let status = hot.prepare_decision(&battle, &dex, 0, &choices);
    assert!(!status.is_preview);
    assert_eq!(status.iterations, 0);
    hot.step_decision(&dex, 111);
    hot.set_iterations(607);
    let status = hot.prepare_decision(&battle, &dex, 0, &choices);
    assert_eq!((status.iterations, status.target), (0, 607));
    hot.step_decision(&dex, 149);
    assert!(hot.prepare_decision(&battle, &dex, 0, &[]).done);
    assert_eq!(hot.ponder_status().target, 0);
    cold.set_iterations(607);
    assert_eq!(
        hot.choose(&battle, &dex, 0, &choices),
        cold.choose(&battle, &dex, 0, &choices)
    );
    assert_eq!(hot.search_rng_state(), cold.search_rng_state());
    assert_eq!(hot.root_search_stats(), cold.root_search_stats());
}

#[test]
fn pondering_adaptive_masked_singleton_finishes_without_iterations() {
    let (dex, _, pool) = fixture();
    let mut snorlax = pool.teams[0].sets[0].clone();
    snorlax.moves = vec!["Return".into(), "Sleep Talk".into()];
    let magikarp: PokemonSet = serde_json::from_value(serde_json::json!({
        "name": "Magikarp", "species": "Magikarp", "level": 50, "moves": ["Splash"],
    }))
    .unwrap();
    let mut battle = Battle::from_fixture(&dex, "1,2,3,4", &[snorlax], &[magikarp]).unwrap();
    battle.choose(&dex, 0, "team 1").unwrap();
    battle.choose(&dex, 1, "team 1").unwrap();
    let choices = battle.legal_choices(&dex, 0);
    assert_eq!(choices.len(), 2, "the useless move remains engine-legal");
    let mut hot = agent(&pool, u32::MAX).with_adaptive_battle_budget();
    let mut cold = agent(&pool, u32::MAX).with_adaptive_battle_budget();
    assert_eq!(
        hot.prepare_decision(&battle, &dex, 0, &choices).target,
        BATTLE_CAP
    );
    let status = hot.step_decision(&dex, 1);
    assert!(status.done);
    assert_eq!(status.iterations, 0);
    assert_eq!(hot.step_decision(&dex, u32::MAX), status);
    assert_eq!(hot.root_search_stats().unwrap().searches, 0);
    assert_eq!(hot.choose(&battle, &dex, 0, &choices), choices[0]);
    assert_eq!(cold.choose(&battle, &dex, 0, &choices), choices[0]);
    assert_eq!(hot.search_rng_state(), cold.search_rng_state());
    assert_eq!(hot.root_search_stats().unwrap().searches, 1);
}

#[test]
fn pondering_ready_preview_honors_new_own_preview_policy() {
    let (dex, mut battle, pool) = fixture();
    let choices = battle.legal_choices(&dex, 0);
    let mut hot = agent(&pool, 211);
    let old_choice = agent(&pool, 211).choose(&battle, &dex, 0, &choices);
    let weighted_choice = *choices
        .iter()
        .find(|&&choice| choice != old_choice)
        .unwrap();
    let preview_actions = nc2000_bot::preview::preview_actions();
    let policy = preview_actions
        .iter()
        .map(|&triple| f64::from(SearchChoice::Team(triple) == weighted_choice))
        .collect::<Vec<_>>();
    let mut cold = agent(&pool, 211).with_own_preview_policy(policy.clone());
    assert_eq!(cold.choose(&battle, &dex, 0, &choices), weighted_choice);

    hot.prepare_decision(&battle, &dex, 0, &choices);
    assert!(hot.step_decision(&dex, u32::MAX).done);
    assert_eq!(
        hot.with_own_preview_policy(policy)
            .choose(&battle, &dex, 0, &choices),
        weighted_choice,
        "a completed ponder silently ignored the newly configured policy"
    );
}

#[test]
fn pondering_partial_preview_restarts_for_new_opponent_pick_policy() {
    let (dex, mut battle, pool) = fixture();
    let choices = battle.legal_choices(&dex, 0);
    let mut hot = agent(&pool, 300);
    hot.prepare_decision(&battle, &dex, 0, &choices);
    assert_eq!(hot.step_decision(&dex, 57).iterations, 57);
    let mut policy = vec![0.0; nc2000_bot::preview::preview_actions().len()];
    policy[0] = 1.0;
    let mut configured = hot.with_opponent_pick_policy(policy, 0.01);
    assert_eq!(
        configured
            .prepare_decision(&battle, &dex, 0, &choices)
            .iterations,
        0,
        "pondering continued with the old opponent prior"
    );
}

#[test]
fn pondering_partial_battle_restarts_for_new_adaptive_cap() {
    let (dex, mut battle, pool) = fixture();
    enter_battle(&mut battle, &dex);
    let choices = battle.legal_choices(&dex, 0);
    let mut hot = agent(&pool, BATTLE_CAP + 123);
    hot.prepare_decision(&battle, &dex, 0, &choices);
    assert_eq!(hot.step_decision(&dex, 57).iterations, 57);
    let mut configured = hot.with_adaptive_battle_budget();
    let status = configured.prepare_decision(&battle, &dex, 0, &choices);
    assert_eq!(
        (status.iterations, status.target),
        (0, BATTLE_CAP),
        "pondering retained the pre-adaptive search driver and budget"
    );
}

#[test]
fn pondering_same_public_preview_invalidates_for_changed_own_speed_stat() {
    let (dex, mut original, pool) = fixture();
    let team = &pool.teams[0].sets;
    let mut trained_team = team.clone();
    trained_team[0].evs = Some([("spe".into(), 255)].into());
    let mut own_change = Battle::from_fixture(&dex, "1,2,3,4", &trained_team, team).unwrap();
    let mut hidden_change = Battle::from_fixture(&dex, "1,2,3,4", team, &trained_team).unwrap();
    let choices = original.legal_choices(&dex, 0);
    for variant in [&mut own_change, &mut hidden_change] {
        assert_eq!(
            variant.log, original.log,
            "preview history must be identical"
        );
        assert_eq!(variant.legal_choices(&dex, 0), choices);
    }
    assert_ne!(
        own_change.sides[0].roster[0].stored_stats[4],
        original.sides[0].roster[0].stored_stats[4],
    );
    assert_eq!(
        own_change.sides[0].roster[0].maxhp,
        original.sides[0].roster[0].maxhp,
    );

    let mut hot = agent(&pool, 200);
    hot.prepare_decision(&original, &dex, 0, &choices);
    let progress = hot.step_decision(&dex, 57);
    assert_eq!(
        hot.prepare_decision(&hidden_change, &dex, 0, &choices),
        progress
    );
    assert_eq!(
        hot.prepare_decision(&own_change, &dex, 0, &choices)
            .iterations,
        0,
        "reused a position with the previous team's own speed stat"
    );
}
