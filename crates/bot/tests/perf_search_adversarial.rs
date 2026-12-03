use nc2000_bot::compact_az::{
    eval_cf_value_logit_from_features, extract_raw_value_features, CF_RAW_VALUE_SIDE_DIM,
};
use nc2000_bot::compact_cf_weights::{
    CF_V_B1, CF_V_B2, CF_V_W1_MINUS_T, CF_V_W1_PLUS_T, CF_V_W2_MINUS_T, CF_V_W2_PLUS_T, CF_V_W_LIN,
    CF_V_W_OUT,
};
use nc2000_bot::interior_policy::policy_priors_both;
use nc2000_bot::preview_search::solve_bayesian_rm_plus_with_priors;
use nc2000_bot::tempo::TempoMatchCache;
use nc2000_bot::{RmConfig, SkuctSearch};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::compact::CompactBattle;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::json;

type Features = [f32; CF_RAW_VALUE_SIDE_DIM];

// Evaluate the original dense network in f64 to allow either FMA or scalar f32 rounding.
fn reference_logit(a: &Features, b: &Features) -> f64 {
    let mut symmetric = CF_V_B1.map(f64::from);
    let mut antisymmetric = [0.0; CF_V_B1.len()];
    let mut linear = 0.0;
    for k in 0..a.len() {
        let sum = f64::from(a[k]) + f64::from(b[k]);
        let diff = f64::from(a[k]) - f64::from(b[k]);
        linear += f64::from(CF_V_W_LIN[k]) * diff;
        for h in 0..symmetric.len() {
            symmetric[h] += f64::from(CF_V_W1_PLUS_T[k][h]) * sum;
            antisymmetric[h] += f64::from(CF_V_W1_MINUS_T[k][h]) * diff;
        }
    }
    let mut second_sum = CF_V_B2.map(f64::from);
    let mut second_diff = [0.0; CF_V_B2.len()];
    for h in 0..symmetric.len() {
        let left = (symmetric[h] + antisymmetric[h]).max(0.0);
        let right = (symmetric[h] - antisymmetric[h]).max(0.0);
        for j in 0..second_sum.len() {
            second_sum[j] += f64::from(CF_V_W2_PLUS_T[h][j]) * (left + right);
            second_diff[j] += f64::from(CF_V_W2_MINUS_T[h][j]) * (left - right);
        }
    }
    linear
        + (0..second_sum.len())
            .map(|j| {
                let left = (second_sum[j] + second_diff[j]).max(0.0);
                let right = (second_sum[j] - second_diff[j]).max(0.0);
                f64::from(CF_V_W_OUT[j]) * (left - right)
            })
            .sum::<f64>()
}

#[test]
fn packed_value_network_matches_dense_oracle_and_is_bitwise_antisymmetric() {
    let check = |label: usize, left: &Features, right: &Features| {
        let actual = eval_cf_value_logit_from_features(left, right);
        let swapped = eval_cf_value_logit_from_features(right, left);
        let expected = reference_logit(left, right);
        assert!(
            (f64::from(actual) - expected).abs() < 2e-5 * expected.abs().max(1.0),
            "case {label}: packed={actual}, dense={expected}"
        );
        // Positive and negative zero denote the same game value.
        if actual == 0.0 {
            assert_eq!(swapped, 0.0, "case {label}");
        } else {
            assert_eq!(actual.to_bits(), (-swapped).to_bits(), "case {label}");
        }
    };
    for i in 0..CF_RAW_VALUE_SIDE_DIM {
        let mut left = [0.0; CF_RAW_VALUE_SIDE_DIM];
        let mut right = left;
        left[i] = 1.25;
        right[i] = -0.25;
        check(i, &left, &right);
    }
    for salt in 0..16 {
        let left = std::array::from_fn(|i| ((i * 31 + salt * 17) % 97) as f32 / 64.0);
        let right = std::array::from_fn(|i| {
            if i % 5 == 0 {
                left[i]
            } else {
                ((i * 43 + salt * 13) % 101) as f32 / 64.0
            }
        });
        check(192 + salt, &left, &right);
        check(208 + salt, &left, &left);
    }
}

fn mon(species: &str, item: &str, moves: &[&str]) -> PokemonSet {
    serde_json::from_value(json!({
        "name": species, "species": species, "item": item, "level": 50, "moves": moves
    }))
    .unwrap()
}

fn start(dex: &Dex, rules: Ruleset, teams: [&[PokemonSet]; 2]) -> Battle {
    let mut battle =
        Battle::from_fixture_with_ruleset(dex, "1,2,3,4", teams[0], teams[1], rules).unwrap();
    for (side, team) in teams.iter().enumerate() {
        let pick = ["team 1", "team 1,2", "team 1,2,3"][team.len() - 1];
        battle.choose(dex, side, pick).unwrap();
    }
    battle
}

#[test]
fn castle_mystery_berry_surplus_does_not_hide_depleted_recovery() {
    let dex = conformance::load_dex();
    let a = [
        mon("Snorlax", "Mystery Berry", &["Body Slam", "Rest"]),
        mon("Starmie", "", &["Surf"]),
    ];
    let b = [
        mon("Skarmory", "", &["Splash"]),
        mon("Raikou", "", &["Thunderbolt"]),
    ];
    let mut battle = start(&dex, Ruleset::castle_raw_cgi(false), [&a, &b]);
    let active = battle.active_id(0).unwrap();
    let slots = &mut battle.poke_mut(active).move_slots;
    // A reconstructed position can supply its own move PP caps.
    slots[0].maxpp = 2;
    slots[0].pp = 1;
    slots[1].maxpp = 1;
    slots[1].pp = 0;

    let (table, mut cb) = CompactBattle::from_battle(&battle, &dex);
    let cache = TempoMatchCache::build(&cb, &table);
    cb.step_turn(&table, [0, 0]);
    assert_eq!(
        cb.mons[0].pp[..2],
        [5, 0],
        "Castle refills the first empty slot"
    );
    let (raw, _) = extract_raw_value_features(&cb, &table, None);
    let (cached, _) = extract_raw_value_features(&cb, &table, Some(&cache));
    assert_eq!(raw[20], 0.0, "Rest is depleted");
    assert_eq!(cached[20], 0.0, "Rest is depleted with the cache");
    assert_eq!(
        cached[137], raw[137],
        "excess attack PP cannot make the exhausted recovery move count as full"
    );
}

#[test]
fn policy_keeps_legal_priors_when_masked_move_and_switch_change_slots() {
    let dex = conformance::load_dex();
    let a = [
        mon(
            "Snorlax",
            "Leftovers",
            &["Body Slam", "Reflect", "Curse", "Earthquake"],
        ),
        mon("Gengar", "Gold Berry", &["Thunderbolt", "Destiny Bond"]),
        mon("Starmie", "", &["Surf", "Recover"]),
    ];
    let b = [
        mon(
            "Misdreavus",
            "Miracle Berry",
            &["Psychic", "Perish Song", "Mean Look"],
        ),
        mon("Raikou", "", &["Thunderbolt", "Roar"]),
    ];
    for rules in [Ruleset::PsStadium2, Ruleset::castle_raw_cgi(false)] {
        let (table, mut cb) = CompactBattle::from_battle(&start(&dex, rules, [&a, &b]), &dex);
        cb.sides[0].reflect_turns = 3;
        let cache = TempoMatchCache::build(&cb, &table);
        let mut left = [0; 7];
        let mut right = [0; 7];
        let nl = cb.legal_actions(&table, 0, &mut left);
        let nr = cb.legal_actions(&table, 1, &mut right);
        assert_eq!(&left[..nl], &[0, 1, 2, 3, 5, 6]);

        let (original, _) =
            policy_priors_both(&cb, &table, Some(&cache), &left, nl, &right, nr, 0.02);
        assert_ne!(
            original.1 & (1 << 1),
            0,
            "active Reflect masks the redundant move under {rules:?}"
        );
        left[..nl].rotate_left(2);
        let (permuted, _) =
            policy_priors_both(&cb, &table, Some(&cache), &left, nl, &right, nr, 0.02);
        for i in 0..nl {
            let j = (i + 2) % nl;
            let old_mask = (original.1 >> j) & 1;
            assert_eq!((permuted.1 >> i) & 1, old_mask);
            if old_mask != 0 {
                assert_eq!(permuted.0[i], 0.0);
            } else {
                assert!(permuted.0[i] > 0.0);
                assert!((permuted.0[i] - original.0[j]).abs() < 2e-6);
            }
        }
        assert!((permuted.0.iter().sum::<f32>() - 1.0).abs() < 2e-6);
    }
}

#[test]
fn bayesian_rm_keeps_fixed_and_optimized_worlds_separate() {
    let fixed = [1.0, 0.0, 0.0, 1.0];
    let free = [1.0, 0.0, 0.5, 0.0, 1.0, 0.5];
    let prior = [0.75, 0.25];
    let worlds = [(0.2, 2, fixed.as_slice()), (0.8, 3, free.as_slice())];
    let result = solve_bayesian_rm_plus_with_priors(2, &worlds, &[Some(&prior), None], 2048);
    assert_eq!(result.opp_policies[0], prior);
    assert_eq!(result.opp_policies[1].len(), 3);
    assert!((result.own_policy[0] - 0.5).abs() < 0.015);
    assert!((result.value - 0.5).abs() < 0.005);
    assert!(result.duality_gap < 0.01);
}

#[test]
fn packed_search_keeps_action_visits_across_transposition_table_growth() {
    let dex = conformance::load_dex();
    let a = [
        mon(
            "Snorlax",
            "Leftovers",
            &["Body Slam", "Rest", "Curse", "Earthquake"],
        ),
        mon("Gengar", "Gold Berry", &["Thunderbolt", "Ice Punch"]),
        mon("Starmie", "", &["Surf", "Recover"]),
    ];
    let b = [
        mon(
            "Raikou",
            "Leftovers",
            &["Thunderbolt", "Hidden Power Ice", "Roar", "Rest"],
        ),
        mon("Skarmory", "", &["Drill Peck", "Toxic"]),
        mon("Cloyster", "Quick Claw", &["Surf", "Spikes"]),
    ];
    let root = start(&dex, Ruleset::PsStadium2, [&a, &b]);
    assert!(nc2000_engine::compact::is_compact_tree_supported(
        &root, &dex
    ));
    let cfg = RmConfig {
        horizon: 8,
        ..RmConfig::default()
    };
    let mut whole = SkuctSearch::new(&root, &dex, cfg.clone(), 29);
    let mut sliced = SkuctSearch::new(&root, &dex, cfg, 29);
    let mut leaf = |_: &mut Battle, _: &mut nc2000_bot::SplitMix64, _: bool| 0.5;
    whole.step_with_leaf(&dex, 2048, &mut leaf);
    for count in [1, 63, 256, 511, 1217] {
        sliced.step_with_leaf(&dex, count, &mut leaf);
    }
    // The initial table grows after 240 entries. Materialized nodes alone exceed that.
    assert!(
        whole.node_count() > 240,
        "only {} nodes",
        whole.node_count()
    );
    assert_eq!(whole.node_count(), sliced.node_count());
    assert_eq!(whole.mean_depth().to_bits(), sliced.mean_depth().to_bits());
    for side in 0..2 {
        assert_eq!(whole.actions(side).len(), 6);
        assert_eq!(whole.visits(side).iter().sum::<u32>(), 2048);
        assert!(whole.visits(side).iter().all(|&n| n > 0));
        assert_eq!(whole.visits(side), sliced.visits(side));
        assert_eq!(whole.means(side), sliced.means(side));
    }
}
