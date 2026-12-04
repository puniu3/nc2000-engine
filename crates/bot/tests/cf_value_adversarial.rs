use nc2000_bot::compact_az::{
    eval_cf_perish_patch_logit, evaluate_cf_value, evaluate_cf_value_resolving_switches,
    extract_raw_value_features,
};
use nc2000_bot::tempo::TempoMatchCache;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::compact::{vol_bit, CompactBattle, MatchTable};
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::json;

fn mon(species: &str, moves: &[&str]) -> PokemonSet {
    serde_json::from_value(json!({
        "name": species, "species": species, "level": 50, "moves": moves
    }))
    .unwrap()
}

fn start(dex: &Dex, rules: Ruleset, teams: [&[PokemonSet]; 2]) -> (MatchTable, CompactBattle) {
    let mut battle =
        Battle::from_fixture_with_ruleset(dex, "1,2,3,4", teams[0], teams[1], rules).unwrap();
    for side in 0..2 {
        battle.choose(dex, side, "team 1,2,3").unwrap();
    }
    CompactBattle::from_battle(&battle, dex)
}

fn legal(battle: &CompactBattle, table: &MatchTable, side: usize) -> Vec<u8> {
    let mut actions = [0; 7];
    let count = battle.legal_actions(table, side, &mut actions);
    actions[..count].to_vec()
}

#[test]
fn losing_switch_options_cannot_improve_the_trapped_sides_value() {
    let dex = conformance::load_dex();
    let victim = [
        mon("Snorlax", &["Curse", "Body Slam"]),
        mon("Raikou", &["Thunderbolt"]),
        mon("Starmie", &["Surf"]),
    ];
    let trapper = [
        mon(
            "Misdreavus",
            &["Mean Look", "Protect", "Thunder", "Pain Split"],
        ),
        mon("Zapdos", &["Thunderbolt"]),
        mon("Skarmory", &["Drill Peck"]),
    ];

    let mut violations = Vec::new();
    for rules in [Ruleset::PsStadium2, Ruleset::castle_tournament()] {
        let (table, mut trapped) = start(&dex, rules, [&victim, &trapper]);
        trapped.step_turn(&table, [0, 0]);
        assert!(trapped.mons[0].is_trapped());

        // Keep the clock, PP, HP and RNG identical. Only restore the right to switch.
        let mut free = trapped;
        free.mons[0].vol_flags &= !vol_bit::TRAPPED_OR_LOCKED;
        assert_eq!(legal(&trapped, &table, 0), [0, 1]);
        assert_eq!(legal(&free, &table, 0), [0, 1, 5, 6]);
        assert_eq!(legal(&trapped, &table, 1), legal(&free, &table, 1));

        let cache = TempoMatchCache::build(&free, &table);
        for cache in [None, Some(&cache)] {
            let restricted = evaluate_cf_value(&trapped, &table, cache, 1.0);
            let unrestricted = evaluate_cf_value(&free, &table, cache, 1.0);
            if restricted > unrestricted + 1e-6 {
                violations.push(format!(
                    "{rules:?}, cached={}: trapped={restricted:.6}, free={unrestricted:.6}",
                    cache.is_some()
                ));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn perish_patch_and_resolved_leaf_are_symmetric_when_seats_swap() {
    let dex = conformance::load_dex();
    let singer = [
        mon("Misdreavus", &["Mean Look", "Perish Song", "Protect"]),
        mon("Zapdos", &["Thunderbolt"]),
        mon("Skarmory", &["Drill Peck"]),
    ];
    let victim = [
        mon("Gyarados", &["Splash"]),
        mon("Raikou", &["Thunderbolt"]),
        mon("Starmie", &["Surf"]),
    ];

    for rules in [Ruleset::PsStadium2, Ruleset::castle_tournament()] {
        let (table, mut a) = start(&dex, rules, [&singer, &victim]);
        let (swapped, mut b) = start(&dex, rules, [&victim, &singer]);
        let cache_a = TempoMatchCache::build(&a, &table);
        let cache_b = TempoMatchCache::build(&b, &swapped);
        for (turn, action) in [[0, 0], [1, 0], [2, 0], [2, 0], [5, 0]]
            .into_iter()
            .enumerate()
        {
            assert!(legal(&a, &table, 0).contains(&action[0]));
            assert!(legal(&a, &table, 1).contains(&action[1]));
            a.step_turn(&table, action);
            b.step_turn(&swapped, [action[1], action[0]]);
            let (x0, x1) = extract_raw_value_features(&a, &table, Some(&cache_a));
            let (y0, y1) = extract_raw_value_features(&b, &swapped, Some(&cache_b));
            let patch_a = eval_cf_perish_patch_logit(&a, &table, &x0, &x1);
            let patch_b = eval_cf_perish_patch_logit(&b, &swapped, &y0, &y1);
            if patch_a == 0.0 {
                assert_eq!(patch_b, 0.0);
            } else {
                assert_eq!(
                    patch_a.to_bits(),
                    (-patch_b).to_bits(),
                    "{rules:?} turn {turn}"
                );
            }
            let va = evaluate_cf_value_resolving_switches(&a, &table, Some(&cache_a), 1.0);
            let vb = evaluate_cf_value_resolving_switches(&b, &swapped, Some(&cache_b), 1.0);
            assert!(
                (va + vb - 1.0).abs() < 1e-9,
                "{rules:?} turn {turn}: {va} + {vb}"
            );
        }
        assert_eq!(a.sides[1].alive_mask.count_ones(), 2);
        assert_eq!(
            a.sides[1].request, 2,
            "the final score resolved a forced switch"
        );
    }
}
