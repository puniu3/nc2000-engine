//! Compare the study screen's predictions to the moves the engine resolves.
use nc2000_bot::analysis::damage_table;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::{json, Value};

fn position(mv: &str) -> (Dex, Battle) {
    let dex = conformance::load_dex();
    let team = |species: &str, level: u8, attack: &str| -> Vec<PokemonSet> {
        serde_json::from_value(json!([{
            "name": species, "species": species, "level": level, "moves": [attack],
            "evs": {"hp":255,"atk":255,"def":255,"spa":255,"spd":255,"spe":255}
        }]))
        .unwrap()
    };
    let mut battle = Battle::from_fixture_with_ruleset(
        &dex,
        "59807,63591,56310,33481",
        &team("Nidoking", 50, mv),
        &team("Snorlax", 55, "Splash"),
        Ruleset::castle_free(),
    )
    .unwrap();
    for side in 0..2 {
        battle.choose(&dex, side, "team 1").unwrap();
    }
    (dex, battle)
}

fn prediction(dex: &Dex, battle: &Battle) -> Value {
    damage_table(battle, dex, 0, None)["mine"][0].clone()
}

fn attack(dex: &Dex, battle: &mut Battle) -> i32 {
    let target = battle.active_id(1).unwrap();
    let hp = battle.poke(target).hp;
    let start = battle.log.len();
    for side in 0..2 {
        battle.choose(dex, side, "move 1").unwrap();
    }
    assert!(!battle.log[start..]
        .iter()
        .any(|line| line.starts_with("|-crit|") || line.starts_with("|-miss|")));
    hp - battle.poke(target).hp
}

#[test]
fn fixed_damage_prediction_matches_a_turn_without_consuming_rng() {
    let (dex, mut battle) = position("Seismic Toss");
    let mut control = battle.clone();
    let row = prediction(&dex, &battle);
    assert_eq!(attack(&dex, &mut battle), 50);
    attack(&dex, &mut control);
    assert_eq!(battle.log, control.log);
    assert_eq!(battle.prng.seed_str(), control.prng.seed_str());
    assert_eq!((&row["min"], &row["max"]), (&json!(50), &json!(50)));
}

#[test]
fn level_immunity_prevents_an_ohko_even_on_a_hit() {
    let (dex, mut battle) = position("Fissure");
    let row = prediction(&dex, &battle);
    assert_eq!(attack(&dex, &mut battle), 0);
    assert!(battle.log.iter().any(|line| line.ends_with("|[ohko]")));
    assert_eq!(row["ko"], "never", "{row}");
    assert_eq!(row["max"], 0);
}

#[test]
fn psywave_reports_the_callback_range_instead_of_sampling_one_roll() {
    let (dex, mut battle) = position("Psywave");
    let row = prediction(&dex, &battle);
    let observed = attack(&dex, &mut battle);
    // The engine draws from [1, level + level/2), without an ordinary damage roll.
    assert!((1..75).contains(&observed));
    assert_eq!(
        (&row["min"], &row["max"]),
        (&json!(1), &json!(74)),
        "observed {observed} damage, reported {row}"
    );
}

#[test]
fn super_fang_cannot_guarantee_a_two_hit_ko_by_halving_current_hp() {
    let (dex, mut battle) = position("Super Fang");
    let row = prediction(&dex, &battle);
    let first = attack(&dex, &mut battle);
    let second = attack(&dex, &mut battle);
    assert!(first > second && second > 0);
    assert!(battle.poke(battle.active_id(1).unwrap()).hp > 0);
    // An unavailable hit count is preferable to projecting the first hit twice.
    assert!(
        row["hitsGuaranteed"].as_i64().is_none_or(|n| n > 2),
        "successive hits did {first} and {second}, reported {row}"
    );
}

#[test]
fn double_kick_can_ko_a_target_that_survives_the_first_hit() {
    let (dex, mut battle) = position("Double Kick");
    let target = battle.active_id(1).unwrap();
    battle.poke_mut(target).hp = 45;
    let row = prediction(&dex, &battle);
    assert_eq!(attack(&dex, &mut battle), 45);
    assert!(battle
        .log
        .iter()
        .any(|line| line.starts_with("|-hitcount|") && line.ends_with("|2")));
    assert_ne!(
        row["ko"], "never",
        "one Double Kick KO'd Snorlax, reported {row}"
    );
}
