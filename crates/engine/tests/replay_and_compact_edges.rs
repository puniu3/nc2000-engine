use nc2000_engine::battle::PokemonSet;
use nc2000_engine::compact::dex_tables;
use nc2000_engine::dex::Dex;
use nc2000_engine::replay::Recorder;
use nc2000_engine::state::Battle;
use serde_json::{json, Value};

const DEX_JSON: &str = include_str!("../../../data/gen2stadium2.json");
const SEED: &str = "1,2,3,4";

fn recorded_battle(dex: &Dex, moves: &[&str]) -> (Battle, Recorder) {
    let set: PokemonSet = serde_json::from_value(json!({
        "species": "Mew", "name": "Mew", "level": 50, "moves": moves
    }))
    .unwrap();
    let teams = [vec![set.clone()], vec![set]];
    let mut battle = Battle::from_fixture(dex, SEED, &teams[0], &teams[1]).unwrap();
    let mut recorder = Recorder::new(dex, &battle, teams, SEED);
    for side in 0..2 {
        recorder.choose(dex, &mut battle, side, "team 1").unwrap();
    }
    (battle, recorder)
}

#[test]
fn recorder_accepts_the_same_typed_hidden_power_input_as_live_play() {
    let dex = Dex::from_json(DEX_JSON).unwrap();
    let (mut battle, mut recorder) = recorded_battle(&dex, &["Hidden Power Ice"]);
    let mut live = battle.clone();
    live.choose(&dex, 0, "move hiddenpowerice").unwrap();
    recorder
        .choose(&dex, &mut battle, 0, "move hiddenpowerice")
        .unwrap();
    recorder.choose(&dex, &mut battle, 1, "move 1").unwrap();
    assert_eq!(recorder.replay.rounds.len(), 2);
}

#[test]
fn rejected_struggle_slot_replacement_preserves_the_recorded_round() {
    let dex = Dex::from_json(DEX_JSON).unwrap();
    let (mut battle, mut recorder) = recorded_battle(&dex, &["Splash", "Rest"]);
    let active = battle.active_id(0).unwrap();
    for slot in &mut battle.poke_mut(active).move_slots {
        slot.pp = 0;
    }
    let turn = battle.turn;
    recorder.choose(&dex, &mut battle, 0, "move 1").unwrap();
    assert!(recorder.choose(&dex, &mut battle, 0, "move 2").is_err());
    recorder
        .choose(&dex, &mut battle, 1, "move splash")
        .unwrap();
    assert_eq!(battle.turn, turn + 1);
    assert_eq!(
        recorder.replay.rounds.len(),
        2,
        "preview and completed move turn"
    );
}

#[test]
fn compact_table_uses_the_current_dex_type_chart() {
    let dex = Dex::from_json(DEX_JSON).unwrap();
    let water = dex.type_id("Water").unwrap();
    let fire = dex.type_id("Fire").unwrap();
    assert_eq!(
        dex_tables(&dex).type_chart[water.0 as usize][fire.0 as usize],
        1
    );

    let mut data: Value = serde_json::from_str(DEX_JSON).unwrap();
    data["typechart"]["fire"]["damageTaken"]["Water"] = json!(2);
    let alternate = Dex::from_json(&data.to_string()).unwrap();
    assert_eq!(alternate.eff(water, fire), -1);
    assert_eq!(
        dex_tables(&alternate).type_chart[water.0 as usize][fire.0 as usize],
        -1
    );
}

fn turn_one_battle(
    dex: &Dex,
    rules: nc2000_engine::rules::Ruleset,
    p1: (&str, &[&str]),
    p2: (&str, &[&str]),
) -> Battle {
    let team = |(species, moves): (&str, &[&str])| -> [PokemonSet; 1] {
        [serde_json::from_value(
            json!({"species": species, "name": species, "level": 50, "moves": moves}),
        )
        .unwrap()]
    };
    let mut battle =
        Battle::from_fixture_with_ruleset(dex, SEED, &team(p1), &team(p2), rules).unwrap();
    for s in 0..2 {
        battle.choose(dex, s, "team 1").unwrap();
    }
    battle
}

fn check_rampage_after_block(foe_species: &str, foe_move: &str) {
    use nc2000_engine::compact::CompactBattle;
    use nc2000_engine::rules::Ruleset;
    let dex = Dex::from_json(DEX_JSON).unwrap();
    for rules in [Ruleset::PsStadium2, Ruleset::castle_free()] {
        let mut live = turn_one_battle(
            &dex,
            rules,
            ("Tauros", &["Thrash", "Earthquake"]),
            (foe_species, &[foe_move]),
        );
        let (table, mut compact) = CompactBattle::from_battle(&live, &dex);
        compact.step_turn(&table, [0, 0]);
        live.choose(&dex, 0, "move thrash").unwrap();
        live.choose(&dex, 1, "move 1").unwrap();
        let actor = live.active_id(0).unwrap();
        let locked = live.get_locked_move(&dex, actor).is_some()
            || live.get_semi_locked_move(&dex, actor).is_some();
        assert_eq!(
            compact.mons[0].is_multi_turn_locked(),
            locked,
            "{rules:?}, {foe_move}"
        );
    }
}

#[test]
fn first_thrash_into_protect_matches_full_engine_lock() {
    check_rampage_after_block("Snorlax", "Protect");
}

#[test]
fn first_thrash_into_ghost_matches_full_engine_lock() {
    check_rampage_after_block("Gengar", "Haze");
}
