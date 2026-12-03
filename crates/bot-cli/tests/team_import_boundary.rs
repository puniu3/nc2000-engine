//! Follow text import through canonicalization and the actual transport encoders.
use nc2000_bot_cli::assets::{load_dex, load_learnsets};
use nc2000_bot_cli::castle::transport::prepare_castle_team;
use nc2000_bot_cli::teams::{canonicalize_sets, embedded_v5_pool, import_showdown_txt};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;

fn with_snorlax(text: &str, dex: &Dex) -> Result<(Vec<PokemonSet>, usize), String> {
    let mut team = embedded_v5_pool().teams.remove(0).sets;
    let slot = team.iter().position(|s| s.species == "Snorlax").unwrap();
    team[slot] = import_showdown_txt(text, dex)?.remove(0);
    Ok((team, slot))
}

#[test]
fn itemless_showdown_id_is_equivalent_to_an_omitted_item() {
    let dex = load_dex();
    let (team, slot) = with_snorlax("Snorlax @ noitem\nLevel: 50\n- Rest", &dex).unwrap();
    let (prepared, _) =
        prepare_castle_team(&team, &dex, &load_learnsets(), Ruleset::castle_free()).unwrap();
    assert_eq!(prepared[slot].item, "");
}

#[test]
fn overflowing_level_cannot_turn_into_a_legal_default_level() {
    let dex = load_dex();
    let result = with_snorlax("Snorlax\nLevel: 300\n- Rest", &dex).and_then(|(team, slot)| {
        canonicalize_sets(&team, &dex, &load_learnsets(), Ruleset::castle_free())
            .map(|canon| canon[slot].level)
    });
    assert!(
        result.is_err(),
        "out-of-format level 300 accepted as {result:?}"
    );
}

#[test]
fn typed_and_untyped_hidden_power_cannot_occupy_two_castle_slots() {
    let dex = load_dex();
    let (team, slot) = with_snorlax(
        "Snorlax\nLevel: 50\n- Hidden Power [Ice]\n- Hidden Power",
        &dex,
    )
    .unwrap();
    if let Ok((_, cookie)) =
        prepare_castle_team(&team, &dex, &load_learnsets(), Ruleset::castle_free())
    {
        let record: Vec<_> = cookie
            .split("_x_")
            .nth(slot + 1)
            .unwrap()
            .split('_')
            .collect();
        assert_eq!(
            record[11..15].iter().filter(|&&id| id == "238").count(),
            1,
            "both aliases encoded as move 238: {:?}",
            &record[11..15]
        );
    }
}

#[test]
fn shiny_gen2_dvs_survive_canonicalization_and_castle_encoding() {
    let dex = load_dex();
    let (team, slot) = with_snorlax(
        "Snorlax\nLevel: 50\nShiny: Yes\nIVs: 4 Atk / 20 Def / 20 SpA / 20 Spe\n- Rest",
        &dex,
    )
    .unwrap();
    let (prepared, _) =
        prepare_castle_team(&team, &dex, &load_learnsets(), Ruleset::castle_free()).unwrap();
    let ivs = prepared[slot].ivs.as_ref().unwrap();
    assert_eq!(
        (ivs["atk"] / 2, ivs["def"] / 2, ivs["spa"] / 2, ivs["spe"] / 2),
        (2, 10, 10, 10),
        "Gen 2 shiny DVs must survive canonicalization"
    );
}

#[test]
fn partial_special_spread_is_the_same_from_json_and_text_team_files() {
    use nc2000_bot::SplitMix64;
    use nc2000_bot_cli::teams::pick_team;
    use std::{fs, path::Path};

    let dex = load_dex();
    let learnsets = load_learnsets();
    let pool = embedded_v5_pool();
    let mut team = pool.teams[0].sets.clone();
    // Serialize equivalent partial spreads through both --team FILE import paths.
    let mut text = String::new();
    for set in &mut team {
        set.evs = Some([("spd".into(), 252)].into_iter().collect());
        set.ivs = None;
        text.push_str(&format!(
            "{} @ {}\nLevel: {}\nEVs: 252 SpD\n",
            set.species, set.item, set.level
        ));
        for mv in &set.moves {
            text.push_str(&format!("- {mv}\n"));
        }
        text.push('\n');
    }
    let pick_file = |ext: &str, contents: String| {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("team-import-{}.{ext}", std::process::id()));
        fs::write(&path, contents).unwrap();
        let picked = pick_team(
            path.to_str().unwrap(),
            &pool,
            "fixture",
            &dex,
            &learnsets,
            Ruleset::castle_free(),
            &mut SplitMix64::new(1),
        );
        fs::remove_file(path).unwrap();
        picked.unwrap().sets
    };
    let json = pick_file(
        "json",
        format!("\u{feff}{}", serde_json::to_string(&team).unwrap()),
    );
    let imported = pick_file("txt", text);
    let prepare = |sets: &[PokemonSet]| {
        prepare_castle_team(sets, &dex, &learnsets, Ruleset::castle_free())
            .unwrap()
            .1
    };
    for set in &imported {
        let evs = set.evs.as_ref().unwrap();
        assert_eq!((evs["spa"], evs["spd"], evs["spe"]), (252, 252, 255));
    }
    assert_eq!(prepare(&json), prepare(&imported));
}
