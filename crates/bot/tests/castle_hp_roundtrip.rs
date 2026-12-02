use conformance::load_dex;
use nc2000_bot::import::{ProtocolTracker, Request};
use nc2000_bot::position::PositionSpec;
use nc2000_bot::{Observer, SplitMix64};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Battle;
use serde_json::json;

#[test]
fn saving_current_hp_with_an_unknown_maximum_does_not_heal_the_opponent() {
    let dex = load_dex();
    let rules = Ruleset::castle_free();
    let team: Vec<PokemonSet> = serde_json::from_value(json!([{
        "name": "Mew", "species": "Mew", "level": 50, "moves": ["Psychic"]
    }]))
    .unwrap();
    let reference =
        Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", &team, &team, rules).unwrap();
    let mut tracker = ProtocolTracker::new_with_ruleset(0, rules);
    let mut observer = Observer::new(&reference, 0);
    for line in [
        "|poke|p1|Mew, L50|",
        "|poke|p2|Mew, L50|",
        "|switch|p1a: Mew|Mew, L50|206/206",
        "|switch|p2a: Mew|Mew, L50|",
        "|-damage|p2a: Mew|73/?",
        "|turn|2",
    ] {
        tracker.push_line(&dex, line);
        observer.ingest_line(line, &dex);
    }
    let req = Request::parse(
        &dex,
        &json!({
            "active": [{"moves": [{"id": "psychic", "pp": 16}]}],
            "side": {"id": "p1", "pokemon": [{
                "ident": "p1: Mew", "details": "Mew, L50", "active": true,
                "condition": "206/206", "moves": ["psychic"]
            }]}
        })
        .to_string(),
    )
    .unwrap();
    // Hold the candidate opponent and RNG fixed across the save/load boundary.
    let foe_hp = |tr: &ProtocolTracker, obs: &Observer| {
        let battle = tr
            .synthesize(
                &dex,
                &team,
                &reference.sides[1].roster,
                obs,
                &req,
                &mut SplitMix64::new(17),
            )
            .unwrap();
        battle.poke(battle.active_id(1).unwrap()).hp
    };
    assert_eq!(foe_hp(&tracker, &observer), 73);
    let saved = tracker.to_spec(&dex, &team, &observer, &req);
    let loaded = PositionSpec::parse(&serde_json::to_string(&saved).unwrap()).unwrap();
    loaded.check().unwrap();
    let restored = ProtocolTracker::from_spec(&dex, &loaded).unwrap();
    let restored_observer = Observer::from_position(&dex, &loaded).unwrap();
    assert_eq!(foe_hp(&restored, &restored_observer), 73);
}
