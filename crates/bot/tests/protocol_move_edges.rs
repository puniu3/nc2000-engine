use conformance::load_dex;
use nc2000_bot::import::{ProtocolTracker, Request};
use nc2000_bot::player::PlayerChannel;
use nc2000_bot::{Observer, SplitMix64};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::{Battle, DK};
use serde_json::json;

fn mon(name: &str, moves: &[&str]) -> PokemonSet {
    serde_json::from_value(json!({
        "species": name, "name": name, "level": 50, "moves": moves
    }))
    .unwrap()
}

fn play(dex: &Dex, battle: &mut Battle, p1: &str, p2: &str) {
    battle.choose(dex, 0, p1).unwrap();
    battle.choose(dex, 1, p2).unwrap();
}

fn battle_from(dex: &Dex, teams: &[Vec<PokemonSet>; 2]) -> Battle {
    Battle::from_fixture_with_ruleset(dex, "1,2,3,4", &teams[0], &teams[1], Ruleset::castle_free())
        .unwrap()
}

// The candidate roster comes from team preview, before Transform or Conversion.
fn reconstruct(
    dex: &Dex,
    teams: &[Vec<PokemonSet>; 2],
    live: &mut Battle,
    side: usize,
    lines: &[&str],
) -> Battle {
    let reference = battle_from(dex, teams);
    let frame = PlayerChannel::new(side).frame(live, dex).unwrap();
    let mut tracker = ProtocolTracker::new_with_ruleset(side, reference.ruleset);
    let mut observer = Observer::new(&reference, side);
    for line in frame
        .lines
        .iter()
        .map(String::as_str)
        .chain(lines.iter().copied())
    {
        tracker.push_line(dex, line);
        observer.ingest_line(line, dex);
    }
    let req = Request::parse(dex, &frame.request.to_string()).unwrap();
    tracker
        .synthesize(
            dex,
            &teams[side],
            &reference.sides[1 - side].roster,
            &observer,
            &req,
            &mut SplitMix64::new(17),
        )
        .unwrap()
}

#[test]
fn castle_lock_on_survives_an_attack_blocked_by_type_immunity() {
    let dex = load_dex();
    let teams = [
        vec![mon("Magneton", &["Lock-On", "Thunderbolt"])],
        vec![mon("Marowak", &["Swords Dance"])],
    ];
    let mut live = battle_from(&dex, &teams);
    play(&dex, &mut live, "team 1", "team 1");
    play(&dex, &mut live, "move lockon", "move swordsdance");
    play(&dex, &mut live, "move thunderbolt", "move swordsdance");
    assert!(live.log.iter().any(|l| l.starts_with("|-immune|p2")));
    let lock_on = dex.conds_id("lockon").unwrap();
    let active = live.active_id(0).unwrap();
    assert!(live.poke(active).has_volatile(lock_on));
    let imported = reconstruct(&dex, &teams, &mut live, 1, &[]);
    assert!(
        imported.poke(active).has_volatile(lock_on),
        "import lost the unused Lock-On"
    );
}

#[test]
fn transform_remembers_the_type_at_copy_time_after_target_switches() {
    let dex = load_dex();
    let teams = [
        vec![
            mon("Porygon2", &["Conversion", "Ice Beam"]),
            mon("Snorlax", &["Rest"]),
        ],
        vec![mon("Ditto", &["Transform"])],
    ];
    let mut live = battle_from(&dex, &teams);
    play(&dex, &mut live, "team 1,2", "team 1");
    play(&dex, &mut live, "move conversion", "move transform");
    play(&dex, &mut live, "switch 2", "move icebeam");
    let ditto = live.active_id(1).unwrap();
    let ice = dex.type_id("Ice").unwrap();
    assert!(live.poke(ditto).transformed && live.poke(ditto).has_type(ice));
    let imported = reconstruct(&dex, &teams, &mut live, 0, &[]);
    assert!(imported.poke(ditto).transformed);
    assert!(
        imported.poke(ditto).has_type(ice),
        "import replaced the copied Ice type"
    );
}

#[test]
fn bide_counts_exact_castle_hp_loss_with_unknown_maximum() {
    let dex = load_dex();
    let teams = [
        vec![mon("Mew", &["Seismic Toss"])],
        vec![mon("Snorlax", &["Bide"])],
    ];
    let mut live = battle_from(&dex, &teams);
    play(&dex, &mut live, "team 1", "team 1");
    // Castle LLOG supplies exact current HP even before the maximum is known.
    let imported = reconstruct(
        &dex,
        &teams,
        &mut live,
        0,
        &[
            "|move|p1a: Mew|Seismic Toss|p2a: Snorlax",
            "|-damage|p2a: Snorlax|170/?",
            "|move|p2a: Snorlax|Bide|p2a: Snorlax",
            "|-start|p2a: Snorlax|move: Bide",
            "|upkeep",
            "|turn|2",
            "|move|p1a: Mew|Seismic Toss|p2a: Snorlax",
            "|-damage|p2a: Snorlax|120/?",
        ],
    );
    let bide = imported
        .poke(imported.active_id(1).unwrap())
        .volatile(dex.conds_id("bide").unwrap())
        .unwrap();
    assert_eq!(bide.get_int(DK::TotalDamage), 50);
}
