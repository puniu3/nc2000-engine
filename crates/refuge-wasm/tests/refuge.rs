use nc2000_bot::ProtocolTracker;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use refuge_wasm::{JsMonSpec, RefugeCore};
use serde_json::json;
use std::sync::OnceLock;

fn dex() -> &'static Dex {
    static DEX: OnceLock<Dex> = OnceLock::new();
    DEX.get_or_init(|| Dex::from_json(include_str!("../../../data/gen2stadium2.json")).unwrap())
}

fn duplicate_tracker() -> ProtocolTracker {
    let mut tracker = ProtocolTracker::new_with_ruleset(0, Ruleset::castle_free());
    for _ in 0..2 {
        tracker.push_line(dex(), "|poke|p2|Snorlax, L50, M|");
    }
    tracker.push_line(dex(), "|switch|p2a: Snorlax|Snorlax, L50, M|100/100");
    tracker
}

#[test]
fn drag_to_same_named_reserve_does_not_inherit_outgoing_boosts() {
    let mut tracker = duplicate_tracker();
    tracker.push_line(dex(), "|-boost|p2a: Snorlax|atk|2");
    tracker.push_line(dex(), "|drag|p2a: Snorlax|Snorlax, L50, M|100/100");
    let (mons, slot) = tracker.snapshot(1);
    let active = slot.expect("drag should leave an active mon");
    assert_eq!(
        (active, mons[active].boosts[0]),
        (1, 0),
        "the dragged-in reserve must replace slot 0 with neutral Attack"
    );
    assert!(!mons[0].active);
}

#[test]
fn fainted_namesake_cannot_be_the_replacement() {
    let mut tracker = duplicate_tracker();
    tracker.push_line(dex(), "|faint|p2a: Snorlax");
    tracker.push_line(dex(), "|switch|p2a: Snorlax|Snorlax, L50, M|100/100");
    let (mons, active) = tracker.snapshot(1);
    assert!(mons[0].fainted, "the outgoing mon remains KO'd");
    let active = active.expect("replacement should be active");
    assert_eq!((active, mons[active].fainted), (1, false));
}

fn mon(species: &str, level: u8, ko: &str, mv: &str) -> JsMonSpec {
    serde_json::from_value(json!({
        "speciesId": species, "level": level, "ko": ko, "moves": [mv]
    }))
    .unwrap()
}

fn game(team: Vec<JsMonSpec>) -> RefugeCore {
    RefugeCore::new("AlphaRed".into(), "Trainer".into(), team, 1, 200, 200).unwrap()
}

#[test]
fn rematch_replays_second_preview_slots_move_onto_its_public_gender() {
    // A real Refuge session assigns Snorlax#2 to the female. Her gender is
    // public in both the preview and the switch line, before any move is seen.
    let mut core = game(vec![
        mon("snorlax", 50, "FFFF", "protect"),
        mon("snorlax", 50, "1FFF", "endure"),
        mon("starmie", 50, "FFFF", "recover"),
    ]);
    let start = core.select_teams(2, 1, 3).unwrap();
    assert_eq!(start["playerActive"]["gender"], "♀");
    core.submit_option("W1").unwrap();
    let log = core.export_protocol_log();
    assert!(log
        .iter()
        .any(|l| l.starts_with("|move|p2a: Snorlax#2|Endure|")));
    let obs = ProtocolTracker::observe_protocol_lines(dex(), 0, Ruleset::castle_free(), &log)
        .expect("exported log must reconstruct the rematch observer");
    let endure = dex().moves.id("endure").unwrap();
    assert_eq!(
        obs.mons()
            .iter()
            .position(|m| m.revealed_moves.contains(&endure)),
        Some(1),
        "Endure belongs to the female preview slot"
    );
}

#[test]
fn rejected_picks_and_options_leave_match_retryable() {
    let mut core = game(vec![
        mon("ditto", 55, "FFFF", "transform"),
        mon("snorlax", 55, "FFFF", "protect"),
        mon("pikachu", 50, "FFFF", "agility"),
        mon("ditto", 50, "FFFF", "transform"),
    ]);
    let preview = core.snapshot_json();
    for picks in [(0, 2, 3), (5, 2, 3), (1, 1, 2), (1, 2, 3)] {
        assert!(core.select_teams(picks.0, picks.1, picks.2).is_err());
        assert_eq!(core.snapshot_json(), preview);
    }
    let turn = core.select_teams(1, 3, 4).unwrap(); // exactly 155
    assert!(core.select_teams(1, 3, 4).is_err());
    assert!(core.submit_option("C9").is_err());
    assert_eq!(core.snapshot_json(), turn);
    assert_eq!(
        core.submit_option("C3").unwrap()["playerActive"]["level"],
        50
    );
}

#[test]
fn two_revealed_copies_of_an_item_are_valid_free_room_rematch_evidence() {
    let team: Vec<_> = ["mewtwo", "mew", "snorlax"]
        .into_iter()
        .map(|species| {
            let mut spec = mon(species, 50, "FFFF", "protect");
            spec.item_id = "berserkgene".into();
            spec
        })
        .collect();
    let mut first = game(team.clone());
    first.select_teams(1, 2, 3).unwrap();
    let mut one_reveal = game(team.clone());
    assert!(one_reveal.set_rematch_protocol_lines(&first.export_protocol_log()));
    assert_eq!(
        one_reveal.select_teams(1, 2, 3).unwrap()["rematchActive"],
        true
    );
    first.submit_option("C2").unwrap();
    let log = first.export_protocol_log();
    for name in ["Mewtwo", "Mew"] {
        assert!(log.contains(&format!("|-enditem|p2a: {name}|Berserk Gene")));
    }
    let mut rematch = game(team);
    assert!(rematch.set_rematch_protocol_lines(&log));
    assert_eq!(
        rematch.select_teams(1, 2, 3).unwrap()["rematchActive"],
        true
    );
}
