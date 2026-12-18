//! Adversarial tests for Refuge rematch history selection (`set_rematch_history`).
use refuge_wasm::{JsMonSpec, RefugeCore};
use serde_json::{json, Value};

fn mon(species: &str, level: u8, item: &str, moves: &[&str]) -> JsMonSpec {
    serde_json::from_value(json!({
        "speciesId": species, "level": level, "itemId": item, "moves": moves,
    }))
    .unwrap()
}

fn team_a() -> Vec<JsMonSpec> {
    vec![
        mon("snorlax", 55, "leftovers", &["doubleedge", "curse", "rest", "sleeptalk"]),
        mon("zapdos", 50, "mintberry", &["thunderbolt", "hiddenpower", "whirlwind", "rest"]),
        mon("cloyster", 50, "goldberry", &["icebeam", "spikes", "reflect", "explosion"]),
    ]
}

fn team_b() -> Vec<JsMonSpec> {
    let mut t = team_a();
    t[1] = mon("raikou", 50, "mintberry", &["thunderbolt", "hiddenpower", "rest", "sleeptalk"]);
    t
}

fn core(team: Vec<JsMonSpec>, seed: u64) -> RefugeCore {
    RefugeCore::new("AlphaRed".into(), "Trainer".into(), team, seed, 200, 200).unwrap()
}

fn first_option(snap: &Value) -> String {
    snap["options"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["disabled"] == false)
        .unwrap()["value"]
        .as_str()
        .unwrap()
        .to_string()
}

/// Play up to three turns, like the worker before it first exports a log.
fn played_log(team: Vec<JsMonSpec>, seed: u64) -> Vec<String> {
    let mut c = core(team, seed);
    let mut snap = c.select_teams(1, 2, 3).unwrap();
    for _ in 0..3 {
        if snap["phase"] == "FINISHED" {
            break;
        }
        snap = c.submit_option(&first_option(&snap)).unwrap();
    }
    c.export_protocol_log()
}

fn synthetic_roster(level: u8) -> Vec<String> {
    vec![
        "|poke|p1|Chansey, L50, F|item".into(),
        format!("|poke|p2|Raikou, L{level}|item"),
        "|poke|p2|Snorlax, L50, M|item".into(),
        "|poke|p2|Starmie, L50|".into(),
    ]
}

fn rematch_active_after(team: Vec<JsMonSpec>, history: &[Vec<String>]) -> (bool, bool) {
    let mut c = core(team, 0xabcdef);
    let installed = c.set_rematch_history(history);
    let snap = c.select_teams(1, 2, 3).unwrap();
    (installed, snap["rematchActive"] == true)
}

#[test]
fn newer_log_for_a_different_roster_does_not_hide_the_matching_one() {
    let log_a = played_log(team_a(), 11);
    let log_b = played_log(team_b(), 12);
    assert_eq!(rematch_active_after(team_a(), &[log_b, log_a]), (true, true));
}

#[test]
fn different_roster_only_history_installs_nothing() {
    let log_b = played_log(team_b(), 12);
    assert_eq!(rematch_active_after(team_a(), &[log_b]), (false, false));
}

#[test]
fn reordered_roster_still_matches() {
    let log_a = played_log(team_a(), 11);
    let mut reordered = team_a();
    reordered.rotate_left(1);
    assert_eq!(rematch_active_after(reordered, &[log_a]), (true, true));
}

#[test]
fn eight_distinct_rosters_cap_the_search_and_seven_do_not() {
    let log_a = played_log(team_a(), 11);
    let history = |n: u8| {
        (0..n)
            .map(|i| synthetic_roster(40 + i))
            .chain(std::iter::once(log_a.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(rematch_active_after(team_a(), &history(7)), (true, true));
    assert_eq!(rematch_active_after(team_a(), &history(8)), (false, false));
}

#[test]
fn the_matching_log_is_replayed_from_the_bot_perspective_even_if_saved_mid_match() {
    // The worker saves at turn 3 and again at FINISHED; both are p1-perspective.
    let log_a = played_log(team_a(), 11);
    assert!(log_a.iter().any(|l| l.starts_with("|poke|p2|")));
    assert!(
        !log_a.iter().any(|l| l.starts_with("|split|")),
        "exported logs must not leak split markers"
    );
    assert_eq!(rematch_active_after(team_a(), &[log_a]), (true, true));
}

#[test]
fn empty_or_garbage_history_is_harmless() {
    assert_eq!(rematch_active_after(team_a(), &[]), (false, false));
    assert_eq!(
        rematch_active_after(team_a(), &[vec!["garbage".into()], vec![]]),
        (false, false)
    );
}

#[test]
fn rematch_history_must_be_installed_before_preview_and_be_idempotent() {
    let log_a = played_log(team_a(), 11);
    let mut c = core(team_a(), 0xabcdef);
    assert!(c.set_rematch_history(&[log_a.clone()]));
    assert!(c.set_rematch_history(&[log_a]));
    let snap = c.select_teams(1, 2, 3).unwrap();
    assert_eq!(snap["rematchActive"], true);
}
