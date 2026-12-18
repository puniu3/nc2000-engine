//! Adversarial tests for `Observer::latest_rematch`, the shared rematch
//! history selector used by both Castle and Refuge.
use conformance::load_dex;
use nc2000_bot::import::ProtocolTracker;
use nc2000_bot::Observer;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;

fn preview(dex: &Dex, side: usize, mons: &[&str]) -> Observer {
    let opp = if side == 0 { "p2" } else { "p1" };
    let own = if side == 0 { "p1" } else { "p2" };
    let mut lines = vec![format!("|poke|{own}|Chansey, L50, F|item")];
    lines.extend(mons.iter().map(|m| format!("|poke|{opp}|{m}")));
    ProtocolTracker::observe_preview_lines(dex, side, Ruleset::castle_free(), &lines)
        .expect("preview observer")
}

fn shell(dex: &Dex, level: u8) -> Observer {
    preview(
        dex,
        0,
        &[
            &format!("Raikou, L{level}|item"),
            "Snorlax, L50, M|item",
            "Starmie, L50|",
        ],
    )
}

const TARGET: [&str; 3] = ["Zapdos, L50|item", "Snorlax, L55, M|item", "Starmie, L50|"];

#[test]
fn finds_the_newest_copy_regardless_of_slot_order_and_side() {
    let dex = load_dex();
    let current = preview(&dex, 0, &TARGET);
    let reordered_on_other_side = preview(&dex, 1, &[TARGET[2], TARGET[0], TARGET[1]]);
    let older = preview(&dex, 0, &TARGET);
    let got = current.latest_rematch([
        Some((shell(&dex, 51), "b")),
        Some((reordered_on_other_side, "newest-match")),
        Some((older, "older-match")),
    ]);
    assert_eq!(got, Some("newest-match"));
}

#[test]
fn seven_distinct_other_rosters_do_not_hide_a_match_but_eight_do() {
    let dex = load_dex();
    let current = preview(&dex, 0, &TARGET);
    let history = |n: u8| {
        (0..n)
            .map(|i| Some((shell(&dex, 40 + i), "other")))
            .chain(std::iter::once(Some((preview(&dex, 0, &TARGET), "match"))))
            .collect::<Vec<_>>()
    };
    assert_eq!(current.latest_rematch(history(7)), Some("match"));
    assert_eq!(current.latest_rematch(history(8)), None);
}

#[test]
fn repeated_copies_of_one_other_roster_count_once() {
    let dex = load_dex();
    let current = preview(&dex, 0, &TARGET);
    let history = (0..50)
        .map(|_| Some((shell(&dex, 51), "other")))
        .chain(std::iter::once(Some((preview(&dex, 0, &TARGET), "match"))));
    assert_eq!(current.latest_rematch(history), Some("match"));
}

#[test]
fn duplicate_species_multiplicity_is_part_of_the_shell() {
    let dex = load_dex();
    let current = preview(
        &dex,
        0,
        &["Snorlax, L50, M|item", "Snorlax, L50, M|item", "Starmie, L50|"],
    );
    let fewer_copies = preview(
        &dex,
        0,
        &["Snorlax, L50, M|item", "Starmie, L50|", "Starmie, L50|"],
    );
    assert_eq!(current.latest_rematch([Some((fewer_copies, "x"))]), None);
    let same = preview(
        &dex,
        0,
        &["Starmie, L50|", "Snorlax, L50, M|item", "Snorlax, L50, M|item"],
    );
    assert_eq!(current.latest_rematch([Some((same, "y"))]), Some("y"));
}

#[test]
fn each_public_shell_component_distinguishes_rosters() {
    let dex = load_dex();
    let current = preview(&dex, 0, &TARGET);
    for variant in [
        ["Zapdos, L51|item", TARGET[1], TARGET[2]],         // level
        ["Zapdos, L50|", TARGET[1], TARGET[2]],             // preview item flag
        [TARGET[0], "Snorlax, L55, F|item", TARGET[2]],     // gender
        ["Raikou, L50|item", TARGET[1], TARGET[2]],         // species
    ] {
        let obs = preview(&dex, 0, &variant);
        assert_eq!(current.latest_rematch([Some((obs, ()))]), None, "{variant:?}");
    }
    // A strict sub-roster (3 of a 4-mon team) is not the same shell.
    let four = preview(&dex, 0, &[TARGET[0], TARGET[1], TARGET[2], "Gengar, L50, M|"]);
    assert_eq!(four.latest_rematch([Some((preview(&dex, 0, &TARGET), ()))]), None);
}

#[test]
fn unknown_entry_is_a_barrier_but_only_after_newer_entries_were_checked() {
    let dex = load_dex();
    let current = preview(&dex, 0, &TARGET);
    assert_eq!(
        current.latest_rematch([None, Some((preview(&dex, 0, &TARGET), "old"))]),
        None
    );
    assert_eq!(
        current.latest_rematch([Some((preview(&dex, 0, &TARGET), "new")), None]),
        Some("new")
    );
}

#[test]
fn history_is_consumed_lazily_and_stops_at_the_selection() {
    let dex = load_dex();
    let current = preview(&dex, 0, &TARGET);
    let mut pulled = 0;
    let history = (0..100).map(|i| {
        pulled += 1;
        if i == 2 {
            Some((preview(&dex, 0, &TARGET), i))
        } else {
            Some((shell(&dex, 30 + i as u8 % 3), i))
        }
    });
    assert_eq!(current.latest_rematch(history), Some(2));
    assert_eq!(pulled, 3, "must not decode history beyond the selected entry");
}
