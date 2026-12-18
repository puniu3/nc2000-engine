use super::*;
use serde_json::json;

/// A prior match row. `llog` = Some(html) writes `llog/<id>.html`.
struct Prior<'a> {
    id: String,
    foe: &'a str,
    side: u64,
    llog: Option<String>,
    llog_file: Option<String>,
}

fn prior(id: impl Into<String>, llog: impl Into<String>) -> Prior<'static> {
    let id = id.into();
    Prior {
        llog_file: Some(format!("llog/{id}.html")),
        id,
        foe: "nc2smoke1",
        side: 1,
        llog: Some(llog.into()),
    }
}

/// The opponent (left column / p1) roster with Snorlax at another level: a
/// different public shell for the same trainer.
fn foe_snorlax_level(level: u8) -> String {
    let out = FINAL_LOG.replacen(" LV  55", &format!(" LV  {level}"), 1);
    assert_ne!(out, FINAL_LOG);
    out
}

/// Run one game with the given oldest-first history. Returns the preview
/// decision row's `rematch_active`.
fn preview_rematch_active(history: &[Prior], raw_suffix: &str) -> bool {
    preview_rematch_active_files(&[("matches.jsonl", history, raw_suffix)])
}

/// Like `preview_rematch_active`, but with explicit (possibly rotated) files.
fn preview_rematch_active_files(files: &[(&str, &[Prior], &str)]) -> bool {
    let dir = TempDir::new();
    let root = dir.path().join("castle");
    fs::create_dir_all(root.join("llog")).unwrap();
    for (name, history, raw_suffix) in files {
        let mut jsonl = String::new();
        for p in *history {
            if let (Some(html), Some(file)) = (&p.llog, &p.llog_file) {
                fs::write(root.join(file), html).unwrap();
            }
            jsonl += &json!({
                "type": "match",
                "match_id": p.id,
                "side": p.side,
                "foe": p.foe,
                "ruleset": "castle-free",
                "llog_file": p.llog_file,
            })
            .to_string();
            jsonl.push('\n');
        }
        jsonl += raw_suffix;
        fs::write(root.join(name), jsonl).unwrap();
    }

    let team_path = write_smoke2_team(&dir);
    let steps = one_game_steps_as_p2(PREVIEW_CHECK);
    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.iters = Some(16);
        args.preview_iters = Some(16);
        args.log_dir = Some(dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();

    let files = read_decision_files(&dir);
    let rows = &files[0].1;
    assert_eq!(rows[0]["phase"], "preview");
    assert_eq!(rows[0]["fallback"], Value::Null);
    rows[0]["belief_info"]["rematch_active"] == true
}

fn active(history: &[Prior]) -> bool {
    preview_rematch_active(history, "")
}

#[test]
fn control_same_shell_last_match_activates() {
    assert!(active(&[prior("m1", FINAL_LOG)]));
}

#[test]
fn newer_match_with_a_different_shell_does_not_hide_the_matching_one() {
    assert!(active(&[
        prior("m1", FINAL_LOG),
        prior("m2", foe_snorlax_level(54)),
    ]));
}

#[test]
fn latest_different_shell_alone_never_activates() {
    assert!(!active(&[prior("m1", foe_snorlax_level(54))]));
}

#[test]
fn seven_distinct_newer_shells_are_scanned_but_eight_stop_the_search() {
    let with = |n: u8| {
        let mut h = vec![prior("match", FINAL_LOG)];
        h.extend((0..n).map(|i| prior(format!("o{i}"), foe_snorlax_level(45 + i))));
        h
    };
    assert!(active(&with(7)), "7 distinct newer rosters must still find the match");
    assert!(!active(&with(8)), "8 distinct newer rosters must stop the search");
}

#[test]
fn repeated_newer_copies_of_one_other_shell_count_once() {
    let mut h = vec![prior("match", FINAL_LOG)];
    h.extend((0..12).map(|i| prior(format!("o{i}"), foe_snorlax_level(54))));
    assert!(active(&h));
}

#[test]
fn other_trainers_rows_never_block_the_search() {
    let mut h = vec![prior("match", FINAL_LOG)];
    for i in 0..10 {
        h.push(Prior {
            id: format!("x{i}"),
            foe: "SomeoneElse",
            side: 1,
            llog: None,
            llog_file: if i % 2 == 0 { None } else { Some("llog/missing.html".into()) },
        });
    }
    assert!(active(&h));
}

#[test]
fn torn_trailing_jsonl_write_and_blank_lines_do_not_block_the_search() {
    let suffix = "\n\n{\"type\":\"match\",\"match_id\":\"torn\",\"side\":1,\"foe\":\"nc2smo";
    assert!(preview_rematch_active(&[prior("m1", FINAL_LOG)], suffix));
}

#[test]
fn crlf_jsonl_is_read() {
    // The first row only writes the LLOG file; the CRLF row is the real match.
    let row = json!({
        "type": "match", "match_id": "m1", "side": 1, "foe": "nc2smoke1",
        "ruleset": "castle-free", "llog_file": "llog/m1.html",
    });
    let mut only_llog = prior("m1", FINAL_LOG);
    only_llog.foe = "unrelated-placeholder";
    assert!(preview_rematch_active(&[only_llog], &format!("{row}\r\n")));
}

#[test]
fn reordered_opponent_preview_slots_still_match() {
    // Swap Cloyster and Zapdos in the opponent's (left) preview column only.
    let a = "<TT>パルシェン♂<B> LV  50</B>○</TT><BR>\n<TT>サンダ−　　<B> LV  50</B>○</TT><BR>";
    let b = "<TT>サンダ−　　<B> LV  50</B>○</TT><BR>\n<TT>パルシェン♂<B> LV  50</B>○</TT><BR>";
    assert!(FINAL_LOG.contains(a), "fixture layout changed");
    assert!(active(&[prior("m1", FINAL_LOG.replacen(a, b, 1))]));
}

#[test]
fn newest_matching_entry_with_unreadable_log_is_a_barrier() {
    // Documented contract: an unknown roster could be a newer copy.
    let missing = Prior {
        llog: None,
        ..prior("m2", "")
    };
    assert!(!active(&[prior("m1", FINAL_LOG), missing]));
}

fn others(prefix: &str, levels: std::ops::Range<u8>) -> Vec<Prior<'static>> {
    levels
        .map(|lv| prior(format!("{prefix}{lv}"), foe_snorlax_level(lv)))
        .collect()
}

#[test]
fn match_in_rotated_file_is_found_behind_newer_other_rosters() {
    let current = others("n", 52..54);
    let rotated = [prior("match", FINAL_LOG)];
    assert!(preview_rematch_active_files(&[
        ("matches.jsonl", &current, ""),
        ("matches.jsonl.1", &rotated, ""),
    ]));
}

#[test]
fn freshly_rotated_log_without_a_current_file_still_finds_the_match() {
    let rotated = [prior("match", FINAL_LOG)];
    assert!(preview_rematch_active_files(&[("matches.jsonl.1", &rotated, "")]));
}

#[test]
fn torn_tail_of_a_rotated_file_is_ignored() {
    let rotated = [prior("match", FINAL_LOG)];
    let torn = "{\"type\":\"match\",\"foe\":\"nc2smoke1\",\"llog_fi";
    assert!(preview_rematch_active_files(&[
        ("matches.jsonl", &[], ""),
        ("matches.jsonl.1", &rotated, torn),
    ]));
}

#[test]
fn rotated_generations_are_read_newest_first() {
    let barrier = [Prior {
        llog: None,
        ..prior("gone", "")
    }];
    let found = [prior("match", FINAL_LOG)];
    // .1 is newer than .2: a barrier in .1 hides a match in .2 ...
    assert!(!preview_rematch_active_files(&[
        ("matches.jsonl.1", &barrier, ""),
        ("matches.jsonl.2", &found, ""),
    ]));
    // ... while a match in .1 is selected before reaching a barrier in .2.
    assert!(preview_rematch_active_files(&[
        ("matches.jsonl.1", &found, ""),
        ("matches.jsonl.2", &barrier, ""),
    ]));
}

#[test]
fn eight_roster_limit_spans_rotated_files() {
    let found = [prior("match", FINAL_LOG)];
    let a = others("a", 40..44);
    let b7 = others("b", 44..47);
    let b8 = others("b", 44..48);
    assert!(preview_rematch_active_files(&[
        ("matches.jsonl", &a, ""),
        ("matches.jsonl.1", &b7, ""),
        ("matches.jsonl.2", &found, ""),
    ]));
    assert!(!preview_rematch_active_files(&[
        ("matches.jsonl", &a, ""),
        ("matches.jsonl.1", &b8, ""),
        ("matches.jsonl.2", &found, ""),
    ]));
}
