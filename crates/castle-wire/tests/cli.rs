mod common;
use castle_wire::*;
use common::*;
use serde_json::{json, Value};

#[test]
fn raw_http_to_page_to_commit_over_stdin_and_file() {
    let html = fixture("07_battle_turn0");
    let (euc, _, bad) = encoding_rs::EUC_JP.encode(&html);
    assert!(!bad);
    let mut raw = format!("HTTP/1.0 200 OK\r\nContent-Length: {}\r\n\r\n", euc.len()).into_bytes();
    raw.extend_from_slice(&euc);
    raw.extend_from_slice(b"ignored");
    let wire = cli_json(&["decode-http"], &raw);
    // EUC-JP encodes both minus glyphs as A1 DD, decoded by encoding_rs as U+FF0D.
    assert_eq!(wire["html"], html.replace('−', "－"));
    assert_eq!(wire["had_encoding_errors"], false);
    let p = cli_json(&["decode-page", "--room-url", ROOM, "--euc-jp"], &euc);
    assert_eq!(
        p,
        cli_json(
            &["decode-page", "--room-url", ROOM],
            wire["html"].as_str().unwrap().as_bytes()
        )
    );
    assert_eq!(p["page"], "battle_turn");
    assert_eq!(p["now_token"], "");
    assert_eq!(p["options"][0]["move_id"], "thunderbolt");
    let file = fixture_path("07_battle_turn0");
    let args = [
        "commit",
        "--room-url",
        ROOM,
        "--name",
        "A&B",
        "--pass",
        "+",
        "--commit-json",
        r#"{"commit":"submit_turn","option_value":"W1"}"#,
        "--file",
        file.to_str().unwrap(),
    ];
    let op = cli_json(&args, &[]);
    assert_eq!(op["op"], "post_form");
    assert_eq!(op["url"], ROOM);
    assert_eq!(
        op["encoded_body"],
        "ACTION=INPUT&NAME=A%26B&PASS=%2B&MOVE=W1&NOW="
    );
    let pdat = cli_json(
        &[
            "decode-pdat",
            "--file",
            fixture_path("08_pdat_live").to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(pdat["foe_remaining"], 3);
    assert_eq!(
        pdat["mons"][2]["moves"][3],
        json!({"move_id":"explosion","pp":8})
    );
}

#[test]
fn both_output_formats_match_for_live_and_terminal_logs() {
    for name in [
        "09_llog_turn0_live",
        "12_llog_midgame_live",
        "14_llog_final_win",
    ] {
        let html = fixture(name);
        let (euc, _, bad) = encoding_rs::EUC_JP.encode(&html);
        assert!(!bad);
        let args = [
            "decode-llog",
            "--euc-jp",
            "--emit-next-turn",
            "--format",
            "json",
        ];
        let state = cli_json(&args, &euc);
        let mut ps_args = args;
        ps_args[4] = "ps";
        let ps = stdout(cli(&ps_args, &euc));
        let lines: Vec<&str> = ps.lines().collect();
        assert_eq!(state["lines"], json!(lines));
        assert_eq!(lines[12], "|teampreview|3");
        assert_eq!(
            lines.last().copied(),
            Some(if name.starts_with("09") {
                "|turn|1"
            } else {
                "|turn|12"
            })
        );
        assert_eq!(state["unknown_lines"], json!([]));
    }
}

#[test]
fn cli_returns_failure_for_bad_inputs_and_incompatible_actions() {
    for (args, input) in [
        (vec!["decode-http"], &b"no status line"[..]),
        (vec!["decode-llog"], b"<p>no preview"),
        (vec!["encode-pd0"], b"[]"),
        (
            vec![
                "commit",
                "--room-url",
                ROOM,
                "--name",
                "A",
                "--pass",
                "B",
                "--commit-json",
                r#"{"commit":"submit_turn","option_value":"W1"}"#,
            ],
            b"<h1>ERROR!</h1>",
        ),
        (vec!["decode-page", "--room-url"], b""),
    ] {
        let out = cli(&args, input);
        assert!(!out.status.success(), "{args:?}");
        assert!(!out.stderr.is_empty());
        assert!(out.stdout.is_empty());
    }
}

fn unknown_event_summary(flags: &[&str]) -> (bool, Value) {
    let dir = root().join("crates/castle-wire/tests/fixtures/unknown-event");
    let mut args = vec!["verify-corpus", "--dir", dir.to_str().unwrap()];
    args.extend_from_slice(flags);
    let out = cli(&args, &[]);
    let summary = String::from_utf8(out.stdout).unwrap();
    assert_eq!(summary.lines().count(), 1);
    let json: Value = serde_json::from_str(&summary).unwrap();
    assert_eq!(json["files"], 1);
    assert_eq!(json["parse_errors"], 0);
    assert_eq!(json["unknown_lines"], 1);
    (out.status.success(), json)
}

#[test]
fn strict_corpus_cli_reports_one_unknown_in_a_single_json_summary() {
    let (success, summary) = unknown_event_summary(&["--incremental", "--strict"]);
    assert!(!success);
    assert_eq!(summary["ok"], false);
    assert_eq!(summary["incremental"], true);
}

#[test]
fn unknown_event_also_fails_corpus_verification_without_flags() {
    let (success, summary) = unknown_event_summary(&[]);
    assert!(
        !success,
        "§8.1 requires nonzero exit for unknown events: {summary}"
    );
}

#[test]
fn redirect_status_without_location_still_classifies_the_cli_body() {
    let html = fixture("07_battle_turn0");
    let mut wire = HttpWire::ok_html(&html);
    wire.status_code = 302;
    let expected =
        serde_json::to_value(decode_page(&wire, &context().room_url, Vocab::shared())).unwrap();
    assert_eq!(expected["page"], "battle_turn");
    let classified = cli_json(
        &["decode-page", "--status", "302", "--room-url", ROOM],
        html.as_bytes(),
    );
    assert_eq!(classified["page"], expected["page"]);
}

#[test]
fn redirect_status_without_location_still_commits_the_supplied_form() {
    let file = fixture_path("07_battle_turn0");
    let committed = cli_json(
        &[
            "commit",
            "--status",
            "301",
            "--room-url",
            ROOM,
            "--name",
            "A",
            "--pass",
            "B",
            "--commit-json",
            r#"{"commit":"submit_turn","option_value":"W1"}"#,
            "--file",
            file.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(committed["op"], "post_form");
}
