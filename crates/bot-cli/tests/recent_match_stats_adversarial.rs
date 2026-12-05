mod support;

use nc2000_bot_cli::assets::parse_utc_iso_unix;
use nc2000_bot_cli::logger::append_jsonl;
use nc2000_bot_cli::stats::{collect_recent_human_stats_at, RecentMatchStats};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use support::TempDir;

// 2025-03-01T00:00:00Z. Keeping the clock fixed also exercises the February boundary.
const NOW: i64 = 1_740_787_200;
const CURRENT: &str = "2025-02-28T23:59:59Z";

fn record(id: &str, ts: &str, outcome: &str) -> Value {
    json!({
        "type": "match",
        "match_id": id,
        "ts": ts,
        "foe": "Opponent",
        "outcome": outcome,
        "provenance": {"policy_epoch": "policy-current", "castle_policy_epoch": "castle-current"},
    })
}

fn append(dir: &TempDir, generation: &str, records: &[Value]) {
    let path = dir
        .path()
        .join("castle")
        .join(format!("matches.jsonl{generation}"));
    for record in records {
        append_jsonl(&path, record).unwrap();
    }
}

fn collect(path: &Path) -> RecentMatchStats {
    collect_recent_human_stats_at(path, NOW, Some("Alpha Red"))
}

#[test]
fn rolling_window_covers_rotations_offsets_across_policies_and_excludes_self_play() {
    let dir = TempDir::new();
    let win = record("win", "2025-02-22T09:00:00+09:00", "WIN");
    let mut self_play = record("self", CURRENT, "WIN");
    self_play["foe"] = json!(" ＡＬＰＨＡ&nbsp;ＲＥＤ ");
    let mut older_policy = record("older-policy", CURRENT, "LOSE");
    older_policy["provenance"]["castle_policy_epoch"] = json!("old");
    let mut legacy = record("legacy", "2025-02-28T18:00:00-05:00", "LOSE");
    legacy["provenance"] = json!({"policy_epoch": "policy-current"});
    append(&dir, "", &[win.clone(), self_play, older_policy]);
    append(
        &dir,
        ".1",
        &[
            win,
            legacy,
            record("old", "2025-02-22T08:59:59+09:00", "WIN"),
        ],
    );
    append(
        &dir,
        ".2",
        &[
            record("skew-boundary", "2025-03-01T00:05:00Z", "DRAW"),
            record("future", "2025-03-01T00:05:01Z", "WIN"),
            record("timeout", CURRENT, "END"),
        ],
    );
    assert_eq!(
        collect(dir.path()),
        RecentMatchStats {
            wins: 1,
            losses: 2,
            draws: 1
        }
    );
}

#[test]
fn rejected_copies_cannot_hide_eligible_records_in_a_rotation() {
    let eligible = record("copied-id", CURRENT, "WIN");
    let mut missing_time = eligible.clone();
    missing_time.as_object_mut().unwrap().remove("ts");
    let mut incomplete = eligible.clone();
    incomplete["outcome"] = json!("ABORTED");
    let mut self_play = eligible.clone();
    self_play["foe"] = json!("Alpha Red");
    let rejected = [
        ("timestamp missing", missing_time),
        ("undecided outcome", incomplete),
        ("self-play", self_play),
    ];
    let totals: Vec<_> = rejected
        .into_iter()
        .map(|(reason, row)| {
            let dir = TempDir::new();
            append(&dir, "", &[row]);
            append(&dir, ".1", std::slice::from_ref(&eligible));
            append(&dir, ".2", std::slice::from_ref(&eligible));
            (reason, collect(dir.path()).wins)
        })
        .collect();
    assert_eq!(
        totals,
        [
            ("timestamp missing", 1),
            ("undecided outcome", 1),
            ("self-play", 1),
        ]
    );
}

#[test]
fn legacy_rows_without_policy_metadata_count_once_across_rotations() {
    let dir = TempDir::new();
    let mut legacy = record("legacy-win", CURRENT, "WIN");
    let fields = legacy.as_object_mut().unwrap();
    fields.remove("type");
    fields.remove("provenance");
    let mut old_copy = record("legacy-win", CURRENT, "WIN");
    old_copy["provenance"] = json!({"policy_epoch": "retired-policy"});
    let mut old_loss = record("old-loss", CURRENT, "LOSE");
    old_loss["provenance"] = json!({"castle_policy_epoch": "retired-castle-policy"});
    let mut metadata_only = record("decision", CURRENT, "DRAW");
    metadata_only["type"] = json!("decision");
    append(&dir, "", &[legacy, metadata_only]);
    append(&dir, ".1", &[old_copy, old_loss]);
    append(&dir, ".2", &[record("current-draw", CURRENT, "DRAW")]);

    assert_eq!(
        collect(dir.path()).to_json(),
        json!({
            "window_days": 7,
            "wins": 1,
            "losses": 1,
            "draws": 1,
            "total": 3,
            "label": "1勝1敗1分",
        })
    );
}

#[test]
fn malformed_utf8_row_does_not_hide_later_decided_matches() {
    let dir = TempDir::new();
    append(&dir, "", &[record("before", CURRENT, "WIN")]);
    let path = dir.path().join("castle/matches.jsonl");
    let mut file = OpenOptions::new().append(true).open(path).unwrap();
    file.write_all(b"{truncated json\n\xff\xfe\n").unwrap();
    drop(file);
    append(&dir, "", &[record("after", CURRENT, "LOSE")]);
    assert_eq!(
        collect(dir.path()),
        RecentMatchStats {
            wins: 1,
            losses: 1,
            draws: 0
        }
    );
}

#[test]
fn utc_parser_checks_civil_dates_offsets_and_fraction_syntax() {
    for (ts, expected) in [
        ("1970-01-01T00:00:00Z", 0),
        ("1970-01-01T00:00:00.000000001+00:01", -60),
        ("1969-12-31t23:59:59.9z", -1),
        ("1999-12-31T23:00:00-01:00", 946_684_800),
        ("2000-02-29T00:00:00Z", 951_782_400),
    ] {
        assert_eq!(parse_utc_iso_unix(ts), Some(expected), "{ts}");
    }
    for ts in [
        "1900-02-29T00:00:00Z",
        "2025-04-31T00:00:00Z",
        "2025-01-01T24:00:00Z",
        "2025-01-01T00:00:00+24:00",
        "2025-01-01T00:00:00+00:60",
        "2025-01-01T00:00:00.Z",
        "2025-01-01T00:00:00.１Z",
        "2025-01-01T00:00:00",
        "2025-01-01T00:00:00ZZ",
    ] {
        assert_eq!(parse_utc_iso_unix(ts), None, "{ts}");
    }
}

#[test]
fn utc_parser_rejects_leap_seconds_on_ordinary_minutes() {
    assert!(parse_utc_iso_unix("2016-12-31T23:59:60Z").is_some());
    assert!(parse_utc_iso_unix("2017-01-01T08:59:60+09:00").is_some());
    let accepted: Vec<_> = [
        "2025-02-28T23:59:60Z",
        "2016-12-31T12:00:60Z",
        "2016-12-31T23:59:60+09:00",
    ]
    .into_iter()
    .filter(|ts| parse_utc_iso_unix(ts).is_some())
    .collect();
    assert!(
        accepted.is_empty(),
        "accepted invalid leap seconds: {accepted:?}"
    );
}
