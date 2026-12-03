//! Optional, private EUC-JP archive. Never fetch or copy it into the test tree.
mod common;

use castle_wire::*;
use common::*;
use regex::Regex;
use serde_json::{json, Value};
use std::{fs, io, path::PathBuf, process::Command};

fn archive() -> Option<Vec<PathBuf>> {
    archive_files(&root().join("data/pbs-castle-logs/logs"))
}

fn archive_files(dir: &std::path::Path) -> Option<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
        Err(e) => panic!("cannot read Castle archive: {e}"),
    };
    let mut files: Vec<_> = entries
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "html"))
        .collect();
    files.sort();
    (!files.is_empty()).then_some(files)
}

#[test]
fn absent_private_data_skips_only_the_archive_gate() {
    let path = root().join("crates/castle-wire/tests/fixtures/unknown-event/no-such-archive");
    assert!(archive_files(&path).is_none());
}

fn archive_html(path: &std::path::Path) -> String {
    let (html, bad) = decode_euc_jp(&fs::read(path).unwrap());
    assert!(!bad, "invalid EUC-JP in {}", path.display());
    html
}

#[test]
fn archive_cli_summary_counts_every_log_and_unknown_event() {
    let Some(files) = archive() else { return };
    let dir = files[0].parent().unwrap().to_str().unwrap();
    let summary = cli_json(
        &["verify-corpus", "--dir", dir, "--strict", "--incremental"],
        &[],
    );
    assert_eq!(summary["files"], files.len());
    assert_eq!(summary["ok"], true);
    for key in [
        "parse_errors",
        "encoding_errors",
        "unknown_lines",
        "incremental_errors",
        "incremental_rebuilds",
    ] {
        assert_eq!(summary[key], 0, "{key}");
    }
    assert!(summary["turns"].as_u64().unwrap() > 0);
}

#[test]
fn every_archive_turn_extends_the_prior_live_view_with_fixed_hp_evidence() {
    let Some(files) = archive() else { return };
    let hr = Regex::new(r"(?i)<hr\b[^>]*>").unwrap();
    let banner = Regex::new(r#"(?is)<font\b[^>]*\bcolor="(?:goldenrod|black)"[^>]*>[^<]*(?:ＷＩＮ|ＤＲＡＷ|WIN|DRAW)[^<]*</font>"#).unwrap();
    let footer = "<p align=right><a href='PS.cgi?ACTION=PDAT'>データ</a>／<a href='PS.cgi?ACTION=SLOG'>戻る</a></p></body></html>";
    let mut form = decode_battle_turn(
        &fixture("07_battle_turn0"),
        TurnPhase::Input,
        Vocab::shared(),
    );
    for file in files {
        let raw = archive_html(&file);
        let full = decode_llog(&raw, None, &Default::default(), Vocab::shared()).unwrap();
        assert!(
            full.turns
                .iter()
                .flat_map(|t| &t.events)
                .all(|e| !matches!(e, CastleEvent::Unknown { .. })),
            "{}",
            file.display()
        );
        let opts = LlogOptions {
            emit_next_turn_on_tail: true,
            known_max_hp: std::array::from_fn(|side| {
                full.last_hp[side]
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, hp)| hp.map(|(_, max)| (slot, max)))
                    .collect()
            }),
        };
        let preview = decode_preview(&raw, Vocab::shared()).unwrap();
        let mut cursor = LlogCursor::from_preview(&preview);
        // Segment 0 is the header, segment 1 the leads. Use the actual byte cuts.
        // Cut off only the terminal banner and its tail. A final Explosion victim can
        // still be alive in this pre-banner view, but the preceding prefix must survive.
        let pre_banner = banner
            .find(&raw)
            .map_or(raw.as_str(), |m| &raw[..m.start()]);
        assert_eq!(
            pre_banner.len() < raw.len(),
            full.outcome_banner.is_some(),
            "unrecognized archive banner in {}",
            file.display()
        );
        let cuts: Vec<_> = hr
            .find_iter(pre_banner)
            .map(|m| m.start())
            .skip(1)
            .chain(std::iter::once(pre_banner.len()))
            .collect();
        let count = usize::from(full.turns_seen) + 1;
        assert!(cuts.len() >= count, "missing cuts in {}", file.display());
        for (turn, &end) in cuts.iter().take(count).enumerate() {
            let slice = format!("{}{footer}", &raw[..end]);
            let state = decode_llog(&slice, None, &opts, Vocab::shared()).unwrap();
            assert_eq!(
                usize::from(state.turns_seen),
                turn,
                "{} at cut {turn}",
                file.display()
            );
            form.now_token = turn.to_string();
            let sync = sync_llog(&cursor, &state, &form).unwrap();
            assert!(!sync.rebuilt, "{} at cut {turn}", file.display());
            assert!(
                !sync.delta_lines.is_empty(),
                "{} at cut {turn}",
                file.display()
            );
            assert_eq!(state.lines[cursor.emitted_lines.len()..], sync.delta_lines);
            assert_eq!(sync.next_cursor.emitted_lines, state.lines);
            cursor = sync.next_cursor;
        }
    }
}

#[test]
fn unique_archive_trajectories_match_python_gate_b_at_each_roster_slot() {
    let Some(files) = archive() else { return };
    let out = Command::new("python3")
        .arg("-B")
        .arg(root().join("crates/castle-wire/tests/shadow_oracle.py"))
        .arg(root())
        .output()
        .expect("python3 is required for the installed Castle archive");
    let expected: Value = serde_json::from_str(&stdout(out)).unwrap();
    let records = expected.as_object().unwrap();
    assert!(!records.is_empty());
    if files.len() == 737 {
        assert_eq!(records.len(), 711);
    }
    for (name, record) in records {
        let path = files[0].with_file_name(name);
        let state = decode_llog(
            &archive_html(&path),
            None,
            &Default::default(),
            Vocab::shared(),
        )
        .unwrap();
        let (kind, winner) = match &state.outcome_banner {
            Some(OutcomeBanner::Win { winner }) => (
                "win",
                state
                    .players
                    .iter()
                    .position(|p| norm_trainer_compare(p) == *winner),
            ),
            Some(OutcomeBanner::Draw) => ("draw", None),
            None => ("undecided", None),
            other => panic!("unexpected archive outcome {other:?}"),
        };
        let sides: Vec<Vec<Value>> = (0..2)
            .map(|s| {
                state.rosters[s]
                    .iter()
                    .enumerate()
                    .map(|(i, mon)| {
                        json!([
                            mon.species_id,
                            state.appeared[s][i],
                            state.fainted[s][i],
                            state.last_cur_hp[s][i],
                            state.last_hp[s][i].map(|(_, max)| max)
                        ])
                    })
                    .collect()
            })
            .collect();
        let got = json!({"players":state.players, "turns":state.turns_seen, "outcome_kind":kind,
            "winner_side":winner, "post_win_truncated":state.post_win_truncated,
            "traps_seen":state.traps_seen, "sides":sides});
        for (key, value) in record.as_object().unwrap() {
            assert_eq!(&got[key], value, "{name}: {key}");
        }
    }
}
