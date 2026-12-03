//! Golden assertions transcribed from the captured forms, including submitted field sets.
mod common;

use castle_wire::*;
use common::*;
use serde::Deserialize;
use std::fs;

fn assert_post(page: &PageState, action: ActionCommit, declared: &[(&str, &str)]) {
    let HttpOp::PostForm {
        url,
        fields,
        encoded_body,
    } = commit_action(page, &action, &context()).unwrap()
    else {
        panic!("expected form POST")
    };
    assert_eq!(url, ROOM);
    let mut expected = declared.to_vec();
    expected.extend([("NAME", "A&B"), ("PASS", "+")]);
    let mut actual: Vec<_> = fields
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    actual.sort();
    expected.sort();
    assert_eq!(actual, expected);
    let mut encoded: Vec<_> = url::form_urlencoded::parse(encoded_body.as_bytes()).collect();
    encoded.sort();
    assert_eq!(
        encoded
            .iter()
            .map(|(k, v)| (k.as_ref(), v.as_ref()))
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn host_join_wait_and_finish_from_captured_pages() {
    let enter = |mode| ActionCommit::EnterRoom {
        mode,
        msg: "a + b".into(),
        lturn: 3,
        tlimit: 5,
    };
    let empty = page(&fixture("01_entry_empty"));
    let PageState::Entry(f) = &empty else {
        panic!("empty room")
    };
    assert!(!f.p1_waiting);
    assert_eq!(f.host_lturn, Some(0));
    assert_eq!(
        f.declared_inputs
            .iter()
            .map(|s| s.to_ascii_uppercase())
            .collect::<Vec<_>>(),
        ["ACTION", "NAME", "PASS", "MSG", "MOBILE", "OVFL", "L_TURN", "TLIMIT"]
    );
    assert_post(
        &empty,
        enter(EntryMode::Host),
        &[
            ("ACTION", "ENTORY"),
            ("MSG", "a + b"),
            ("TLIMIT", "5"),
            ("L_TURN", "3"),
            ("TEAM", "0"),
        ],
    );
    assert_eq!(
        commit_action(&empty, &enter(EntryMode::Join), &context()).unwrap(),
        HttpOp::Wait {
            reason: WaitReason::WaitingForHost
        }
    );

    let occupied = page(&fixture("03_entry_occupied"));
    let PageState::Entry(f) = &occupied else {
        panic!("occupied room")
    };
    assert_eq!(f.p1_name.as_deref(), Some("nc2smoke1"));
    assert!(f.p1_waiting);
    assert_eq!(f.declared_inputs, ["ACTION", "NAME", "PASS"]);
    assert_post(
        &occupied,
        enter(EntryMode::Join),
        &[("ACTION", "ENTORY"), ("TEAM", "0")],
    );
    assert!(matches!(
        commit_action(&occupied, &enter(EntryMode::Host), &context()),
        Err(CommitError::RoomOccupied { .. })
    ));
    for (file, expected) in [
        ("02_entry_host_wait", PageState::WaitingEntry),
        ("04_wait_opponent_pdinput", PageState::WaitingTurn),
    ] {
        assert_eq!(page(&fixture(file)), expected);
        assert_eq!(
            commit_action(&expected, &ActionCommit::Poll, &context()).unwrap(),
            HttpOp::Get { url: ROOM.into() }
        );
    }
    let result = fixture("15_game_over_win");
    assert_eq!(
        page(&result),
        PageState::Finished {
            reason: FinishedReason::MatchEndPage,
            outcome_banner: Some(OutcomeBanner::Win {
                winner: "nc2smoke1".into()
            })
        }
    );
    assert_eq!(
        resolve_outcome(&result, "nc2smoke2", Some("nc2smoke1")),
        MatchOutcome::Lose
    );
}

#[test]
fn preview_confirmation_and_companion_party_preserve_slot_order() {
    let check = page(&fixture("05_preview_check"));
    let PageState::PreviewCheck(f) = &check else {
        panic!("preview")
    };
    assert_eq!(f.sente_values, ["1", "2", "3", "4", "5", "6"]);
    assert_eq!(f.bench_checkboxes, ["P1", "P2", "P3", "P4", "P5", "P6"]);
    let roster = f.roster.as_ref().unwrap();
    assert_eq!(
        [roster.p1_name.as_str(), roster.p2_name.as_str()],
        ["nc2smoke1", "nc2smoke2"]
    );
    for mons in [&roster.p1_mons, &roster.p2_mons] {
        assert_eq!(
            mons.iter()
                .map(|m| (
                    m.species_id.as_str(),
                    m.level,
                    m.gender.as_str(),
                    m.item_flag
                ))
                .collect::<Vec<_>>(),
            [
                ("snorlax", 55, "M", true),
                ("cloyster", 50, "M", true),
                ("zapdos", 50, "", true),
                ("starmie", 50, "", true),
                ("steelix", 50, "M", true),
                ("gengar", 50, "M", true)
            ]
        );
    }
    for (picks, fields) in [
        (vec![5], vec![("ACTION", "CHECK"), ("SENTE", "6")]),
        (
            vec![2, 0, 4],
            vec![
                ("ACTION", "CHECK"),
                ("SENTE", "3"),
                ("P1", "1"),
                ("P5", "1"),
            ],
        ),
    ] {
        assert_post(
            &check,
            ActionCommit::SubmitPreview { picked: picks },
            &fields,
        );
    }
    for bad in [vec![], vec![0, 0], vec![6], vec![0, 1, 2, 3]] {
        assert!(commit_action(
            &check,
            &ActionCommit::SubmitPreview { picked: bad },
            &context()
        )
        .is_err());
    }
    let confirm = page(&fixture("06_preview_select"));
    let PageState::PreviewSelect(f) = &confirm else {
        panic!("confirmation")
    };
    assert_eq!(
        f.hidden_fields
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect::<Vec<_>>(),
        [
            ("ACTION", "SELECT"),
            ("SENTE", "3"),
            ("P1", "1"),
            ("P5", "1")
        ]
    );
    assert_post(
        &confirm,
        ActionCommit::ConfirmPreview {
            picked: vec![2, 4, 0],
        },
        &[
            ("ACTION", "SELECT"),
            ("SENTE", "3"),
            ("P1", "1"),
            ("P5", "1"),
        ],
    );
    for bad in [vec![0, 2, 4], vec![2], vec![2, 0, 3]] {
        assert!(matches!(
            commit_action(
                &confirm,
                &ActionCommit::ConfirmPreview { picked: bad },
                &context()
            ),
            Err(CommitError::SelectConfirmationMismatch { .. })
        ));
    }
    assert_eq!(
        verify_select_post_outcome(&confirm),
        SelectPostOutcome::Rejected
    );
    let pdat = decode_pdat(&fixture("08_pdat_live"), Vocab::shared()).unwrap();
    assert_eq!(pdat.foe_remaining, Some(3));
    for mons in [&pdat.mons, &f.confirmed_mons] {
        let summary: Vec<_> = mons
            .iter()
            .map(|m| {
                (
                    m.species_id.as_deref().unwrap(),
                    m.level,
                    m.hp,
                    m.max_hp,
                    m.item.as_str(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("zapdos", 50, 196, 196, "mintberry"),
                ("snorlax", 55, 292, 292, "leftovers"),
                ("steelix", 50, 181, 181, "polkadotbow")
            ]
        );
        let moves: Vec<_> = mons
            .iter()
            .flat_map(|m| &m.moves)
            .map(|m| (m.move_id.as_str(), m.pp))
            .collect();
        assert_eq!(
            moves,
            [
                ("thunderbolt", 24),
                ("hiddenpower", 24),
                ("whirlwind", 32),
                ("rest", 16),
                ("doubleedge", 24),
                ("curse", 16),
                ("rest", 16),
                ("sleeptalk", 16),
                ("earthquake", 16),
                ("toxic", 16),
                ("roar", 32),
                ("explosion", 8)
            ]
        );
    }
}

#[test]
fn captured_turn_forms_submit_only_the_advertised_choices() {
    for (file, phase, now, values) in [
        (
            "07_battle_turn0",
            TurnPhase::Input,
            "",
            &["W1", "W2", "W3", "W4", "C2", "C3"][..],
        ),
        (
            "10_battle_turn1",
            TurnPhase::Input,
            "1",
            &["W1", "W2", "W3", "W4", "C2", "C3"],
        ),
        (
            "11_forced_switch_multi",
            TurnPhase::Change,
            "3",
            &["C2", "C3"],
        ),
        (
            "13_forced_switch_double_ko",
            TurnPhase::Change,
            "7",
            &["C2", "C3"],
        ),
    ] {
        let p = page(&fixture(file));
        let PageState::BattleTurn(f) = &p else {
            panic!("{file}")
        };
        assert_eq!(f.phase, phase);
        assert!(f.has_now_input);
        assert_eq!(f.now_token, now);
        assert_eq!(
            f.options
                .iter()
                .map(|o| o.value.as_str())
                .collect::<Vec<_>>(),
            values
        );
        for &v in values {
            assert_post(
                &p,
                ActionCommit::SubmitTurn {
                    option_value: v.into(),
                },
                &[("ACTION", phase.action_name()), ("NOW", now), ("MOVE", v)],
            );
        }
        assert!(commit_action(
            &p,
            &ActionCommit::SubmitTurn {
                option_value: "C5".into()
            },
            &context()
        )
        .is_err());
        if phase == TurnPhase::Input {
            let [left, right] = &f.active_sides;
            assert_eq!(
                (
                    left.species_id.as_deref(),
                    left.level,
                    left.gender.as_str(),
                    left.max_hp
                ),
                (Some("snorlax"), 55, "M", Some(292))
            );
            assert_eq!(
                (right.species_id.as_deref(), right.level, right.max_hp),
                (Some("zapdos"), 50, Some(196))
            );
            assert!(left.status_parsed && right.status_parsed);
            assert_eq!(
                (left.hp, right.hp),
                if now.is_empty() {
                    (Some(292), Some(196))
                } else {
                    (Some(228), Some(84))
                }
            );
        }
        let key = f.submit_key();
        assert!(!verify_battle_post_accepted(&p, &key));
        assert!(verify_battle_post_accepted(&PageState::WaitingTurn, &key));
    }
}

#[derive(Deserialize)]
struct Manifest {
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Step {
    action: String,
    now: String,
    opts: Vec<(String, String)>,
    submitted: String,
    pdat: Option<Vec<String>>,
}

fn check_probe_pdat(rows: &[String]) {
    let pdat = decode_pdat_flat_rows(rows, Vocab::shared()).unwrap();
    let remaining = rows
        .iter()
        .find_map(|s| s.split_once("相手の残り："))
        .unwrap()
        .1
        .trim_end_matches('|')
        .trim();
    assert_eq!(pdat.foe_remaining, Some(remaining.parse().unwrap()));
    let cells: Vec<_> = rows
        .iter()
        .filter_map(|r| {
            let cells: Vec<_> = r
                .strip_prefix('|')?
                .strip_suffix('|')?
                .split("| |")
                .map(str::trim)
                .collect();
            (cells.len() == 9 && cells[0].parse::<u8>().is_ok()).then_some(cells)
        })
        .collect();
    assert_eq!(pdat.mons.len(), cells.len());
    for (m, row) in pdat.mons.iter().zip(cells) {
        let (hp, max) = row[2].split_once('／').unwrap();
        assert_eq!(
            (m.hp, m.max_hp, m.level),
            (
                hp.parse().unwrap(),
                max.parse().unwrap(),
                row[0].parse().unwrap()
            )
        );
        assert!(m.species_id.is_some());
        assert_eq!(
            m.species_id.as_deref(),
            Vocab::shared().lookup_species(row[1])
        );
        assert_eq!(
            m.gender,
            if row[1].ends_with('♂') {
                "M"
            } else if row[1].ends_with('♀') {
                "F"
            } else {
                ""
            }
        );
        assert_eq!(
            m.status,
            if hp == "0" {
                "fnt"
            } else {
                match row[3] {
                    "" => "",
                    "ねむり" => "slp",
                    s => panic!("unmapped probe status {s}"),
                }
            }
        );
        assert_eq!(m.item, row[8]); // All captured probe item cells are blank.
        let moves: Vec<_> = row[4..8]
            .iter()
            .filter(|c| **c != "(0)")
            .map(|c| {
                let (name, pp) = c.strip_suffix(')').unwrap().rsplit_once('(').unwrap();
                (
                    Vocab::shared().lookup_move(name).unwrap(),
                    pp.parse::<i32>().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            m.moves
                .iter()
                .map(|m| (m.move_id.as_str(), m.pp))
                .collect::<Vec<_>>(),
            moves
        );
    }
}

#[test]
fn every_probe_option_and_flattened_party_row_survives_replay() {
    let dir = root().join("crates/engine/tests/fixtures/castle");
    let mut counts = [0; 5];
    for e in fs::read_dir(dir).unwrap() {
        let path = e.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if !name.starts_with("probe12") || !name.ends_with(".manifest.json") {
            continue;
        }
        counts[0] += 1;
        let probe: Manifest = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for s in probe.steps {
            let phase = match s.action.as_str() {
                "INPUT" => {
                    counts[1] += 1;
                    TurnPhase::Input
                }
                "CHANGE" => {
                    counts[2] += 1;
                    TurnPhase::Change
                }
                "BATONN" => {
                    counts[3] += 1;
                    TurnPhase::Batonn
                }
                s => panic!("{s}"),
            };
            let mut html = format!(
                "<form><input name=ACTION value={}><input name=NOW value='{}'><select name=MOVE>",
                s.action, s.now
            );
            for (v, label) in &s.opts {
                html.push_str(&format!("<option value={v}>{label}"));
            }
            html.push_str("</select></form>");
            let p = page(&html);
            let PageState::BattleTurn(f) = &p else {
                panic!("{name}")
            };
            assert_eq!(f.phase, phase);
            assert_eq!(f.options.len(), s.opts.len());
            for (o, (v, label)) in f.options.iter().zip(&s.opts) {
                assert_eq!(o.value, *v);
                let nums: Vec<i32> = label
                    .split(['[', ']', '/'])
                    .skip(1)
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                let playable = match v.as_bytes()[0] {
                    b'W' => {
                        assert_eq!(o.kind, OptionKind::Move);
                        assert!(o.move_id.is_some(), "{name}: {label}");
                        assert_eq!(o.pp, Some(nums[0]));
                        nums[0] != 0
                    }
                    b'C' => {
                        assert_eq!(o.kind, OptionKind::Switch);
                        assert!(o.species_id.is_some());
                        assert_eq!((o.hp, o.max_hp), (Some(nums[0]), Some(nums[1])));
                        let suffix = label.split_once(']').unwrap().1.trim();
                        let status = match (nums[0], suffix) {
                            (0, _) => OptionStatus::Explicit("fnt".into()),
                            (_, "どく") => OptionStatus::Explicit("psn".into()),
                            (_, "●") => OptionStatus::MaskedDot,
                            (_, "") => OptionStatus::None,
                            _ => panic!("{label}"),
                        };
                        assert_eq!(o.status, status);
                        nums[0] != 0
                    }
                    b'A' => {
                        assert_eq!(o.kind, OptionKind::Auto);
                        true
                    }
                    _ => panic!("{name}: {v}"),
                };
                if v != "A" {
                    assert_eq!(o.slot_index, v[1..].parse::<usize>().unwrap());
                }
                assert_eq!(o.is_playable(), playable);
                let action = ActionCommit::SubmitTurn {
                    option_value: v.clone(),
                };
                if playable {
                    assert_post(
                        &p,
                        action,
                        &[("ACTION", &s.action), ("NOW", &s.now), ("MOVE", v)],
                    );
                } else {
                    assert!(commit_action(&p, &action, &context()).is_err());
                }
            }
            assert!(
                f.playable_options().iter().any(|o| o.value == s.submitted),
                "{name}: {}",
                s.submitted
            );
            if let Some(rows) = s.pdat {
                counts[4] += 1;
                check_probe_pdat(&rows);
            }
        }
    }
    assert_eq!(counts, [11, 234, 4, 1, 47]);
}
