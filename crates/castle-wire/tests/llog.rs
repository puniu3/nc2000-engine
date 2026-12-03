//! Short plays isolate side attribution, turn boundaries, and provisional evidence.
mod common;
use castle_wire::*;
use common::*;

fn opening() -> String {
    fixture("09_llog_turn0_live")
        .split_once("<p Align=\"right\"><a Href=")
        .unwrap()
        .0
        .to_owned()
}

fn parse(html: &str, opts: &LlogOptions) -> LlogState {
    let state = decode_llog(html, None, opts, Vocab::shared()).unwrap();
    assert!(state.unknown_lines.is_empty(), "{:?}", state.unknown_lines);
    state
}

fn one_turn(body: &str) -> LlogState {
    parse(&format!("{}<hr>{body}", opening()), &Default::default())
}

fn actions(s: &LlogState) -> &[String] {
    let start = s.lines.iter().position(|l| l == "|turn|1").unwrap() + 1;
    &s.lines[start..]
}

#[test]
fn completed_and_live_captures_agree_on_leads_turns_and_slot_hp() {
    let live = fixture("09_llog_turn0_live");
    let t0 = parse(&live, &Default::default());
    assert_eq!(t0.opening_leads, [Some(0), Some(2)]);
    assert_eq!(t0.turns_seen, 0);
    assert_eq!(t0.lines.last().unwrap(), "|turn|1");
    assert_eq!(t0.players, ["nc2smoke1", "nc2smoke2"]);
    assert_eq!(t0.outcome_banner, None);
    let final_html = fixture("14_llog_final_win");
    assert_eq!(fixture("12_llog_midgame_live"), final_html);
    let final_state = parse(&final_html, &Default::default());
    assert_eq!(final_state.turns_seen, 11);
    assert_eq!(
        final_state.outcome_banner,
        Some(OutcomeBanner::Win {
            winner: "nc2smoke1".into()
        })
    );
    assert_eq!(final_state.last_hp[0][4], Some((38, 181)));
    assert_eq!(
        final_state.fainted[1],
        [true, false, true, false, true, false]
    );
    assert_eq!(
        final_state.appeared[0],
        [true, true, false, false, true, false]
    );
    let segments: Vec<_> = final_html.split("<HR WIDTH=\"83%\">").collect();
    assert_eq!(segments.len(), 13);
    let mut cursor = LlogCursor::from_llog(&t0);
    for turn in 1..11 {
        let slice=format!("{}<hr><p AlIgN='RIGHT'><a href='Ps.cgi?Action=Pdat'> データ </a> / <a href='ps.cgi?action=slog'> 戻る </a></p>",segments[..turn+2].join("<hr>"));
        let state = parse(
            &slice,
            &LlogOptions {
                emit_next_turn_on_tail: true,
                ..Default::default()
            },
        );
        assert_eq!(usize::from(state.turns_seen), turn);
        assert!(state.outcome_banner.is_none());
        let mut form = decode_battle_turn(
            &fixture("10_battle_turn1"),
            TurnPhase::Input,
            Vocab::shared(),
        );
        form.now_token = turn.to_string();
        let sync = sync_llog(&cursor, &state, &form).unwrap();
        assert!(!sync.rebuilt);
        assert_eq!(sync.delta_lines, state.lines[cursor.emitted_lines.len()..]);
        assert!(final_state.lines.starts_with(&state.lines));
        cursor = sync.next_cursor;
    }
}

#[test]
fn exact_trainer_names_and_wrong_alignment_resolve_on_mirrored_teams() {
    let mirror = opening()
        .replace(
            "は<B>サンダ−</B>を繰り出した",
            "は<B>カビゴン</B>を繰り出した",
        )
        .replace("nc2smoke1", "A−1はの")
        .replace("nc2smoke2", "DRAW");
    let html=format!("{mirror}<hr><p align=right><img alt='A−1はのの'><b>カビゴン</b>はたいりょくをうばう！<br>
        <b>カビゴン</b>の HP 292→ 0<br><b>カビゴン</b>の HP 250→270</p>
        <p align=right><img alt='A−1はのの'><b>カビゴン</b>は倒れた。。</p><font color=black>DRAW　ＷＩＮ！</font>");
    let state = parse(&html, &Default::default());
    assert_eq!(state.players, ["A−1はの", "DRAW"]);
    assert_eq!(state.opening_leads, [Some(0), Some(0)]);
    assert_eq!(state.last_cur_hp[0][0], Some(0));
    assert_eq!(state.last_cur_hp[1][0], Some(270));
    assert!(!state.traps_seen.contains_key("trap1_hp_zero_survive"));
    assert_eq!(state.traps_seen["trap7_player_has_ha"], 1);
    assert_eq!(
        actions(&state),
        [
            "|-damage|p1a: Snorlax|0/292 fnt|[from] Leech Seed",
            "|-heal|p2a: Snorlax|270/?|[from] drain",
            "|faint|p1a: Snorlax"
        ]
    );
    assert_eq!(
        resolve_outcome(&html, "DRAW", Some("A−1はの")),
        MatchOutcome::Win
    );
}

#[test]
fn present_and_pain_split_use_different_arrow_and_side_rules() {
    let s = one_turn(
        "<p align=left><b>カビゴン</b>の<b>プレゼント</b>！<br><b>サンダ−</b>の HP 190→100</p>
        <p align=right><b>サンダ−</b>の<b>いたみわけ</b>！<br>おたがいの体力をわかちあった<br>
        <b>サンダ−</b>の HP 190→200<br><b>カビゴン</b>の HP 210→200</p>",
    );
    assert_eq!(s.traps_seen["trap3_present_reversed_heal"], 1);
    assert_eq!(
        actions(&s),
        [
            "|move|p1a: Snorlax|Present|p2a: Zapdos",
            "|-heal|p2a: Zapdos|190/?",
            "|move|p2a: Zapdos|Pain Split|p1a: Snorlax",
            "|-sethp|p2a: Zapdos|200/?|[from] move: Pain Split",
            "|-sethp|p1a: Snorlax|200/?|[from] move: Pain Split"
        ]
    );
}

#[test]
fn center_weather_newline_curse_and_cross_block_confusion_preserve_sources() {
    let s = one_turn(
        "<p align=right><b>サンダ−</b>はわけもわからず自分を攻撃した！</p>
        <p align=right><b>サンダ−</b>の HP 196→150</p>
        <p align=left><b>カビゴン</b>はのろわれている！\r\n<b>カビゴン</b>の HP 292→230</p>
        <p align=center>雨が降り続いている</p>",
    );
    assert_eq!(
        actions(&s),
        [
            "|-damage|p2a: Zapdos|150/196|[from] confusion",
            "|-damage|p1a: Snorlax|230/292|[from] Curse",
            "|-weather|RainDance|[upkeep]",
            "|upkeep"
        ]
    );
    assert_eq!(s.traps_seen["trap4_center_weather"], 1);
    assert_eq!(s.traps_seen["trap5_curse_nightmare_newline"], 1);
}

#[test]
fn sketch_misprint_disabled_beam_and_called_charge_emit_the_right_moves() {
    let s = one_turn(
        "<p align=left><b>カビゴン</b>の<b>メロメロ</b>！</p>
        <p align=left><b>カビゴン</b>は<b>はねる</b>をスケッチした！</p>",
    );
    assert_eq!(s.traps_seen["trap2_sketch_attract_misprint"], 1);
    assert!(actions(&s)
        .iter()
        .any(|l| l == "|move|p1a: Snorlax|Sketch|p2a: Zapdos"));
    assert!(!actions(&s).iter().any(|l| l.contains("Attract")));
    let s=one_turn("<p align=left><b>カビゴン</b>の<b>はかいこうせん</b>！<br>はかいこうせんは封じられている！</p>");
    assert_eq!(actions(&s), ["|cant|p1a: Snorlax|Disable"]);
    let s=one_turn("<p align=right><b>サンダ−</b>の<b>ゆびをふる</b>！<br><b>サンダ−</b>は空高く飛び上がった！</p>");
    assert_eq!(
        actions(&s),
        [
            "|move|p2a: Zapdos|Metronome|p2a: Zapdos",
            "|move|p2a: Zapdos|Fly|p1a: Snorlax|[from] move: Metronome|[still]",
            "|-prepare|p2a: Zapdos|Fly"
        ]
    );
}

#[test]
fn hyper_beam_recharge_depends_on_hit_and_precedes_the_next_move() {
    let beam = "<p align=left><b>カビゴン</b>の<b>はかいこうせん</b>！</p>";
    let hit=one_turn(&format!("{beam}<p align=right><b>サンダ−</b>の HP 196→123</p><p align=right><b>サンダ−</b>の<b>はねる</b>！</p>"));
    assert_eq!(
        actions(&hit),
        [
            "|move|p1a: Snorlax|Hyper Beam|p2a: Zapdos",
            "|-damage|p2a: Zapdos|123/196",
            "|-mustrecharge|p1a: Snorlax",
            "|move|p2a: Zapdos|Splash|p2a: Zapdos"
        ]
    );
    let miss = one_turn(&format!(
        "{beam}<p align=left>しかしカビゴンの攻撃ははずれた。</p>"
    ));
    assert_eq!(
        actions(&miss),
        [
            "|move|p1a: Snorlax|Hyper Beam|p2a: Zapdos",
            "|-miss|p1a: Snorlax|p2a: Zapdos"
        ]
    );
}

#[test]
fn switching_out_toxic_preserves_poison_and_destiny_bond_sets_victim_hp() {
    let s = one_turn(
        "<p align=left><b>カビゴン</b>は猛毒をあびた！</p>
        <p align=left><b>nc2smoke1</b>は<b>カビゴン</b>を戻して<b>ゲンガ−</b>を繰り出した！</p>
        <p align=left><b>nc2smoke1</b>は<b>ゲンガ−</b>を戻して<b>カビゴン</b>を繰り出した！</p>
        <p align=right><b>サンダ−</b>は<b>カビゴン</b>をみちづれにした！</p>",
    );
    assert!(actions(&s).windows(2).any(|w| w
        == [
            "|switch|p1a: Snorlax|Snorlax, L55, M|",
            "|-status|p1a: Snorlax|psn|[silent]"
        ]));
    assert!(actions(&s)
        .iter()
        .any(|l| l == "|-activate|p2a: Zapdos|move: Destiny Bond"));
    assert_eq!(s.last_cur_hp[0][0], Some(0));
}

#[test]
fn only_terminal_boom_rewrites_focus_band_survival_and_rebuilds_the_cursor() {
    let html = format!(
        "{}<hr><p align=left><b>カビゴン</b>の<b>だいばくはつ</b>！</p>
        <p align=right><b>サンダ−</b>の HP 196→0</p><p align=left><b>カビゴン</b>は倒れた。。</p>",
        opening()
    );
    let before = parse(&html, &Default::default());
    assert_eq!(before.last_cur_hp[1][2], Some(1));
    assert!(!before.fainted[1][2]);
    assert_eq!(before.traps_seen["trap1_hp_zero_survive"], 1);
    let after = parse(
        &format!(
            "{html}<font color=Goldenrod>nc2smoke2 WIN!</font><hr><p align=left>duplicate turn</p>"
        ),
        &Default::default(),
    );
    assert!(after.post_win_truncated);
    assert_eq!(after.turns_seen, 1);
    assert_eq!(after.last_cur_hp[1][2], Some(0));
    assert_eq!(after.traps_seen["trap1_final_boom_omitted_faint"], 1);
    assert!(after.fainted[1][2]);
    let form = decode_battle_turn(
        &fixture("10_battle_turn1"),
        TurnPhase::Input,
        Vocab::shared(),
    );
    let sync = sync_llog(&LlogCursor::from_llog(&before), &after, &form).unwrap();
    assert!(sync.rebuilt);
    assert_eq!(sync.delta_lines, after.lines);
}

#[test]
fn sync_distinguishes_new_evidence_stale_forms_shrink_and_rematches() {
    let html = opening();
    let form = decode_battle_turn(
        &fixture("07_battle_turn0"),
        TurnPhase::Input,
        Vocab::shared(),
    );
    let plain = parse(&html, &Default::default());
    let cursor = LlogCursor::from_llog(&plain);
    let noop = sync_llog(&cursor, &plain, &form).unwrap();
    assert!(!noop.rebuilt && noop.delta_lines.is_empty());
    let mut opts = LlogOptions::default();
    opts.known_max_hp[0].insert(0, 292);
    let known = parse(&html, &opts);
    let sync = sync_llog(&cursor, &known, &form).unwrap();
    assert!(sync.rebuilt);
    assert_eq!(sync.delta_lines, known.lines);
    assert!(known
        .lines
        .iter()
        .any(|l| l == "|switch|p1a: Snorlax|Snorlax, L55, M|292/292"));
    let forced = TurnForm {
        phase: TurnPhase::Batonn,
        ..form.clone()
    };
    assert!(matches!(
        sync_llog(&cursor, &plain, &forced),
        Err(SyncError::StaleForForm {
            min_required: 1,
            ..
        })
    ));
    let next = one_turn("<p align=left><b>カビゴン</b>の<b>はねる</b>！</p>");
    assert!(matches!(
        sync_llog(&LlogCursor::from_llog(&next), &plain, &form),
        Err(SyncError::Shrunk { .. })
    ));
    for other in [
        html.replace(
            "は<B>サンダ−</B>を繰り出した",
            "は<B>カビゴン</B>を繰り出した",
        ),
        html.replace("nc2smoke1", "Other"),
        html.replace("LV  55", "LV  54"),
    ] {
        assert!(matches!(
            sync_llog(&cursor, &parse(&other, &opts), &form),
            Err(SyncError::IdentityMismatch(_))
        ));
    }
}

#[test]
fn explicitly_announced_charge_emits_one_still_move_and_one_prepare() {
    let s=one_turn("<p align=right><b>サンダ−</b>の<b>そらをとぶ</b>！<br><b>サンダ−</b>は空高く飛び上がった！</p>");
    assert_eq!(
        actions(&s),
        [
            "|move|p2a: Zapdos|Fly|p1a: Snorlax|[still]",
            "|-prepare|p2a: Zapdos|Fly"
        ]
    );
}

#[test]
fn a_second_result_banner_counts_as_post_win_content() {
    let html = format!(
        "{}<font color=GoldenRod>nc2smoke1 WIN!</font><font color=black>DRAW!</font>",
        opening()
    );
    let s = parse(&html, &Default::default());
    assert_eq!(
        s.outcome_banner,
        Some(OutcomeBanner::Win {
            winner: "nc2smoke1".into()
        })
    );
    assert!(s.post_win_truncated);
}
