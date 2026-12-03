//! Boundary cases from the wire spec that are easy to miss in complete games.
mod common;
use castle_wire::*;
use common::*;

#[test]
fn an_explicit_unknown_action_disables_turn_form_recovery() {
    let s="<form><input name=ACTION value=CANCEL><input name=NOW value=1><select name=MOVE><option value=W1>はねる [5]</select></form>";
    assert_eq!(page(s), PageState::Unknown);
}

#[test]
fn now_and_move_belong_to_the_same_battle_form() {
    let s="<form><input name=ACTION value=INPUT><select name=MOVE><option value=W1>はねる [5]</select></form><form><input name=NOW value=4></form>";
    let PageState::BattleTurn(turn) = page(s) else {
        panic!("missing battle form")
    };
    assert!(
        !turn.has_now_input,
        "NOW={} comes from another form",
        turn.now_token
    );
}

#[test]
fn battle_form_cannot_borrow_another_forms_move_options() {
    let s="<form><input name=ACTION value=CHANGE><input name=NOW value=4></form><form><select name=MOVE><option value=C2>ミュウ [20/20]</select></form>";
    let p = page(s);
    let action = ActionCommit::SubmitTurn {
        option_value: "C2".into(),
    };
    assert!(matches!(
        commit_action(&p, &action, &context()),
        Err(CommitError::IllegalBattleOption(_))
    ));
}

#[test]
fn select_echoing_only_a_lead_rejects_an_added_bench_slot() {
    let p=page("<form><input type=hidden name=ACTION value=SELECT><input type=hidden name=SENTE value=1></form>");
    assert!(commit_action(
        &p,
        &ActionCommit::ConfirmPreview { picked: vec![0] },
        &context()
    )
    .is_ok());
    assert!(matches!(
        commit_action(
            &p,
            &ActionCommit::ConfirmPreview { picked: vec![0, 1] },
            &context()
        ),
        Err(CommitError::SelectConfirmationMismatch(_))
    ));
}

#[test]
fn poll_requires_a_waiting_or_select_done_state() {
    let states = [
        PageState::Unknown,
        PageState::ServerError {
            message: "invalid form".into(),
        },
    ];
    let rejected = states.map(|page| {
        matches!(
            commit_action(&page, &ActionCommit::Poll, &context()),
            Err(CommitError::IncompatibleState { .. })
        )
    });
    assert_eq!(rejected, [true, true], "Unknown and ServerError");
}

#[test]
fn reset_stale_title_requires_the_match_end_page() {
    let ctx = context();
    let p = decode_page(
        &HttpWire::redirect(302, "PS.html"),
        &ctx.room_url,
        Vocab::shared(),
    );
    assert!(matches!(
        commit_action(&p, &ActionCommit::ResetStaleTitle, &ctx),
        Err(CommitError::IncompatibleState { .. })
    ));
}

#[test]
fn fallback_outcomes_require_a_standalone_draw_token() {
    assert_eq!(
        resolve_outcome("<p>WITHDRAW!</p>", "A", Some("B")),
        MatchOutcome::Undecided
    );
}

#[test]
fn fallback_winner_prefix_must_match_the_whole_trainer_name() {
    assert_eq!(
        resolve_outcome("<p>JOAN WIN!</p>", "AN", Some("B")),
        MatchOutcome::Undecided
    );
}

#[test]
fn occupied_entry_preserves_spaces_in_the_advertised_trainer_name() {
    let s = fixture("03_entry_occupied").replace("nc2smoke1", "A&nbsp;B");
    let PageState::Entry(entry) = page(&s) else {
        panic!("missing entry")
    };
    assert_eq!(entry.p1_name.as_deref(), Some("A B"));
}

#[test]
fn pdat_preserves_a_signed_hp_reading_and_marks_it_fainted() {
    let s = fixture("08_pdat_live").replace("292／292", "－１／２９２");
    let p = decode_pdat(&s, Vocab::shared()).unwrap();
    let m = p
        .mons
        .iter()
        .find(|m| m.species_id.as_deref() == Some("snorlax"))
        .expect("§5.4 accepts i32 HP");
    assert_eq!((m.hp, m.max_hp, m.status.as_str()), (-1, 292, "fnt"));
}

#[test]
fn option_label_ends_before_next_tag_or_input_line() {
    let labels = ["\nfooter text", "<br>footer text"].map(|after| {
        let html = format!(
            "<input name=ACTION value=INPUT><select name=MOVE>\
             <option value=W1>はねる [5]{after}<option value=A>たたかう</select>"
        );
        let PageState::BattleTurn(turn) = page(&html) else {
            panic!("missing turn")
        };
        turn.options[0].label.clone()
    });
    assert_eq!(labels, ["はねる [5]", "はねる [5]"]);
}

#[test]
fn official_result_word_inside_banner_marks_page_finished() {
    assert!(matches!(
        page("<font color='black'>DRAW! (turn limit)</font>"),
        PageState::Finished {
            reason: FinishedReason::MatchEndPage,
            ..
        }
    ));
}
