use super::html::{
    parse_battle_turn_html, parse_pdat_html, ParsedBattleTurn, ParsedPdat, PreviewMonInfo,
};
use super::llog::{advance_llog_to_turn, parse_llog_html, LlogState};
use super::observe::{build_position_spec, resolve_legal_pbs_option, update_seen_foe, SeenFoeMon};
use crate::assets::load_dex;
use crate::teams::SmallRng;
use nc2000_bot::preview::MetaPool;
use nc2000_bot::{import::Request, position::PositionSpec};
use nc2000_bot::{ProtocolAgent, RmConfig};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::rules::Ruleset;
use serde_json::Value;

const PICK: [usize; 3] = [4, 1, 3];
const OWN: [&str; 6] = ["Ditto", "Snorlax", "Tauros", "Mew", "Pikachu", "Lapras"];
const FOE: [&str; 6] = ["Ditto", "Cloyster", "Umbreon", "Raichu", "Gengar", "Jynx"];

fn roster(names: [&str; 6]) -> Vec<PreviewMonInfo> {
    names
        .into_iter()
        .map(|name| PreviewMonInfo {
            species: name.into(),
            species_id: name.to_lowercase(),
            level: 50,
            gender: String::new(),
            item_flag: false,
        })
        .collect()
}

struct Board {
    side: usize,
    preview: [Vec<PreviewMonInfo>; 2],
    sets: Vec<PokemonSet>,
}

impl Board {
    fn new(side: usize, own: [&str; 6]) -> Self {
        let sets = own
            .iter()
            .map(|name| {
                serde_json::from_value(serde_json::json!({
                    "name": name, "species": name, "level": 50, "moves": ["Rest"]
                }))
                .unwrap()
            })
            .collect();
        let mut preview = [roster(own), roster(FOE)];
        preview.swap(0, side);
        Self {
            side,
            preview,
            sets,
        }
    }

    fn position(
        &self,
        bt: &ParsedBattleTurn,
        pd: Option<&ParsedPdat>,
        log: &LlogState,
        forced: bool,
        baton: bool,
    ) -> PositionSpec {
        let foe = 1 - self.side;
        let mut seen: Vec<_> = self.preview[foe]
            .iter()
            .map(SeenFoeMon::from_preview)
            .collect();
        update_seen_foe(&mut seen, log, foe, Some(bt), log.turn, forced);
        build_position_spec(
            self.side,
            log.turn,
            "castle-free",
            &self.sets,
            &self.preview,
            Some(&PICK),
            Some(bt),
            pd,
            Some(log),
            &seen,
            forced,
            baton,
        )
    }
}

#[test]
fn double_ko_keeps_both_slots_until_replacement_and_projects_the_two_legal_choices() {
    let dex = load_dex();
    for side in 0..2 {
        let b = Board::new(side, OWN);
        let (me, foe) = if side == 0 {
            ("left", "right")
        } else {
            ("right", "left")
        };
        let html = format!("<P ALIGN={me}>ミュウを繰り出した</P><P ALIGN={foe}>ゲンガーを繰り出した</P>
            <HR><P ALIGN={me}>ミュウの<B>だいばくはつ</B><BR>ゲンガーは倒れた<BR>ミュウは倒れた</P>");
        let log = parse_llog_html(&html, &b.preview);
        // No top table or PDAT. Castle numbers here differ from both roster and party order.
        let bt = parse_battle_turn_html(
            "<select name=MOVE><option value=C1>カビゴン [15/200]
            <option value=C2>ピカチュウ [1/130]<option value=C3>ミュウ [0/200]</select>",
        );
        let spec = b.position(&bt, None, &log, true, false);
        spec.check().unwrap();
        for (s, slot) in [(side, 3), (1 - side, 4)] {
            let team = &spec.sides[s];
            let m = &team.mons[slot];
            assert_eq!(team.active, Some(slot));
            assert_eq!(team.fainted_this_turn, Some(slot));
            assert!(m.active && m.fainted && m.appeared);
            assert_eq!((m.hp_num, m.status.as_str()), (0, "fnt"));
        }
        assert_eq!(spec.sides[side].party, [3, 4, 1]);
        let req = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
        assert!(req.force_switch && req.pokemon[0].active && req.pokemon[0].fainted);
        assert_eq!(req.legal_inputs(), ["switch 2", "switch 3"]);
        for (choice, value) in [("switch 2", "C2"), ("switch 3", "C1")] {
            let mapped = resolve_legal_pbs_option(
                Some(choice),
                None,
                &spec,
                &PICK,
                &bt.options,
                &b.sets,
                false,
                &mut SmallRng::new(1),
            );
            assert_eq!(
                (mapped.value.as_str(), mapped.matched_action.as_deref()),
                (value, Some(choice))
            );
        }

        let replacements = format!("{html}<P ALIGN={me}>ピカチュウを繰り出した</P><P ALIGN={foe}>ルージュラを繰り出した</P>");
        let mut next = parse_llog_html(&replacements, &b.preview);
        advance_llog_to_turn(&mut next, log.turn + 1);
        let spec = b.position(&ParsedBattleTurn::default(), None, &next, false, false);
        spec.check().unwrap();
        for (s, old, new) in [(side, 3, 4), (1 - side, 4, 5)] {
            let team = &spec.sides[s];
            assert_eq!(team.active, Some(new));
            assert!(team.mons[new].active && !team.mons[new].fainted);
            assert!(!team.mons[old].active && team.mons[old].fainted);
            assert_eq!(
                (team.fainted_last_turn, team.fainted_this_turn),
                (Some(old), None)
            );
        }
    }
}

#[test]
fn pursuit_ko_cancels_baton_pass_and_releases_source_traps_before_replacement() {
    let b = Board::new(0, OWN);
    for (move_name, trap) in [
        ("くろいまなざし", "trapped"),
        ("しめつける", "partiallytrapped"),
    ] {
        let html = format!("<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
            <HR><P ALIGN=left>ミュウの<B>{move_name}</B></P><HR><P ALIGN=left>ミュウの<B>バトンタッチ</B></P>");
        let before = parse_llog_html(&html, &b.preview);
        assert_eq!(before.sides[1].mons[4].volatiles[trap].source, Some([0, 3]));
        let bt = ParsedBattleTurn::default();
        let spec = b.position(&bt, None, &before, true, true);
        spec.check().unwrap();
        assert!(before.sides[0].pending_bp && spec.sides[0].pending_bp);
        assert!(spec.sides[0].mons[3].active && !spec.sides[0].mons[3].fainted);

        let ko = format!("{html}<P ALIGN=right>ゲンガーの<B>おいうち</B><BR>ミュウはたおれた</P>");
        let after = parse_llog_html(&ko, &b.preview);
        assert_eq!(after.sides[0].fainted_this_turn, Some(3));
        assert!(!after.sides[0].pending_bp);
        assert!(!after.sides[1].mons[4].volatiles.contains_key(trap));
        let spec = b.position(&bt, None, &after, true, false);
        spec.check().unwrap();
        assert!(!spec.sides[0].pending_bp);
    }
}

#[test]
fn healthy_foe_top_table_overrides_stale_faint_status() {
    let b = Board::new(0, OWN);
    let log = parse_llog_html(
        "<P ALIGN=right>ゲンガーを繰り出した</P><HR>
        <P ALIGN=left>ゲンガーは倒れた</P>",
        &b.preview,
    );
    assert!(log.sides[1].mons[4].fainted);
    let bt = parse_battle_turn_html(
        "<TR><TD>ミュウ L50</TD><TD>ゲンガー L50</TD></TR>
        <TR><TD>HP 0/200</TD><TD>HP 42/140</TD></TR><TR><TD></TD><TD></TD></TR>",
    );
    let spec = b.position(&bt, None, &log, true, false);
    spec.check().unwrap();
    let foe = &spec.sides[1].mons[4];
    assert!(foe.active && !foe.fainted);
    assert_eq!((foe.hp_num, foe.hp_den), (42, 140));
    assert_eq!(
        foe.status, "",
        "healthy top-table status must clear the stale fnt"
    );
}

#[test]
fn picked_duplicate_does_not_publish_a_second_faint_on_unpicked_slot() {
    let mut names = OWN;
    names[0] = "Mew";
    let b = Board::new(0, names);
    let bt = parse_battle_turn_html(
        "<TR><TD>ミュウ L50</TD><TD>ゲンガー L50</TD></TR>
        <TR><TD>HP 0/200</TD><TD>HP 90/140</TD></TR>",
    );
    let pd = parse_pdat_html(
        "<tr><td>50</td><td>ミュウ</td><td>0/200</td>
        <td></td><td></td><td></td><td></td><td></td><td></td></tr>",
    );
    assert_eq!(pd.mons.len(), 1);
    let log = parse_llog_html("", &b.preview);
    let spec = b.position(&bt, Some(&pd), &log, true, false);
    spec.check().unwrap();
    let team = &spec.sides[0];
    assert_eq!(team.active, Some(3));
    assert!(team.mons[3].active && team.mons[3].fainted);
    assert!(
        !team.mons[0].appeared && !team.mons[0].fainted,
        "slot 0 was never picked"
    );
}

#[test]
fn missing_top_table_keeps_log_only_duplicate_ko_inside_the_picked_party() {
    let mut names = OWN;
    names[0] = "Mew";
    let b = Board::new(0, names);
    let log = parse_llog_html(
        "<P ALIGN=left>ミュウを繰り出した</P><HR>
        <P ALIGN=right>ミュウは倒れた</P>",
        &b.preview,
    );
    let spec = b.position(&ParsedBattleTurn::default(), None, &log, true, false);
    spec.check().unwrap();
    let dex = load_dex();
    let req = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
    assert_eq!(
        req.legal_inputs(),
        ["switch 2", "switch 3"],
        "only slots 4 and 1 can replace the fainted Mew in picked slot 3"
    );
    assert_eq!(spec.sides[0].active, Some(3));
}

#[test]
fn change_with_zero_hp_records_the_ko_even_when_companion_log_is_missing() {
    let b = Board::new(1, OWN);
    let bt = parse_battle_turn_html(
        "<TR><TD>ゲンガー L50</TD><TD>ミュウ L50</TD></TR>
        <TR><TD>HP 42/140</TD><TD>HP 0/200</TD></TR>",
    );
    let empty_log = parse_llog_html("", &b.preview);
    let spec = b.position(&bt, None, &empty_log, true, false);
    spec.check().unwrap();
    let team = &spec.sides[1];
    assert!(team.mons[3].active && team.mons[3].fainted);
    // run_switch uses this marker to skip AfterSwitchInSelf on the replacement.
    assert_eq!(team.fainted_this_turn, Some(3));
    assert_eq!(spec.sides[0].fainted_this_turn, None);
}

#[test]
fn excess_foe_appearances_preserve_late_active_and_ko() {
    let b = Board::new(0, OWN);
    let log = parse_llog_html(
        "<P ALIGN=right>パルシェンを繰り出した</P>
        <P ALIGN=right>ブラッキーを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
        <P ALIGN=left>ゲンガーは倒れた</P><P ALIGN=right>ルージュラを繰り出した</P>",
        &b.preview,
    );
    assert_eq!(log.sides[1].mons.iter().filter(|m| m.appeared).count(), 4);
    let spec = b.position(&ParsedBattleTurn::default(), None, &log, false, false);
    spec.check().unwrap();
    let mons = &spec.sides[1].mons;
    assert!(mons[4].appeared && mons[4].fainted);
    assert!(mons[5].appeared && mons[5].active);
    assert_eq!(mons.iter().filter(|m| m.appeared).count(), 3);
    assert!(mons
        .iter()
        .filter(|m| !m.appeared)
        .all(|m| m.appear_count == 0));
}

#[test]
fn invalid_or_dead_switch_choice_defers_to_living_policy_target() {
    let b = Board::new(0, OWN);
    let log = parse_llog_html("<P ALIGN=left>ミュウを繰り出した</P>", &b.preview);
    let bt = parse_battle_turn_html(
        "<select name=MOVE><option value=C3>ミュウ [0/200]
        <option value=C2>カビゴン [15/200]<option value=C1>ピカチュウ [0/130]</select>",
    );
    let spec = b.position(&bt, None, &log, true, false);
    let policy = serde_json::json!({"actions": [{"input": "switch 3"}]});
    for choice in ["switch 0", "switch 1", "switch 2", "switch 4"] {
        let mapped = resolve_legal_pbs_option(
            Some(choice),
            Some(&policy),
            &spec,
            &PICK,
            &bt.options,
            &b.sets,
            false,
            &mut SmallRng::new(1),
        );
        assert_eq!(mapped.value, "C2");
        assert_eq!(mapped.matched_action.as_deref(), Some("switch 3"));
    }
}

fn check_protocol_switch(
    side: usize,
    history: &str,
    options: &str,
    expected: &[(&str, &str)],
    foe_also_switches: bool,
) {
    let board = Board::new(side, OWN);
    let log = parse_llog_html(history, &board.preview);
    let bt = parse_battle_turn_html(&format!("<select name=MOVE>{options}</select>"));
    let spec = board.position(&bt, None, &log, true, false);
    let dex = load_dex();
    // Exercise the custom-opponent belief used when no team matches the pool.
    let pool = MetaPool { teams: vec![] };
    let mut agent = ProtocolAgent::new_with_ruleset(
        &dex,
        side,
        pool,
        RmConfig::default(),
        17,
        Ruleset::castle_free(),
    );
    agent.set_own_team(board.sets.clone());
    agent.set_position(&dex, &spec).unwrap();
    let done = agent.step_adaptive_battle(&dex, 4).unwrap();
    let best = agent.best(&dex).expect("replacement choice");
    let policy: Value = serde_json::from_str(&agent.root_policy(&dex)).unwrap();
    let belief: Value = serde_json::from_str(&agent.belief_info()).unwrap();

    assert_eq!(belief["candidates"], serde_json::json!([]));
    assert_eq!(belief["count"], 0);
    assert_eq!(belief["fallback"], true);
    assert_eq!(policy["iterations"], done);
    if expected.len() == 1 {
        assert_eq!(policy["forced"], expected[0].0);
        assert_eq!(done, 0, "forced choice should bypass search");
    } else {
        assert!(policy["forced"].is_null());
        assert!((1..=4).contains(&done));
    }

    let rows = policy["actions"].as_array().unwrap();
    let mut inputs: Vec<_> = rows
        .iter()
        .map(|row| row["input"].as_str().unwrap())
        .collect();
    inputs.sort_unstable();
    assert_eq!(
        inputs,
        expected.iter().map(|&(input, _)| input).collect::<Vec<_>>()
    );
    assert_eq!(
        rows.iter()
            .map(|row| row["visits"].as_u64().unwrap())
            .sum::<u64>(),
        u64::from(done)
    );

    let mut battle = agent.resynthesize(&dex, 17).unwrap();
    let foe_inputs: Vec<_> = battle
        .legal_choices(&dex, 1 - side)
        .iter()
        .map(|a| a.to_input(&dex))
        .collect();
    if foe_also_switches {
        assert_eq!(foe_inputs, ["switch 2", "switch 3"]);
    } else {
        assert!(
            foe_inputs.is_empty(),
            "opponent should wait: {foe_inputs:?}"
        );
    }

    // Exercise both the direct submission and the real policy-only recovery path.
    for (choice, action, prefix) in [
        (Some(best.as_str()), best.as_str(), "direct:"),
        (None, rows[0]["input"].as_str().unwrap(), "policy-fallback:"),
    ] {
        let value = expected
            .iter()
            .find(|&&(input, _)| input == action)
            .expect("legal action")
            .1;
        let mapped = resolve_legal_pbs_option(
            choice,
            Some(&policy),
            &spec,
            &PICK,
            &bt.options,
            &board.sets,
            false,
            &mut SmallRng::new(1),
        );
        assert_eq!(mapped.matched_action.as_deref(), Some(action));
        assert_eq!(mapped.value, value);
        assert!(mapped.mapping_path.starts_with(prefix));
    }
}

const TWO_SWITCHES: &str = "<option value=C1>カビゴン [15/266]
    <option value=C2>ピカチュウ [1/141]<option value=C3>ミュウ [0/200]";
const TWO_MAPPINGS: &[(&str, &str)] = &[("switch 2", "C2"), ("switch 3", "C1")];

#[test]
fn protocol_searches_two_replacements_for_one_ko() {
    check_protocol_switch(
        0,
        "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
         <HR><P ALIGN=right>ミュウは倒れた</P>",
        TWO_SWITCHES,
        TWO_MAPPINGS,
        false,
    );
}

#[test]
fn protocol_bypasses_search_for_last_survivor() {
    check_protocol_switch(
        1,
        "<P ALIGN=right>ピカチュウを繰り出した</P><P ALIGN=left>ゲンガーを繰り出した</P>
         <HR><P ALIGN=left>ピカチュウは倒れた</P><P ALIGN=right>ミュウを繰り出した</P>
         <HR><P ALIGN=left>ミュウは倒れた</P>",
        "<option value=C2>ピカチュウ [0/130]<option value=C3>ミュウ [0/200]<option value=C1>カビゴン [15/200]",
        &[("switch 3", "C1")],
        false,
    );
}

#[test]
fn protocol_searches_simultaneous_replacements_after_explosion() {
    check_protocol_switch(
        1,
        "<P ALIGN=right>ミュウを繰り出した</P><P ALIGN=left>ゲンガーを繰り出した</P>
         <HR><P ALIGN=right>ミュウの<B>だいばくはつ</B><BR>ゲンガーは倒れた<BR>ミュウは倒れた</P>",
        TWO_SWITCHES,
        TWO_MAPPINGS,
        true,
    );
}

#[test]
fn change_without_pdat_preserves_exact_hp_on_both_replacement_candidates() {
    let board = Board::new(0, OWN);
    let log = parse_llog_html(
        "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
         <HR><P ALIGN=right>ミュウは倒れた</P>",
        &board.preview,
    );
    let bt = parse_battle_turn_html(&format!("<select name=MOVE>{TWO_SWITCHES}</select>"));
    let spec = board.position(&bt, None, &log, true, false);
    let dex = load_dex();
    let req = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
    // Castle lists Snorlax first, while the protocol party lists Pikachu first on the bench.
    assert_eq!(
        bt.options.iter().map(|o| o.hp).collect::<Vec<_>>(),
        [Some(15), Some(1), Some(0)]
    );
    let bench: Vec<_> = req
        .pokemon
        .iter()
        .filter(|m| !m.active)
        .map(|m| (dex.species.key(m.species), m.hp))
        .collect();
    assert_eq!(bench, [("pikachu", 1), ("snorlax", 15)]);
}

#[test]
fn baton_pass_from_picked_duplicate_keeps_trap_source_in_the_picked_party() {
    let mut own = OWN;
    own[0] = "Umbreon";
    own[3] = "Umbreon";
    let board = Board::new(0, own);
    let log = parse_llog_html(
        "<P ALIGN=left>ブラッキーを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
         <HR><P ALIGN=left>ブラッキーの<B>くろいまなざし</B></P>
         <HR><P ALIGN=left>ブラッキーの<B>バトンタッチ</B></P>",
        &board.preview,
    );
    let spec = board.position(&ParsedBattleTurn::default(), None, &log, true, true);
    spec.check().unwrap();
    assert_eq!(spec.sides[0].active, Some(3));
    let trap = spec.sides[1].mons[4]
        .volatiles
        .iter()
        .find(|v| v.key == "trapped")
        .unwrap();
    assert_eq!(
        trap.source,
        Some([0, 3]),
        "only the picked Umbreon can be the source of Mean Look"
    );
}

#[test]
fn damaging_move_with_optional_self_boost_faints_the_mirror_target() {
    for side in 0..2 {
        let mut board = Board::new(side, OWN);
        board.preview[1 - side] = roster(OWN);
        let align = ["left", "right"][side];
        let history = format!(
            "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ミュウを繰り出した</P>
             <HR><P ALIGN={align}>ミュウの<B>げんしのちから</B>！<BR>ミュウは倒れた！</P>"
        );
        let log = parse_llog_html(&history, &board.preview);
        assert_eq!(log.sides[side].last_move.as_deref(), Some("ancientpower"));
        assert_eq!(
            (
                log.sides[side].fainted_this_turn,
                log.sides[1 - side].fainted_this_turn
            ),
            (None, Some(3)),
            "attacker side {side}"
        );
        assert!(!log.sides[side].mons[3].fainted);
    }
}

#[test]
fn recharge_with_pdat_allows_only_auto_until_the_recharge_turn_is_spent() {
    let mut board = Board::new(0, OWN);
    board.sets[3].moves = vec!["Hyper Beam".into(), "Rest".into()];
    let history = "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ブラッキーを繰り出した</P>
        <HR><P ALIGN=left>ミュウの<B>はかいこうせん</B></P><HR>";
    let pd = parse_pdat_html(
        "<tr><td>50</td><td>ミュウ</td><td>150/200</td><td></td>
        <td>はかいこうせん (7)</td><td>ねむる (12)</td><td></td><td></td><td></td></tr>",
    );
    assert_eq!(pd.mons[0].moves.len(), 2);
    let dex = load_dex();
    let log = parse_llog_html(history, &board.preview);
    let bt = parse_battle_turn_html("<select name=MOVE><option value=A>自動</select>");
    let spec = board.position(&bt, Some(&pd), &log, false, false);
    let request = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
    assert_eq!(request.legal_inputs(), ["move recharge"]);

    let next = format!("{history}<P ALIGN=left>ミュウは反動で動けない</P><HR>");
    let log = parse_llog_html(&next, &board.preview);
    let bt = parse_battle_turn_html("<select name=MOVE><option value=W2>ねむる [9]<option value=C1>ピカチュウ [130/130]<option value=C2>カビゴン [200/200]</select>");
    let spec = board.position(&bt, Some(&pd), &log, false, false);
    assert!(!spec.sides[0].mons[3].must_recharge);
    let req = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
    assert_eq!(req.legal_inputs(), ["move rest", "switch 2", "switch 3"]);
    assert_eq!(
        req.active_moves.iter().find(|m| m.id == "rest").unwrap().pp,
        Some(9)
    );
}

#[test]
fn auto_struggle_with_one_disabled_move_and_remaining_pp() {
    let mut board = Board::new(0, OWN);
    board.sets[3].moves = vec!["Psychic".into()];
    let log = parse_llog_html(
        "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
         <HR><P ALIGN=left>ミュウの<B>サイコキネシス</B></P>
         <P ALIGN=right>ゲンガーの<B>かなしばり</B></P><HR>",
        &board.preview,
    );
    assert_eq!(
        log.sides[0].mons[3].volatiles["disable"]
            .move_key
            .as_deref(),
        Some("psychic")
    );
    let bt = parse_battle_turn_html(
        "<select name=MOVE><option value=A>わるあがき
        <option value=C1>ピカチュウ [130/130]<option value=C2>カビゴン [200/200]</select>",
    );
    let pd = parse_pdat_html(
        "<tr><td>50</td><td>ミュウ</td><td>200/200</td><td></td>
        <td>サイコキネシス (9)</td><td></td><td></td><td></td><td></td></tr>",
    );
    let spec = board.position(&bt, Some(&pd), &log, false, false);
    let dex = load_dex();
    let req = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
    assert_eq!(
        req.legal_inputs(),
        ["move struggle", "switch 2", "switch 3"]
    );
}

#[test]
fn transformed_move_resolves_to_current_castle_slot_after_reordering() {
    let mut board = Board::new(0, OWN);
    board.sets[3].moves = vec!["Transform".into(), "Rest".into()];
    let log = parse_llog_html(
        "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
         <HR><P ALIGN=left>ミュウの<B>へんしん</B>！<BR>ミュウはゲンガーに変身した！</P><HR>",
        &board.preview,
    );
    let bt = parse_battle_turn_html(
        "<select name=MOVE><option value=W1>ねむる [5]
        <option value=W2>シャドーボール [5]</select>",
    );
    let spec = board.position(&bt, None, &log, false, false);
    let dex = load_dex();
    let req = Request::parse(&dex, &spec.request_json(&dex).unwrap()).unwrap();
    assert!(req.legal_inputs().contains(&"move rest".to_owned()));
    let mapped = resolve_legal_pbs_option(
        Some("move rest"),
        None,
        &spec,
        &PICK,
        &bt.options,
        &board.sets,
        false,
        &mut SmallRng::new(1),
    );
    assert_eq!(mapped.value, "W1", "W2 submits Shadow Ball");
}

#[test]
fn whirlwind_tracks_incoming_foe_even_when_outgoing_name_matches_own_bench() {
    let mut own = OWN;
    own[1] = "Cloyster";
    let board = Board::new(0, own);
    let log = parse_llog_html(
        "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>パルシェンを繰り出した</P>
         <HR><P ALIGN=left>ミュウの<B>ふきとばし</B>！<BR>パルシェンは吹き飛ばされた！
         <BR>ゲンガーが飛び出した！</P>",
        &board.preview,
    );
    assert_eq!(log.sides[0].active_slot, Some(3));
    assert_eq!(log.sides[0].mons[3].last_move.as_deref(), Some("whirlwind"));
    assert!(!log.sides[0].mons[1].appeared);
    assert_eq!(log.sides[1].active_slot, Some(4));
}

#[test]
fn leech_seed_application_and_residual_are_distinct_upkeep_boundaries() {
    let board = Board::new(0, OWN);
    let applied = "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>
        <HR><P ALIGN=left>ミュウの<B>やどりぎのタネ</B>！<BR>ゲンガーにタネをうえつけた！</P>";
    let log = parse_llog_html(applied, &board.preview);
    assert_eq!(log.sides[0].last_move.as_deref(), Some("leechseed"));
    assert!(!log.upkeep_this_turn);
    let residual = format!("{applied}<P ALIGN=right>ゲンガーはやどりぎに体力を吸い取られた！</P>");
    assert!(parse_llog_html(&residual, &board.preview).upkeep_this_turn);
}

#[test]
fn dropped_post_response_rechecks_room_and_retries_unchanged_input_once() {
    use clap::Parser;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback fixture");
    let room = format!("http://{}/PS.cgi", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let mut room_gets = 0;
        let mut actions = Vec::new();
        for socket in listener.incoming() {
            let mut socket = socket.unwrap();
            let mut reader = BufReader::new(&socket);
            let mut request = String::new();
            reader.read_line(&mut request).unwrap();
            let mut length = 0;
            for line in reader.by_ref().lines() {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                if let Some(n) = line.strip_prefix("Content-Length: ") {
                    length = n.parse().unwrap();
                }
            }
            if request.starts_with("POST /PS.cgi ") {
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                actions.push(String::from_utf8(body).unwrap());
                // Orderly EOF after consuming the whole POST, before any response bytes.
                continue;
            }
            let html = if request.starts_with("GET /PS.cgi ") {
                room_gets += 1;
                if room_gets == 4 {
                    "PS.CGI?ACTION=END"
                } else {
                    "<input name=ACTION value=INPUT><input name=NOW value=3><select name=MOVE><option value=W1>Rest [8]</select>"
                }
            } else {
                "" // PDAT and LLOG are optional for this resumed match.
            };
            write!(
                socket,
                "HTTP/1.0 200 OK\r\nContent-Length: {}\r\n\r\n{html}",
                html.len()
            )
            .unwrap();
            if room_gets == 4 {
                break;
            }
        }
        actions
    });
    let cli = crate::Cli::try_parse_from([
        "nc2000-bot",
        "castle",
        "--room",
        room.as_str(),
        "--poll-ms",
        "250",
        "--random",
        "--no-human-delay",
        "--quiet",
        "--seed",
        "1",
    ])
    .unwrap();
    let crate::Command::Castle(args) = cli.command else {
        unreachable!()
    };
    super::run(args).unwrap();
    let actions = server.join().unwrap();
    assert_eq!(
        actions.len(),
        2,
        "expected initial POST and exactly one retry: {actions:?}"
    );
    assert_eq!(actions[0], actions[1]);
    assert!(actions[0].contains("ACTION=INPUT") && actions[0].contains("MOVE=W1"));
}

#[test]
fn healthy_foe_top_table_clears_stale_rest_after_waking() {
    let b = Board::new(0, OWN);
    let log = parse_llog_html(
        "<P ALIGN=right>ゲンガーを繰り出した</P><HR><P ALIGN=right>ゲンガーの<B>ねむる</B></P>",
        &b.preview,
    );
    assert!(log.sides[1].mons[4].rest);
    let bt = parse_battle_turn_html(
        "<TR><TD>ミュウ L50</TD><TD>ゲンガー L50</TD></TR>
         <TR><TD>HP 100/200</TD><TD>HP 140/140</TD></TR><TR><TD>通常</TD><TD>通常</TD></TR>",
    );
    let spec = b.position(&bt, None, &log, false, false);
    let foe = &spec.sides[1].mons[4];
    assert_eq!((foe.status.as_str(), foe.rest, foe.slept), ("", false, 0));
}

#[test]
fn missing_llog_after_switch_preserves_previously_observed_foe_move_uses() {
    let b = Board::new(0, OWN);
    let earlier = parse_llog_html(
        "<P ALIGN=right>ゲンガーを繰り出した</P><HR><P ALIGN=right>ゲンガーの<B>ねむる</B></P>",
        &b.preview,
    );
    let mut seen: Vec<_> = b.preview[1].iter().map(SeenFoeMon::from_preview).collect();
    update_seen_foe(&mut seen, &earlier, 1, None, 1, false);
    assert_eq!(seen[4].uses["rest"], 1);

    // The polling loop parses an empty LLOG when its companion fetch fails.
    let missing = parse_llog_html("", &b.preview);
    let bt = parse_battle_turn_html(
        "<TR><TD>ミュウ L50</TD><TD>ルージュラ L50</TD></TR>
         <TR><TD>HP 100/200</TD><TD>HP 100/150</TD></TR><TR><TD>通常</TD><TD>通常</TD></TR>",
    );
    update_seen_foe(&mut seen, &missing, 1, Some(&bt), 2, false);
    let spec = build_position_spec(
        0, 2, "castle-free", &b.sets, &b.preview, Some(&PICK), Some(&bt),
        None, Some(&missing), &seen, false, false,
    );
    let gengar = &spec.sides[1].mons[4];
    assert!(!gengar.active && gengar.appeared);
    assert!(gengar.revealed_moves.iter().any(|m| m == "rest"));
    assert_eq!(gengar.uses.iter().find(|u| u.move_key == "rest").map(|u| u.n), Some(1));
}

#[test]
fn stale_field_state_on_exit_preserves_only_persistent_observations() {
    let b = Board::new(0, OWN);
    let mut log = parse_llog_html(
        "<P ALIGN=left>ミュウを繰り出した</P><P ALIGN=right>ゲンガーを繰り出した</P>",
        &b.preview,
    );
    for (side, slot) in [(0, 3), (1, 4)] {
        let mon = &mut log.sides[side].mons[slot];
        mon.boosts[0] = 2;
        mon.last_move = Some("rest".into());
        mon.uses.insert("rest".into(), 2);
    }
    for (own_top, foe_top, hp, status, expected) in [
        ("ピカチュウ", "ルージュラ", 100, "tox", "psn"),
        ("ピカチュウ", "ルージュラ", 100, "slp", "slp"),
        ("ミュウ", "ゲンガー", 0, "slp", "fnt"),
    ] {
        for (side, slot) in [(0, 3), (1, 4)] {
            let mon = &mut log.sides[side].mons[slot];
            mon.status = status.into();
            mon.rest = status == "slp";
            mon.slept = i32::from(mon.rest);
            mon.tox_counter = (status == "tox").then_some(3);
        }
        let bt = parse_battle_turn_html(&format!(
            "<TR><TD>{own_top} L50</TD><TD>{foe_top} L50</TD></TR>
             <TR><TD>HP {hp}/200</TD><TD>HP {hp}/200</TD></TR><TR><TD></TD><TD></TD></TR>"
        ));
        let spec = b.position(&bt, None, &log, hp == 0, false);
        spec.check().unwrap();
        for (side, slot) in [(0, 3), (1, 4)] {
            let mon = &spec.sides[side].mons[slot];
            assert_eq!((mon.active, mon.fainted), (hp == 0, hp == 0));
            assert_eq!(mon.status, expected);
            assert_eq!((mon.rest, mon.slept), (expected == "slp", i32::from(expected == "slp")));
            assert_eq!(mon.tox_counter, None);
            assert_eq!(mon.boosts, [0; 7]);
            assert_eq!(mon.last_move, None);
            assert_eq!(mon.uses.iter().find(|u| u.move_key == "rest").map(|u| u.n), Some(2));
        }
    }
}
