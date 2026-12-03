use castle_wire::{
    decode_battle_turn, decode_llog, decode_preview, preview_protocol_lines, resolve_outcome,
    LlogOptions, MatchOutcome, OptionStatus, TurnForm, TurnPhase, Vocab,
};
use nc2000_bot::import::ProtocolTracker;
use nc2000_bot::preview::MetaPool;
use nc2000_bot_cli::assets::load_dex;
use nc2000_bot_cli::castle::bridge::build_battle_request;
use nc2000_bot_cli::castle::session::{CastleSession, SessionConfig};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::rules::Ruleset;
use serde_json::{json, Value};

const HEADER: &str = "<table><tr><td>Alice</td><td rowspan=2>vs</td><td>Bob</td></tr>
    <tr><td valign=middle><tt>ミュウ LV50</tt><tt>ハピナス LV50</tt><tt>カビゴン LV50</tt>
    <tt>ゲンガー LV50</tt><tt>サンダー LV50</tt><tt>スターミー LV50</tt></td>
    <td valign=middle><tt>サンダー LV50</tt><tt>スターミー LV50</tt><tt>ゲンガー LV50</tt>
    <tt>ミュウ LV50</tt><tt>ハピナス LV50</tt><tt>カビゴン LV50</tt></td></tr></table>";
const LEADS: &str = "<hr><p align=left>Aliceはミュウを繰り出した！</p>
    <p align=right>Bobはサンダーを繰り出した！</p>";
const REST: &str = "<p align=left><b>ミュウ</b>の<b>ねむる</b>！</p>";

fn own_sets() -> Vec<PokemonSet> {
    ["Mew", "Blissey", "Snorlax", "Gengar", "Zapdos", "Starmie"]
        .iter()
        .map(|name| {
            serde_json::from_value(json!({
                "species": name, "name": name, "level": 50, "moves": ["Rest", "Psychic"]
            }))
            .unwrap()
        })
        .collect()
}

fn session() -> CastleSession {
    CastleSession::new(
        "Alice".into(),
        own_sets(),
        SessionConfig {
            ruleset: Ruleset::castle_free(),
            search_c: 1.0,
            adaptive_battle: false,
            battle_iters: 1,
            preview_iters: 1,
            random_driver: false,
            probe_driver: false,
            seed_pinned: true,
            base_seed: 3,
            belief_prior: None,
            pick_prior: None,
        },
        MetaPool { teams: vec![] },
        1,
    )
}

fn form(now: u16, options: &str, phase: TurnPhase) -> TurnForm {
    decode_battle_turn(
        &format!("<input name=NOW value='{now}'><select name=MOVE>{options}</select>"),
        phase,
        Vocab::shared(),
    )
}

#[test]
fn repeated_poll_does_not_duplicate_actions() {
    let dex = load_dex();
    let mut session = session();
    let log = format!("{HEADER}{LEADS}<hr>{REST}");
    let bt = form(1, "<option value=A>たたかう</option>", TurnPhase::Input);
    let first = session
        .decide_turn(&dex, &bt, None, Some(&log))
        .unwrap();
    assert_eq!(first.fallback, None);
    assert!(first.protocol_delta.iter().any(|s| s.contains("|Rest|")));
    let second = session
        .decide_turn(&dex, &bt, None, Some(&log))
        .unwrap();
    assert_eq!(second.fallback, None);
    assert!(second.protocol_delta.is_empty());
    assert!(!second.protocol_rebuilt);
}

#[test]
fn advanced_input_form_cannot_search_a_previous_turns_log() {
    let dex = load_dex();
    let mut session = session();
    let log = format!("{HEADER}{LEADS}");
    let first = form(0, "<option value=A>たたかう</option>", TurnPhase::Input);
    assert_eq!(
        session
            .decide_turn(&dex, &first, None, Some(&log))
            .unwrap()
            .fallback,
        None
    );
    let later = form(
        1,
        "<option value=W1>ねむる [16]</option><option value=C3>カビゴン [266/266]</option>",
        TurnPhase::Input,
    );
    let stale = session
        .decide_turn(&dex, &later, None, Some(&log))
        .unwrap();
    assert_eq!(
        stale.iterations, 0,
        "searched turn 1 after the form advanced to turn 2"
    );
    assert!(stale.agent_choice.is_none() && stale.fallback.is_some());
}

#[test]
fn equal_rosters_do_not_let_another_trainers_log_replace_history() {
    let dex = load_dex();
    let mut session = session();
    let log = format!("{HEADER}{LEADS}");
    let bt = form(0, "<option value=A>たたかう</option>", TurnPhase::Input);
    assert_eq!(
        session
            .decide_turn(&dex, &bt, None, Some(&log))
            .unwrap()
            .fallback,
        None
    );
    let foreign = format!("{}<hr>{REST}", log.replace("Bob", "Carol"));
    let later = form(1, "<option value=A>たたかう</option>", TurnPhase::Input);
    let decision = session
        .decide_turn(&dex, &later, None, Some(&foreign))
        .unwrap();
    assert!(
        decision.protocol_delta.is_empty(),
        "accepted events from Alice vs Carol: {:?}",
        decision.protocol_delta
    );
    assert!(decision.fallback.is_some());
}

#[test]
fn reconnect_revises_guessed_bench_when_switch_form_reveals_the_party() {
    let dex = load_dex();
    let mut session = session();
    // With a trapped lead and unavailable PDAT, only the active Mew is known.
    let first = form(
        2,
        "<option value=W1>ねむる [16]</option><option value=W2>サイコキネシス [16]</option>",
        TurnPhase::Input,
    );
    let log = format!("{HEADER}{LEADS}<hr><p align=right>Bobはサンダーを戻してゲンガーを繰り出した！</p>
        <hr><p align=right><b>ゲンガー</b>の<b>くろいまなざし</b>！<br>ミュウはもうにげられない！</p>");
    session
        .decide_turn(&dex, &first, None, Some(&log))
        .unwrap();
    // The forced replacement form identifies both real bench Pokémon by species.
    let forced = form(
        2,
        "<option value=C2>サンダー [197/197]</option><option value=C3>スターミー [166/166]</option>",
        TurnPhase::Change,
    );
    let ko = format!("{log}<hr><p align=left>ミュウは倒れた。。</p>");
    let decision = session
        .decide_turn(&dex, &forced, None, Some(&ko))
        .unwrap();
    let request: Value = serde_json::from_str(
        decision
            .request_json
            .as_deref()
            .expect("replacement request"),
    )
    .unwrap();
    let mut bench: Vec<_> = request["side"]["pokemon"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["active"] == false)
        .map(|p| p["ident"].as_str().unwrap())
        .collect();
    bench.sort_unstable();
    assert_eq!(bench, ["p1: Starmie", "p1: Zapdos"]);
}

#[test]
fn input_form_status_dot_preserves_a_known_bench_poison() {
    let dex = load_dex();
    let probe: Value = serde_json::from_str(include_str!(
        "../../engine/tests/fixtures/castle/probe12b_healbell_psn_23.manifest.json"
    ))
    .unwrap();
    let sets: Vec<PokemonSet> = probe["p1_party"]
        .as_array()
        .unwrap()
        .iter()
        .take(3)
        .map(|mon| {
            serde_json::from_value(json!({
                "name": mon["species"], "species": mon["species"],
                "level": mon["level"], "moves": mon["moves"]
            }))
            .unwrap()
        })
        .collect();
    let preview = decode_preview(
        &HEADER.replace("ハピナス LV50", "ハピナス LV5"),
        Vocab::shared(),
    )
    .unwrap();
    let mut tracker = ProtocolTracker::new_with_ruleset(0, Ruleset::castle_free());
    for line in preview_protocol_lines(&preview) {
        tracker.push_line(&dex, &line);
    }
    for line in [
        "|switch|p1a: Mew|Mew, L50|206/206",
        "|-status|p1a: Mew|psn",
        "|-damage|p1a: Mew|120/206 psn",
        "|switch|p1a: Blissey|Blissey, L5|40/40",
    ] {
        tracker.push_line(&dex, line);
    }
    // Probe 12B, player 1, step 7. The subsequent CHANGE form spells out どく.
    let step = probe["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["player"] == 1 && s["step"] == 7)
        .unwrap();
    let options = step["opts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| {
            format!(
                "<option value='{}'>{}</option>",
                pair[0].as_str().unwrap(),
                pair[1].as_str().unwrap()
            )
        })
        .collect::<String>();
    let (request, _) = build_battle_request(
        &dex,
        0,
        &sets,
        &preview.p1_mons,
        &[0, 1, 2],
        &form(7, &options, TurnPhase::Input),
        None,
        None,
        &tracker,
    )
    .unwrap();
    let request: Value = serde_json::from_str(&request).unwrap();
    let mew = request["side"]["pokemon"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["ident"] == "p1: Mew")
        .unwrap();
    assert_eq!(mew["condition"], "120/206 psn");
}

#[test]
fn self_targeted_rest_names_its_user_in_protocol() {
    let log = format!("{HEADER}{LEADS}<hr>{REST}");
    let replay = decode_llog(&log, None, &LlogOptions::default(), Vocab::shared()).unwrap();
    let target = replay
        .lines
        .iter()
        .find(|s| s.starts_with("|move|"))
        .unwrap();
    assert_eq!(target, "|move|p1a: Mew|Rest|p1a: Mew");
}

#[test]
fn commented_out_log_fragment_cannot_cause_a_faint() {
    let log = format!("{HEADER}{LEADS}<hr>{REST}<!-- <p align=right>サンダーは倒れた。。</p> -->");
    let replay = decode_llog(&log, None, &LlogOptions::default(), Vocab::shared()).unwrap();
    assert!(
        !replay.fainted[1][0],
        "consumed a faint from an HTML comment"
    );
}

#[test]
fn trainer_named_draw_can_win() {
    assert_eq!(
        resolve_outcome(
            "<font color=GoldenRod>DRAW ＷＩＮ！</font>",
            "DRAW",
            Some("Bob")
        ),
        MatchOutcome::Win
    );
}

#[test]
fn preview_trainer_and_win_banner_agree_on_winner_with_a_minus_sign() {
    let header = HEADER.replace("Alice", "A−1");
    let preview = decode_preview(&header, Vocab::shared()).unwrap();
    let result = resolve_outcome(
        "<font color=GoldenRod>A−1 WIN!</font>",
        &preview.p1_name,
        Some(&preview.p2_name),
    );
    assert_eq!(result, MatchOutcome::Win);
}

#[test]
fn fullwidth_switch_and_move_options_keep_pp_hp_and_status() {
    let page = form(
        1,
        "<option value=W1>ねむる ［１６］</option><option value=C2>カビゴン ［２３／２６６］どく</option>",
        TurnPhase::Input,
    );
    let (mv, bench) = (&page.options[0], &page.options[1]);
    assert_eq!((mv.move_id.as_deref(), mv.pp), (Some("rest"), Some(16)));
    assert_eq!(
        (
            bench.species_id.as_deref(),
            bench.hp,
            bench.max_hp,
            bench.status.clone()
        ),
        (
            Some("snorlax"),
            Some(23),
            Some(266),
            OptionStatus::Explicit("psn".to_string())
        )
    );
}

#[test]
fn preview_identifies_player_two_with_a_minus_sign_on_mirrored_teams() {
    use nc2000_bot_cli::castle::session::detect_my_side;
    let roster =
        "<td valign=middle><tt>ミュウ LV50</tt><tt>ハピナス LV50</tt><tt>カビゴン LV50</tt>
        <tt>ゲンガー LV50</tt><tt>サンダー LV50</tt><tt>スターミー LV50</tt></td>";
    let preview = decode_preview(
        &format!(
            "<table><tr><td>Alice</td><td rowspan=2>vs</td><td>A−1</td></tr>
         <tr>{roster}{roster}</tr></table>"
        ),
        Vocab::shared(),
    )
    .unwrap();
    assert_eq!(detect_my_side(&preview, "A−1", &own_sets()), 1);
}

#[test]
fn transformed_sketch_move_row_preserves_its_one_pp_maximum() {
    use nc2000_engine::state::Battle;
    let dex = load_dex();
    let mut own = own_sets();
    own[0].moves = vec!["Transform".into()];
    let foe: PokemonSet = serde_json::from_value(json!({
        "species": "Smeargle", "name": "Smeargle", "level": 50, "moves": ["Sketch"]
    }))
    .unwrap();
    let mut live =
        Battle::from_fixture_with_ruleset(&dex, "1,2,3,4", &own, &[foe], Ruleset::castle_free())
            .unwrap();
    live.choose(&dex, 0, "team 1,2,3").unwrap();
    live.choose(&dex, 1, "team 1").unwrap();
    live.choose(&dex, 0, "move transform").unwrap();
    live.choose(&dex, 1, "move sketch").unwrap();
    let mew = live.poke(live.active_id(0).unwrap());
    assert!(mew.transformed);
    let slot = &mew.move_slots[0];
    assert_eq!(
        (dex.moves.key(slot.id), slot.pp, slot.maxpp),
        ("sketch", 1, 1)
    );

    let preview = decode_preview(
        &HEADER.replace("サンダー LV50", "ドーブル LV50"),
        Vocab::shared(),
    )
    .unwrap();
    let mut tracker = ProtocolTracker::new_with_ruleset(0, Ruleset::castle_free());
    for line in preview_protocol_lines(&preview) {
        tracker.push_line(&dex, &line);
    }
    for line in [
        "|switch|p1a: Mew|Mew, L50|206/206",
        "|switch|p2a: Smeargle|Smeargle, L50|",
        "|-transform|p1a: Mew|p2a: Smeargle",
    ] {
        tracker.push_line(&dex, line);
    }
    let (request, _) = build_battle_request(
        &dex,
        0,
        &own,
        &preview.p1_mons,
        &[0, 1, 2],
        &form(1, "<option value=W1>スケッチ [1]</option>", TurnPhase::Input),
        None,
        None,
        &tracker,
    )
    .unwrap();
    let request: Value = serde_json::from_str(&request).unwrap();
    let row = &request["active"][0]["moves"][0];
    assert_eq!(row["id"], "sketch");
    assert_eq!(row["pp"], slot.pp);
    assert_eq!(row["maxpp"], slot.maxpp);
}

#[test]
fn castle_log_navigation_does_not_create_a_phantom_turn() {
    let baseline = format!("{HEADER}{LEADS}<hr>{REST}<hr>");
    let expected = decode_llog(&baseline, None, &LlogOptions::default(), Vocab::shared()).unwrap();
    for footer in [
        r#"<p align=right><a href="ps.cgi?action=pdat">データ</a>／<a href="ps.cgi?action=slog">戻る</a></p>"#,
        r#"<p align="right"><a href="ps.cgi?action=pdat">データ</a> / <a href="ps.cgi?action=slog">戻る</a></p>"#,
        "<p align=right>\n<a href='ps.cgi?action=pdat'>データ</a>\n／\n<a href='ps.cgi?action=slog'>戻る</a>\n</p>",
        r#"<p align=right><a class="nav" href="ps.cgi?action=pdat">データ</a> / <a class="nav" href="ps.cgi?action=slog">戻る</a></p>"#,
    ] {
        let actual = decode_llog(
            &format!("{baseline}{footer}"),
            None,
            &LlogOptions::default(),
            Vocab::shared(),
        )
        .unwrap();
        assert_eq!(actual.turns_seen, expected.turns_seen, "footer: {footer}");
        assert_eq!(actual.lines, expected.lines, "footer: {footer}");
        assert_eq!(actual.unknown_lines, expected.unknown_lines, "footer: {footer}");
    }
}

#[test]
fn reconnect_cannot_pin_a_different_match_with_the_same_roster() {
    let dex = load_dex();
    let mut session = session();
    let bt = form(0, "<option value=A>たたかう</option>", TurnPhase::Input);
    let current = format!("{HEADER}{LEADS}");
    let other = current.replace("Alice", "Carol").replace("Bob", "Dan");

    let foreign = session.decide_turn(&dex, &bt, None, Some(&other)).unwrap();
    let recovered = session
        .decide_turn(&dex, &bt, None, Some(&current))
        .unwrap();
    assert_eq!(
        (session.foe_name.as_deref(), recovered.fallback.as_deref()),
        (Some("Bob"), None),
        "accepted {} protocol lines from Carol vs Dan",
        foreign.protocol_delta.len()
    );
    assert!(foreign.protocol_delta.is_empty());
}

#[test]
fn finished_rematch_log_does_not_displace_the_current_opening() {
    let dex = load_dex();
    let mut session = session();
    let opening = format!("{HEADER}{LEADS}");
    let turn_one = format!("{opening}<hr>{REST}");
    let previous_game = format!(
        "{turn_one}<hr><p align=right>Bobはサンダーを戻してゲンガーを繰り出した！</p>
        <font color=GoldenRod>Alice WIN!</font>"
    );

    // Same trainers, rosters and leads. The companion returns the previous
    // game's final log on turn zero, then the current game's log on turn one.
    let options = "<option value=W2>サイコキネシス [16]</option>";
    let old = session
        .decide_turn(
            &dex,
            &form(0, options, TurnPhase::Input),
            None,
            Some(&previous_game),
        )
        .unwrap();
    let current = session
        .decide_turn(
            &dex,
            &form(1, options, TurnPhase::Input),
            None,
            Some(&turn_one),
        )
        .unwrap();
    assert_eq!(
        current.fallback,
        None,
        "accepted {} lines from the cached result",
        old.protocol_delta.len()
    );
    assert!(old.protocol_delta.is_empty());
}

#[test]
fn reconnect_applies_visible_max_hp_on_the_first_poll() {
    let dex = load_dex();
    let mut session = session();
    let bt = decode_battle_turn(
        "<table><tr><td>ミュウ L50</td><td>サンダー L50</td></tr>
         <tr><td>ＨＰ 206/206</td><td>ＨＰ 196/196</td></tr></table>
         <input name=NOW value=''><select name=MOVE><option value=A>たたかう</select>",
        TurnPhase::Input,
        Vocab::shared(),
    );
    let log = format!("{HEADER}{LEADS}");
    let first = session.decide_turn(&dex, &bt, None, Some(&log)).unwrap();
    let repeat = session.decide_turn(&dex, &bt, None, Some(&log)).unwrap();
    let opening_hp: Vec<_> = first
        .protocol_delta
        .iter()
        .filter(|line| line.starts_with("|switch|"))
        .map(|line| line.rsplit('|').next().unwrap())
        .collect();
    assert_eq!(
        opening_hp,
        ["206/206", "196/196"],
        "unchanged poll rebuilt={}",
        repeat.protocol_rebuilt
    );
    assert!(repeat.protocol_delta.is_empty() && !repeat.protocol_rebuilt);
}
