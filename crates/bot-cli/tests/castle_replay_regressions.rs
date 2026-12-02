use nc2000_bot::import::ProtocolTracker;
use nc2000_bot::preview::MetaPool;
use nc2000_bot_cli::assets::load_dex;
use nc2000_bot_cli::castle::page::{
    parse_battle_turn_html, parse_team_preview_html, resolve_bot_outcome,
};
use nc2000_bot_cli::castle::session::{CastleSession, SessionConfig};
use nc2000_bot_cli::castle::transpile::{
    build_battle_request, preview_protocol_lines, transpile_llog, TranspileOptions, TurnPhase,
};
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
            seed_pinned: true,
            base_seed: 3,
            belief_prior: None,
            pick_prior: None,
        },
        MetaPool { teams: vec![] },
        1,
    )
}

fn form(now: u16, options: &str) -> nc2000_bot_cli::castle::page::ParsedBattleTurn {
    parse_battle_turn_html(&format!(
        "<input name=NOW value='{now}'><select name=MOVE>{options}</select>"
    ))
}

#[test]
fn repeated_poll_does_not_duplicate_actions() {
    let dex = load_dex();
    let mut session = session();
    let log = format!("{HEADER}{LEADS}<hr>{REST}");
    let bt = form(1, "<option value=A>たたかう</option>");
    let first = session
        .decide_turn(&dex, &bt, None, Some(&log), TurnPhase::Input)
        .unwrap();
    assert_eq!(first.fallback, None);
    assert!(first.protocol_delta.iter().any(|s| s.contains("|Rest|")));
    let second = session
        .decide_turn(&dex, &bt, None, Some(&log), TurnPhase::Input)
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
    let first = form(0, "<option value=A>たたかう</option>");
    assert_eq!(
        session
            .decide_turn(&dex, &first, None, Some(&log), TurnPhase::Input)
            .unwrap()
            .fallback,
        None
    );
    let later = form(
        1,
        "<option value=W1>ねむる [16]</option><option value=C3>カビゴン [266/266]</option>",
    );
    let stale = session
        .decide_turn(&dex, &later, None, Some(&log), TurnPhase::Input)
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
    let bt = form(0, "<option value=A>たたかう</option>");
    assert_eq!(
        session
            .decide_turn(&dex, &bt, None, Some(&log), TurnPhase::Input)
            .unwrap()
            .fallback,
        None
    );
    let foreign = format!("{}<hr>{REST}", log.replace("Bob", "Carol"));
    let later = form(1, "<option value=A>たたかう</option>");
    let decision = session
        .decide_turn(&dex, &later, None, Some(&foreign), TurnPhase::Input)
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
    );
    let log = format!("{HEADER}{LEADS}<hr><p align=right>Bobはサンダーを戻してゲンガーを繰り出した！</p>
        <hr><p align=right><b>ゲンガー</b>の<b>くろいまなざし</b>！<br>ミュウはもうにげられない！</p>");
    session
        .decide_turn(&dex, &first, None, Some(&log), TurnPhase::Input)
        .unwrap();
    // The forced replacement form identifies both real bench Pokémon by species.
    let forced = form(2, "<option value=C2>サンダー [197/197]</option><option value=C3>スターミー [166/166]</option>");
    let ko = format!("{log}<hr><p align=left>ミュウは倒れた。。</p>");
    let decision = session
        .decide_turn(&dex, &forced, None, Some(&ko), TurnPhase::Change)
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
    let preview =
        parse_team_preview_html(&HEADER.replace("ハピナス LV50", "ハピナス LV5")).unwrap();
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
        &form(7, &options),
        None,
        None,
        &tracker,
        TurnPhase::Input,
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
    let replay = transpile_llog(&log, None, &TranspileOptions::default()).unwrap();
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
    let replay = transpile_llog(&log, None, &TranspileOptions::default()).unwrap();
    assert!(
        !replay.fainted[1][0],
        "consumed a faint from an HTML comment"
    );
}

#[test]
fn trainer_named_draw_can_win() {
    assert_eq!(
        resolve_bot_outcome(
            "<font color=GoldenRod>DRAW ＷＩＮ！</font>",
            "DRAW",
            Some("Bob")
        ),
        "WIN"
    );
}
