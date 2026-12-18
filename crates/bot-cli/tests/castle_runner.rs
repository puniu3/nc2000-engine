//! Exercise the production polling loop against a finite CGI transcript using the
//! injected `CastleTransport` boundary. Tests that check match records use a temporary directory.
mod support;
#[path = "castle_runner/rematch_history.rs"]
mod rematch_history;

use castle_wire::HttpWire;
use nc2000_bot_cli::castle::{
    run_with_transport, run_with_transport_match_hooks, transport::CastleTransport, CastleArgs,
};
use nc2000_bot_cli::stats::{collect_recent_human_stats, RecentMatchStats};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fs;
use support::TempDir;

const ROOM: &str = "http://castle.invalid/PBS/_/K/PS.cgi";
const PDINPUT: &str = "http://castle.invalid/_/PDINPUT.cgi";
const PDAT: &str = "http://castle.invalid/PBS/_/K/PS.cgi?ACTION=PDAT";
const LLOG: &str = "http://castle.invalid/PBS/_/K/PS.cgi?ACTION=LLOG";
const PREVIEW_CHECK: &str = include_str!("fixtures/castle_live_v1/05_preview_check.html");
const TURN_ZERO: &str = include_str!("fixtures/castle_live_v1/07_battle_turn0.html");
const PARTY: &str = include_str!("fixtures/castle_live_v1/08_pdat_live.html");
const OPENING: &str = include_str!("fixtures/castle_live_v1/09_llog_turn0_live.html");
const FINAL_LOG: &str = include_str!("fixtures/castle_live_v1/14_llog_final_win.html");
const ENTRY_FORM: &str = "<input name=ACTION value=ENTORY>";
const OCCUPIED: &str =
    "<font>Bobさんがエントリーしています。</font><input name=ACTION value=ENTORY>";

struct Exchange {
    method: &'static str,
    url: &'static str,
    required_fields: &'static [(&'static str, &'static str)],
    reply: HttpWire,
    shutdown_on_reply: bool,
    echo_check_select: bool,
    optional: bool,
}

fn exchange(method: &'static str, url: &'static str, reply: HttpWire) -> Exchange {
    Exchange {
        method,
        url,
        required_fields: &[],
        reply,
        shutdown_on_reply: false,
        echo_check_select: false,
        optional: false,
    }
}

fn echo_select_confirmation(template: &str, fields: &[(&str, &str)]) -> String {
    let sente = fields
        .iter()
        .find(|(k, _)| *k == "SENTE")
        .map(|(_, v)| *v)
        .unwrap_or("3");
    let mut bench: Vec<&str> = fields
        .iter()
        .filter(|(k, v)| k.starts_with('P') && *v == "1")
        .map(|(k, _)| *k)
        .collect();
    bench.sort();
    let hidden = std::iter::once(format!(
        r#"<INPUT TYPE="hidden" NAME="ACTION" VALUE="SELECT"><input Type="hidden" Name="SENTE" Value="{sente}">"#
    ))
    .chain(
        bench
            .into_iter()
            .map(|p| format!(r#"<input Type="hidden" Name="{p}" Value="1">"#)),
    )
    .collect::<Vec<_>>()
    .join("\n");
    let start = template
        .find(r#"<INPUT TYPE="hidden" NAME="ACTION" VALUE="SELECT">"#)
        .expect("select fixture start");
    let end = template[start..]
        .find(r#"<input Type="submit""#)
        .expect("select fixture submit")
        + start;
    format!("{}{}\n{}", &template[..start], hidden, &template[end..])
}

fn html(body: &str) -> HttpWire {
    HttpWire {
        status_code: 200,
        location: String::new(),
        set_cookies: Vec::new(),
        html: body.into(),
        had_encoding_errors: false,
    }
}

fn redirect(location: &str) -> HttpWire {
    HttpWire {
        status_code: 302,
        location: location.into(),
        set_cookies: Vec::new(),
        html: String::new(),
        had_encoding_errors: false,
    }
}

thread_local! {
    static SCRIPT: RefCell<VecDeque<Exchange>> = RefCell::default();
    static STOP: Cell<bool> = const { Cell::new(false) };
}

pub struct ScriptedClient;

impl ScriptedClient {
    fn request(
        &self,
        method: &str,
        url: &str,
        fields: &[(&str, &str)],
    ) -> Result<HttpWire, String> {
        SCRIPT.with(|script| {
            let step = script
                .borrow_mut()
                .pop_front()
                .unwrap_or_else(|| panic!("unexpected {method} {url}"));
            assert_eq!(
                (method, url),
                (step.method, step.url),
                "wrong next CGI request"
            );
            for field in step.required_fields {
                assert!(
                    fields.contains(field),
                    "missing form field {field:?}; got {:?}",
                    fields.iter().map(|(k, _)| k).collect::<Vec<_>>()
                );
            }
            if step.shutdown_on_reply {
                STOP.set(true);
            }
            let mut reply = step.reply;
            if step.echo_check_select {
                reply.html = echo_select_confirmation(&reply.html, fields);
            }
            Ok(reply)
        })
    }
}

impl CastleTransport for ScriptedClient {
    fn set_cookie(&mut self, _: &str, _: &str, _: &str) -> Result<(), String> {
        Ok(())
    }

    fn get(&mut self, url: &str) -> Result<HttpWire, String> {
        self.request("GET", url, &[])
    }

    fn post_raw(&mut self, url: &str, body: &str, _: u32) -> Result<HttpWire, String> {
        let form = url::form_urlencoded::parse(body.as_bytes()).collect::<Vec<_>>();
        let fields = form
            .iter()
            .map(|(k, v)| (k.as_ref(), v.as_ref()))
            .collect::<Vec<_>>();
        self.request("POST", url, &fields)
    }
}

fn play(steps: Vec<Exchange>) -> Result<(), String> {
    play_using(steps, |args| {
        let mut client = ScriptedClient;
        run_with_transport(args, &mut client, || false, |_, _, _| {})
    })
}

fn play_with_hooks(
    steps: Vec<Exchange>,
    initially_stopped: bool,
    on_entry: impl FnMut(&str, Option<&str>, &str),
) -> Result<(), String> {
    STOP.set(initially_stopped);
    play_using(steps, |args| {
        let mut client = ScriptedClient;
        run_with_transport(args, &mut client, || STOP.get(), on_entry)
    })
}

fn play_using(
    steps: Vec<Exchange>,
    run: impl FnOnce(CastleArgs) -> Result<(), String>,
) -> Result<(), String> {
    SCRIPT.with(|script| *script.borrow_mut() = steps.into());
    let args = CastleArgs {
        room: ROOM.to_string(),
        mode: "host".to_string(),
        poll_ms: 500,
        seed: Some(1),
        quiet: true,
        no_human_delay: true,
        ..Default::default()
    };
    let result = run(args);
    SCRIPT.with(|script| {
        let script = script.borrow();
        assert!(
            script.iter().all(|step| step.optional),
            "runner stopped early with {result:?}, next expected request: {:?}",
            script.front().map(|e| (e.method, e.url, e.required_fields))
        )
    });
    result
}

fn reach_registration() -> Vec<Exchange> {
    vec![
        exchange("GET", ROOM, html(ENTRY_FORM)),
        Exchange {
            required_fields: &[("ACTION", "ENTORY"), ("TEAM", "0")],
            ..exchange("POST", ROOM, redirect("/_/PDINPUT.cgi?sim=K%2Btest"))
        },
    ]
}

fn withdrawal() -> Exchange {
    Exchange {
        required_fields: &[("ACTION", "TAIJOU")],
        ..exchange("POST", ROOM, html("ok"))
    }
}

#[test]
fn cancelled_castle_launch_performs_no_room_request() {
    play_with_hooks(vec![], true, |_, _, _| panic!("unexpected entry")).unwrap();
}

#[test]
fn waiting_host_withdraws_once_when_entry_callback_requests_shutdown() {
    let mut steps = reach_registration();
    steps.push(exchange("POST", PDINPUT, html("ok")));
    steps.push(exchange("GET", ROOM, html("エントリー完了しました")));
    steps.push(withdrawal());
    let mut entries = Vec::new();
    play_with_hooks(steps, false, |status, reason, url| {
        entries.push((status.to_owned(), reason.map(str::to_owned), url.to_owned()));
        STOP.set(true);
    })
    .unwrap();
    assert_eq!(entries, [("success".to_owned(), None, ROOM.to_owned())]);
}

#[test]
fn match_hook_does_not_fire_for_a_host_that_withdraws_before_an_opponent_joins() {
    let steps = vec![
        exchange("GET", ROOM, html("エントリー完了しました")),
        withdrawal(),
    ];
    STOP.set(false);
    let mut entries = Vec::new();
    play_using(steps, |args| {
        let outcome = run_with_transport_match_hooks(
            args,
            &mut ScriptedClient,
            || STOP.get(),
            |status, _, _| {
                entries.push(status.to_owned());
                STOP.set(true);
            },
            || panic!("Castle signaled match start while waiting for an opponent"),
        )?;
        assert_eq!(outcome.as_deref(), Some("ABORTED"));
        Ok(())
    })
    .unwrap();
    assert_eq!(entries, ["success"]);
}

#[test]
fn cancelled_registration_withdraws_when_server_has_confirmed_entry() {
    let mut steps = reach_registration();
    steps.push(exchange("POST", PDINPUT, html("ok")));
    steps.push(Exchange {
        shutdown_on_reply: true,
        ..exchange("GET", ROOM, html("エントリー完了しました"))
    });
    steps.push(withdrawal());
    play_with_hooks(steps, false, |_, _, _| {}).unwrap();
}

#[test]
fn host_stops_at_an_occupied_entry_form_without_posting() {
    play(vec![exchange("GET", ROOM, html(OCCUPIED))]).unwrap();
}

#[test]
fn registration_selects_the_prepared_pd0_cookie_slot() {
    let mut steps = reach_registration();
    // Castle's saved-party form selects the first cookie (PD0) via CBAN=1.
    steps.push(Exchange {
        required_fields: &[("sim", "K+test"), ("ACTION", "RE"), ("CBAN", "1")],
        ..exchange("POST", PDINPUT, html("ok"))
    });
    steps.push(exchange("GET", ROOM, html(OCCUPIED)));
    play(steps).unwrap();
}

#[test]
fn registration_follows_the_return_location() {
    let mut steps = reach_registration();
    steps.push(exchange(
        "POST",
        PDINPUT,
        redirect("/PBS/_/K/PS.cgi?ACTION=TITLE"),
    ));
    steps.push(exchange(
        "GET",
        "http://castle.invalid/PBS/_/K/PS.cgi?ACTION=TITLE",
        html(OCCUPIED),
    ));
    play(steps).unwrap();
}

#[test]
fn stale_result_at_startup_opens_title_before_counting_a_game() {
    play(vec![
        exchange("GET", ROOM, html("<font color=GoldenRod>WIN!</font>")),
        exchange(
            "GET",
            "http://castle.invalid/PBS/_/K/PS.cgi?ACTION=TITLE",
            html(OCCUPIED),
        ),
    ])
    .unwrap();
}

#[test]
fn redirect_back_to_the_unconsumed_select_form_allows_resubmission() {
    let select = "<input name=ACTION value=SELECT>";
    play(vec![
        exchange("GET", ROOM, html(select)),
        exchange("POST", ROOM, redirect("PS.cgi")),
        exchange("GET", ROOM, html(select)),
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html(ENTRY_FORM))
        },
    ])
    .unwrap();
}

#[test]
fn select_submits_lead_and_roster_checkbox_fields() {
    let select = "<input name=ACTION value=SELECT>";
    play(vec![
        exchange("GET", ROOM, html(select)),
        Exchange {
            required_fields: &[("ACTION", "SELECT"), ("SENTE", "1"), ("P2", "1"), ("P3", "1")],
            ..exchange("POST", ROOM, html(ENTRY_FORM))
        },
    ]).unwrap();
}

#[test]
fn a_second_redirect_is_relative_to_the_page_just_fetched() {
    play(vec![
        exchange("GET", ROOM, redirect("/registration/start.cgi")),
        exchange(
            "GET",
            "http://castle.invalid/registration/start.cgi",
            redirect("confirm.cgi"),
        ),
        exchange(
            "GET",
            "http://castle.invalid/registration/confirm.cgi",
            html(OCCUPIED),
        ),
    ])
    .unwrap();
}

#[test]
fn empty_select_reply_then_the_same_confirmation_form_retries_the_post() {
    let select = "<input name=ACTION value=SELECT>";
    play(vec![
        exchange("GET", ROOM, html(select)),
        exchange("POST", ROOM, html("")),
        exchange("GET", ROOM, html(select)),
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html(ENTRY_FORM))
        },
    ])
    .unwrap();
}

#[test]
fn shutdown_during_the_llog_fetch_stops_the_pending_battle_submission() {
    let steps = vec![
        exchange("GET", ROOM, html(TURN_ZERO)),
        exchange("GET", PDAT, html(PARTY)),
        Exchange {
            shutdown_on_reply: true,
            ..exchange("GET", LLOG, html(OPENING))
        },
    ];
    STOP.set(false);
    play_using(steps, |mut args| {
        args.random = true;
        run_with_transport(args, &mut ScriptedClient, || STOP.get(), |_, _, _| {})
    })
    .unwrap();
}

#[test]
fn a_result_after_waiting_for_the_other_player_belongs_to_the_resumed_game() {
    let log_dir = TempDir::new();
    let steps = vec![
        exchange(
            "GET",
            ROOM,
            html(include_str!(
                "fixtures/castle_live_v1/04_wait_opponent_pdinput.html"
            )),
        ),
        exchange(
            "GET",
            ROOM,
            html(include_str!(
                "fixtures/castle_live_v1/15_game_over_win.html"
            )),
        ),
        exchange("GET", LLOG, html(FINAL_LOG)),
    ];
    play_using(steps, |mut args| {
        args.name = "nc2smoke1".into();
        args.log_dir = Some(log_dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();
    let summary = fs::read_to_string(log_dir.path().join("castle/matches.jsonl")).unwrap();
    let summary: Value = serde_json::from_str(&summary).unwrap();
    assert_eq!(summary["outcome"], "WIN");
}

fn resumed_decision(
    turn: &str,
    post_fields: &'static [(&'static str, &'static str)],
    pdat: &str,
    log: &str,
) -> Value {
    let log_dir = TempDir::new();
    let team_path = log_dir.path().join("team.txt");
    fs::write(
        &team_path,
        "Snorlax @ Leftovers\nLevel: 55\n- Double-Edge\n- Curse\n- Rest\n- Sleep Talk\n\n\
        Cloyster\nLevel: 50\n- Rest\n\n\
        Zapdos @ Mint Berry\nLevel: 50\n- Thunderbolt\n- Hidden Power Ice\n- Whirlwind\n- Rest\n\n\
        Starmie\nLevel: 50\n- Rest\n\n\
        Steelix @ Polkadot Bow\nLevel: 50\n- Earthquake\n- Toxic\n- Roar\n- Explosion\n\n\
        Gengar\nLevel: 50\n- Rest\n",
    )
    .unwrap();
    let steps = vec![
        exchange(
            "GET",
            ROOM,
            html(include_str!(
                "fixtures/castle_live_v1/06_preview_select.html"
            )),
        ),
        Exchange {
            required_fields: &[
                ("ACTION", "SELECT"),
                ("SENTE", "3"),
                ("P1", "1"),
                ("P5", "1"),
            ],
            ..exchange("POST", ROOM, html(turn))
        },
        exchange("GET", PDAT, html(pdat)),
        exchange("GET", LLOG, html(log)),
        Exchange {
            required_fields: post_fields,
            ..exchange("POST", ROOM, redirect("ps.html"))
        },
        exchange("GET", LLOG, html(FINAL_LOG)),
    ];
    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.iters = Some(1);
        args.log_dir = Some(log_dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();
    let path = fs::read_dir(log_dir.path().join("castle/decisions"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn battle_request(decision: &Value) -> Value {
    serde_json::from_str(decision["request"].as_str().expect("battle request")).unwrap()
}

#[test]
fn captured_turn_zero_searches_for_player_two_with_the_registered_lead() {
    let decision = resumed_decision(
        TURN_ZERO,
        &[("ACTION", "INPUT"), ("NOW", "")],
        PARTY,
        OPENING,
    );
    let request = battle_request(&decision);
    assert_eq!(request["side"]["id"], "p2");
    assert_eq!(request["side"]["pokemon"][0]["ident"], "p2: Zapdos");
    assert_eq!(request["side"]["pokemon"][0]["condition"], "196/196");
    assert_eq!(decision["fallback"], Value::Null);
    assert!(matches!(
        decision["submitted"].as_str(),
        Some("W1" | "W2" | "W3" | "W4" | "C2" | "C3")
    ));
}

#[test]
fn stale_party_page_cannot_revive_the_fainted_active_in_a_replacement_request() {
    let change = include_str!("fixtures/castle_live_v1/11_forced_switch_multi.html");
    // Stop the real log at the moment this CHANGE form was displayed.
    let at_faint = FINAL_LOG
        .split_once("<P ALIGN=\"right\"><B>nc2smoke2</B>は<B>カビゴン</B>を繰り出した！")
        .unwrap()
        .0;
    let decision = resumed_decision(
        change,
        &[("ACTION", "CHANGE"), ("NOW", "3")],
        PARTY,
        at_faint,
    );
    if decision["request"].is_null() {
        // Declining to search contradictory evidence is also safe.
        assert!(decision["fallback"].is_string());
        assert!(matches!(decision["submitted"].as_str(), Some("C2" | "C3")));
        return;
    }
    let request = battle_request(&decision);
    let active = &request["side"]["pokemon"][0];
    assert_eq!(active["ident"], "p2: Zapdos");
    assert_eq!(active["condition"], "0 fnt");
}

#[test]
fn resuming_at_select_keeps_the_confirmed_party_when_no_bench_is_visible() {
    let opening = OPENING.split_once("<p Align=\"right\"><a Href=").unwrap().0;
    let log = format!("{opening}<hr><p align=left>nc2smoke1はカビゴンを戻してゲンガーを繰り出した！</p>
        <hr><p align=left><b>ゲンガー</b>の<b>くろいまなざし</b>！<br>サンダーはもうにげられない！</p>");
    let trapped = "<input name=ACTION value=INPUT><input name=NOW value=2>
        <select name=MOVE><option value=W1>１０まんボルト [22]<option value=W2>めざめるパワー [24]
        <option value=W3>ふきとばし [32]<option value=W4>ねむる [16]</select>";
    let request = battle_request(&resumed_decision(
        trapped,
        &[("ACTION", "INPUT"), ("NOW", "2")],
        "",
        &log,
    ));
    let party: Vec<_> = request["side"]["pokemon"]
        .as_array()
        .unwrap()
        .iter()
        .map(|mon| mon["ident"].as_str().unwrap())
        .collect();
    assert_eq!(party[0], "p2: Zapdos");
    assert!(
        party.contains(&"p2: Snorlax") && party.contains(&"p2: Steelix"),
        "submitted SELECT slots 3, 1 and 5 but searched {party:?}"
    );
}

fn write_smoke2_team(dir: &TempDir) -> std::path::PathBuf {
    let team_path = dir.path().join("team.txt");
    fs::write(
        &team_path,
        "Snorlax @ Leftovers\nLevel: 55\n- Double-Edge\n- Curse\n- Rest\n- Sleep Talk\n\n\
        Cloyster\nLevel: 50\n- Rest\n\n\
        Zapdos @ Mint Berry\nLevel: 50\n- Thunderbolt\n- Hidden Power Ice\n- Whirlwind\n- Rest\n\n\
        Starmie\nLevel: 50\n- Rest\n\n\
        Steelix @ Polkadot Bow\nLevel: 50\n- Earthquake\n- Toxic\n- Roar\n- Explosion\n\n\
        Gengar\nLevel: 50\n- Rest\n",
    )
    .unwrap();
    team_path
}

fn read_decision_files(log_dir: &TempDir) -> Vec<(String, Vec<Value>)> {
    let mut entries: Vec<_> = fs::read_dir(log_dir.path().join("castle/decisions"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    entries
        .into_iter()
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let rows = fs::read_to_string(&p)
                .unwrap()
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str::<Value>(l).unwrap())
                .collect();
            (name, rows)
        })
        .collect()
}

fn reach_turn_zero_as_p2(preview_check: &str) -> Vec<Exchange> {
    vec![
        exchange("GET", ROOM, html(preview_check)),
        Exchange {
            required_fields: &[("ACTION", "CHECK")],
            echo_check_select: true,
            ..exchange(
                "POST",
                ROOM,
                html(include_str!("fixtures/castle_live_v1/06_preview_select.html")),
            )
        },
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html(TURN_ZERO))
        },
    ]
}

fn one_game_steps_as_p2(preview_check: &str) -> Vec<Exchange> {
    let mut steps = reach_turn_zero_as_p2(preview_check);
    steps.extend([
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(OPENING)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "")],
            ..exchange(
                "POST",
                ROOM,
                html(include_str!("fixtures/castle_live_v1/15_game_over_win.html")),
            )
        },
        exchange("GET", LLOG, html(FINAL_LOG)),
    ]);
    steps
}

fn entry_reset_after_turn(preview: Option<&str>, opening: &str) -> Vec<Exchange> {
    let mut steps = match preview {
        Some(preview) => reach_turn_zero_as_p2(preview),
        None => vec![exchange("GET", ROOM, html(TURN_ZERO))],
    };
    steps.extend([
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(opening)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "")],
            ..exchange("POST", ROOM, html("相手の入力を待っています"))
        },
        exchange("GET", ROOM, html(ENTRY_FORM)),
    ]);
    steps
}

fn record_entry_reset(mut steps: Vec<Exchange>, reset_logs: &[HttpWire], games: u64) -> TempDir {
    // The outcome must be correct regardless of how many of the available
    // post-reset snapshots the runner ultimately needs to read.
    steps.extend(reset_logs.iter().cloned().map(|wire| Exchange {
        optional: true,
        ..exchange("GET", LLOG, wire)
    }));
    let dir = TempDir::new();
    let team_path = write_smoke2_team(&dir);
    let mut returned_outcome = None;
    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.iters = Some(1);
        args.preview_iters = Some(1);
        args.poll_ms = 1;
        args.games = games;
        args.log_dir = Some(dir.path().display().to_string());
        returned_outcome = run_with_transport_match_hooks(
            args,
            &mut ScriptedClient,
            || false,
            |_, _, _| {},
            || {},
        )?;
        Ok(())
    })
    .unwrap();
    let matches = entry_reset_match_rows(&dir);
    assert_eq!(matches.len() as u64, games);
    assert_eq!(
        returned_outcome.as_deref(),
        matches.last().unwrap()["outcome"].as_str()
    );
    dir
}

fn entry_reset_match_rows(dir: &TempDir) -> Vec<Value> {
    fs::read_to_string(dir.path().join("castle/matches.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn assert_reset_match(dir: &TempDir, outcome: &str, saved_log: &str, stats: RecentMatchStats) {
    let matches = entry_reset_match_rows(dir);
    let row = matches.last().unwrap();
    assert_eq!(row["outcome"], outcome);
    assert_eq!(row["timed_out"], false);
    let llog_path = row["llog_file"].as_str().expect("saved LLOG");
    assert_eq!(
        fs::read_to_string(dir.path().join("castle").join(llog_path)).unwrap(),
        saved_log
    );
    assert_eq!(
        collect_recent_human_stats(dir.path(), Some("nc2smoke2")),
        stats
    );
}

#[test]
fn entry_reset_records_verified_wins_losses_and_draws_in_recent_stats() {
    let win = FINAL_LOG.replace("nc2smoke1　ＷＩＮ！", "nc2smoke2　ＷＩＮ！");
    let draw = FINAL_LOG.replace("nc2smoke1　ＷＩＮ！", "ＤＲＡＷ！");
    for (outcome, log, wins, losses, draws) in [
        ("WIN", win.as_str(), 1, 0, 0),
        ("LOSE", FINAL_LOG, 0, 1, 0),
        ("DRAW", draw.as_str(), 0, 0, 1),
    ] {
        let dir = record_entry_reset(
            entry_reset_after_turn(Some(PREVIEW_CHECK), OPENING),
            &[html(log)],
            1,
        );
        assert_reset_match(
            &dir,
            outcome,
            log,
            RecentMatchStats {
                wins,
                losses,
                draws,
            },
        );
    }
}

#[test]
fn entry_reset_rejects_wrong_trainer_and_wrong_roster_before_accepting_final_log() {
    let other_trainer = FINAL_LOG.replace("nc2smoke1", "OtherTrainer");
    let other_roster = FINAL_LOG.replacen(" LV  55", " LV  54", 1);
    let dir = record_entry_reset(
        entry_reset_after_turn(Some(PREVIEW_CHECK), OPENING),
        &[html(&other_trainer), html(&other_roster), html(FINAL_LOG)],
        1,
    );
    assert_reset_match(
        &dir,
        "LOSE",
        FINAL_LOG,
        RecentMatchStats {
            losses: 1,
            ..RecentMatchStats::default()
        },
    );
}

#[test]
fn entry_reset_preserves_last_in_game_log_when_final_retrieval_fails() {
    let dir = record_entry_reset(
        entry_reset_after_turn(Some(PREVIEW_CHECK), OPENING),
        &[
            HttpWire {
                status_code: 503,
                ..html(FINAL_LOG)
            },
            html(""),
            html(&FINAL_LOG.replace("nc2smoke1", "OtherTrainer")),
        ],
        1,
    );
    assert_reset_match(&dir, "END", OPENING, RecentMatchStats::default());
}

#[test]
fn entry_reset_retries_a_matching_nonterminal_log_until_the_result_appears() {
    let dir = record_entry_reset(
        entry_reset_after_turn(Some(PREVIEW_CHECK), OPENING),
        &[html(OPENING), html(FINAL_LOG)],
        1,
    );
    assert_reset_match(
        &dir,
        "LOSE",
        FINAL_LOG,
        RecentMatchStats {
            losses: 1,
            ..RecentMatchStats::default()
        },
    );
}

#[test]
fn entry_reset_during_rematch_preview_does_not_reuse_the_previous_result() {
    let mut steps = one_game_steps_as_p2(PREVIEW_CHECK);
    steps.extend([
        exchange("GET", ROOM, html(PREVIEW_CHECK)),
        Exchange {
            required_fields: &[("ACTION", "CHECK")],
            ..exchange("POST", ROOM, html(ENTRY_FORM))
        },
    ]);
    let dir = record_entry_reset(
        steps,
        &[html(FINAL_LOG), html(FINAL_LOG), html(FINAL_LOG)],
        2,
    );
    let matches = entry_reset_match_rows(&dir);
    assert_eq!(matches[0]["outcome"], "LOSE");
    assert_eq!(matches[1]["outcome"], "END");
    assert!(matches[1]["llog_file"].is_null());
    assert_eq!(
        collect_recent_human_stats(dir.path(), Some("nc2smoke2")).losses,
        1
    );
}

#[test]
fn entry_reset_on_reconnect_does_not_use_an_unverified_cached_result() {
    let unrelated = OPENING
        .replace("nc2smoke1", "OtherTrainer")
        .replace("nc2smoke2", "OtherOpponent")
        .replace(
            "</body>",
            "<font color=GoldenRod>OtherTrainer WIN!</font></body>",
        );
    let dir = record_entry_reset(entry_reset_after_turn(None, &unrelated), &[], 1);
    let matches = entry_reset_match_rows(&dir);
    assert_eq!(matches[0]["outcome"], "END");
    assert_eq!(collect_recent_human_stats(dir.path(), None).total(), 0);
}

#[test]
fn entry_reset_on_reconnect_recovers_a_result_after_verifying_the_current_log() {
    let dir = record_entry_reset(entry_reset_after_turn(None, OPENING), &[html(FINAL_LOG)], 1);
    assert_reset_match(
        &dir,
        "LOSE",
        FINAL_LOG,
        RecentMatchStats {
            losses: 1,
            ..RecentMatchStats::default()
        },
    );
}

#[test]
fn entry_reset_does_not_read_draw_in_a_trainer_name_as_a_result() {
    let preview = PREVIEW_CHECK.replace("nc2smoke1", "Captain DRAW Club");
    let opening = OPENING.replace("nc2smoke1", "Captain DRAW Club");
    let dir = record_entry_reset(
        entry_reset_after_turn(Some(&preview), &opening),
        &[html(&opening), html(&opening), html(&opening)],
        1,
    );
    assert_reset_match(&dir, "END", &opening, RecentMatchStats::default());
}

#[test]
fn match_hook_fires_once_per_game_after_entry_across_preview_and_battle_pages() {
    let team_dir = TempDir::new();
    let team = write_smoke2_team(&team_dir);
    let mut steps = vec![exchange("GET", ROOM, html("エントリー完了しました"))];
    steps.extend(one_game_steps_as_p2(include_str!(
        "fixtures/castle_live_v1/05_preview_check.html"
    )));
    steps.extend([
        exchange(
            "GET",
            ROOM,
            html(include_str!("fixtures/castle_live_v1/06_preview_select.html")),
        ),
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html("入力終了、相手の入力を待って下さい"))
        },
        exchange("GET", ROOM, html("入力終了、相手の入力を待って下さい")),
        exchange(
            "GET",
            ROOM,
            html(include_str!("fixtures/castle_live_v1/15_game_over_win.html")),
        ),
        exchange("GET", LLOG, html(FINAL_LOG)),
    ]);

    let callbacks = RefCell::new(Vec::new());
    play_using(steps, |mut args| {
        args.team = team.display().to_string();
        args.name = "nc2smoke2".into();
        args.games = 2;
        args.iters = Some(1);
        args.preview_iters = Some(1);
        let outcome = run_with_transport_match_hooks(
            args,
            &mut ScriptedClient,
            || false,
            |status, _, _| {
                assert_eq!(status, "success");
                callbacks.borrow_mut().push("entry");
            },
            || {
                SCRIPT.with(|script| {
                    let steps = script.borrow();
                    let next = steps
                        .front()
                        .expect("match start before preview submission");
                    assert_eq!(next.method, "POST");
                    assert!(matches!(
                        next.required_fields,
                        [("ACTION", "CHECK")] | [("ACTION", "SELECT")]
                    ));
                });
                callbacks.borrow_mut().push("match_start");
            },
        )?;
        assert_eq!(outcome.as_deref(), Some("LOSE"));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        callbacks.into_inner(),
        ["entry", "match_start", "entry", "match_start"]
    );
}

#[test]
fn rematch_two_game_e2e_loads_last_llog_and_activates_at_preview_and_battle() {
    let log_dir = TempDir::new();
    let team_path = write_smoke2_team(&log_dir);
    let preview_check = include_str!("fixtures/castle_live_v1/05_preview_check.html");

    let mut steps = one_game_steps_as_p2(preview_check);
    steps.extend(one_game_steps_as_p2(preview_check));

    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.games = 2;
        args.iters = Some(16);
        args.preview_iters = Some(16);
        args.log_dir = Some(log_dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();

    let matches_raw = fs::read_to_string(log_dir.path().join("castle/matches.jsonl")).unwrap();
    let matches: Vec<Value> = matches_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(matches.len(), 2, "expected 2 match summary rows");
    assert_eq!(matches[0]["foe"], "nc2smoke1");
    assert_eq!(matches[0]["side"], 1);
    let llog1 = matches[0]["llog_file"].as_str().expect("saved llog_file for game 1");
    assert!(log_dir.path().join("castle").join(llog1).exists());

    let files = read_decision_files(&log_dir);
    assert_eq!(files.len(), 2, "expected 2 per-match decision files");
    let (_, g1) = &files[0];
    let (_, g2) = &files[1];
    assert_eq!(g1.len(), 2, "game 1: preview + turn 0");
    assert_eq!(g2.len(), 2, "game 2: preview + turn 0");

    // Game 1 has no prior match -> rematch must stay inactive.
    assert!(g1[0]["belief_info"].get("rematch_active").is_none());
    assert!(g1[1]["belief_info"].get("rematch_active").is_none());
    assert_eq!(g1[0]["fallback"], Value::Null);
    assert_eq!(g1[1]["fallback"], Value::Null);

    // Game 2 against the same opponent & same shell (even across ◯ vs ○ circle glyphs)
    // must activate the rematch belief at BOTH Team Preview and Battle Turn 0.
    assert_eq!(g2[0]["phase"], "preview");
    assert_eq!(g2[0]["belief_info"]["rematch_active"], Value::Bool(true));
    assert_eq!(g2[0]["fallback"], Value::Null);
    assert_eq!(g2[1]["phase"], "input");
    assert_eq!(g2[1]["belief_info"]["rematch_active"], Value::Bool(true));
    assert_eq!(g2[1]["fallback"], Value::Null);
}

#[test]
fn rematch_e2e_refutes_mid_battle_when_opponent_contradicts_last_match() {
    let log_dir = TempDir::new();
    let team_path = write_smoke2_team(&log_dir);

    // Seed game 1 log where nc2smoke1's Snorlax revealed Leftovers (`FINAL_LOG`).
    let castle_root = log_dir.path().join("castle");
    fs::create_dir_all(castle_root.join("llog")).unwrap();
    fs::write(castle_root.join("llog/g1.html"), FINAL_LOG).unwrap();
    fs::write(
        castle_root.join("matches.jsonl"),
        serde_json::json!({
            "type": "match",
            "match_id": "g1",
            "side": 1,
            "foe": "nc2smoke1",
            "ruleset": "castle-free",
            "llog_file": "llog/g1.html"
        })
        .to_string()
            + "\n",
    )
    .unwrap();

    // Construct a Turn 1 LLOG where nc2smoke1's Snorlax takes damage and ends Turn 1
    // WITHOUT Leftovers recovery (deductively excluding Leftovers -> contradicts g1).
    let opening_head = OPENING.split_once("<p Align=\"right\"><a Href=").unwrap().0;
    let turn1_contradicting_llog = format!(
        "{opening_head}\
        <BR><CENTER><HR WIDTH=\"83%\"><CENTER><BR><BR>\
        <P ALIGN=\"right\"><IMG ALT=\"nc2smoke2の\"><B>サンダ−</B>の<B>１０まんボルト</B>！<BR></P>\
        <P ALIGN=\"right\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>の HP 292→ 210</P>\
        <P ALIGN=\"left\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>の<B>のろい</B>！<BR></P>\
        <P ALIGN=\"left\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>の<B>こうげき</B>があがった！</P>"
    );
    let turn1_p2_form = "<input name=ACTION value=INPUT><input name=NOW value=1>\
        <select name=MOVE><option value=W1>１０まんボルト [23]<option value=W2>めざめるパワー [24]\
        <option value=W3>ふきとばし [32]<option value=W4>ねむる [16]\
        <option value=C2>カビゴン[292/292]<option value=C3>ハガネール[181/181]</select>";

    let preview_check = include_str!("fixtures/castle_live_v1/05_preview_check.html");
    let steps = vec![
        exchange("GET", ROOM, html(preview_check)),
        Exchange {
            required_fields: &[("ACTION", "CHECK")],
            echo_check_select: true,
            ..exchange(
                "POST",
                ROOM,
                html(include_str!("fixtures/castle_live_v1/06_preview_select.html")),
            )
        },
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html(TURN_ZERO))
        },
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(OPENING)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "")],
            ..exchange("POST", ROOM, html(turn1_p2_form))
        },
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(&turn1_contradicting_llog)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "1")],
            ..exchange(
                "POST",
                ROOM,
                html(include_str!("fixtures/castle_live_v1/15_game_over_win.html")),
            )
        },
        exchange("GET", LLOG, html(&turn1_contradicting_llog)),
    ];

    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.iters = Some(16);
        args.preview_iters = Some(16);
        args.log_dir = Some(log_dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();

    let files = read_decision_files(&log_dir);
    assert_eq!(files.len(), 1);
    let rows = &files[0].1;
    assert_eq!(rows.len(), 3, "preview + turn 0 + turn 1");
    assert_eq!(rows[0]["belief_info"]["rematch_active"], Value::Bool(true));
    assert_eq!(rows[1]["belief_info"]["rematch_active"], Value::Bool(true));
    // After Snorlax skips Leftovers upkeep on Turn 1, hypothesis S must be refuted cleanly.
    assert!(
        rows[2]["belief_info"].get("rematch_active").is_none(),
        "expected rematch hypothesis to be refuted at turn 1, got {:?}",
        rows[2]["belief_info"]
    );
    assert_eq!(rows[2]["fallback"], Value::Null);
}

#[test]
fn rematch_e2e_midgame_reconnect_without_preview_activates_from_last_log() {
    let log_dir = TempDir::new();
    let team_path = write_smoke2_team(&log_dir);

    let castle_root = log_dir.path().join("castle");
    fs::create_dir_all(castle_root.join("llog")).unwrap();
    fs::write(castle_root.join("llog/g1.html"), FINAL_LOG).unwrap();
    fs::write(
        castle_root.join("matches.jsonl"),
        serde_json::json!({
            "type": "match",
            "match_id": "g1",
            "side": 1,
            "foe": "nc2smoke1",
            "ruleset": "castle-free",
            "llog_file": "llog/g1.html"
        })
        .to_string()
            + "\n",
    )
    .unwrap();

    // Reconnect directly at PreviewSelect -> Turn 0 (skipping PreviewCheck entirely).
    let steps = vec![
        exchange(
            "GET",
            ROOM,
            html(include_str!("fixtures/castle_live_v1/06_preview_select.html")),
        ),
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html(TURN_ZERO))
        },
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(OPENING)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "")],
            ..exchange("POST", ROOM, redirect("ps.html"))
        },
        exchange("GET", LLOG, html(FINAL_LOG)),
    ];

    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.iters = Some(16);
        args.log_dir = Some(log_dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();

    let files = read_decision_files(&log_dir);
    assert_eq!(files.len(), 1);
    let rows = &files[0].1;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["belief_info"]["rematch_active"], Value::Bool(true));
    assert_eq!(rows[0]["fallback"], Value::Null);
}

#[test]
fn rematch_e2e_side_swap_and_corrupt_last_log_are_safe() {
    let preview_check = include_str!("fixtures/castle_live_v1/05_preview_check.html");

    // Case A: Prior match had nc2smoke2 on side 0 vs nc2smoke1 on side 1 (swapped sides
    // compared to game 2 where nc2smoke2 is side 1). Must still activate cleanly.
    {
        let log_dir = TempDir::new();
        let team_path = write_smoke2_team(&log_dir);
        let castle_root = log_dir.path().join("castle");
        fs::create_dir_all(castle_root.join("llog")).unwrap();
        let swapped_llog = FINAL_LOG
            .replace("nc2smoke1", "__TMP_P1__")
            .replace("nc2smoke2", "nc2smoke1")
            .replace("__TMP_P1__", "nc2smoke2");
        fs::write(castle_root.join("llog/g1.html"), swapped_llog).unwrap();
        fs::write(
            castle_root.join("matches.jsonl"),
            serde_json::json!({
                "type": "match",
                "match_id": "g1",
                "side": 0,
                "foe": "nc2smoke1",
                "ruleset": "castle-free",
                "llog_file": "llog/g1.html"
            })
            .to_string()
                + "\n",
        )
        .unwrap();

        let steps = one_game_steps_as_p2(preview_check);
        play_using(steps, |mut args| {
            args.team = team_path.display().to_string();
            args.name = "nc2smoke2".into();
            args.iters = Some(16);
            args.preview_iters = Some(16);
            args.log_dir = Some(log_dir.path().display().to_string());
            run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
        })
        .unwrap();
        let files = read_decision_files(&log_dir);
        let rows = &files[0].1;
        assert_eq!(rows[0]["belief_info"]["rematch_active"], Value::Bool(true));
        assert_eq!(rows[0]["fallback"], Value::Null);
    }

    // Case B: Mismatched `side` in matches.jsonl (claims side 0 when foe is actually p1
    // in LLOG) must be rejected safely without confusing own team for opponent's team.
    {
        let log_dir = TempDir::new();
        let team_path = write_smoke2_team(&log_dir);
        let castle_root = log_dir.path().join("castle");
        fs::create_dir_all(castle_root.join("llog")).unwrap();
        fs::write(castle_root.join("llog/g1.html"), FINAL_LOG).unwrap();
        fs::write(
            castle_root.join("matches.jsonl"),
            serde_json::json!({
                "type": "match",
                "match_id": "g1",
                "side": 0, // WRONG: in FINAL_LOG nc2smoke1 is p1 (so own side was 1)
                "foe": "nc2smoke1",
                "ruleset": "castle-free",
                "llog_file": "llog/g1.html"
            })
            .to_string()
                + "\n",
        )
        .unwrap();

        let steps = one_game_steps_as_p2(preview_check);
        play_using(steps, |mut args| {
            args.team = team_path.display().to_string();
            args.name = "nc2smoke2".into();
            args.iters = Some(16);
            args.preview_iters = Some(16);
            args.log_dir = Some(log_dir.path().display().to_string());
            run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
        })
        .unwrap();
        let files = read_decision_files(&log_dir);
        let rows = &files[0].1;
        assert!(rows[0]["belief_info"].get("rematch_active").is_none());
        assert_eq!(rows[0]["fallback"], Value::Null);
    }

    // Case C: An older valid match followed by a last match with `llog_file: null`
    // (e.g. aborted before LLOG) must NOT scan back past the last match.
    {
        let log_dir = TempDir::new();
        let team_path = write_smoke2_team(&log_dir);
        let castle_root = log_dir.path().join("castle");
        fs::create_dir_all(castle_root.join("llog")).unwrap();
        fs::write(castle_root.join("llog/g1.html"), FINAL_LOG).unwrap();
        let matches_jsonl = format!(
            "{}\n{}\n",
            serde_json::json!({
                "type": "match",
                "match_id": "g1",
                "side": 1,
                "foe": "nc2smoke1",
                "ruleset": "castle-free",
                "llog_file": "llog/g1.html"
            }),
            serde_json::json!({
                "type": "match",
                "match_id": "g2",
                "side": 1,
                "foe": "nc2smoke1",
                "ruleset": "castle-free",
                "llog_file": Value::Null
            })
        );
        fs::write(castle_root.join("matches.jsonl"), matches_jsonl).unwrap();

        let steps = one_game_steps_as_p2(preview_check);
        play_using(steps, |mut args| {
            args.team = team_path.display().to_string();
            args.name = "nc2smoke2".into();
            args.iters = Some(16);
            args.preview_iters = Some(16);
            args.log_dir = Some(log_dir.path().display().to_string());
            run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
        })
        .unwrap();
        let files = read_decision_files(&log_dir);
        let rows = &files[0].1;
        assert!(
            rows[0]["belief_info"].get("rematch_active").is_none(),
            "must only inspect the last match for the foe, never scanning back to g1"
        );
        assert_eq!(rows[0]["fallback"], Value::Null);
    }
}

#[test]
fn rematch_e2e_survives_midgame_protocol_rebuild() {
    let log_dir = TempDir::new();
    let team_path = write_smoke2_team(&log_dir);
    let castle_root = log_dir.path().join("castle");
    fs::create_dir_all(castle_root.join("llog")).unwrap();
    fs::write(castle_root.join("llog/g1.html"), FINAL_LOG).unwrap();
    fs::write(
        castle_root.join("matches.jsonl"),
        serde_json::json!({
            "type": "match",
            "match_id": "g1",
            "side": 1,
            "foe": "nc2smoke1",
            "ruleset": "castle-free",
            "llog_file": "llog/g1.html"
        })
        .to_string()
            + "\n",
    )
    .unwrap();

    // Turn 1 LLOG consistent with g1 (Snorlax uses Double-Edge + Leftovers heal) where
    // the opening turn differs slightly from Turn 0's cursor or advances cleanly so we
    // also exercise full cursor sync + rebuild resilience.
    let opening_head = OPENING.split_once("<p Align=\"right\"><a Href=").unwrap().0;
    let turn1_consistent_llog = format!(
        "{opening_head}\
        <BR><CENTER><HR WIDTH=\"83%\"><CENTER><BR><BR>\
        <P ALIGN=\"right\"><IMG ALT=\"nc2smoke2の\"><B>サンダ−</B>の<B>１０まんボルト</B>！<BR></P>\
        <P ALIGN=\"right\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>の HP 292→ 238</P>\
        <P ALIGN=\"left\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>の<B>すてみタックル</B>！<BR></P>\
        <P ALIGN=\"left\"><IMG ALT=\"nc2smoke2の\"><B>サンダ−</B>の HP 196→ 84</P>\
        <P ALIGN=\"left\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>は攻撃の反動をうけた！<BR>\
        <B>カビゴン</B>の HP 238→ 210</P>\
        <P ALIGN=\"left\"><IMG ALT=\"nc2smoke1の\"><B>カビゴン</B>はたべのこしでＨＰを回復<BR>\
        <B>カビゴン</B>の HP 210→228</P>"
    );
    // Force a protocol rebuild at Turn 1 by feeding a Turn 0 LLOG with a different opening
    // than Turn 1's rewritten LLOG (simulating server log rewrite / cursor mismatch).
    let rewritten_turn1_llog = turn1_consistent_llog.replace(
        "<P ALIGN=\"left\"><B>nc2smoke1</B>は<B>カビゴン</B>を繰り出した！</P><BR><BR>\n<P ALIGN=\"right\"><B>nc2smoke2</B>は<B>サンダ−</B>を繰り出した！</P>",
        "<P ALIGN=\"right\"><B>nc2smoke2</B>は<B>サンダ−</B>を繰り出した！</P><BR><BR>\n<P ALIGN=\"left\"><B>nc2smoke1</B>は<B>カビゴン</B>を繰り出した！</P>",
    );
    let turn1_p2_form = "<input name=ACTION value=INPUT><input name=NOW value=1>\
        <select name=MOVE><option value=W1>１０まんボルト [23]<option value=W2>めざめるパワー [24]\
        <option value=W3>ふきとばし [32]<option value=W4>ねむる [16]\
        <option value=C2>カビゴン[292/292]<option value=C3>ハガネール[181/181]</select>";

    let preview_check = include_str!("fixtures/castle_live_v1/05_preview_check.html");
    let steps = vec![
        exchange("GET", ROOM, html(preview_check)),
        Exchange {
            required_fields: &[("ACTION", "CHECK")],
            echo_check_select: true,
            ..exchange(
                "POST",
                ROOM,
                html(include_str!("fixtures/castle_live_v1/06_preview_select.html")),
            )
        },
        Exchange {
            required_fields: &[("ACTION", "SELECT")],
            ..exchange("POST", ROOM, html(TURN_ZERO))
        },
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(OPENING)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "")],
            ..exchange("POST", ROOM, html(turn1_p2_form))
        },
        exchange("GET", PDAT, html(PARTY)),
        exchange("GET", LLOG, html(&rewritten_turn1_llog)),
        Exchange {
            required_fields: &[("ACTION", "INPUT"), ("NOW", "1")],
            ..exchange(
                "POST",
                ROOM,
                html(include_str!("fixtures/castle_live_v1/15_game_over_win.html")),
            )
        },
        exchange("GET", LLOG, html(&rewritten_turn1_llog)),
    ];

    play_using(steps, |mut args| {
        args.team = team_path.display().to_string();
        args.name = "nc2smoke2".into();
        args.iters = Some(16);
        args.preview_iters = Some(16);
        args.log_dir = Some(log_dir.path().display().to_string());
        run_with_transport(args, &mut ScriptedClient, || false, |_, _, _| {})
    })
    .unwrap();

    let files = read_decision_files(&log_dir);
    let rows = &files[0].1;
    assert_eq!(rows.len(), 3, "preview + turn 0 + turn 1");
    assert_eq!(rows[0]["belief_info"]["rematch_active"], Value::Bool(true));
    assert_eq!(rows[1]["belief_info"]["rematch_active"], Value::Bool(true));
    assert_eq!(
        rows[2]["belief_info"]["rematch_active"],
        Value::Bool(true),
        "rematch belief must survive midgame cursor sync/rebuild"
    );
    assert_eq!(rows[2]["fallback"], Value::Null);
}
