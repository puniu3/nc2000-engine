//! Exercise the production polling loop against a finite CGI transcript using the
//! injected `CastleTransport` boundary. Tests that check match records use a temporary directory.
mod support;

use castle_wire::HttpWire;
use nc2000_bot_cli::castle::{
    run_with_transport, transport::CastleTransport, CastleArgs,
};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fs;
use support::TempDir;

const ROOM: &str = "http://castle.invalid/PBS/_/K/PS.cgi";
const PDINPUT: &str = "http://castle.invalid/_/PDINPUT.cgi";
const PDAT: &str = "http://castle.invalid/PBS/_/K/PS.cgi?ACTION=PDAT";
const LLOG: &str = "http://castle.invalid/PBS/_/K/PS.cgi?ACTION=LLOG";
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
}

fn exchange(method: &'static str, url: &'static str, reply: HttpWire) -> Exchange {
    Exchange {
        method,
        url,
        required_fields: &[],
        reply,
        shutdown_on_reply: false,
    }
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
            Ok(step.reply)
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
        assert!(
            script.borrow().is_empty(),
            "runner stopped early with {result:?}, next expected request: {:?}",
            script
                .borrow()
                .front()
                .map(|e| (e.method, e.url, e.required_fields))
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
