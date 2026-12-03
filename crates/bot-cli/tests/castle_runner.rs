//! Exercise the production polling loop against a finite CGI transcript. Only
//! the HTTP client is replaced. No listeners, live rooms, credentials or logs.
use nc2000_bot_cli::{assets, logger, teams};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;

#[allow(dead_code)]
#[path = "../src/castle/mod.rs"]
mod runner;

mod castle {
    pub use super::runner::{page, session, transpile};
    pub mod http {
        pub use super::super::runner::http::{
            encode_euc_jp_percent, prepare_castle_team, same_origin, HttpResponse,
        };
        pub use super::super::ScriptedClient as PbsHttpClient;
    }
}

use castle::http::HttpResponse;
const ROOM: &str = "http://castle.invalid/PBS/_/K/PS.cgi";
const PDINPUT: &str = "http://castle.invalid/_/PDINPUT.cgi";
const ENTRY_FORM: &str = "<input name=ACTION value=ENTORY>";
const OCCUPIED: &str =
    "<font>Bobさんがエントリーしています。</font><input name=ACTION value=ENTORY>";

struct Exchange {
    method: &'static str,
    url: &'static str,
    required_fields: &'static [(&'static str, &'static str)],
    reply: HttpResponse,
    shutdown_on_reply: bool,
}

fn exchange(method: &'static str, url: &'static str, reply: HttpResponse) -> Exchange {
    Exchange {
        method,
        url,
        required_fields: &[],
        reply,
        shutdown_on_reply: false,
    }
}

fn html(body: &str) -> HttpResponse {
    HttpResponse {
        status_code: 200,
        location: String::new(),
        html: body.into(),
    }
}

fn redirect(location: &str) -> HttpResponse {
    HttpResponse {
        status_code: 302,
        location: location.into(),
        html: String::new(),
    }
}

thread_local! {
    static SCRIPT: RefCell<VecDeque<Exchange>> = RefCell::default();
    static STOP: Cell<bool> = const { Cell::new(false) };
}

pub struct ScriptedClient;

impl ScriptedClient {
    pub fn new() -> Self {
        Self
    }
    pub fn set_cookie_for_url(&mut self, _: &str, _: &str, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn request(
        &self,
        method: &str,
        url: &str,
        fields: &[(&str, &str)],
    ) -> Result<HttpResponse, String> {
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
    pub fn get(&mut self, url: &str) -> Result<HttpResponse, String> {
        self.request("GET", url, &[])
    }
    pub fn post_raw(&mut self, url: &str, body: &str, _: u32) -> Result<HttpResponse, String> {
        let form = url::form_urlencoded::parse(body.as_bytes()).collect::<Vec<_>>();
        let fields = form
            .iter()
            .map(|(k, v)| (k.as_ref(), v.as_ref()))
            .collect::<Vec<_>>();
        self.request("POST", url, &fields)
    }
    pub fn post_form(
        &mut self,
        url: &str,
        fields: &[(&str, &str)],
        _: u32,
    ) -> Result<HttpResponse, String> {
        self.request("POST", url, fields)
    }
}

fn play(steps: Vec<Exchange>) -> Result<(), String> {
    play_using(steps, runner::run)
}

fn play_with_hooks(
    steps: Vec<Exchange>,
    initially_stopped: bool,
    on_entry: impl FnMut(&str, Option<&str>, &str),
) -> Result<(), String> {
    STOP.set(initially_stopped);
    play_using(steps, |args| {
        runner::run_with_hooks(args, || STOP.get(), on_entry)
    })
}

fn play_using(
    steps: Vec<Exchange>,
    run: impl FnOnce(runner::CastleArgs) -> Result<(), String>,
) -> Result<(), String> {
    SCRIPT.with(|script| *script.borrow_mut() = steps.into());
    let args = runner::CastleArgs {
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
