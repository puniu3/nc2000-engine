//! Drive the production PS loop with real WebSocket frames over an unnamed socket pair.
//! Only the connection factory and the filename clock are substituted.
#![cfg(unix)]

extern crate self as tungstenite;
extern crate tungstenite as wire;

mod support;
use nc2000_bot_cli::{config, logger, runtime, teams};
use runtime::ServiceControl;
use std::cell::RefCell;
use std::fs;
use std::net::TcpStream;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::thread::{self, JoinHandle};
use std::time::Duration;
use support::TempDir;
use wire::protocol::Role;
pub use wire::{stream, Error, Message, WebSocket};

mod assets {
    pub use nc2000_bot_cli::assets::*;

    // Two accounts can receive their first battle in the same clock millisecond.
    pub fn utc_now_file_stamp() -> String {
        "2026-01-01T12-00-00-000Z".to_owned()
    }
}

#[allow(dead_code)]
#[path = "../src/ps.rs"]
mod ps;

thread_local! {
    static CLIENT: RefCell<Option<TcpStream>> = const { RefCell::new(None) };
}

pub fn connect(url: &str) -> Result<(WebSocket<stream::MaybeTlsStream<TcpStream>>, ()), Error> {
    assert_eq!(url, "ws://socket-pair.invalid/showdown/websocket");
    let client = CLIENT.take().expect("unexpected reconnect");
    Ok((
        WebSocket::from_raw_socket(stream::MaybeTlsStream::Plain(client), Role::Client, None),
        (),
    ))
}

struct Account {
    peer: WebSocket<UnixStream>,
    control: ServiceControl,
    worker: Option<JoinHandle<Result<(), String>>>,
}

impl Account {
    fn start(name: &str, dir: &Path) -> Self {
        let (client, peer) = UnixStream::pair().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let args = ps::PsArgs {
            server: "ws://socket-pair.invalid".to_string(),
            name: name.to_string(),
            accept: "any".to_string(),
            timer: true,
            no_lobby: true,
            seed: Some(1),
            log_dir: Some(dir.to_str().unwrap().to_string()),
            ..Default::default()
        };
        let control = ServiceControl::new();
        let ctrl = control.clone();
        let worker = thread::spawn(move || {
            CLIENT.replace(Some(TcpStream::from(OwnedFd::from(client))));
            ps::run_with_control(args, Some(ctrl))
        });
        Self {
            peer: WebSocket::from_raw_socket(peer, Role::Server, None),
            control,
            worker: Some(worker),
        }
    }

    fn send(&mut self, frame: &str) {
        self.peer.send(Message::Text(frame.to_owned())).unwrap();
    }

    fn receive(&mut self) -> String {
        self.peer.read().unwrap().into_text().unwrap()
    }

    fn start_battle(&mut self, room: &str) {
        self.send(&format!(">{room}\n|init|battle"));
        assert_eq!(self.receive(), format!("{room}|/timer on"));
        assert_eq!(self.control.active_matches(), 1);
    }

    fn finish_battle(&mut self, room: &str) {
        self.send(&format!(">{room}\n|tie|"));
        assert_eq!(self.receive(), format!("{room}|/leave"));
        self.control.request_shutdown();
        self.worker.take().unwrap().join().unwrap().unwrap();
        assert_eq!(self.control.active_matches(), 0);
    }
}

impl Drop for Account {
    fn drop(&mut self) {
        self.control.request_shutdown();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[test]
fn accepted_challenge_holds_drain_until_the_battle_finishes() {
    let dir = TempDir::new();
    let mut bot = Account::start("Red", dir.path());
    bot.send(&format!(
        "|updateuser|Red|1\n|updatechallenges|{{\"challengesFrom\":{{\"Blue\":\"{}\"}}}}",
        config::DEFAULT_PS_FORMAT
    ));
    assert!(bot.receive().starts_with("|/utm "));
    assert_eq!(bot.receive(), "|/accept blue");
    // The server has received the acceptance but hasn't delivered the room yet.
    bot.control.request_drain();
    let active_after_accept = bot.control.active_matches();
    bot.start_battle("battle-first");
    bot.finish_battle("battle-first");
    assert!(
        active_after_accept > 0,
        "worker can acknowledge drained after /accept and before |init|battle"
    );
}

#[test]
fn two_accounts_starting_in_the_same_millisecond_have_distinct_match_logs() {
    let dir = TempDir::new();
    let mut red = Account::start("Red", dir.path());
    let mut blue = Account::start("Blue", dir.path());
    red.start_battle("battle-red");
    blue.start_battle("battle-blue");
    red.finish_battle("battle-red");
    blue.finish_battle("battle-blue");
    let summaries = fs::read_to_string(dir.path().join("ps/matches.jsonl")).unwrap();
    let ids: Vec<String> = summaries
        .lines()
        .map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            row["match_id"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(
        ids[0], ids[1],
        "both accounts' decision files resolve to the same path"
    );
}

#[test]
fn chat_text_cannot_end_a_battle_and_rejoin_does_not_duplicate_it() {
    let dir = TempDir::new();
    let mut bot = Account::start("Red", dir.path());
    bot.start_battle("battle-boundary");
    bot.send(">battle-boundary\n|c| Blue|the server said |tie|\n|init|battle");
    bot.send(">battle-boundary\n|tie|");
    assert_eq!(bot.receive(), "battle-boundary|/leave");
    bot.control.request_shutdown();
    bot.worker.take().unwrap().join().unwrap().unwrap();
    assert_eq!(bot.control.active_matches(), 0);
    let summaries = fs::read_to_string(dir.path().join("ps/matches.jsonl")).unwrap();
    assert_eq!(summaries.lines().count(), 1);
}
