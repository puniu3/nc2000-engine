//! The HTTP and Gateway peers in these tests are disposable loopback listeners.

mod support;

use nc2000_bot::compiled_preview::{CASTLE_POLICY_EPOCH, POLICY_EPOCH};
use nc2000_bot_cli::assets::utc_now_iso;
use nc2000_bot_cli::discord::{patch_application_description_at, ProfileSyncController};
use nc2000_bot_cli::logger::append_jsonl;
use nc2000_bot_cli::runtime::ServiceControl;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use support::TempDir;
use tungstenite::{accept, Message, WebSocket};

const TIMEOUT: Duration = Duration::from_secs(5);
const TOKEN: &str = "test-token";
const REFUGE: &str = "https://refuge.invalid/";

fn listener() -> TcpListener {
    let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    socket.set_nonblocking(true).unwrap();
    socket
}

fn next_connection(socket: &TcpListener, timeout: Duration) -> Option<TcpStream> {
    let deadline = Instant::now() + timeout;
    loop {
        match socket.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(TIMEOUT)).unwrap();
                stream.set_write_timeout(Some(TIMEOUT)).unwrap();
                return Some(stream);
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("accept failed: {error}"),
        }
    }
}

fn api_base(socket: &TcpListener) -> String {
    format!("http://{}/api/v10", socket.local_addr().unwrap())
}

struct Request {
    stream: TcpStream,
    start: String,
    authorization: String,
    body: Vec<u8>,
}

impl Request {
    fn read(stream: TcpStream) -> Self {
        let mut reader = BufReader::new(stream);
        let mut start = String::new();
        reader.read_line(&mut start).unwrap();
        let mut length = 0;
        let mut authorization = String::new();
        loop {
            let mut line = String::new();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0, "missing headers");
            if line == "\r\n" {
                break;
            }
            let (name, value) = line.split_once(':').unwrap();
            if name.eq_ignore_ascii_case("Content-Length") {
                length = value.trim().parse().unwrap();
            }
            if name.eq_ignore_ascii_case("Authorization") {
                authorization = value.trim().to_owned();
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        Self {
            stream: reader.into_inner(),
            start,
            authorization,
            body,
        }
    }

    fn description(&self) -> String {
        assert_eq!(
            self.start.trim_end(),
            "PATCH /api/v10/applications/@me HTTP/1.1"
        );
        assert_eq!(self.authorization, format!("Bot {TOKEN}"));
        let payload: Value = serde_json::from_slice(&self.body).unwrap();
        assert_eq!(payload.as_object().unwrap().len(), 1);
        payload["description"].as_str().unwrap().to_owned()
    }

    fn reply(mut self, status: &str, headers: &str, body: &str) {
        write!(
            self.stream,
            "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len(),
        )
        .unwrap();
    }
}

fn next_request(socket: &TcpListener) -> Request {
    Request::read(next_connection(socket, TIMEOUT).expect("missing HTTP request"))
}

fn record_match(log_dir: &Path, id: &str, foe: &str, outcome: &str) {
    append_jsonl(&log_dir.join("castle/matches.jsonl"), &json!({
        "type": "match",
        "match_id": id,
        "ts": utc_now_iso(),
        "foe": foe,
        "outcome": outcome,
        "provenance": {"policy_epoch": POLICY_EPOCH, "castle_policy_epoch": CASTLE_POLICY_EPOCH},
    })).unwrap();
}

fn profile(socket: &TcpListener, dir: &TempDir) -> ProfileSyncController {
    ProfileSyncController::with_api_base(
        api_base(socket),
        TOKEN.into(),
        dir.path().into(),
        "AlphaRed".into(),
        REFUGE.into(),
        ServiceControl::new(),
    )
}

#[test]
fn profile_coalesces_updates_behind_one_pending_request_and_skips_unchanged_text() {
    let socket = listener();
    let dir = TempDir::new();
    let profile = profile(&socket, &dir);
    profile.trigger_sync();
    let initial = next_request(&socket);
    assert!(initial.description().contains("対戦なし"));

    record_match(dir.path(), "win", "Opponent", "WIN");
    profile.clone().trigger_sync();
    record_match(dir.path(), "draw", "Opponent", "DRAW");
    profile.trigger_sync();
    assert!(
        next_connection(&socket, Duration::from_millis(150)).is_none(),
        "PATCH overlapped an in-flight request"
    );
    initial.reply("200 OK", "", "{}");

    let latest = next_request(&socket);
    let description = latest.description();
    assert!(description.contains("1勝0敗1分"));
    assert!(description.ends_with(REFUGE));
    profile.trigger_sync();
    latest.reply("200 OK", "", "{}");
    assert!(
        next_connection(&socket, Duration::from_millis(300)).is_none(),
        "unchanged profile was sent again"
    );
}

#[test]
fn rate_limit_applies_to_a_trigger_queued_during_the_request() {
    let socket = listener();
    let dir = TempDir::new();
    let profile = profile(&socket, &dir);
    profile.trigger_sync();
    let first = next_request(&socket);
    first.description();

    record_match(dir.path(), "win", "Opponent", "WIN");
    profile.trigger_sync();
    first.reply(
        "429 Too Many Requests",
        "Retry-After: 30\r\n",
        r#"{"retry_after":30}"#,
    );

    if let Some(stream) = next_connection(&socket, Duration::from_secs(2)) {
        let unexpected = Request::read(stream);
        let description = unexpected.description();
        unexpected.reply("403 Forbidden", "", "{}");
        panic!("sent a second PATCH during the 30-second cooldown: {description}");
    }
}

#[test]
fn redirected_get_cannot_acknowledge_a_profile_patch() {
    let socket = listener();
    let api = api_base(&socket);
    let client = thread::spawn(move || {
        patch_application_description_at(&api, TOKEN, "update", &ServiceControl::new())
    });
    let first = next_request(&socket);
    assert_eq!(first.description(), "update");
    first.reply("302 Found", "Location: /login\r\n", "");

    let deadline = Instant::now() + TIMEOUT;
    while !client.is_finished() {
        assert!(
            Instant::now() < deadline,
            "client did not finish after the redirect"
        );
        if let Some(stream) = next_connection(&socket, Duration::from_millis(20)) {
            let redirect = Request::read(stream);
            assert_eq!(redirect.start.trim_end(), "GET /login HTTP/1.1");
            redirect.reply(
                "200 OK",
                "Content-Type: text/html\r\n",
                "<html>Sign in</html>",
            );
        }
    }
    assert!(
        !client.join().unwrap(),
        "a successful GET was treated as a successful PATCH"
    );
}

#[test]
fn profile_patch_retries_short_rate_limits_with_the_original_payload() {
    let socket = listener();
    let api = api_base(&socket);
    let client = thread::spawn(move || {
        patch_application_description_at(&api, TOKEN, "version\n対戦なし", &ServiceControl::new())
    });
    let first = next_request(&socket);
    let description = first.description();
    first.reply("429 Too Many Requests", "Retry-After: 0.1\r\n", "{}");
    let retry = next_request(&socket);
    assert_eq!(retry.description(), description);
    retry.reply("204 No Content", "", "");
    assert!(client.join().unwrap());
}

struct Worker(Child);

impl Worker {
    fn command(&mut self, command: &str) {
        let stdin = self.0.stdin.as_mut().unwrap();
        writeln!(stdin, "{command}").unwrap();
        stdin.flush().unwrap();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn send(ws: &mut WebSocket<TcpStream>, payload: Value) {
    ws.send(Message::Text(payload.to_string())).unwrap();
}

fn read_opcode(ws: &mut WebSocket<TcpStream>, opcode: u64) -> Value {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        assert!(
            Instant::now() < deadline,
            "Gateway did not send opcode {opcode}"
        );
        let payload: Value = serde_json::from_str(ws.read().unwrap().to_text().unwrap()).unwrap();
        if payload["op"] == opcode {
            return payload["d"].clone();
        }
        assert_eq!(payload["op"], 1, "unexpected Gateway payload: {payload}");
        send(ws, json!({"op": 11, "d": null}));
    }
}

fn assert_presence(payload: &Value, status: &str, suffix: &str) {
    let policy = POLICY_EPOCH.strip_prefix("policy-").unwrap_or(POLICY_EPOCH);
    let expected = format!("AlphaRed {policy} | {suffix}");
    assert_eq!(payload["status"], status);
    assert_eq!(
        payload["activities"],
        json!([{"type": 4, "name": expected, "state": expected}])
    );
}

#[test]
fn worker_publishes_the_same_record_in_status_and_profile_and_updates_drain_presence() {
    let http = listener();
    let gateway = listener();
    let dir = TempDir::new();
    let logs = dir.path().join("logs");
    record_match(&logs, "human", "Opponent", "WIN");
    record_match(&logs, "self", "ＡｌｐｈａＲｅｄ", "LOSE");
    append_jsonl(
        &logs.join("castle/matches.jsonl.1"),
        &json!({
            "type": "match",
            "match_id": "previous-policy",
            "ts": utc_now_iso(),
            "foe": "PreviousOpponent",
            "outcome": "LOSE",
            "provenance": {"castle_policy_epoch": "retired-castle-policy"},
        }),
    )
    .unwrap();
    append_jsonl(
        &logs.join("castle/matches.jsonl.2"),
        &json!({
            "type": "match",
            "match_id": "legacy",
            "ts": utc_now_iso(),
            "foe": "LegacyOpponent",
            "outcome": "DRAW",
        }),
    )
    .unwrap();
    let config = dir.path().join("bot.json");
    fs::write(
        &config,
        json!({"log_dir": logs, "discord": {"token": TOKEN, "refuge_url": REFUGE}}).to_string(),
    )
    .unwrap();
    let mut worker = Worker(
        Command::new(env!("CARGO_BIN_EXE_nc2000-bot"))
            .env_clear()
            .env("NC2000_DISABLE_AUTO_UPDATE", "1")
            .env(
                "NC2000_DISCORD_GATEWAY_URL",
                format!("ws://{}", gateway.local_addr().unwrap()),
            )
            .env("NC2000_DISCORD_API_BASE", api_base(&http))
            .arg("--internal-worker")
            .arg("--config")
            .arg(&config)
            .current_dir(dir.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );

    let mut ws =
        accept(next_connection(&gateway, TIMEOUT).expect("missing Gateway connection")).unwrap();
    send(
        &mut ws,
        json!({"op": 10, "d": {"heartbeat_interval": 10000}}),
    );
    assert_presence(&read_opcode(&mut ws, 2)["presence"], "online", "待機中");
    send(
        &mut ws,
        json!({"op": 0, "t": "READY", "s": 1, "d": {"user": {"id": "123"}}}),
    );

    let patch = next_request(&http);
    let description = patch.description();
    patch.reply("200 OK", "", "{}");
    let deadline = Instant::now() + TIMEOUT;
    let status: Value = loop {
        if let Ok(bytes) = fs::read(logs.join("status.json")) {
            break serde_json::from_slice(&bytes).unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "worker did not write status.json"
        );
        thread::sleep(Duration::from_millis(10));
    };
    let stats = &status["recent_7d_stats"];
    assert_eq!(
        *stats,
        json!({
            "window_days": 7,
            "wins": 1,
            "losses": 1,
            "draws": 1,
            "total": 3,
            "label": "1勝1敗1分",
        })
    );
    assert!(description.contains(stats["label"].as_str().unwrap()));
    assert!(description.ends_with(REFUGE));

    worker.command("drain");
    assert_presence(&read_opcode(&mut ws, 3), "idle", "アップデート準備中");
    worker.command("undrain");
    assert_presence(&read_opcode(&mut ws, 3), "online", "待機中");
    worker.command("shutdown");
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Some(status) = worker.0.try_wait().unwrap() {
            assert!(status.success(), "worker exited with {status}");
            break;
        }
        assert!(Instant::now() < deadline, "worker did not stop");
        thread::sleep(Duration::from_millis(10));
    }
}
