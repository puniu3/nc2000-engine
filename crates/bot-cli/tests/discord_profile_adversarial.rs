//! The HTTP and Gateway peers in these tests are disposable loopback listeners.

mod support;

use nc2000_bot::compiled_preview::{CASTLE_POLICY_EPOCH, POLICY_EPOCH};
use nc2000_bot_cli::assets::{bot_avatar_data_uri, bot_avatar_sha256, utc_now_iso};
use nc2000_bot_cli::discord::{
    patch_application_description_at, patch_user_avatar_at, AvatarSyncController,
    ProfileSyncController, DISCORD_AVATAR_SYNC_STATE_FILE,
};
use nc2000_bot_cli::logger::append_jsonl;
use nc2000_bot_cli::runtime::ServiceControl;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use support::TempDir;
use tungstenite::{accept, Message, WebSocket};

const TIMEOUT: Duration = Duration::from_secs(5);
const QUIET_WINDOW: Duration = Duration::from_millis(750);
const TOKEN: &str = "test-token";
const REFUGE: &str = "https://refuge.invalid/";
const BOT_ID: &str = "123";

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

    fn assert_image_patch(&self, field: &str, token: &str) {
        let path = match field {
            "avatar" => "users/@me",
            "icon" => "applications/@me",
            _ => panic!("unexpected image field: {field}"),
        };
        assert_eq!(
            self.start.trim_end(),
            format!("PATCH /api/v10/{path} HTTP/1.1")
        );
        assert_eq!(self.authorization, format!("Bot {token}"));
        let payload: Value = serde_json::from_slice(&self.body).unwrap();
        assert_eq!(payload.as_object().unwrap().len(), 1);
        assert!(
            payload[field].as_str() == Some(bot_avatar_data_uri()),
            "{field} did not contain the exact embedded PNG data URI"
        );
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

struct AvatarFixture {
    controller: AvatarSyncController,
    control: ServiceControl,
}

impl AvatarFixture {
    fn new(socket: &TcpListener, dir: &TempDir, token: &str) -> Self {
        let control = ServiceControl::new();
        let controller = AvatarSyncController::with_api_base(
            api_base(socket),
            token.into(),
            dir.path().into(),
            bot_avatar_sha256().into(),
            bot_avatar_data_uri().into(),
            control.clone(),
        );
        Self {
            controller,
            control,
        }
    }
}

impl Drop for AvatarFixture {
    fn drop(&mut self) {
        self.control.request_shutdown();
    }
}

fn state_path(dir: &TempDir) -> PathBuf {
    dir.path().join(DISCORD_AVATAR_SYNC_STATE_FILE)
}

fn wait_for_icon_ack(dir: &TempDir, bot_id: &str) -> Value {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Ok(text) = fs::read_to_string(state_path(dir)) {
            let state: Value = serde_json::from_str(&text).unwrap();
            if state["bot_user_id"] == bot_id && state["app_icon_sha256"] == bot_avatar_sha256() {
                assert!(!text.contains(TOKEN), "state contains the test bot token");
                assert!(
                    !text.contains("data:image/"),
                    "state contains the image data URI"
                );
                return state;
            }
        }
        assert!(
            Instant::now() < deadline,
            "icon acknowledgement was never persisted"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn accept_images(socket: &TcpListener, token: &str) {
    for field in ["avatar", "icon"] {
        let request = next_request(socket);
        request.assert_image_patch(field, token);
        request.reply("204 No Content", "", "");
    }
}

fn assert_no_patch(socket: &TcpListener, reason: &str) {
    if let Some(stream) = next_connection(socket, QUIET_WINDOW) {
        let request = Request::read(stream);
        panic!("{reason}: {}", request.start.trim_end());
    }
}

#[test]
fn avatar_sync_coalesces_triggers_and_skips_unchanged_images_after_restart() {
    let socket = listener();
    let dir = TempDir::new();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    for _ in 0..8 {
        sync.controller.clone().trigger_sync(BOT_ID);
    }
    assert_no_patch(&socket, "another request overlapped the avatar upload");
    avatar.reply("204 No Content", "", "");

    let icon = next_request(&socket);
    icon.assert_image_patch("icon", TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    icon.reply("204 No Content", "", "");
    assert_eq!(
        wait_for_icon_ack(&dir, BOT_ID)["avatar_sha256"],
        bot_avatar_sha256()
    );

    let restarted = AvatarFixture::new(&socket, &dir, TOKEN);
    restarted.controller.trigger_sync(BOT_ID);
    assert_no_patch(&socket, "an acknowledged image was uploaded again");
}

#[test]
fn avatar_sync_restarts_with_only_the_unsynced_endpoint() {
    let socket = listener();
    let dir = TempDir::new();
    // A torn state file must allow both image uploads to proceed.
    fs::write(state_path(&dir), "{\"bot_user_id\":").unwrap();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    avatar.reply("204 No Content", "", "");
    let failed_icon = next_request(&socket);
    failed_icon.assert_image_patch("icon", TOKEN);
    failed_icon.reply("403 Forbidden", "", "{}");

    let state: Value = serde_json::from_slice(&fs::read(state_path(&dir)).unwrap()).unwrap();
    assert_eq!(state["avatar_sha256"], bot_avatar_sha256());
    assert_eq!(state["app_icon_sha256"], "");
    drop(sync);
    let restarted = AvatarFixture::new(&socket, &dir, TOKEN);
    restarted.controller.trigger_sync(BOT_ID);
    let retry = next_request(&socket);
    retry.assert_image_patch("icon", TOKEN);
    retry.reply("204 No Content", "", "");
    assert_eq!(
        wait_for_icon_ack(&dir, BOT_ID)["avatar_sha256"],
        bot_avatar_sha256()
    );
}

#[test]
fn avatar_sync_replaces_stale_fingerprints_after_an_asset_change() {
    let socket = listener();
    let dir = TempDir::new();
    let old_sha = "0".repeat(64);
    fs::write(
        state_path(&dir),
        json!({"bot_user_id": BOT_ID, "avatar_sha256": old_sha, "app_icon_sha256": old_sha})
            .to_string(),
    )
    .unwrap();

    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    accept_images(&socket, TOKEN);
    assert_eq!(
        wait_for_icon_ack(&dir, BOT_ID)["avatar_sha256"],
        bot_avatar_sha256()
    );
}

#[test]
fn avatar_sync_rejects_a_cross_origin_redirect_without_acknowledging_it() {
    let socket = listener();
    let redirect = listener();
    let dir = TempDir::new();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    avatar.reply(
        "307 Temporary Redirect",
        &format!(
            "Location: http://{}/redirect\r\n",
            redirect.local_addr().unwrap()
        ),
        "",
    );
    assert_no_patch(&redirect, "redirect target received an avatar request");
    let icon = next_request(&socket);
    icon.assert_image_patch("icon", TOKEN);
    icon.reply("204 No Content", "", "");
    assert_eq!(wait_for_icon_ack(&dir, BOT_ID)["avatar_sha256"], "");
}

#[test]
fn avatar_patch_retries_a_fractional_rate_limit_with_the_same_payload() {
    let socket = listener();
    let api = api_base(&socket);
    let client = thread::spawn(move || {
        patch_user_avatar_at(&api, TOKEN, bot_avatar_data_uri(), &ServiceControl::new())
    });
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    let payload = avatar.body.clone();
    let limited_at = Instant::now();
    avatar.reply("429 Too Many Requests", "", r#"{"retry_after":0.2}"#);

    let retry = next_request(&socket);
    retry.assert_image_patch("avatar", TOKEN);
    assert_eq!(retry.body, payload);
    assert!(limited_at.elapsed() >= Duration::from_millis(200));
    retry.reply("204 No Content", "", "");
    assert!(client.join().unwrap());
}

#[test]
fn avatar_patch_cancels_a_pending_retry_on_shutdown() {
    let socket = listener();
    let api = api_base(&socket);
    let control = ServiceControl::new();
    let client = {
        let control = control.clone();
        thread::spawn(move || patch_user_avatar_at(&api, TOKEN, bot_avatar_data_uri(), &control))
    };
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    avatar.reply("429 Too Many Requests", "Retry-After: 0.5\r\n", "{}");
    control.request_shutdown();
    assert_no_patch(&socket, "avatar PATCH was retried after shutdown");
    assert!(!client.join().unwrap());
}

#[test]
fn avatar_sync_honors_a_global_rate_limit_before_patching_the_icon() {
    let socket = listener();
    let dir = TempDir::new();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    avatar.reply(
        "429 Too Many Requests",
        "Retry-After: 30\r\nX-RateLimit-Global: true\r\nX-RateLimit-Scope: global\r\n",
        r#"{"retry_after":30,"global":true}"#,
    );
    assert_no_patch(&socket, "a PATCH escaped the bot-wide cooldown");
}

#[test]
fn application_icon_respects_the_description_patch_route_cooldown() {
    let socket = listener();
    let dir = TempDir::new();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);

    profile(&socket, &dir).trigger_sync();
    let description = next_request(&socket);
    description.description();
    description.reply(
        "429 Too Many Requests",
        "Retry-After: 30\r\nX-RateLimit-Bucket: application-patch\r\nX-RateLimit-Scope: user\r\n",
        r#"{"retry_after":30,"global":false}"#,
    );
    avatar.reply("204 No Content", "", "");
    assert_no_patch(
        &socket,
        "a PATCH escaped the applications/@me route cooldown",
    );
}

#[test]
fn avatar_cooldown_survives_controller_restart() {
    let socket = listener();
    let dir = TempDir::new();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    avatar.reply("429 Too Many Requests", "Retry-After: 30\r\n", "{}");
    let icon = next_request(&socket);
    icon.assert_image_patch("icon", TOKEN);
    icon.reply("204 No Content", "", "");
    assert_eq!(wait_for_icon_ack(&dir, BOT_ID)["avatar_sha256"], "");

    sync.controller.trigger_sync(BOT_ID);
    assert_no_patch(&socket, "the same controller retried during cooldown");
    drop(sync);
    let restarted = AvatarFixture::new(&socket, &dir, TOKEN);
    restarted.controller.trigger_sync(BOT_ID);
    assert_no_patch(
        &socket,
        "restarting the controller forgot the avatar cooldown",
    );
}

#[test]
fn shared_avatar_state_prevents_concurrent_syncs_for_the_same_bot() {
    let socket = listener();
    let dir = TempDir::new();
    let first_sync = AvatarFixture::new(&socket, &dir, TOKEN);
    first_sync.controller.trigger_sync(BOT_ID);
    let first = next_request(&socket);
    first.assert_image_patch("avatar", TOKEN);

    let second_sync = AvatarFixture::new(&socket, &dir, TOKEN);
    second_sync.controller.trigger_sync(BOT_ID);
    let duplicate = next_connection(&socket, QUIET_WINDOW).map(Request::read);
    if let Some(request) = duplicate {
        request.assert_image_patch("avatar", TOKEN);
        first_sync.control.request_shutdown();
        second_sync.control.request_shutdown();
        request.reply("403 Forbidden", "", "{}");
        first.reply("403 Forbidden", "", "{}");
        panic!("a second controller uploaded the avatar while the first request was in flight");
    }
    first.reply("204 No Content", "", "");
    let icon = next_request(&socket);
    icon.assert_image_patch("icon", TOKEN);
    icon.reply("204 No Content", "", "");
    wait_for_icon_ack(&dir, BOT_ID);
    assert_no_patch(
        &socket,
        "a second controller repeated an acknowledged upload",
    );
}

#[test]
fn avatar_sync_preserves_success_for_multiple_bots_in_the_same_log_dir() {
    let socket = listener();
    let dir = TempDir::new();
    let first_sync = AvatarFixture::new(&socket, &dir, TOKEN);
    first_sync.controller.trigger_sync(BOT_ID);
    accept_images(&socket, TOKEN);
    wait_for_icon_ack(&dir, BOT_ID);

    let other_token = "other-test-token";
    let other_bot = "456";
    let second_sync = AvatarFixture::new(&socket, &dir, other_token);
    second_sync.controller.trigger_sync(other_bot);
    accept_images(&socket, other_token);
    wait_for_icon_ack(&dir, other_bot);

    let restarted = AvatarFixture::new(&socket, &dir, TOKEN);
    restarted.controller.trigger_sync(BOT_ID);
    assert_no_patch(
        &socket,
        "a different bot's sync erased the first bot's acknowledgements",
    );
}

#[test]
fn avatar_sync_recovers_an_acknowledgement_after_a_failed_state_write() {
    let socket = listener();
    let dir = TempDir::new();
    let sync = AvatarFixture::new(&socket, &dir, TOKEN);
    // A directory at the destination forces rename to fail even when tests run as root.
    fs::create_dir(state_path(&dir)).unwrap();
    sync.controller.trigger_sync(BOT_ID);
    let avatar = next_request(&socket);
    avatar.assert_image_patch("avatar", TOKEN);
    avatar.reply("204 No Content", "", "");
    let icon = next_request(&socket);
    icon.assert_image_patch("icon", TOKEN);
    // The icon request follows the attempted avatar state write, so the path can recover now.
    fs::remove_dir(state_path(&dir)).unwrap();
    icon.reply("403 Forbidden", "", "{}");

    let deadline = Instant::now() + TIMEOUT;
    let retry = loop {
        sync.controller.trigger_sync(BOT_ID);
        if let Some(stream) = next_connection(&socket, Duration::from_millis(50)) {
            break Request::read(stream);
        }
        assert!(Instant::now() < deadline, "the subsequent sync never ran");
    };
    retry.assert_image_patch("icon", TOKEN);
    retry.reply("403 Forbidden", "", "{}");

    let deadline = Instant::now() + QUIET_WINDOW;
    loop {
        if let Ok(bytes) = fs::read(state_path(&dir)) {
            let state: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(state["avatar_sha256"], bot_avatar_sha256());
            break;
        }
        assert!(
            Instant::now() < deadline,
            "a later sync did not persist the acknowledged avatar after storage recovered"
        );
        thread::sleep(Duration::from_millis(10));
    }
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
            .env("NC2000_DISABLE_REFUGE_SYNC", "1")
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

    let mut description: Option<String> = None;
    let mut saw_avatar = false;
    let mut saw_icon = false;
    for _ in 0..3 {
        let patch = next_request(&http);
        assert_eq!(patch.authorization, format!("Bot {TOKEN}"));
        let payload: Value = serde_json::from_slice(&patch.body).unwrap();
        assert_eq!(payload.as_object().unwrap().len(), 1);
        match patch.start.trim_end() {
            "PATCH /api/v10/users/@me HTTP/1.1" => {
                patch.assert_image_patch("avatar", TOKEN);
                saw_avatar = true;
            }
            "PATCH /api/v10/applications/@me HTTP/1.1" => {
                if let Some(desc) = payload.get("description").and_then(Value::as_str) {
                    description = Some(desc.to_owned());
                } else {
                    patch.assert_image_patch("icon", TOKEN);
                    saw_icon = true;
                }
            }
            other => panic!("unexpected startup request: {other}"),
        }
        patch.reply("200 OK", "", "{}");
    }
    let description = description.expect("missing profile description PATCH");
    assert!(saw_avatar, "missing user avatar PATCH");
    assert!(saw_icon, "missing application icon PATCH");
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

#[test]
fn worker_refreshes_status_and_discord_when_a_refuge_snapshot_arrives_after_ready() {
    let http = listener();
    let gateway = listener();
    let sheet = listener();
    let dir = TempDir::new();
    let logs = dir.path().join("logs");
    record_match(&logs, "castle", "Opponent", "WIN");
    let castle_path = logs.join("castle/matches.jsonl");
    let castle_before = fs::read(&castle_path).unwrap();
    let config = dir.path().join("bot.json");
    fs::write(
        &config,
        json!({
            "log_dir": logs,
            "refuge_sheet_csv_url": format!("http://{}/export", sheet.local_addr().unwrap()),
            "discord": {"token": TOKEN, "refuge_url": REFUGE},
        })
        .to_string(),
    )
    .unwrap();
    let mut worker = Worker(
        Command::new(env!("CARGO_BIN_EXE_nc2000-bot"))
            .env_clear()
            .env("NC2000_DISABLE_AUTO_UPDATE", "1")
            .env("NC2000_REFUGE_SYNC_INITIAL_DELAY_SECS", "0")
            .env("NC2000_PROFILE_REFRESH_SECS", "3600")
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

    let download = next_request(&sheet);
    assert_eq!(download.start.trim_end(), "GET /export HTTP/1.1");
    let mut ws =
        accept(next_connection(&gateway, TIMEOUT).expect("missing Gateway connection")).unwrap();
    send(
        &mut ws,
        json!({"op": 10, "d": {"heartbeat_interval": 10000}}),
    );
    read_opcode(&mut ws, 2);
    send(
        &mut ws,
        json!({"op": 0, "t": "READY", "s": 1, "d": {"user": {"id": BOT_ID}}}),
    );
    let mut baseline = None;
    for _ in 0..3 {
        let patch = next_request(&http);
        let payload: Value = serde_json::from_slice(&patch.body).unwrap();
        if payload.get("description").is_some() {
            baseline = Some(patch.description());
        }
        patch.reply("200 OK", "", "{}");
    }
    assert!(baseline.unwrap().contains("1勝0敗"));

    let csv = format!(
        "\u{feff}Timestamp,winner,log\r\n{},PLAYER,\"line 1\r\nline 2\"",
        utc_now_iso()
    );
    download.reply("200 OK", "Content-Type: text/csv\r\n", &csv);
    let updated_profile = next_request(&http);
    assert!(updated_profile.description().contains("1勝1敗"));
    updated_profile.reply("200 OK", "", "{}");

    let deadline = Instant::now() + TIMEOUT;
    let status: Value = loop {
        if let Ok(raw) = fs::read(logs.join("status.json")) {
            let status: Value = serde_json::from_slice(&raw).unwrap();
            if status["recent_7d_stats"]["losses"] == 1 {
                break status;
            }
        }
        assert!(Instant::now() < deadline, "status missed the Refuge update");
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(status["recent_7d_stats"]["label"], "1勝1敗");
    assert_eq!(status["refuge_sync"]["row_count"], 1);
    assert_eq!(
        fs::read(logs.join("refuge/matches.csv")).unwrap(),
        csv.as_bytes()
    );
    assert_eq!(fs::read(castle_path).unwrap(), castle_before);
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
