//! Native Rust Discord Gateway v10 client + direct in-process Castle launcher.
//!
//! Replaces the Node.js `pbs-discord-bot.thin.js` adapter completely: zero Node.js,
//! zero `npm install ws`, zero subprocess NDJSON contract drift.

use std::io::ErrorKind;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{connect, Message, WebSocket};
use url::Url;

use crate::assets::{os_entropy_u64, presence_label, utc_now_iso, BINARY_VERSION};
use crate::castle::{self, resolve_room_url, url_with_action, CastleArgs};
use crate::config::DiscordConfig;
use crate::logger::safe_eprintln;
use crate::runtime::ServiceControl;

const DEFAULT_GATEWAY_URL: &str = "wss://gateway.discord.gg";
const DISCORD_REST_TIMEOUT_SECS: u64 = 10;
const DISCORD_REST_MAX_ATTEMPTS: usize = 3;
const RECONNECT_BASE_MS: u64 = 5_000;
const RECONNECT_MAX_MS: u64 = 60_000;
const MAX_INFLIGHT_REPLIES: usize = 4;
const HELLO_TIMEOUT: Duration = Duration::from_secs(15);
const READY_TIMEOUT: Duration = Duration::from_secs(30);
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

/// Discord Gateway close codes that indicate unrecoverable auth/config errors.
pub fn is_fatal_close_code(code: u16) -> bool {
    matches!(code, 4004 | 4010 | 4011 | 4012 | 4013 | 4014)
}

/// Close codes after which the session cannot be resumed and must fresh-IDENTIFY.
pub fn is_non_resumable_close_code(code: u16) -> bool {
    matches!(code, 1000 | 1001 | 4007 | 4009)
}

/// Preserve any server-supplied routing query parameters (e.g., `region=...`) on
/// `resume_gateway_url` while enforcing `v=10` and `encoding=json`.
pub fn gateway_url_with_params(base_url: Option<&str>) -> String {
    let raw = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_GATEWAY_URL);
    match Url::parse(raw) {
        Ok(mut u) => {
            let preserved: Vec<(String, String)> = u
                .query_pairs()
                .filter(|(k, _)| k != "v" && k != "encoding")
                .map(|(k, v)| (k.into_owned(), v.into_owned()))
                .collect();
            {
                let mut pairs = u.query_pairs_mut();
                pairs.clear();
                for (k, v) in preserved {
                    pairs.append_pair(&k, &v);
                }
                pairs.append_pair("v", "10");
                pairs.append_pair("encoding", "json");
            }
            u.to_string()
        }
        Err(_) => format!("{DEFAULT_GATEWAY_URL}/?v=10&encoding=json"),
    }
}

pub fn room_title_link(room: &str) -> String {
    match resolve_room_url(room).and_then(|(base, _)| url_with_action(&base, "TITLE")) {
        Ok(url) => url,
        Err(_) => "http://psense.lib.net/PBS/_/K/PS.cgi?ACTION=TITLE".to_string(),
    }
}

/// Check whether a Discord `MESSAGE_CREATE` payload is a direct challenge `@mention`
/// for `bot_user_id` from a non-bot user.
pub fn is_challenge_mention(msg: &Value, bot_user_id: &str) -> bool {
    if bot_user_id.is_empty() {
        return false;
    }
    if let Some(author) = msg.get("author") {
        if author.get("id").and_then(Value::as_str) == Some(bot_user_id) {
            return false;
        }
        if author.get("bot").and_then(Value::as_bool) == Some(true) {
            return false;
        }
    }
    // Prefer Discord's parsed `mentions` array so code-quoted `<@id>` does not trigger.
    if let Some(arr) = msg.get("mentions").and_then(Value::as_array) {
        return arr
            .iter()
            .any(|u| u.get("id").and_then(Value::as_str) == Some(bot_user_id));
    }
    let content = msg.get("content").and_then(Value::as_str).unwrap_or("");
    let p1 = format!("<@{bot_user_id}>");
    let p2 = format!("<@!{bot_user_id}>");
    content.contains(&p1) || content.contains(&p2)
}

fn log_line(msg: &str) {
    safe_eprintln(&format!("[discord {}] {msg}", utc_now_iso()));
}

fn set_ws_timeouts(
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    read_timeout: Duration,
    write_timeout: Duration,
) {
    match ws.get_mut() {
        MaybeTlsStream::Plain(stream) => {
            let _ = stream.set_read_timeout(Some(read_timeout));
            let _ = stream.set_write_timeout(Some(write_timeout));
        }
        MaybeTlsStream::Rustls(stream) => {
            let _ = stream.get_mut().set_read_timeout(Some(read_timeout));
            let _ = stream.get_mut().set_write_timeout(Some(write_timeout));
        }
        _ => {}
    }
}

fn send_ws_json(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, payload: &Value) -> bool {
    match ws.send(Message::Text(payload.to_string())) {
        Ok(()) => true,
        Err(e) => {
            log_line(&format!("gateway send error: {e}"));
            false
        }
    }
}

pub fn send_channel_message(
    token: &str,
    channel_id: &str,
    content: &str,
    reply_to_message_id: Option<&str>,
    control: &ServiceControl,
) -> bool {
    let mut body = json!({
        "content": content,
        "allowed_mentions": { "parse": ["users"], "replied_user": true },
    });
    if let Some(reply_id) = reply_to_message_id.filter(|s| !s.is_empty()) {
        body["message_reference"] = json!({
            "message_id": reply_id,
            "fail_if_not_exists": false,
        });
    }
    let payload = body.to_string();
    let url = format!("https://discord.com/api/v10/channels/{channel_id}/messages");
    let ua = format!("nc2000-bot (https://github.com/puniu3/nc2000-engine, {BINARY_VERSION})");

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(DISCORD_REST_TIMEOUT_SECS))
        .build();

    for attempt in 1..=DISCORD_REST_MAX_ATTEMPTS {
        let req = agent
            .post(&url)
            .set("Authorization", &format!("Bot {token}"))
            .set("Content-Type", "application/json")
            .set("User-Agent", &ua);

        match req.send_string(&payload) {
            Ok(resp) => {
                if (200..300).contains(&resp.status()) {
                    return true;
                }
                log_line(&format!("Discord REST unexpected status {}", resp.status()));
                return false;
            }
            Err(ureq::Error::Status(status, resp)) => {
                let hdr_retry = resp.header("retry-after").map(str::to_string);
                let text = resp.into_string().unwrap_or_default();
                if status == 429 && attempt < DISCORD_REST_MAX_ATTEMPTS {
                    let mut retry_ms: u64 = 1000;
                    if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                        if let Some(sec) = parsed.get("retry_after").and_then(Value::as_f64) {
                            if sec.is_finite() && sec > 0.0 {
                                retry_ms = (sec * 1000.0).ceil() as u64;
                            }
                        }
                    } else if let Some(h) = hdr_retry.and_then(|s| s.parse::<f64>().ok()) {
                        if h.is_finite() && h > 0.0 {
                            retry_ms = (h * 1000.0).ceil() as u64;
                        }
                    }
                    retry_ms = retry_ms.clamp(100, 120_000);
                    log_line(&format!(
                        "Discord REST 429 rate-limited; retrying in {retry_ms}ms (attempt {attempt}/{DISCORD_REST_MAX_ATTEMPTS})"
                    ));
                    if !control.sleep_interruptible(Duration::from_millis(retry_ms)) {
                        return false;
                    }
                    continue;
                }
                if status >= 500 && attempt < DISCORD_REST_MAX_ATTEMPTS {
                    log_line(&format!(
                        "Discord REST POST {status}; retrying (attempt {attempt}/{DISCORD_REST_MAX_ATTEMPTS})"
                    ));
                    if !control.sleep_interruptible(Duration::from_millis(500 * attempt as u64)) {
                        return false;
                    }
                    continue;
                }
                let snippet: String = text.chars().take(200).collect();
                log_line(&format!("Discord REST POST failed ({status}): {snippet}"));
                return false;
            }
            Err(ureq::Error::Transport(err)) => {
                log_line(&format!(
                    "Discord REST transport error (attempt {attempt}/{DISCORD_REST_MAX_ATTEMPTS}): {err}"
                ));
                if attempt < DISCORD_REST_MAX_ATTEMPTS {
                    if !control.sleep_interruptible(Duration::from_millis(500 * attempt as u64)) {
                        return false;
                    }
                    continue;
                }
                return false;
            }
        }
    }
    false
}

fn spawn_bounded_reply(
    inflight: &Arc<AtomicUsize>,
    token: String,
    channel_id: String,
    text: &'static str,
    reply_id: Option<String>,
    control: ServiceControl,
) {
    let prev = inflight.fetch_add(1, Ordering::SeqCst);
    if prev >= MAX_INFLIGHT_REPLIES {
        inflight.fetch_sub(1, Ordering::SeqCst);
        return;
    }
    let counter = Arc::clone(inflight);
    let _ = std::thread::Builder::new()
        .name("discord-reply".to_string())
        .spawn(move || {
            struct Guard(Arc<AtomicUsize>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let _g = Guard(counter);
            send_channel_message(&token, &channel_id, text, reply_id.as_deref(), &control);
        })
        .map_err(|_| {
            inflight.fetch_sub(1, Ordering::SeqCst);
        });
}

/// Long-running Discord Gateway v10 service loop.
/// Automatically reconnects with exponential backoff until `control.is_shutdown()`
/// or a fatal Discord auth/intent close code occurs.
pub fn run_service(cfg: DiscordConfig, log_dir: PathBuf, control: ServiceControl) {
    let mut bot_user_id: Option<String> = None;
    let mut session_id: Option<String> = None;
    let mut resume_gateway_url: Option<String> = None;
    let mut last_seq: Option<u64> = None;
    let mut consecutive_resume_failures: u32 = 0;
    let mut reconnect_delay_ms = RECONNECT_BASE_MS;

    let match_busy = Arc::new(AtomicBool::new(false));
    let inflight_replies = Arc::new(AtomicUsize::new(0));
    let mut match_thread: Option<std::thread::JoinHandle<()>> = None;

    while !control.is_shutdown() {
        control.set_discord_connected(false);
        let can_resume = session_id.is_some() && last_seq.is_some();
        let ws_url = gateway_url_with_params(if can_resume {
            resume_gateway_url.as_deref()
        } else {
            None
        });

        let (mut ws, _) = match connect(&ws_url) {
            Ok(pair) => pair,
            Err(e) => {
                if can_resume {
                    log_line(&format!(
                        "resume gateway connect failed ({e}); clearing resume session and retrying fresh in {}ms",
                        reconnect_delay_ms
                    ));
                    session_id = None;
                    resume_gateway_url = None;
                    last_seq = None;
                    consecutive_resume_failures = 0;
                } else {
                    log_line(&format!(
                        "gateway connect failed ({e}); retrying in {}ms",
                        reconnect_delay_ms
                    ));
                }
                if !control.sleep_interruptible(Duration::from_millis(reconnect_delay_ms)) {
                    break;
                }
                reconnect_delay_ms = (reconnect_delay_ms * 2).min(RECONNECT_MAX_MS);
                continue;
            }
        };
        set_ws_timeouts(&mut ws, Duration::from_millis(200), WS_WRITE_TIMEOUT);

        let conn_started = Instant::now();
        let mut hello_received = false;
        let mut handshake_sent_at: Option<Instant> = None;
        let mut session_ready = false;
        let mut heartbeat_interval: Option<Duration> = None;
        let mut next_heartbeat_at: Option<Instant> = None;
        let mut heartbeat_acked = true;
        let mut fatal_close = false;

        'conn: loop {
            // Reap finished Castle match thread if done.
            if let Some(ref handle) = match_thread {
                if handle.is_finished() {
                    if let Some(h) = match_thread.take() {
                        let _ = h.join();
                    }
                }
            }

            if control.is_shutdown() {
                let _ = ws.close(Some(tungstenite::protocol::CloseFrame {
                    code: tungstenite::protocol::frame::coding::CloseCode::Normal,
                    reason: "shutdown".into(),
                }));
                break 'conn;
            }

            if !hello_received && conn_started.elapsed() >= HELLO_TIMEOUT {
                log_line("gateway HELLO timed out; reconnecting");
                let _ = ws.close(None);
                break 'conn;
            }
            if hello_received && !session_ready {
                if let Some(sent_at) = handshake_sent_at {
                    if sent_at.elapsed() >= READY_TIMEOUT {
                        log_line("gateway READY/RESUMED timed out; reconnecting");
                        let _ = ws.close(None);
                        break 'conn;
                    }
                }
            }

            // Heartbeat timer check
            if let (Some(interval), Some(due)) = (heartbeat_interval, next_heartbeat_at) {
                if Instant::now() >= due {
                    if !heartbeat_acked {
                        log_line("gateway heartbeat ACK missed; reconnecting");
                        let _ = ws.close(None);
                        break 'conn;
                    }
                    heartbeat_acked = false;
                    let d = last_seq.map(Value::from).unwrap_or(Value::Null);
                    if !send_ws_json(&mut ws, &json!({ "op": 1, "d": d })) {
                        break 'conn;
                    }
                    next_heartbeat_at = Some(Instant::now() + interval);
                }
            }

            match ws.read() {
                Ok(Message::Text(text)) => {
                    let Ok(pkt) = serde_json::from_str::<Value>(&text) else {
                        continue;
                    };
                    if let Some(s) = pkt.get("s").and_then(Value::as_u64) {
                        last_seq = Some(s);
                    }
                    let op = pkt.get("op").and_then(Value::as_u64).unwrap_or(u64::MAX);
                    match op {
                        10 => {
                            hello_received = true;
                            let ms = pkt
                                .get("d")
                                .and_then(|d| d.get("heartbeat_interval"))
                                .and_then(Value::as_u64)
                                .unwrap_or(41_250)
                                .max(1_000);
                            let interval = Duration::from_millis(ms);
                            let jitter_ms = (os_entropy_u64() % ms).max(1_000);
                            heartbeat_interval = Some(interval);
                            heartbeat_acked = true;
                            next_heartbeat_at =
                                Some(Instant::now() + Duration::from_millis(jitter_ms));

                            if let (Some(sid), Some(seq)) = (session_id.as_deref(), last_seq) {
                                log_line(&format!("sending RESUME (session={sid}, seq={seq})"));
                                let resume_pkt = json!({
                                    "op": 6,
                                    "d": {
                                        "token": cfg.token,
                                        "session_id": sid,
                                        "seq": seq,
                                    }
                                });
                                if !send_ws_json(&mut ws, &resume_pkt) {
                                    break 'conn;
                                }
                                handshake_sent_at = Some(Instant::now());
                            } else {
                                // GUILD_MESSAGES (1 << 9) delivers `msg.mentions` for direct @mentions
                                // without requiring privileged MESSAGE_CONTENT intent.
                                let identify_pkt = json!({
                                    "op": 2,
                                    "d": {
                                        "token": cfg.token,
                                        "intents": 1 << 9,
                                        "properties": {
                                            "os": std::env::consts::OS,
                                            "browser": "nc2000-bot",
                                            "device": "nc2000-bot",
                                        },
                                        "presence": {
                                            "since": Value::Null,
                                            "activities": [{
                                                "name": presence_label(),
                                                "type": 0
                                            }],
                                            "status": "online",
                                            "afk": false
                                        }
                                    }
                                });
                                if !send_ws_json(&mut ws, &identify_pkt) {
                                    break 'conn;
                                }
                                handshake_sent_at = Some(Instant::now());
                            }
                        }
                        11 => {
                            heartbeat_acked = true;
                        }
                        1 => {
                            let d = last_seq.map(Value::from).unwrap_or(Value::Null);
                            if !send_ws_json(&mut ws, &json!({ "op": 1, "d": d })) {
                                break 'conn;
                            }
                        }
                        7 => {
                            log_line("gateway requested RESUME reconnect (op 7)");
                            let _ = ws.close(Some(tungstenite::protocol::CloseFrame {
                                code: tungstenite::protocol::frame::coding::CloseCode::Library(4000),
                                reason: "reconnect".into(),
                            }));
                            break 'conn;
                        }
                        9 => {
                            let resumable = pkt.get("d").and_then(Value::as_bool).unwrap_or(false);
                            log_line(&format!("gateway INVALID_SESSION (resumable={resumable})"));
                            if !resumable {
                                session_id = None;
                                resume_gateway_url = None;
                                last_seq = None;
                                consecutive_resume_failures = 0;
                            }
                            let _ = ws.close(None);
                            break 'conn;
                        }
                        0 => {
                            let ev = pkt.get("t").and_then(Value::as_str).unwrap_or("");
                            if ev == "READY" {
                                session_ready = true;
                                consecutive_resume_failures = 0;
                                reconnect_delay_ms = RECONNECT_BASE_MS;
                                control.set_discord_connected(true);
                                bot_user_id = pkt
                                    .get("d")
                                    .and_then(|d| d.get("user"))
                                    .and_then(|u| u.get("id"))
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                                session_id = pkt
                                    .get("d")
                                    .and_then(|d| d.get("session_id"))
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                                resume_gateway_url = pkt
                                    .get("d")
                                    .and_then(|d| d.get("resume_gateway_url"))
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                                let uname = pkt
                                    .get("d")
                                    .and_then(|d| d.get("user"))
                                    .and_then(|u| u.get("username"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("Bot");
                                log_line(&format!(
                                    "READY as {uname} (id={}) channel={} room={} presence=\"{}\"",
                                    bot_user_id.as_deref().unwrap_or("?"),
                                    cfg.channel_id,
                                    cfg.room,
                                    presence_label()
                                ));
                            } else if ev == "RESUMED" {
                                session_ready = true;
                                consecutive_resume_failures = 0;
                                reconnect_delay_ms = RECONNECT_BASE_MS;
                                control.set_discord_connected(true);
                                log_line("gateway session RESUMED");
                            } else if ev == "MESSAGE_CREATE" {
                                if let (Some(msg), Some(uid)) =
                                    (pkt.get("d"), bot_user_id.as_deref())
                                {
                                    handle_message_create(
                                        msg,
                                        uid,
                                        &cfg,
                                        &log_dir,
                                        &control,
                                        &match_busy,
                                        &inflight_replies,
                                        &mut match_thread,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Ok(Message::Ping(payload)) => {
                    if let Err(e) = ws.send(Message::Pong(payload)) {
                        log_line(&format!("gateway pong send error ({e}); reconnecting"));
                        break 'conn;
                    }
                }
                Ok(Message::Close(frame)) => {
                    let (code, reason) = frame
                        .map(|f| (u16::from(f.code), f.reason.into_owned()))
                        .unwrap_or((1000, String::new()));
                    log_line(&format!(
                        "gateway closed (code={code}{})",
                        if reason.is_empty() {
                            String::new()
                        } else {
                            format!(", reason={reason}")
                        }
                    ));
                    if is_fatal_close_code(code) {
                        log_line(&format!(
                            "FATAL Discord close code {code} (Discord Token または Intent 設定を確認してください)。Discord サービスを停止します。"
                        ));
                        control.set_discord_fatal();
                        if matches!(code, 4010..=4014) {
                            control.mark_unhealthy();
                        }
                        fatal_close = true;
                    } else if is_non_resumable_close_code(code) {
                        session_id = None;
                        resume_gateway_url = None;
                        last_seq = None;
                        consecutive_resume_failures = 0;
                    }
                    break 'conn;
                }
                Ok(_) => {}
                Err(tungstenite::Error::Io(ref e))
                    if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(e) => {
                    log_line(&format!("gateway read error ({e}); reconnecting"));
                    break 'conn;
                }
            }
        }

        control.set_discord_connected(false);
        if fatal_close || control.is_shutdown() {
            break;
        }
        if can_resume && !session_ready && session_id.is_some() {
            consecutive_resume_failures += 1;
            if consecutive_resume_failures >= 2 {
                log_line(
                    "gateway RESUME failed repeatedly before RESUMED; dropping session for fresh IDENTIFY",
                );
                session_id = None;
                resume_gateway_url = None;
                last_seq = None;
                consecutive_resume_failures = 0;
            }
        }
        if !control.sleep_interruptible(Duration::from_millis(reconnect_delay_ms)) {
            break;
        }
        reconnect_delay_ms = (reconnect_delay_ms * 2).min(RECONNECT_MAX_MS);
    }

    if let Some(h) = match_thread.take() {
        let _ = h.join();
    }
    log_line("discord service stopped");
}

#[allow(clippy::too_many_arguments)]
fn handle_message_create(
    msg: &Value,
    bot_user_id: &str,
    cfg: &DiscordConfig,
    log_dir: &PathBuf,
    control: &ServiceControl,
    match_busy: &Arc<AtomicBool>,
    inflight_replies: &Arc<AtomicUsize>,
    match_thread: &mut Option<std::thread::JoinHandle<()>>,
) {
    let ch = msg.get("channel_id").and_then(Value::as_str).unwrap_or("");
    if ch != cfg.channel_id {
        return;
    }
    if !is_challenge_mention(msg, bot_user_id) {
        return;
    }
    let reply_id = msg.get("id").and_then(Value::as_str).map(str::to_string);

    // Acquire MatchGuard BEFORE re-checking `is_draining()` to close the TOCTOU window
    // between mention arrival and drain acknowledgement.
    let match_guard = control.enter_match();
    if control.is_draining() {
        drop(match_guard);
        spawn_bounded_reply(
            inflight_replies,
            cfg.token.clone(),
            cfg.channel_id.clone(),
            "アップデート準備中です。数十秒後にまたお声がけください！",
            reply_id,
            control.clone(),
        );
        return;
    }

    if match_busy
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        drop(match_guard);
        spawn_bounded_reply(
            inflight_replies,
            cfg.token.clone(),
            cfg.channel_id.clone(),
            "現在対戦中です。終了後にまたお声がけください！",
            reply_id,
            control.clone(),
        );
        return;
    }

    if let Some(prev) = match_thread.take() {
        let _ = prev.join();
    }

    let busy_flag = Arc::clone(match_busy);
    let cfg_clone = cfg.clone();
    let log_dir_clone = log_dir.clone();
    let ctrl_clone = control.clone();

    log_line(&format!("launching Castle match (room={})", cfg.room));
    let spawn_res = std::thread::Builder::new()
        .name("castle-match".to_string())
        .spawn(move || {
            struct BusyReset(Arc<AtomicBool>);
            impl Drop for BusyReset {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::SeqCst);
                }
            }
            let _busy_reset = BusyReset(busy_flag);
            let _match_guard = match_guard;

            let args = CastleArgs {
                room: cfg_clone.room.clone(),
                name: cfg_clone.pbs_name.clone(),
                pass: cfg_clone.pbs_pass.clone(),
                msg: cfg_clone.pbs_msg.clone(),
                mode: "host".to_string(),
                team: "pool:random".to_string(),
                pool: None,
                team_dir: cfg_clone
                    .team_dir
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                iters: None,
                preview_iters: None,
                seed: None,
                poll_ms: 2500,
                host_timeout_sec: cfg_clone.host_timeout_sec,
                games: 1,
                tlimit: 0,
                lturn: 0,
                no_human_delay: false,
                random: false,
                events_stdout: false,
                log_dir: Some(log_dir_clone.to_string_lossy().into_owned()),
                belief_prior: None,
                pick_prior: None,
                quiet: false,
            };

            let mut replied = false;
            let shutdown_ctrl = ctrl_clone.clone();
            let run_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                castle::run_with_hooks(
                    args,
                    move || shutdown_ctrl.is_shutdown(),
                    |status, reason, room_url| {
                        if replied {
                            return;
                        }
                        replied = true;
                        log_line(&format!(
                            "Castle entry_status={status} reason={}",
                            reason.unwrap_or("none")
                        ));
                        let text = if status == "success" {
                            format!("{}\n{}", cfg_clone.greet_text, room_title_link(room_url))
                        } else {
                            "現在部屋が利用できません".to_string()
                        };
                        send_channel_message(
                            &cfg_clone.token,
                            &cfg_clone.channel_id,
                            &text,
                            reply_id.as_deref(),
                            &ctrl_clone,
                        );
                    },
                )
            }));

            match run_outcome {
                Ok(Ok(())) => {}
                Ok(Err(err)) => log_line(&format!("Castle match error: {err}")),
                Err(_) => log_line("Castle match panicked (isolated cleanly)"),
            }

            if !replied && !ctrl_clone.is_shutdown() {
                send_channel_message(
                    &cfg_clone.token,
                    &cfg_clone.channel_id,
                    "現在部屋が利用できません",
                    reply_id.as_deref(),
                    &ctrl_clone,
                );
            }
        });

    match spawn_res {
        Ok(handle) => {
            *match_thread = Some(handle);
        }
        Err(e) => {
            match_busy.store(false, Ordering::SeqCst);
            log_line(&format!("failed to spawn Castle match thread: {e}"));
        }
    }
}
