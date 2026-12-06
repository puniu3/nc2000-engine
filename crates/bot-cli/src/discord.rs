//! Native Rust Discord Gateway v10 client + direct in-process Castle launcher.
//!
//! Replaces the Node.js `pbs-discord-bot.thin.js` adapter completely: zero Node.js,
//! zero `npm install ws`, zero subprocess NDJSON contract drift.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::cell::Cell;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use nc2000_bot::compiled_preview;
use serde_json::{json, Value};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{connect, Message, WebSocket};
use url::Url;

use crate::assets::{
    bot_avatar_data_uri, bot_avatar_sha256, os_entropy_u64, sha256_hex, short_git_sha,
    short_policy_label, utc_now_iso, utc_now_unix, BINARY_VERSION, BOT_DISPLAY_NAME,
};
use crate::castle::{self, resolve_room_url, url_with_action, CastleArgs};
use crate::config::DiscordConfig;
use crate::logger::{safe_eprintln, write_text_atomic};
use crate::runtime::ServiceControl;
use crate::stats::{collect_recent_human_stats, RecentMatchStats};

const DEFAULT_GATEWAY_URL: &str = "wss://gateway.discord.gg";
const DEFAULT_API_BASE: &str = "https://discord.com/api/v10";
/// Non-privileged intents: `GUILDS` (1 << 0) for managed bot role discovery via
/// `GUILD_CREATE` / `GUILD_ROLE_*` and `GUILD_MESSAGES` (1 << 9) for `MESSAGE_CREATE`.
pub const DISCORD_GATEWAY_INTENTS: u64 = (1 << 0) | (1 << 9);
/// Discord message flag `SUPPRESS_NOTIFICATIONS` (1 << 12) for silent channel notices.
pub const DISCORD_MSG_FLAG_SUPPRESS_NOTIFICATIONS: u64 = 1 << 12;
/// Discord Application description ("About Me") maximum length.
pub const DISCORD_APP_DESCRIPTION_MAX_CHARS: usize = 400;
const DISCORD_REST_TIMEOUT_SECS: u64 = 10;
const DISCORD_REST_ROLES_TIMEOUT_SECS: u64 = 5;
const DISCORD_REST_ROLES_RETRY_COOLDOWN_SECS: u64 = 60;
const DISCORD_REST_MAX_ATTEMPTS: usize = 3;
const DISCORD_NOTICE_TIMEOUT_SECS: u64 = 5;
const DISCORD_NOTICE_MAX_ATTEMPTS: usize = 2;
const DISCORD_NOTICE_POST_RETRY_CAP_MS: u64 = 5_000;
const DISCORD_NOTICE_DELETE_RETRY_CAP_MS: u64 = 3_000;
const DISCORD_PROFILE_TIMEOUT_SECS: u64 = 5;
const DISCORD_PROFILE_MAX_ATTEMPTS: usize = 2;
const DISCORD_PROFILE_RETRY_CAP_MS: u64 = 5_000;
const DEFAULT_PROFILE_REFRESH_SECS: u64 = 900; // 15 minutes
const RECONNECT_BASE_MS: u64 = 5_000;
const RECONNECT_MAX_MS: u64 = 60_000;
const MAX_INFLIGHT_REPLIES: usize = 4;
const MAX_INFLIGHT_NOTICES: usize = 4;
const MAX_INFLIGHT_NOTICE_CLEANUPS: usize = 4;
const HELLO_TIMEOUT: Duration = Duration::from_secs(15);
const READY_TIMEOUT: Duration = Duration::from_secs(30);
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

fn profile_refresh_interval() -> Duration {
    let secs = std::env::var("NC2000_PROFILE_REFRESH_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|s| s.max(5))
        .unwrap_or(DEFAULT_PROFILE_REFRESH_SECS);
    Duration::from_secs(secs)
}

/// Live bot availability state reflected via Discord Gateway Custom Status (`type: 4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresenceState {
    Idle,
    InMatch,
    Draining,
}

/// Format the Custom Status text for a given [`PresenceState`].
pub fn format_presence_state(state: PresenceState) -> String {
    let policy = short_policy_label();
    let suffix = match state {
        PresenceState::Idle => "待機中",
        PresenceState::InMatch => "対戦中",
        PresenceState::Draining => "アップデート準備中",
    };
    format!("{BOT_DISPLAY_NAME} {policy} | {suffix}")
}

/// Build the Discord Gateway presence object (`IDENTIFY.d.presence` / `op 3 PRESENCE_UPDATE`).
pub fn presence_payload(state: PresenceState) -> Value {
    let status = match state {
        PresenceState::Idle => "online",
        PresenceState::InMatch => "dnd",
        PresenceState::Draining => "idle",
    };
    let label = format_presence_state(state);
    json!({
        "since": Value::Null,
        "activities": [{
            "name": label,
            "type": 4,
            "state": label,
        }],
        "status": status,
        "afk": false
    })
}

fn current_presence_state(match_busy: &AtomicBool, control: &ServiceControl) -> PresenceState {
    if match_busy.load(Ordering::SeqCst) {
        PresenceState::InMatch
    } else if control.is_draining() {
        PresenceState::Draining
    } else {
        PresenceState::Idle
    }
}

/// Render the minimal 3-line Bot Profile ("About Me" / Application `description`) text.
pub fn format_bot_profile_description(stats: &RecentMatchStats, refuge_url: &str) -> String {
    format_bot_profile_description_with(
        compiled_preview::POLICY_EPOCH,
        short_git_sha(),
        stats,
        refuge_url,
    )
}

/// Deterministic variant of [`format_bot_profile_description`] with explicit metadata.
pub fn format_bot_profile_description_with(
    policy_epoch: &str,
    short_sha: &str,
    stats: &RecentMatchStats,
    refuge_url: &str,
) -> String {
    let short_policy = policy_epoch.strip_prefix("policy-").unwrap_or(policy_epoch);
    let mut text = format!(
        "{BOT_DISPLAY_NAME} {short_policy}({short_sha})\n直近7日の戦績: {}",
        stats.format_ja()
    );
    let url = refuge_url.trim();
    if !url.is_empty() {
        let refuge_line = format!("\n避難所: {url}");
        if text.chars().count() + refuge_line.chars().count() <= DISCORD_APP_DESCRIPTION_MAX_CHARS {
            text.push_str(&refuge_line);
        }
    }
    if text.chars().count() > DISCORD_APP_DESCRIPTION_MAX_CHARS {
        text.chars().take(DISCORD_APP_DESCRIPTION_MAX_CHARS).collect()
    } else {
        text
    }
}

fn discord_api_base() -> String {
    std::env::var("NC2000_DISCORD_API_BASE")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_API_BASE.to_string())
}

/// Validate a Discord Snowflake ID (1..=25 ASCII digits) before interpolating it
/// into REST API paths.
pub fn is_valid_discord_snowflake(id: &str) -> bool {
    !id.is_empty() && id.len() <= 25 && id.bytes().all(|b| b.is_ascii_digit())
}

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

/// Reasons a Discord challenge mention or active Castle match triggers a Refuge
/// fallback reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefugeFallbackKind {
    Draining,
    MatchBusy,
    RoomUnavailable,
    MidMatchError,
}

/// Outcome of a Castle match run for post-run Discord follow-up decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostRunOutcome<'a> {
    Completed(Option<&'a str>),
    Error,
    Panicked,
}

/// Format a minimal Japanese fallback message directing the user to the Refuge.
pub fn format_refuge_fallback(kind: RefugeFallbackKind, refuge_url: &str) -> String {
    let lead = match kind {
        RefugeFallbackKind::Draining => "アップデート準備中です。避難所をご利用ください。",
        RefugeFallbackKind::MatchBusy => "現在対戦中です。避難所をご利用ください。",
        RefugeFallbackKind::RoomUnavailable => "現在部屋が利用できません。避難所をご利用ください。",
        RefugeFallbackKind::MidMatchError => "対戦中にエラーが発生しました。避難所をご利用ください。",
    };
    let url = refuge_url.trim();
    if url.is_empty() {
        lead.to_string()
    } else {
        format!("{lead}\n{url}")
    }
}

/// Format the temporary silent in-match Refuge notice posted once the opponent
/// has joined the Castle room. Returns `None` when `refuge_url` is blank.
pub fn format_refuge_busy_notice(refuge_url: &str) -> Option<String> {
    let url = refuge_url.trim();
    if url.is_empty() {
        return None;
    }
    Some(format!(
        "現在対戦中です。別卓で対戦したい方は避難所をご利用ください。\n{url}"
    ))
}

/// Decide whether a post-run fallback reply should be posted after
/// `castle::run_with_outcome_hooks` exits.
pub fn post_run_fallback_kind(
    replied: bool,
    entry_succeeded: bool,
    is_shutdown: bool,
    outcome: PostRunOutcome<'_>,
) -> Option<RefugeFallbackKind> {
    if is_shutdown {
        return None;
    }
    if !replied {
        return Some(RefugeFallbackKind::RoomUnavailable);
    }
    if !entry_succeeded {
        return None;
    }
    match outcome {
        PostRunOutcome::Completed(Some("ERROR"))
        | PostRunOutcome::Error
        | PostRunOutcome::Panicked => Some(RefugeFallbackKind::MidMatchError),
        PostRunOutcome::Completed(_) => None,
    }
}

/// Returns `true` when `role` is the Discord-managed integration role owned
/// exclusively by `bot_user_id` (`tags.bot_id == bot_user_id`).
pub fn is_bot_managed_role(role: &Value, bot_user_id: &str) -> bool {
    if bot_user_id.is_empty() {
        return false;
    }
    if role.get("managed").and_then(Value::as_bool) == Some(false) {
        return false;
    }
    role.get("tags")
        .and_then(|t| t.get("bot_id"))
        .and_then(Value::as_str)
        == Some(bot_user_id)
}

/// Tracks Discord-managed bot role IDs (`tags.bot_id == bot_user_id`) per guild
/// so role mentions (`<@&ROLE_ID>`) targeting the bot's auto-created role are
/// recognized without matching unrelated guild roles.
#[derive(Debug, Default, Clone)]
pub struct BotRoleCache {
    by_guild: HashMap<String, HashSet<String>>,
}

impl BotRoleCache {
    pub fn clear(&mut self) {
        self.by_guild.clear();
    }

    pub fn has_guild(&self, guild_id: &str) -> bool {
        self.by_guild.contains_key(guild_id)
    }

    /// Replace the cached managed bot role set for `guild_id` from a full `roles` array.
    pub fn apply_guild_roles(
        &mut self,
        guild_id: &str,
        roles: &[Value],
        bot_user_id: &str,
    ) -> Vec<String> {
        if guild_id.is_empty() || bot_user_id.is_empty() {
            return Vec::new();
        }
        let mut set = HashSet::new();
        for role in roles {
            if is_bot_managed_role(role, bot_user_id) {
                if let Some(id) = role.get("id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        set.insert(id.to_string());
                    }
                }
            }
        }
        let mut found: Vec<String> = set.iter().cloned().collect();
        found.sort();
        self.by_guild.insert(guild_id.to_string(), set);
        found
    }

    /// Apply a `GUILD_CREATE` dispatch payload.
    pub fn apply_guild_create(&mut self, guild: &Value, bot_user_id: &str) -> Vec<String> {
        if guild.get("unavailable").and_then(Value::as_bool) == Some(true) {
            return Vec::new();
        }
        let Some(guild_id) = guild.get("id").and_then(Value::as_str) else {
            return Vec::new();
        };
        let Some(roles) = guild.get("roles").and_then(Value::as_array) else {
            return Vec::new();
        };
        self.apply_guild_roles(guild_id, roles, bot_user_id)
    }

    /// Apply a `GUILD_ROLE_CREATE` or `GUILD_ROLE_UPDATE` dispatch payload.
    pub fn apply_guild_role_upsert(&mut self, payload: &Value, bot_user_id: &str) {
        let Some(guild_id) = payload.get("guild_id").and_then(Value::as_str) else {
            return;
        };
        let Some(role) = payload.get("role") else {
            return;
        };
        let Some(role_id) = role.get("id").and_then(Value::as_str) else {
            return;
        };
        if guild_id.is_empty() || role_id.is_empty() {
            return;
        }
        if is_bot_managed_role(role, bot_user_id) {
            self.by_guild
                .entry(guild_id.to_string())
                .or_default()
                .insert(role_id.to_string());
        } else if let Some(set) = self.by_guild.get_mut(guild_id) {
            set.remove(role_id);
        }
    }

    /// Apply a `GUILD_ROLE_DELETE` dispatch payload.
    pub fn apply_guild_role_delete(&mut self, payload: &Value) {
        let Some(guild_id) = payload.get("guild_id").and_then(Value::as_str) else {
            return;
        };
        let Some(role_id) = payload.get("role_id").and_then(Value::as_str) else {
            return;
        };
        if let Some(set) = self.by_guild.get_mut(guild_id) {
            set.remove(role_id);
        }
    }

    /// Apply a `GUILD_DELETE` dispatch payload (ignores transient `unavailable: true` outages).
    pub fn apply_guild_delete(&mut self, payload: &Value) {
        if payload.get("unavailable").and_then(Value::as_bool) == Some(true) {
            return;
        }
        if let Some(guild_id) = payload.get("id").and_then(Value::as_str) {
            self.by_guild.remove(guild_id);
        }
    }

    /// Return known managed bot role IDs for `guild_id`. Messages without a
    /// `guild_id` never inherit roles from other guilds.
    pub fn roles_for_guild(&self, guild_id: Option<&str>) -> Vec<String> {
        match guild_id.filter(|s| !s.is_empty()) {
            Some(gid) => self
                .by_guild
                .get(gid)
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_default(),
            None => Vec::new(),
        }
    }
}

/// Check whether a Discord `MESSAGE_CREATE` payload is a direct challenge `@mention`
/// for `bot_user_id` from a non-bot user.
pub fn is_challenge_mention(msg: &Value, bot_user_id: &str) -> bool {
    is_challenge_mention_with_roles(msg, bot_user_id, &[] as &[&str])
}

/// Check whether a Discord `MESSAGE_CREATE` payload is a direct challenge `@mention`
/// for `bot_user_id` or one of its managed `bot_role_ids` from a non-bot user.
pub fn is_challenge_mention_with_roles<S: AsRef<str>>(
    msg: &Value,
    bot_user_id: &str,
    bot_role_ids: &[S],
) -> bool {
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

    let user_mentions = msg.get("mentions").and_then(Value::as_array);
    let role_mentions = msg.get("mention_roles").and_then(Value::as_array);
    let content = msg.get("content").and_then(Value::as_str).unwrap_or("");

    // Prefer Discord's parsed `mentions` array when present so code-quoted `<@id>`
    // does not false-trigger; fall back to `content` only if `mentions` is absent.
    let user_hit = match user_mentions {
        Some(arr) => arr
            .iter()
            .any(|u| u.get("id").and_then(Value::as_str) == Some(bot_user_id)),
        None => {
            let p1 = format!("<@{bot_user_id}>");
            let p2 = format!("<@!{bot_user_id}>");
            content.contains(&p1) || content.contains(&p2)
        }
    };
    if user_hit {
        return true;
    }

    if bot_role_ids.is_empty() {
        return false;
    }

    // Prefer Discord's parsed `mention_roles` array when present; fall back to
    // `content` only when neither structured mention array is present.
    match role_mentions {
        Some(arr) => arr.iter().filter_map(Value::as_str).any(|rid| {
            bot_role_ids
                .iter()
                .any(|bot_rid| !bot_rid.as_ref().is_empty() && bot_rid.as_ref() == rid)
        }),
        None if user_mentions.is_none() => bot_role_ids.iter().any(|rid| {
            let r = rid.as_ref();
            !r.is_empty() && content.contains(&format!("<@&{r}>"))
        }),
        None => false,
    }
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

fn fetch_guild_roles(token: &str, guild_id: &str) -> Option<Vec<Value>> {
    if token.is_empty() || !is_valid_discord_snowflake(guild_id) {
        return None;
    }
    let url = format!("{}/guilds/{guild_id}/roles", discord_api_base());
    let ua = format!("nc2000-bot (https://github.com/puniu3/nc2000-engine, {BINARY_VERSION})");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(DISCORD_REST_ROLES_TIMEOUT_SECS))
        .build();
    let resp = match agent
        .get(&url)
        .set("Authorization", &format!("Bot {token}"))
        .set("User-Agent", &ua)
        .call()
    {
        Ok(r) => r,
        Err(ureq::Error::Status(status, _)) => {
            log_line(&format!(
                "Discord REST GET guild roles failed ({status}) for guild={guild_id}"
            ));
            return None;
        }
        Err(ureq::Error::Transport(err)) => {
            log_line(&format!(
                "Discord REST GET guild roles transport error for guild={guild_id}: {err}"
            ));
            return None;
        }
    };
    let text = resp.into_string().ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    parsed.as_array().cloned()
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
    let url = format!("{}/channels/{channel_id}/messages", discord_api_base());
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

fn parse_bounded_retry_after_ms(text: &str, hdr_retry: Option<&str>, cap_ms: u64) -> Option<u64> {
    let mut parsed_sec: Option<f64> = None;
    if let Ok(parsed) = serde_json::from_str::<Value>(text) {
        if let Some(sec) = parsed.get("retry_after").and_then(Value::as_f64) {
            if sec.is_finite() && sec >= 0.0 {
                parsed_sec = Some(sec);
            }
        }
    }
    if parsed_sec.is_none() {
        if let Some(sec) = hdr_retry.and_then(|s| s.trim().parse::<f64>().ok()) {
            if sec.is_finite() && sec >= 0.0 {
                parsed_sec = Some(sec);
            }
        }
    }
    let retry_ms = match parsed_sec {
        Some(sec) => {
            let ms_f = (sec * 1000.0).ceil();
            if !ms_f.is_finite() || ms_f > cap_ms as f64 {
                return None;
            }
            (ms_f as u64).max(100)
        }
        None => 1_000u64.min(cap_ms),
    };
    Some(retry_ms)
}

/// Post a silent (`SUPPRESS_NOTIFICATIONS`, no mentions, no reply reference) channel
/// notice to `api_base` and return its validated Discord Snowflake `message_id`.
/// Best-effort: returns `None` on any error or rate-limit above cap.
pub fn send_silent_notice_at(
    api_base: &str,
    token: &str,
    channel_id: &str,
    content: &str,
    control: &ServiceControl,
) -> Option<String> {
    if token.is_empty() || content.is_empty() || !is_valid_discord_snowflake(channel_id) {
        return None;
    }
    let base = api_base.trim().trim_end_matches('/');
    if base.is_empty() {
        return None;
    }
    // Stable per-notice nonce so Discord deduplicates retries if a response is lost
    // after the server already created the message.
    let nonce = os_entropy_u64().to_string();
    let body = json!({
        "content": content,
        "flags": DISCORD_MSG_FLAG_SUPPRESS_NOTIFICATIONS,
        "allowed_mentions": { "parse": [] },
        "nonce": nonce,
        "enforce_nonce": true,
    });
    let payload = body.to_string();
    let url = format!("{base}/channels/{channel_id}/messages");
    let ua = format!("nc2000-bot (https://github.com/puniu3/nc2000-engine, {BINARY_VERSION})");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(DISCORD_NOTICE_TIMEOUT_SECS))
        .build();

    for attempt in 1..=DISCORD_NOTICE_MAX_ATTEMPTS {
        if control.is_shutdown() {
            return None;
        }
        let req = agent
            .post(&url)
            .set("Authorization", &format!("Bot {token}"))
            .set("Content-Type", "application/json")
            .set("User-Agent", &ua);

        match req.send_string(&payload) {
            Ok(resp) => {
                let status = resp.status();
                if !(200..300).contains(&status) {
                    log_line(&format!("busy_notice POST unexpected status {status}"));
                    return None;
                }
                let text = resp.into_string().unwrap_or_default();
                let id = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| v.get("id").and_then(Value::as_str).map(str::to_string));
                match id {
                    Some(msg_id) if is_valid_discord_snowflake(&msg_id) => return Some(msg_id),
                    _ => {
                        log_line("busy_notice POST succeeded without valid message id");
                        return None;
                    }
                }
            }
            Err(ureq::Error::Status(status, resp)) => {
                let hdr_retry = resp.header("retry-after").map(str::to_string);
                let text = resp.into_string().unwrap_or_default();
                if status == 429 && attempt < DISCORD_NOTICE_MAX_ATTEMPTS {
                    if let Some(retry_ms) = parse_bounded_retry_after_ms(
                        &text,
                        hdr_retry.as_deref(),
                        DISCORD_NOTICE_POST_RETRY_CAP_MS,
                    ) {
                        log_line(&format!(
                            "busy_notice POST 429; retrying in {retry_ms}ms (attempt {attempt}/{DISCORD_NOTICE_MAX_ATTEMPTS})"
                        ));
                        if control.sleep_interruptible(Duration::from_millis(retry_ms)) {
                            continue;
                        }
                    } else {
                        log_line("busy_notice POST 429 exceeded retry cap; skipping");
                    }
                    return None;
                }
                if status >= 500 && attempt < DISCORD_NOTICE_MAX_ATTEMPTS {
                    log_line(&format!(
                        "busy_notice POST {status}; retrying (attempt {attempt}/{DISCORD_NOTICE_MAX_ATTEMPTS})"
                    ));
                    if control.sleep_interruptible(Duration::from_millis(500)) {
                        continue;
                    }
                    return None;
                }
                let snippet: String = text.chars().take(160).collect();
                log_line(&format!("busy_notice POST failed ({status}): {snippet}"));
                return None;
            }
            Err(ureq::Error::Transport(err)) => {
                log_line(&format!(
                    "busy_notice POST transport error (attempt {attempt}/{DISCORD_NOTICE_MAX_ATTEMPTS}): {err}"
                ));
                if attempt < DISCORD_NOTICE_MAX_ATTEMPTS
                    && control.sleep_interruptible(Duration::from_millis(500))
                {
                    continue;
                }
                return None;
            }
        }
    }
    None
}

/// Best-effort delete of a bot-authored Discord message. Returns `true` on `2xx`
/// or `404` (already deleted). Intentionally ignores `control.is_shutdown()` so
/// graceful shutdown still attempts cleanup within its short timeout.
pub fn delete_channel_message_at(
    api_base: &str,
    token: &str,
    channel_id: &str,
    message_id: &str,
) -> bool {
    if token.is_empty()
        || !is_valid_discord_snowflake(channel_id)
        || !is_valid_discord_snowflake(message_id)
    {
        return false;
    }
    let base = api_base.trim().trim_end_matches('/');
    if base.is_empty() {
        return false;
    }
    let url = format!("{base}/channels/{channel_id}/messages/{message_id}");
    let ua = format!("nc2000-bot (https://github.com/puniu3/nc2000-engine, {BINARY_VERSION})");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(DISCORD_NOTICE_TIMEOUT_SECS))
        .build();

    for attempt in 1..=DISCORD_NOTICE_MAX_ATTEMPTS {
        let req = agent
            .delete(&url)
            .set("Authorization", &format!("Bot {token}"))
            .set("User-Agent", &ua);

        match req.call() {
            Ok(resp) => {
                let status = resp.status();
                if (200..300).contains(&status) {
                    return true;
                }
                log_line(&format!("busy_notice DELETE unexpected status {status}"));
                return false;
            }
            Err(ureq::Error::Status(404, _)) => {
                return true;
            }
            Err(ureq::Error::Status(status, resp)) => {
                let hdr_retry = resp.header("retry-after").map(str::to_string);
                let text = resp.into_string().unwrap_or_default();
                if status == 429 && attempt < DISCORD_NOTICE_MAX_ATTEMPTS {
                    if let Some(retry_ms) = parse_bounded_retry_after_ms(
                        &text,
                        hdr_retry.as_deref(),
                        DISCORD_NOTICE_DELETE_RETRY_CAP_MS,
                    ) {
                        log_line(&format!(
                            "busy_notice DELETE 429; retrying in {retry_ms}ms (attempt {attempt}/{DISCORD_NOTICE_MAX_ATTEMPTS})"
                        ));
                        std::thread::sleep(Duration::from_millis(retry_ms));
                        continue;
                    }
                    log_line("busy_notice DELETE 429 exceeded retry cap; leaving message");
                    return false;
                }
                if status >= 500 && attempt < DISCORD_NOTICE_MAX_ATTEMPTS {
                    log_line(&format!(
                        "busy_notice DELETE {status}; retrying (attempt {attempt}/{DISCORD_NOTICE_MAX_ATTEMPTS})"
                    ));
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
                let snippet: String = text.chars().take(160).collect();
                log_line(&format!("busy_notice DELETE failed ({status}): {snippet}"));
                return false;
            }
            Err(ureq::Error::Transport(err)) => {
                log_line(&format!(
                    "busy_notice DELETE transport error (attempt {attempt}/{DISCORD_NOTICE_MAX_ATTEMPTS}): {err}"
                ));
                if attempt < DISCORD_NOTICE_MAX_ATTEMPTS {
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
                return false;
            }
        }
    }
    false
}

#[derive(Debug, PartialEq, Eq)]
enum BusyNoticeState {
    Idle,
    Posting,
    Posted(String),
    Finished,
}

/// Non-blocking, per-match lifecycle controller for the temporary in-match Refuge
/// notice. All network I/O runs on detached, bounded, panic-isolated threads so
/// notice posting or deletion errors can never delay or disrupt Castle gameplay,
/// normal entry replies, or subsequent matches.
pub struct BusyNoticeTracker {
    api_base: String,
    token: String,
    channel_id: String,
    refuge_url: String,
    control: ServiceControl,
    inflight: Arc<AtomicUsize>,
    state: Arc<Mutex<BusyNoticeState>>,
}

impl BusyNoticeTracker {
    pub fn new(
        token: String,
        channel_id: String,
        refuge_url: String,
        control: ServiceControl,
        inflight: Arc<AtomicUsize>,
    ) -> Self {
        Self::with_api_base(
            discord_api_base(),
            token,
            channel_id,
            refuge_url,
            control,
            inflight,
        )
    }

    pub fn with_api_base(
        api_base: String,
        token: String,
        channel_id: String,
        refuge_url: String,
        control: ServiceControl,
        inflight: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            api_base,
            token,
            channel_id,
            refuge_url,
            control,
            inflight,
            state: Arc::new(Mutex::new(BusyNoticeState::Idle)),
        }
    }

    /// Fire-and-forget post of the silent Refuge busy notice once an opponent has
    /// entered the match. Idempotent (at most once per tracker).
    pub fn on_match_start(&self) {
        let Some(text) = format_refuge_busy_notice(&self.refuge_url) else {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if *st == BusyNoticeState::Idle {
                *st = BusyNoticeState::Finished;
            }
            return;
        };

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if *st != BusyNoticeState::Idle {
                return;
            }
            if self.control.is_shutdown() {
                *st = BusyNoticeState::Finished;
                return;
            }
            let prev = self.inflight.fetch_add(1, Ordering::SeqCst);
            if prev >= MAX_INFLIGHT_NOTICES {
                self.inflight.fetch_sub(1, Ordering::SeqCst);
                log_line("busy_notice POST skipped (inflight limit reached)");
                *st = BusyNoticeState::Finished;
                return;
            }
            *st = BusyNoticeState::Posting;
        }

        let api_base = self.api_base.clone();
        let token = self.token.clone();
        let channel_id = self.channel_id.clone();
        let control = self.control.clone();
        let inflight = Arc::clone(&self.inflight);
        let state = Arc::clone(&self.state);

        let spawned = std::thread::Builder::new()
            .name("discord-busy-notice".to_string())
            .spawn(move || {
                struct InflightGuard(Arc<AtomicUsize>);
                impl Drop for InflightGuard {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                let _inflight_guard = InflightGuard(inflight);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let posted_id =
                        send_silent_notice_at(&api_base, &token, &channel_id, &text, &control);
                    let delete_now = {
                        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                        match (&*st, posted_id) {
                            (BusyNoticeState::Posting, Some(id)) => {
                                *st = BusyNoticeState::Posted(id);
                                None
                            }
                            (BusyNoticeState::Posting, None) => {
                                *st = BusyNoticeState::Finished;
                                None
                            }
                            (BusyNoticeState::Finished, Some(id)) => Some(id),
                            _ => None,
                        }
                    };
                    if let Some(msg_id) = delete_now {
                        let _ = delete_channel_message_at(&api_base, &token, &channel_id, &msg_id);
                    }
                }));
            });

        if spawned.is_err() {
            self.inflight.fetch_sub(1, Ordering::SeqCst);
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if *st == BusyNoticeState::Posting {
                *st = BusyNoticeState::Finished;
            }
            log_line("busy_notice POST thread spawn failed; continuing match");
        }
    }

    /// Non-blocking cleanup triggered when the match finishes (or on unwind).
    /// Idempotent. If the notice POST is still in flight, marks state `Finished`
    /// so the POST thread deletes the message immediately upon receiving its ID.
    pub fn finish(&self) {
        let to_delete = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::mem::replace(&mut *st, BusyNoticeState::Finished);
            match prev {
                BusyNoticeState::Posted(id) => Some(id),
                BusyNoticeState::Idle | BusyNoticeState::Posting | BusyNoticeState::Finished => {
                    None
                }
            }
        };

        let Some(msg_id) = to_delete else {
            return;
        };

        let prev = self.inflight.fetch_add(1, Ordering::SeqCst);
        if prev >= MAX_INFLIGHT_NOTICES + MAX_INFLIGHT_NOTICE_CLEANUPS {
            self.inflight.fetch_sub(1, Ordering::SeqCst);
            log_line("busy_notice DELETE skipped (inflight cleanup limit reached)");
            return;
        }

        let api_base = self.api_base.clone();
        let token = self.token.clone();
        let channel_id = self.channel_id.clone();
        let inflight = Arc::clone(&self.inflight);

        let spawned = std::thread::Builder::new()
            .name("discord-busy-cleanup".to_string())
            .spawn(move || {
                struct InflightGuard(Arc<AtomicUsize>);
                impl Drop for InflightGuard {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                let _inflight_guard = InflightGuard(inflight);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = delete_channel_message_at(&api_base, &token, &channel_id, &msg_id);
                }));
            });

        if spawned.is_err() {
            self.inflight.fetch_sub(1, Ordering::SeqCst);
            log_line("busy_notice DELETE thread spawn failed; leaving message");
        }
    }
}

const DISCORD_PROFILE_COOLDOWN_MAX_MS: u64 = 300_000;
const DISCORD_AVATAR_COOLDOWN_MAX_MS: u64 = 3_600_000;
/// Persisted state file under `log_dir` recording the last synced avatar/app-icon SHA-256
/// per bot user ID so restarts and reconnects never spam rate-limited `PATCH /users/@me`.
pub const DISCORD_AVATAR_SYNC_STATE_FILE: &str = "discord-avatar-sync.json";

fn parse_retry_after_ms_clamped(text: &str, hdr_retry: Option<&str>, max_ms: u64) -> u64 {
    let mut parsed_sec: Option<f64> = None;
    if let Ok(parsed) = serde_json::from_str::<Value>(text) {
        if let Some(sec) = parsed.get("retry_after").and_then(Value::as_f64) {
            if sec.is_finite() && sec >= 0.0 {
                parsed_sec = Some(sec);
            }
        }
    }
    if parsed_sec.is_none() {
        if let Some(sec) = hdr_retry.and_then(|s| s.trim().parse::<f64>().ok()) {
            if sec.is_finite() && sec >= 0.0 {
                parsed_sec = Some(sec);
            }
        }
    }
    match parsed_sec {
        Some(sec) => {
            let ms_f = (sec * 1000.0).ceil();
            if !ms_f.is_finite() {
                max_ms
            } else {
                (ms_f as u64).clamp(100, max_ms)
            }
        }
        None => 1_000u64.min(max_ms),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfilePatchOutcome {
    Ok,
    RateLimited { wait: Duration, global: bool },
    Failed,
}

#[derive(Default)]
struct DiscordRateLimitRegistry {
    global_until: HashMap<String, Instant>,
    route_until: HashMap<(String, String), Instant>,
}

fn rate_limit_registry() -> &'static Mutex<DiscordRateLimitRegistry> {
    static REG: OnceLock<Mutex<DiscordRateLimitRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(DiscordRateLimitRegistry::default()))
}

fn rate_limit_scope_key(api_base: &str, token: &str) -> String {
    let base = api_base.trim().trim_end_matches('/');
    let token_hash = sha256_hex(token.as_bytes());
    format!("{base}|{token_hash}")
}

fn record_rate_limit_cooldown(
    api_base: &str,
    token: &str,
    path: &str,
    wait: Duration,
    global: bool,
) {
    let until = Instant::now() + wait;
    let scope = rate_limit_scope_key(api_base, token);
    let mut reg = rate_limit_registry().lock().unwrap_or_else(|e| e.into_inner());
    if global {
        let entry = reg.global_until.entry(scope).or_insert(until);
        if until > *entry {
            *entry = until;
        }
    } else {
        let entry = reg
            .route_until
            .entry((scope, path.to_string()))
            .or_insert(until);
        if until > *entry {
            *entry = until;
        }
    }
}

fn shared_cooldown_until(api_base: &str, token: &str, path: &str) -> Option<Instant> {
    let now = Instant::now();
    let scope = rate_limit_scope_key(api_base, token);
    let reg = rate_limit_registry().lock().unwrap_or_else(|e| e.into_inner());
    let g = reg.global_until.get(&scope).copied().filter(|&t| t > now);
    let r = reg
        .route_until
        .get(&(scope, path.to_string()))
        .copied()
        .filter(|&t| t > now);
    match (g, r) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn is_global_rate_limit(text: &str, hdr_global: Option<&str>, hdr_scope: Option<&str>) -> bool {
    if hdr_global.is_some_and(|v| v.trim().eq_ignore_ascii_case("true")) {
        return true;
    }
    if hdr_scope.is_some_and(|v| v.trim().eq_ignore_ascii_case("global")) {
        return true;
    }
    serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|v| v.get("global").and_then(Value::as_bool))
        == Some(true)
}

fn patch_discord_json_inner(
    api_base: &str,
    path: &str,
    token: &str,
    payload: &str,
    label: &str,
    cooldown_max_ms: u64,
    control: &ServiceControl,
) -> ProfilePatchOutcome {
    if token.is_empty() || payload.is_empty() {
        return ProfilePatchOutcome::Failed;
    }
    let base = api_base.trim().trim_end_matches('/');
    if base.is_empty() {
        return ProfilePatchOutcome::Failed;
    }
    let url = format!("{base}{path}");
    let ua = format!("nc2000-bot (https://github.com/puniu3/nc2000-engine, {BINARY_VERSION})");
    // Disable redirects so a 3xx redirect (e.g. 302 -> GET login page -> 200)
    // can never falsely acknowledge a PATCH.
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(DISCORD_PROFILE_TIMEOUT_SECS))
        .redirects(0)
        .build();

    for attempt in 1..=DISCORD_PROFILE_MAX_ATTEMPTS {
        if control.is_shutdown() {
            return ProfilePatchOutcome::Failed;
        }
        let req = agent
            .request("PATCH", &url)
            .set("Authorization", &format!("Bot {token}"))
            .set("Content-Type", "application/json")
            .set("User-Agent", &ua);

        match req.send_string(payload) {
            Ok(resp) => {
                let status = resp.status();
                if (200..300).contains(&status) {
                    return ProfilePatchOutcome::Ok;
                }
                log_line(&format!("{label} unexpected status {status}"));
                return ProfilePatchOutcome::Failed;
            }
            Err(ureq::Error::Status(status, resp)) => {
                let hdr_retry = resp.header("retry-after").map(str::to_string);
                let hdr_global = resp.header("x-ratelimit-global").map(str::to_string);
                let hdr_scope = resp.header("x-ratelimit-scope").map(str::to_string);
                let text = resp.into_string().unwrap_or_default();
                if status == 429 {
                    let wait_ms = parse_retry_after_ms_clamped(
                        &text,
                        hdr_retry.as_deref(),
                        cooldown_max_ms,
                    );
                    let global = is_global_rate_limit(
                        &text,
                        hdr_global.as_deref(),
                        hdr_scope.as_deref(),
                    );
                    if attempt < DISCORD_PROFILE_MAX_ATTEMPTS
                        && wait_ms <= DISCORD_PROFILE_RETRY_CAP_MS
                    {
                        log_line(&format!(
                            "{label} 429; retrying in {wait_ms}ms (attempt {attempt}/{DISCORD_PROFILE_MAX_ATTEMPTS})"
                        ));
                        if control.sleep_interruptible(Duration::from_millis(wait_ms)) {
                            continue;
                        }
                        return ProfilePatchOutcome::Failed;
                    }
                    let wait = Duration::from_millis(wait_ms);
                    record_rate_limit_cooldown(base, token, path, wait, global);
                    log_line(&format!(
                        "{label} 429 (global={global}); honoring cooldown of {wait_ms}ms"
                    ));
                    return ProfilePatchOutcome::RateLimited { wait, global };
                }
                if status >= 500 && attempt < DISCORD_PROFILE_MAX_ATTEMPTS {
                    log_line(&format!(
                        "{label} {status}; retrying (attempt {attempt}/{DISCORD_PROFILE_MAX_ATTEMPTS})"
                    ));
                    if control.sleep_interruptible(Duration::from_millis(500)) {
                        continue;
                    }
                    return ProfilePatchOutcome::Failed;
                }
                let snippet: String = text.chars().take(160).collect();
                log_line(&format!("{label} failed ({status}): {snippet}"));
                return ProfilePatchOutcome::Failed;
            }
            Err(ureq::Error::Transport(err)) => {
                log_line(&format!(
                    "{label} transport error (attempt {attempt}/{DISCORD_PROFILE_MAX_ATTEMPTS}): {err}"
                ));
                if attempt < DISCORD_PROFILE_MAX_ATTEMPTS
                    && control.sleep_interruptible(Duration::from_millis(500))
                {
                    continue;
                }
                return ProfilePatchOutcome::Failed;
            }
        }
    }
    ProfilePatchOutcome::Failed
}

fn patch_application_description_inner(
    api_base: &str,
    token: &str,
    description: &str,
    control: &ServiceControl,
) -> ProfilePatchOutcome {
    if description.is_empty() {
        return ProfilePatchOutcome::Failed;
    }
    let payload = json!({ "description": description }).to_string();
    patch_discord_json_inner(
        api_base,
        "/applications/@me",
        token,
        &payload,
        "profile PATCH",
        DISCORD_PROFILE_COOLDOWN_MAX_MS,
        control,
    )
}

fn patch_user_avatar_inner(
    api_base: &str,
    token: &str,
    avatar_data_uri: &str,
    control: &ServiceControl,
) -> ProfilePatchOutcome {
    let uri = avatar_data_uri.trim();
    if !uri.starts_with("data:image/") {
        return ProfilePatchOutcome::Failed;
    }
    let payload = json!({ "avatar": uri }).to_string();
    patch_discord_json_inner(
        api_base,
        "/users/@me",
        token,
        &payload,
        "avatar PATCH",
        DISCORD_AVATAR_COOLDOWN_MAX_MS,
        control,
    )
}

fn patch_application_icon_inner(
    api_base: &str,
    token: &str,
    icon_data_uri: &str,
    control: &ServiceControl,
) -> ProfilePatchOutcome {
    let uri = icon_data_uri.trim();
    if !uri.starts_with("data:image/") {
        return ProfilePatchOutcome::Failed;
    }
    let payload = json!({ "icon": uri }).to_string();
    patch_discord_json_inner(
        api_base,
        "/applications/@me",
        token,
        &payload,
        "app icon PATCH",
        DISCORD_AVATAR_COOLDOWN_MAX_MS,
        control,
    )
}

/// Best-effort `PATCH /applications/@me` to update the bot's Profile "About Me"
/// (`description`). Never panics; respects shutdown, disables redirects, and
/// bounds inline retries.
pub fn patch_application_description_at(
    api_base: &str,
    token: &str,
    description: &str,
    control: &ServiceControl,
) -> bool {
    matches!(
        patch_application_description_inner(api_base, token, description, control),
        ProfilePatchOutcome::Ok
    )
}

/// Best-effort `PATCH /users/@me` to update the bot user's avatar shown in Discord
/// channels and member lists.
pub fn patch_user_avatar_at(
    api_base: &str,
    token: &str,
    avatar_data_uri: &str,
    control: &ServiceControl,
) -> bool {
    matches!(
        patch_user_avatar_inner(api_base, token, avatar_data_uri, control),
        ProfilePatchOutcome::Ok
    )
}

/// Best-effort `PATCH /applications/@me` to update the Discord application icon.
pub fn patch_application_icon_at(
    api_base: &str,
    token: &str,
    icon_data_uri: &str,
    control: &ServiceControl,
) -> bool {
    matches!(
        patch_application_icon_inner(api_base, token, icon_data_uri, control),
        ProfilePatchOutcome::Ok
    )
}

#[derive(Debug, Default)]
struct ProfileSyncState {
    last_synced: Option<String>,
    cooldown_until: Option<Instant>,
    in_flight: bool,
    dirty: bool,
}

/// Non-blocking, single-flight, diff-guarded controller for syncing the bot's
/// Discord Profile ("About Me") via `PATCH /applications/@me`.
///
/// Concurrent `trigger_sync` calls coalesce via a `dirty` flag so at most one
/// PATCH is ever in flight (preventing out-of-order overwrites) while guaranteeing
/// the latest stats/description are eventually pushed. Rate-limit `Retry-After`
/// cooldowns are honored across queued triggers.
#[derive(Clone)]
pub struct ProfileSyncController {
    api_base: String,
    token: String,
    log_dir: PathBuf,
    pbs_name: String,
    refuge_url: String,
    control: ServiceControl,
    state: Arc<Mutex<ProfileSyncState>>,
}

impl ProfileSyncController {
    pub fn new(
        token: String,
        log_dir: PathBuf,
        pbs_name: String,
        refuge_url: String,
        control: ServiceControl,
    ) -> Self {
        Self::with_api_base(
            discord_api_base(),
            token,
            log_dir,
            pbs_name,
            refuge_url,
            control,
        )
    }

    pub fn with_api_base(
        api_base: String,
        token: String,
        log_dir: PathBuf,
        pbs_name: String,
        refuge_url: String,
        control: ServiceControl,
    ) -> Self {
        Self {
            api_base,
            token,
            log_dir,
            pbs_name,
            refuge_url,
            control,
            state: Arc::new(Mutex::new(ProfileSyncState::default())),
        }
    }

    /// Trigger an asynchronous best-effort sync of the bot's About Me description.
    /// Does nothing if shutting down, within a rate-limit cooldown, or if the
    /// freshly rendered text matches the last successfully synced description.
    pub fn trigger_sync(&self) {
        if self.token.is_empty() || self.control.is_shutdown() {
            return;
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st
                .cooldown_until
                .is_some_and(|until| Instant::now() < until)
            {
                return;
            }
            if st.in_flight {
                st.dirty = true;
                return;
            }
            st.in_flight = true;
            st.dirty = false;
        }

        let this = self.clone();
        let spawned = std::thread::Builder::new()
            .name("discord-profile-sync".to_string())
            .spawn(move || {
                struct InFlightReset(Arc<Mutex<ProfileSyncState>>);
                impl Drop for InFlightReset {
                    fn drop(&mut self) {
                        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = false;
                    }
                }
                let _reset = InFlightReset(Arc::clone(&this.state));
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    this.run_sync_loop();
                }));
            });

        if spawned.is_err() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight = false;
            log_line("profile PATCH thread spawn failed; skipping");
        }
    }

    fn run_sync_loop(&self) {
        loop {
            if self.control.is_shutdown() {
                break;
            }
            let stats = collect_recent_human_stats(&self.log_dir, Some(&self.pbs_name));
            let desc = format_bot_profile_description(&stats, &self.refuge_url);

            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let active_cooldown = st
                    .cooldown_until
                    .is_some_and(|until| Instant::now() < until)
                    || shared_cooldown_until(&self.api_base, &self.token, "/applications/@me")
                        .is_some();
                if active_cooldown {
                    st.dirty = false;
                    st.in_flight = false;
                    break;
                }
                if st.last_synced.as_deref() == Some(desc.as_str()) {
                    if st.dirty {
                        st.dirty = false;
                        continue;
                    }
                    st.in_flight = false;
                    break;
                }
            }

            let outcome = patch_application_description_inner(
                &self.api_base,
                &self.token,
                &desc,
                &self.control,
            );

            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match outcome {
                ProfilePatchOutcome::Ok => {
                    st.last_synced = Some(desc);
                    st.cooldown_until = None;
                }
                ProfilePatchOutcome::RateLimited { wait, .. } => {
                    st.cooldown_until = Some(Instant::now() + wait);
                    st.dirty = false;
                    st.in_flight = false;
                    break;
                }
                ProfilePatchOutcome::Failed => {}
            }
            if st.dirty && !self.control.is_shutdown() {
                st.dirty = false;
                continue;
            }
            st.in_flight = false;
            break;
        }
    }
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
struct BotAvatarSyncEntry {
    #[serde(default)]
    avatar_sha256: String,
    #[serde(default)]
    app_icon_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    avatar_cooldown_until_unix: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    app_icon_cooldown_until_unix: Option<i64>,
    #[serde(default)]
    updated_at: String,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
struct PersistedAvatarSync {
    #[serde(default)]
    bot_user_id: String,
    #[serde(default)]
    avatar_sha256: String,
    #[serde(default)]
    app_icon_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    avatar_cooldown_until_unix: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    app_icon_cooldown_until_unix: Option<i64>,
    #[serde(default)]
    updated_at: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    bots: BTreeMap<String, BotAvatarSyncEntry>,
}

fn load_persisted_avatar_sync_file(log_dir: &Path) -> Option<PersistedAvatarSync> {
    if log_dir.as_os_str().is_empty() {
        return None;
    }
    let raw = std::fs::read_to_string(log_dir.join(DISCORD_AVATAR_SYNC_STATE_FILE)).ok()?;
    serde_json::from_str::<PersistedAvatarSync>(&raw).ok()
}

fn load_persisted_avatar_sync_for_bot(log_dir: &Path, bot_user_id: &str) -> Option<BotAvatarSyncEntry> {
    let file = load_persisted_avatar_sync_file(log_dir)?;
    if let Some(entry) = file.bots.get(bot_user_id) {
        return Some(entry.clone());
    }
    if file.bot_user_id == bot_user_id {
        return Some(BotAvatarSyncEntry {
            avatar_sha256: file.avatar_sha256,
            app_icon_sha256: file.app_icon_sha256,
            avatar_cooldown_until_unix: file.avatar_cooldown_until_unix,
            app_icon_cooldown_until_unix: file.app_icon_cooldown_until_unix,
            updated_at: file.updated_at,
        });
    }
    None
}

fn save_persisted_avatar_sync_for_bot(
    log_dir: &Path,
    bot_user_id: &str,
    entry: &BotAvatarSyncEntry,
) -> bool {
    if log_dir.as_os_str().is_empty() {
        return true;
    }
    let mut file = load_persisted_avatar_sync_file(log_dir).unwrap_or_default();
    // Preserve any legacy top-level single-bot record in `bots` before updating top-level fields.
    if !file.bot_user_id.is_empty() && !file.bots.contains_key(&file.bot_user_id) {
        file.bots.insert(
            file.bot_user_id.clone(),
            BotAvatarSyncEntry {
                avatar_sha256: file.avatar_sha256.clone(),
                app_icon_sha256: file.app_icon_sha256.clone(),
                avatar_cooldown_until_unix: file.avatar_cooldown_until_unix,
                app_icon_cooldown_until_unix: file.app_icon_cooldown_until_unix,
                updated_at: file.updated_at.clone(),
            },
        );
    }
    file.bots.insert(bot_user_id.to_string(), entry.clone());
    file.bot_user_id = bot_user_id.to_string();
    file.avatar_sha256 = entry.avatar_sha256.clone();
    file.app_icon_sha256 = entry.app_icon_sha256.clone();
    file.avatar_cooldown_until_unix = entry.avatar_cooldown_until_unix;
    file.app_icon_cooldown_until_unix = entry.app_icon_cooldown_until_unix;
    file.updated_at = entry.updated_at.clone();

    let Ok(text) = serde_json::to_string_pretty(&file) else {
        return false;
    };
    write_text_atomic(
        &log_dir.join(DISCORD_AVATAR_SYNC_STATE_FILE),
        &format!("{text}\n"),
    )
    .is_ok()
}

fn unix_cooldown_to_instant(until_unix: Option<i64>) -> Option<Instant> {
    let until = until_unix?;
    let now_unix = utc_now_unix();
    if until <= now_unix {
        return None;
    }
    let max_secs = (DISCORD_AVATAR_COOLDOWN_MAX_MS / 1000) as i64;
    let remaining = (until - now_unix).clamp(1, max_secs) as u64;
    Some(Instant::now() + Duration::from_secs(remaining))
}

fn instant_to_unix_cooldown(until: Option<Instant>) -> Option<i64> {
    let target = until?;
    let now = Instant::now();
    if target <= now {
        return None;
    }
    let rem_ms = target.saturating_duration_since(now).as_millis() as u64;
    let rem_secs = rem_ms.div_ceil(1000).clamp(1, DISCORD_AVATAR_COOLDOWN_MAX_MS / 1000) as i64;
    Some(utc_now_unix() + rem_secs)
}

fn avatar_inflight_registry() -> &'static (Mutex<HashMap<(PathBuf, String), ServiceControl>>, Condvar) {
    static REG: OnceLock<(Mutex<HashMap<(PathBuf, String), ServiceControl>>, Condvar)> =
        OnceLock::new();
    REG.get_or_init(|| (Mutex::new(HashMap::new()), Condvar::new()))
}

fn avatar_inflight_key(log_dir: &Path, bot_user_id: &str) -> Option<(PathBuf, String)> {
    if log_dir.as_os_str().is_empty() {
        return None;
    }
    let norm = std::fs::canonicalize(log_dir).unwrap_or_else(|_| log_dir.to_path_buf());
    Some((norm, bot_user_id.to_string()))
}

struct SharedAvatarSlotGuard {
    key: Option<(PathBuf, String)>,
}

impl SharedAvatarSlotGuard {
    fn try_acquire(
        log_dir: &Path,
        bot_user_id: &str,
        control: &ServiceControl,
    ) -> Option<Self> {
        let Some(key) = avatar_inflight_key(log_dir, bot_user_id) else {
            return Some(Self { key: None });
        };
        let (lock, cvar) = avatar_inflight_registry();
        let mut reg = lock.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_millis(2_000);
        loop {
            if control.is_shutdown() {
                return None;
            }
            match reg.get(&key) {
                None => {
                    reg.insert(key.clone(), control.clone());
                    return Some(Self { key: Some(key) });
                }
                // If the current holder is already shutting down (e.g. controller
                // restart/handover), wait briefly for its teardown to release the slot.
                Some(holder) if holder.is_shutdown() => {
                    let now = Instant::now();
                    if now >= deadline {
                        return None;
                    }
                    let wait = (deadline - now).min(Duration::from_millis(50));
                    let (guard, _) = cvar
                        .wait_timeout(reg, wait)
                        .unwrap_or_else(|e| e.into_inner());
                    reg = guard;
                }
                // Active concurrent sync for the same (log_dir, bot_user_id): skip duplicate.
                Some(_) => return None,
            }
        }
    }
}

impl Drop for SharedAvatarSlotGuard {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            let (lock, cvar) = avatar_inflight_registry();
            let mut reg = lock.lock().unwrap_or_else(|e| e.into_inner());
            reg.remove(&key);
            cvar.notify_all();
        }
    }
}

#[derive(Debug, Default)]
struct AvatarSyncState {
    hydrated_bot_user_id: Option<String>,
    synced_avatar_sha: Option<String>,
    synced_app_icon_sha: Option<String>,
    avatar_cooldown_until: Option<Instant>,
    app_icon_cooldown_until: Option<Instant>,
    state_dirty: bool,
    in_flight: bool,
    pending_bot_user_id: Option<String>,
}

/// Non-blocking, single-flight, persisted-SHA256 diff-guarded controller for syncing
/// the embedded AlphaRed icon to both the Discord Bot User (`PATCH /users/@me` `avatar`)
/// and Discord Application (`PATCH /applications/@me` `icon`).
///
/// Persists the last successfully synced SHA-256 and active cooldowns per `bot_user_id`
/// under `log_dir` so restarts, reconnects, and periodic refreshes never hit Discord's
/// strict avatar rate limits once synced.
#[derive(Clone)]
pub struct AvatarSyncController {
    api_base: String,
    token: String,
    log_dir: PathBuf,
    avatar_sha256: String,
    avatar_data_uri: String,
    control: ServiceControl,
    state: Arc<Mutex<AvatarSyncState>>,
}

impl AvatarSyncController {
    pub fn new(token: String, log_dir: PathBuf, control: ServiceControl) -> Self {
        Self::with_api_base(
            discord_api_base(),
            token,
            log_dir,
            bot_avatar_sha256().to_string(),
            bot_avatar_data_uri().to_string(),
            control,
        )
    }

    pub fn with_api_base(
        api_base: String,
        token: String,
        log_dir: PathBuf,
        avatar_sha256: String,
        avatar_data_uri: String,
        control: ServiceControl,
    ) -> Self {
        Self {
            api_base,
            token,
            log_dir,
            avatar_sha256,
            avatar_data_uri,
            control,
            state: Arc::new(Mutex::new(AvatarSyncState::default())),
        }
    }

    fn hydrate_for_user(&self, st: &mut AvatarSyncState, bot_user_id: &str) {
        let switched_user = st.hydrated_bot_user_id.as_deref() != Some(bot_user_id);
        if switched_user {
            st.hydrated_bot_user_id = Some(bot_user_id.to_string());
            st.synced_avatar_sha = None;
            st.synced_app_icon_sha = None;
            st.avatar_cooldown_until = None;
            st.app_icon_cooldown_until = None;
            st.state_dirty = false;
        }
        if let Some(persisted) = load_persisted_avatar_sync_for_bot(&self.log_dir, bot_user_id) {
            if st.synced_avatar_sha.is_none() && !persisted.avatar_sha256.is_empty() {
                st.synced_avatar_sha = Some(persisted.avatar_sha256);
            }
            if st.synced_app_icon_sha.is_none() && !persisted.app_icon_sha256.is_empty() {
                st.synced_app_icon_sha = Some(persisted.app_icon_sha256);
            }
            if let Some(until) = unix_cooldown_to_instant(persisted.avatar_cooldown_until_unix) {
                st.avatar_cooldown_until = Some(match st.avatar_cooldown_until {
                    Some(cur) => cur.max(until),
                    None => until,
                });
            }
            if let Some(until) = unix_cooldown_to_instant(persisted.app_icon_cooldown_until_unix) {
                st.app_icon_cooldown_until = Some(match st.app_icon_cooldown_until {
                    Some(cur) => cur.max(until),
                    None => until,
                });
            }
        }
    }

    fn effective_avatar_cooldown(&self, st: &AvatarSyncState) -> Option<Instant> {
        let now = Instant::now();
        let local = st.avatar_cooldown_until.filter(|&t| t > now);
        let shared = shared_cooldown_until(&self.api_base, &self.token, "/users/@me");
        match (local, shared) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    fn effective_app_icon_cooldown(&self, st: &AvatarSyncState) -> Option<Instant> {
        let now = Instant::now();
        let local = st.app_icon_cooldown_until.filter(|&t| t > now);
        let shared = shared_cooldown_until(&self.api_base, &self.token, "/applications/@me");
        match (local, shared) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    fn pending_work(&self, st: &AvatarSyncState) -> (bool, bool, bool) {
        let avatar_due = st.synced_avatar_sha.as_deref() != Some(self.avatar_sha256.as_str())
            && self.effective_avatar_cooldown(st).is_none();
        let app_icon_due = st.synced_app_icon_sha.as_deref() != Some(self.avatar_sha256.as_str())
            && self.effective_app_icon_cooldown(st).is_none();
        (avatar_due, app_icon_due, st.state_dirty)
    }

    /// Trigger an asynchronous best-effort sync of the bot avatar & application icon
    /// for `bot_user_id`. No-op if already synced for this SHA-256 and bot user, or if
    /// shutting down / rate-limited / already in flight for the same `(log_dir, bot_user_id)`.
    pub fn trigger_sync(&self, bot_user_id: &str) {
        let uid = bot_user_id.trim();
        if self.token.is_empty()
            || self.control.is_shutdown()
            || !is_valid_discord_snowflake(uid)
            || self.avatar_sha256.is_empty()
            || !self.avatar_data_uri.trim().starts_with("data:image/")
        {
            return;
        }

        let shared_slot = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.in_flight {
                st.pending_bot_user_id = Some(uid.to_string());
                return;
            }
            self.hydrate_for_user(&mut st, uid);
            let (avatar_due, app_icon_due, state_dirty) = self.pending_work(&st);
            if !avatar_due && !app_icon_due && !state_dirty {
                return;
            }
            let Some(slot) = SharedAvatarSlotGuard::try_acquire(&self.log_dir, uid, &self.control)
            else {
                return;
            };
            st.in_flight = true;
            st.pending_bot_user_id = None;
            slot
        };

        let this = self.clone();
        let initial_uid = uid.to_string();
        let spawned = std::thread::Builder::new()
            .name("discord-avatar-sync".to_string())
            .spawn(move || {
                struct InFlightReset(Arc<Mutex<AvatarSyncState>>);
                impl Drop for InFlightReset {
                    fn drop(&mut self) {
                        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = false;
                    }
                }
                let _reset = InFlightReset(Arc::clone(&this.state));
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    this.run_sync_loop(initial_uid, shared_slot);
                }));
            });

        if spawned.is_err() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight = false;
            log_line("avatar PATCH thread spawn failed; skipping");
        }
    }

    fn persist_state_locked(&self, st: &mut AvatarSyncState, bot_user_id: &str) {
        let entry = BotAvatarSyncEntry {
            avatar_sha256: st.synced_avatar_sha.clone().unwrap_or_default(),
            app_icon_sha256: st.synced_app_icon_sha.clone().unwrap_or_default(),
            avatar_cooldown_until_unix: instant_to_unix_cooldown(st.avatar_cooldown_until),
            app_icon_cooldown_until_unix: instant_to_unix_cooldown(st.app_icon_cooldown_until),
            updated_at: utc_now_iso(),
        };
        if save_persisted_avatar_sync_for_bot(&self.log_dir, bot_user_id, &entry) {
            st.state_dirty = false;
        } else {
            st.state_dirty = true;
        }
    }

    fn run_sync_loop(&self, mut current_uid: String, mut _slot: SharedAvatarSlotGuard) {
        loop {
            if self.control.is_shutdown() {
                break;
            }
            let avatar_due = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                self.hydrate_for_user(&mut st, &current_uid);
                let (a_due, _, _) = self.pending_work(&st);
                a_due
            };

            if avatar_due && !self.control.is_shutdown() {
                let outcome = patch_user_avatar_inner(
                    &self.api_base,
                    &self.token,
                    &self.avatar_data_uri,
                    &self.control,
                );
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match outcome {
                    ProfilePatchOutcome::Ok => {
                        st.synced_avatar_sha = Some(self.avatar_sha256.clone());
                        st.avatar_cooldown_until = None;
                        self.persist_state_locked(&mut st, &current_uid);
                        let short_sha: String = self.avatar_sha256.chars().take(12).collect();
                        log_line(&format!(
                            "synced Discord bot avatar (user={current_uid} sha={short_sha})"
                        ));
                    }
                    ProfilePatchOutcome::RateLimited { wait, global } => {
                        let until = Instant::now() + wait;
                        st.avatar_cooldown_until = Some(until);
                        if global {
                            st.app_icon_cooldown_until = Some(until);
                        }
                        self.persist_state_locked(&mut st, &current_uid);
                    }
                    ProfilePatchOutcome::Failed => {}
                }
            }

            // Re-evaluate app_icon_due AFTER avatar_due so any global 429 or concurrent
            // `/applications/@me` cooldown from ProfileSyncController is honored immediately.
            let app_icon_due = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let (_, i_due, _) = self.pending_work(&st);
                i_due
            };

            if app_icon_due && !self.control.is_shutdown() {
                let outcome = patch_application_icon_inner(
                    &self.api_base,
                    &self.token,
                    &self.avatar_data_uri,
                    &self.control,
                );
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match outcome {
                    ProfilePatchOutcome::Ok => {
                        st.synced_app_icon_sha = Some(self.avatar_sha256.clone());
                        st.app_icon_cooldown_until = None;
                        self.persist_state_locked(&mut st, &current_uid);
                        let short_sha: String = self.avatar_sha256.chars().take(12).collect();
                        log_line(&format!(
                            "synced Discord application icon (user={current_uid} sha={short_sha})"
                        ));
                    }
                    ProfilePatchOutcome::RateLimited { wait, global } => {
                        let until = Instant::now() + wait;
                        st.app_icon_cooldown_until = Some(until);
                        if global {
                            st.avatar_cooldown_until = Some(until);
                        }
                        self.persist_state_locked(&mut st, &current_uid);
                    }
                    ProfilePatchOutcome::Failed => {}
                }
            }

            // Retry flushing any previously failed state write once storage recovers.
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.state_dirty {
                    self.persist_state_locked(&mut st, &current_uid);
                }
            }

            let next_uid = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match st.pending_bot_user_id.take() {
                    Some(uid) if !self.control.is_shutdown() && uid != current_uid => Some(uid),
                    _ => {
                        st.in_flight = false;
                        None
                    }
                }
            };
            match next_uid {
                Some(uid) => {
                    drop(_slot);
                    match SharedAvatarSlotGuard::try_acquire(&self.log_dir, &uid, &self.control) {
                        Some(next_slot) => {
                            _slot = next_slot;
                            current_uid = uid;
                        }
                        None => {
                            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.in_flight = false;
                            break;
                        }
                    }
                }
                None => break,
            }
        }
    }
}

fn spawn_bounded_reply(
    inflight: &Arc<AtomicUsize>,
    token: String,
    channel_id: String,
    text: String,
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
            send_channel_message(&token, &channel_id, &text, reply_id.as_deref(), &control);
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
    let mut bot_roles = BotRoleCache::default();
    let mut role_fetch_cooldowns: HashMap<String, Instant> = HashMap::new();

    let match_busy = Arc::new(AtomicBool::new(false));
    let inflight_replies = Arc::new(AtomicUsize::new(0));
    let inflight_notices = Arc::new(AtomicUsize::new(0));
    let profile_sync = ProfileSyncController::new(
        cfg.token.clone(),
        log_dir.clone(),
        cfg.pbs_name.clone(),
        cfg.refuge_url.clone(),
        control.clone(),
    );
    let avatar_sync = AvatarSyncController::new(
        cfg.token.clone(),
        log_dir.clone(),
        control.clone(),
    );
    let profile_refresh = profile_refresh_interval();
    let mut last_profile_refresh = Instant::now();
    let mut last_refuge_sync_seq = control.refuge_sync_seq();
    let mut match_thread: Option<std::thread::JoinHandle<()>> = None;
    let env_gateway_url = std::env::var("NC2000_DISCORD_GATEWAY_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    while !control.is_shutdown() {
        control.set_discord_connected(false);
        let can_resume = session_id.is_some() && last_seq.is_some();
        let ws_url = gateway_url_with_params(if can_resume {
            resume_gateway_url.as_deref()
        } else {
            env_gateway_url.as_deref()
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
        let mut last_sent_presence: Option<PresenceState> = None;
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

            // Sync Presence immediately whenever match/drain state changes while ready.
            if session_ready {
                let desired_presence = current_presence_state(&match_busy, &control);
                if last_sent_presence != Some(desired_presence) {
                    if !send_ws_json(
                        &mut ws,
                        &json!({ "op": 3, "d": presence_payload(desired_presence) }),
                    ) {
                        break 'conn;
                    }
                    last_sent_presence = Some(desired_presence);
                }
                let current_refuge_seq = control.refuge_sync_seq();
                if current_refuge_seq != last_refuge_sync_seq {
                    last_refuge_sync_seq = current_refuge_seq;
                    last_profile_refresh = Instant::now();
                    profile_sync.trigger_sync();
                }
                if last_profile_refresh.elapsed() >= profile_refresh {
                    last_profile_refresh = Instant::now();
                    profile_sync.trigger_sync();
                    if let Some(uid) = bot_user_id.as_deref() {
                        avatar_sync.trigger_sync(uid);
                    }
                }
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
                                // GUILDS (1 << 0) + GUILD_MESSAGES (1 << 9) delivers managed bot
                                // role metadata plus `msg.mentions` / `msg.mention_roles` without
                                // requiring privileged MESSAGE_CONTENT intent.
                                let initial_presence = current_presence_state(&match_busy, &control);
                                let identify_pkt = json!({
                                    "op": 2,
                                    "d": {
                                        "token": cfg.token,
                                        "intents": DISCORD_GATEWAY_INTENTS,
                                        "properties": {
                                            "os": std::env::consts::OS,
                                            "browser": "nc2000-bot",
                                            "device": "nc2000-bot",
                                        },
                                        "presence": presence_payload(initial_presence)
                                    }
                                });
                                if !send_ws_json(&mut ws, &identify_pkt) {
                                    break 'conn;
                                }
                                last_sent_presence = Some(initial_presence);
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
                                bot_roles.clear();
                                role_fetch_cooldowns.clear();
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
                                    format_presence_state(
                                        last_sent_presence.unwrap_or(PresenceState::Idle)
                                    )
                                ));
                                last_profile_refresh = Instant::now();
                                profile_sync.trigger_sync();
                                if let Some(uid) = bot_user_id.as_deref() {
                                    avatar_sync.trigger_sync(uid);
                                }
                            } else if ev == "RESUMED" {
                                session_ready = true;
                                consecutive_resume_failures = 0;
                                reconnect_delay_ms = RECONNECT_BASE_MS;
                                control.set_discord_connected(true);
                                // Force a fresh op 3 PRESENCE_UPDATE after RESUMED.
                                last_sent_presence = None;
                                log_line("gateway session RESUMED");
                                last_profile_refresh = Instant::now();
                                profile_sync.trigger_sync();
                                if let Some(uid) = bot_user_id.as_deref() {
                                    avatar_sync.trigger_sync(uid);
                                }
                            } else if ev == "GUILD_CREATE" {
                                if let (Some(guild), Some(uid)) =
                                    (pkt.get("d"), bot_user_id.as_deref())
                                {
                                    let found = bot_roles.apply_guild_create(guild, uid);
                                    if !found.is_empty() {
                                        let gid = guild
                                            .get("id")
                                            .and_then(Value::as_str)
                                            .unwrap_or("?");
                                        log_line(&format!(
                                            "tracked managed bot role(s) [{}] for guild={gid}",
                                            found.join(",")
                                        ));
                                    }
                                }
                            } else if ev == "GUILD_ROLE_CREATE" || ev == "GUILD_ROLE_UPDATE" {
                                if let (Some(d), Some(uid)) =
                                    (pkt.get("d"), bot_user_id.as_deref())
                                {
                                    bot_roles.apply_guild_role_upsert(d, uid);
                                }
                            } else if ev == "GUILD_ROLE_DELETE" {
                                if let Some(d) = pkt.get("d") {
                                    bot_roles.apply_guild_role_delete(d);
                                }
                            } else if ev == "GUILD_DELETE" {
                                if let Some(d) = pkt.get("d") {
                                    bot_roles.apply_guild_delete(d);
                                }
                            } else if ev == "MESSAGE_CREATE" {
                                if let (Some(msg), Some(uid)) =
                                    (pkt.get("d"), bot_user_id.as_deref())
                                {
                                    handle_message_create(
                                        msg,
                                        uid,
                                        &mut bot_roles,
                                        &mut role_fetch_cooldowns,
                                        &cfg,
                                        &log_dir,
                                        &control,
                                        &match_busy,
                                        &inflight_replies,
                                        &inflight_notices,
                                        &profile_sync,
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
    bot_roles: &mut BotRoleCache,
    role_fetch_cooldowns: &mut HashMap<String, Instant>,
    cfg: &DiscordConfig,
    log_dir: &PathBuf,
    control: &ServiceControl,
    match_busy: &Arc<AtomicBool>,
    inflight_replies: &Arc<AtomicUsize>,
    inflight_notices: &Arc<AtomicUsize>,
    profile_sync: &ProfileSyncController,
    match_thread: &mut Option<std::thread::JoinHandle<()>>,
) {
    let ch = msg.get("channel_id").and_then(Value::as_str).unwrap_or("");
    if ch != cfg.channel_id {
        return;
    }
    let guild_id = msg.get("guild_id").and_then(Value::as_str);
    let mut matched =
        is_challenge_mention_with_roles(msg, bot_user_id, &bot_roles.roles_for_guild(guild_id));

    if !matched {
        let has_role_mentions = msg
            .get("mention_roles")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty());
        let is_non_bot_author = msg.get("author").is_none_or(|author| {
            author.get("id").and_then(Value::as_str) != Some(bot_user_id)
                && author.get("bot").and_then(Value::as_bool) != Some(true)
        });

        // If a role mention arrives before GUILD_CREATE populates `bot_roles`, perform
        // a one-shot REST lookup (rate-limited per guild) so the first mention isn't missed.
        if is_non_bot_author && has_role_mentions {
            if let Some(gid) = guild_id.filter(|s| !s.is_empty()) {
                if !bot_roles.has_guild(gid) {
                    let now = Instant::now();
                    let cooling_down = role_fetch_cooldowns.get(gid).is_some_and(|until| now < *until);
                    if !cooling_down {
                        if let Some(roles) = fetch_guild_roles(&cfg.token, gid) {
                            let found = bot_roles.apply_guild_roles(gid, &roles, bot_user_id);
                            role_fetch_cooldowns.remove(gid);
                            if !found.is_empty() {
                                log_line(&format!(
                                    "fetched managed bot role(s) [{}] for guild={gid} via REST",
                                    found.join(",")
                                ));
                            }
                            matched = is_challenge_mention_with_roles(
                                msg,
                                bot_user_id,
                                &bot_roles.roles_for_guild(Some(gid)),
                            );
                        } else {
                            role_fetch_cooldowns.insert(
                                gid.to_string(),
                                now + Duration::from_secs(DISCORD_REST_ROLES_RETRY_COOLDOWN_SECS),
                            );
                        }
                    }
                }
            }
        }
    }

    if !matched {
        return;
    }
    let reply_id = msg.get("id").and_then(Value::as_str).map(str::to_string);

    // Acquire MatchGuard BEFORE re-checking `is_draining()` to close the TOCTOU window
    // between mention arrival and drain acknowledgement.
    let match_guard = control.enter_match();
    if control.is_draining() {
        drop(match_guard);
        log_line("refuge_fallback=draining");
        spawn_bounded_reply(
            inflight_replies,
            cfg.token.clone(),
            cfg.channel_id.clone(),
            format_refuge_fallback(RefugeFallbackKind::Draining, &cfg.refuge_url),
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
        log_line("refuge_fallback=match_busy");
        spawn_bounded_reply(
            inflight_replies,
            cfg.token.clone(),
            cfg.channel_id.clone(),
            format_refuge_fallback(RefugeFallbackKind::MatchBusy, &cfg.refuge_url),
            reply_id,
            control.clone(),
        );
        return;
    }

    if let Some(prev) = match_thread.take() {
        let _ = prev.join();
    }

    let busy_flag = Arc::clone(match_busy);
    let inflight_notices_clone = Arc::clone(inflight_notices);
    let profile_sync_clone = profile_sync.clone();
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
                probe_driver: false,
                events_stdout: false,
                log_dir: Some(log_dir_clone.to_string_lossy().into_owned()),
                belief_prior: None,
                pick_prior: None,
                quiet: false,
            };

            let mut replied = false;
            let entry_succeeded = Cell::new(false);
            let busy_notice = BusyNoticeTracker::new(
                cfg_clone.token.clone(),
                cfg_clone.channel_id.clone(),
                cfg_clone.refuge_url.clone(),
                ctrl_clone.clone(),
                inflight_notices_clone,
            );
            struct BusyNoticeGuard<'a>(&'a BusyNoticeTracker);
            impl Drop for BusyNoticeGuard<'_> {
                fn drop(&mut self) {
                    self.0.finish();
                }
            }
            let _busy_notice_guard = BusyNoticeGuard(&busy_notice);

            let shutdown_ctrl = ctrl_clone.clone();
            let run_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                castle::run_with_match_hooks(
                    args,
                    move || shutdown_ctrl.is_shutdown(),
                    |status, reason, room_url| {
                        if replied {
                            return;
                        }
                        replied = true;
                        let text = if status == "success" {
                            entry_succeeded.set(true);
                            log_line(&format!(
                                "Castle entry_status={status} reason={}",
                                reason.unwrap_or("none")
                            ));
                            format!("{}\n{}", cfg_clone.greet_text, room_title_link(room_url))
                        } else {
                            log_line(&format!(
                                "Castle entry_status={status} reason={} refuge_fallback=room_unavailable",
                                reason.unwrap_or("none")
                            ));
                            format_refuge_fallback(
                                RefugeFallbackKind::RoomUnavailable,
                                &cfg_clone.refuge_url,
                            )
                        };
                        send_channel_message(
                            &cfg_clone.token,
                            &cfg_clone.channel_id,
                            &text,
                            reply_id.as_deref(),
                            &ctrl_clone,
                        );
                    },
                    || {
                        if entry_succeeded.get() {
                            busy_notice.on_match_start();
                        }
                    },
                )
            }));

            busy_notice.finish();
            profile_sync_clone.trigger_sync();

            let (post_outcome, trigger) = match &run_outcome {
                Ok(Ok(outcome)) => (
                    PostRunOutcome::Completed(outcome.as_deref()),
                    outcome.as_deref().unwrap_or("none"),
                ),
                Ok(Err(err)) => {
                    log_line(&format!("Castle match error: {err}"));
                    (PostRunOutcome::Error, "err")
                }
                Err(_) => {
                    log_line("Castle match panicked (isolated cleanly)");
                    (PostRunOutcome::Panicked, "panic")
                }
            };

            if let Some(kind) = post_run_fallback_kind(
                replied,
                entry_succeeded.get(),
                ctrl_clone.is_shutdown(),
                post_outcome,
            ) {
                let tag = match kind {
                    RefugeFallbackKind::MidMatchError => "mid_match_error",
                    RefugeFallbackKind::RoomUnavailable => "room_unavailable",
                    RefugeFallbackKind::Draining => "draining",
                    RefugeFallbackKind::MatchBusy => "match_busy",
                };
                log_line(&format!("refuge_fallback={tag} trigger={trigger}"));
                let text = format_refuge_fallback(kind, &cfg_clone.refuge_url);
                send_channel_message(
                    &cfg_clone.token,
                    &cfg_clone.channel_id,
                    &text,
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

#[cfg(test)]
mod role_lookup_tests {
    use super::*;

    #[test]
    fn cold_cache_direct_mention_with_another_role_skips_rest_lookup() {
        let cfg = DiscordConfig {
            token: String::new(), // fetch_guild_roles returns before doing any I/O.
            channel_id: "64".into(),
            room: String::new(),
            pbs_name: String::new(),
            pbs_pass: String::new(),
            pbs_msg: String::new(),
            greet_text: String::new(),
            refuge_url: String::new(),
            host_timeout_sec: 0,
            team_dir: None,
        };
        let mut msg = json!({
            "guild_id": "51", "channel_id": "64", "author": {"id": "19"},
            "mentions": [{"id": "42"}], "mention_roles": ["73"]
        });
        let mut cache = BotRoleCache::default();
        let mut cooldowns = HashMap::new();
        let profile_sync = ProfileSyncController::new(
            String::new(),
            PathBuf::new(),
            String::new(),
            String::new(),
            ServiceControl::new(),
        );
        let mut dispatch = |msg: &Value| {
            // A busy match and a full reply queue suppress both outbound actions.
            handle_message_create(
                msg,
                "42",
                &mut cache,
                &mut cooldowns,
                &cfg,
                &PathBuf::new(),
                &ServiceControl::new(),
                &Arc::new(AtomicBool::new(true)),
                &Arc::new(AtomicUsize::new(MAX_INFLIGHT_REPLIES)),
                &Arc::new(AtomicUsize::new(0)),
                &profile_sync,
                &mut None,
            );
            cooldowns.remove("51").is_some()
        };
        assert!(!dispatch(&msg), "direct mention initiated a role lookup");
        msg["mentions"] = json!([]);
        assert!(dispatch(&msg), "role-only mention should initiate a lookup");
    }
}
