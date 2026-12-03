//! Ultra-forgiving, self-bootstrapping consumer configuration for `nc2000-bot`.
//!
//! Only host-local secrets, identities, and paths live here. All search budgets,
//! policies, protocol rules, retry schedules, and log formats are owned by the binary.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::logger::create_unique_file;

pub const DEFAULT_CHANNEL_ID: &str = "989231786288611388";
pub const DEFAULT_ROOM: &str = "K";
pub const DEFAULT_PBS_NAME: &str = "NC2000Bot";
pub const DEFAULT_PBS_PASS: &str = "nc2000pass";
pub const DEFAULT_PBS_MSG: &str = "よろしくお願いします";
pub const DEFAULT_GREET_TEXT: &str = "よろしくお願いします";
pub const DEFAULT_HOST_TIMEOUT_SEC: u64 = 240;
pub const DEFAULT_PS_SERVER: &str = "ws://127.0.0.1:8000/showdown/websocket";
pub const DEFAULT_PS_FORMAT: &str = "gen2nintendocup2000noohkostadium2strict";
pub const DEFAULT_PS_LOBBY: &str = "lobby";

const DEFAULT_CONFIG_TEMPLATE: &str = r#"{
  "log_dir": "./logs",
  "discord": {
    "token": "",
    "channel_id": "989231786288611388",
    "room": "K",
    "name": "NC2000Bot",
    "pass": "nc2000pass",
    "msg": "よろしくお願いします",
    "greet_text": "よろしくお願いします",
    "team_dir": ""
  },
  "ps": [
    {
      "enabled": false,
      "name": "MyPSBot",
      "server": "ws://127.0.0.1:8000/showdown/websocket",
      "team_dir": ""
    }
  ]
}
"#;

#[derive(Clone, Debug)]
pub struct DiscordConfig {
    pub token: String,
    pub channel_id: String,
    pub room: String,
    pub pbs_name: String,
    pub pbs_pass: String,
    pub pbs_msg: String,
    pub greet_text: String,
    pub host_timeout_sec: u64,
    pub team_dir: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct PsAccountConfig {
    pub name: String,
    pub server: String,
    pub password: String,
    pub team_dir: Option<PathBuf>,
    pub lobby: String,
    pub accept: String,
    pub mode: String,
    pub dynamic_open_token: String,
}

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub config_path: PathBuf,
    pub base_dir: PathBuf,
    pub log_dir: PathBuf,
    pub discord: Option<DiscordConfig>,
    pub ps: Vec<PsAccountConfig>,
}

impl AppConfig {
    pub fn has_any_service(&self) -> bool {
        self.discord.is_some() || !self.ps.is_empty()
    }
}

pub enum ConfigResolution {
    Loaded(AppConfig),
    Bootstrapped(PathBuf),
}

/// Strip UTF-8 BOM, `//` line comments, `/* ... */` block comments, and trailing
/// commas outside JSON string literals so minor human/AI edits never break startup.
pub fn sanitize_forgiving_json(raw: &str) -> String {
    let input = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let bytes = input.as_bytes();
    let len = bytes.len();

    // Pass 1: strip comments while preserving string literals verbatim.
    let mut no_comments = Vec::with_capacity(len);
    let mut i = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    while i < len {
        let b = bytes[i];
        if in_str {
            no_comments.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            no_comments.push(b);
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            let mut k = i + 2;
            let mut newlines = 0usize;
            while k + 1 < len && !(bytes[k] == b'*' && bytes[k + 1] == b'/') {
                if bytes[k] == b'\n' {
                    newlines += 1;
                }
                k += 1;
            }
            if k + 1 < len {
                no_comments.extend(std::iter::repeat_n(b'\n', newlines));
                i = k + 2;
            } else {
                // Leave unterminated block comments intact so JSON parsing rejects truncated files.
                no_comments.extend_from_slice(&bytes[start..]);
                i = len;
            }
            continue;
        }
        no_comments.push(b);
        i += 1;
    }

    // Pass 2: strip trailing commas before `}` or `]` outside string literals.
    let n2 = no_comments.len();
    let mut out = Vec::with_capacity(n2);
    let mut j = 0usize;
    in_str = false;
    escaped = false;
    while j < n2 {
        let b = no_comments[j];
        if in_str {
            out.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            j += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push(b);
            j += 1;
            continue;
        }
        if b == b',' {
            let mut k = j + 1;
            while k < n2 && no_comments[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < n2 && (no_comments[k] == b'}' || no_comments[k] == b']') {
                j += 1;
                continue;
            }
        }
        out.push(b);
        j += 1;
    }

    String::from_utf8_lossy(&out).into_owned()
}

/// Discover an existing config file (or bootstrap a template on first launch).
pub fn discover_or_bootstrap(
    explicit_path: Option<&Path>,
    exe_dir: &Path,
    cwd: &Path,
) -> Result<ConfigResolution, String> {
    if let Some(p) = explicit_path {
        let resolved = if p.is_absolute() {
            p.to_path_buf()
        } else {
            cwd.join(p)
        };
        if !resolved.exists() {
            return Err(format!(
                "設定ファイルが見つかりません: {}",
                resolved.display()
            ));
        }
        return Ok(ConfigResolution::Loaded(load_config(&resolved)?));
    }

    let candidates = [
        exe_dir.join("nc2000-bot.json"),
        cwd.join("nc2000-bot.json"),
        exe_dir.join("private").join("nc2000-bot.json"),
        cwd.join("private").join("nc2000-bot.json"),
        exe_dir.join("pbs-bot.config.json"),
        cwd.join("pbs-bot.config.json"),
        exe_dir.join("private").join("pbs-bot.config.json"),
        cwd.join("private").join("pbs-bot.config.json"),
    ];

    for cand in &candidates {
        if cand.is_file() {
            return Ok(ConfigResolution::Loaded(load_config(cand)?));
        }
    }

    // No config found: bootstrap a clean template next to the binary (falling back to CWD).
    let target = if is_dir_writable(exe_dir) {
        exe_dir.join("nc2000-bot.json")
    } else {
        cwd.join("nc2000-bot.json")
    };
    write_template_file(&target)?;
    Ok(ConfigResolution::Bootstrapped(target))
}

fn is_dir_writable(dir: &Path) -> bool {
    match create_unique_file(dir, ".nc2000-write-probe", None) {
        Ok((file, probe)) => {
            drop(file);
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn write_template_file(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("設定ディレクトリを作成できません ({}): {e}", parent.display()))?;
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .map_err(|e| format!("初期設定ファイルを作成できません ({}): {e}", path.display()))?;
    file.write_all(DEFAULT_CONFIG_TEMPLATE.as_bytes())
        .map_err(|e| {
            let _ = fs::remove_file(path);
            format!("初期設定ファイルを作成できません ({}): {e}", path.display())
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Load and normalize a config file (`nc2000-bot.json` or legacy `pbs-bot.config.json`).
pub fn load_config(path: &Path) -> Result<AppConfig, String> {
    let abs_path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let base_dir = abs_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let raw = fs::read_to_string(&abs_path)
        .map_err(|e| format!("設定ファイルを読めません ({}): {e}", abs_path.display()))?;
    let sanitized = sanitize_forgiving_json(&raw);
    let root_val: Value = serde_json::from_str(&sanitized).map_err(|e| {
        format!(
            "設定ファイルの JSON 構文エラー ({}): {e}\n括弧や引用符の閉じ忘れを確認してください。",
            abs_path.display()
        )
    })?;
    let root = root_val.as_object().ok_or_else(|| {
        format!(
            "設定ファイル ({}) のルートは JSON オブジェクト ({{ ... }}) である必要があります。",
            abs_path.display()
        )
    })?;

    // Resolve log_dir (default: <base_dir>/logs)
    let log_dir_str = first_non_empty(&[
        env_non_empty("NC2000_LOG_DIR"),
        get_str(root, &["log_dir", "logDir"]),
    ])
    .unwrap_or_else(|| "./logs".to_string());
    let log_dir = resolve_rel(&base_dir, &log_dir_str);

    // Parse Discord section (supports nested `discord: { ... }` OR legacy flat `pbs-bot.config.json`)
    let discord = parse_discord_section(root, &base_dir);

    // Parse PS accounts array (`ps: [ ... ]`)
    let ps = parse_ps_section(root, &base_dir);

    Ok(AppConfig {
        config_path: abs_path,
        base_dir,
        log_dir,
        discord,
        ps,
    })
}

fn parse_discord_section(root: &Map<String, Value>, base_dir: &Path) -> Option<DiscordConfig> {
    let disc_obj = root.get("discord").and_then(Value::as_object);
    if let Some(obj) = disc_obj {
        if obj.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
    }

    let get_disc_str = |keys: &[&str]| -> Option<String> {
        disc_obj
            .and_then(|o| get_str(o, keys))
            .or_else(|| get_str(root, keys))
    };

    let token = first_non_empty(&[
        env_non_empty("DISCORD_TOKEN"),
        get_disc_str(&["token", "discordToken", "discord_token"]),
    ])
    .filter(|t| !is_placeholder_secret(t))?;

    let channel_id = first_non_empty(&[
        env_non_empty("APPROVED_CHANNEL_ID"),
        get_disc_str(&["channel_id", "approvedChannelId", "channelId"]),
        disc_obj.and_then(extract_legacy_channel_ids),
        extract_legacy_channel_ids(root),
    ])
    .unwrap_or_else(|| DEFAULT_CHANNEL_ID.to_string());

    let room = first_non_empty(&[
        env_non_empty("PBS_ROOM"),
        get_disc_str(&["room", "pbsRoom", "pbs_room"]),
    ])
    .unwrap_or_else(|| DEFAULT_ROOM.to_string());

    let pbs_name = first_non_empty(&[
        env_non_empty("PBS_NAME"),
        get_disc_str(&["name", "pbsName", "pbs_name"]),
    ])
    .unwrap_or_else(|| DEFAULT_PBS_NAME.to_string());

    let pbs_pass = first_non_empty(&[
        env_non_empty("PBS_PASS"),
        get_disc_str(&["pass", "pbsPass", "pbs_pass"]),
    ])
    .unwrap_or_else(|| DEFAULT_PBS_PASS.to_string());

    let pbs_msg = first_non_empty(&[
        env_non_empty("PBS_MSG"),
        get_disc_str(&["msg", "pbsMsg", "pbs_msg"]),
    ])
    .unwrap_or_else(|| DEFAULT_PBS_MSG.to_string());

    let greet_text = first_non_empty(&[
        env_non_empty("ROOM_ENTER_GREET_TEXT"),
        get_disc_str(&["greet_text", "roomEnterGreetText", "greetText"]),
    ])
    .unwrap_or_else(|| DEFAULT_GREET_TEXT.to_string());

    let host_timeout_sec = env_non_empty("HOST_TIMEOUT_SEC")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            disc_obj
                .and_then(|o| get_u64(o, &["host_timeout_sec", "hostTimeoutSec"]))
                .or_else(|| get_u64(root, &["host_timeout_sec", "hostTimeoutSec"]))
        })
        .unwrap_or(DEFAULT_HOST_TIMEOUT_SEC);

    let team_dir = first_non_empty(&[
        env_non_empty("PBS_TEAM_DIR"),
        get_disc_str(&["team_dir", "teamDir"]),
    ])
    .map(|s| resolve_rel(base_dir, &s));

    Some(DiscordConfig {
        token,
        channel_id,
        room,
        pbs_name,
        pbs_pass,
        pbs_msg,
        greet_text,
        host_timeout_sec,
        team_dir,
    })
}

fn parse_ps_section(root: &Map<String, Value>, base_dir: &Path) -> Vec<PsAccountConfig> {
    let Some(arr) = root.get("ps").and_then(Value::as_array) else {
        return Vec::new();
    };
    let env_open_token = env_non_empty("NC2000_DYNAMIC_OPEN_TOKEN").unwrap_or_default();
    let mut out = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj.get("enabled").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        let Some(name) = get_str(obj, &["name", "username"]) else {
            continue;
        };
        if is_placeholder_secret(&name) {
            continue;
        }
        let server = get_str(obj, &["server", "url"]).unwrap_or_else(|| DEFAULT_PS_SERVER.to_string());
        let password = get_str(obj, &["password", "pass"]).unwrap_or_default();
        let team_dir = get_str(obj, &["team_dir", "teamDir"]).map(|s| resolve_rel(base_dir, &s));
        let lobby = get_str(obj, &["lobby"]).unwrap_or_else(|| DEFAULT_PS_LOBBY.to_string());
        let accept = get_str(obj, &["accept"]).unwrap_or_else(|| "any".to_string());
        let mode_raw = get_str(obj, &["mode"]).unwrap_or_else(|| "blind".to_string());
        let mode = if mode_raw.eq_ignore_ascii_case("open") {
            "open".to_string()
        } else {
            "blind".to_string()
        };
        let dynamic_open_token = get_str(obj, &["dynamic_open_token", "dynamicOpenToken"])
            .unwrap_or_else(|| env_open_token.clone());

        out.push(PsAccountConfig {
            name,
            server,
            password,
            team_dir,
            lobby,
            accept,
            mode,
            dynamic_open_token,
        });
    }
    out
}

fn extract_legacy_channel_ids(obj: &Map<String, Value>) -> Option<String> {
    let val = obj.get("channelIds").or_else(|| obj.get("channel_ids"))?;
    match val {
        Value::String(s) if !s.trim().is_empty() => {
            let first = s.split(',').next()?.trim();
            if first.is_empty() {
                None
            } else {
                Some(first.to_string())
            }
        }
        Value::Array(arr) => arr.iter().find_map(value_as_non_empty_string),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn get_str(obj: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            if let Some(s) = value_as_non_empty_string(v) {
                return Some(s);
            }
        }
    }
    None
}

fn get_u64(obj: &Map<String, Value>, keys: &[&str]) -> Option<u64> {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            match v {
                Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        return Some(u);
                    }
                }
                Value::String(s) => {
                    if let Ok(u) = s.trim().parse::<u64>() {
                        return Some(u);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn value_as_non_empty_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        }
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn first_non_empty(opts: &[Option<String>]) -> Option<String> {
    opts.iter().flatten().next().cloned()
}

fn is_placeholder_secret(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    let up = t.to_ascii_uppercase();
    up.starts_with("YOUR_")
        || up.contains("CHANGE_ME")
        || up.contains("PLACEHOLDER")
        || t.contains("ここに")
}

fn resolve_rel(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}
