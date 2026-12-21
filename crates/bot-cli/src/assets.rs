//! Embedded static assets, metadata, provenance, and lightweight UTC timestamps.

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use nc2000_engine::dex::Dex;
use nc2000_engine::validate::Learnsets;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::castle::legacy_brain::brain_metadata;

pub const EMBEDDED_DEX_JSON: &str = include_str!("../../../data/gen2stadium2.json");
pub const EMBEDDED_LEARNSETS_JSON: &str = include_str!("../../../data/learnsets-gen2.json");
pub const EMBEDDED_TEAM_POOL_V5_JSON: &str =
    include_str!("../../../data/team-pool-v5/team-pool.json");
pub const EMBEDDED_BELIEF_POOL_V3_JSON: &str =
    include_str!("../../../data/belief-pool-v3/belief-pool.json");
pub const EMBEDDED_LIVE_SEARCH_JSON: &str = include_str!("../../../data/live-search.json");
pub const EMBEDDED_SEARCH_PROFILES_JSON: &str = include_str!("../../../data/search-profiles.json");
pub const EMBEDDED_BOT_AVATAR_PNG: &[u8] = include_bytes!("../assets/alphared-icon.png");

pub const BOT_DISPLAY_NAME: &str = "AlphaRed";
pub const GIT_SHA: &str = env!("NC2000_GIT_SHA");
pub const COMMIT_TS_STR: &str = env!("NC2000_COMMIT_TS");
pub const BUILD_TARGET: &str = env!("NC2000_TARGET");
pub const BUILD_TARGET_CPU: &str = env!("NC2000_TARGET_CPU");
pub const BINARY_VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn commit_timestamp() -> u64 {
    COMMIT_TS_STR.parse::<u64>().unwrap_or(0)
}

#[derive(Clone, Debug, Deserialize)]
pub struct LiveSearchConfig {
    pub battle: HashMap<String, u32>,
    #[serde(rename = "unknownPreview")]
    pub unknown_preview: u32,
}

impl LiveSearchConfig {
    pub fn adaptive_cap(&self) -> u32 {
        self.battle.get("adaptive").copied().unwrap_or(243_000)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct SearchProfile {
    pub c: f64,
    pub iterations: u32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SearchProfiles {
    pub blind: SearchProfile,
    pub open: SearchProfile,
}

pub fn live_search() -> &'static LiveSearchConfig {
    static CFG: OnceLock<LiveSearchConfig> = OnceLock::new();
    CFG.get_or_init(|| {
        serde_json::from_str(EMBEDDED_LIVE_SEARCH_JSON).expect("embedded live-search.json")
    })
}

pub fn search_profiles() -> &'static SearchProfiles {
    static CFG: OnceLock<SearchProfiles> = OnceLock::new();
    CFG.get_or_init(|| {
        serde_json::from_str(EMBEDDED_SEARCH_PROFILES_JSON)
            .expect("embedded search-profiles.json")
    })
}

pub fn load_dex() -> Dex {
    Dex::from_json(EMBEDDED_DEX_JSON).expect("embedded gen2stadium2.json")
}

pub fn load_learnsets() -> Learnsets {
    Learnsets::from_json(EMBEDDED_LEARNSETS_JSON).expect("embedded learnsets-gen2.json")
}

pub fn binary_sha256() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| std::fs::read(p).ok())
            .map(|bytes| sha256_hex(&bytes))
            .unwrap_or_else(|| "unknown".to_string())
    })
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Standard RFC 4648 Base64 encoder (zero external crate dependencies).
pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut chunks = bytes.chunks_exact(3);
    for chunk in &mut chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    match chunks.remainder() {
        [a] => {
            let n = (*a as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = ((*a as u32) << 16) | ((*b as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// SHA-256 hex digest of the embedded AlphaRed Discord bot avatar PNG.
pub fn bot_avatar_sha256() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| sha256_hex(EMBEDDED_BOT_AVATAR_PNG))
}

/// Discord Data URI (`data:image/png;base64,...`) for the embedded bot avatar PNG.
pub fn bot_avatar_data_uri() -> &'static str {
    static URI: OnceLock<String> = OnceLock::new();
    URI.get_or_init(|| format!("data:image/png;base64,{}", base64_encode(EMBEDDED_BOT_AVATAR_PNG)))
}

pub fn policy_epoch() -> &'static str {
    brain_metadata().policy_epoch
}

pub fn castle_policy_epoch() -> &'static str {
    brain_metadata().castle_policy_epoch
}

pub fn version_info() -> Value {
    let meta = brain_metadata();
    json!({
        "binary_version": BINARY_VERSION,
        "engine_git_sha": GIT_SHA,
        "policy_epoch": meta.policy_epoch,
        "castle_policy_epoch": meta.castle_policy_epoch,
        "target": BUILD_TARGET,
        "target_cpu": BUILD_TARGET_CPU,
        "binary_sha256": binary_sha256(),
    })
}

pub fn short_git_sha() -> &'static str {
    let n = GIT_SHA.len().min(7);
    &GIT_SHA[..n]
}

pub fn short_policy_label() -> &'static str {
    let pe = policy_epoch();
    pe.strip_prefix("policy-").unwrap_or(pe)
}

pub fn presence_label() -> String {
    format!("{BOT_DISPLAY_NAME} {} | 待機中", short_policy_label())
}

pub fn provenance(client: &str, mode: &str, ruleset: &str) -> Value {
    let meta = brain_metadata();
    json!({
        "client": client,
        "binary_version": BINARY_VERSION,
        "engine_git_sha": GIT_SHA,
        "policy_epoch": meta.policy_epoch,
        "castle_policy_epoch": meta.castle_policy_epoch,
        "binary_sha256": binary_sha256(),
        "mode": mode,
        "ruleset": ruleset,
    })
}

/// Current UTC Unix timestamp in seconds.
pub fn utc_now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Format current UTC time as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn utc_now_iso() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let (y, m, d, hh, mm, ss) = civil_from_unix(secs);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{millis:03}Z")
}

/// Parse an RFC 3339 / ISO-8601 UTC (or fixed-offset) timestamp into Unix seconds.
/// Accepts `YYYY-MM-DDTHH:MM:SS[.frac](Z|±HH:MM)`.
pub fn parse_utc_iso_unix(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let b = s.as_bytes();
    if b.len() < 20 {
        return None;
    }
    if b[4] != b'-' || b[7] != b'-' || (b[10] != b'T' && b[10] != b't') || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let year = parse_ascii_u32(&b[0..4])? as i64;
    let month = parse_ascii_u32(&b[5..7])?;
    let day = parse_ascii_u32(&b[8..10])?;
    let hour = parse_ascii_u32(&b[11..13])?;
    let minute = parse_ascii_u32(&b[14..16])?;
    let second = parse_ascii_u32(&b[17..19])?;

    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let is_leap_second = second == 60;
    let clamped_second = second.min(59);

    let mut idx = 19usize;
    if idx < b.len() && b[idx] == b'.' {
        idx += 1;
        let frac_start = idx;
        while idx < b.len() && b[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == frac_start {
            return None;
        }
    }

    let tz = &b[idx..];
    let offset_secs: i64 = match tz {
        [b'Z'] | [b'z'] => 0,
        [sign @ (b'+' | b'-'), h1, h2, b':', m1, m2] => {
            let tz_h = parse_ascii_u32(&[*h1, *h2])?;
            let tz_m = parse_ascii_u32(&[*m1, *m2])?;
            if tz_h > 23 || tz_m > 59 {
                return None;
            }
            let mag = (tz_h as i64) * 3600 + (tz_m as i64) * 60;
            if *sign == b'+' { mag } else { -mag }
        }
        _ => return None,
    };

    let days = days_from_civil(year, month, day);
    let local_secs = days
        .checked_mul(86_400)?
        .checked_add((hour as i64) * 3600 + (minute as i64) * 60 + (clamped_second as i64))?;
    let unix_secs = local_secs.checked_sub(offset_secs)?;
    if is_leap_second {
        let (_, utc_m, utc_d, utc_hh, utc_mm, _) = civil_from_unix(unix_secs);
        let valid_leap_slot =
            utc_hh == 23 && utc_mm == 59 && ((utc_m == 6 && utc_d == 30) || (utc_m == 12 && utc_d == 31));
        if !valid_leap_slot {
            return None;
        }
    }
    Some(unix_secs)
}

/// Parse a Google Sheets / Forms timestamp into UTC Unix seconds.
///
/// Accepts:
/// - RFC 3339 / ISO-8601 timestamps with explicit `Z` or `±HH:MM` offset
///   (honoring the embedded offset, ignoring `default_offset_secs`).
/// - Naive Google Sheets date-times interpreted in `default_offset_secs`
///   (e.g., `+32400` for JST / `Asia/Tokyo`):
///   - `M/D/YYYY H:MM[:SS[.frac]]` (US sheet locale, e.g. `12/6/2026 15:58:00`)
///   - `YYYY/M/D H:MM[:SS[.frac]]` (Japanese sheet locale, e.g. `2026/12/6 15:58:00`)
///   - `YYYY-M-D H:MM[:SS[.frac]]` (space-separated ISO date-time without offset)
pub fn parse_sheet_timestamp_unix(raw: &str, default_offset_secs: i64) -> Option<i64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(ts) = parse_utc_iso_unix(s) {
        return Some(ts);
    }

    let mut parts = s.split_ascii_whitespace();
    let date_part = parts.next()?;
    let time_part = parts.next()?;
    if parts.next().is_some() {
        return None;
    }

    let (year, month, day) = if date_part.contains('/') {
        let mut d = date_part.split('/');
        let a = d.next()?;
        let b = d.next()?;
        let c = d.next()?;
        if d.next().is_some() {
            return None;
        }
        if a.len() == 4 && (1..=2).contains(&b.len()) && (1..=2).contains(&c.len()) {
            (
                parse_ascii_u32(a.as_bytes())? as i64,
                parse_ascii_u32(b.as_bytes())?,
                parse_ascii_u32(c.as_bytes())?,
            )
        } else if c.len() == 4 && (1..=2).contains(&a.len()) && (1..=2).contains(&b.len()) {
            (
                parse_ascii_u32(c.as_bytes())? as i64,
                parse_ascii_u32(a.as_bytes())?,
                parse_ascii_u32(b.as_bytes())?,
            )
        } else {
            return None;
        }
    } else if date_part.contains('-') {
        let mut d = date_part.split('-');
        let a = d.next()?;
        let b = d.next()?;
        let c = d.next()?;
        if d.next().is_some() {
            return None;
        }
        if a.len() != 4 || !(1..=2).contains(&b.len()) || !(1..=2).contains(&c.len()) {
            return None;
        }
        (
            parse_ascii_u32(a.as_bytes())? as i64,
            parse_ascii_u32(b.as_bytes())?,
            parse_ascii_u32(c.as_bytes())?,
        )
    } else {
        return None;
    };

    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return None;
    }

    let mut t = time_part.split(':');
    let hh_str = t.next()?;
    let mm_str = t.next()?;
    let ss_opt = t.next();
    if t.next().is_some() {
        return None;
    }
    if !(1..=2).contains(&hh_str.len()) || mm_str.len() != 2 {
        return None;
    }
    let hour = parse_ascii_u32(hh_str.as_bytes())?;
    let minute = parse_ascii_u32(mm_str.as_bytes())?;
    let second = match ss_opt {
        None => 0u32,
        Some(ss_raw) => {
            let ss_int = match ss_raw.split_once('.') {
                Some((whole, frac)) => {
                    if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
                        return None;
                    }
                    whole
                }
                None => ss_raw,
            };
            if ss_int.len() != 2 {
                return None;
            }
            parse_ascii_u32(ss_int.as_bytes())?
        }
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let local_secs = days
        .checked_mul(86_400)?
        .checked_add((hour as i64) * 3600 + (minute as i64) * 60 + (second as i64))?;
    local_secs.checked_sub(default_offset_secs)
}

fn parse_ascii_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut val = 0u32;
    for &ch in bytes {
        if !ch.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((ch - b'0') as u32)?;
    }
    Some(val)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
            if is_leap { 29 } else { 28 }
        }
        _ => 0,
    }
}

/// Howard Hinnant's days-from-civil algorithm (UTC, inverse of `civil_from_unix`).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if month > 2 { month - 3 } else { month + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Format current UTC time safe for filenames (`YYYY-MM-DDTHH-MM-SS-mmmZ`).
pub fn utc_now_file_stamp() -> String {
    utc_now_iso().replace([':', '.'], "-")
}

/// Cryptographic OS entropy (via `RandomState`, backed by OS CSPRNG) mixed with
/// monotonic counter, PID, and nanosecond timestamp — prevents seed collisions
/// across restarts or simultaneous launches without adding extra crates.
pub fn os_entropy_u64() -> u64 {
    static CTR: AtomicU64 = AtomicU64::new(1);
    let c = CTR.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut h = RandomState::new().build_hasher();
    h.write_u64(nanos);
    h.write_u32(std::process::id());
    h.write_u64(c);
    h.finish()
}

/// Howard Hinnant's civil-from-days algorithm (UTC).
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m, d, hh, mm, ss)
}
