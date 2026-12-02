//! Embedded static assets, metadata, provenance, and lightweight UTC timestamps.

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use nc2000_bot::compiled_preview;
use nc2000_engine::dex::Dex;
use nc2000_engine::validate::Learnsets;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const EMBEDDED_DEX_JSON: &str = include_str!("../../../data/gen2stadium2.json");
pub const EMBEDDED_LEARNSETS_JSON: &str = include_str!("../../../data/learnsets-gen2.json");
pub const EMBEDDED_I18N_JA_JSON: &str = include_str!("../../../data/i18n-ja.json");
pub const EMBEDDED_TEAM_POOL_V4_JSON: &str =
    include_str!("../../../data/team-pool-v4/team-pool.json");
pub const EMBEDDED_BELIEF_POOL_V3_JSON: &str =
    include_str!("../../../data/belief-pool-v3/belief-pool.json");
pub const EMBEDDED_LIVE_SEARCH_JSON: &str = include_str!("../../../data/live-search.json");
pub const EMBEDDED_SEARCH_PROFILES_JSON: &str = include_str!("../../../data/search-profiles.json");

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
    #[allow(dead_code)]
    #[serde(rename = "defaultStrength")]
    pub default_strength: String,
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

#[derive(Clone, Debug, Deserialize)]
pub struct I18nJa {
    pub species: HashMap<String, String>,
    pub moves: HashMap<String, String>,
    pub items: HashMap<String, String>,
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

pub fn i18n_ja() -> &'static I18nJa {
    static DATA: OnceLock<I18nJa> = OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str(EMBEDDED_I18N_JA_JSON).expect("embedded i18n-ja.json")
    })
}

pub fn load_dex() -> Dex {
    Dex::from_json(EMBEDDED_DEX_JSON).expect("embedded gen2stadium2.json")
}

pub fn load_learnsets() -> Learnsets {
    Learnsets::from_json(EMBEDDED_LEARNSETS_JSON).expect("embedded learnsets-gen2.json")
}

pub fn raw_dex_json() -> &'static Value {
    static RAW: OnceLock<Value> = OnceLock::new();
    RAW.get_or_init(|| {
        serde_json::from_str(EMBEDDED_DEX_JSON).expect("embedded gen2stadium2.json value")
    })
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

pub fn version_info() -> Value {
    json!({
        "binary_version": BINARY_VERSION,
        "engine_git_sha": GIT_SHA,
        "policy_epoch": compiled_preview::POLICY_EPOCH,
        "castle_policy_epoch": compiled_preview::CASTLE_POLICY_EPOCH,
        "target": BUILD_TARGET,
        "target_cpu": BUILD_TARGET_CPU,
        "binary_sha256": binary_sha256(),
    })
}

pub fn short_git_sha() -> &'static str {
    let n = GIT_SHA.len().min(7);
    &GIT_SHA[..n]
}

pub fn presence_label() -> String {
    format!("NC2000 {} ({})", compiled_preview::POLICY_EPOCH, short_git_sha())
}

pub fn provenance(client: &str, mode: &str, ruleset: &str) -> Value {
    json!({
        "client": client,
        "binary_version": BINARY_VERSION,
        "engine_git_sha": GIT_SHA,
        "policy_epoch": compiled_preview::POLICY_EPOCH,
        "castle_policy_epoch": compiled_preview::CASTLE_POLICY_EPOCH,
        "binary_sha256": binary_sha256(),
        "mode": mode,
        "ruleset": ruleset,
    })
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

/// Format current UTC time safe for filenames (`YYYY-MM-DDTHH-MM-SS-mmmZ`).
pub fn utc_now_file_stamp() -> String {
    utc_now_iso().replace([':', '.'], "-")
}

#[allow(dead_code)]
pub fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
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
