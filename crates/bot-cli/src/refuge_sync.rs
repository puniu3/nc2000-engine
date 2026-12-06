//! Daily snapshot sync of anonymous Refuge (避難所) match logs from Google Sheets.
//!
//! Downloads the raw CSV export unchanged to `<log_dir>/refuge/matches.csv` at most
//! once per configured interval (default: 24 hours), persisting lightweight sync
//! metadata separately in `<log_dir>/refuge/sync-state.json`. Castle logs under
//! `<log_dir>/castle/` are never mixed or modified.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::assets::{sha256_hex, utc_now_iso, utc_now_unix, BINARY_VERSION};
use crate::logger::{safe_eprintln, write_bytes_atomic, write_text_atomic};
use crate::runtime::ServiceControl;

pub const DEFAULT_REFUGE_SHEET_ID: &str = "1PoqjqpuSWO95Cx5-pOz4RpYDjLRqF-GPNplhYxOUlWg";
pub const DEFAULT_REFUGE_SHEET_CSV_URL: &str =
    "https://docs.google.com/spreadsheets/d/1PoqjqpuSWO95Cx5-pOz4RpYDjLRqF-GPNplhYxOUlWg/export?format=csv";
pub const DEFAULT_REFUGE_SYNC_INTERVAL_SECS: u64 = 86_400; // 24 hours
pub const DEFAULT_REFUGE_SYNC_INITIAL_DELAY_SECS: u64 = 10;
/// Default timezone offset for naive Google Sheets timestamps (Asia/Tokyo, UTC+09:00).
pub const DEFAULT_REFUGE_SHEET_TZ_OFFSET_SECS: i64 = 9 * 3600;

const RETRY_BASE_SECS: u64 = 15 * 60; // 15 minutes
const RETRY_MAX_SECS: u64 = 60 * 60; // 60 minutes
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(20);
const HTTP_TOTAL_TIMEOUT: Duration = Duration::from_secs(30);
/// Hard cap on downloaded CSV snapshot size (64 MiB).
pub const MAX_REFUGE_CSV_BYTES: usize = 64 * 1024 * 1024;
/// Maximum bytes captured per selected lightweight CSV column (timestamp/winner).
const MAX_SELECTED_CELL_BYTES: usize = 4096;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RefugeSyncState {
    #[serde(default)]
    pub last_synced_unix: i64,
    #[serde(default)]
    pub last_synced_at: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub size_bytes: u64,
    #[serde(default)]
    pub row_count: u64,
    #[serde(default)]
    pub source_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_attempt_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncOutcome {
    pub changed: bool,
    pub row_count: u64,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefugeCsvColumns {
    pub timestamp_col: usize,
    pub winner_col: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsvParseError {
    Io(String),
    UnterminatedQuote,
    InvalidQuote,
}

impl std::fmt::Display for CsvParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CsvParseError::Io(msg) => write!(f, "CSV I/O error: {msg}"),
            CsvParseError::UnterminatedQuote => write!(f, "CSV contains unterminated quoted field"),
            CsvParseError::InvalidQuote => {
                write!(f, "CSV contains unexpected characters after closing quote")
            }
        }
    }
}

pub fn refuge_dir(log_dir: &Path) -> PathBuf {
    log_dir.join("refuge")
}

pub fn snapshot_csv_path(log_dir: &Path) -> PathBuf {
    refuge_dir(log_dir).join("matches.csv")
}

pub fn sync_state_path(log_dir: &Path) -> PathBuf {
    refuge_dir(log_dir).join("sync-state.json")
}

pub fn refuge_sync_disabled() -> bool {
    std::env::var("NC2000_DISABLE_REFUGE_SYNC")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

pub fn effective_sheet_csv_url(config_override: Option<&str>) -> String {
    std::env::var("NC2000_REFUGE_SHEET_CSV_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            config_override
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| DEFAULT_REFUGE_SHEET_CSV_URL.to_string())
}

pub fn sync_interval() -> Duration {
    let secs = std::env::var("NC2000_REFUGE_SYNC_INTERVAL_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|s| s.max(1))
        .unwrap_or(DEFAULT_REFUGE_SYNC_INTERVAL_SECS);
    Duration::from_secs(secs)
}

pub fn initial_delay() -> Duration {
    let secs = std::env::var("NC2000_REFUGE_SYNC_INITIAL_DELAY_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_REFUGE_SYNC_INITIAL_DELAY_SECS);
    Duration::from_secs(secs)
}

pub fn load_sync_state(log_dir: &Path) -> Option<RefugeSyncState> {
    let raw = fs::read_to_string(sync_state_path(log_dir)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn read_sync_state_json(log_dir: &Path) -> Value {
    load_sync_state(log_dir)
        .and_then(|st| serde_json::to_value(st).ok())
        .unwrap_or(Value::Null)
}

fn save_sync_state(log_dir: &Path, state: &RefugeSyncState) -> Result<(), String> {
    let path = sync_state_path(log_dir);
    let pretty =
        serde_json::to_string_pretty(state).map_err(|e| format!("serialize sync state: {e}"))?;
    write_text_atomic(&path, &format!("{pretty}\n"))
}

fn log_line(msg: &str) {
    safe_eprintln(&format!("[refuge-sync {}] {msg}", utc_now_iso()));
}

/// Compute how long to wait before the next Refuge Google Sheet sync.
///
/// Honors prior persisted sync state so frequent restarts / auto-updates do not
/// exceed the configured once-per-day cadence, while syncing promptly if the
/// snapshot file is missing, stale, or configured for a different URL.
pub fn next_sync_wait(
    log_dir: &Path,
    csv_url: &str,
    now_unix: i64,
    interval: Duration,
    initial_delay: Duration,
) -> Duration {
    let snap = snapshot_csv_path(log_dir);
    if !snap.is_file() {
        return initial_delay;
    }

    if let Some(state) = load_sync_state(log_dir) {
        if !state.source_url.is_empty() && state.source_url != csv_url {
            return initial_delay;
        }
        if state.last_synced_unix > 0 {
            let diff = now_unix.saturating_sub(state.last_synced_unix);
            if diff < -300 {
                // Persisted timestamp is wildly in the future; sync promptly to repair state.
                return initial_delay;
            }
            let elapsed = diff.max(0) as u64;
            let interval_secs = interval.as_secs();
            if elapsed >= interval_secs {
                return initial_delay;
            }
            let remaining = Duration::from_secs(interval_secs - elapsed);
            return remaining.max(initial_delay);
        }
    }

    // Fallback when a raw snapshot exists without sync-state.json: use file mtime.
    if let Ok(meta) = fs::metadata(&snap) {
        if let Ok(mtime) = meta.modified() {
            if let Ok(mtime_dur) = mtime.duration_since(UNIX_EPOCH) {
                let mtime_unix = mtime_dur.as_secs() as i64;
                let diff = now_unix.saturating_sub(mtime_unix);
                if diff < -300 {
                    return initial_delay;
                }
                let elapsed = diff.max(0) as u64;
                let interval_secs = interval.as_secs();
                if elapsed >= interval_secs {
                    return initial_delay;
                }
                let remaining = Duration::from_secs(interval_secs - elapsed);
                return remaining.max(initial_delay);
            }
        }
    }

    initial_delay
}

/// Byte-level streaming RFC 4180 CSV scanner with UTF-8 BOM handling.
struct ByteScanner<R> {
    reader: R,
    prefix: [u8; 3],
    prefix_pos: usize,
    prefix_len: usize,
}

impl<R: BufRead> ByteScanner<R> {
    fn new(mut reader: R) -> io::Result<Self> {
        let mut prefix = [0u8; 3];
        let mut prefix_len = 0usize;
        while prefix_len < 3 {
            let buf = reader.fill_buf()?;
            if buf.is_empty() {
                break;
            }
            let take = (3 - prefix_len).min(buf.len());
            prefix[prefix_len..prefix_len + take].copy_from_slice(&buf[..take]);
            reader.consume(take);
            prefix_len += take;
        }
        let prefix_pos = if prefix_len == 3 && prefix == [0xEF, 0xBB, 0xBF] {
            3
        } else {
            0
        };
        Ok(Self {
            reader,
            prefix,
            prefix_pos,
            prefix_len,
        })
    }

    fn peek(&mut self) -> io::Result<Option<u8>> {
        if self.prefix_pos < self.prefix_len {
            return Ok(Some(self.prefix[self.prefix_pos]));
        }
        let buf = self.reader.fill_buf()?;
        Ok(buf.first().copied())
    }

    fn next(&mut self) -> io::Result<Option<u8>> {
        if self.prefix_pos < self.prefix_len {
            let b = self.prefix[self.prefix_pos];
            self.prefix_pos += 1;
            return Ok(Some(b));
        }
        let buf = self.reader.fill_buf()?;
        if let Some(&b) = buf.first() {
            self.reader.consume(1);
            Ok(Some(b))
        } else {
            Ok(None)
        }
    }
}

/// Read one RFC 4180 CSV record, passing each `(col_index, byte)` to `on_byte`.
/// Returns `Ok(None)` at EOF, `Ok(Some(has_non_ws))` after a complete record.
fn read_csv_record<R: BufRead, F>(
    scanner: &mut ByteScanner<R>,
    mut on_byte: F,
) -> Result<Option<bool>, CsvParseError>
where
    F: FnMut(usize, u8),
{
    if scanner
        .peek()
        .map_err(|e| CsvParseError::Io(e.to_string()))?
        .is_none()
    {
        return Ok(None);
    }

    let mut col = 0usize;
    let mut has_non_ws = false;

    loop {
        let Some(first) = scanner
            .next()
            .map_err(|e| CsvParseError::Io(e.to_string()))?
        else {
            // Trailing empty field after a comma right before EOF.
            return Ok(Some(has_non_ws));
        };

        if first == b'"' {
            // Quoted field
            loop {
                let Some(b) = scanner
                    .next()
                    .map_err(|e| CsvParseError::Io(e.to_string()))?
                else {
                    return Err(CsvParseError::UnterminatedQuote);
                };
                if b == b'"' {
                    match scanner
                        .peek()
                        .map_err(|e| CsvParseError::Io(e.to_string()))?
                    {
                        Some(b'"') => {
                            let _ = scanner.next();
                            has_non_ws = true;
                            on_byte(col, b'"');
                        }
                        Some(b',') => {
                            let _ = scanner.next();
                            col += 1;
                            break;
                        }
                        Some(b'\n') => {
                            let _ = scanner.next();
                            return Ok(Some(has_non_ws));
                        }
                        Some(b'\r') => {
                            let _ = scanner.next();
                            if scanner
                                .peek()
                                .map_err(|e| CsvParseError::Io(e.to_string()))?
                                == Some(b'\n')
                            {
                                let _ = scanner.next();
                            }
                            return Ok(Some(has_non_ws));
                        }
                        None => {
                            return Ok(Some(has_non_ws));
                        }
                        Some(_) => {
                            return Err(CsvParseError::InvalidQuote);
                        }
                    }
                } else {
                    if !b.is_ascii_whitespace() {
                        has_non_ws = true;
                    }
                    on_byte(col, b);
                }
            }
        } else if first == b',' {
            col += 1;
        } else if first == b'\n' {
            return Ok(Some(has_non_ws));
        } else if first == b'\r' {
            if scanner
                .peek()
                .map_err(|e| CsvParseError::Io(e.to_string()))?
                == Some(b'\n')
            {
                let _ = scanner.next();
            }
            return Ok(Some(has_non_ws));
        } else {
            // Unquoted field
            if !first.is_ascii_whitespace() {
                has_non_ws = true;
            }
            on_byte(col, first);
            loop {
                match scanner
                    .next()
                    .map_err(|e| CsvParseError::Io(e.to_string()))?
                {
                    None => return Ok(Some(has_non_ws)),
                    Some(b',') => {
                        col += 1;
                        break;
                    }
                    Some(b'\n') => return Ok(Some(has_non_ws)),
                    Some(b'\r') => {
                        if scanner
                            .peek()
                            .map_err(|e| CsvParseError::Io(e.to_string()))?
                            == Some(b'\n')
                        {
                            let _ = scanner.next();
                        }
                        return Ok(Some(has_non_ws));
                    }
                    Some(b'"') => return Err(CsvParseError::InvalidQuote),
                    Some(b) => {
                        if !b.is_ascii_whitespace() {
                            has_non_ws = true;
                        }
                        on_byte(col, b);
                    }
                }
            }
        }
    }
}

fn find_refuge_columns(
    header_fields: &[Vec<u8>],
    header_overflow: &[bool],
) -> Option<RefugeCsvColumns> {
    let mut timestamp_col = None;
    let mut winner_col = None;
    for (idx, raw) in header_fields.iter().enumerate() {
        if header_overflow.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Ok(name) = std::str::from_utf8(raw) else {
            continue;
        };
        let trimmed = name.trim().trim_start_matches('\u{feff}');
        if timestamp_col.is_none()
            && (trimmed.eq_ignore_ascii_case("timestamp") || trimmed == "タイムスタンプ")
        {
            timestamp_col = Some(idx);
        } else if winner_col.is_none() && trimmed.eq_ignore_ascii_case("winner") {
            winner_col = Some(idx);
        }
    }
    Some(RefugeCsvColumns {
        timestamp_col: timestamp_col?,
        winner_col: winner_col?,
    })
}

/// Stream `(timestamp_raw, winner_raw)` pairs from any RFC 4180 Refuge CSV reader.
///
/// Only captures the lightweight `timestamp` and `winner` columns in memory, skipping
/// large multi-line protocol logs without allocating them.
pub fn for_each_refuge_csv_row<R: BufRead, F>(
    reader: R,
    mut on_row: F,
) -> Result<u64, CsvParseError>
where
    F: FnMut(&str, &str),
{
    let mut scanner = ByteScanner::new(reader).map_err(|e| CsvParseError::Io(e.to_string()))?;

    // Find first non-empty record as CSV header.
    let mut header_fields: Vec<Vec<u8>> = Vec::new();
    let mut header_overflow: Vec<bool> = Vec::new();
    let cols = loop {
        header_fields.clear();
        header_overflow.clear();
        let Some(has_non_ws) = read_csv_record(&mut scanner, |col, b| {
            if col >= 64 {
                return;
            }
            if header_fields.len() <= col {
                header_fields.resize_with(col + 1, Vec::new);
                header_overflow.resize(col + 1, false);
            }
            if header_fields[col].len() < MAX_SELECTED_CELL_BYTES {
                header_fields[col].push(b);
            } else {
                header_overflow[col] = true;
            }
        })?
        else {
            return Ok(0);
        };
        if !has_non_ws {
            continue;
        }
        let Some(cols) = find_refuge_columns(&header_fields, &header_overflow) else {
            return Ok(0);
        };
        break cols;
    };

    let mut ts_buf = Vec::with_capacity(64);
    let mut winner_buf = Vec::with_capacity(32);
    let mut row_count = 0u64;

    loop {
        ts_buf.clear();
        winner_buf.clear();
        let mut ts_overflow = false;
        let mut winner_overflow = false;
        let Some(has_non_ws) = read_csv_record(&mut scanner, |col, b| {
            if col == cols.timestamp_col {
                if ts_buf.len() < MAX_SELECTED_CELL_BYTES {
                    ts_buf.push(b);
                } else {
                    ts_overflow = true;
                }
            } else if col == cols.winner_col {
                if winner_buf.len() < MAX_SELECTED_CELL_BYTES {
                    winner_buf.push(b);
                } else {
                    winner_overflow = true;
                }
            }
        })?
        else {
            break;
        };
        if !has_non_ws {
            continue;
        }
        row_count += 1;
        if ts_overflow || winner_overflow {
            continue;
        }
        if let (Ok(ts_str), Ok(winner_str)) =
            (std::str::from_utf8(&ts_buf), std::str::from_utf8(&winner_buf))
        {
            on_row(ts_str, winner_str);
        }
    }

    Ok(row_count)
}

/// Validate a downloaded Google Sheets CSV payload before overwriting the local snapshot.
/// Returns the number of non-empty data rows.
pub fn validate_refuge_csv(raw_bytes: &[u8]) -> Result<u64, String> {
    if raw_bytes.is_empty() {
        return Err("downloaded CSV is empty".to_string());
    }
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|e| format!("downloaded CSV is not valid UTF-8: {e}"))?;
    let trimmed_start = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed_start.starts_with('<') {
        return Err("downloaded response looks like HTML rather than CSV".to_string());
    }

    let mut scanner = ByteScanner::new(io::Cursor::new(raw_bytes))
        .map_err(|e| format!("CSV scanner init failed: {e}"))?;
    let mut header_fields: Vec<Vec<u8>> = Vec::new();
    let mut header_overflow: Vec<bool> = Vec::new();
    let header_found = loop {
        header_fields.clear();
        header_overflow.clear();
        let Some(has_non_ws) = read_csv_record(&mut scanner, |col, b| {
            if col >= 64 {
                return;
            }
            if header_fields.len() <= col {
                header_fields.resize_with(col + 1, Vec::new);
                header_overflow.resize(col + 1, false);
            }
            if header_fields[col].len() < MAX_SELECTED_CELL_BYTES {
                header_fields[col].push(b);
            } else {
                header_overflow[col] = true;
            }
        })
        .map_err(|e| e.to_string())?
        else {
            break false;
        };
        if !has_non_ws {
            continue;
        }
        break find_refuge_columns(&header_fields, &header_overflow).is_some();
    };

    if !header_found {
        return Err("CSV header is missing required Timestamp/winner columns".to_string());
    }

    let mut row_count = 0u64;
    loop {
        let Some(has_non_ws) =
            read_csv_record(&mut scanner, |_, _| {}).map_err(|e| e.to_string())?
        else {
            break;
        };
        if has_non_ws {
            row_count += 1;
        }
    }
    Ok(row_count)
}

fn fetch_csv_bytes(csv_url: &str) -> Result<Vec<u8>, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(HTTP_CONNECT_TIMEOUT)
        .timeout_read(HTTP_READ_TIMEOUT)
        .timeout(HTTP_TOTAL_TIMEOUT)
        .redirects(5)
        .build();
    let ua = format!("nc2000-bot/{BINARY_VERSION}");
    let resp = agent
        .get(csv_url)
        .set("User-Agent", &ua)
        .set("Accept", "text/csv, text/plain;q=0.9, */*;q=0.1")
        .call()
        .map_err(|e| format!("HTTP GET {csv_url}: {e}"))?;

    if resp.status() != 200 {
        return Err(format!("unexpected HTTP status {}", resp.status()));
    }
    if resp.content_type().eq_ignore_ascii_case("text/html") {
        return Err("unexpected text/html response instead of CSV".to_string());
    }

    let mut raw = Vec::new();
    resp.into_reader()
        .take((MAX_REFUGE_CSV_BYTES + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|e| format!("read CSV body: {e}"))?;
    if raw.len() > MAX_REFUGE_CSV_BYTES {
        return Err(format!(
            "downloaded CSV exceeded {MAX_REFUGE_CSV_BYTES} byte limit"
        ));
    }
    Ok(raw)
}

/// Download, validate, and atomically store the raw Refuge CSV snapshot.
/// On any failure, leaves any existing `<log_dir>/refuge/matches.csv` untouched.
pub fn sync_once(log_dir: &Path, csv_url: &str, now_unix: i64) -> Result<SyncOutcome, String> {
    let attempt_iso = utc_now_iso();
    let result = (|| -> Result<SyncOutcome, String> {
        let raw_bytes = fetch_csv_bytes(csv_url)?;
        let row_count = validate_refuge_csv(&raw_bytes)?;
        let sha256 = sha256_hex(&raw_bytes);
        let size_bytes = raw_bytes.len() as u64;
        let snap_path = snapshot_csv_path(log_dir);

        let unchanged = fs::read(&snap_path)
            .ok()
            .map(|existing| existing == raw_bytes)
            .unwrap_or(false);
        if !unchanged {
            write_bytes_atomic(&snap_path, &raw_bytes)?;
        }

        let state = RefugeSyncState {
            last_synced_unix: now_unix,
            last_synced_at: attempt_iso.clone(),
            sha256: sha256.clone(),
            size_bytes,
            row_count,
            source_url: csv_url.to_string(),
            last_attempt_at: Some(attempt_iso.clone()),
            last_error: None,
        };
        save_sync_state(log_dir, &state)?;

        Ok(SyncOutcome {
            changed: !unchanged,
            row_count,
            size_bytes,
            sha256,
        })
    })();

    if let Err(ref err) = result {
        let mut state = load_sync_state(log_dir).unwrap_or_default();
        if state.source_url.is_empty() {
            state.source_url = csv_url.to_string();
        }
        state.last_attempt_at = Some(attempt_iso);
        state.last_error = Some(err.clone());
        let _ = save_sync_state(log_dir, &state);
    }

    result
}

/// Helper to open `<log_dir>/refuge/matches.csv` for read-only stats scanning.
pub fn open_snapshot_reader(log_dir: &Path) -> Option<BufReader<File>> {
    File::open(snapshot_csv_path(log_dir))
        .ok()
        .map(BufReader::new)
}

/// Long-running daily Refuge Google Sheet sync loop.
/// Designed to run on a detached panic-isolated worker thread.
pub fn run_sync_loop(log_dir: PathBuf, csv_url: String, control: ServiceControl) {
    if refuge_sync_disabled() {
        log_line("disabled via NC2000_DISABLE_REFUGE_SYNC");
        return;
    }

    let interval = sync_interval();
    let init_delay = initial_delay();
    let first_wait = next_sync_wait(&log_dir, &csv_url, utc_now_unix(), interval, init_delay);
    if !control.sleep_interruptible(first_wait) {
        return;
    }

    let mut retry_backoff_secs = RETRY_BASE_SECS.min(interval.as_secs().max(1));
    loop {
        if control.is_shutdown() {
            break;
        }
        match sync_once(&log_dir, &csv_url, utc_now_unix()) {
            Ok(outcome) => {
                retry_backoff_secs = RETRY_BASE_SECS.min(interval.as_secs().max(1));
                log_line(&format!(
                    "synced snapshot rows={} bytes={} changed={} sha={}",
                    outcome.row_count,
                    outcome.size_bytes,
                    outcome.changed,
                    &outcome.sha256[..outcome.sha256.len().min(12)]
                ));
                if outcome.changed {
                    control.bump_refuge_sync_seq();
                }
                if !control.sleep_interruptible(interval) {
                    break;
                }
            }
            Err(err) => {
                let wait_secs = retry_backoff_secs.min(interval.as_secs().max(1));
                log_line(&format!("sync warning ({err}); retrying in {wait_secs}s"));
                if !control.sleep_interruptible(Duration::from_secs(wait_secs)) {
                    break;
                }
                retry_backoff_secs = retry_backoff_secs
                    .saturating_mul(2)
                    .min(RETRY_MAX_SECS)
                    .min(interval.as_secs().max(1));
            }
        }
    }
}
