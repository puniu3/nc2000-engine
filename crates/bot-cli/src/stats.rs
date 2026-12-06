//! Rolling 7-day human match record aggregation from plaintext Castle logs
//! and the raw local Refuge (避難所) Google Sheet CSV snapshot.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use castle_wire::norm_trainer_compare;
use serde_json::{json, Value};

use crate::assets::{parse_sheet_timestamp_unix, parse_utc_iso_unix, utc_now_unix};
use crate::refuge_sync::{
    for_each_refuge_csv_row, open_snapshot_reader, DEFAULT_REFUGE_SHEET_TZ_OFFSET_SECS,
};

pub const STATS_WINDOW_DAYS: u64 = 7;
pub const STATS_WINDOW_SECS: i64 = (STATS_WINDOW_DAYS as i64) * 86_400;
/// Allow small positive clock skew (NTP step) without accepting wildly future dates.
const MAX_FUTURE_SKEW_SECS: i64 = 300;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecentMatchStats {
    pub wins: u64,
    pub losses: u64,
    pub draws: u64,
}

impl RecentMatchStats {
    pub fn total(&self) -> u64 {
        self.wins
            .saturating_add(self.losses)
            .saturating_add(self.draws)
    }

    /// Format a compact Japanese W/L/(D) record without win-rate percentage.
    pub fn format_ja(&self) -> String {
        if self.total() == 0 {
            return "対戦なし".to_string();
        }
        if self.draws == 0 {
            format!("{}勝{}敗", self.wins, self.losses)
        } else {
            format!("{}勝{}敗{}分", self.wins, self.losses, self.draws)
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "window_days": STATS_WINDOW_DAYS,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "total": self.total(),
            "label": self.format_ja(),
        })
    }
}

/// Aggregate decided human matches over the trailing 7 days across all policy versions,
/// combining local Castle logs (`<log_dir>/castle/matches.jsonl*`) and the raw Refuge
/// Google Sheet snapshot (`<log_dir>/refuge/matches.csv`) without mixing log files.
pub fn collect_recent_human_stats(log_dir: &Path, self_name: Option<&str>) -> RecentMatchStats {
    collect_recent_human_stats_at(log_dir, utc_now_unix(), self_name)
}

/// Deterministic variant of [`collect_recent_human_stats`] with an explicit clock.
pub fn collect_recent_human_stats_at(
    log_dir: &Path,
    now_unix: i64,
    self_name: Option<&str>,
) -> RecentMatchStats {
    let castle = collect_castle_human_stats_at(log_dir, now_unix, self_name);
    let refuge = collect_refuge_human_stats_at(log_dir, now_unix);
    RecentMatchStats {
        wins: castle.wins.saturating_add(refuge.wins),
        losses: castle.losses.saturating_add(refuge.losses),
        draws: castle.draws.saturating_add(refuge.draws),
    }
}

/// Aggregate trailing 7-day human matches from `<log_dir>/castle/matches.jsonl*` only.
pub fn collect_castle_human_stats_at(
    log_dir: &Path,
    now_unix: i64,
    self_name: Option<&str>,
) -> RecentMatchStats {
    let castle_dir = log_dir.join("castle");
    let sources = [
        castle_dir.join("matches.jsonl"),
        castle_dir.join("matches.jsonl.1"),
        castle_dir.join("matches.jsonl.2"),
    ];

    let cutoff_min = now_unix.saturating_sub(STATS_WINDOW_SECS);
    let cutoff_max = now_unix.saturating_add(MAX_FUTURE_SKEW_SECS);
    let normalized_self = self_name
        .map(norm_trainer_compare)
        .filter(|s| !s.is_empty());

    let mut seen_match_ids: HashSet<String> = HashSet::new();
    let mut stats = RecentMatchStats::default();

    for path in &sources {
        let Ok(file) = File::open(path) else {
            continue;
        };
        let mut reader = BufReader::new(file);
        let mut raw_line = Vec::new();
        loop {
            raw_line.clear();
            match reader.read_until(b'\n', &mut raw_line) {
                Ok(0) => break,
                Ok(_) => {}
                Err(_) => break,
            }
            let Ok(line) = std::str::from_utf8(&raw_line) else {
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(record_type) = val.get("type").and_then(Value::as_str) {
                if record_type != "match" {
                    continue;
                }
            }

            let Some(ts_str) = val.get("ts").and_then(Value::as_str) else {
                continue;
            };
            let Some(ts_unix) = parse_utc_iso_unix(ts_str) else {
                continue;
            };
            if ts_unix < cutoff_min || ts_unix > cutoff_max {
                continue;
            }

            if let (Some(me), Some(foe)) = (
                normalized_self.as_deref(),
                val.get("foe").and_then(Value::as_str),
            ) {
                if norm_trainer_compare(foe).eq_ignore_ascii_case(me) {
                    continue;
                }
            }

            let outcome = match val.get("outcome").and_then(Value::as_str) {
                Some("WIN") => 0u8,
                Some("LOSE") => 1u8,
                Some("DRAW") => 2u8,
                _ => continue,
            };

            if let Some(match_id) = val
                .get("match_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if !seen_match_ids.insert(match_id.to_string()) {
                    continue;
                }
            }

            match outcome {
                0 => stats.wins += 1,
                1 => stats.losses += 1,
                2 => stats.draws += 1,
                _ => {}
            }
        }
    }

    stats
}

/// Aggregate trailing 7-day human matches from `<log_dir>/refuge/matches.csv` only.
pub fn collect_refuge_human_stats_at(log_dir: &Path, now_unix: i64) -> RecentMatchStats {
    let Some(reader) = open_snapshot_reader(log_dir) else {
        return RecentMatchStats::default();
    };

    let cutoff_min = now_unix.saturating_sub(STATS_WINDOW_SECS);
    let cutoff_max = now_unix.saturating_add(MAX_FUTURE_SKEW_SECS);
    let mut stats = RecentMatchStats::default();

    let _ = for_each_refuge_csv_row(reader, |ts_raw, winner_raw| {
        let Some(ts_unix) =
            parse_sheet_timestamp_unix(ts_raw, DEFAULT_REFUGE_SHEET_TZ_OFFSET_SECS)
        else {
            return;
        };
        if ts_unix < cutoff_min || ts_unix > cutoff_max {
            return;
        }
        let winner = winner_raw.trim();
        if winner.eq_ignore_ascii_case("BOT") {
            stats.wins += 1;
        } else if winner.eq_ignore_ascii_case("PLAYER") {
            stats.losses += 1;
        } else if winner.eq_ignore_ascii_case("DRAW") {
            stats.draws += 1;
        }
    });

    stats
}
