mod support;

use nc2000_bot_cli::assets::sha256_hex;
use nc2000_bot_cli::logger::append_jsonl;
use nc2000_bot_cli::refuge_sync::{
    for_each_refuge_csv_row, load_sync_state, next_sync_wait, snapshot_csv_path, sync_once,
    sync_state_path, validate_refuge_csv, SyncOutcome,
};
use nc2000_bot_cli::stats::{
    collect_castle_human_stats_at, collect_recent_human_stats_at, collect_refuge_human_stats_at,
    RecentMatchStats,
};
use serde_json::json;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::time::{Duration, Instant};
use support::TempDir;

const NOW: i64 = 1_740_787_200; // 2025-03-01T00:00:00Z
const TIMEOUT: Duration = Duration::from_secs(5);
const GOOD_CSV: &[u8] =
    b"Timestamp,winner,log\r\n2025-02-28T23:59:59Z,BOT,\"line 1\r\nline \"\"2\"\"\"";

struct Sheet(TcpListener);

impl Sheet {
    fn new() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        Self(listener)
    }

    fn url(&self) -> String {
        format!("http://{}/export?format=csv", self.0.local_addr().unwrap())
    }

    fn sync(
        &self,
        dir: &TempDir,
        now: i64,
        body: &[u8],
        content_length: usize,
    ) -> Result<SyncOutcome, String> {
        std::thread::scope(|scope| {
            let client = scope.spawn(|| sync_once(dir.path(), &self.url(), now));
            let deadline = Instant::now() + TIMEOUT;
            let mut stream = loop {
                match self.0.accept() {
                    Ok((stream, _)) => break stream,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "missing Refuge HTTP request");
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => panic!("accept Refuge HTTP request: {err}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream.set_read_timeout(Some(TIMEOUT)).unwrap();
            stream.set_write_timeout(Some(TIMEOUT)).unwrap();
            let mut request = BufReader::new(&mut stream);
            let mut line = String::new();
            request.read_line(&mut line).unwrap();
            assert_eq!(line, "GET /export?format=csv HTTP/1.1\r\n");
            while line != "\r\n" {
                line.clear();
                assert_ne!(request.read_line(&mut line).unwrap(), 0, "missing headers");
            }
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/csv\r\nContent-Length: {content_length}\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            stream.write_all(body).unwrap();
            drop(stream);
            client.join().unwrap()
        })
    }

    fn send_csv(&self, dir: &TempDir, now: i64, csv: &[u8]) -> Result<SyncOutcome, String> {
        self.sync(dir, now, csv, csv.len())
    }
}

fn write_snapshot(dir: &TempDir, csv: &[u8]) {
    let path = snapshot_csv_path(dir.path());
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, csv).unwrap();
}

#[test]
fn multiline_export_combines_with_castle_across_window_boundaries() {
    let dir = TempDir::new();
    let csv = concat!(
        "\u{feff}log,winner,タイムスタンプ\r\n",
        "\"first, line\r\n\"\"quoted\"\"\",bOt,2025/2/22 9:00:00\r\n",
        ",BOT,2/22/2025 8:59:59\r\n",
        ",PLAYER,2025-02-28T18:30:00-05:00\r\n",
        ",DRAW,2025-03-01 9:05:00\r\n",
        ",DRAW,2025-03-01T00:05:01Z\r\n",
        ",ABORTED,2/28/2025 23:59:59\r\n",
        ",PLAYER,2025/2/29 9:00:00",
    );
    assert_eq!(validate_refuge_csv(csv.as_bytes()), Ok(7));
    let mut first = None;
    let reader = BufReader::with_capacity(1, csv.as_bytes());
    assert_eq!(
        for_each_refuge_csv_row(reader, |ts, winner| {
            if first.is_none() {
                first = Some((ts.to_owned(), winner.to_owned()));
            }
        }),
        Ok(7)
    );
    assert_eq!(first, Some(("2025/2/22 9:00:00".into(), "bOt".into())));
    write_snapshot(&dir, csv.as_bytes());
    let castle = dir.path().join("castle/matches.jsonl.1");
    append_jsonl(
        &castle,
        &json!({"type": "match", "match_id": "human", "foe": "Opponent", "outcome": "WIN", "ts": "2025-02-28T23:59:59Z"}),
    )
    .unwrap();
    let original_castle = fs::read(&castle).unwrap();
    assert_eq!(collect_castle_human_stats_at(dir.path(), NOW, None).wins, 1);
    assert_eq!(
        collect_recent_human_stats_at(dir.path(), NOW, None),
        RecentMatchStats {
            wins: 2,
            losses: 1,
            draws: 1
        }
    );
    assert_eq!(fs::read(castle).unwrap(), original_castle);
    assert_eq!(
        fs::read(snapshot_csv_path(dir.path())).unwrap(),
        csv.as_bytes()
    );
}

#[test]
fn unchanged_download_preserves_the_raw_snapshot_and_refreshes_restart_cadence() {
    let dir = TempDir::new();
    let sheet = Sheet::new();
    let first = sheet.send_csv(&dir, NOW, GOOD_CSV).unwrap();
    assert!(first.changed);
    assert_eq!(first.row_count, 1);
    assert_eq!(first.size_bytes, GOOD_CSV.len() as u64);
    assert_eq!(first.sha256, sha256_hex(GOOD_CSV));
    let second = sheet.send_csv(&dir, NOW + 60, GOOD_CSV).unwrap();
    assert_eq!(
        second,
        SyncOutcome {
            changed: false,
            ..first
        }
    );
    assert_eq!(fs::read(snapshot_csv_path(dir.path())).unwrap(), GOOD_CSV);
    let state = load_sync_state(dir.path()).unwrap();
    assert_eq!(state.sha256, second.sha256);
    assert_eq!(state.last_error, None);
    assert_eq!(state.last_synced_unix, NOW + 60);
    let interval = Duration::from_secs(86_400);
    let initial = Duration::from_secs(10);
    assert_eq!(
        next_sync_wait(dir.path(), &sheet.url(), NOW + 120, interval, initial),
        interval - Duration::from_secs(60)
    );
    assert_eq!(
        next_sync_wait(
            dir.path(),
            &format!("{}&gid=42", sheet.url()),
            NOW + 120,
            interval,
            initial
        ),
        initial
    );
}

#[test]
fn truncated_http_body_cannot_replace_a_good_snapshot_even_at_a_record_boundary() {
    let dir = TempDir::new();
    let sheet = Sheet::new();
    sheet.send_csv(&dir, NOW, GOOD_CSV).unwrap();
    let partial = b"Timestamp,winner,log\r\n2025-02-28T23:59:59Z,PLAYER,unfinished export\r\n";
    let result = sheet.sync(&dir, NOW + 60, partial, partial.len() + 100);
    let state = load_sync_state(dir.path()).unwrap();
    assert_eq!(
        (
            result.is_err(),
            fs::read(snapshot_csv_path(dir.path())).unwrap() == GOOD_CSV,
            state.last_synced_unix,
            state.last_error.is_some()
        ),
        (true, true, NOW, true),
        "truncated HTTP result: {result:?}"
    );
}

#[test]
fn malformed_unquoted_field_cannot_replace_a_good_snapshot() {
    let dir = TempDir::new();
    let sheet = Sheet::new();
    sheet.send_csv(&dir, NOW, GOOD_CSV).unwrap();
    let malformed = b"Timestamp,winner,log\r\n2025-02-28T23:59:59Z,PLAYER,prefix\"unclosed\r\n";
    let result = sheet.send_csv(&dir, NOW + 60, malformed);
    let state = load_sync_state(dir.path()).unwrap();
    assert_eq!(
        (
            result.is_err(),
            fs::read(snapshot_csv_path(dir.path())).unwrap() == GOOD_CSV,
            state.last_synced_unix,
            state.last_error.is_some()
        ),
        (true, true, NOW, true),
        "malformed CSV result: {result:?}"
    );
}

#[test]
fn long_selected_fields_cannot_turn_invalid_values_into_decided_matches() {
    let dir = TempDir::new();
    let padding = " ".repeat(8192);
    let csv = format!(
        "Timestamp,winner,log\r\n2025-02-28T23:59:59Z,BOT{padding}UNKNOWN,\r\n2025-02-28T23:59:59Z{padding}invalid,DRAW,\r\n2025-02-28T23:59:59Z,PLAYER,"
    );
    write_snapshot(&dir, csv.as_bytes());
    assert_eq!(
        collect_refuge_human_stats_at(dir.path(), NOW),
        RecentMatchStats {
            wins: 0,
            losses: 1,
            draws: 0
        }
    );
}

#[test]
fn sync_cannot_report_success_without_persisting_its_metadata() {
    let dir = TempDir::new();
    let sheet = Sheet::new();
    fs::create_dir_all(sync_state_path(dir.path())).unwrap();
    let outcome = sheet.send_csv(&dir, NOW, GOOD_CSV);
    let state = load_sync_state(dir.path());
    assert!(
        outcome.is_err() || state.is_some_and(|state| state.last_synced_unix == NOW),
        "sync reported {outcome:?} despite its state path being a directory"
    );
}
