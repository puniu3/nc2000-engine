mod support;

use nc2000_bot_cli::assets::sha256_hex;
use nc2000_bot_cli::discord::{gateway_url_with_params, is_challenge_mention};
use nc2000_bot_cli::runtime::prune_logs;
use nc2000_bot_cli::updater::{self, StagedUpdate};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};
use support::TempDir;
use url::Url;

fn check_config(path: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nc2000-bot"))
        .env_clear()
        .arg("--internal-check-config")
        .arg("--config")
        .arg(path)
        .output()
        .unwrap()
}

#[test]
fn commented_config_accepts_carriage_return_line_endings() {
    let dir = TempDir::new();
    let cfg = dir.path().join("nc2000-bot.json");
    fs::write(
        &cfg,
        "{\r// offline discord config\r\"discord\":{\"token\":\"test-token\",},\r}",
    )
    .unwrap();
    let output = check_config(&cfg);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["discord_enabled"], true);
}

#[test]
fn config_gate_rejects_config_without_discord_token() {
    let dir = TempDir::new();
    let cfg = dir.path().join("nc2000-bot.json");
    fs::write(
        &cfg,
        json!({
            "discord": {"token": ""},
            "ps": [{"name": "LegacyIgnored"}]
        })
        .to_string(),
    )
    .unwrap();
    let output = check_config(&cfg);
    assert!(
        !output.status.success(),
        "candidate approved a configuration with no Discord token: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[cfg(unix)]
#[test]
fn config_gate_checks_effective_write_access_to_an_existing_log_directory() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new();
    let cfg = dir.path().join("nc2000-bot.json");
    fs::write(
        &cfg,
        r#"{"discord":{"token":"test-token"},"log_dir":"logs"}"#,
    )
    .unwrap();
    let logs = dir.path().join("logs");
    fs::create_dir(&logs).unwrap();
    let original_permissions = fs::metadata(&logs).unwrap().permissions();
    fs::set_permissions(&logs, fs::Permissions::from_mode(0o555)).unwrap();
    let can_write = match File::create(logs.join("write-check")) {
        Ok(_) => true, // A privileged test user can legitimately write here.
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => false,
        Err(e) => panic!("unexpected write check error: {e}"),
    };
    let output = check_config(&cfg);
    fs::set_permissions(&logs, original_permissions).unwrap();
    assert_eq!(
        output.status.success(),
        can_write,
        "config gate result disagrees with an actual write in log_dir"
    );
}

#[test]
fn gateway_resume_url_retains_server_supplied_routing_parameters() {
    let base = "wss://gateway.invalid/resume?region=west&v=9&encoding=etf";
    let url = Url::parse(&gateway_url_with_params(Some(base))).unwrap();
    let mut params: Vec<_> = url
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    params.sort();
    assert_eq!(
        params,
        [
            ("encoding".into(), "json".into()),
            ("region".into(), "west".into()),
            ("v".into(), "10".into())
        ]
    );
}

#[test]
fn discord_uses_parsed_mentions_and_ignores_bot_authors() {
    let mut msg = json!({"author":{"id":"1"}, "content":"syntax: `<@42>`", "mentions":[]});
    assert!(!is_challenge_mention(&msg, "42"));
    msg["mentions"] = json!([{"id":"42"}]);
    assert!(is_challenge_mention(&msg, "42"));
    msg["author"]["bot"] = json!(true);
    assert!(!is_challenge_mention(&msg, "42"));
}

fn stage(path: &Path, bytes: &[u8]) -> StagedUpdate {
    fs::write(path, bytes).unwrap();
    StagedUpdate {
        staging_path: path.to_owned(),
        sha256: sha256_hex(bytes),
        engine_git_sha: None,
    }
}

#[test]
fn rollback_restores_previous_bytes_and_persists_quarantine() {
    let dir = TempDir::new();
    let exe = dir.path().join("bot");
    fs::write(&exe, b"release A").unwrap();
    let staged = stage(&dir.path().join("candidate"), b"release B");
    updater::apply_staged_update(&exe, &sha256_hex(b"release A"), &staged).unwrap();
    assert_eq!(fs::read(&exe).unwrap(), b"release B");
    updater::rollback_to_prev(&exe, &staged.sha256).unwrap();
    assert_eq!(fs::read(&exe).unwrap(), b"release A");
    let state = updater::load_state(&exe);
    assert!(state.pending_update.is_none());
    assert_eq!(state.bad_shas, [staged.sha256]);
}

#[test]
fn failed_second_swap_preserves_the_unpromoted_releases_rollback() {
    let dir = TempDir::new();
    let exe = dir.path().join("bot");
    fs::write(&exe, b"release A").unwrap();
    let first = stage(&dir.path().join("candidate"), b"release B");
    updater::apply_staged_update(&exe, &sha256_hex(b"release A"), &first).unwrap();

    // B is still in its health window. C's staging file disappears before the swap.
    let second = stage(&dir.path().join("candidate"), b"release C");
    fs::remove_file(&second.staging_path).unwrap();
    assert!(updater::apply_staged_update(&exe, &first.sha256, &second).is_err());
    assert_eq!(fs::read(&exe).unwrap(), b"release B");
    let backup = fs::read(updater::prev_binary_path(&exe)).unwrap();
    let pending = updater::load_state(&exe)
        .pending_update
        .map(|p| p.new_sha256);
    assert_eq!(
        (backup, pending),
        (b"release A".to_vec(), Some(first.sha256)),
        "a failed attempt to install C must leave B recoverable"
    );
}

#[test]
fn rollback_reports_failure_if_quarantine_cannot_be_saved() {
    let dir = TempDir::new();
    let exe = dir.path().join("bot");
    fs::write(&exe, b"B").unwrap();
    fs::write(updater::prev_binary_path(&exe), b"A").unwrap();
    // A directory at the state-file path makes the final rename fail even as root.
    fs::create_dir(updater::state_file_path(&exe)).unwrap();
    assert!(
        updater::rollback_to_prev(&exe, &sha256_hex(b"B")).is_err(),
        "rollback reported success although the next check can select the same bad release"
    );
}

#[test]
fn retention_counts_rotated_match_summaries_toward_the_total_cap() {
    const MIB: u64 = 1024 * 1024;
    let dir = TempDir::new();
    let castle = dir.path().join("castle");
    fs::create_dir_all(castle.join("decisions")).unwrap();
    let decisions = castle.join("decisions/game.jsonl");
    File::create(&decisions)
        .unwrap()
        .set_len(500 * MIB)
        .unwrap();
    File::create(castle.join("matches.jsonl"))
        .unwrap()
        .set_len(21 * MIB)
        .unwrap();
    prune_logs(dir.path());
    let total: u64 = [
        decisions,
        castle.join("matches.jsonl"),
        castle.join("matches.jsonl.1"),
    ]
    .iter()
    .filter_map(|p| match fs::metadata(p) {
        Ok(m) => Some(m.len()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => panic!("stat {}: {e}", p.display()),
    })
    .sum();
    assert!(
        total <= 512 * MIB,
        "{} MiB remain after retention",
        total / MIB
    );
}

#[test]
fn retention_expires_old_rotated_logs_and_keeps_recent_decisions() {
    let dir = TempDir::new();
    let castle = dir.path().join("castle");
    fs::create_dir_all(castle.join("decisions")).unwrap();
    let recent = castle.join("decisions/current.jsonl");
    fs::write(&recent, b"{}\n").unwrap();
    let old = castle.join("anomalies.jsonl.1");
    File::create(&old)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(31 * 86400))
        .unwrap();
    prune_logs(dir.path());
    assert!(recent.is_file());
    assert!(!old.exists(), "31-day-old anomaly archive survived pruning");
}
