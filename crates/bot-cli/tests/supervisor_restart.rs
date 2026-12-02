//! Exercise the real parent, worker, lock, and exec paths in a disposable installation.
#![cfg(unix)]

mod support;
use nc2000_bot_cli::assets::sha256_hex;
use nc2000_bot_cli::updater::{self, PendingUpdate, UpdateState};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use support::TempDir;

fn installation(dir: &TempDir) -> PathBuf {
    let exe = dir.path().join("nc2000-bot");
    fs::copy(env!("CARGO_BIN_EXE_nc2000-bot"), &exe).unwrap();
    exe
}

fn offline_config(base: &Path) -> PathBuf {
    fs::create_dir_all(base).unwrap();
    let cfg = base.join("nc2000-bot.json");
    // The missing team directory keeps the PS worker in its local retry loop.
    // The malformed socket URL also prevents DNS or connection attempts.
    fs::write(
        &cfg,
        json!({
            "discord": {"enabled": false},
            "ps": [{"name":"Test", "server":"ws://[", "team_dir":"missing-teams"}]
        })
        .to_string(),
    )
    .unwrap();
    cfg
}

struct Supervisor(Child);

impl Supervisor {
    fn launch(exe: &Path, config: &Path) -> Self {
        let child = Command::new(exe)
            .env_clear()
            .env("NC2000_DISABLE_AUTO_UPDATE", "1")
            .current_dir(exe.parent().unwrap())
            .arg("--config")
            .arg(config)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(fs::File::create(config.with_extension("stderr")).unwrap())
            .spawn()
            .unwrap();
        Self(child)
    }

    fn wait_for_worker_or_exit(&mut self, config: &Path) -> Option<ExitStatus> {
        let status = config.parent().unwrap().join("logs/status.json");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(exit) = self.0.try_wait().unwrap() {
                return Some(exit);
            }
            if status.is_file() {
                return None;
            }
            assert!(
                Instant::now() < deadline,
                "missing worker status: {}",
                fs::read_to_string(config.with_extension("stderr")).unwrap_or_default()
            );
            thread::sleep(Duration::from_millis(25));
        }
    }

    fn stop(&mut self) -> ExitStatus {
        if let Some(exit) = self.0.try_wait().unwrap() {
            return exit;
        }
        // Only signal this still-unreaped test child.
        unsafe {
            libc::kill(self.0.id() as libc::pid_t, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(12);
        while Instant::now() < deadline {
            if let Some(exit) = self.0.try_wait().unwrap() {
                return exit;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let _ = self.0.kill();
        self.0.wait().unwrap()
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.stop();
    }
}

#[test]
fn same_installation_cannot_launch_duplicate_accounts_via_another_config_directory() {
    let dir = TempDir::new();
    let exe = installation(&dir);
    let a = offline_config(&dir.path().join("first"));
    let b = offline_config(&dir.path().join("second"));
    let mut first = Supervisor::launch(&exe, &a);
    assert_eq!(first.wait_for_worker_or_exit(&a), None);
    let mut second = Supervisor::launch(&exe, &b);
    let exit = second.wait_for_worker_or_exit(&b);
    assert!(
        exit.is_some_and(|s| !s.success()),
        "the same executable started a second worker for the same PS account"
    );
}

#[test]
fn clean_operator_stops_during_probation_do_not_quarantine_the_installed_release() {
    let dir = TempDir::new();
    let exe = installation(&dir);
    let cfg = offline_config(&dir.path().join("config"));
    let candidate_sha = sha256_hex(&fs::read(&exe).unwrap());
    // Harmless, executable previous-version stand-in for the rollback exec path.
    let previous = updater::prev_binary_path(&exe);
    fs::write(&previous, b"#!/bin/sh\nexit 0\n").unwrap();
    updater::save_state(
        &exe,
        &UpdateState {
            pending_update: Some(PendingUpdate {
                new_sha256: candidate_sha.clone(),
                prev_sha256: sha256_hex(&fs::read(&previous).unwrap()),
                started_unix: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs(),
                boot_failures: 0,
            }),
            bad_shas: vec![],
        },
    )
    .unwrap();

    for _ in 0..2 {
        let mut parent = Supervisor::launch(&exe, &cfg);
        assert_eq!(parent.wait_for_worker_or_exit(&cfg), None);
        assert!(parent.stop().success(), "expected clean SIGTERM shutdown");
        fs::remove_file(cfg.parent().unwrap().join("logs/status.json")).unwrap();
    }
    let mut third = Supervisor::launch(&exe, &cfg);
    let exit = third.wait_for_worker_or_exit(&cfg);
    let state = updater::load_state(&exe);
    assert!(
        !state.bad_shas.contains(&candidate_sha),
        "two graceful terminations caused the installed release to be rolled back and quarantined"
    );
    assert_eq!(exit, None, "the third launch should start a worker");
    assert_eq!(sha256_hex(&fs::read(&exe).unwrap()), candidate_sha);
}
