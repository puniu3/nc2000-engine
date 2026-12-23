//! Built-in Parent Watchdog Supervisor + Child Worker architecture.
//!
//! Launching `./nc2000-bot` starts the Supervisor:
//!   - discovers/bootstraps `nc2000-bot.json`
//!   - holds exclusive `flock` single-instance lock on the installation directory (and config dir)
//!   - supervises the child worker (`--internal-worker`) with auto-restart & capped backoff
//!   - polls GitHub Releases for updates once healthy, drains active matches cleanly,
//!     swaps atomically, re-execs in place (`execv`), and automatically rolls back to `.prev`
//!     if a new release crashes before staying healthy.

use std::ffi::OsString;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::assets::{
    binary_sha256, load_dex, load_learnsets, presence_label, utc_now_iso, version_info,
    EMBEDDED_BELIEF_POOL_V3_JSON,
};
use crate::config::{self, AppConfig, ConfigResolution};
use crate::discord;
use crate::logger::{create_unique_file, safe_eprintln, safe_println, write_text_atomic};
use crate::refuge_sync;
use crate::runtime::{
    install_signal_handlers, prune_logs, signal_stop_requested, InstanceLock, ServiceControl,
};
use crate::stats::collect_recent_human_stats;
use crate::teams::{check_castle_team_dir, embedded_v5_pool};
use crate::updater::{
    self, apply_staged_update, auto_update_disabled, check_and_stage_update,
    cleanup_stale_staging, exec_self, is_valid_sha256, modify_state, quarantine_sha,
    rollback_to_prev, StagedUpdate,
};

const CTRL_PREFIX: &str = "\x1eNC2000_CTRL:";
const DEFAULT_UPDATE_INITIAL_DELAY_SECS: u64 = 10;
const DEFAULT_UPDATE_INTERVAL_SECS: u64 = 900; // 15 minutes
const DEFAULT_HEALTH_PROMOTE_SECS: u64 = 60;
const DEFAULT_DRAIN_TIMEOUT_SECS: u64 = 2700; // 45 minutes
const LOG_PRUNE_INTERVAL: Duration = Duration::from_secs(6 * 3600);
const STATUS_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(60);

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

fn sup_log(msg: &str) {
    safe_eprintln(&format!("[nc2000-bot {}] {msg}", utc_now_iso()));
}

/// Safe default 0-ULP parallel search thread count for the consumer appliance binary:
/// matches physical cores on HT desktop/laptop CPUs (`2C/4T -> 2T`, `4C/8T -> 4T`, capped at `4`)
/// while staying `1T` on 1-vCPU hosts and honoring `BARN_THREADS` / `BARN_THREADS_FILE`.
fn auto_search_threads_for_logical(logical: usize) -> usize {
    if logical <= 1 {
        1
    } else {
        (logical / 2).clamp(2, 4)
    }
}

fn configure_worker_search_threads() -> usize {
    let env_configured = ["BARN_THREADS_FILE", "BARN_THREADS"].iter().any(|k| {
        std::env::var(k)
            .ok()
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    });
    if !env_configured {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let target = auto_search_threads_for_logical(logical);
        gen2_castle_bot::threads::set_default_threads(target);
        nc2000_bot::threads::set_default_threads(target);
    }
    gen2_castle_bot::threads::current_threads()
}

fn emit_ctrl(event: &str) {
    let line = format!("{CTRL_PREFIX}{}", json!({ "event": event }));
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

#[derive(Debug)]
enum WorkerEvent {
    Ready,
    Drained,
    Unhealthy,
}

struct ManagedWorker {
    child: Child,
    stdin: Option<ChildStdin>,
    events: Receiver<WorkerEvent>,
    reader_thread: Option<std::thread::JoinHandle<()>>,
    spawned_at: Instant,
    ready: bool,
    ready_at: Option<Instant>,
    unhealthy: bool,
}

impl ManagedWorker {
    fn spawn(exe_path: &Path, config_path: &Path) -> Result<Self, String> {
        let mut child = Command::new(exe_path)
            .arg("--internal-worker")
            .arg("--config")
            .arg(config_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn worker: {e}"))?;

        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let (tx, rx) = mpsc::channel();

        let reader_thread = stdout.map(|out| {
            std::thread::spawn(move || {
                let reader = BufReader::new(out);
                for line_res in reader.lines() {
                    let Ok(line) = line_res else {
                        break;
                    };
                    if let Some(json_part) = line.strip_prefix(CTRL_PREFIX) {
                        if let Ok(val) = serde_json::from_str::<Value>(json_part) {
                            match val.get("event").and_then(Value::as_str) {
                                Some("ready") => {
                                    let _ = tx.send(WorkerEvent::Ready);
                                }
                                Some("drained") => {
                                    let _ = tx.send(WorkerEvent::Drained);
                                }
                                Some("unhealthy") => {
                                    let _ = tx.send(WorkerEvent::Unhealthy);
                                }
                                _ => {}
                            }
                        }
                    } else {
                        safe_println(&line);
                    }
                }
            })
        });

        Ok(Self {
            child,
            stdin,
            events: rx,
            reader_thread,
            spawned_at: Instant::now(),
            ready: false,
            ready_at: None,
            unhealthy: false,
        })
    }

    fn send_cmd(&mut self, cmd: &str) {
        if let Some(ref mut stdin) = self.stdin {
            let _ = writeln!(stdin, "{cmd}");
            let _ = stdin.flush();
        }
    }

    fn poll_events(&mut self) -> Vec<WorkerEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.events.try_recv() {
            match ev {
                WorkerEvent::Ready if !self.ready => {
                    self.ready = true;
                    self.ready_at = Some(Instant::now());
                }
                WorkerEvent::Unhealthy => {
                    self.unhealthy = true;
                }
                _ => {}
            }
            out.push(ev);
        }
        out
    }

    fn try_wait(&mut self) -> Option<std::process::ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    /// Gracefully stop the worker via stdin `shutdown`, escalating to SIGTERM then SIGKILL.
    fn stop_gracefully(&mut self, grace: Duration) {
        self.send_cmd("shutdown");
        self.stdin = None; // closing stdin also triggers EOF shutdown
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if self.try_wait().is_some() {
                self.join_reader();
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }

        #[cfg(unix)]
        unsafe {
            libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM);
        }

        let term_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < term_deadline {
            if self.try_wait().is_some() {
                self.join_reader();
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }

        let _ = self.child.kill();
        let _ = self.child.wait();
        self.join_reader();
    }

    fn join_reader(&mut self) {
        if let Some(h) = self.reader_thread.take() {
            let _ = h.join();
        }
    }
}

/// Acquire deterministic exclusive locks covering BOTH the executable installation directory
/// (protecting `.prev`, `.nc2000-bot.state.json`, staging files, and preventing duplicate
/// instances of the same binary via different configs) AND the config directory (preventing
/// two different binaries from running the same config).
fn acquire_instance_locks(
    exe_dir: &Path,
    config_base_dir: &Path,
    wait: Duration,
) -> Result<Vec<InstanceLock>, String> {
    let exe_canon = fs::canonicalize(exe_dir).unwrap_or_else(|_| exe_dir.to_path_buf());
    let cfg_canon =
        fs::canonicalize(config_base_dir).unwrap_or_else(|_| config_base_dir.to_path_buf());

    let mut lock_paths = vec![exe_canon.join(".nc2000-bot.lock")];
    if cfg_canon != exe_canon {
        lock_paths.push(cfg_canon.join(".nc2000-bot.lock"));
    }
    // Sort deterministically to eliminate AB/BA lock-order deadlocks.
    lock_paths.sort();

    let mut locks = Vec::with_capacity(lock_paths.len());
    for p in lock_paths {
        locks.push(InstanceLock::acquire(&p, wait)?);
    }
    Ok(locks)
}

fn verify_dir_writable(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create log_dir {}: {e}", dir.display()))?;
    let (mut f, probe) = create_unique_file(dir, ".nc2000-write-check", None)
        .map_err(|e| format!("log_dir is not writable ({}): {e}", dir.display()))?;
    let write_res = f.write_all(b"ok");
    drop(f);
    let _ = fs::remove_file(&probe);
    write_res.map_err(|e| format!("log_dir write failed ({}): {e}", dir.display()))
}

/// Entrypoint for `--internal-check-config --config <path>`:
/// validates config, startable services, effective log_dir write access, and embedded data
/// with zero network side effects.
pub fn run_check_config(config_path: &Path) -> Result<(), String> {
    let cfg = config::load_config(config_path)?;
    let Some(disc) = cfg.discord.as_ref() else {
        return Err("有効な Discord 設定がありません".to_string());
    };

    verify_dir_writable(&cfg.log_dir)?;

    let dex = load_dex();
    let learnsets = load_learnsets();
    let pool = embedded_v5_pool();
    if pool.teams.is_empty() {
        return Err("embedded v5 pool is empty".to_string());
    }
    let _: Value = serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON)
        .map_err(|e| format!("embedded belief pool json: {e}"))?;

    if let Some(dir) = &disc.team_dir {
        if dir.exists() {
            let _ = check_castle_team_dir(dir, &dex, &learnsets);
        }
    }

    safe_println(
        &json!({
            "ok": true,
            "discord_enabled": true,
            "log_dir": cfg.log_dir.display().to_string(),
        })
        .to_string(),
    );
    Ok(())
}

/// Spawn worker with resilient retry/backoff so transient `EAGAIN`/`ENOMEM` never kills Supervisor.
fn spawn_worker_with_retry(
    exe_path: &Path,
    config_path: &Path,
) -> Option<ManagedWorker> {
    let mut backoff_secs: u64 = 2;
    loop {
        if signal_stop_requested() {
            return None;
        }
        match ManagedWorker::spawn(exe_path, config_path) {
            Ok(w) => return Some(w),
            Err(e) => {
                sup_log(&format!(
                    "ワーカー起動に失敗しました ({e}); {backoff_secs}秒後に再試行します"
                ));
                let dl = Instant::now() + Duration::from_secs(backoff_secs);
                while Instant::now() < dl && !signal_stop_requested() {
                    std::thread::sleep(Duration::from_millis(100));
                }
                backoff_secs = (backoff_secs * 2).min(60);
            }
        }
    }
}

/// Main consumer Supervisor entrypoint (`./nc2000-bot`).
pub fn run_supervisor(
    explicit_config: Option<PathBuf>,
    passthrough_args: Vec<OsString>,
) -> Result<(), String> {
    install_signal_handlers();

    // Capture executable path and SHA-256 up-front BEFORE any future rename can occur.
    let raw_exe =
        std::env::current_exe().map_err(|e| format!("cannot determine executable path: {e}"))?;
    let exe_path = fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
    let current_sha = binary_sha256().to_string();
    let exe_dir = updater::exe_dir(&exe_path);
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    // 1. Discover or bootstrap config
    let cfg: AppConfig = match config::discover_or_bootstrap(
        explicit_config.as_deref(),
        &exe_dir,
        &cwd,
    )? {
        ConfigResolution::Bootstrapped(path) => {
            safe_println(&format!(
                "[nc2000-bot] 初回設定ファイルを作成しました: {}\n\
                 Discord Bot Token (discord.token) を記入してから、もう一度 ./nc2000-bot を起動してください。",
                path.display()
            ));
            return Ok(());
        }
        ConfigResolution::Loaded(c) => c,
    };

    if !cfg.has_any_service() {
        return Err(format!(
            "有効な Discord Token が設定されていません ({})。\n\
             ファイル内の discord.token を設定してから再起動してください。",
            cfg.config_path.display()
        ));
    }

    // 2. Single-instance exclusive locks on BOTH exe_dir and config base_dir.
    // Locks stay held across `exec_self` (`FD_CLOEXEC` releases them atomically on execv
    // success and keeps ownership intact if execv fails).
    let mut locks = acquire_instance_locks(&exe_dir, &cfg.base_dir, Duration::from_secs(3))?;

    // 3. Clean stale temp files and check post-update crash-loop guard
    cleanup_stale_staging(&exe_path);

    let mut pending_update_active = false;
    let mut boot_failure_counted = false;
    let mut state_corrupted = false;
    let clear_unrecoverable_pending = |exe: &Path, bad_sha: &str| {
        let _ = modify_state(exe, |st| {
            st.pending_update = None;
            (true, ())
        });
        let _ = quarantine_sha(exe, bad_sha);
    };
    let undo_probation_boot_failure = |exe: &Path, sha: &str, active: bool, counted: bool| {
        if active && counted {
            let sha_ref = sha.to_string();
            let _ = modify_state(exe, |st| {
                if let Some(ref mut pending) = st.pending_update {
                    if pending.new_sha256.eq_ignore_ascii_case(&sha_ref)
                        && pending.boot_failures > 0
                    {
                        pending.boot_failures -= 1;
                        return (true, ());
                    }
                }
                (false, ())
            });
        }
    };

    if is_valid_sha256(&current_sha) {
        match modify_state(&exe_path, |st| {
            if let Some(ref mut pending) = st.pending_update {
                if pending.new_sha256.eq_ignore_ascii_case(&current_sha) {
                    if pending.boot_failures >= 2 {
                        return (false, true);
                    }
                    pending.boot_failures += 1;
                    return (true, false);
                }
                // Stale pending entry for another binary version; clear cleanly.
                st.pending_update = None;
                return (true, false);
            }
            (false, false)
        }) {
            Ok(true) => {
                sup_log("更新後の連続起動失敗を検知したため、直前のバージョンへ自動ロールバックします。");
                if let Err(e) = rollback_to_prev(&exe_path, &current_sha) {
                    sup_log(&format!(
                        "ロールバック失敗 ({e}); pending_update を解除して現行プロセスで継続します"
                    ));
                    clear_unrecoverable_pending(&exe_path, &current_sha);
                } else if let Err(e) = exec_self(&exe_path, &passthrough_args) {
                    sup_log(&format!(
                        "ロールバック後の execv 失敗 ({e}); 現行プロセスで継続します"
                    ));
                } else {
                    unreachable!();
                }
            }
            Ok(false) => match updater::try_load_state(&exe_path) {
                Ok(st) => {
                    if st
                        .pending_update
                        .as_ref()
                        .map(|p| p.new_sha256.eq_ignore_ascii_case(&current_sha))
                        .unwrap_or(false)
                    {
                        pending_update_active = true;
                        boot_failure_counted = true;
                    }
                }
                Err(e) => {
                    sup_log(&format!(
                        "update state 読み込みエラー ({e}); 自動更新を一時無効化します"
                    ));
                    state_corrupted = true;
                }
            },
            Err(e) => {
                sup_log(&format!(
                    "update state 読み込み/更新エラー ({e}); 自動更新を一時無効化します"
                ));
                state_corrupted = true;
            }
        }
    }

    sup_log(&format!(
        "startup ok: {} sha={} config={} discord={}",
        presence_label(),
        &current_sha[..current_sha.len().min(12)],
        cfg.config_path.display(),
        if cfg.discord.is_some() { "on" } else { "off" },
    ));

    // 4. Spawn background update checker thread (paused while pending_update_active or draining)
    let check_interval = Duration::from_secs(env_u64(
        "NC2000_UPDATE_CHECK_SECS",
        DEFAULT_UPDATE_INTERVAL_SECS,
    ));
    let (upd_tx, upd_rx) = mpsc::sync_channel::<StagedUpdate>(1);
    let updater_stop = Arc::new(AtomicBool::new(false));
    let updater_paused = Arc::new(AtomicBool::new(pending_update_active));
    let can_auto_update =
        !auto_update_disabled() && is_valid_sha256(&current_sha) && !state_corrupted;
    if can_auto_update {
        let stop_flag = Arc::clone(&updater_stop);
        let pause_flag = Arc::clone(&updater_paused);
        let exe_for_upd = exe_path.clone();
        let sha_for_upd = current_sha.clone();
        let cfg_for_upd = cfg.config_path.clone();
        let initial_delay = Duration::from_secs(env_u64(
            "NC2000_UPDATE_INITIAL_DELAY_SECS",
            DEFAULT_UPDATE_INITIAL_DELAY_SECS,
        ));
        let _ = std::thread::Builder::new()
            .name("auto-updater".to_string())
            .spawn(move || {
                let sleep_until = |dur: Duration| -> bool {
                    let dl = Instant::now() + dur;
                    while Instant::now() < dl {
                        if stop_flag.load(Ordering::SeqCst) || signal_stop_requested() {
                            return false;
                        }
                        let rem = dl.saturating_duration_since(Instant::now());
                        std::thread::sleep(rem.min(Duration::from_millis(200)));
                    }
                    !stop_flag.load(Ordering::SeqCst) && !signal_stop_requested()
                };

                if !sleep_until(initial_delay) {
                    return;
                }
                loop {
                    // Wait while probation or drain/apply is in progress.
                    while pause_flag.load(Ordering::SeqCst) {
                        if !sleep_until(Duration::from_secs(1)) {
                            return;
                        }
                    }

                    match check_and_stage_update(&exe_for_upd, &sha_for_upd, &cfg_for_upd) {
                        Ok(Some(staged)) => {
                            // Pause further downloads until supervisor finishes or postpones this update.
                            pause_flag.store(true, Ordering::SeqCst);
                            if upd_tx.send(staged).is_err() {
                                return;
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            sup_log(&format!("update check warning: {e}"));
                        }
                    }
                    if !sleep_until(check_interval) {
                        break;
                    }
                }
            });
    } else if auto_update_disabled() {
        sup_log("auto-update disabled via NC2000_DISABLE_AUTO_UPDATE");
    } else {
        sup_log("auto-update disabled (cannot hash current executable)");
    }

    // 5. Main watchdog loop
    let health_promote_dur = Duration::from_secs(env_u64(
        "NC2000_HEALTH_PROMOTE_SECS",
        DEFAULT_HEALTH_PROMOTE_SECS,
    ));
    let ready_timeout = Duration::from_secs(env_u64(
        "NC2000_READY_TIMEOUT_SECS",
        health_promote_dur.as_secs().max(30),
    ));
    let drain_timeout = Duration::from_secs(env_u64(
        "NC2000_DRAIN_TIMEOUT_SECS",
        DEFAULT_DRAIN_TIMEOUT_SECS,
    ));

    let Some(mut worker) = spawn_worker_with_retry(&exe_path, &cfg.config_path) else {
        updater_stop.store(true, Ordering::SeqCst);
        if signal_stop_requested() {
            undo_probation_boot_failure(
                &exe_path,
                &current_sha,
                pending_update_active,
                boot_failure_counted,
            );
        }
        locks.clear();
        return Ok(());
    };
    let mut crash_backoff_secs: u64 = 2;
    let mut rapid_pending_failures: u32 = 0;
    let mut postpone_until: Option<Instant> = None;

    loop {
        if signal_stop_requested() {
            sup_log("終了シグナルを受信しました。安全に停止します...");
            updater_stop.store(true, Ordering::SeqCst);
            worker.stop_gracefully(Duration::from_secs(10));
            break;
        }

        let _ = worker.poll_events();

        // Resume updater after any postpone cooldown expires (and once probation finishes).
        if let Some(until) = postpone_until {
            if Instant::now() >= until {
                postpone_until = None;
                if !pending_update_active {
                    updater_paused.store(false, Ordering::SeqCst);
                }
            }
        }

        // Check if worker exited unexpectedly BEFORE checking probation promotion.
        if let Some(status) = worker.try_wait() {
            worker.join_reader();
            let lived = worker.spawned_at.elapsed();
            sup_log(&format!(
                "ワーカープロセスが終了しました (status={status}, uptime={}s)",
                lived.as_secs()
            ));

            let still_in_probation = pending_update_active
                && (!worker.ready
                    || worker
                        .ready_at
                        .map(|t| t.elapsed() < health_promote_dur)
                        .unwrap_or(true));
            if still_in_probation {
                rapid_pending_failures += 1;
                if !worker.ready || rapid_pending_failures >= 2 {
                    sup_log(
                        "更新直後のワーカー異常終了を検知したため、直前のバージョンへ自動ロールバックします。",
                    );
                    if let Err(e) = rollback_to_prev(&exe_path, &current_sha) {
                        sup_log(&format!(
                            "ロールバック失敗 ({e}); pending_update を解除して継続します"
                        ));
                        clear_unrecoverable_pending(&exe_path, &current_sha);
                        pending_update_active = false;
                        boot_failure_counted = false;
                        postpone_until = Some(Instant::now() + check_interval);
                    } else if let Err(e) = exec_self(&exe_path, &passthrough_args) {
                        sup_log(&format!("ロールバック後の execv 失敗 ({e}); 継続します"));
                        pending_update_active = false;
                        boot_failure_counted = false;
                        postpone_until = Some(Instant::now() + check_interval);
                    } else {
                        unreachable!();
                    }
                }
            }

            if lived >= Duration::from_secs(120) {
                crash_backoff_secs = 2;
            }
            sup_log(&format!("{crash_backoff_secs}秒後にワーカーを再起動します..."));
            let sleep_dl = Instant::now() + Duration::from_secs(crash_backoff_secs);
            while Instant::now() < sleep_dl && !signal_stop_requested() {
                std::thread::sleep(Duration::from_millis(100));
            }
            if signal_stop_requested() {
                break;
            }
            // Cap at 120s so even an external crash loop cannot breach Discord's 1000 IDENTIFY/day limit.
            crash_backoff_secs = (crash_backoff_secs * 2).min(120);
            match spawn_worker_with_retry(&exe_path, &cfg.config_path) {
                Some(w) => worker = w,
                None => break,
            }
            continue;
        }

        // During probation, roll back if a service thread panics / fails fatally OR worker hangs before ready.
        if pending_update_active
            && (worker.unhealthy || (!worker.ready && worker.spawned_at.elapsed() >= ready_timeout))
        {
            let reason = if worker.unhealthy {
                "更新直後のワーカー致命エラー/パニックを検知したため"
            } else {
                "更新直後のワーカーが起動完了(ready)しなかったため"
            };
            sup_log(&format!("{reason}、直前のバージョンへ自動ロールバックします。"));
            worker.stop_gracefully(Duration::from_secs(5));
            if let Err(e) = rollback_to_prev(&exe_path, &current_sha) {
                sup_log(&format!(
                    "ロールバック失敗 ({e}); pending_update を解除して継続します"
                ));
                clear_unrecoverable_pending(&exe_path, &current_sha);
                pending_update_active = false;
                boot_failure_counted = false;
                postpone_until = Some(Instant::now() + check_interval);
            } else if let Err(e) = exec_self(&exe_path, &passthrough_args) {
                sup_log(&format!("ロールバック後の execv 失敗 ({e}); 継続します"));
                pending_update_active = false;
                boot_failure_counted = false;
                postpone_until = Some(Instant::now() + check_interval);
            } else {
                unreachable!();
            }
            match spawn_worker_with_retry(&exe_path, &cfg.config_path) {
                Some(w) => worker = w,
                None => break,
            }
            continue;
        }

        // Promote pending update once worker has been ready, healthy & alive for `health_promote_dur`.
        if pending_update_active && worker.ready && !worker.unhealthy {
            if let Some(ready_at) = worker.ready_at {
                if ready_at.elapsed() >= health_promote_dur {
                    let promoted = modify_state(&exe_path, |st| {
                        st.pending_update = None;
                        (true, ())
                    })
                    .is_ok();
                    if promoted {
                        pending_update_active = false;
                        boot_failure_counted = false;
                        if postpone_until.is_none() {
                            updater_paused.store(false, Ordering::SeqCst);
                        }
                        sup_log(&format!(
                            "更新後の稼働確認が完了しました (sha={})",
                            &current_sha[..current_sha.len().min(12)]
                        ));
                    }
                }
            }
        }

        // Check if updater staged a verified new binary (never apply while probation or cooldown active)
        if !pending_update_active && postpone_until.is_none() {
            if let Ok(staged) = upd_rx.try_recv() {
                sup_log(&format!(
                    "新しいバージョン (sha={}) を適用するため、対戦終了を待機します...",
                    &staged.sha256[..staged.sha256.len().min(12)]
                ));
                worker.send_cmd("drain");
                let drain_deadline = Instant::now() + drain_timeout;
                let mut drained = false;
                let mut aborted_by_signal = false;

                while Instant::now() < drain_deadline {
                    if signal_stop_requested() {
                        aborted_by_signal = true;
                        break;
                    }
                    for ev in worker.poll_events() {
                        if matches!(ev, WorkerEvent::Drained) {
                            drained = true;
                        }
                    }
                    if drained {
                        break;
                    }
                    if worker.try_wait().is_some() {
                        drained = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }

                if aborted_by_signal {
                    let _ = fs::remove_file(&staged.staging_path);
                    updater_stop.store(true, Ordering::SeqCst);
                    worker.stop_gracefully(Duration::from_secs(10));
                    break;
                }

                if !drained {
                    // Never interrupt a live human match: cancel drain, flush queue, and cool down.
                    sup_log("対戦が継続中のため今回の更新適用を延期します。");
                    worker.send_cmd("undrain");
                    let _ = fs::remove_file(&staged.staging_path);
                    while let Ok(extra) = upd_rx.try_recv() {
                        let _ = fs::remove_file(&extra.staging_path);
                    }
                    postpone_until = Some(Instant::now() + check_interval);
                    continue;
                }

                // Drained cleanly: stop current worker, swap atomically, execv (locks stay held via FD_CLOEXEC).
                worker.stop_gracefully(Duration::from_secs(10));

                match apply_staged_update(&exe_path, &current_sha, &staged) {
                    Ok(()) => {
                        sup_log("バイナリの差し替え完了。インプレース再起動します...");
                        if let Err(e) = exec_self(&exe_path, &passthrough_args) {
                            sup_log(&format!(
                                "execv 失敗 ({e}); 旧バージョンへ復旧し現行プロセスで継続します"
                            ));
                            if let Err(rb_err) = rollback_to_prev(&exe_path, &staged.sha256) {
                                sup_log(&format!("execv 失敗後のロールバックも失敗: {rb_err}"));
                                clear_unrecoverable_pending(&exe_path, &staged.sha256);
                            }
                            postpone_until = Some(Instant::now() + check_interval);
                            match spawn_worker_with_retry(&exe_path, &cfg.config_path) {
                                Some(w) => worker = w,
                                None => break,
                            }
                        } else {
                            unreachable!();
                        }
                    }
                    Err(e) => {
                        sup_log(&format!(
                            "更新適用に失敗しました ({e}); 現行バージョンで続行します"
                        ));
                        let _ = fs::remove_file(&staged.staging_path);
                        postpone_until = Some(Instant::now() + check_interval);
                        match spawn_worker_with_retry(&exe_path, &cfg.config_path) {
                            Some(w) => worker = w,
                            None => break,
                        }
                    }
                }
            }
        }

        std::thread::sleep(Duration::from_millis(100));
    }

    // Clean operator shutdown during probation is NOT a boot crash: undo our startup increment.
    if signal_stop_requested() {
        undo_probation_boot_failure(
            &exe_path,
            &current_sha,
            pending_update_active,
            boot_failure_counted,
        );
    }

    updater_stop.store(true, Ordering::SeqCst);
    // Do NOT block shutdown for a 180s in-flight HTTP download; release locks and exit promptly.
    locks.clear();
    sup_log("stopped cleanly");
    Ok(())
}

/// Child worker entrypoint (`--internal-worker --config <path>`).
pub fn run_worker(config_path: &Path) -> Result<(), String> {
    install_signal_handlers();

    // Cache binary hash early while binary is intact.
    let _ = binary_sha256();

    let cfg = config::load_config(config_path)?;
    if !cfg.has_any_service() {
        return Err("有効な Discord 設定がありません".to_string());
    }

    verify_dir_writable(&cfg.log_dir)?;

    // Warm up embedded assets upfront so any asset corruption fails before `ready`.
    let _ = load_dex();
    let _ = load_learnsets();

    let search_threads = configure_worker_search_threads();
    sup_log(&format!("worker configured search_threads={search_threads}"));

    let control = ServiceControl::new();

    // Stdin command listener: also detects parent Supervisor death (EOF) immediately.
    {
        let ctrl = control.clone();
        std::thread::spawn(move || {
            let stdin = io::stdin();
            let reader = BufReader::new(stdin.lock());
            for line_res in reader.lines() {
                let Ok(line) = line_res else {
                    break;
                };
                match line.trim() {
                    "drain" => {
                        ctrl.request_drain();
                        let drain_ctrl = ctrl.clone();
                        std::thread::spawn(move || {
                            while drain_ctrl.is_draining() && !drain_ctrl.is_shutdown() {
                                if drain_ctrl.active_matches() == 0 {
                                    emit_ctrl("drained");
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(200));
                            }
                        });
                    }
                    "undrain" => {
                        ctrl.cancel_drain();
                    }
                    "shutdown" => {
                        ctrl.request_shutdown();
                        return;
                    }
                    _ => {}
                }
            }
            // Parent closed stdin or died unexpectedly -> shut down cleanly (no orphan!).
            ctrl.request_shutdown();
        });
    }

    // Periodic log retention + `status.json` heartbeat thread
    let mut threads: Vec<std::thread::JoinHandle<()>> = Vec::new();
    {
        let log_dir = cfg.log_dir.clone();
        let ctrl = control.clone();
        let disc_on = cfg.discord.is_some();
        let self_name = cfg.discord.as_ref().map(|d| d.pbs_name.clone());
        let started_iso = utc_now_iso();
        threads.push(std::thread::spawn(move || {
            prune_logs(&log_dir);
            let mut last_prune = Instant::now();
            loop {
                let seen_refuge_seq = ctrl.refuge_sync_seq();
                let recent_7d = collect_recent_human_stats(&log_dir, self_name.as_deref());
                let status_val = json!({
                    "ts": utc_now_iso(),
                    "started_at": started_iso,
                    "pid": std::process::id(),
                    "search_threads": search_threads,
                    "version": version_info(),
                    "discord_enabled": disc_on,
                    "discord_connected": ctrl.is_discord_connected(),
                    "discord_fatal": ctrl.is_discord_fatal(),
                    "active_matches": ctrl.active_matches(),
                    "draining": ctrl.is_draining(),
                    "recent_7d_stats": recent_7d.to_json(),
                    "refuge_sync": refuge_sync::read_sync_state_json(&log_dir),
                });
                let status_path = log_dir.join("status.json");
                if let Ok(pretty) = serde_json::to_string_pretty(&status_val) {
                    let _ = write_text_atomic(&status_path, &format!("{pretty}\n"));
                }
                if last_prune.elapsed() >= LOG_PRUNE_INTERVAL {
                    prune_logs(&log_dir);
                    last_prune = Instant::now();
                }
                let deadline = Instant::now() + STATUS_HEARTBEAT_INTERVAL;
                while Instant::now() < deadline {
                    if ctrl.is_shutdown() {
                        return;
                    }
                    if ctrl.refuge_sync_seq() != seen_refuge_seq {
                        break;
                    }
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if !ctrl.sleep_interruptible(rem.min(Duration::from_secs(1))) {
                        return;
                    }
                }
            }
        }));
    }

    // Detached daily Refuge Google Sheet CSV snapshot sync thread (never blocks graceful shutdown
    // or marks the worker unhealthy on transient network issues).
    {
        let log_dir = cfg.log_dir.clone();
        let csv_url = refuge_sync::effective_sheet_csv_url(cfg.refuge_sheet_csv_url.as_deref());
        let ctrl = control.clone();
        let _ = std::thread::Builder::new()
            .name("refuge-sheet-sync".to_string())
            .spawn(move || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    refuge_sync::run_sync_loop(log_dir, csv_url, ctrl);
                }));
            });
    }

    // Discord + Castle service thread (panic-isolated with backoff)
    if let Some(disc_cfg) = cfg.discord.clone() {
        let log_dir = cfg.log_dir.clone();
        let ctrl = control.clone();
        threads.push(std::thread::spawn(move || {
            let mut backoff_secs: u64 = 5;
            while !ctrl.is_shutdown() && !ctrl.is_discord_fatal() {
                let started = Instant::now();
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    discord::run_service(disc_cfg.clone(), log_dir.clone(), ctrl.clone());
                }));
                match res {
                    Ok(()) => break,
                    Err(_) => {
                        safe_eprintln(&format!(
                            "[discord] service panicked (isolated); restarting in {backoff_secs}s"
                        ));
                        ctrl.set_discord_connected(false);
                        ctrl.mark_unhealthy();
                        if started.elapsed() >= Duration::from_secs(120) {
                            backoff_secs = 5;
                        }
                        if !ctrl.sleep_interruptible(Duration::from_secs(backoff_secs)) {
                            break;
                        }
                        backoff_secs = (backoff_secs * 2).min(120);
                    }
                }
            }
        }));
    }

    // Signal readiness to Supervisor
    emit_ctrl("ready");

    // Wait for shutdown signal, forwarding unhealthy service signals to Supervisor.
    let mut emitted_unhealthy = false;
    while !control.is_shutdown() {
        if !emitted_unhealthy && control.is_unhealthy() {
            emit_ctrl("unhealthy");
            emitted_unhealthy = true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    for h in threads {
        let _ = h.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::auto_search_threads_for_logical;

    #[test]
    fn auto_search_threads_matches_physical_core_curve() {
        assert_eq!(auto_search_threads_for_logical(0), 1);
        assert_eq!(auto_search_threads_for_logical(1), 1);
        assert_eq!(auto_search_threads_for_logical(2), 2);
        assert_eq!(auto_search_threads_for_logical(3), 2);
        assert_eq!(auto_search_threads_for_logical(4), 2);
        assert_eq!(auto_search_threads_for_logical(6), 3);
        assert_eq!(auto_search_threads_for_logical(8), 4);
        assert_eq!(auto_search_threads_for_logical(16), 4);
    }
}
