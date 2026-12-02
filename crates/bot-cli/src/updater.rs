//! Autonomous no-brick self-updater for `nc2000-bot`.
//!
//! Fetches `manifest.json` from GitHub Releases `latest` (no REST API rate limit),
//! verifies target + monotonic release timestamp + SHA-256, runs candidate
//! `--internal-selftest` AND `--internal-check-config` against the operator's live
//! config before touching disk, backs up `.prev`, swaps atomically, and supports
//! automatic rollback + bad-SHA quarantine.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::assets::{commit_timestamp, utc_now_iso, BINARY_VERSION, BUILD_TARGET};
use crate::logger::{create_unique_file, safe_eprintln, write_text_atomic};

pub const DEFAULT_UPDATE_BASE_URL: &str =
    "https://github.com/puniu3/nc2000-engine/releases/latest/download";

const MAX_MANIFEST_BYTES: usize = 1024 * 1024; // 1 MiB
const MAX_BINARY_BYTES: u64 = 200 * 1024 * 1024; // 200 MiB
const MAX_BAD_SHAS: usize = 32;
const SELFTEST_TIMEOUT: Duration = Duration::from_secs(60);
const CONFIG_CHECK_TIMEOUT: Duration = Duration::from_secs(20);

/// Serializes all in-process read-modify-write operations on `.nc2000-bot.state.json`.
static STATE_MUTEX: Mutex<()> = Mutex::new(());
const MAX_GATE_CAPTURE_BYTES: usize = 256 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReleaseManifest {
    pub schema: String,
    pub binary: String,
    pub sha256: String,
    pub target: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub engine_git_sha: Option<String>,
    #[serde(default)]
    pub commit_timestamp: Option<u64>,
    #[serde(default)]
    pub allow_downgrade: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingUpdate {
    pub new_sha256: String,
    pub prev_sha256: String,
    pub started_unix: u64,
    pub boot_failures: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UpdateState {
    #[serde(default)]
    pub pending_update: Option<PendingUpdate>,
    #[serde(default)]
    pub bad_shas: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct StagedUpdate {
    pub staging_path: PathBuf,
    pub sha256: String,
    pub engine_git_sha: Option<String>,
}

enum GateError {
    /// Candidate binary ran and definitively failed self-test or config validation.
    Deterministic(String),
    /// Transient host/OS failure (spawn EAGAIN/ENOMEM or timeout under heavy CPU load).
    Transient(String),
}

fn log_line(msg: &str) {
    safe_eprintln(&format!("[updater {}] {msg}", utc_now_iso()));
}

pub fn update_base_url() -> String {
    std::env::var("NC2000_UPDATE_BASE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_UPDATE_BASE_URL.to_string())
}

pub fn auto_update_disabled() -> bool {
    std::env::var("NC2000_DISABLE_AUTO_UPDATE")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

pub fn state_file_path(exe_path: &Path) -> PathBuf {
    exe_dir(exe_path).join(".nc2000-bot.state.json")
}

pub fn prev_binary_path(exe_path: &Path) -> PathBuf {
    let mut name = exe_path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| OsString::from("nc2000-bot"));
    name.push(".prev");
    exe_dir(exe_path).join(name)
}

pub fn exe_dir(exe_path: &Path) -> PathBuf {
    exe_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn load_state_unlocked(exe_path: &Path) -> Result<UpdateState, String> {
    let path = state_file_path(exe_path);
    match fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str::<UpdateState>(&raw)
            .map_err(|e| format!("parse update state {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(UpdateState::default()),
        Err(e) => Err(format!("read update state {}: {e}", path.display())),
    }
}

fn save_state_unlocked(exe_path: &Path, state: &UpdateState) -> Result<(), String> {
    let path = state_file_path(exe_path);
    let text = serde_json::to_string_pretty(state)
        .map_err(|e| format!("serialize update state: {e}"))?;
    write_text_atomic(&path, &format!("{text}\n"))
}

pub fn try_load_state(exe_path: &Path) -> Result<UpdateState, String> {
    let _guard = STATE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    load_state_unlocked(exe_path)
}

pub fn load_state(exe_path: &Path) -> UpdateState {
    try_load_state(exe_path).unwrap_or_default()
}

pub fn save_state(exe_path: &Path, state: &UpdateState) -> Result<(), String> {
    let _guard = STATE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    save_state_unlocked(exe_path, state)
}

/// Atomically read, mutate, and persist `.nc2000-bot.state.json` under `STATE_MUTEX`.
pub fn modify_state<F, R>(exe_path: &Path, f: F) -> Result<R, String>
where
    F: FnOnce(&mut UpdateState) -> (bool, R),
{
    let _guard = STATE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let mut st = load_state_unlocked(exe_path)?;
    let (changed, res) = f(&mut st);
    if changed {
        save_state_unlocked(exe_path, &st)?;
    }
    Ok(res)
}

fn push_bad_sha(state: &mut UpdateState, sha: &str) {
    let sha_low = sha.trim().to_ascii_lowercase();
    if sha_low.is_empty() {
        return;
    }
    if !state.bad_shas.iter().any(|s| s == &sha_low) {
        state.bad_shas.push(sha_low);
        if state.bad_shas.len() > MAX_BAD_SHAS {
            let excess = state.bad_shas.len() - MAX_BAD_SHAS;
            state.bad_shas.drain(0..excess);
        }
    }
}

pub fn quarantine_sha(exe_path: &Path, sha: &str) -> Result<(), String> {
    let _guard = STATE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let mut st = load_state_unlocked(exe_path)?;
    push_bad_sha(&mut st, sha);
    save_state_unlocked(exe_path, &st)
}

pub fn cleanup_stale_staging(exe_path: &Path) {
    let dir = exe_dir(exe_path);
    let Ok(rd) = fs::read_dir(&dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with(".nc2000-bot.staging.")
            || s.starts_with(".nc2000-bot.prev.tmp.")
            || s.starts_with(".nc2000-bot.rollback.tmp.")
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn is_safe_asset_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub fn validate_manifest(m: &ReleaseManifest, expected_target: &str) -> Result<String, String> {
    if !m.schema.starts_with("nc2000-bot-release-v") {
        return Err(format!("unsupported manifest schema `{}`", m.schema));
    }
    if m.target != expected_target {
        return Err(format!(
            "manifest target `{}` does not match binary target `{expected_target}`",
            m.target
        ));
    }
    if !is_safe_asset_filename(&m.binary) {
        return Err(format!("unsafe manifest binary name `{}`", m.binary));
    }
    let sha = m.sha256.trim().to_ascii_lowercase();
    if !is_valid_sha256(&sha) {
        return Err(format!("invalid manifest sha256 `{}`", m.sha256));
    }
    if let Some(sz) = m.size_bytes {
        if sz == 0 || sz > MAX_BINARY_BYTES {
            return Err(format!("manifest size_bytes out of bounds: {sz}"));
        }
    }
    Ok(sha)
}

fn dir_is_writable(dir: &Path) -> bool {
    match create_unique_file(dir, ".nc2000-bot.wprobe", None) {
        Ok((file, probe)) => {
            drop(file);
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn http_agent(timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(timeout)
        .redirects(5)
        .build()
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    if total == 0 {
        return Err(format!("staged file {} is empty", path.display()));
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Check remote release manifest; if a newer valid binary exists, download to a unique
/// staging path, verify SHA-256, run `--internal-selftest` AND `--internal-check-config`,
/// and return the staged candidate.
pub fn check_and_stage_update(
    exe_path: &Path,
    current_sha: &str,
    config_path: &Path,
) -> Result<Option<StagedUpdate>, String> {
    if !is_valid_sha256(current_sha) {
        return Err("current binary SHA-256 is unavailable; skipping auto-update".to_string());
    }

    let state = try_load_state(exe_path)?;
    if state.pending_update.is_some() {
        return Ok(None);
    }

    let dir = exe_dir(exe_path);
    if !dir_is_writable(&dir) {
        return Err(format!(
            "executable directory is not writable ({}); skipping auto-update",
            dir.display()
        ));
    }

    let base = update_base_url();
    let manifest_url = format!("{base}/manifest.json");
    let ua = format!("nc2000-bot/{BINARY_VERSION}");

    let agent = http_agent(Duration::from_secs(20));
    let resp = agent
        .get(&manifest_url)
        .set("User-Agent", &ua)
        .set("Accept", "application/json")
        .call()
        .map_err(|e| format!("fetch manifest {manifest_url}: {e}"))?;

    let mut manifest_buf = Vec::new();
    resp.into_reader()
        .take((MAX_MANIFEST_BYTES + 1) as u64)
        .read_to_end(&mut manifest_buf)
        .map_err(|e| format!("read manifest body: {e}"))?;
    if manifest_buf.len() > MAX_MANIFEST_BYTES {
        return Err("manifest.json exceeded 1 MiB limit".to_string());
    }

    let manifest: ReleaseManifest = serde_json::from_slice(&manifest_buf)
        .map_err(|e| format!("parse manifest.json: {e}"))?;
    let expected_sha = validate_manifest(&manifest, BUILD_TARGET)?;

    if expected_sha == current_sha.to_ascii_lowercase() {
        return Ok(None);
    }

    // Prevent accidental downgrades (e.g., re-running an old CI tag) unless explicitly permitted.
    let current_ts = commit_timestamp();
    if let Some(remote_ts) = manifest.commit_timestamp {
        if current_ts > 0 && remote_ts < current_ts && manifest.allow_downgrade != Some(true) {
            log_line(&format!(
                "skipping older release (remote_ts={remote_ts} < current_ts={current_ts})"
            ));
            return Ok(None);
        }
    }

    if state.bad_shas.iter().any(|s| s == &expected_sha) {
        log_line(&format!(
            "skipping quarantined release sha={}",
            &expected_sha[..12]
        ));
        return Ok(None);
    }

    log_line(&format!(
        "new release detected: sha={} git={} (current={})",
        &expected_sha[..12],
        manifest.engine_git_sha.as_deref().unwrap_or("unknown"),
        &current_sha[..current_sha.len().min(12)]
    ));

    let bin_url = format!("{base}/{}", manifest.binary);
    let (staging_path, actual_sha) = download_and_hash(&bin_url, &ua, &dir, manifest.size_bytes)?;

    if actual_sha != expected_sha {
        let _ = fs::remove_file(&staging_path);
        return Err(format!(
            "SHA-256 mismatch for {}: expected {}, got {}",
            manifest.binary, expected_sha, actual_sha
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = fs::set_permissions(&staging_path, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&staging_path);
            return Err(format!("chmod staging binary: {e}"));
        }
    }

    // Gate 1: candidate binary self-test on this exact host
    if let Err(err) = run_candidate_gate(
        &staging_path,
        &[OsStr::new("--internal-selftest"), OsStr::new("64")],
        SELFTEST_TIMEOUT,
    ) {
        let _ = fs::remove_file(&staging_path);
        return match err {
            GateError::Deterministic(msg) => {
                let _ = quarantine_sha(exe_path, &expected_sha);
                Err(format!("candidate self-test failed (quarantined): {msg}"))
            }
            GateError::Transient(msg) => {
                Err(format!("candidate self-test transient failure (will retry): {msg}"))
            }
        };
    }

    // Gate 2: candidate binary validates the operator's real live config file (zero network side effects)
    if let Err(err) = run_candidate_gate(
        &staging_path,
        &[
            OsStr::new("--internal-check-config"),
            OsStr::new("--config"),
            config_path.as_os_str(),
        ],
        CONFIG_CHECK_TIMEOUT,
    ) {
        let _ = fs::remove_file(&staging_path);
        return match err {
            GateError::Deterministic(msg) => {
                let _ = quarantine_sha(exe_path, &expected_sha);
                Err(format!("candidate config check failed (quarantined): {msg}"))
            }
            GateError::Transient(msg) => {
                Err(format!("candidate config check transient failure (will retry): {msg}"))
            }
        };
    }

    log_line(&format!(
        "candidate verified & passed self-test + config-check (sha={})",
        &expected_sha[..12]
    ));

    Ok(Some(StagedUpdate {
        staging_path,
        sha256: expected_sha,
        engine_git_sha: manifest.engine_git_sha,
    }))
}

fn download_and_hash(
    url: &str,
    ua: &str,
    dir: &Path,
    expected_size: Option<u64>,
) -> Result<(PathBuf, String), String> {
    let agent = http_agent(Duration::from_secs(180));
    let resp = agent
        .get(url)
        .set("User-Agent", ua)
        .call()
        .map_err(|e| format!("download {url}: {e}"))?;

    let mut reader = resp.into_reader();
    let (mut file, dest) = create_unique_file(dir, ".nc2000-bot.staging", None)
        .map_err(|e| format!("create staging file in {}: {e}", dir.display()))?;
    let write_res = (|| -> Result<String, String> {
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut total: u64 = 0;

        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("read download stream: {e}"))?;
            if n == 0 {
                break;
            }
            total = total.saturating_add(n as u64);
            if total > MAX_BINARY_BYTES {
                return Err(format!(
                    "downloaded binary exceeded max size limit ({MAX_BINARY_BYTES} bytes)"
                ));
            }
            hasher.update(&buf[..n]);
            file.write_all(&buf[..n])
                .map_err(|e| format!("write staging file: {e}"))?;
        }
        file.sync_all()
            .map_err(|e| format!("fsync staging file: {e}"))?;

        if total == 0 {
            return Err("downloaded binary was empty".to_string());
        }
        if let Some(exp) = expected_size {
            if total != exp {
                return Err(format!(
                    "downloaded size mismatch: expected {exp}, got {total}"
                ));
            }
        }

        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex)
    })();
    drop(file);
    match write_res {
        Ok(hex) => Ok((dest, hex)),
        Err(e) => {
            let _ = fs::remove_file(&dest);
            Err(e)
        }
    }
}

fn read_bounded_pipe<R: Read>(mut reader: R, limit: usize) -> Vec<u8> {
    let mut captured = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if captured.len() < limit {
                    let take = n.min(limit - captured.len());
                    captured.extend_from_slice(&buf[..take]);
                }
            }
            Err(_) => break,
        }
    }
    captured
}

fn is_transient_gate_io_error(stderr: &str) -> bool {
    let low = stderr.to_ascii_lowercase();
    low.contains("log_dir is not writable")
        || low.contains("log_dir write failed")
        || low.contains("create log_dir")
        || low.contains("no space left on device")
        || low.contains("read-only file system")
        || low.contains("too many open files")
        || low.contains("resource temporarily unavailable")
        || low.contains("input/output error")
}

fn run_candidate_gate(bin: &Path, args: &[&OsStr], timeout: Duration) -> Result<(), GateError> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            // Spawn failures like EAGAIN / ENOMEM / ETXTBSY are host-transient;
            // ENOEXEC (exec format error) is deterministic.
            let raw = e.raw_os_error();
            #[cfg(unix)]
            let is_exec_format = raw == Some(libc::ENOEXEC);
            #[cfg(not(unix))]
            let is_exec_format = false;
            let msg = format!("spawn {}: {e}", bin.display());
            if is_exec_format {
                GateError::Deterministic(msg)
            } else {
                GateError::Transient(msg)
            }
        })?;

    // Drain stdout/stderr concurrently so verbose gate output can never deadlock a 64 KiB pipe.
    let stdout_handle = child.stdout.take().map(|out| {
        std::thread::spawn(move || read_bounded_pipe(out, MAX_GATE_CAPTURE_BYTES))
    });
    let stderr_handle = child.stderr.take().map(|err| {
        std::thread::spawn(move || read_bounded_pipe(err, MAX_GATE_CAPTURE_BYTES))
    });

    let join_pipes = |out_h: Option<std::thread::JoinHandle<Vec<u8>>>,
                      err_h: Option<std::thread::JoinHandle<Vec<u8>>>| {
        let stdout_bytes = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
        let stderr_bytes = err_h.and_then(|h| h.join().ok()).unwrap_or_default();
        (stdout_bytes, stderr_bytes)
    };

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let (stdout_bytes, stderr_bytes) = join_pipes(stdout_handle, stderr_handle);
                if !status.success() {
                    let stderr = String::from_utf8_lossy(&stderr_bytes);
                    let snippet: String = stderr.trim().chars().take(240).collect();
                    #[cfg(unix)]
                    {
                        use std::os::unix::process::ExitStatusExt;
                        if status.signal() == Some(libc::SIGKILL) {
                            return Err(GateError::Transient(format!(
                                "killed by SIGKILL ({status}): {snippet}"
                            )));
                        }
                    }
                    if is_transient_gate_io_error(&stderr) {
                        return Err(GateError::Transient(format!(
                            "host I/O error ({status}): {snippet}"
                        )));
                    }
                    return Err(GateError::Deterministic(format!("exit={status}: {snippet}")));
                }
                let stdout = String::from_utf8_lossy(&stdout_bytes);
                let ok = stdout
                    .lines()
                    .rev()
                    .find(|l| l.trim().starts_with('{'))
                    .and_then(|l| serde_json::from_str::<Value>(l.trim()).ok())
                    .and_then(|v| v.get("ok").and_then(Value::as_bool))
                    .unwrap_or(false);
                if !ok {
                    return Err(GateError::Deterministic(
                        "gate did not emit {\"ok\":true} JSON".to_string(),
                    ));
                }
                return Ok(());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = join_pipes(stdout_handle, stderr_handle);
                    return Err(GateError::Transient(format!(
                        "timed out after {}s",
                        timeout.as_secs()
                    )));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_pipes(stdout_handle, stderr_handle);
                return Err(GateError::Transient(format!("wait error: {e}")));
            }
        }
    }
}

/// Atomically copy `src` to `dst` via unique exclusive temp file + fsync + chmod 0755 + rename.
fn atomic_copy_executable(src: &Path, dst: &Path, tmp_tag: &str) -> Result<(), String> {
    let dir = exe_dir(dst);
    let prefix = format!(".nc2000-bot.{tmp_tag}.tmp");
    let (mut out_f, tmp) = create_unique_file(&dir, &prefix, Some(0o755))
        .map_err(|e| format!("create temp file in {}: {e}", dir.display()))?;
    let copy_res = (|| -> Result<(), String> {
        let mut in_f = File::open(src).map_err(|e| format!("open {}: {e}", src.display()))?;
        std::io::copy(&mut in_f, &mut out_f)
            .map_err(|e| format!("copy {} -> {}: {e}", src.display(), tmp.display()))?;
        out_f
            .sync_all()
            .map_err(|e| format!("fsync {}: {e}", tmp.display()))?;
        Ok(())
    })();
    drop(out_f);
    if let Err(e) = copy_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("chmod {}: {e}", tmp.display()));
        }
    }

    fs::rename(&tmp, dst).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), dst.display())
    })
}

/// Backup current binary to `.prev`, record `pending_update`, and atomically swap candidate in place.
///
/// Refuses to overwrite `.prev` / `pending_update` while an earlier unpromoted update is still
/// awaiting health confirmation, and re-hashes `staged.staging_path` before touching disk.
pub fn apply_staged_update(
    exe_path: &Path,
    current_sha: &str,
    staged: &StagedUpdate,
) -> Result<(), String> {
    let _guard = STATE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    let mut state = load_state_unlocked(exe_path)?;
    if let Some(ref existing) = state.pending_update {
        return Err(format!(
            "cannot apply update while previous release sha={} is still awaiting health confirmation",
            &existing.new_sha256[..existing.new_sha256.len().min(12)]
        ));
    }

    // Re-verify staged file integrity right before touching `.prev` or `exe_path`.
    let verified_sha = sha256_file(&staged.staging_path)?;
    if !verified_sha.eq_ignore_ascii_case(&staged.sha256) {
        return Err(format!(
            "staged binary integrity mismatch before swap: expected {}, got {}",
            staged.sha256, verified_sha
        ));
    }

    let prev_path = prev_binary_path(exe_path);
    atomic_copy_executable(exe_path, &prev_path, "prev")?;

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let prev_state = state.clone();
    state.pending_update = Some(PendingUpdate {
        new_sha256: staged.sha256.to_ascii_lowercase(),
        prev_sha256: current_sha.to_ascii_lowercase(),
        started_unix: now_unix,
        boot_failures: 0,
    });
    save_state_unlocked(exe_path, &state)?;

    if let Err(e) = fs::rename(&staged.staging_path, exe_path) {
        let _ = save_state_unlocked(exe_path, &prev_state);
        return Err(format!(
            "atomic swap {} -> {} failed: {e}",
            staged.staging_path.display(),
            exe_path.display()
        ));
    }

    log_line(&format!(
        "swapped binary to sha={} (backup at {})",
        &staged.sha256[..staged.sha256.len().min(12)],
        prev_path.display()
    ));
    Ok(())
}

/// Restore `.prev` over `exe_path`, quarantine `bad_sha`, and clear `pending_update`.
/// Verifies `.prev` SHA-256 against `pending_update.prev_sha256` before touching `exe_path`.
/// Returns `Err` if state reading, integrity verification, restoration, or quarantine persistence fails.
pub fn rollback_to_prev(exe_path: &Path, bad_sha: &str) -> Result<(), String> {
    let _guard = STATE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

    let mut state = load_state_unlocked(exe_path)?;
    let prev_path = prev_binary_path(exe_path);
    if !prev_path.is_file() {
        return Err(format!("rollback binary not found at {}", prev_path.display()));
    }
    if let Some(ref pending) = state.pending_update {
        if is_valid_sha256(&pending.prev_sha256) {
            let prev_actual = sha256_file(&prev_path)?;
            if !prev_actual.eq_ignore_ascii_case(&pending.prev_sha256) {
                return Err(format!(
                    "rollback binary SHA-256 mismatch: expected {}, got {}",
                    pending.prev_sha256, prev_actual
                ));
            }
        }
    }
    atomic_copy_executable(&prev_path, exe_path, "rollback")?;
    state.pending_update = None;
    push_bad_sha(&mut state, bad_sha);
    save_state_unlocked(exe_path, &state)?;
    log_line(&format!(
        "ROLLED BACK to {} and quarantined sha={}",
        prev_path.display(),
        &bad_sha[..bad_sha.len().min(12)]
    ));
    Ok(())
}

/// Replace the current process image in-place with `exe_path` and the given CLI arguments.
#[cfg(unix)]
pub fn exec_self(exe_path: &Path, passthrough_args: &[OsString]) -> Result<(), String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_exe = CString::new(exe_path.as_os_str().as_bytes())
        .map_err(|e| format!("invalid exe path for execv: {e}"))?;
    let mut c_args: Vec<CString> = Vec::with_capacity(passthrough_args.len() + 1);
    c_args.push(c_exe.clone());
    for a in passthrough_args {
        let ca = CString::new(a.as_bytes()).map_err(|e| format!("invalid arg for execv: {e}"))?;
        c_args.push(ca);
    }
    let mut ptrs: Vec<*const libc::c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    ptrs.push(std::ptr::null());

    unsafe {
        libc::execv(c_exe.as_ptr(), ptrs.as_ptr());
    }
    let err = std::io::Error::last_os_error();
    Err(format!("execv({}) failed: {err}", exe_path.display()))
}

#[cfg(not(unix))]
pub fn exec_self(_exe_path: &Path, _passthrough_args: &[OsString]) -> Result<(), String> {
    Err("execv self-restart is only supported on Unix".to_string())
}
