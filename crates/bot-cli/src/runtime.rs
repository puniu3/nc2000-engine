//! Shared runtime primitives: lifecycle coordination, OS signals,
//! single-instance `flock`, and unattended log retention.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

static SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_unix_signal(_sig: libc::c_int) {
    SIGNAL_STOP.store(true, Ordering::SeqCst);
}

/// Install async-signal-safe handlers for SIGINT, SIGTERM, and SIGHUP
/// (preserving an inherited SIG_IGN disposition on SIGHUP, e.g. under `nohup`).
pub fn install_signal_handlers() {
    #[cfg(unix)]
    unsafe {
        let handler = handle_unix_signal as *const () as libc::sighandler_t;
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
        let prev_hup = libc::signal(libc::SIGHUP, libc::SIG_IGN);
        if prev_hup != libc::SIG_IGN {
            libc::signal(libc::SIGHUP, handler);
        }
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}

/// Returns true if SIGINT, SIGTERM, or SIGHUP has been received by this process.
pub fn signal_stop_requested() -> bool {
    SIGNAL_STOP.load(Ordering::SeqCst)
}

/// Shared lifecycle state for worker threads (PS bots + Discord/Castle).
#[derive(Clone, Default)]
pub struct ServiceControl {
    draining: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    active_matches: Arc<AtomicUsize>,
    discord_connected: Arc<AtomicBool>,
    discord_fatal: Arc<AtomicBool>,
    unhealthy: Arc<AtomicBool>,
    ps_connected_count: Arc<AtomicUsize>,
}

impl ServiceControl {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn request_drain(&self) {
        self.draining.store(true, Ordering::SeqCst);
    }

    pub fn cancel_drain(&self) {
        self.draining.store(false, Ordering::SeqCst);
    }

    pub fn request_shutdown(&self) {
        self.draining.store(true, Ordering::SeqCst);
        self.shutdown.store(true, Ordering::SeqCst);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst) || self.is_shutdown()
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst) || signal_stop_requested()
    }

    pub fn active_matches(&self) -> usize {
        self.active_matches.load(Ordering::SeqCst)
    }

    pub fn set_discord_connected(&self, connected: bool) {
        self.discord_connected.store(connected, Ordering::SeqCst);
    }

    pub fn is_discord_connected(&self) -> bool {
        self.discord_connected.load(Ordering::SeqCst)
    }

    pub fn set_discord_fatal(&self) {
        self.discord_connected.store(false, Ordering::SeqCst);
        self.discord_fatal.store(true, Ordering::SeqCst);
    }

    pub fn is_discord_fatal(&self) -> bool {
        self.discord_fatal.load(Ordering::SeqCst)
    }

    pub fn mark_unhealthy(&self) {
        self.unhealthy.store(true, Ordering::SeqCst);
    }

    pub fn is_unhealthy(&self) -> bool {
        self.unhealthy.load(Ordering::SeqCst)
    }

    pub fn enter_ps_connected(&self) -> ConnectedGuard {
        self.ps_connected_count.fetch_add(1, Ordering::SeqCst);
        ConnectedGuard {
            counter: Arc::clone(&self.ps_connected_count),
        }
    }

    pub fn ps_connected_count(&self) -> usize {
        self.ps_connected_count.load(Ordering::SeqCst)
    }

    /// Increment active match count; decrements automatically when guard drops.
    pub fn enter_match(&self) -> MatchGuard {
        self.active_matches.fetch_add(1, Ordering::SeqCst);
        MatchGuard {
            counter: Arc::clone(&self.active_matches),
        }
    }

    /// Sleep up to `dur`, waking early if shutdown is requested.
    /// Returns `true` if full duration elapsed, `false` if interrupted by shutdown.
    pub fn sleep_interruptible(&self, dur: Duration) -> bool {
        let deadline = Instant::now() + dur;
        while Instant::now() < deadline {
            if self.is_shutdown() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(rem.min(Duration::from_millis(100)));
        }
        !self.is_shutdown()
    }
}

/// RAII guard tracking an in-flight PS or Castle match (or accepted challenge awaiting room init).
pub struct MatchGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for MatchGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

/// RAII guard tracking an active logged-in PS connection.
pub struct ConnectedGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ConnectedGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Exclusive process lock backed by OS `flock` (auto-released by kernel even on SIGKILL).
/// Never unlinks the lockfile on drop to avoid inode race conditions.
pub struct InstanceLock {
    _file: File,
    path: PathBuf,
}

impl InstanceLock {
    /// Try to acquire an exclusive lock on `path`, retrying briefly to cover `execv` handoffs.
    pub fn acquire(path: &Path, wait_timeout: Duration) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create lock dir {}: {e}", parent.display()))?;
        }

        let deadline = Instant::now() + wait_timeout;
        loop {
            let mut file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(path)
                .map_err(|e| format!("open lockfile {}: {e}", path.display()))?;

            if try_flock_exclusive(&file)? {
                #[cfg(unix)]
                {
                    use std::os::unix::io::AsRawFd;
                    let fd = file.as_raw_fd();
                    unsafe {
                        let flags = libc::fcntl(fd, libc::F_GETFD);
                        if flags >= 0 {
                            let _ = libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                        }
                    }
                }
                let _ = file.set_len(0);
                let _ = file.seek(SeekFrom::Start(0));
                let _ = writeln!(file, "{}", std::process::id());
                let _ = file.flush();
                return Ok(Self {
                    _file: file,
                    path: path.to_path_buf(),
                });
            }

            if Instant::now() >= deadline {
                let mut pid_str = String::new();
                let _ = file.seek(SeekFrom::Start(0));
                let _ = file.read_to_string(&mut pid_str);
                let holder = pid_str.trim();
                let holder_info = if holder.is_empty() {
                    "unknown PID".to_string()
                } else {
                    format!("PID {holder}")
                };
                return Err(format!(
                    "既に起動中です ({holder_info}, lock={})。二重起動は防止されました。",
                    path.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(unix)]
fn try_flock_exclusive(file: &File) -> Result<bool, String> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    #[allow(unreachable_patterns)]
    if err.kind() == std::io::ErrorKind::WouldBlock
        || matches!(err.raw_os_error(), Some(libc::EWOULDBLOCK) | Some(libc::EAGAIN))
    {
        Ok(false)
    } else {
        Err(format!("flock failed: {err}"))
    }
}

#[cfg(not(unix))]
fn try_flock_exclusive(_file: &File) -> Result<bool, String> {
    Ok(true)
}

const LOG_MAX_AGE_SECS: u64 = 30 * 24 * 60 * 60; // 30 days
const LOG_MAX_TOTAL_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB cap
const LOG_TARGET_BYTES: u64 = 384 * 1024 * 1024; // prune down to 384 MiB
const JSONL_ROTATE_BYTES: u64 = 20 * 1024 * 1024; // 20 MiB single-file rotation

/// Keep unattended log growth strictly bounded (30-day age cap and 512 MiB total cap).
pub fn prune_logs(log_dir: &Path) {
    if !log_dir.exists() {
        return;
    }

    // 1. Rotate oversized append-only summary/anomaly logs (.jsonl -> .jsonl.1, .1 -> .2)
    let rotate_targets = [
        log_dir.join("ps").join("matches.jsonl"),
        log_dir.join("castle").join("matches.jsonl"),
        log_dir.join("castle").join("anomalies.jsonl"),
    ];
    for p in &rotate_targets {
        if let Ok(meta) = fs::metadata(p) {
            if meta.len() >= JSONL_ROTATE_BYTES {
                let mut gen1 = p.as_os_str().to_os_string();
                gen1.push(".1");
                let gen1_path = PathBuf::from(gen1);
                let mut gen2 = p.as_os_str().to_os_string();
                gen2.push(".2");
                let gen2_path = PathBuf::from(gen2);
                if gen1_path.exists() {
                    let _ = fs::rename(&gen1_path, &gen2_path);
                }
                let _ = fs::rename(p, &gen1_path);
            }
        }
    }

    let now = SystemTime::now();
    let mut prunable: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total_bytes: u64 = 0;

    // 2. Account for active (non-rotated) summary/anomaly files toward the total cap.
    for p in &rotate_targets {
        if let Ok(meta) = fs::metadata(p) {
            if meta.is_file() {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
    }

    // 3. Include rotated summary/anomaly archives (*.jsonl.1, *.jsonl.2) in age + cap pruning.
    for base in &rotate_targets {
        for suffix in [".1", ".2"] {
            let mut s = base.as_os_str().to_os_string();
            s.push(suffix);
            let p = PathBuf::from(s);
            let Ok(meta) = fs::metadata(&p) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let age_secs = now.duration_since(modified).unwrap_or_default().as_secs();
            if age_secs > LOG_MAX_AGE_SECS {
                let _ = fs::remove_file(&p);
                continue;
            }
            let size = meta.len();
            total_bytes = total_bytes.saturating_add(size);
            prunable.push((modified, size, p));
        }
    }

    // 4. Collect per-match decision / html / llog files for age + size pruning.
    let prune_dirs = [
        log_dir.join("ps").join("decisions"),
        log_dir.join("castle").join("decisions"),
        log_dir.join("castle").join("llog"),
        log_dir.join("castle").join("html"),
    ];
    for dir in &prune_dirs {
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        for item in rd.flatten() {
            let path = item.path();
            let Ok(meta) = item.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let age_secs = now.duration_since(modified).unwrap_or_default().as_secs();
            if age_secs > LOG_MAX_AGE_SECS {
                let _ = fs::remove_file(&path);
                continue;
            }
            let size = meta.len();
            total_bytes = total_bytes.saturating_add(size);
            prunable.push((modified, size, path));
        }
    }

    if total_bytes > LOG_MAX_TOTAL_BYTES {
        prunable.sort_by_key(|(mtime, _, _)| *mtime);
        for (_, size, path) in prunable {
            if total_bytes <= LOG_TARGET_BYTES {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(size);
            }
        }
    }
}
