//! Plaintext JSONL, JSON, raw HTML/text log writers (with fsync), and failure-safe console logging.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

/// Create a brand-new exclusive file (`O_CREAT | O_EXCL`) under `dir` with a unique suffix,
/// retrying on filename collisions to avoid races and symlink clobbering.
pub fn create_unique_file(
    dir: &Path,
    prefix: &str,
    unix_mode: Option<u32>,
) -> io::Result<(File, PathBuf)> {
    static UNIQUE_SEQ: AtomicU64 = AtomicU64::new(1);
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = UNIQUE_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("{prefix}.{pid}.{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if let Some(mode) = unix_mode {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(mode);
        }
        #[cfg(not(unix))]
        let _ = unix_mode;
        match opts.open(&path) {
            Ok(f) => return Ok((f, path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("exhausted unique temp file retries under {}", dir.display()),
    ))
}

/// Write a line to stderr without ever panicking on EPIPE or ENOSPC.
pub fn safe_eprintln(msg: &str) {
    let mut err = io::stderr().lock();
    let _ = writeln!(err, "{msg}");
}

/// Write a line to stdout without ever panicking on EPIPE or ENOSPC.
pub fn safe_println(msg: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{msg}");
}

/// Append one compact JSON line to `path`, creating parent directories as needed.
pub fn append_jsonl(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let line = serde_json::to_string(value).map_err(|e| format!("serialize jsonl: {e}"))?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(())
}

/// Write raw bytes atomically + fsync to `path`.
pub fn write_bytes_atomic(path: &Path, content: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    let base_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let prefix = format!(".{base_name}.tmp");
    let (mut f, tmp) = create_unique_file(parent, &prefix, None)
        .map_err(|e| format!("create temp file in {}: {e}", parent.display()))?;
    let write_res = (|| -> io::Result<()> {
        f.write_all(content)?;
        f.sync_all()?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", tmp.display()));
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })?;
    Ok(())
}

/// Write raw plaintext (e.g. HTML/LLOG snapshot or state JSON) atomically + fsync to `path`.
pub fn write_text_atomic(path: &Path, content: &str) -> Result<(), String> {
    write_bytes_atomic(path, content.as_bytes())
}
