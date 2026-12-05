//! Barn-compatible thread budget resolution (`BARN_THREADS_FILE` / `BARN_THREADS` /
//! `BARN_MAX_THREADS`) and lightweight resize telemetry.
//!
//! Honors `barn`'s optional multi-thread tail-scaling contract:
//! - `fixed` / `spawn`: reads `BARN_THREADS` (or explicit CLI `--threads` override)
//! - `elastic`: polls `BARN_THREADS_FILE` (single ASCII integer line, atomically renamed by
//!   `barnd`) at natural wave boundaries, throttled so polling stays sub-microsecond amortized.
//! - On `wasm32`, always returns `1`.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Observed thread-count telemetry for a process or decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ThreadStats {
    pub min: usize,
    pub max: usize,
    pub last: usize,
    pub resizes: u64,
}

#[cfg(not(target_arch = "wasm32"))]
static OVERRIDE_THREADS: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(target_arch = "wasm32"))]
static LAST_OBSERVED: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(target_arch = "wasm32"))]
static MIN_OBSERVED: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(target_arch = "wasm32"))]
static MAX_OBSERVED: AtomicUsize = AtomicUsize::new(0);
#[cfg(not(target_arch = "wasm32"))]
static RESIZE_COUNT: AtomicU64 = AtomicU64::new(0);
#[cfg(not(target_arch = "wasm32"))]
static LAST_POLL_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(not(target_arch = "wasm32"))]
static START_INSTANT: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Set an explicit default thread count (e.g. from CLI `--threads <N>` or tests).
/// Passing `0` clears the override and falls back to `BARN_THREADS` / `1`.
/// Note: when `BARN_THREADS_FILE` is set in the environment (elastic mode), the live
/// file value takes precedence over the static override so `barnd` can grow/shrink cores.
pub fn set_default_threads(n: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        OVERRIDE_THREADS.store(n, Ordering::Relaxed);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = n;
    }
}

/// Reset observed telemetry counters (useful at game/request boundaries or in tests).
pub fn reset_stats() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        LAST_OBSERVED.store(0, Ordering::Relaxed);
        MIN_OBSERVED.store(0, Ordering::Relaxed);
        MAX_OBSERVED.store(0, Ordering::Relaxed);
        RESIZE_COUNT.store(0, Ordering::Relaxed);
        LAST_POLL_MS.store(0, Ordering::Relaxed);
    }
}

/// Snapshot observed thread telemetry (`min`, `max`, `last`, `resizes`).
pub fn stats() -> ThreadStats {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let last = LAST_OBSERVED.load(Ordering::Relaxed);
        if last == 0 {
            let cur = current_threads();
            return ThreadStats {
                min: cur,
                max: cur,
                last: cur,
                resizes: 0,
            };
        }
        ThreadStats {
            min: MIN_OBSERVED.load(Ordering::Relaxed),
            max: MAX_OBSERVED.load(Ordering::Relaxed),
            last,
            resizes: RESIZE_COUNT.load(Ordering::Relaxed),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        ThreadStats {
            min: 1,
            max: 1,
            last: 1,
            resizes: 0,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_pos_usize(s: &str) -> Option<usize> {
    s.trim().parse::<usize>().ok().filter(|&v| v >= 1)
}

#[cfg(not(target_arch = "wasm32"))]
fn record_observed(n: usize) {
    let prev = LAST_OBSERVED.swap(n, Ordering::Relaxed);
    if prev == 0 {
        MIN_OBSERVED.store(n, Ordering::Relaxed);
        MAX_OBSERVED.store(n, Ordering::Relaxed);
        return;
    }
    if prev != n {
        RESIZE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    let mut cur_min = MIN_OBSERVED.load(Ordering::Relaxed);
    while cur_min == 0 || n < cur_min {
        match MIN_OBSERVED.compare_exchange_weak(
            cur_min,
            n,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => cur_min = actual,
        }
    }
    let mut cur_max = MAX_OBSERVED.load(Ordering::Relaxed);
    while n > cur_max {
        match MAX_OBSERVED.compare_exchange_weak(
            cur_max,
            n,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => cur_max = actual,
        }
    }
}

/// Return the currently allocated thread budget (`>= 1`).
///
/// In `elastic` mode (`BARN_THREADS_FILE` set), re-reads the atomic integer file at most
/// once every ~10 ms (or immediately when `force_poll` is true).
pub fn current_threads() -> usize {
    current_threads_impl(false)
}

/// Force an unthrottled check of `BARN_THREADS_FILE` / `BARN_THREADS`.
pub fn poll_threads_now() -> usize {
    current_threads_impl(true)
}

#[cfg(target_arch = "wasm32")]
fn current_threads_impl(_force_poll: bool) -> usize {
    1
}

#[cfg(not(target_arch = "wasm32"))]
fn current_threads_impl(force_poll: bool) -> usize {
    let max_cap = std::env::var("BARN_MAX_THREADS")
        .ok()
        .and_then(|v| parse_pos_usize(&v));

    if let Ok(path) = std::env::var("BARN_THREADS_FILE") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            let now_ms = START_INSTANT
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_millis() as u64;
            let cached = LAST_OBSERVED.load(Ordering::Relaxed);
            let last_ms = LAST_POLL_MS.load(Ordering::Relaxed);
            if !force_poll && cached >= 1 && now_ms.saturating_sub(last_ms) < 10 {
                return cached;
            }
            LAST_POLL_MS.store(now_ms, Ordering::Relaxed);
            if let Ok(raw) = std::fs::read_to_string(trimmed) {
                if let Some(mut parsed) = parse_pos_usize(&raw) {
                    if let Some(cap) = max_cap {
                        parsed = parsed.min(cap);
                    }
                    record_observed(parsed);
                    return parsed;
                }
            }
            if cached >= 1 {
                return cached;
            }
        }
    }

    let ov = OVERRIDE_THREADS.load(Ordering::Relaxed);
    let mut n = if ov >= 1 {
        ov
    } else {
        std::env::var("BARN_THREADS")
            .ok()
            .and_then(|v| parse_pos_usize(&v))
            .unwrap_or(1)
    };
    if let Some(cap) = max_cap {
        n = n.min(cap);
    }
    record_observed(n);
    n
}

#[cfg(not(target_arch = "wasm32"))]
mod pool {
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    type Task = Box<dyn FnOnce() + Send + 'static>;

    struct QueueState {
        tasks: VecDeque<Task>,
        workers: usize,
    }

    struct Shared {
        mu: Mutex<QueueState>,
        cv: Condvar,
    }

    static POOL: OnceLock<Arc<Shared>> = OnceLock::new();

    fn shared() -> &'static Arc<Shared> {
        POOL.get_or_init(|| {
            Arc::new(Shared {
                mu: Mutex::new(QueueState {
                    tasks: VecDeque::new(),
                    workers: 0,
                }),
                cv: Condvar::new(),
            })
        })
    }

    /// Ensure at least `needed` background worker threads exist in the persistent pool.
    /// Workers sleep on a `Condvar` (0% CPU) whenever no parallel tasks are queued.
    fn ensure_workers(needed: usize) {
        if needed == 0 {
            return;
        }
        let sh = shared();
        let mut guard = sh.mu.lock().unwrap();
        while guard.workers < needed {
            guard.workers += 1;
            let sh_clone = Arc::clone(sh);
            let idx = guard.workers;
            let _ = std::thread::Builder::new()
                .name(format!("nc2000-w{idx}"))
                .spawn(move || loop {
                    let task = {
                        let mut g = sh_clone.mu.lock().unwrap();
                        while g.tasks.is_empty() {
                            g = sh_clone.cv.wait(g).unwrap();
                        }
                        g.tasks.pop_front().unwrap()
                    };
                    task();
                });
        }
    }

    /// Run `items` across up to `threads` threads (current thread + up to `threads - 1`
    /// persistent parked workers), returning results in exact input order.
    pub fn run_ordered<T, R, F>(threads: usize, mut items: Vec<T>, f: F) -> Vec<R>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(T) -> R + Send + Sync + 'static,
    {
        let n = items.len();
        if n <= 1 || threads <= 1 {
            return items.into_iter().map(f).collect();
        }
        let workers_to_use = (threads - 1).min(n - 1);
        ensure_workers(workers_to_use);

        let f_arc = Arc::new(f);
        let first = items.remove(0);
        let rem = n - 1;
        let done_state = Arc::new((
            Mutex::new(((0..rem).map(|_| None).collect::<Vec<Option<R>>>(), 0usize)),
            Condvar::new(),
        ));

        let sh = shared();
        {
            let mut g = sh.mu.lock().unwrap();
            for (slot_i, item) in items.into_iter().enumerate() {
                let f_c = Arc::clone(&f_arc);
                let ds_c = Arc::clone(&done_state);
                g.tasks.push_back(Box::new(move || {
                    let res = f_c(item);
                    let (ref mu, ref cv) = *ds_c;
                    let mut dg = mu.lock().unwrap();
                    dg.0[slot_i] = Some(res);
                    dg.1 += 1;
                    if dg.1 == rem {
                        cv.notify_one();
                    }
                }));
            }
            sh.cv.notify_all();
        }

        let first_res = f_arc(first);

        let (ref mu, ref cv) = *done_state;
        let mut dg = mu.lock().unwrap();
        while dg.1 < rem {
            dg = cv.wait(dg).unwrap();
        }
        let mut out = Vec::with_capacity(n);
        out.push(first_res);
        for slot in dg.0.iter_mut() {
            out.push(slot.take().unwrap());
        }
        out
    }
}

/// Run `'static` items across up to `threads` threads (current thread + persistent parked
/// workers), returning results in exact input order.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_parallel_ordered<T, R, F>(threads: usize, items: Vec<T>, f: F) -> Vec<R>
where
    T: Send + 'static,
    R: Send + 'static,
    F: Fn(T) -> R + Send + Sync + 'static,
{
    pool::run_ordered(threads, items, f)
}

