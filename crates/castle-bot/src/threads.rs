//! Barn-compatible thread budget resolution (`BARN_THREADS_FILE` / `BARN_THREADS` /
//! `BARN_MAX_THREADS`) and persistent parked worker pool for `gen2-castle-bot`.
//!
//! Honors `barn`'s multi-thread tail-scaling contract:
//! - `fixed` / `spawn`: reads `BARN_THREADS` (or explicit CLI `--threads` override).
//! - `elastic`: polls `BARN_THREADS_FILE` (single ASCII integer line, atomically renamed by
//!   `barnd`) at natural step/wave boundaries, throttled (~10 ms) so polling stays
//!   sub-microsecond amortized while growing/shrinking cores dynamically with zero restart loss.
//! - On `wasm32`, always returns `1`.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Observed thread-count telemetry for a process or decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
/// When `BARN_THREADS_FILE` is set in the environment (`elastic` mode), the live
/// file value takes precedence so `barnd` can grow and shrink cores dynamically.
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
        match MIN_OBSERVED.compare_exchange_weak(cur_min, n, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur_min = actual,
        }
    }
    let mut cur_max = MAX_OBSERVED.load(Ordering::Relaxed);
    while n > cur_max {
        match MAX_OBSERVED.compare_exchange_weak(cur_max, n, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur_max = actual,
        }
    }
}

/// Return the currently allocated thread budget (`>= 1`).
///
/// In `elastic` mode (`BARN_THREADS_FILE` set), re-reads the atomic integer file at most
/// once every ~10 ms (or immediately via `poll_threads_now`).
pub fn current_threads() -> usize {
    current_threads_impl(false)
}

/// Force an unthrottled check of `BARN_THREADS_FILE` / `BARN_THREADS`.
pub fn poll_threads_now() -> usize {
    current_threads_impl(true)
}

/// True iff `BARN_THREADS_FILE` is configured (`barn` elastic mode where thread budget can grow mid-search).
pub fn is_elastic_active() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var("BARN_THREADS_FILE")
            .ok()
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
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
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};

    thread_local! {
        static IN_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    type Task = Box<dyn FnOnce() + Send + 'static>;

    struct QueueState {
        tasks: VecDeque<Task>,
        workers: usize,
        reserved: usize,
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
                    reserved: 0,
                }),
                cv: Condvar::new(),
            })
        })
    }

    fn ensure_workers(needed: usize) {
        if needed == 0 {
            return;
        }
        let sh = shared();
        let mut guard = sh.mu.lock().unwrap();
        while guard.workers < needed {
            let sh_clone = Arc::clone(sh);
            let idx = guard.workers + 1;
            if std::thread::Builder::new()
                .name(format!("g2c-w{idx}"))
                .spawn(move || {
                    IN_WORKER.set(true);
                    loop {
                        let task = {
                            let mut g = sh_clone.mu.lock().unwrap();
                            while g.tasks.is_empty() {
                                g = sh_clone.cv.wait(g).unwrap();
                            }
                            g.tasks.pop_front().unwrap()
                        };
                        task();
                    }
                })
                .is_err()
            {
                break;
            }
            guard.workers += 1;
        }
    }

    pub fn run_ordered<T, R, F>(threads: usize, items: Vec<T>, f: F) -> Vec<R>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(T) -> R + Send + Sync + 'static,
    {
        let n = items.len();
        // A nested call cannot wait for a pool whose workers may all be
        // running the enclosing call.
        if n <= 1 || threads <= 1 || IN_WORKER.get() {
            return items.into_iter().map(f).collect();
        }
        let requested = (threads - 1).min(n - 1);
        ensure_workers(requested);
        let sh = shared();
        let mut queue = sh.mu.lock().unwrap();
        // A busy worker may itself be waiting for this call to finish.
        // Only dispatch to idle workers, including reservations in the queue.
        let workers = requested.min(queue.workers - queue.reserved);
        if workers == 0 {
            drop(queue);
            return items.into_iter().map(f).collect();
        }

        // The pool retains its high-water mark after a budget decrease.
        // Queue at most one task per allocated worker, not one per item.
        let mut items = items.into_iter().enumerate();
        let first = items.next().unwrap();
        let starts: Vec<_> = items.by_ref().take(workers).collect();
        let pending = Mutex::new(items);
        let drain = Arc::new(move |(i, item): (usize, T)| {
            catch_unwind(AssertUnwindSafe(|| {
                let mut results = vec![(i, f(item))];
                loop {
                    let next = pending.lock().unwrap().next();
                    let Some((i, item)) = next else { break };
                    results.push((i, f(item)));
                }
                results
            }))
        });
        let (tx, rx) = mpsc::channel();
        queue.reserved += workers;
        for start in starts {
            let drain = Arc::clone(&drain);
            let tx = tx.clone();
            queue.tasks.push_back(Box::new(move || {
                let result = drain(start);
                drop(drain);
                shared().mu.lock().unwrap().reserved -= 1;
                let _ = tx.send(result);
            }));
        }
        drop(queue);
        drop(tx);
        sh.cv.notify_all();

        let first = drain(first);
        let mut output: Vec<Option<R>> = (0..n).map(|_| None).collect();
        let mut panic = None;
        for result in std::iter::once(first).chain(rx) {
            match result {
                Ok(entries) => {
                    for (idx, value) in entries {
                        output[idx] = Some(value);
                    }
                }
                Err(payload) => panic = Some(payload),
            }
        }
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
        output.into_iter().map(Option::unwrap).collect()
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

#[cfg(target_arch = "wasm32")]
pub fn run_parallel_ordered<T, R, F>(_: usize, items: Vec<T>, f: F) -> Vec<R>
where
    F: Fn(T) -> R,
{
    items.into_iter().map(f).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn elastic_threads_file_grow_shrink_and_cap() {
        let _guard = ENV_LOCK.lock().unwrap();
        let tmp = std::env::temp_dir().join(format!("g2c-threads-test-{}.txt", std::process::id()));
        std::fs::write(&tmp, "1\n").unwrap();

        let prev_file = std::env::var_os("BARN_THREADS_FILE");
        let prev_max = std::env::var_os("BARN_MAX_THREADS");
        let prev_th = std::env::var_os("BARN_THREADS");

        std::env::set_var("BARN_THREADS_FILE", &tmp);
        std::env::set_var("BARN_MAX_THREADS", "6");
        std::env::remove_var("BARN_THREADS");
        set_default_threads(0);
        reset_stats();

        assert_eq!(poll_threads_now(), 1);
        std::fs::write(&tmp, "4\n").unwrap();
        assert_eq!(poll_threads_now(), 4);
        std::fs::write(&tmp, "12\n").unwrap();
        assert_eq!(poll_threads_now(), 6); // capped by BARN_MAX_THREADS
        std::fs::write(&tmp, "2\n").unwrap();
        assert_eq!(poll_threads_now(), 2);

        let st = stats();
        assert_eq!(st.min, 1);
        assert_eq!(st.max, 6);
        assert_eq!(st.last, 2);
        assert_eq!(st.resizes, 3);

        let _ = std::fs::remove_file(&tmp);
        match prev_file {
            Some(v) => std::env::set_var("BARN_THREADS_FILE", v),
            None => std::env::remove_var("BARN_THREADS_FILE"),
        }
        match prev_max {
            Some(v) => std::env::set_var("BARN_MAX_THREADS", v),
            None => std::env::remove_var("BARN_MAX_THREADS"),
        }
        match prev_th {
            Some(v) => std::env::set_var("BARN_THREADS", v),
            None => std::env::remove_var("BARN_THREADS"),
        }
    }

    #[test]
    fn run_parallel_ordered_preserves_order() {
        let items: Vec<u64> = (0..64).collect();
        let out = run_parallel_ordered(4, items.clone(), |x| x * x + 1);
        let expected: Vec<u64> = items.into_iter().map(|x| x * x + 1).collect();
        assert_eq!(out, expected);
    }
}
