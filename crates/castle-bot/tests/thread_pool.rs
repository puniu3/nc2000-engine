//! Adversarial tests for `threads::run_parallel_ordered` (persistent ordered worker pool).
//!
//! The pool is process-global, so scenarios that can hang, panic, or depend on a fresh
//! pool run in a child process (`#[ignore]`d `child_*` tests re-invoked via `current_exe`).

use gen2_castle_bot::threads::run_parallel_ordered;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

static LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

enum Child {
    Ok,
    Failed(String),
    Hung,
}

fn run_child(name: &str, timeout: Duration) -> Child {
    let exe = std::env::current_exe().unwrap();
    let mut child = Command::new(exe)
        .args([
            name,
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(st) = child.try_wait().unwrap() {
            let out = child.wait_with_output().unwrap();
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return if st.success() && text.contains("1 passed") {
                Child::Ok
            } else {
                Child::Failed(text)
            };
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Child::Hung;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn expect_child_ok(name: &str) {
    match run_child(name, Duration::from_secs(10)) {
        Child::Ok => {}
        Child::Failed(t) => panic!("{name} failed:\n{t}"),
        Child::Hung => panic!("{name} HUNG (deadlock) > 10s"),
    }
}

// ---------------------------------------------------------------- in-process

#[test]
fn edge_sizes_and_thread_counts() {
    let _g = lock();
    for threads in [0usize, 1, 2, 3, 7, 64] {
        for n in [0usize, 1, 2, 3, 5, 17] {
            let items: Vec<usize> = (0..n).collect();
            let out = run_parallel_ordered(threads, items, |x| x * 3 + 1);
            let exp: Vec<usize> = (0..n).map(|x| x * 3 + 1).collect();
            assert_eq!(out, exp, "threads={threads} n={n}");
        }
    }
}

#[test]
fn order_preserved_under_reverse_latency() {
    let _g = lock();
    // Later items finish first; output must still be input order.
    let n = 12u64;
    let items: Vec<u64> = (0..n).collect();
    let out = run_parallel_ordered(6, items, move |x| {
        std::thread::sleep(Duration::from_millis((n - x) * 2));
        x
    });
    assert_eq!(out, (0..n).collect::<Vec<_>>());
}

#[test]
fn each_item_exactly_once_and_results_dropped_once() {
    let _g = lock();
    struct D(Arc<AtomicUsize>, usize);
    impl Drop for D {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let drops = Arc::new(AtomicUsize::new(0));
    let n = 40;
    let items: Vec<usize> = (0..n).collect();
    let (c, d) = (Arc::clone(&calls), Arc::clone(&drops));
    let out = run_parallel_ordered(5, items, move |x| {
        c.fetch_add(1, Ordering::SeqCst);
        D(Arc::clone(&d), x)
    });
    assert_eq!(calls.load(Ordering::SeqCst), n);
    assert_eq!(
        out.iter().map(|d| d.1).collect::<Vec<_>>(),
        (0..n).collect::<Vec<_>>()
    );
    drop(out);
    assert_eq!(drops.load(Ordering::SeqCst), n);
}

#[test]
fn concurrent_callers_get_their_own_results() {
    let _g = lock();
    let hs: Vec<_> = (0..4u64)
        .map(|t| {
            std::thread::spawn(move || {
                for round in 0..20u64 {
                    let items: Vec<u64> = (0..9).collect();
                    let out = run_parallel_ordered(3, items, move |x| x + t * 1000 + round);
                    let exp: Vec<u64> = (0..9).map(|x| x + t * 1000 + round).collect();
                    assert_eq!(out, exp);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
}

#[test]
fn closure_state_released_before_return() {
    // Callers (e.g. Arc::try_unwrap on shared tables after a wave) expect `f` and its
    // captures to be gone once `run_parallel_ordered` returns.
    let _g = lock();
    let mut leaks = 0;
    for _ in 0..500 {
        let token = Arc::new(());
        let t = Arc::clone(&token);
        let _ = run_parallel_ordered(4, (0..4u32).collect(), move |x| {
            let _keep = &t;
            x
        });
        if Arc::strong_count(&token) != 1 {
            leaks += 1;
        }
    }
    assert_eq!(
        leaks, 0,
        "closure captures outlived the call in {leaks}/500 runs"
    );
}

#[test]
fn caller_side_panic_propagates_and_pool_survives() {
    let _g = lock();
    let r = std::panic::catch_unwind(|| {
        run_parallel_ordered(3, vec![0u32, 1, 2, 3], |x| {
            if x == 0 {
                panic!("first item runs on caller");
            }
            x
        })
    });
    assert!(r.is_err());
    let out = run_parallel_ordered(3, (0..6u32).collect(), |x| x * 2);
    assert_eq!(out, vec![0, 2, 4, 6, 8, 10]);
}

// ---------------------------------------------------------------- isolated

#[test]
fn worker_panic_does_not_hang_caller() {
    // Panic in a non-first item (runs on a pool worker). Acceptable: panic propagated to
    // the caller. Not acceptable: a silent permanent hang.
    expect_child_ok("child_worker_panic");
}

#[test]
#[ignore]
fn child_worker_panic() {
    let r = std::panic::catch_unwind(|| {
        run_parallel_ordered(2, vec![0u32, 1], |x| {
            if x == 1 {
                panic!("boom on worker");
            }
            x
        })
    });
    assert!(r.is_err(), "worker panic swallowed");
}

#[test]
fn pool_usable_after_worker_panic() {
    expect_child_ok("child_pool_after_worker_panic");
}

#[test]
#[ignore]
fn child_pool_after_worker_panic() {
    // Reuse the pool after a panic on the only worker.
    std::thread::spawn(|| {
        let _ = std::panic::catch_unwind(|| {
            run_parallel_ordered(2, vec![0u32, 1], |x| {
                if x == 1 {
                    panic!("kill worker");
                }
                x
            })
        });
    });
    std::thread::sleep(Duration::from_millis(200));
    let out = run_parallel_ordered(2, vec![10u32, 20, 30], |x| x + 1);
    assert_eq!(out, vec![11, 21, 31]);
}

#[test]
fn nested_call_does_not_deadlock() {
    expect_child_ok("child_nested");
}

#[test]
#[ignore]
fn child_nested() {
    let out = run_parallel_ordered(2, vec![0u32, 1], |x| {
        run_parallel_ordered(2, vec![x, x + 10], |y| y * 2)
    });
    assert_eq!(out, vec![vec![0, 20], vec![2, 22]]);
}

#[test]
fn shrunk_budget_is_respected() {
    // Elastic barn contract: after the budget shrinks 8 -> 2, a call with threads=2 must
    // not run more than 2 items concurrently.
    expect_child_ok("child_shrink_budget");
}

#[test]
#[ignore]
fn child_shrink_budget() {
    let _ = run_parallel_ordered(8, (0..8u32).collect(), |x| x);
    let live = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let (l, p) = (Arc::clone(&live), Arc::clone(&peak));
    let _ = run_parallel_ordered(2, (0..16u32).collect(), move |x| {
        let now = l.fetch_add(1, Ordering::SeqCst) + 1;
        p.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(15));
        l.fetch_sub(1, Ordering::SeqCst);
        x
    });
    let pk = peak.load(Ordering::SeqCst);
    assert!(pk <= 2, "threads=2 but peak concurrency = {pk}");
}

#[test]
fn independent_callers_do_not_deadlock() {
    // B holds the only worker until A returns. A must be able to finish on its caller.
    expect_child_ok("child_cross_caller_deadlock");
}

#[test]
#[ignore]
fn child_cross_caller_deadlock() {
    use std::sync::atomic::AtomicBool;
    let _ = run_parallel_ordered(2, vec![0u32, 1], |x| x); // pool = 1 worker
    static A_DONE: AtomicBool = AtomicBool::new(false);
    let b = std::thread::spawn(|| {
        run_parallel_ordered(2, vec![0u32, 1], |x| {
            while !A_DONE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            x
        })
    });
    std::thread::sleep(Duration::from_millis(150));
    let out = run_parallel_ordered(2, vec![1u32, 2, 3], |x| x);
    A_DONE.store(true, Ordering::SeqCst);
    assert_eq!(out, vec![1, 2, 3]);
    assert_eq!(b.join().unwrap(), vec![0, 1]);
}

#[test]
fn caller_thread_shares_work() {
    // The caller can take more work after item zero.
    expect_child_ok("child_caller_shares");
}

#[test]
#[ignore]
fn child_caller_shares() {
    let caller = std::thread::current().id();
    let on_caller = Arc::new(AtomicUsize::new(0));
    let oc = Arc::clone(&on_caller);
    let _ = run_parallel_ordered(2, (0..20u32).collect(), move |x| {
        if std::thread::current().id() == caller {
            oc.fetch_add(1, Ordering::SeqCst);
        }
        std::thread::sleep(Duration::from_millis(5));
        x
    });
    let c = on_caller.load(Ordering::SeqCst);
    assert!(
        c > 1,
        "caller executed only {c}/20 items with threads=2 (effective parallelism 1)"
    );
}
