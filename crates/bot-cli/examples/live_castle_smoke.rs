//! Live pre-release Castle E2E smoke runner (2 local `castle::run` bots vs each other on a real PBS room).
//!
//! Usage:
//!   cargo run -p nc2000-bot-cli --example live_castle_smoke -- [--room N] [--iters 128] [--preview-iters 256] [--log-dir /tmp/castle-live-smoke]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use castle_wire::{decode_llog, decode_preview, LlogOptions, Vocab};
use nc2000_bot_cli::castle::{run_with_hooks, CastleArgs};
use serde_json::{json, Value};

fn count_jsonl(path: &Path) -> Vec<Value> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

fn inspect_side(side_dir: &Path) -> Value {
    let castle_dir = side_dir.join("castle");
    let matches = count_jsonl(&castle_dir.join("matches.jsonl"));
    let anomalies = count_jsonl(&castle_dir.join("anomalies.jsonl"));

    let mut decisions_total = 0usize;
    let mut fallbacks: Vec<Value> = Vec::new();
    let mut decision_unrecognized = 0usize;
    let dec_dir = castle_dir.join("decisions");
    if let Ok(rd) = fs::read_dir(&dec_dir) {
        for entry in rd.flatten() {
            for row in count_jsonl(&entry.path()) {
                decisions_total += 1;
                if !row["fallback"].is_null() {
                    fallbacks.push(json!({
                        "phase": row["phase"],
                        "fallback": row["fallback"],
                        "submitted": row["submitted"],
                    }));
                }
                if let Some(arr) = row["unrecognized_llog_lines"].as_array() {
                    decision_unrecognized += arr.len();
                }
            }
        }
    }

    let mut llog_files = 0usize;
    let mut llog_unrecognized: Vec<String> = Vec::new();
    let mut llog_parse_errs: Vec<String> = Vec::new();
    let llog_dir = castle_dir.join("llog");
    if let Ok(rd) = fs::read_dir(&llog_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("html") {
                continue;
            }
            llog_files += 1;
            match fs::read_to_string(&p) {
                Ok(html) => match decode_preview(&html, Vocab::shared()) {
                    Ok(prev) => match decode_llog(
                        &html,
                        Some(&prev),
                        &LlogOptions::default(),
                        Vocab::shared(),
                    ) {
                        Ok(tr) => llog_unrecognized.extend(tr.unknown_lines),
                        Err(e) => llog_parse_errs.push(format!("transpile: {e}")),
                    },
                    Err(e) => llog_parse_errs.push(format!("preview: {e}")),
                },
                Err(e) => llog_parse_errs.push(format!("read: {e}")),
            }
        }
    }

    let anomaly_kinds: Vec<String> = anomalies
        .iter()
        .map(|a| {
            format!(
                "{}:{}",
                a["kind"].as_str().unwrap_or("?"),
                a["detail"].as_str().unwrap_or("")
            )
        })
        .collect();

    let outcomes: Vec<String> = matches
        .iter()
        .map(|m| m["outcome"].as_str().unwrap_or("?").to_string())
        .collect();

    json!({
        "matches": matches.len(),
        "outcomes": outcomes,
        "decisions": decisions_total,
        "fallbacks": fallbacks.len(),
        "fallback_samples": fallbacks.into_iter().take(5).collect::<Vec<_>>(),
        "anomalies": anomalies.len(),
        "anomaly_samples": anomaly_kinds.into_iter().take(10).collect::<Vec<_>>(),
        "decision_unrecognized": decision_unrecognized,
        "llog_files": llog_files,
        "llog_unrecognized": llog_unrecognized.len(),
        "llog_unrecognized_samples": llog_unrecognized.into_iter().take(10).collect::<Vec<_>>(),
        "llog_parse_errs": llog_parse_errs,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut room = "N".to_string();
    let mut iters: u32 = 128;
    let mut preview_iters: u32 = 256;
    let mut log_root = PathBuf::from("/tmp/castle-live-smoke");
    let mut timeout_sec: u64 = 180;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--room" if i + 1 < args.len() => {
                room = args[i + 1].clone();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().expect("valid --iters");
                i += 2;
            }
            "--preview-iters" if i + 1 < args.len() => {
                preview_iters = args[i + 1].parse().expect("valid --preview-iters");
                i += 2;
            }
            "--log-dir" if i + 1 < args.len() => {
                log_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--timeout" if i + 1 < args.len() => {
                timeout_sec = args[i + 1].parse().expect("valid --timeout");
                i += 2;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let _ = fs::remove_dir_all(&log_root);
    let p1_dir = log_root.join("p1");
    let p2_dir = log_root.join("p2");
    fs::create_dir_all(&p1_dir).unwrap();
    fs::create_dir_all(&p2_dir).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let t0 = Instant::now();

    let stop_watchdog = Arc::clone(&stop);
    let entered_watchdog = Arc::clone(&entered);
    let watchdog = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(timeout_sec);
        while Instant::now() < deadline && !stop_watchdog.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(250));
        }
        if !stop_watchdog.swap(true, Ordering::Relaxed) {
            let (lock, cvar) = &*entered_watchdog;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
    });

    let p1_args = CastleArgs {
        room: room.clone(),
        name: "nc2smoke1".to_string(),
        pass: "smk1pass".to_string(),
        msg: "smoke test".to_string(),
        mode: "host".to_string(),
        team: "pool:0".to_string(),
        iters: Some(iters),
        preview_iters: Some(preview_iters),
        seed: Some(101),
        poll_ms: 500,
        host_timeout_sec: 90,
        games: 1,
        no_human_delay: true,
        log_dir: Some(p1_dir.to_string_lossy().into_owned()),
        quiet: true,
        ..CastleArgs::default()
    };

    let p2_args = CastleArgs {
        room: room.clone(),
        name: "nc2smoke2".to_string(),
        pass: "smk2pass".to_string(),
        msg: "smoke test".to_string(),
        mode: "join".to_string(),
        team: "pool:1".to_string(),
        iters: Some(iters),
        preview_iters: Some(preview_iters),
        seed: Some(202),
        poll_ms: 500,
        host_timeout_sec: 90,
        games: 1,
        no_human_delay: true,
        log_dir: Some(p2_dir.to_string_lossy().into_owned()),
        quiet: true,
        ..CastleArgs::default()
    };

    let stop_p1 = Arc::clone(&stop);
    let entered_p1 = Arc::clone(&entered);
    let h1 = thread::spawn(move || {
        let res = run_with_hooks(
            p1_args,
            || stop_p1.load(Ordering::Relaxed),
            |_, _, _| {
                let (lock, cvar) = &*entered_p1;
                *lock.lock().unwrap() = true;
                cvar.notify_all();
            },
        );
        let (lock, cvar) = &*entered_p1;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
        res
    });

    // Wait until P1 has entered the room (or timeout/exit) before launching P2
    {
        let (lock, cvar) = &*entered;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cvar.wait(ready).unwrap();
        }
    }

    let stop_p2 = Arc::clone(&stop);
    let h2 = thread::spawn(move || {
        if stop_p2.load(Ordering::Relaxed) {
            return Err("aborted before P2 launch".to_string());
        }
        run_with_hooks(p2_args, || stop_p2.load(Ordering::Relaxed), |_, _, _| {})
    });

    let r1 = h1.join().unwrap_or_else(|_| Err("p1 thread panicked".to_string()));
    let r2 = h2.join().unwrap_or_else(|_| Err("p2 thread panicked".to_string()));
    stop.store(true, Ordering::Relaxed);
    let _ = watchdog.join();

    let s1 = inspect_side(&p1_dir);
    let s2 = inspect_side(&p2_dir);

    let o1 = s1["outcomes"][0].as_str().unwrap_or("");
    let o2 = s2["outcomes"][0].as_str().unwrap_or("");
    let outcomes_consistent =
        matches!((o1, o2), ("WIN", "LOSE") | ("LOSE", "WIN") | ("DRAW", "DRAW"));

    let ok = r1.is_ok()
        && r2.is_ok()
        && outcomes_consistent
        && s1["matches"].as_u64() == Some(1)
        && s2["matches"].as_u64() == Some(1)
        && s1["anomalies"].as_u64() == Some(0)
        && s2["anomalies"].as_u64() == Some(0)
        && s1["fallbacks"].as_u64() == Some(0)
        && s2["fallbacks"].as_u64() == Some(0)
        && s1["decision_unrecognized"].as_u64() == Some(0)
        && s2["decision_unrecognized"].as_u64() == Some(0)
        && s1["llog_unrecognized"].as_u64() == Some(0)
        && s2["llog_unrecognized"].as_u64() == Some(0);

    let summary = json!({
        "ok": ok,
        "room": room,
        "elapsed_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "log_dir": log_root.display().to_string(),
        "p1_err": r1.err(),
        "p2_err": r2.err(),
        "outcomes_consistent": outcomes_consistent,
        "p1": s1,
        "p2": s2,
    });
    println!("{summary}");
    if !ok {
        std::process::exit(1);
    }
}
