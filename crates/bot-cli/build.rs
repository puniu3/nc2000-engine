use std::process::Command;

fn git_path(rel: &str) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--git-path", rel])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    if let Some(head_path) = git_path("HEAD") {
        println!("cargo:rerun-if-changed={head_path}");
        if let Ok(head) = std::fs::read_to_string(&head_path) {
            if let Some(ref_rel) = head.trim().strip_prefix("ref: ") {
                if let Some(ref_path) = git_path(ref_rel) {
                    println!("cargo:rerun-if-changed={ref_path}");
                }
            }
        }
    }
    if let Some(packed_refs) = git_path("packed-refs") {
        println!("cargo:rerun-if-changed={packed_refs}");
    }
    println!("cargo:rerun-if-changed=../../data/live-search.json");
    println!("cargo:rerun-if-changed=../../data/search-profiles.json");
    println!("cargo:rerun-if-changed=../../data/team-pool-v5/team-pool.json");
    println!("cargo:rerun-if-changed=../../data/belief-pool-v3/belief-pool.json");
    println!("cargo:rerun-if-changed=../../data/observed-meta-v1/observed-meta.json");
    println!("cargo:rerun-if-changed=../../data/gen2stadium2.json");
    println!("cargo:rerun-if-changed=../../data/learnsets-gen2.json");
    println!("cargo:rerun-if-changed=assets/alphared-icon.png");

    let git_sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    let commit_ts = Command::new("git")
        .args(["log", "-1", "--format=%ct"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);

    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());

    let rustflags = std::env::var("CARGO_ENCODED_RUSTFLAGS")
        .or_else(|_| std::env::var("RUSTFLAGS"))
        .unwrap_or_default();
    let target_cpu = rustflags
        .split(['\x1f', ' '])
        .find_map(|tok| tok.strip_prefix("target-cpu="))
        .unwrap_or("default")
        .to_string();

    println!("cargo:rustc-env=NC2000_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=NC2000_COMMIT_TS={commit_ts}");
    println!("cargo:rustc-env=NC2000_TARGET={target}");
    println!("cargo:rustc-env=NC2000_TARGET_CPU={target_cpu}");
}
