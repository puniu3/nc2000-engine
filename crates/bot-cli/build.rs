use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-changed=../../.git/packed-refs");
    if let Ok(head) = std::fs::read_to_string("../../.git/HEAD") {
        if let Some(ref_path) = head.trim().strip_prefix("ref: ") {
            println!("cargo:rerun-if-changed=../../.git/{ref_path}");
        }
    }
    println!("cargo:rerun-if-changed=../../data/live-search.json");
    println!("cargo:rerun-if-changed=../../data/search-profiles.json");
    println!("cargo:rerun-if-changed=../../data/team-pool-v4/team-pool.json");
    println!("cargo:rerun-if-changed=../../data/belief-pool-v3/belief-pool.json");
    println!("cargo:rerun-if-changed=../../data/gen2stadium2.json");
    println!("cargo:rerun-if-changed=../../data/learnsets-gen2.json");
    println!("cargo:rerun-if-changed=../../data/i18n-ja.json");

    let git_sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());

    let rustflags = std::env::var("CARGO_ENCODED_RUSTFLAGS")
        .or_else(|_| std::env::var("RUSTFLAGS"))
        .unwrap_or_default();
    let target_cpu = rustflags
        .split(|c| c == '\x1f' || c == ' ')
        .find_map(|tok| tok.strip_prefix("target-cpu="))
        .unwrap_or("default")
        .to_string();

    println!("cargo:rustc-env=NC2000_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=NC2000_TARGET={target}");
    println!("cargo:rustc-env=NC2000_TARGET_CPU={target_cpu}");
}
