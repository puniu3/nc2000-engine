//! Offline smoke verification & optional throughput benchmark.
//!
//! Delegates engine-specific smoke checks to the active Castle brain module so
//! the supervisor and CLI shell remain decoupled from engine internals.

pub fn run(bench_iters: u32) -> Result<(), String> {
    crate::castle::legacy_brain::run_selftest(bench_iters)
}
