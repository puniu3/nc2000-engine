# Agent & Contributor Guide (`nc2000-engine`)

Canonical invariants, codebase map, and full WASM/Web verification commands live in [`README.md`](README.md).

## 1. Fast Local Workflows

- Use `cargo t` (`.cargo/config.toml` alias for `cargo test --workspace --lib --tests`, skipping 0-test doc-test discovery) or crate-scoped `cargo test -p nc2000-engine` / `conformance` / `nc2000-bot`.
- For WASM Node parity suites (`crates/wasm/tests-node/`) and Web/Playwright gates, follow [`README.md`](README.md#canonical-verification-commands) (which mirrors [`.github/workflows/pages.yml`](.github/workflows/pages.yml)).

## 2. 2-Axis Epoch Discipline

Keep literal epoch values in code only (do not hardcode them in docs):

- Bump `replay::ENGINE_EPOCH` ([`crates/engine/src/replay.rs`](crates/engine/src/replay.rs)) only on breaking mechanics or `NC2-…` replay format changes.
- Bump `compiled_preview::POLICY_EPOCH` / `CASTLE_POLICY_EPOCH` ([`crates/bot/src/compiled_preview.rs`](crates/bot/src/compiled_preview.rs)) when search or policy changes (governs server-side preview cache identity and evaluator builds).

## 3. Playing-Strength & Source Hygiene

- Current search/belief architecture, ceiling benchmarks, measured-null dead ends, and open frontiers: [`docs/BOT-STRENGTH-HANDOFF.md`](docs/BOT-STRENGTH-HANDOFF.md).
- Do NOT consult gitignored local scratch/archive directories (`findings/`, `tmp/`, `.git/sota/`) for current architecture or open bottlenecks; verify claims directly against [`docs/BOT-STRENGTH-HANDOFF.md`](docs/BOT-STRENGTH-HANDOFF.md) and live code under `crates/`.
