# Agent & Contributor Guide (`nc2000-engine`)

Canonical invariants and codebase overview live in [`README.md`](README.md).

## 1. Fast Local Workflows

- Use `cargo t` (`.cargo/config.toml` alias for `cargo test --workspace --lib --tests`) to test all crates (`nc2000-engine`, `conformance`, `nc2000-bot`, `castle-wire`, `nc2000-bot-cli`).
- Run `cargo test -p castle-wire` for standalone Castle wire codec & real-log E2E tests.
- Run `cargo run --release -p nc2000-bot-cli -- --internal-selftest` for native binary smoke & throughput checks.

## 2. 2-Axis Epoch Discipline

Keep literal epoch values in code only (do not hardcode them in docs):

- Bump `replay::ENGINE_EPOCH` ([`crates/engine/src/replay.rs`](crates/engine/src/replay.rs)) only on breaking mechanics or `NC2-…` replay format changes.
- Bump `compiled_preview::POLICY_EPOCH` / `CASTLE_POLICY_EPOCH` ([`crates/bot/src/compiled_preview.rs`](crates/bot/src/compiled_preview.rs)) when search or policy changes.

## 3. Architectural Boundary Discipline

- **Single observation core**: All Gen 2 / Castle battle tracking and belief rules live in `crates/bot` (`ProtocolAgent`, `ProtocolTracker`, `Observer`, `Belief`). Do NOT duplicate battle mechanics or state machines in `crates/bot-cli/src/castle/`.
- **Playing-strength & source hygiene**: Consult [`docs/BOT-STRENGTH-HANDOFF.md`](docs/BOT-STRENGTH-HANDOFF.md) and live code under `crates/`; do NOT search or consult gitignored local scratch/archive directories (`archive/`, `findings/`, `tmp/`, `.git/sota/`).
