# nc2000-engine

Rust battle engine, imperfect-information search bot, and native Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) + Discord bot binary for `[Gen 2] Nintendo Cup 2000 No OHKO Stadium2 Strict` (`gen2stadium2nc2000`) and Castle (`castle-free`).

## Architecture

- **`crates/engine`**: Gen 2 Stadium 2 & Gym Leader's Castle battle engine, `CompactBattle`, team validator/canonicalizer, and compact `NC2-…` replay codec.
- **`crates/conformance`**: Bit-for-bit PS reference conformance harness (`fixtures/corpus-v1/`).
- **`crates/bot`**: Imperfect-information search core (`BlindSearch`, `ProtocolAgent`, `ProtocolTracker`, `Observer`, `Belief`, endgame solvers, `CF-V_net` / `R5_pure`). Single source of truth for all Gen 2 & Castle observation rules.
- **`crates/castle-wire`** (`castle-wire`): Standalone, engine-free clean-room wire codec & parser for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`). Implements pure `Wire/HTML -> State` (`decode_http`, `decode_page`, `decode_pdat`, `decode_llog`, `sync_llog`) and `(State, ActionCommit) -> HttpOp` (`commit_action`, `encode_pd0_cookie`) functions plus a standalone `castle-wire` CLI for offline E2E log/capture verification ([`docs/castle-wire-spec.md`](docs/castle-wire-spec.md)).
- **`crates/bot-cli`** (`nc2000-bot`): Self-contained, 100% static consumer appliance binary embedding all runtime data, NN weights, native Discord Gateway v10 + Castle runner, watchdog supervisor, log retention, and no-brick auto-updater.
  - **Castle (`castle/`)**: Razor-thin adapter (`transport.rs` → `bridge.rs` → `session.rs` + `mod.rs`) built directly on `castle-wire` and an injectable `CastleTransport` trait. Feeds `castle-wire` protocol deltas incrementally to a single persistent `ProtocolAgent` per match, with authoritative `<select>` + `PDAT` request / `ActionTable` binding and plaintext logs.
  - **Discord (`discord.rs`)**: Native Rust `tungstenite`/`ureq` Gateway v10 client driving in-process Castle matches, orchestrated by `supervisor.rs` + `updater.rs` + forgiving `config.rs` (`./nc2000-bot` with zero operator subcommands).
- **`crates/refuge-wasm`** (`refuge/`): Static-hosted WebAssembly (`wasm32-unknown-unknown` + `simd128`) Gym Leader's Castle Refuge runtime (AlphaRed) wrapping `nc2000-engine` (`castle-free`) and `nc2000-bot` (`BlindAgent`) inside a Web Worker with 0-ULP background pondering and Bayesian rematch belief.
- **`tools/`**:
  - [`tools/pbs-shadow-replay.py`](tools/pbs-shadow-replay.py): Gate B 711-real-Castle-log reference oracle.
  - [`tools/build-bot-release.sh`](tools/build-bot-release.sh): Portable 100% static `x86_64-unknown-linux-musl` release builder (also automated via [`.github/workflows/release.yml`](.github/workflows/release.yml)).

## Invariants

- **Format & Engine**: Picked team size = 3 of 6; level range 50–55; picked 3-mon level sum <= 155 (`battle::MAX_TOTAL_LEVEL`). Operational Sleep Clause enforced everywhere except `conformance::ps_reference_battle`.
- **Total-destructure drift guards**: `Battle::state_key*` (`crates/engine/src/battle/search.rs`) and `Belief::determinize` (`crates/bot/src/belief.rs`) exhaustively destructure state structs.
- **2-axis compatibility epochs**: `replay::ENGINE_EPOCH` (`crates/engine/src/replay.rs`) and `compiled_preview::POLICY_EPOCH` / `CASTLE_POLICY_EPOCH` (`crates/bot/src/compiled_preview.rs`).
- **Two distinct team-data roles**:
  1. **Catalog / Pool (`data/team-pool-v5/team-pool.json`)**: Curated 10-shell (`13`-team) anti-cycling strong generalist pool for bot draws (superseding `data/team-pool-v4/`).
  2. **Opponent prior (`data/belief-pool-v3/belief-pool.json`)**: Weighted candidate set (`529` entries) used by `Belief`, augmented by bundled species supplements (`crates/bot/src/belief_supplement_v1.json`) and off-pool spread synthesis.

## Verification Commands

```bash
# Full Rust workspace tests (engine, conformance, bot, castle-wire, bot-cli; includes 737-log Castle corpus, Gate B oracle parity, and live-captured PS.cgi HTML fixtures)
cargo t

# Standalone Castle wire codec & real-log E2E suite
cargo test -p castle-wire

# Offline corpus-mutating & property fuzzer for `castle-wire` (seeded from 737 logs + captures + probes)
cargo run --release -p castle-wire --example fuzz_wire -- --iters 50000 --threads 4

# Engine-backed Digital Twin & Chaos fuzzer (full `run_with_transport` + `RunnerFsm` + `bridge` + ground-truth engine oracle)
cargo run --release -p nc2000-bot-cli --example castle_twin_fuzz -- --games 100 --threads 4 --chaos

# Scenario-driven Castle fuzzer with recording transport & 4-way oracle (`--dry-run` offline default; pass `--live --room N` to run live)
cargo run --release -p nc2000-bot-cli --example live_castle_fuzz -- --dry-run

# Castle automated bug-hunting CLI (coverage matrix, anomaly/repro harvesting, deterministic replay, isolated worktree autofix)
python3 tools/castle-auto-hardener.py coverage-matrix --out-json /tmp/castle-coverage-matrix.json

# Offline native binary smoke & throughput check
cargo run --release -p nc2000-bot-cli -- --internal-selftest 256

# Pre-release live Castle bot-vs-bot E2E smoke on a real PBS room (e.g., Room N)
cargo run -p nc2000-bot-cli --example live_castle_smoke -- --room N

# Universal static Linux x86_64 release binary (`x86_64-unknown-linux-musl`)
tools/build-bot-release.sh
```

## Specs & Design Docs

- Bot playing-strength architecture & measured-null ledger: [`docs/BOT-STRENGTH-HANDOFF.md`](docs/BOT-STRENGTH-HANDOFF.md)
- Native binary & Discord contract: [`docs/BOT-BINARY-BOUNDARY.md`](docs/BOT-BINARY-BOUNDARY.md)
- Castle wire codec specification (`PS.cgi` / `PDINPUT.cgi` / `LLOG`): [`docs/castle-wire-spec.md`](docs/castle-wire-spec.md)
- Castle ruleset design (`L_TURN = 0` / `castle-free`): [`docs/castle-bot-design.md`](docs/castle-bot-design.md)
- Opt-in ladder priors: [`docs/community-belief-prior-design.md`](docs/community-belief-prior-design.md)
- Compact replay (`NC2-…`): [`docs/replay.md`](docs/replay.md)
