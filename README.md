# nc2000-engine

Rust battle engine, imperfect-information search bot, and native Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) + Pokémon Showdown bot binary for `[Gen 2] Nintendo Cup 2000 No OHKO Stadium2 Strict` (`gen2stadium2nc2000`) and Castle (`castle-free`).

## Architecture

- **`crates/engine`**: Gen 2 Stadium 2 & Gym Leader's Castle battle engine, `CompactBattle`, team validator/canonicalizer, and compact `NC2-…` replay codec.
- **`crates/conformance`**: Bit-for-bit PS reference conformance harness (`fixtures/corpus-v1/`).
- **`crates/bot`**: Imperfect-information search core (`BlindSearch`, `ProtocolAgent`, `ProtocolTracker`, `Observer`, `Belief`, endgame solvers, `CF-V_net` / `P_net`). Single source of truth for all Gen 2 & Castle observation rules.
- **`crates/bot-cli`** (`nc2000-bot`): Self-contained native binary embedding all runtime data and NN weights.
  - **Castle (`castle/`)**: 4-layer stateless boundary (`http.rs` → `page.rs` → `transpile.rs` → `session.rs` + thin `mod.rs`). Transpiles Castle `LLOG` directly into canonical protocol lines fed incrementally to a single persistent `ProtocolAgent` per match, with authoritative `<select>` + `PDAT` request / `ActionTable` binding and plaintext logs.
  - **PS (`ps.rs`)**: Low-priority WebSocket client sharing `ProtocolAgent`.
- **`tools/`**:
  - [`tools/pbs-discord-bot.thin.js`](tools/pbs-discord-bot.thin.js): Minimal Discord Gateway v10 adapter (`@mention` → spawn `nc2000-bot castle` → reply room link; clean `SIGTERM` shutdown).
  - [`tools/pbs-shadow-replay.py`](tools/pbs-shadow-replay.py): Gate B 711-real-Castle-log reference oracle.
  - [`tools/build-bot-release.sh`](tools/build-bot-release.sh): Debian 12 / Haswell (`x86_64-unknown-linux-gnu.2.36`) release builder.

## Invariants

- **Format & Engine**: Picked team size = 3 of 6; level range 50–55; picked 3-mon level sum <= 155 (`battle::MAX_TOTAL_LEVEL`). Operational Sleep Clause enforced everywhere except `conformance::ps_reference_battle`.
- **Total-destructure drift guards**: `Battle::state_key*` (`crates/engine/src/battle/search.rs`) and `Belief::determinize` (`crates/bot/src/belief.rs`) exhaustively destructure state structs.
- **2-axis compatibility epochs**: `replay::ENGINE_EPOCH` (`crates/engine/src/replay.rs`) and `compiled_preview::POLICY_EPOCH` / `CASTLE_POLICY_EPOCH` (`crates/bot/src/compiled_preview.rs`).
- **Two distinct team-data roles**:
  1. **Catalog / Pool (`data/team-pool-v4/team-pool.json`)**: Curated 10-shell (`15`-team) strong generalist pool for bot draws.
  2. **Opponent prior (`data/belief-pool-v3/belief-pool.json`)**: Weighted candidate set (`527` entries) used by `Belief`, augmented by bundled species supplements (`crates/bot/src/belief_supplement_v1.json`) and off-pool spread synthesis.

## Verification Commands

```bash
# Full Rust workspace tests (engine, conformance, bot, bot-cli)
cargo t

# Minimal Discord adapter tests
node --test tools/pbs-discord-adapter.test.cjs

# Offline native binary smoke & throughput check
cargo run --release -p nc2000-bot-cli -- self-test --bench-iters 256

# Haswell Linux release bundle
tools/build-bot-release.sh
```

## Specs & Design Docs

- Bot playing-strength architecture & measured-null ledger: [`docs/BOT-STRENGTH-HANDOFF.md`](docs/BOT-STRENGTH-HANDOFF.md)
- Native binary & Discord contract: [`docs/BOT-BINARY-BOUNDARY.md`](docs/BOT-BINARY-BOUNDARY.md)
- Castle ruleset design (`L_TURN = 0` / `castle-free`): [`docs/castle-bot-design.md`](docs/castle-bot-design.md)
- Team catalog & prior roles: [`docs/TEAM-POOL-REBUILD-PLAN.md`](docs/TEAM-POOL-REBUILD-PLAN.md)
- Opt-in ladder priors: [`docs/community-belief-prior-design.md`](docs/community-belief-prior-design.md)
- Compact replay (`NC2-…`): [`docs/replay.md`](docs/replay.md)
