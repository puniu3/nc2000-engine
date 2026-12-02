# Compact Replays (`NC2-…`)

`nc2000-engine` provides a self-contained, deterministic compact replay codec in [`crates/engine/src/replay.rs`](../crates/engine/src/replay.rs) (`replay::Recorder` and `replay::Replay`).

## Native API

- **`replay::Recorder`**: Records initial teams, PRNG seed, ruleset, preview level caps, information mode (blind vs open), bot seat, and every committed choice into an `NC2-…` ASCII code. An input submitted by only one side of a simultaneous request is not yet committed and is excluded.
- **`replay::Replay`**: Decodes an `NC2-…` code (including extracting it from surrounding text/HTML) and deterministically replays the battle from the original seed and committed choices, retaining exact HP, PP, hidden status durations, remaining actions in an interrupted turn, and every other battle field.

## Exactness & Compatibility

- Codes carry a format version, `replay::ENGINE_EPOCH`, an engine/dex fingerprint, and a checksum. A different engine epoch or dex is rejected rather than reconstructing an approximate board.
- The binary format stores packed effective teams and legal-choice indices, selecting raw DEFLATE only when it shortens the payload, encoded as URL-safe Base64 without padding.
- For the engine's 1000-turn cap, six-mon rosters, three selections per side, and 24-byte nicknames, a conservative upper bound is **2090 ASCII characters** including the `NC2-` prefix. The decoder bounds payload size and decompression before replay.
- Compatibility and corruption regressions are verified in [`crates/conformance/tests/kifu.rs`](../crates/conformance/tests/kifu.rs) (against the 30-game conformance corpus, 1000-turn Baton Pass games, unfinished simultaneous requests, and [`fixtures/replay/transition-compatible.json`](../fixtures/replay/transition-compatible.json)).
