# NC2000 Bot Binary Boundary & Operator Contract

This document defines the CLI/NDJSON interface, plaintext logging layout, and target build specification for `nc2000-bot` and the minimal Discord adapter (`tools/pbs-discord-bot.thin.js`).

---

## 1. Single Self-Contained Native Binary (`nc2000-bot`)

All runtime data (`gen2stadium2.json`, `learnsets-gen2.json`, `i18n-ja.json`, `team-pool-v4/team-pool.json`, `belief-pool-v3/belief-pool.json`, `live-search.json`, `search-profiles.json`, and NN weights) is embedded directly into the `nc2000-bot` binary.

### Target Host Contract (Debian 12 / Haswell)
- Target triple: `x86_64-unknown-linux-gnu` (max glibc symbol `<= GLIBC_2.36`, dynamic linker `/lib64/ld-linux-x86-64.so.2`)
- CPU tuning: `-C target-cpu=haswell` (`CFLAGS="-O3 -march=haswell -mtune=haswell"`, AVX2/FMA/BMI2, no AVX-512)
- Optimization: `--release`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`
- Dynamic library dependencies (`DT_NEEDED`): `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` only (pure-Rust TLS via `rustls` + `webpki-roots`).

---

## 2. Subcommands & CLI Contract

### `nc2000-bot version`
Prints one JSON line with `binary_version`, `engine_git_sha`, `policy_epoch`, `castle_policy_epoch`, `target`, `target_cpu`, `binary_sha256`.

### `nc2000-bot self-test [--bench-iters N]`
Offline smoke verification (team codec/canonicalizer, `PD0` encoding, Castle `LLOG` transpiler, `castle-free` `ProtocolAgent` preview search & throughput). Emits one compact JSON summary line; exits `0` on pass.

### `nc2000-bot castle [OPTIONS]`
Plays Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) games using strict EUC-JP HTTP/1.0, stateless HTML/PDAT parsing, stateless `LLOG` → canonical protocol transpilation into a single persistent `ProtocolAgent` (`castle-free` default), authoritative `<select>` + `PDAT` request/`ActionTable` binding, and plaintext logging.

| Flag | Default | Notes |
|---|---|---|
| `--room ROOM` | `K` | Room letter `C`..`O`, Castle alias `第1`..`第6`, or full `PS.cgi` URL |
| `--name NAME` | `nc2000bot` | Trainer name in `PS.cgi` |
| `--pass PASS` | `nc2pass` | Entry password (never logged) |
| `--msg MSG` | `よろしくおねがいします` | Host entry comment |
| `--mode MODE` | `host` | `host` \| `join` \| `auto` |
| `--team SPEC` | `pool:random` | `pool:random` \| `pool:ID` \| `pool:IDX` \| `FILE.json` \| `FILE.txt` |
| `--pool FILE` | embedded v4 catalog | Custom JSON team pool override |
| `--team-dir DIR` | *(none)* | Optional Showdown `.txt` team directory override |
| `--iters N` / `--preview-iters N` | adaptive / live preview | Optional budget overrides |
| `--games N` | `1` | Number of games (`0` = unlimited) |
| `--host-timeout-sec S` | `240` | Wait timeout before leaving empty room (`0` = none) |
| `--poll-ms MS` | `2500` | Polling interval while waiting |
| `--tlimit SEC` / `--lturn N` | `0` / `0` | Host room parameters (`0` = unlimited -> `castle-free`) |
| `--no-human-delay` | `false` | Disable minimum human-like pacing delay |
| `--random` | `false` | Uniform legal driver for smoke testing |
| `--events-stdout` | `false` | Emit NDJSON lifecycle events to `stdout` (diagnostic logs go to `stderr`) |
| `--log-dir DIR` | *(none)* | Write plaintext decision/match/anomaly/raw-HTML logs under `DIR/castle/` |
| `--belief-prior FILE` / `--pick-prior FILE` | *(none)* | Optional opt-in priors |

### `nc2000-bot ps [OPTIONS]`
Low-priority Pokémon Showdown WebSocket client (`--server`, `--name`, `--team`, `--team-dir`, `--challenge`, `--accept`, `--games`, `--mode`, `--log-dir`, etc.).

---

## 3. Minimal Discord Bot ↔ `nc2000-bot castle` NDJSON Contract

When `--events-stdout` is set, `stdout` emits UTF-8 NDJSON lines (`entry_status`, `match_start`, `match_end`):

```json
{"event":"entry_status","status":"success","room":"K","room_url":"http://psense.lib.net/PBS/_/K/PS.cgi"}
{"event":"entry_status","status":"failed","reason":"room_occupied","room":"K","room_url":"http://psense.lib.net/PBS/_/K/PS.cgi"}
{"event":"match_start","match_id":"...","side":0,"foe":"...","team_id":"..."}
{"event":"match_end","match_id":"...","outcome":"WIN","decisions":19,"turns":15,"timed_out":false,"foe":"...","log_file":"decisions/....jsonl"}
```

`tools/pbs-discord-bot.thin.js` has a single job:
1. Listen to Discord Gateway v10 on `approvedChannelId`.
2. On `@mention`, spawn `nc2000-bot castle --room <room> --mode host --games 1 --events-stdout ...`.
3. On `entry_status`: reply room link (`success`) or unavailable notice (`failed`).
4. On `SIGINT` / `SIGTERM`: cleanly terminate any active child process.

---

## 4. Plaintext Logging (`--log-dir`)

Logs are written directly in plaintext (no pseudonymization, no salt) for full post-mortem reproducibility:

- `<log-dir>/castle/decisions/<match_id>.jsonl`: every decision with `protocol_delta`, `request`, `legal_options`, `root_policy`, `belief_info`, `submitted`, `resolution`, `iterations`, `think_ms`, `fallback`, `unrecognized_llog_lines`.
- `<log-dir>/castle/matches.jsonl`: per-game summary (`outcome`, `turns`, `decisions`, `foe`, `own_team`, `seed`, `llog_file`, `ruleset`, `provenance`).
- `<log-dir>/castle/llog/<match_id>.html`: final raw `LLOG` HTML snapshot.
- `<log-dir>/castle/anomalies.jsonl` + `<log-dir>/castle/html/*.html`: raw HTML/LLOG dumps whenever a fallback, server error, or unrecognized LLOG line occurs.
