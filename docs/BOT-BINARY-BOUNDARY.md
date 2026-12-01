# NC2000 Bot Binary Boundary & Operator Contract

This document defines the ownership boundary, CLI/NDJSON interface, logging schema, and target build specification between:

- **Upstream (`puniu3/nc2000-engine`)**: owns engine correctness, search/policy/weights/pools, both **Pokémon Showdown (`ps`)** and **Gym Leader's Castle (`castle`)** bot implementations, and building target-tuned native binaries (`nc2000-bot`).
- **Operator / Fork (`hm0615g`)**: owns running `nc2000-bot` on the local host, running the thin Discord bot (`pbs-discord-bot.js`), maintaining local operator assets (`teams-nc2000/`, secrets, local PS server), and collecting/pushing pseudonymized logs.

---

## 1. Deliverable: Single Self-Contained Native Binary (`nc2000-bot`)

All runtime data (`gen2stadium2.json`, `learnsets-gen2.json`, `i18n-ja.json`, `team-pool-v4/team-pool.json`, `belief-pool-v3/belief-pool.json`, `live-search.json`, `search-profiles.json`, and NN weights) is embedded directly into the `nc2000-bot` binary.

Operator update procedure: replace the single `nc2000-bot` executable and restart processes. No `npm install`, no `PS_ROOT`, no WASM rebuild, no `data/` sync, and no working-directory dependency are required.

### Target Host Contract (Debian 12 / Haswell)
- Target triple: `x86_64-unknown-linux-gnu` (max glibc symbol `<= GLIBC_2.36`, dynamic linker `/lib64/ld-linux-x86-64.so.2`)
- CPU tuning: `-C target-cpu=haswell` (`CFLAGS="-O3 -march=haswell -mtune=haswell"`, AVX2/FMA/BMI2, no AVX-512)
- Optimization: `--release`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `mimalloc` enabled
- Dynamic library dependencies (`DT_NEEDED`): `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` only (pure-Rust TLS via `rustls` + `webpki-roots`, no `libssl`/`libcrypto`)

---

## 2. Subcommands & CLI Contract

### `nc2000-bot version`
Prints a single JSON line with `binary_version`, `engine_git_sha`, `policy_epoch`, `castle_policy_epoch`, `target`, `target_cpu`, `binary_sha256`.

### `nc2000-bot self-test [--bench-iters N]`
Offline smoke verification + optional Haswell search throughput check (both PS `gen2stadium2` and Castle `castle-free` rulesets, team parser/packer, validator, pseudonymizer). Emits one compact JSON summary line; exits `0` on pass.

### `nc2000-bot ps [OPTIONS]`
Connects to a Pokémon Showdown server over WebSocket (`/showdown/websocket`) with zero `PS_ROOT` dependency.

| Flag / Env | Default | Notes |
|---|---|---|
| `--server URL` | *(required)* | `ws://` / `wss://` or `host:port` |
| `--name NAME` | *(required)* | Bot account name |
| `--password PW` | *(empty)* | Optional registered password (`--loginserver` defaults to `https://play.pokemonshowdown.com`) |
| `--format ID` | `gen2nintendocup2000noohkostadium2strict` | PS format ID |
| `--team SPEC` | `pool:random` | `pool:random` \| `pool:ID` \| `pool:IDX` \| `FILE.json` |
| `--pool FILE` | embedded v4 catalog | Custom JSON team pool override |
| `--team-dir DIR` | *(none)* | Reload Showdown `.txt` teams from `DIR` before each battle (e.g. `teams-nc2000`); takes priority over `--pool` |
| `--no-validate-pool` | `false` | Skip native validator when scanning `--team-dir` |
| `--challenge USER` | *(none)* | Repeatedly challenge `USER` |
| `--accept WHO` | *(none)* | `any` or comma-separated user IDs |
| `--games N` | `1` | `0` = unlimited |
| `--mode M` | `blind` | `blind` (adaptive default) \| `open` (uses `--opp-team-file` or authenticated dynamic open via `NC2000_DYNAMIC_OPEN_TOKEN` -> `\|/nc2000botauth` + `\|nc2000openteam\|`) |
| `--opp-team-file FILE` | *(none)* | Static opponent sets JSON for `--mode open` |
| `--iters N` | adaptive (`live-search.json`) | Fixed battle iterations (disables adaptive) |
| `--preview-iters N` | `live-search.json` (`unknownPreview`) | Override live team-preview budget |
| `--lobby ROOM` / `--no-lobby` | `lobby` | Join lobby after login |
| `--timer` | `false` | Send `/timer on` in battles |
| `--belief-prior FILE` / `--pick-prior FILE` | *(none)* | Optional opt-in priors |
| `--seed N` | random / `1` | Base RNG seed |
| `--log-dir DIR` | *(none)* | Write pseudonymized full decision + match JSONL logs under `DIR` |
| `--name-salt STR` / `NC2000_LOG_SALT` | `"nc2000-default-salt"` | Fixed salt for stable player tokens (`p_<12hex>`) |

### `nc2000-bot castle [OPTIONS]`
Plays Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) games using native EUC-JP HTTP/1.0, HTML/PDAT/LLOG observation, `ProtocolAgent` (`castle-free` default), continuation recovery, and guarded submission.

| Flag / Env | Default | Notes |
|---|---|---|
| `--room ROOM` | `K` | Room letter `C`..`O`, Castle alias `第1`..`第6`, or full `PS.cgi` URL |
| `--name NAME` | `nc2000bot` | Trainer name in `PS.cgi` |
| `--pass PASS` | `nc2pass` | Entry password (never logged) |
| `--msg MSG` | `よろしくおねがいします` | Host entry comment (never logged) |
| `--mode MODE` | `host` | `host` \| `join` \| `auto` |
| `--tier TIER` | `default` | Boundary flag: `default` \| `mercy` (implementation owned by upstream) |
| `--team SPEC` | determined by `--tier` | `pool:random` \| `pool:ID` \| `pool:IDX` \| `FILE.json` |
| `--team-dir DIR` | *(none)* | Optional Showdown `.txt` team directory override |
| `--iters N` / `--preview-iters N` | adaptive / live preview | Optional budget overrides |
| `--games N` | `1` | Number of games (`0` = unlimited) |
| `--host-timeout-sec S` | `240` | Wait timeout before leaving empty room (`0` = none) |
| `--poll-ms MS` | `2500` | Polling interval while waiting |
| `--tlimit SEC` / `--lturn N` | `0` / `0` | Host room parameters (`0` = unlimited -> `castle-free`) |
| `--no-human-delay` | `false` | Disable minimum human-like pacing delay |
| `--random` | `false` | Uniform legal driver for smoke testing |
| `--events-stdout` | `false` | Emit NDJSON lifecycle events to `stdout` (human logs go to `stderr`) |
| `--log-dir DIR` | *(none)* | Write pseudonymized decision/match/anomaly/sanitized-trace logs under `DIR` |
| `--state-dir DIR` | *(same as `--log-dir` if set)* | Persistent `opponent-db.json` (keyed by pseudonymized `p_<12hex>`) |
| `--name-salt STR` / `NC2000_LOG_SALT` | `"nc2000-default-salt"` | Fixed salt for stable player tokens |

---

## 3. Discord Bot ↔ `nc2000-bot castle` NDJSON Event Contract

Replaces Node-only `stdio: 'ipc'` and fragile stdout regex scraping. When `--events-stdout` is set, `stdout` emits **only** UTF-8 NDJSON lines (1 JSON object per line); diagnostic logs go to `stderr`:

```json
{"event":"entry_status","status":"success","room":"K","room_url":"http://psense.lib.net/PBS/_/K/PS.cgi","tier":"default"}
{"event":"entry_status","status":"failed","reason":"room_occupied","room":"K"}
{"event":"match_start","match_id":"2026-12-01T04-30-00-000Z-K-g1","side":0,"foe_token":"p_a1b2c3d4e5f6","tier":"default","team_id":"..."}
{"event":"match_end","match_id":"2026-12-01T04-30-00-000Z-K-g1","outcome":"WIN","decisions":19,"turns":15,"timed_out":false,"foe_token":"p_a1b2c3d4e5f6","log_file":"decisions/2026-12-01T04-30-00-000Z-K-g1.jsonl"}
```

Discord bot responsibilities become purely:
1. Listen to Discord Gateway v10, filter approved channel, parse `@mention` and `手加減` (`tier = "mercy"` vs `"default"`).
2. Spawn `nc2000-bot castle --room K --tier <tier> --events-stdout ...`.
3. On `event == "entry_status"`: reply greeting + room link (`success`) or unavailable notice (`failed`).
4. On `event == "match_end"`: if `decisions > 0 && !timed_out`, post thank-you message.

---

## 4. Pseudonymized Logging Schema (`--log-dir`)

All logs are pseudonymized **at write time inside `nc2000-bot`** so the operator can directly `git add && git commit && git push` the log directory with no post-processing.

- **Player token**: `p_` + first 12 lowercase hex chars of `SHA-256(salt + ":" + canonical_player_name)`. Consistent across matches and days for the same player; never stores raw player names.
- **Provenance**: every record includes `engine_git_sha`, `policy_epoch`, `binary_sha256`, `mode`, `ruleset`.
- **PS (`<log-dir>/ps/`)**:
  - `decisions/<match_id>.jsonl`: every decision with own 6 sets (nicknames normalized to species), sanitized `request` (side name -> `p_xxxx`, pokemon `ident` nicknames -> species), filtered protocol delta (`|player|` / `|win|` -> `p_xxxx`, nicknames -> species, chat/join/leave stripped), `rootPolicy`, `beliefInfo`, `stateView`, `submitted`, `think_ms`, `iterations`, open-mode `opp_team` (nicknames -> species).
  - `matches.jsonl`: per-game summary (`match_id`, `result`, `turns`, `decisions`, `side`, `foe_token`, `team_label`, `mode`, provenance).
- **Castle (`<log-dir>/castle/`)**:
  - `decisions/<match_id>.jsonl`: every decision with `PositionSpec`, `stateView`, `rootPolicy`, `beliefInfo`, legal Castle form options, chosen action/value, continuation/fallback flag, `think_ms`, `iterations`, and player-name-redacted HTML excerpts when anomalies occur.
  - `matches.jsonl`: per-game summary (`match_id`, `outcome`, `turns`, `decisions`, `side`, `foe_token`, `tier`, `team_id`, `ruleset`, provenance).
  - `anomalies.jsonl`: parser/projection/fallback anomalies for offline improvement.
  - `<state-dir>/opponent-db.json`: persistent rematch DB keyed solely by `p_xxxx` tokens (safe to push).

---

## 5. Operator Quick-Start & Migration Commands (Debian 12 / Haswell)

Recommended layout on the operator host (no `nc2000-engine` git fork merge, no `PS_ROOT`, no WASM build):

```text
/home/hm/nc2000-ops/
  bin/nc2000-bot              # Single binary from upstream (replace & restart to upgrade)
  discord/pbs-discord-bot.js  # Thin Discord adapter (tools/pbs-discord-bot.thin.js)
  teams-nc2000/               # Operator custom .txt teams (for puniu3mazi)
  private/                    # NEVER git push (pbs-bot.config.json, env secrets)
  logs/                       # Dedicated git repository for pseudonymized logs
```

### 1) Post-delivery smoke & throughput verification on host
```bash
/home/hm/nc2000-ops/bin/nc2000-bot version
/home/hm/nc2000-ops/bin/nc2000-bot self-test --bench-iters 4096
```

### 2) Standard 3 production processes (independent terminals or systemd)
```bash
# PS bot 1: puniu3gati (v4 catalog, blind adaptive, zero PS_ROOT)
NC2000_LOG_SALT="<fixed-local-salt>" \
/home/hm/nc2000-ops/bin/nc2000-bot ps \
  --server ws://127.0.0.1:8000/showdown/websocket \
  --name puniu3gati \
  --team pool:random \
  --accept any \
  --games 0 \
  --lobby lobby \
  --log-dir /home/hm/nc2000-ops/logs

# PS bot 2: puniu3mazi (teams-nc2000 .txt pool, blind adaptive, zero PS_ROOT)
NC2000_LOG_SALT="<fixed-local-salt>" \
/home/hm/nc2000-ops/bin/nc2000-bot ps \
  --server ws://127.0.0.1:8000/showdown/websocket \
  --name puniu3mazi \
  --team pool:random \
  --team-dir /home/hm/nc2000-ops/teams-nc2000 \
  --no-validate-pool \
  --accept any \
  --games 0 \
  --lobby lobby \
  --log-dir /home/hm/nc2000-ops/logs

# Castle Discord bot (thin adapter -> spawns nc2000-bot castle --events-stdout)
NC2000_LOG_SALT="<fixed-local-salt>" \
node /home/hm/nc2000-ops/discord/pbs-discord-bot.js \
  --config /home/hm/nc2000-ops/private/pbs-bot.config.json \
  --bot-bin /home/hm/nc2000-ops/bin/nc2000-bot \
  --log-dir /home/hm/nc2000-ops/logs
```

*(Optional dynamic-open PS bot: add `--mode open` and export `NC2000_DYNAMIC_OPEN_TOKEN`.)*

### 3) Periodic pseudonymized log collection & push
```bash
cd /home/hm/nc2000-ops/logs && git add -A && git diff --cached --quiet || (git commit -m "logs: $(date -u +%Y-%m-%dT%H:%M:%SZ)" && git push)
```

