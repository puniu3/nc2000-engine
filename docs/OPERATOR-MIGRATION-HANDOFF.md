# Operator Host Migration & Operations Handoff (`policy-v7` / `nc2000-bot`)

> **Audience**: Autonomous AI agent (or human operator) running on the operator host (Debian 12 / bookworm, Intel Haswell `x86_64`, `/home/hm/nc2000-ops/`).
> **Purpose**: Migrate cleanly from the legacy Node/WASM `nc2000-engine` fork (`hm0615g/review-local-changes`) to the single self-contained native **`nc2000-bot`** binary + thin Discord adapter (**`policy-v7` / `castle-policy-v7`**).

---

## 1. Ownership Boundary (Read First)

- **Upstream (`puniu3/nc2000-engine`)** owns engine mechanics, search/policy/weights/pools, and building the self-contained native `nc2000-bot` binary (both `ps` and `castle` subcommands).
- **Operator host** owns:
  - Running `nc2000-bot` (`ps` + `castle`) and the thin Discord adapter (`pbs-discord-bot.js`).
  - Local private config & secrets (`private/pbs-bot.config.json`, `NC2000_LOG_SALT`, `DISCORD_TOKEN`, `NC2000_DYNAMIC_OPEN_TOKEN`).
  - Operator custom `.txt` teams (`teams-nc2000/`) and local Pokémon Showdown server.
  - Dedicated pseudonymized `logs/` git repository.
- **Do NOT** `git merge` `nc2000-engine`, rebuild Rust/WASM on the operator host, or depend on `PS_ROOT` / `npm install` in `nc2000-engine`. Future upgrades are strictly replacing the single `nc2000-bot` executable and restarting services.

---

## 2. What Is Included in This `policy-v7` Release

1. **`policy-v7` / `castle-policy-v7` — Uncapped Bayesian Root Double-Oracle (`1×1 .. 6×6`)**:
   - Eliminates habit-reading exploitability (`Exact-Distribution BR` `-9.77 pp` / `-72.9 Elo`, `p = 0.0128`; early `<=12T` `72.5% -> 60.0%`, late `>=25T` `66.0% -> 52.4%`).
   - Simultaneously strengthens normal head-to-head play vs `policy-v6` (`+31.3 Elo` across 512 CRN games, `p = 0.0237`, `1.02×` mean latency, `99.25%` natural convergence before `243k`).
2. **`policy-v6` — Off-Pool Turn-0 Multi-World Preview & `>= 4/6` Soft Shell Repair**:
   - Recovers `+24.2 Elo` against unseen/off-pool human teams with zero external priors (`0-ULP` identical in-pool).
3. **All Fork-Audit Castle & PS Bugs Fixed Natively in `nc2000-bot`**:
   - Removed broken Turn-1 `OPPONENT_ADAPTED_*` override and broken HP-DV IV patch; native Rust `Belief` handles off-pool fallback cleanly.
   - Preserved `|upkeep` lines (restores deductive item exclusions and volatile timers; fixes phantom EOT forced-switch phases).
   - Fixed cumulative LLOG blockers (`Endure`, `Perish 0`, T1 `Berserk Gene`, `Safeguard`, `PUBLIC_MAXIMUM_HP_NOT_OBSERVED`, non-Encore `Value="A"`) and Turn-1 `initialPp` latch.
   - Fixed deterministic `SEED = 1` PS startup and per-turn constant Castle RNG seed tells (now OS-entropy seeded unless `--seed` is explicitly passed).
   - Fixed byte-exact HTML SHA-256 stale blocker and P2 `L_TURN` parsing.
4. **Tier Policy (`--tier default|mercy`)**:
   - Boundary flag `--tier default|mercy` is unchanged.
   - Both tiers use the unified adaptive `policy-v7` search spine; `--tier mercy` simply weakens the own-team pool (uniform draw from embedded 527-team `belief-pool-v3` instead of weighted `team-pool-v4`), keeping zero extra search complexity.

---

## 3. Distribution Bundle & Checksum Verification

Release tag: `bot-policy-v7` on `https://github.com/puniu3/nc2000-engine/releases/tag/bot-policy-v7`

Bundle contents (`nc2000-bot-linux-x86_64-haswell.tar.gz`):
- `nc2000-bot` — Debian 12 / Haswell `x86_64` ELF64 binary (`GLIBC <= 2.36`, `DT_NEEDED: libc.so.6, libm.so.6`, all data + NN weights embedded)
- `manifest.json` — SHA-256, `engine_git_sha`, ELF/GLIBC verification metadata
- `pbs-discord-bot.js` — Thin Discord Gateway adapter (speaks `--events-stdout` NDJSON; zero `nc2000-engine` dependency)
- `OPERATOR-MIGRATION-HANDOFF.md` — This runbook
- `BOT-BINARY-BOUNDARY.md` — Full CLI flags, NDJSON schema, and pseudonymized log schema
- `SHA256SUMS` — Integrity checksums for all bundle files

### Step 1: Download (or unpack) and verify integrity
```bash
mkdir -p /tmp/nc2000-release && cd /tmp/nc2000-release
curl -fLO "https://github.com/puniu3/nc2000-engine/releases/download/bot-policy-v7/nc2000-bot-linux-x86_64-haswell.tar.gz"
tar -xzf nc2000-bot-linux-x86_64-haswell.tar.gz
cd nc2000-bot-linux-x86_64-haswell
sha256sum -c SHA256SUMS
```
*(If the tarball was copied directly via SCP/USB instead of GitHub Release, skip `curl` and run `tar -xzf` + `sha256sum -c SHA256SUMS`.)*

---

## 4. Target Directory Layout & Installation

Recommended clean layout (keep existing `teams-nc2000/`, `private/`, and `logs/` untouched):
```text
/home/hm/nc2000-ops/
  bin/nc2000-bot              # Single binary from bundle (keep previous backup as nc2000-bot.prev)
  discord/pbs-discord-bot.js  # Thin Discord adapter from bundle (+ node_modules/ws)
  teams-nc2000/               # Existing operator custom .txt teams (for puniu3mazi)
  private/                    # NEVER git push (pbs-bot.config.json, env file with secrets & salt)
  logs/                       # Dedicated git repo for pseudonymized logs (safe to push)
```

### Step 2: Install binary + thin Discord adapter & run offline self-test
```bash
mkdir -p /home/hm/nc2000-ops/{bin,discord,private,logs}
[ -f /home/hm/nc2000-ops/bin/nc2000-bot ] && cp /home/hm/nc2000-ops/bin/nc2000-bot /home/hm/nc2000-ops/bin/nc2000-bot.prev
install -m 0755 /tmp/nc2000-release/nc2000-bot-linux-x86_64-haswell/nc2000-bot /home/hm/nc2000-ops/bin/nc2000-bot
install -m 0755 /tmp/nc2000-release/nc2000-bot-linux-x86_64-haswell/pbs-discord-bot.js /home/hm/nc2000-ops/discord/pbs-discord-bot.js

# Verify version, epochs, and Haswell native search throughput
/home/hm/nc2000-ops/bin/nc2000-bot version
/home/hm/nc2000-ops/bin/nc2000-bot self-test --bench-iters 4096
```

**Required assertions before proceeding**:
- `version` JSON reports `"policy_epoch": "policy-v7"`, `"castle_policy_epoch": "castle-policy-v7"`, and `"engine_git_sha"` matching `manifest.json`.
- `self-test` exits `0` and prints `"ok": true`.

---

## 5. Discord Adapter Migration (`pbs-discord-bot.js`)

The legacy `pbs-discord-bot.js` spawned `node pbs-client.js` with Node IPC (`stdio: [..., 'ipc']`). The new thin adapter spawns `nc2000-bot castle --events-stdout` and reads NDJSON (`entry_status`, `match_end`).

### Step 3: Ensure `ws` dependency and config compatibility
```bash
cd /home/hm/nc2000-ops/discord
[ -f package.json ] || npm init -y >/dev/null
[ -d node_modules/ws ] || npm install ws
```

Config notes for `/home/hm/nc2000-ops/private/pbs-bot.config.json`:
- `approvedChannelId`: channel ID for `#2000-一撃なし` (default `989231786288611388`; legacy `channelIds` is intentionally ignored so stale channel lists cannot divert or silence the bot).
- `botBin`: `/home/hm/nc2000-ops/bin/nc2000-bot` (or pass `--bot-bin`).
- `logDir`: `/home/hm/nc2000-ops/logs` (or pass `--log-dir`).
- `nameSalt`: fixed local random string (or pass via `NC2000_LOG_SALT` env var) so pseudonymized player tokens (`p_<12hex>`) stay stable across days and restarts.
- Legacy `iters`, `previewIters`, `team`, `traceDir`, `anomalyLogPath` fields are ignored cleanly (search/log policy is now owned by `nc2000-bot`).

Dry-run check (does not connect to Castle PBS):
```bash
node /home/hm/nc2000-ops/discord/pbs-discord-bot.js \
  --config /home/hm/nc2000-ops/private/pbs-bot.config.json \
  --bot-bin /home/hm/nc2000-ops/bin/nc2000-bot \
  --log-dir /home/hm/nc2000-ops/logs \
  --dry-run-pbs
```
Confirm `READY as ...` appears cleanly with no errors, then stop (`Ctrl-C`).

---

## 6. Production Service Launch (3 Processes)

**Important**: Do **NOT** pass `--iters` in normal operation — omitting `--iters` enables adaptive **`policy-v7`** uncapped Root Double-Oracle (`243,000` cap) + live `720,000` Team Preview. Do **NOT** pass `--seed 1` — omitting `--seed` uses OS entropy so team draws and mixed strategies are non-deterministic across restarts.

```bash
# Shared env (store in /home/hm/nc2000-ops/private/env, chmod 600, NEVER commit)
export NC2000_LOG_SALT="<fixed-local-secret-salt>"

# 1) PS Bot: puniu3gati (embedded v4 catalog, policy-v7 blind adaptive, zero PS_ROOT)
/home/hm/nc2000-ops/bin/nc2000-bot ps \
  --server ws://127.0.0.1:8000/showdown/websocket \
  --name puniu3gati \
  --team pool:random \
  --accept any \
  --games 0 \
  --lobby lobby \
  --log-dir /home/hm/nc2000-ops/logs

# 2) PS Bot: puniu3mazi (operator teams-nc2000 .txt pool, policy-v7 blind adaptive)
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

# 3) Castle Discord Bot (thin adapter -> spawns nc2000-bot castle --events-stdout)
node /home/hm/nc2000-ops/discord/pbs-discord-bot.js \
  --config /home/hm/nc2000-ops/private/pbs-bot.config.json \
  --bot-bin /home/hm/nc2000-ops/bin/nc2000-bot \
  --log-dir /home/hm/nc2000-ops/logs
```
*(If a dynamic-open PS bot is also run, add `--mode open` and set `NC2000_DYNAMIC_OPEN_TOKEN`.)*

---

## 7. Pseudonymized Log Collection & Rollback

- All logs written under `/home/hm/nc2000-ops/logs/{ps,castle}/` are pseudonymized at write time (`p_<12hex>` tokens, nicknames stripped, credentials never logged) and carry `engine_git_sha`, `policy_epoch`, and `binary_sha256` provenance.
- Safe periodic log push:
  ```bash
  cd /home/hm/nc2000-ops/logs && git add -A && git diff --cached --quiet || (git commit -m "logs: $(date -u +%Y-%m-%dT%H:%M:%SZ)" && git push)
  ```
- Instant rollback (if ever needed):
  ```bash
  cp /home/hm/nc2000-ops/bin/nc2000-bot.prev /home/hm/nc2000-ops/bin/nc2000-bot
  # restart the 3 processes
  ```

---

## 8. Safety Rules for the Operator AI

1. **Never commit or print secrets**: `discordToken`, `pbsPass`, `NC2000_LOG_SALT`, `NC2000_DYNAMIC_OPEN_TOKEN`, or anything under `private/`.
2. **Never push raw player names**: Only push files generated by `nc2000-bot` under `logs/`.
3. **Preserve existing operator assets**: Do not delete or overwrite `teams-nc2000/`, `private/pbs-bot.config.json`, local PS server files, or historical logs.
4. **Stop legacy Node bot processes cleanly** before starting the new processes so two bots do not collide on PS accounts or Castle Room K.
5. **Report back to the user** with: (a) `sha256sum -c SHA256SUMS` pass, (b) `nc2000-bot version` & `self-test` JSON output, (c) active status of all 3 services.
