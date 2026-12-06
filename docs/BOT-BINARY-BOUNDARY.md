# NC2000 Bot — Consumer Single-Binary Appliance Contract

`nc2000-bot` is a **single, 100% statically linked native binary** embedding the battle engine, search core, NN weights, team/belief pools, native Discord Gateway v10 client, Gym Leader's Castle runner, watchdog supervisor, and autonomous self-updater.

No Node.js, no `npm`, no `tar`, no git fork sync, and no operator subcommands are required.

---

## 1. Quick Install & Run (One Line)

```bash
curl -fLo nc2000-bot https://github.com/puniu3/nc2000-engine/releases/latest/download/nc2000-bot && chmod +x nc2000-bot && ./nc2000-bot
```

- On first launch without a config file, `./nc2000-bot` automatically creates a clean `nc2000-bot.json` template next to itself and exits with instructions.
- Fill in your local secrets/paths (`discord.token`, `log_dir`, etc.) and run `./nc2000-bot` again.
- Once running, **all future updates apply automatically** (zero manual `curl`, zero `update` command, zero fork merges).
- Optional `--config <PATH>` overrides auto-discovery; `--version` prints build metadata as JSON. Legacy subcommands (`castle`, `update`) are abolished.

---

## 2. Target Build Contract (Universal Static Linux x86_64)

- Target triple: `x86_64-unknown-linux-musl` (**100% statically linked** — zero `PT_INTERP`, zero `DT_NEEDED`, zero `GLIBC_*` dependency)
- CPU baseline: portable `x86-64` (no AVX2/AVX-512 assumptions; zero `SIGILL` risk on older CPUs/VMs/containers)
- Allocator: `mimalloc`
- TLS: pure-Rust `rustls` + embedded `webpki-roots` (immune to missing/outdated host CA bundles)
- Optimization: `--release`, `lto = "fat"`, `codegen-units = 1`, `panic = "unwind"` (for per-service thread panic isolation), stripped symbols

---

## 3. Minimal Local Configuration (`nc2000-bot.json`)

Only host-local secrets, identities, and paths live in `nc2000-bot.json`. All search policies, budgets, RNG seeding, retry/reconnect rules, Discord behavior, and log retention are controlled upstream inside the binary.

```json
{
  "log_dir": "./logs",
  "discord": {
    "token": "",
    "channel_id": "989231786288611388",
    "room": "K",
    "pass": "nc2000pass",
    "msg": "よろしくお願いします",
    "greet_text": "よろしくお願いします",
    "team_dir": ""
  }
}
```

- Auto-discovery checks `nc2000-bot.json` and legacy `pbs-bot.config.json` (both next to the binary, in CWD, and under `private/`).
- Forgiving parser ignores unknown keys, `//` / `/* */` comments, and trailing commas. Relative paths resolve from the config file's directory.
- The Castle room entry name is binary-owned (`AlphaRed`); legacy `name` / `pbsName` / `pbs_name` fields and `PBS_NAME` env overrides are ignored so existing auto-updating hosts adopt `AlphaRed` without manual config edits.

---

## 4. Autonomous Self-Update & No-Brick Safeguards

Inside the single binary, a lightweight **Parent Supervisor** manages the **Child Worker** (`--internal-worker`):

1. **Single-instance lock (`flock`)**: Prevents accidental double-launches from colliding on Room K (auto-released by kernel even on `SIGKILL`).
2. **Release polling**: Checks `https://github.com/puniu3/nc2000-engine/releases/latest/download/manifest.json` on startup and every 15 minutes (direct release redirect; no GitHub REST API rate limit).
3. **Strict verification before touching disk**:
   - Validates `target`, safe asset filename, size bounds, and exact streaming **SHA-256**.
   - Runs candidate `--internal-selftest` AND `--internal-check-config` against the host's live config file (zero network side effects).
4. **Match-safe drain**: Replies "アップデート準備中です..." to Discord `@mention`s until any active Castle match completes (never drops a live game).
5. **Atomic swap + `execv`**: Backs up current binary to `nc2000-bot.prev`, writes pending-update state, atomically renames candidate in place, and `execv`s in place (same PID; works seamlessly under `systemd`, `tmux`, or bare shell).
6. **Automatic rollback & quarantine**: If the new binary fails to stay healthy for 60 seconds after restart, the supervisor automatically restores `nc2000-bot.prev`, quarantines the bad SHA-256 in `.nc2000-bot.state.json`, and re-execs the known-good binary.
7. **Live external observability**: Sets Discord Bot Custom Status (`type: 4`) to `AlphaRed <short_policy> | 待機中 / 対戦中 / アップデート準備中` (with `online` / `dnd` / `idle` status indicators), diff-syncs the Bot Profile "About Me" (`PATCH /applications/@me`) to `AlphaRed <short_policy>(<short_sha>)`, rolling 7-day human match record (`直近7日の戦績`, combining local Castle logs and the daily Refuge Google Sheet snapshot), and clickable Refuge URL, and SHA-256 diff-syncs the embedded AlphaRed pixel-art cap icon to both the Bot User Avatar (`PATCH /users/@me`) and Application Icon (`PATCH /applications/@me`) (persisted per bot user ID under `<log_dir>/discord-avatar-sync.json`).
8. **Daily Refuge snapshot sync**: Once every 24 hours, fetches the raw Refuge Google Sheet CSV export unchanged to `<log_dir>/refuge/matches.csv` (with separate sync metadata in `<log_dir>/refuge/sync-state.json`). Refuge rows are included when computing the rolling 7-day record without ever mixing or rewriting `<log_dir>/castle/` logs.

---

## 5. Plaintext Logging & Unattended Retention (`log_dir`)

Logs are written in plaintext for full post-mortem reproducibility and automatically bounded so unattended operation never fills disk (30-day retention, 512 MiB cap, 20 MiB JSONL rotation):

- `<log_dir>/status.json`: live version, git SHA, PID, Discord status, active matches, rolling 7-day human match stats (`recent_7d_stats`, combining Castle + Refuge, refreshed every 60s and immediately on Refuge snapshot updates), and `refuge_sync` state.
- `<log_dir>/castle/decisions/<match_id>.jsonl`, `matches.jsonl`, `llog/<match_id>.html`, `anomalies.jsonl`, `html/*.html`.
- `<log_dir>/refuge/matches.csv`: raw, unmodified daily snapshot of the Refuge Google Sheet CSV export (kept completely separate from `<log_dir>/castle/` and excluded from Castle log rotation/pruning); `<log_dir>/refuge/sync-state.json` records sync timestamps/SHA-256.
