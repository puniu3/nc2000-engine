#!/usr/bin/env python3
"""Closed-loop Castle adapter bug-hunting, coverage-matrix, repro harvesting, and autofix CLI.

Zero third-party Python dependencies. Emits a single compact JSON summary line to stdout
and writes detailed reports/repros/traces to explicit output directories or `/tmp`.

Subcommands:
  coverage-matrix  Compute observed vs unobserved Gen 2 moves, items, and PageStates
                   across the 737-log archive, captured HTMLs, and extra log dirs;
                   optionally synthesize legal NC2000 coverage decks for unobserved moves.
  harvest          Scan production bot logs (`anomalies.jsonl`, `html/`, `llog/`),
                   `live_castle_fuzz` captures, or `castle_twin_fuzz` repros; redact
                   credentials, deduplicate by structural signature, classify responsible
                   layer, and emit canonical `castle-repro-v1` JSON bundles.
  replay-repro     Deterministically replay a `castle-repro-v1` bundle against
                   `castle-wire` CLI or `castle_twin_fuzz` (exit 0 = fixed, 1 = reproduces).
  autofix          Run the isolated worktree autonomous fix loop for a `castle-repro-v1`
                   bundle with strict path guards and zero-regression verification gates
                   (`replay-repro`, `cargo t`, `fuzz_wire`, `castle_twin_fuzz --chaos`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_PAGE_STATES = sorted(
    [
        "entry_empty",
        "entry_occupied",
        "waiting_entry",
        "redirect_pdinput",
        "preview_check",
        "preview_select",
        "waiting_select",
        "select_done",
        "waiting_turn",
        "battle_input",
        "battle_change",
        "battle_batonn",
        "finished_page",
        "finished_redirect",
        "server_error",
        "redirect_other",
    ]
)

BANNED_SPECIES = {"mewtwo", "mew", "lugia", "hooh", "celebi"}
BANNED_MOVES = {"fissure", "guillotine", "horndrill", "struggle"}

ALLOWED_AUTOFIX_PREFIXES = (
    "crates/castle-wire/",
    "crates/bot-cli/src/castle/",
    "crates/bot-cli/tests/",
    "crates/bot-cli/examples/",
    "crates/bot/src/import.rs",
    "crates/bot/tests/castle_",
    "docs/castle-wire-spec.md",
)

FORBIDDEN_AUTOFIX_PREFIXES = (
    "crates/engine/",
    "crates/bot/src/blind",
    "crates/bot/src/mcts",
    "crates/bot/src/root_do",
    "crates/bot/src/eval",
    "crates/bot/src/compact_az",
    "crates/bot/src/interior_policy",
    "Cargo.toml",
    "Cargo.lock",
)


def toid(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isascii() and ch.isalnum())


def norm_ja_key(s: str) -> str:
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if 0xFF10 <= o <= 0xFF19 or 0xFF21 <= o <= 0xFF3A or 0xFF41 <= o <= 0xFF5A:
            ch = chr(o - 0xFEE0)
        if ch in ("\u2212", "\uFF0D", "\u2015", "\u2010", "\u2013", "\u2014", "-"):
            out.append("ー")
        elif ch in ("◯", "○", "●", "\u3000", "♂", "♀") or ch.isspace():
            continue
        else:
            out.append(ch)
    return "".join(out)


def sha256_short(data: str, n: int = 16) -> str:
    return hashlib.sha256(data.encode("utf-8", errors="replace")).hexdigest()[:n]


def decode_html_file(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("euc_jp", errors="replace")


def ensure_castle_wire_bin(repo: Path) -> Path:
    src_dir = repo / "crates/castle-wire/src"
    newest_src = max((p.stat().st_mtime for p in src_dir.rglob("*.rs")), default=0.0)
    candidates = [
        repo / "target/release/castle-wire",
        repo / "target/debug/castle-wire",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK) and c.stat().st_mtime >= newest_src:
            return c
    res = subprocess.run(
        ["cargo", "build", "--release", "-p", "castle-wire", "--bin", "castle-wire"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"failed to build castle-wire binary: {res.stderr.strip()}")
    return repo / "target/release/castle-wire"


def run_castle_wire(
    bin_path: Path, args: list[str], stdin_bytes: bytes | None = None
) -> tuple[int, str, str]:
    res = subprocess.run(
        [str(bin_path), *args],
        input=stdin_bytes,
        capture_output=True,
    )
    return (
        res.returncode,
        res.stdout.decode("utf-8", errors="replace"),
        res.stderr.decode("utf-8", errors="replace"),
    )


def redact_pass(text: str) -> str:
    # 1. URL-encoded form / cookie fields: PASS=...
    s = re.sub(r"(?i)(\bPASS(?:WORD)?=)[^&\s;\"'<>]+", r"\1REDACTED", text)
    # 2. JSON string properties: "PASS": "..." / "password": "..."
    s = re.sub(
        r'(?i)(["\']pass(?:word)?["\']\s*:\s*["\'])([^"\']*)(["\'])',
        r"\1REDACTED\3",
        s,
    )
    # 3. HTML `<input ... name="PASS" ... value="...">` in either attribute order
    def _redact_input_tag(m: re.Match[str]) -> str:
        tag = m.group(0)
        if not re.search(r'(?i)\bname\s*=\s*(?:"pass"|\'pass\'|pass\b)', tag):
            return tag
        tag = re.sub(
            r'(?i)(\bvalue\s*=\s*")[^"]*(")',
            r"\1REDACTED\2",
            tag,
        )
        tag = re.sub(
            r"(?i)(\bvalue\s*=\s*')[^']*(')",
            r"\1REDACTED\2",
            tag,
        )
        tag = re.sub(
            r"(?i)(\bvalue\s*=\s*)([^\s\"'>]+)",
            r"\1REDACTED",
            tag,
        )
        return tag

    s = re.sub(r"(?is)<input\b[^>]*>", _redact_input_tag, s)
    return s


# ---------------------------------------------------------------------------
# Subcommand 1: coverage-matrix
# ---------------------------------------------------------------------------


def cmd_coverage_matrix(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    dex = json.loads((REPO_ROOT / "data/gen2stadium2.json").read_text("utf-8"))
    ja = json.loads((REPO_ROOT / "data/i18n-ja.json").read_text("utf-8"))
    learnsets_raw = json.loads((REPO_ROOT / "data/learnsets-gen2.json").read_text("utf-8"))
    learnsets: dict[str, list[str]] = {
        toid(sp): [toid(m) for m in entry.get("moves", [])]
        for sp, entry in learnsets_raw.get("species", {}).items()
    }

    # Universe of legal Gen 2 moves (skip hiddenpower<type> aliases & banned OHKO/struggle).
    moves_universe: dict[str, str] = {}
    ja_moves = {toid(k): v for k, v in ja.get("moves", {}).items()}
    for mid, mdata in dex.get("moves", {}).items():
        k = toid(mid)
        if k in BANNED_MOVES or (k.startswith("hiddenpower") and k != "hiddenpower"):
            continue
        if mdata.get("isNonstandard") is not None:
            continue
        jp = ja_moves.get(k)
        if jp:
            moves_universe[k] = norm_ja_key(jp)

    # Universe of Gen 2 holdable items.
    items_universe: dict[str, str] = {}
    ja_items = {toid(k): v for k, v in ja.get("items", {}).items()}
    for iid, idata in dex.get("items", {}).items():
        k = toid(iid)
        if idata.get("isNonstandard") is not None:
            continue
        jp = ja_items.get(k)
        if jp:
            items_universe[k] = norm_ja_key(jp)

    # Scan archive logs + live captures + any extra dirs for observed JP move/item tokens.
    observed_moves: set[str] = set()
    observed_items: set[str] = set()
    logs_scanned = 0

    log_dirs: list[Path] = []
    archive_dir = REPO_ROOT / "data/pbs-castle-logs/logs"
    if archive_dir.is_dir():
        log_dirs.append(archive_dir)
    for extra in args.extra_log_dir:
        p = Path(extra)
        if p.is_dir():
            log_dirs.append(p)

    # Build fast lookup maps from normalized JP token -> canonical id.
    move_by_jp_norm = {jp_n: mid for mid, jp_n in moves_universe.items()}
    item_by_jp_norm = {jp_n: iid for iid, jp_n in items_universe.items()}
    re_bold = re.compile(r"(?is)<b\b[^>]*>(.*?)</b>")

    for d in log_dirs:
        for html_path in sorted(d.rglob("*.html")):
            logs_scanned += 1
            text = decode_html_file(html_path)
            # Match bold tokens (`<B>技名</B>` / `<B>持ち物</B>`) and normalized full body for items.
            for m in re_bold.finditer(text):
                nk = norm_ja_key(re.sub(r"<[^>]+>", "", m.group(1)))
                if nk in move_by_jp_norm:
                    observed_moves.add(move_by_jp_norm[nk])
                if nk in item_by_jp_norm:
                    observed_items.add(item_by_jp_norm[nk])
            # Also check unbolded item mentions (e.g. Leftovers `たべのこし` / PDAT cells).
            body_norm = norm_ja_key(text)
            for iid, jp_n in items_universe.items():
                if iid not in observed_items and jp_n in body_norm:
                    observed_items.add(iid)

    # Fingerprint captured HTML pages via `castle-wire fingerprint`.
    cw_bin = ensure_castle_wire_bin(REPO_ROOT)
    room_url = "http://castle.invalid/PBS/_/K/PS.cgi"
    page_states_seen: set[str] = set()
    page_fingerprints: set[str] = set()

    capture_dirs = [REPO_ROOT / "crates/bot-cli/tests/fixtures/castle_live_v1"]
    for extra in args.extra_log_dir:
        p = Path(extra)
        if p.is_dir():
            capture_dirs.append(p)

    for cdir in capture_dirs:
        if not cdir.is_dir():
            continue
        for html_path in sorted(cdir.rglob("*.html")):
            if "llog" in html_path.name.lower() or "pdat" in html_path.name.lower():
                continue
            rc, out, _ = run_castle_wire(
                cw_bin, ["fingerprint", "--room-url", room_url, "--file", str(html_path)]
            )
            if rc == 0 and out.strip():
                try:
                    info = json.loads(out)
                    fp = info.get("fingerprint", "")
                    if fp:
                        page_fingerprints.add(fp)
                        for part in fp.split("|"):
                            if part.startswith("page="):
                                page_states_seen.add(part[5:])
                except json.JSONDecodeError:
                    pass

    unobserved_moves = sorted(set(moves_universe.keys()) - observed_moves)
    unobserved_items = sorted(set(items_universe.keys()) - observed_items)
    unobserved_pages = sorted(set(EXPECTED_PAGE_STATES) - page_states_seen)

    # Optional: synthesize minimal legal NC2000 Showdown `.txt` decks covering unobserved moves/items.
    decks_emitted: list[str] = []
    if args.emit_decks_dir:
        out_decks = Path(args.emit_decks_dir)
        out_decks.mkdir(parents=True, exist_ok=True)
        # Map each unobserved move to a legal non-Uber Gen 2 species that learns it at L50.
        dex_species = dex.get("species", {})
        dex_moves = dex.get("moves", {})
        dex_items = dex.get("items", {})

        # Prefer high-HP non-Uber Level-50 legal species (avoiding L55 evolutions like Tyranitar/Dragonite).
        l55_only = {"dragonite", "tyranitar"}
        learner_for_move: dict[str, str] = {}
        for sp_id, mv_list in sorted(learnsets.items()):
            if sp_id in BANNED_SPECIES or sp_id in l55_only:
                continue
            if sp_id not in dex_species:
                continue
            for mv in mv_list:
                if mv in unobserved_moves and mv not in learner_for_move:
                    learner_for_move[mv] = sp_id

        # Group unobserved moves by species (up to 4 moves per mon, 6 distinct species per deck).
        by_species: dict[str, list[str]] = {}
        for mv, sp in learner_for_move.items():
            by_species.setdefault(sp, []).append(mv)

        mon_specs: list[tuple[str, list[str]]] = []
        for sp, mvs in sorted(by_species.items()):
            for idx in range(0, len(mvs), 4):
                chunk = mvs[idx : idx + 4]
                mon_specs.append((sp, chunk))

        # Pack into 6-mon decks with unique species and unique unobserved items.
        item_queue = list(unobserved_items)
        fallback_items = ["leftovers", "mintberry", "miracleberry", "goldberry", "focusband", "quickclaw"]
        deck_idx = 0
        used_mon_indices: set[int] = set()
        filler_species = ["snorlax", "zapdos", "starmie", "gengar", "blissey", "skarmory", "raikou", "suicune"]

        while len(used_mon_indices) < len(mon_specs):
            deck_mons: list[tuple[str, list[str], str]] = []
            seen_sp: set[str] = set()
            seen_items: set[str] = set()
            for mi, (sp, mvs) in enumerate(mon_specs):
                if mi in used_mon_indices or sp in seen_sp:
                    continue
                item = ""
                while item_queue and item_queue[0] in seen_items:
                    item_queue.pop(0)
                if item_queue:
                    item = item_queue.pop(0)
                else:
                    for fi in fallback_items:
                        if fi not in seen_items:
                            item = fi
                            break
                seen_sp.add(sp)
                if item:
                    seen_items.add(item)
                used_mon_indices.add(mi)
                deck_mons.append((sp, mvs, item))
                if len(deck_mons) == 6:
                    break
            # Pad to 6 distinct species if last deck is short.
            for fs in filler_species:
                if len(deck_mons) >= 6:
                    break
                if fs in seen_sp:
                    continue
                f_moves = learnsets.get(fs, ["rest"])[:1]
                deck_mons.append((fs, f_moves, ""))
                seen_sp.add(fs)

            deck_idx += 1
            lines: list[str] = []
            for sp, mvs, item in deck_mons:
                sp_name = dex_species.get(sp, {}).get("name", sp)
                item_name = dex_items.get(item, {}).get("name", "") if item else ""
                header = f"{sp_name} @ {item_name}" if item_name else sp_name
                lines.append(header)
                lines.append("Level: 50")
                for mv in mvs:
                    mv_name = dex_moves.get(mv, {}).get("name", mv)
                    lines.append(f"- {mv_name}")
                lines.append("")
            deck_path = out_decks / f"coverage_deck_{deck_idx:03d}.txt"
            deck_path.write_text("\n".join(lines), encoding="utf-8")
            decks_emitted.append(str(deck_path))

    report = {
        "ok": True,
        "logs_scanned": logs_scanned,
        "moves_total": len(moves_universe),
        "moves_observed": len(observed_moves),
        "moves_unobserved_count": len(unobserved_moves),
        "items_total": len(items_universe),
        "items_observed": len(observed_items),
        "items_unobserved_count": len(unobserved_items),
        "page_states_observed": sorted(page_states_seen),
        "page_states_unobserved": unobserved_pages,
        "unique_page_fingerprints": len(page_fingerprints),
        "coverage_decks_emitted": len(decks_emitted),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "out_json": args.out_json,
    }
    if args.out_json:
        full_report = {
            **report,
            "moves_unobserved": unobserved_moves,
            "items_unobserved": unobserved_items,
            "page_fingerprints": sorted(page_fingerprints),
            "coverage_decks": decks_emitted,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: harvest
# ---------------------------------------------------------------------------


def normalize_llog_template(line: str, species_jp: list[str]) -> str:
    s = line.strip()
    for sp in species_jp:
        if sp and sp in s:
            s = s.replace(sp, "<MON>")
    s = re.sub(r"\d+", "<N>", s)
    return s


def classify_layer(kind: str, detail: str) -> str:
    k = kind.upper()
    if k == "UNRECOGNIZED_LLOG_LINE":
        return "castle-wire/llog"
    if k in ("UNKNOWN_PAGE", "PAGE_RECOVERY", "CROSS_ORIGIN_REDIRECT", "CROSS_ORIGIN_PDINPUT"):
        return "castle-wire/page"
    if k in ("TURN_FALLBACK", "PREVIEW_FALLBACK"):
        if "decode-llog-err" in detail:
            return "castle-wire/llog"
        return "bot-cli/bridge-session"
    if k in (
        "POST_REJECTED",
        "POST_RETRY_EXHAUSTED",
        "SELECT_REJECTED_MAX",
        "CHECK_REJECTED_MAX",
        "REDIRECT_LOOP",
        "PDINPUT_RETRY_MAX",
        "SERVER_ERROR",
    ):
        return "bot-cli/fsm"
    if "unknown_lines" in detail or "decode_llog" in detail:
        return "castle-wire/llog"
    if "PageState::Unknown" in detail:
        return "castle-wire/page"
    return "bot-cli/bridge-session"


def cmd_harvest(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    cw_bin = ensure_castle_wire_bin(REPO_ROOT)
    ja = json.loads((REPO_ROOT / "data/i18n-ja.json").read_text("utf-8"))
    species_jp = sorted(
        {v for v in ja.get("species", {}).values() if isinstance(v, str) and len(v) >= 2},
        key=len,
        reverse=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    room_url = "http://castle.invalid/PBS/_/K/PS.cgi"

    dex = json.loads((REPO_ROOT / "data/gen2stadium2.json").read_text("utf-8"))
    species_en_ids = set(dex.get("species", {}).keys())
    re_word = re.compile(r"\b([a-z][a-z0-9]+)\b")

    def normalize_twin_err(err: str) -> str:
        s = re.sub(r"\bside [01]\b", "side <S>", err)
        s = re.sub(r"\bT\d+\b", "T<N>", s)
        s = re.sub(r"\d+/\d+", "<HP>", s)
        return re_word.sub(lambda m: "<MON>" if m.group(1) in species_en_ids else m.group(1), s)

    seen_sigs: dict[str, dict[str, Any]] = {}
    events_scanned = 0
    by_layer: dict[str, int] = {}

    def register(sig_key: str, layer: str, bundle: dict[str, Any]) -> None:
        sig = sha256_short(sig_key, 12)
        if sig in seen_sigs:
            seen_sigs[sig]["occurrences"] += 1
            return
        bundle["schema"] = "castle-repro-v1"
        bundle["signature"] = sig
        bundle["layer"] = layer
        bundle["occurrences"] = 1
        seen_sigs[sig] = bundle
        by_layer[layer] = by_layer.get(layer, 0) + 1

    for raw_dir in args.log_dir:
        root = Path(raw_dir)
        if not root.exists():
            continue

        # 1. Production / live_castle_fuzz `anomalies.jsonl`
        for anom_file in sorted(root.rglob("anomalies.jsonl")):
            base_castle = anom_file.parent
            for line in anom_file.read_text("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                events_scanned += 1
                kind = str(ev.get("kind", "UNKNOWN"))
                detail = redact_pass(str(ev.get("detail", "")))
                html_rel = ev.get("html_file")
                html_content = ""
                if isinstance(html_rel, str):
                    hp = base_castle / html_rel
                    if hp.is_file():
                        html_content = redact_pass(decode_html_file(hp))

                layer = classify_layer(kind, detail)
                if kind == "UNRECOGNIZED_LLOG_LINE":
                    for sub in detail.split(" | "):
                        sub = sub.strip()
                        if not sub:
                            continue
                        tmpl = normalize_llog_template(sub, species_jp)
                        register(
                            f"llog:{tmpl}",
                            "castle-wire/llog",
                            {
                                "source": "anomalies.jsonl",
                                "kind": kind,
                                "template": tmpl,
                                "sample_line": sub,
                                "llog_html": html_content,
                            },
                        )
                elif kind in ("UNKNOWN_PAGE", "PAGE_RECOVERY", "SERVER_ERROR"):
                    fp = ""
                    if html_content:
                        rc, out, _ = run_castle_wire(
                            cw_bin,
                            ["fingerprint", "--room-url", room_url],
                            stdin_bytes=html_content.encode("utf-8"),
                        )
                        if rc == 0 and out.strip():
                            fp = json.loads(out).get("fingerprint", "")
                    sig_key = f"page:{kind}:{fp or detail}"
                    register(
                        sig_key,
                        layer,
                        {
                            "source": "anomalies.jsonl",
                            "kind": kind,
                            "detail": detail,
                            "page_fingerprint": fp,
                            "html": html_content,
                        },
                    )
                else:
                    norm_detail = re.sub(r"\b(turn|now|attempt|streak)=\d+", r"\1=<N>", detail)
                    register(
                        f"anom:{kind}:{norm_detail}",
                        layer,
                        {
                            "source": "anomalies.jsonl",
                            "kind": kind,
                            "detail": detail,
                            "html": html_content,
                        },
                    )

        # 2. Existing `repro_twin_*.json` bundles from `castle_twin_fuzz`
        for twin_repro in sorted(root.rglob("repro_twin_*.json")):
            events_scanned += 1
            try:
                bundle = json.loads(twin_repro.read_text("utf-8"))
            except json.JSONDecodeError:
                continue
            errs = bundle.get("errors", [])
            if not errs:
                continue
            first_err = str(errs[0])
            norm_err = normalize_twin_err(first_err)
            layer = classify_layer("TWIN_ERROR", first_err)
            register(f"twin:{norm_err}", layer, bundle)

    written_files: list[str] = []
    for sig, bundle in sorted(seen_sigs.items()):
        layer_slug = bundle["layer"].replace("/", "_")
        out_path = out_dir / f"repro_{layer_slug}_{sig}.json"
        out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        written_files.append(str(out_path))

    summary = {
        "ok": True,
        "events_scanned": events_scanned,
        "unique_repros": len(written_files),
        "by_layer": by_layer,
        "out_dir": str(out_dir),
        "repro_files": written_files[:20],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: replay-repro
# ---------------------------------------------------------------------------


def replay_repro_bundle(repro_path: Path, repo: Path) -> dict[str, Any]:
    bundle = json.loads(repro_path.read_text("utf-8"))
    cw_bin = ensure_castle_wire_bin(repo)
    room_url = "http://castle.invalid/PBS/_/K/PS.cgi"
    source = bundle.get("source", "")
    kind = str(bundle.get("kind", ""))
    layer = str(bundle.get("layer", "unknown"))

    # Case A: Digital Twin repro -> replay exact seed/game_idx/chaos via `castle_twin_fuzz`
    if source == "castle_twin_fuzz" and "seed" in bundle:
        seed = int(bundle["seed"])
        game_idx = int(bundle.get("game_idx", 0))
        lturn = int(bundle.get("lturn", 40))
        deck_mode = str(bundle.get("deck_mode", "mixed"))
        chaos_enabled = bool(bundle.get("chaos", {}).get("enabled", False))
        cmd = [
            "cargo",
            "run",
            "--release",
            "-p",
            "nc2000-bot-cli",
            "--example",
            "castle_twin_fuzz",
            "--",
            "--games",
            str(game_idx + 1),
            "--seed",
            str(seed),
            "--threads",
            "4",
            "--lturn",
            str(lturn),
            "--deck-mode",
            deck_mode,
        ]
        if chaos_enabled:
            cmd.append("--chaos")
        res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        reproduced = res.returncode != 0
        return {
            "reproduced": reproduced,
            "layer": layer,
            "mode": "castle_twin_fuzz",
            "detail": (res.stdout or res.stderr).strip()[-500:],
        }

    # Case B: `UNRECOGNIZED_LLOG_LINE` -> replay `llog_html` via `castle-wire decode-llog`
    if kind == "UNRECOGNIZED_LLOG_LINE" and bundle.get("llog_html"):
        html_bytes = str(bundle["llog_html"]).encode("utf-8")
        rc, out, err = run_castle_wire(
            cw_bin, ["decode-llog", "--format", "json"], stdin_bytes=html_bytes
        )
        if rc != 0:
            return {
                "reproduced": True,
                "layer": "castle-wire/llog",
                "mode": "decode-llog",
                "detail": f"decode-llog exited {rc}: {err.strip()}",
            }
        data = json.loads(out)
        unknowns = data.get("unknown_lines", [])
        return {
            "reproduced": len(unknowns) > 0,
            "layer": "castle-wire/llog",
            "mode": "decode-llog",
            "unknown_lines": unknowns[:10],
            "detail": f"unknown_lines={len(unknowns)}",
        }

    # Case C: `UNKNOWN_PAGE` -> replay `html` via `castle-wire decode-page`
    if kind == "UNKNOWN_PAGE" and bundle.get("html"):
        html_bytes = str(bundle["html"]).encode("utf-8")
        rc, out, err = run_castle_wire(
            cw_bin, ["decode-page", "--room-url", room_url], stdin_bytes=html_bytes
        )
        if rc != 0:
            return {
                "reproduced": True,
                "layer": "castle-wire/page",
                "mode": "decode-page",
                "detail": f"decode-page exited {rc}: {err.strip()}",
            }
        data = json.loads(out)
        is_unknown = data.get("page") == "unknown"
        return {
            "reproduced": is_unknown,
            "layer": "castle-wire/page",
            "mode": "decode-page",
            "page": data.get("page"),
            "detail": f"decoded page={data.get('page')}",
        }

    return {
        "reproduced": False,
        "layer": layer,
        "mode": "unsupported",
        "detail": f"no automated replay adapter for source={source!r} kind={kind!r}",
    }


def cmd_replay_repro(args: argparse.Namespace) -> int:
    res = replay_repro_bundle(Path(args.repro), REPO_ROOT)
    print(json.dumps(res, ensure_ascii=False))
    return 1 if res.get("reproduced") else 0


# ---------------------------------------------------------------------------
# Subcommand 4: autofix (isolated worktree + strict path guard + zero-regression gate)
# ---------------------------------------------------------------------------


def check_allowed_paths(repo: Path) -> tuple[bool, list[str], list[str]]:
    res = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    changed: list[str] = []
    violations: list[str] = []
    for line in res.stdout.splitlines():
        if len(line) < 4:
            continue
        p = line[3:].strip()
        if " -> " in p:
            p = p.split(" -> ", 1)[1].strip()
        changed.append(p)
        if any(p.startswith(fb) for fb in FORBIDDEN_AUTOFIX_PREFIXES):
            violations.append(p)
        elif not any(p.startswith(al) for al in ALLOWED_AUTOFIX_PREFIXES):
            violations.append(p)
    return (len(violations) == 0, changed, violations)


def build_autofix_prompt(bundle: dict[str, Any], repro_path: Path, prev_gate_err: str) -> str:
    layer = bundle.get("layer", "unknown")
    sig = bundle.get("signature", "unknown")
    err_section = f"\nPrevious verification gate failure:\n{prev_gate_err}\n" if prev_gate_err else ""
    return (
        f"You are an autonomous Castle adapter bug-fixer working in an isolated git worktree.\n"
        f"Repro bundle: {repro_path}\n"
        f"Signature: {sig} | Responsible layer: {layer}\n"
        f"Read docs/castle-wire-spec.md and the repro bundle JSON, fix the root cause strictly "
        f"within the Castle adapter boundary (allowed prefixes: {', '.join(ALLOWED_AUTOFIX_PREFIXES)}), "
        f"add a minimal regression test for this repro, and sync docs/castle-wire-spec.md if wire rules changed.\n"
        f"NEVER edit crates/engine/ or crates/bot/ search/policy files or Cargo.toml/Cargo.lock.\n"
        f"{err_section}"
    )


def run_zero_regression_gate(wt: Path, repro_path: Path) -> tuple[bool, str]:
    # 1. Repro must NO LONGER reproduce
    rep = replay_repro_bundle(repro_path, wt)
    if rep.get("reproduced"):
        return False, f"repro still reproduces: {rep}"

    # 2. Strict path guard
    ok_paths, changed, violations = check_allowed_paths(wt)
    if not ok_paths:
        return False, f"path guard violation (forbidden edits): {violations}"
    if not changed:
        return False, "agent made no changes"

    # 3. Full workspace tests
    r_test = subprocess.run(
        ["cargo", "test", "--locked", "--workspace", "--lib", "--tests"],
        cwd=wt,
        capture_output=True,
        text=True,
    )
    if r_test.returncode != 0:
        return False, f"cargo test failed:\n{(r_test.stdout + r_test.stderr)[-1500:]}"

    # 4. Offline wire fuzzer
    r_fuzz = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-p",
            "castle-wire",
            "--example",
            "fuzz_wire",
            "--",
            "--iters",
            "25000",
            "--threads",
            "4",
        ],
        cwd=wt,
        capture_output=True,
        text=True,
    )
    if r_fuzz.returncode != 0:
        return False, f"fuzz_wire failed:\n{(r_fuzz.stdout + r_fuzz.stderr)[-1000:]}"

    # 5. Digital Twin chaos gate (100 games)
    r_twin = subprocess.run(
        [
            "cargo",
            "run",
            "--release",
            "-p",
            "nc2000-bot-cli",
            "--example",
            "castle_twin_fuzz",
            "--",
            "--games",
            "100",
            "--threads",
            "4",
            "--chaos",
        ],
        cwd=wt,
        capture_output=True,
        text=True,
    )
    if r_twin.returncode != 0:
        return False, f"castle_twin_fuzz failed:\n{(r_twin.stdout + r_twin.stderr)[-1000:]}"

    return True, f"all gates passed (changed={changed})"


def cmd_autofix(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    repro_path = Path(args.repro).resolve()
    bundle = json.loads(repro_path.read_text("utf-8"))
    sig = str(bundle.get("signature", sha256_short(repro_path.name, 12)))
    layer = str(bundle.get("layer", "unknown"))

    # 1. Verify repro actually reproduces before patching.
    pre = replay_repro_bundle(repro_path, REPO_ROOT)
    if not pre.get("reproduced"):
        print(
            json.dumps(
                {
                    "ok": True,
                    "status": "already_fixed",
                    "signature": sig,
                    "layer": layer,
                    "pre_check": pre,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                },
                ensure_ascii=False,
            )
        )
        return 0

    prompt = build_autofix_prompt(bundle, repro_path, "")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "status": "dry_run_ready",
                    "signature": sig,
                    "layer": layer,
                    "agent": args.agent,
                    "pre_check": pre,
                    "prompt_chars": len(prompt),
                    "allowed_prefixes": list(ALLOWED_AUTOFIX_PREFIXES),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                },
                ensure_ascii=False,
            )
        )
        return 0

    wt_root = Path(args.worktree_root)
    wt_root.mkdir(parents=True, exist_ok=True)
    branch = f"autofix/castle-{sig}"
    wt_dir = wt_root / f"wt-{sig}"
    if wt_dir.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=REPO_ROOT, capture_output=True)
        shutil.rmtree(wt_dir, ignore_errors=True)

    add_res = subprocess.run(
        ["git", "worktree", "add", "-B", branch, str(wt_dir), "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if add_res.returncode != 0:
        print(
            json.dumps(
                {"ok": False, "status": "worktree_error", "error": add_res.stderr.strip()},
                ensure_ascii=False,
            )
        )
        return 1

    prev_err = ""
    gate_msg = ""
    passed = False
    attempts = 0
    for attempt in range(1, args.max_retries + 2):
        attempts = attempt
        p_text = build_autofix_prompt(bundle, repro_path, prev_err)
        if args.agent == "codex":
            agent_cmd = ["codex", "exec", "-C", str(wt_dir), p_text]
        else:
            agent_cmd = ["agy", "-p", "--dangerously-skip-permissions", p_text]
        ag_res = subprocess.run(agent_cmd, cwd=wt_dir, capture_output=True, text=True)
        if ag_res.returncode != 0:
            prev_err = f"agent exited {ag_res.returncode}: {(ag_res.stderr or ag_res.stdout)[-800:]}"
            continue
        passed, gate_msg = run_zero_regression_gate(wt_dir, repro_path)
        if passed:
            break
        prev_err = gate_msg

    summary = {
        "ok": passed,
        "status": "fixed_verified" if passed else "escalate_human",
        "signature": sig,
        "layer": layer,
        "branch": branch,
        "worktree": str(wt_dir),
        "attempts": attempts,
        "detail": gate_msg if passed else prev_err[-500:],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Castle adapter automated bug-hunting & autofix CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cov = sub.add_parser("coverage-matrix")
    p_cov.add_argument("--out-json", default="/tmp/castle-coverage-matrix.json")
    p_cov.add_argument("--emit-decks-dir", default="")
    p_cov.add_argument("--extra-log-dir", action="append", default=[])

    p_harv = sub.add_parser("harvest")
    p_harv.add_argument("--log-dir", action="append", required=True)
    p_harv.add_argument("--out-dir", default="/tmp/castle-repros-harvested")

    p_rep = sub.add_parser("replay-repro")
    p_rep.add_argument("--repro", required=True)

    p_fix = sub.add_parser("autofix")
    p_fix.add_argument("--repro", required=True)
    p_fix.add_argument("--agent", choices=["codex", "agy"], default="codex")
    p_fix.add_argument("--max-retries", type=int, default=2)
    p_fix.add_argument("--worktree-root", default="/tmp/castle-autofix")
    p_fix.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    if args.cmd == "coverage-matrix":
        return cmd_coverage_matrix(args)
    if args.cmd == "harvest":
        return cmd_harvest(args)
    if args.cmd == "replay-repro":
        return cmd_replay_repro(args)
    if args.cmd == "autofix":
        return cmd_autofix(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
