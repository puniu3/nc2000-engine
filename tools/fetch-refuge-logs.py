#!/usr/bin/env python3
"""Fetch and summarize anonymous Refuge (避難所) match logs from Google Sheets."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

SHEET_ID = "1PoqjqpuSWO95Cx5-pOz4RpYDjLRqF-GPNplhYxOUlWg"
SHEET_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit?usp=sharing"
DEFAULT_CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv"

META_RE = re.compile(r"^#\s*policyEpoch=([^\s]*)\s+rematch=([01])\s*$")
TS_FORMATS = (
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%m/%d/%Y %H:%M",
)


def parse_timestamp(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None) if dt.tzinfo else dt
    except ValueError:
        pass
    for fmt in TS_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def parse_log_meta(log_text: str) -> tuple[str | None, bool | None, str]:
    if not log_text:
        return None, None, ""
    first, sep, rest = log_text.partition("\n")
    m = META_RE.match(first.strip())
    if not m:
        return None, None, log_text
    epoch = m.group(1) or None
    rematch = m.group(2) == "1"
    return epoch, rematch, rest if sep else ""


def fetch_csv_text(url: str, timeout: float) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "nc2000-refuge-log-fetcher/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8-sig")


def load_rows(csv_text: str) -> list[dict]:
    csv.field_size_limit(10 * 1024 * 1024)
    reader = csv.DictReader(io.StringIO(csv_text))
    rows: list[dict] = []
    for raw in reader:
        ts_raw = (raw.get("Timestamp") or raw.get("タイムスタンプ") or "").strip()
        winner = (raw.get("winner") or "").strip().upper()
        turn_raw = (raw.get("turn") or "").strip()
        log_raw = raw.get("log") or ""
        if not ts_raw and not winner and not turn_raw and not log_raw:
            continue
        try:
            turn: int | None = int(turn_raw)
        except ValueError:
            turn = None
        epoch, rematch, protocol_log = parse_log_meta(log_raw)
        rows.append(
            {
                "timestamp": ts_raw,
                "parsed_ts": parse_timestamp(ts_raw),
                "winner": winner if winner in ("BOT", "PLAYER", "DRAW") else "UNKNOWN",
                "turn": turn,
                "policy_epoch": epoch,
                "rematch": rematch,
                "has_protocol_log": bool(protocol_log.strip()),
                "log": log_raw,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch and summarize Refuge Google Sheet match logs.")
    ap.add_argument("--url", default=DEFAULT_CSV_URL, help="CSV export URL")
    ap.add_argument("--csv", dest="csv_path", help="Read from local CSV file instead of network")
    ap.add_argument("--days", type=float, help="Include only rows within the last N days")
    ap.add_argument("--since", help="Include only rows on/after YYYY-MM-DD")
    ap.add_argument("--epoch", help="Filter by policyEpoch value")
    ap.add_argument("--out-csv", help="Save raw CSV snapshot to path")
    ap.add_argument("--out-jsonl", help="Write parsed rows as JSONL to path")
    ap.add_argument("--json", action="store_true", help="Emit summary as JSON")
    ap.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout in seconds")
    args = ap.parse_args()

    if args.csv_path:
        csv_text = Path(args.csv_path).read_text(encoding="utf-8-sig")
    else:
        csv_text = fetch_csv_text(args.url, args.timeout)

    if args.out_csv:
        Path(args.out_csv).write_text(csv_text, encoding="utf-8")

    rows = load_rows(csv_text)

    cutoff: datetime | None = None
    if args.since:
        cutoff = datetime.strptime(args.since, "%Y-%m-%d")
    if args.days is not None:
        days_cutoff = datetime.now() - timedelta(days=args.days)
        cutoff = max(cutoff, days_cutoff) if cutoff else days_cutoff

    filtered: list[dict] = []
    for r in rows:
        if cutoff is not None and (r["parsed_ts"] is None or r["parsed_ts"] < cutoff):
            continue
        if args.epoch is not None and r["policy_epoch"] != str(args.epoch):
            continue
        filtered.append(r)

    if args.out_jsonl:
        with Path(args.out_jsonl).open("w", encoding="utf-8") as f:
            for r in filtered:
                rec = {k: v for k, v in r.items() if k != "parsed_ts"}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    bot = sum(1 for r in filtered if r["winner"] == "BOT")
    player = sum(1 for r in filtered if r["winner"] == "PLAYER")
    draw = sum(1 for r in filtered if r["winner"] == "DRAW")
    decided = bot + player
    turns = [r["turn"] for r in filtered if r["turn"] is not None]
    with_log = sum(1 for r in filtered if r["has_protocol_log"])
    latest = filtered[-1]["timestamp"] if filtered else None

    summary = {
        "games": len(filtered),
        "bot": bot,
        "player": player,
        "draw": draw,
        "bot_wr": round(bot / decided, 4) if decided else None,
        "avg_turn": round(sum(turns) / len(turns), 2) if turns else None,
        "with_log": with_log,
        "latest": latest,
        "sheet_url": SHEET_URL,
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        wr_str = f"{summary['bot_wr'] * 100:.1f}%" if summary["bot_wr"] is not None else "n/a"
        turn_str = f"{summary['avg_turn']:.2f}" if summary["avg_turn"] is not None else "n/a"
        print(
            f"games={summary['games']} bot={bot} player={player} draw={draw} "
            f"bot_wr={wr_str} avg_turn={turn_str} with_log={with_log} latest={latest or 'none'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
