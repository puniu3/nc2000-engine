"""Project the repository's offline shadow replay into wire-spec §8.2 fields."""
import json
import runpy
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    logs = root / "data/pbs-castle-logs/logs"
    oracle = runpy.run_path(str(root / "tools/pbs-shadow-replay.py"))
    vocab = oracle["load_vocab"](root / "data/i18n-ja.json", root / "data/gen2stadium2.json")
    unique, _ = oracle["deduplicate_logs"](sorted(logs.glob("*.html")))
    records = {}
    for path in unique:
        result = oracle["parse_and_replay_log"](path, vocab)
        record = {key: result[key] for key in (
            "players", "turns", "outcome_kind", "winner_side", "post_win_truncated", "traps_seen"
        )}
        record["sides"] = [
            [[m.species_id, m.picked, m.fainted, m.cur_hp, m.max_hp] for m in side]
            for side in result["sides"]
        ]
        records[path.name] = record
    print(json.dumps(records, separators=(",", ":")))


if __name__ == "__main__":
    main()
