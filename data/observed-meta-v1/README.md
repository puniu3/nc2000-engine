# `observed-meta-v1` — Zero-Imagination Monotonic Human Metagame Knowledge

`observed-meta.json` records what AlphaRed observed about human opponents in 423 matches.

1. **Operator Host Logs (`hm0615g/nc2000-logs`)**: `270` appliance Castle LLOGs + `3` legacy Castle matches + `4` PS matches (`277` total).
2. **Refuge (避難所) Google Sheet**: `146` anonymous protocol logs fetched via [`tools/fetch-refuge-logs.py`](../../tools/fetch-refuge-logs.py).

The December 18, 2026 refresh retained the original 225 matches and added 198. The new logs came from operator snapshot `d21f7915e4fe564a3d6b66c0cdf8c10eb780da2a` and 37 additional Refuge records. Screening removed one unfinished Castle match, five truncated Refuge logs, and seven Castle matches with the same opponent and ordered preview (species, levels, genders, item flags). Three of those seven showed a level 50 Raikou using Reflect, which requires level 51. The other four were excluded as a precaution. Screening happened before extracting both team and single-match evidence.

## Monotonic Knowledge-vs-Belief Architecture

- **Zero-Imagination Contract**: Every entry is extracted strictly by the single authoritative `castle-wire` + `ProtocolTracker` + `Observer` pipeline. Unseen moves (`revealed_moves.len() < 4`), unrevealed items (`item: null`), and unappeared bench mons (`revealed_moves: []`) remain explicitly unknown on disk and are completed dynamically across multiple worlds at runtime by `Belief`'s Bayesian sampler.
- **Tier 1 (0-ULP Invariance on Canonical `belief-pool`)**: While any canonical `belief-pool-v3` candidate remains consistent (`!self.alive.is_empty()`), `ObservedMetaPool` stays strictly inert (`0.0` mass) — guaranteeing zero dilution on flagship `team-pool-v5` / `belief-pool-v3` shells.
- **Tier 2 (`observed_teams`, Fallback-Only Soft Mixture + Session Shrinkage)**: Activates only when `self.alive.is_empty()` (off-pool shells at Turn 0, or in-pool shells immediately after canonical moves/items are contradicted). Weighted by independent player/session counts (`sessions`, never raw rematch counts) with empirical-Bayes shrinkage (`<= 0.55` off-pool, `<= 0.35` post-refutation in-pool variants). Any live contradiction (moves, items, Hidden Power mask, Sketch) refutes a hypothesis to `0.0` immediately; `Belief::pinned` ignores `ObservedMetaPool` bit-identically.
- **Tier 3 (`verified_sets` + `observed_cooccurrences`, Generalization Across Unseen Shells)**:
  - `verified_sets` (`86` entries, `15` novel to `belief-pool-v3`): strictly single-match observed 4-move sets (never stitched across games), preserving `has_item` (`true` + `item: null` = unrevealed item completed dynamically via species item distribution + Item Clause) and exact engine-verified gender / Hidden Power / max HP physics.
  - `observed_cooccurrences` (`18` entries): strictly single-match novel 2–3 move combinations (zero padded moves) consumed exclusively by Tier-B conditional move co-occurrence when no Tier-A 4-move set matches, filling zero-prior holes on unseen 6-mon shells without affecting standard sets.
- **Zero-Frankenstein Session Merging**: Partial team clusters sharing an identical ordered 6-mon shell merge only when `Observer::merge_prior_match` succeeds, every slot where both sessions have revealed moves shares at least one canonical move, and at least one slot corroborates a shared move or revealed item.

## Refreshing

To collect new logs, use a separate working directory.

```sh
raw=$(mktemp -d "$TMPDIR/gen2-meta.XXXXXXXX")
python3 tools/fetch-refuge-logs.py --out-jsonl "$raw/refuge.jsonl"
git clone --depth 1 https://github.com/hm0615g/nc2000-logs.git "$raw/logs"
```

The extractor reads the supplied logs directly. To reproduce this snapshot, point `SCREENED` at the screened input directory containing `appliance/castle/`, `castle/`, `ps/`, and `refuge.jsonl`. Running on raw logs would reintroduce the excluded party.

```sh
cargo run -p nc2000-bot-cli --example extract_human_meta -- \
  --logs-dir "${SCREENED:?}" \
  --refuge-jsonl "$SCREENED/refuge.jsonl" \
  --out data/observed-meta-v1/observed-meta.json
cargo test -p nc2000-bot --lib observed_meta
```
