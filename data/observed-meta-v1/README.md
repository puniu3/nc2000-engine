# `observed-meta-v1` — Zero-Imagination Human Metagame Prior

`observed-meta.json` stores strictly deductive human opponent evidence recovered from real human-vs-AlphaRed matches across:

1. **Operator Host Logs (`hm0615g/nc2000-logs`)**: `104` appliance Castle LLOGs + `3` legacy Castle matches + `4` PS matches (`111` total).
2. **Refuge (避難所) Google Sheet**: `114` anonymous protocol logs fetched via [`tools/fetch-refuge-logs.py`](../../tools/fetch-refuge-logs.py).

## Zero-Imagination Contract

- **No fabricated moves, items, spreads, or unseen mons**: Every `observed_teams` record contains ONLY moves, items, deductive `excluded_items`, `hp_type_mask`, and `observed_maxhp` actually observed by the single authoritative `castle-wire` + `ProtocolTracker` + `Observer` pipeline. Unseen moves (`revealed_moves.len() < 4`), unrevealed items (`item: null`), and unappeared bench mons (`revealed_moves: []`) remain explicitly unknown on disk and are completed dynamically across multiple worlds at runtime by `Belief`'s Bayesian sampler.
- **Zero-Frankenstein session merging**: Partial team clusters sharing an identical ordered 6-mon shell merge only when `Observer::merge_prior_match` succeeds, every slot where both sessions have revealed moves shares at least one canonical move (blocking `2+2`, `3+1`, `1+2`, and interleaved-sheet hybrids), and at least one slot corroborates a shared move or revealed item. Conflicting variants on the same 6-mon shell stay as separate hypotheses.
- **Contradiction-refutable soft mixture**: At runtime (`crates/bot/src/belief.rs`, `crates/bot/src/observed_meta.rs`), compatible partial teams are merged with live `Observer` state via `Observer::merge_prior_match` and mixed with baseline `Belief` at capped weights (`<= 0.65` off-pool, `<= 0.35` for in-pool shell variants — keeping the `0.35` cap even if canonical moves are later refuted). Any live contradiction (including Sketch duplicates and explicit Hidden Power type contradictions) refutes a hypothesis to weight `0.0` immediately; `Belief::pinned` (open-sheet mode) ignores `ObservedMetaPool` bit-identically.
- **Single-match verified 4-move sets**: `verified_sets` contains ONLY species sets where all 4 distinct canonical moves were strictly observed within a single battle (never padded or stitched across separate games), preserving `has_item` (`true` + `item: null` = unrevealed item filled dynamically via the species item distribution and Item Clause; `false` + `item: null` = known itemless) and exact engine-verified gender / Hidden Power / max HP physics.

## Refreshing

```sh
python3 tools/fetch-refuge-logs.py --out-jsonl /tmp/refuge-logs.jsonl
git clone --depth 1 https://github.com/hm0615g/nc2000-logs.git /tmp/nc2000-logs
cargo run -p nc2000-bot-cli --example extract_human_meta -- \
  --logs-dir /tmp/nc2000-logs \
  --refuge-jsonl /tmp/refuge-logs.jsonl \
  --out data/observed-meta-v1/observed-meta.json
```
