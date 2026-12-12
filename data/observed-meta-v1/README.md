# `observed-meta-v1` — Zero-Imagination Monotonic Human Metagame Knowledge

`observed-meta.json` stores strictly deductive human opponent knowledge recovered from real human-vs-AlphaRed matches across:

1. **Operator Host Logs (`hm0615g/nc2000-logs`)**: `104` appliance Castle LLOGs + `3` legacy Castle matches + `4` PS matches (`111` total).
2. **Refuge (避難所) Google Sheet**: `114` anonymous protocol logs fetched via [`tools/fetch-refuge-logs.py`](../../tools/fetch-refuge-logs.py).

## Monotonic Knowledge-vs-Belief Architecture

- **Zero-Imagination Contract**: Every entry is extracted strictly by the single authoritative `castle-wire` + `ProtocolTracker` + `Observer` pipeline. Unseen moves (`revealed_moves.len() < 4`), unrevealed items (`item: null`), and unappeared bench mons (`revealed_moves: []`) remain explicitly unknown on disk and are completed dynamically across multiple worlds at runtime by `Belief`'s Bayesian sampler.
- **Tier 1 (0-ULP Invariance on Canonical `belief-pool`)**: While any canonical `belief-pool-v3` candidate remains consistent (`!self.alive.is_empty()`), `ObservedMetaPool` stays strictly inert (`0.0` mass) — guaranteeing zero dilution on flagship `team-pool-v5` / `belief-pool-v3` shells.
- **Tier 2 (`observed_teams`, Fallback-Only Soft Mixture + Session Shrinkage)**: Activates only when `self.alive.is_empty()` (off-pool shells at Turn 0, or in-pool shells immediately after canonical moves/items are contradicted). Weighted by independent player/session counts (`sessions`, never raw rematch counts) with empirical-Bayes shrinkage (`<= 0.55` off-pool, `<= 0.35` post-refutation in-pool variants). Any live contradiction (moves, items, Hidden Power mask, Sketch) refutes a hypothesis to `0.0` immediately; `Belief::pinned` ignores `ObservedMetaPool` bit-identically.
- **Tier 3 (`verified_sets` + `observed_cooccurrences`, Generalization Across Unseen Shells)**:
  - `verified_sets` (`57` entries, `12` novel to `belief-pool-v3`): strictly single-match observed 4-move sets (never stitched across games), preserving `has_item` (`true` + `item: null` = unrevealed item completed dynamically via species item distribution + Item Clause) and exact engine-verified gender / Hidden Power / max HP physics.
  - `observed_cooccurrences` (`17` entries): strictly single-match novel 2–3 move combinations (zero padded moves) consumed exclusively by Tier-B conditional move co-occurrence when no Tier-A 4-move set matches, filling zero-prior holes on unseen 6-mon shells without affecting standard sets.
- **Zero-Frankenstein Session Merging**: Partial team clusters sharing an identical ordered 6-mon shell merge only when `Observer::merge_prior_match` succeeds, every slot where both sessions have revealed moves shares at least one canonical move, and at least one slot corroborates a shared move or revealed item.

## Refreshing

```sh
python3 tools/fetch-refuge-logs.py --out-jsonl /tmp/refuge-logs.jsonl
git clone --depth 1 https://github.com/hm0615g/nc2000-logs.git /tmp/nc2000-logs
cargo run -p nc2000-bot-cli --example extract_human_meta -- \
  --logs-dir /tmp/nc2000-logs \
  --refuge-jsonl /tmp/refuge-logs.jsonl \
  --out data/observed-meta-v1/observed-meta.json
```
