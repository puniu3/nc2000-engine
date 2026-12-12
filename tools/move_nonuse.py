"""Score unannounced attack ownership after the first eligible attack per mon.

Run from the engine root with an output directory under datasets/:
* Build examples move_nonuse (nc2000-bot) and move_evidence (nc2000-bot-cli).
* Use barn to run move_nonuse ID OUTPUT with IDs 0..2999. Keep the raw
  replay pairs. Feed their paths, one per line, to move_evidence, writing
  one or more result*.jsonl shards in the output directory.
* Optional PBS diagnostic: feed private HTML paths deduplicated by
  pbs-shadow-replay.py's deduplicate_logs to move_evidence, writing pbs.jsonl.
* Optional paired probe: run move_nonuse ID OUTPUT probe with IDs 0..1999
  through barn and collect as probe/ID.json under the output directory.
* python3 tools/move_nonuse.py OUTPUT_DIR writes summary.json.

Loss changes are nats per candidate relative to the same static prior. The
normal intervals cluster on the acting six-species roster (PBS: game), with
the fitted multiplier held fixed. Probe intervals use paired seed differences.
PBS conditions on eventual full reveal and cannot estimate population loss.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev


def key(name):
    return re.sub("[^a-z0-9]", "", name.lower())


def shell(team):
    return ",".join(sorted(key(m["species"]) for m in team["sets"]))


def fold(signature):
    h = 0xCBF29CE484222325
    for b in signature.encode():
        h = ((h ^ b) * 0x100000001B3) % (1 << 64)
    return h % 5


class Prior:
    def __init__(self):
        teams = json.loads(Path("data/belief-pool-v3/belief-pool.json").read_text())["teams"]
        self.signatures = {t["id"]: shell(t) for t in teams}
        self.sets = defaultdict(list)
        for t in teams:
            if fold(shell(t)) < 2:
                for m in t["sets"]:
                    moves = {key(x) for x in m["moves"]}
                    moves = {"hiddenpower" if x.startswith("hiddenpower") else x for x in moves}
                    self.sets[key(m["species"])].append((m["level"], moves))

    @lru_cache(None)
    def candidates(self, species, level, known):
        # Require empirical co-occurrence AND a negative example. Give sets
        # matching level extra weight without deleting support for other levels.
        support = [(1 + 2 * (lv == level), moves) for lv, moves in self.sets[species]
                   if set(known) <= moves]
        n = sum(w for w, _ in support)
        hits = Counter()
        for w, moves in support:
            for m in moves.difference(known):
                hits[m] += w
        return {m: (h + .5) / (n + 1) for m, h in sorted(hits.items()) if h < n}


@dataclass(frozen=True)
class Row:
    cluster: str
    game: int
    stratum: tuple
    p: float
    trigger: bool
    carried: bool
    seen: bool


def load(paths, prior):
    data, counts, sides = defaultdict(list), defaultdict(Counter), set()
    for path in paths:
        with path.open() as f:
            for line in f:
                obj = json.loads(line)
                domain, game, side = obj["domain"], obj["game"], obj["side"]
                assert domain in {"blind", "random", "pbs"} and side in {0, 1}
                assert (domain, game, side) not in sides
                sides.add((domain, game, side))
                if domain == "pbs":
                    cluster = str(game)
                else:
                    cluster = prior.signatures[obj["team"]]
                    assert fold(cluster) in ({2} if obj["dev"] else {3, 4})
                    assert obj["dev"] == (game % 3 == 0)
                    if obj["dev"]:
                        domain += "_dev"
                c = counts[domain]
                c["sides"] += 1
                for r in obj["rows"]:
                    c["first_attacks"] += 1
                    known = tuple(r["known"])
                    assert r["x"] in known and set(known) <= set(r["seen"])
                    if domain != "pbs":
                        assert set(r["seen"]) <= set(r["truth"])
                    if len(known) >= 4:
                        continue
                    species, level, x = r["species"], r["level"], r["x"]
                    sx, ax = r["scores"][x]
                    rows = []
                    for y, p in prior.candidates(species, level, known).items():
                        if y not in r["scores"]:
                            continue
                        sy, ay = r["scores"][y]
                        # Both cutoffs are inclusive. Allow for binary rounding
                        # in the products and the 15 percentage point margin.
                        trigger = ay >= ax and sy + 1e-12 >= max(1.5 * sx, sx + .15)
                        c["eligible_pairs"] += 1
                        c["triggers"] += trigger
                        if domain == "pbs" and len(set(r["seen"])) != 4:
                            continue
                        truth = r["seen"] if domain == "pbs" else r["truth"]
                        rows.append(Row(cluster, game, (species, level, known, x, y),
                                        p, trigger, y in truth, y in r["seen"]))
                    data[domain].extend(rows)
                    c["scored_attacks"] += bool(rows)
                    c["trigger_attacks"] += any(r.trigger for r in rows)
    for domain, game, side in sides:
        assert (domain, game, 1 - side) in sides, f"Missing side in {domain} {game}"
        if domain != "pbs":
            other = "random" if domain == "blind" else "blind"
            assert (other, game, side) in sides, f"Missing control for {game}"
    return data, counts


def adjust(p, odds):
    return p * odds / (1 - p + p * odds)


def fit_odds(rows):
    # Bernoulli log loss optimum with a fixed prior offset, restricted
    # to a soft penalty in [1/16, 1]. No test labels enter calibration.
    assert rows
    lo, hi = 1/16, 1.
    for _ in range(45):
        mid = (lo + hi) / 2
        if sum(adjust(r.p, mid) - r.carried for r in rows) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def estimate(rows, values):
    avg = mean(values)
    residual = Counter()
    for r, v in zip(rows, values, strict=True):
        residual[r.cluster] += v - avg
    k = len(residual)
    if k < 2:
        return {"mean": avg, "ci95": None}
    se = math.sqrt(k / (k - 1) * sum(x*x for x in residual.values())) / len(rows)
    return {"mean": avg, "ci95": [avg - 1.96 * se, avg + 1.96 * se]}


def matched(rows):
    # Within identical public species, level, revealed set, X and Y, compare
    # ownership against other positions, weighted like the triggered group.
    ref = defaultdict(list)
    for r in rows:
        if not r.trigger:
            ref[r.stratum].append(r.carried)
    pairs = [r for r in rows if r.trigger and r.stratum in ref]
    if not pairs:
        return {"n": 0}
    return {"n": len(pairs), "trigger": mean(r.carried for r in pairs),
            "reference": mean(mean(ref[r.stratum]) for r in pairs)}


def evaluate(rows, odds):
    triggered = [r for r in rows if r.trigger]
    result = {"n": len(rows), "triggered": len(triggered), "matched": matched(rows)}
    if not triggered:
        return result

    def loss(r, k, *, reveal_only=False):
        p = adjust(r.p, k)
        positive = r.seen if reveal_only else r.carried
        return -math.log(p if positive else 1 - p)

    result.update(
        games=len({r.game for r in triggered}),
        clusters=len({r.cluster for r in triggered}),
        positives=sum(r.carried for r in triggered),
        positives_unseen=sum(r.carried and not r.seen for r in triggered),
        mean_prior=mean(r.p for r in triggered),
        prior_nll=mean(loss(r, 1) for r in triggered),
        icebeam=sum(r.stratum[-1] == "icebeam" for r in triggered),
        icebeam_carried=sum(r.carried and r.stratum[-1] == "icebeam" for r in triggered),
    )
    for name, k in [("half", .5), ("dev_fit", odds)]:
        delta = [loss(r, k) - loss(r, 1) for r in triggered]
        result[name] = {
            "odds_multiplier": k,
            "mean_p": mean(adjust(r.p, k) for r in triggered),
            "delta_nll": estimate(triggered, delta),
            # Diagnostic only: how biased would scoring final reveals as ownership be?
            "delta_nll_if_unseen_scored_absent": mean(
                loss(r, k, reveal_only=True) - loss(r, 1, reveal_only=True) for r in triggered
            ),
            "delta_brier": estimate(triggered, [
                (adjust(r.p, k) - r.carried)**2 - (r.p - r.carried)**2 for r in triggered]),
            "delta_nll_all": sum(delta) / len(rows)}
    return result


def probe(root):
    """Equal weights for the two non-Ice Beam alternatives, paired by seed."""
    targets = defaultdict(list)
    for path in sorted(root.glob("*.json")):
        record = json.loads(path.read_text())
        assert record["id"] == int(path.stem)
        targets[record["target"]].append(record["arms"])
    result = {}
    for target, arms in targets.items():
        delta = [a["Ice Beam"]["surf"] - (a["Toxic"]["surf"] + a["Roar"]["surf"]) / 2
                 for a in arms]
        interval = None
        if len(arms) > 1:
            half = 1.96 * stdev(delta) / math.sqrt(len(arms))
            interval = [mean(delta) - half, mean(delta) + half]
        counts = {k: sum(a[k]["surf"] for a in arms) for k in arms[0]}
        denom = (counts["Toxic"] + counts["Roar"]) / 2
        result[target] = {
            "pairs": len(arms), "observed_surf": counts,
            "selected_surf": {k: sum(a[k]["choice"] == "move surf" for a in arms)
                              for k in arms[0]},
            "likelihood_ratio": counts["Ice Beam"] / denom if denom else None,
            "delta": mean(delta), "ci95": interval,
        }
    return result


def main():
    root = Path(sys.argv[1])
    paths = sorted(root.glob("result*.jsonl"))
    if (root / "pbs.jsonl").exists():
        paths.append(root / "pbs.jsonl")
    prior = Prior()
    rows, counts = load(paths, prior)
    odds = fit_odds([r for r in rows["blind_dev"] if r.trigger])
    report = {
        "fold_teams": Counter(map(fold, prior.signatures.values())),
        "fold_shells": Counter(map(fold, set(prior.signatures.values()))),
        "coverage": counts,
        "metrics": {d: evaluate(rr, odds) for d, rr in rows.items()},
        "probe": probe(root / "probe"),
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({d: m.get("dev_fit", {}).get("delta_nll")
                      for d, m in report["metrics"].items()}))


if __name__ == "__main__":
    main()
