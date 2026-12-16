"""Audit the Gen 2 rule leaves against blind game outcomes.

Run the leaf_canary example with --rules over the same raw games as the
ordinary canary. Concatenate the scored JSONL shards, then run
python3 tools/rule_canary.py SCORED.jsonl REPORT.json

Fit separate public-feature probes by leaf and material regime. Hidden
mechanics, synthetic edits and evaluator branch choices are only inspected
after fitting. Slices chosen after inspection are descriptive diagnostics.
"""
import json
import sys
from pathlib import Path

import leaf_canary as lc
import numpy as np
from canary_neurons import canary, differences


def sample(games, key, low, high):
    """Retain forced replacements and the original game-level split."""
    subset = []
    for g in games:
        frames = []
        for f in g["frames"]:
            if not low <= sum(s["alive"] for s in f["sides"]) <= high or f["v"] is None:
                continue
            if "base" not in f:
                raise ValueError("missing --rules trace")
            # Only pass actual public inputs, the baseline and the real result
            # to the probe. Never add a counterfactual as a training row.
            frames.append(dict(f, v=f["base"][key]))
        subset.append(dict(g, frames=frames))
    return subset


def audit_races(rows, t):
    """Condition 1v1 residuals on the observed branch, once per game as well."""
    races = [f["base"].get("races") for _, f in rows]
    direct = np.array([r is not None for r in races])
    if not np.array_equal(direct, [not f["switch"] for _, f in rows]):
        raise ValueError("missing direct race diagnostics")
    retained = np.array([bool(r and r["retained"]) for r in races])
    opposite = np.array([bool(r and r["old"] * r["coupled"] < 0) for r in races])
    alt = np.array([r["use_coupled"] if r else .5 for r in races])
    ids, z, y = t["ids"], t["z"], t["y"]
    p, correction = lc.sigmoid(z), t["preds"] - z
    null_correction = t["null_pred"] - z
    favorite = np.sign(z)
    valid = ~t["train"]
    phases = t["logit_effect"][:, 4:]
    alt = np.where(retained, np.clip(alt, 1.e-6, 1 - 1.e-6), p)
    bce = np.where(retained, lc.loss(np.log(alt / (1 - alt)), y) - lc.loss(z, y), 0.)

    def stats(ii):
        s = favorite[ii]
        actual = .5 + s * (y[ii] - .5)
        return dict(
            favorite_p=float((.5 + s * (p[ii] - .5)).mean()),
            actual=lc.estimate(actual, ids[ii]),
            coupled_p=float((.5 + s * (alt[ii] - .5)).mean()),
            coupled_minus_base_bce=lc.estimate(bce[ii], ids[ii]),
            nn_down=int((s * correction[ii] < 0).sum()),
            phase_all_down=int((s[:, None] * phases[ii] < 0).all(1).sum()),
            alignment=lc.estimate(correction[ii] * (y[ii] - p[ii]), ids[ii]),
            null_alignment=lc.estimate(null_correction[ii] * (t["null"][ii] - p[ii]), ids[ii]),
            max_game_turn=max(rows[i][0]["turn"] for i in ii))

    report = {}
    for group, mask in {"held_out": valid, **{a: t["arm"] == a for a in np.unique(t["arm"])}}.items():
        report[group] = {}
        for key, gate in [("opposite_old", opposite & retained),
                          ("opposite_coupled", opposite & ~retained),
                          ("other", direct & ~opposite), ("direct", direct)]:
            ii = np.flatnonzero(mask & gate)
            if not len(ii):
                continue
            first = ii[np.unique(ids[ii], return_index=True)[1]]
            report[group][key] = dict(all=stats(ii), first=stats(first))
    examples = []
    for i in np.flatnonzero(valid & opposite & retained):
        g, f = rows[i]
        # Separate each tanh unit's contribution into an exact sum over input
        # features. This includes saturation, unlike ranking the raw weights.
        u = t["u"][i, :4]
        gain = t["out"][:4] * np.divide(np.tanh(u), u, out=np.ones_like(u), where=u != 0)
        by_input = t["x"][i, :, None] * t["w"][:, :4] * gain
        if not np.allclose(by_input.sum(0), t["logit_effect"][i, :4], atol=1.e-10, rtol=0):
            raise ValueError("race attribution mismatch")
        drivers = {k: v.tolist() for k, v in zip(t["names"], by_input) if v.any()}
        examples.append(dict(id=g["id"], turn=f["turn"], arm=g["arm"], y=float(y[i]),
                             p=f["v"], races=races[i], canary=float(lc.sigmoid(t["preds"][i])),
                             hidden=t["logit_effect"][i].tolist(), drivers=drivers,
                             without_leftovers=f["base"]["without_leftovers"]))
    report["examples"] = examples
    return report


def audit_item(rows, t):
    """Test the public Leftovers differential and separately remove the item."""
    ids, z, y = t["ids"], t["z"], t["y"]
    side = np.sign(differences(rows, "leftovers"))
    valid = ~t["train"]
    switch = np.array([f["switch"] for _, f in rows])
    p = lc.sigmoid(z)
    cols = {k: differences(rows, k) for k in rows[0][1]["sides"][0]}
    result = {}
    for key, mask in {"held_out": valid, "direct": valid & ~switch,
                      "untargeted": valid & (t["arm"] != "ps-leech"),
                      **{a: t["arm"] == a for a in np.unique(t["arm"])}}.items():
        ii = np.flatnonzero(mask & (side != 0))
        if not len(ii):
            continue
        s = side[ii]
        scores = lc.score_features(z[mask], y[mask], ids[mask], {k: v[mask] for k, v in cols.items()})
        edits = []
        for i in ii:
            g, f = rows[i]
            own = int(side[i] < 0)
            b = f["base"]
            for e in b["without_leftovers"]:
                # Only use boards where every removed item on this side
                # was already known to the opponent.
                if e["side"] == own and e["count"] == f["sides"][own]["leftovers"]:
                    edits.append(dict(id=g["id"], turn=f["turn"],
                                      delta=side[i] * (b["hand"] - e["hand"]),
                                      no_race=side[i] * (b["no_race"] - e["no_race"])))
        r = dict(forecast=float((.5 + s * (p[ii] - .5)).mean()),
                 outcome=float((.5 + s * (y[ii] - .5)).mean()),
                 residual=lc.event_errors(side[mask], (y - p)[mask], ids[mask]),
                 partial=scores.get("leftovers"))
        if edits:
            delta = np.array([e["delta"] for e in edits])
            r["edited"] = dict(rows=len(edits), games=len({e["id"] for e in edits}),
                               mean=float(delta.mean()), zero=int((abs(delta) < 1.e-9).sum()),
                               no_race_zero=sum(bool(abs(e["no_race"]) < 1.e-9) for e in edits),
                               negative=[e for e in edits if e["delta"] < -1.e-9])
        result[key] = r
    return result


def audit_monotonicity(rows, key):
    checks = {}
    for g, f in rows:
        if g["dev"]:
            continue
        for c in f["base"].get("checks", []):
            s = (1 - 2 * c["side"]) * np.sign(c["level"])
            delta = s * (f["v"] - c[key])
            checks.setdefault(c["name"], []).append(dict(
                delta=float(delta), id=g["id"], turn=f["turn"], side=c["side"], level=c["level"],
                original=f["v"], edited=c[key], before=f["base"].get("races"), after=c.get("races")))
    return {k: dict(rows=len(v), games=len({e["id"] for e in v}),
                    negative=sum(e["delta"] < -1.e-9 for e in v),
                    zero=sum(abs(e["delta"]) < 1.e-9 for e in v),
                    minimum=min(v, key=lambda e: e["delta"])) for k, v in checks.items()}


def diagnose(games, key, low, high):
    subset = sample(games, key, low, high)
    rows = [(g, f) for g in subset for f in g["frames"]]
    trace = {}
    metrics = lc.probe(subset, "v", unit_trace=trace)
    events = {k: np.sign(differences(rows, k)) for k in
              ("leftovers", "rest", "atk", "def", "reflect", "light_screen", "spikes", "seeded")}
    units = canary(rows, trace, events)
    report = dict(metrics=metrics, canary=units, monotonicity=audit_monotonicity(rows, key))
    if high <= 3:
        report["leftovers"] = audit_item(rows, trace)
    if high == 2:
        report["race"] = audit_races(rows, trace)
        # Sensitivity only. The players did not plan around an 80-turn draw.
        if any(g["turn"] > 80 for g in subset):
            short = [(g, f) for g, f in rows if f["turn"] <= 80]
            alternate = {}
            lc.probe(subset, "v", draw80=True, unit_trace=alternate)
            alternate["logit_effect"] = np.tanh(alternate["u"]) * alternate["gate"] * alternate["out"]
            report["race_draw80"] = audit_races(short, alternate)
    return report


def main(source, output):
    games = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    report = dict(info=lc.validate(games))
    for name, key, low, high in [
        ("linear192", "linear", 4, 6), ("linear_patch", "patched", 4, 6),
        ("hand_early", "hand", 4, 6), ("hand_2v1", "hand", 3, 3), ("hand_1v1", "hand", 2, 2)
    ]:
        report[name] = diagnose(games, key, low, high)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(games=len(games), output=str(output))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
