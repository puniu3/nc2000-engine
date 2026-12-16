"""Gen 2 directional calibration diagnostic. Run from the engine root.

Collect independent canary_collect games with distinct IDs via barn, join their
JSON objects with newlines, and run the leaf_canary example on this JSONL.
Usage: python3 tools/leaf_canary.py SCORED.jsonl REPORT.json
Fit only on ps-human. Evaluate frozen corrections on disjoint six-species
rosters (ps-v5 and castle-v5). Also cross-fit inside ps-human with both
rosters of every validation game excluded from that fold's training pool.
The optional ps-leech sample conditions both teams on carrying Leech Seed.
Its first one-sided occurrence per game is the targeted check.
Negative loss deltas favor the probe. No outputs are loaded by the agent.
"""
import json
import os
import sys
from pathlib import Path

for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def loss(z, y):
    return np.logaddexp(0., z) - y * z


def slope(z, y):
    """Fit a single logit multiplier. A value below one indicates overconfidence."""
    if not z.any():
        return None
    lo, hi = -3., 5.
    for _ in range(32):
        a = (lo + hi) / 2
        if (sigmoid(a * z) - y) @ z > 0:
            hi = a
        else:
            lo = a
    return a


def estimate(values, ids):
    """Decision-weighted mean with a game-clustered sandwich standard error."""
    avg = float(values.mean())
    game, inv = np.unique(ids, return_inverse=True)
    n = len(game)
    totals = np.bincount(inv.ravel(), weights=values - avg)
    se = float(np.linalg.norm(totals) * np.sqrt(n / (n - 1)) / len(ids)) if n > 1 else None
    if se is not None and se <= 8 * np.finfo(float).eps * np.max(np.abs(values)):
        se = 0.  # Roundoff on a constant sample cannot support inference.
    per_game = totals / np.bincount(inv.ravel()) + avg
    return dict(mean=avg, se=se, t=avg / se if se else None, games=n, rows=len(ids),
                game_mean=float(per_game.mean()))


def mlp(x, z, y, train, n_pov=None, *, trace=None):
    """Regularized logit-offset NN. Leaf = z + g_odd(diff) + z * g_phase(phase).

    Four tanh units per branch plus linear skips. The odd head has no biases.
    For the root all eight units may also see self-perspective variables.
    """
    x = np.clip(x / np.maximum(.25, np.sqrt((x[train] ** 2).mean(0))), -4., 4.)
    # A connection never activated during fitting would carry random weights
    # into validation. Suppress such features independently in every fold.
    x[:, ~x[train].any(axis=0)] = 0.
    d = x.shape[1]
    mask = np.ones((d, 8))
    linear = x.copy()
    gate = np.ones((len(z), 8))
    if n_pov is not None:
        mask[:n_pov, 4:] = mask[n_pov:, :4] = 0.
        linear[:, n_pov:] *= z[:, None]
        gate[:, 4:] = z[:, None]
    a, b, scale = x[train], linear[train], gate[train]
    rng = np.random.default_rng(21743)
    params = [np.zeros(d), mask * rng.normal(0., .35 / np.sqrt(d), (d, 8)), np.zeros(8)]
    m = [np.zeros_like(w) for w in params]
    v = [np.zeros_like(w) for w in params]
    for k in range(1, 61):
        beta, w, out = params
        h = np.tanh(a @ w)
        err = (sigmoid(z[train] + b @ beta + (h * scale) @ out) - y[train]) / len(a)
        back = (1 - h*h) * out * scale * err[:, None]
        grads = [b.T @ err, (a.T @ back) * mask, (h * scale).T @ err]
        for j, (p, grad, decay) in enumerate(zip(params, grads, (.08, .01, .04))):
            grad += decay * p
            m[j] = .9 * m[j] + .1 * grad
            v[j] = .999 * v[j] + .001 * grad**2
            p -= .012 * (m[j] / (1 - .9**k)) / (np.sqrt(v[j] / (1 - .999**k)) + 1e-8)
    beta, w, out = params
    # Straight-line integrated gradients from zero at fixed leaf logit.
    # Sum of all signed contributions equals the learned logit correction.
    u = x @ w
    if trace is not None:
        trace.update(x=x, linear=linear, gate=gate, beta=beta, w=w, out=out, u=u)
    ratio = np.divide(np.tanh(u), u, out=np.ones_like(u), where=u != 0.)
    parts = linear * beta + x * ((ratio * gate * out) @ w.T)
    return z + (linear @ beta + (np.tanh(u) * gate) @ out), parts


def score_features(z, y, ids, columns, *, material=True):
    """Efficient scores after profiling out logit scale and optionally material."""
    base = np.column_stack([z, columns["alive"]]) if material and "alive" in columns else z[:, None]
    # Bound Newton steps in comparable units even for near-neutral predictions.
    rms = np.minimum(1., np.sqrt((base * base).mean(0)))
    rms[rms == 0] = 1.
    base = base / rms
    coef = np.zeros(base.shape[1])
    coef[0] = rms[0]
    for _ in range(40):
        p = sigmoid(base @ coef)
        weighted = base.T * (p * (1 - p))
        hess = weighted @ base
        step = np.linalg.lstsq(hess, base.T @ (y - p), rcond=None)[0]
        if np.linalg.norm(step) < 1.e-8:
            break
        coef += step / max(1., np.linalg.norm(step))
    else:
        return {}  # No finite nuisance fit, e.g. a separated sample.
    scores = {}
    for name, feature in columns.items():
        support = int(np.unique(ids[feature != 0]).size)
        if support < 15 or (material and name == "alive"):
            continue
        adjusted = feature - base @ np.linalg.lstsq(hess, weighted @ feature, rcond=None)[0]
        if np.linalg.norm(adjusted) < 1.e-8:
            continue
        r = estimate((y - p) * adjusted, ids)
        if r["t"] is not None:
            scores[name] = dict(r, support=support)
    return dict(sorted(scores.items(), key=lambda kv: -abs(kv[1]["t"])))


def first_ko(rows, use, y, p, preds):
    """First one-sided 3-to-2 KO. Follow the original loser through replacement.

    A replacement can immediately force the other player to replace a Pokémon.
    Keep those rows, preserving the original perspective throughout.
    """
    pairs = []
    seen = set()
    for i in np.flatnonzero(use):
        g, f = rows[i]
        if g["id"] in seen or not f["switch"] or sum(s["alive"] for s in f["sides"]) != 5:
            continue
        sign = int(f["sides"][0]["fainted_active"]) - int(f["sides"][1]["fainted_active"])
        if not sign or i + 1 == len(rows):
            continue
        seen.add(g["id"])
        nxt, post = rows[i + 1]
        if nxt is not g or post["round"] != f["round"] + 1:
            continue
        pairs.append((g["id"], sign * (p[i] - .5), sign * (p[i + 1] - .5),
                      sign * (y[i] - .5), sign * (sigmoid(preds[i]) - p[i])))
    if not pairs:
        return None
    groups, before, after, actual, shift = zip(*pairs)
    ids = np.asarray(groups, dtype=np.uint64)
    before, after, actual, shift = map(np.asarray, (before, after, actual, shift))
    residual = actual - before
    return dict(leaf=float(.5 + before.mean()), next_leaf=float(.5 + after.mean()),
                actual=float(.5 + actual.mean()), nn_shift=estimate(shift, ids),
                alignment=estimate(residual * shift, ids),
                centered=estimate((residual - residual.mean()) * (shift - shift.mean()), ids),
                residual=estimate(residual, ids), next_residual=estimate(actual - after, ids))


def tails(offset, error, ids):
    """Observed signed residuals in the bottom and top 5% of predicted offsets."""
    if offset.min() == offset.max():
        return {}
    # Break ties independently of the labels and game order.
    order = np.lexsort((np.random.default_rng(263).random(len(offset)), offset))
    n = int(np.ceil(.05 * len(offset)))
    return {label: estimate(error[idx], ids[idx])
            for label, idx in [("low", order[:n]), ("high", order[-n:])]}


def directions(z, target, ids, columns, parts, n_pov):
    """A positive alignment score means the NN predicted the direction of error.

    Fit on other games only. Conditional signs refer to the side with more
    of the feature. For phase terms, positive means sharpen the favorite.
    """
    resid = target - sigmoid(z)
    prediction = sigmoid(z + parts.sum(1)) - sigmoid(z)
    effects = dict(zip(columns, parts.T))
    effects.update(total=parts.sum(1), pov=parts[:, :n_pov].sum(1), phase=parts[:, n_pov:].sum(1))
    # Use the original material difference as nuisance even if its learned
    # effect is small. Do not test the material term against itself.
    partial = score_features(z, target, ids, dict(effects, alive=columns["alive"]))
    alarms = {}
    for name, offset in effects.items():
        on = np.abs(offset) > 1.e-9
        if np.unique(ids[on]).size < 15:
            continue
        aligned = estimate(offset * resid, ids)
        r = dict(t=aligned["t"], partial_t=partial.get(name, {}).get("t"),
                 sign=estimate(np.sign(offset[on]) * resid[on], ids[on]))
        if name in columns:
            sense = np.sign(columns[name][on])
            oriented = sense * offset[on]
            r.update(up=float(np.mean(oriented > 0)), logit=float(oriented.mean()),
                     full_shift=float((sense * prediction[on]).mean()),
                     observed=float((sense * resid[on]).mean()))
        else:
            r["tails"] = tails(offset, resid, ids)
        alarms[name] = r
    return alarms


def event_errors(feature, error, ids):
    """Positive means the leaf underrated the side with the condition.

    Keep sparse events visible, including cohorts below the score scan's
    support threshold. The first occurrence avoids weighting by persistence.
    """
    use = feature != 0
    if not use.any():
        return None
    vals = np.sign(feature[use]) * error[use]
    groups, first, inv = np.unique(ids[use], return_index=True, return_inverse=True)
    inv = inv.ravel()
    means = np.bincount(inv, weights=vals) / np.bincount(inv)
    return dict(all=estimate(vals, ids[use]), first=estimate(vals[first], groups),
                per_game=estimate(means, groups))


def human_crossfit(games, ids, x, z, y, null, cols, n_pov):
    """Descriptive out-of-fold check on diverse teams. Folds share training games."""
    rosters = {g["id"]: {tuple(sorted(s)) for s in g["shells"]} for g in games if g["dev"]}
    groups = np.unique(ids)
    if len(groups) < 10:
        return None
    main, control = np.empty_like(x), np.empty_like(x)
    counts = []
    for test in np.array_split(np.random.default_rng(1297).permutation(groups), 5):
        excluded = set().union(*(rosters[i] for i in test))
        keep = [i for i in groups if rosters[i].isdisjoint(excluded)]
        if not keep:
            return None
        counts.append(dict(fit=len(keep), eval=len(test)))
        valid, fit = np.isin(ids, test), np.isin(ids, keep)
        for target, output in [(y, main), (null, control)]:
            _, parts = mlp(x, z, target, fit, n_pov)
            output[valid] = parts[valid]
    return dict(folds=counts, nn=estimate(loss(z + main.sum(1), y) - loss(z, y), ids),
                directions=directions(z, y, ids, cols, main, n_pov),
                null_directions=directions(z, null, ids, cols, control, n_pov))


def probe(games, kind, *, through80=False, draw80=False, unit_trace=None):
    leaf = kind == "v"
    rows = [(g, f) for g in games for f in g["frames"]
            if f[kind] is not None and (not (through80 or draw80) or f["turn"] <= 80)]
    if {g["arm"] for g, _ in rows} != {g["arm"] for g in games}:
        raise ValueError(f"missing usable {kind} frames for an entire cohort")
    ids = np.array([g["id"] for g, _ in rows], dtype=np.uint64)
    arm = np.array([g["arm"] for g, _ in rows])
    y = np.array([.5 if draw80 and g["turn"] > 80 else g["y"] for g, _ in rows])
    p = np.array([f[kind] for _, f in rows])
    turn = np.array([f["turn"] for _, f in rows])
    swap = np.array([f["switch"] for _, f in rows])
    keys = list(rows[0][1]["sides"][0])
    sides = np.array([[[s[k] for k in keys] for s in f["sides"]] for _, f in rows], dtype=float)
    diff = dict(zip(keys, (sides[:, 0] - sides[:, 1]).T))
    sums = dict(zip(keys, sides.sum(axis=1).T))
    diff["team_hp"] /= 100.
    diff["active_hp"] /= 100.
    phase = {"alive": sums["alive"] - 5, "turn": np.log1p(turn) - 2,
             "revealed": sums["seen"] - 4, "moves": sums["moves"] / 6 - 1,
             "switch": swap.astype(float)}
    masks = {"3v3": sums["alive"] == 6, "3v2": sums["alive"] == 5,
             "four_alive": sums["alive"] == 4, "switch": swap, "move": ~swap,
             "opening": turn == 1, "both_shown": sums["seen"] == 6,
             "hidden": sums["seen"] < 6}
    mirror = {}
    if not leaf:
        for cohort in sorted(set(arm)):
            mirror[cohort] = {}
            for k, mask in dict(all=np.ones_like(swap), **masks).items():
                idx = (arm == cohort) & mask
                if idx.any():
                    mirror[cohort][k] = estimate(p[idx].sum(axis=1) - 1, ids[idx])
        # Both root estimates are own-side values. Retain the pair in one cluster.
        ids, arm = np.tile(ids, 2), np.tile(arm, 2)
        y, p = np.r_[y, 1 - y], p.T.ravel()
        diff = {k: np.r_[v, -v] for k, v in diff.items()}
        phase = {k: np.tile(v, 2) for k, v in phase.items()}
        masks = {k: np.tile(v, 2) for k, v in masks.items()}
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError(f"invalid {kind} probabilities")
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    train = arm == "ps-human"
    columns = dict(diff, **{k + "*z": v*z for k, v in phase.items()})
    if leaf:
        columns["z"] = z
        x = np.column_stack([*diff.values(), *phase.values(), np.ones_like(z)])
    else:
        columns.update({"self": np.ones_like(z), **{"self_" + k: v for k, v in phase.items()}})
        x = np.column_stack([z, *columns.values()])
    n_pov = len(diff) if leaf else None
    preds, parts = mlp(x, z, y, train, n_pov, trace=unit_trace)
    scale = slope(z[train], y[train])
    temp = (1. if scale is None else scale) * z
    # Null with a shared uniform per game, antithetic across seats. Root
    # probabilities need not sum to one, so these are marginal nulls only.
    rng = np.random.default_rng(70419)
    groups, ix = np.unique(ids, return_inverse=True)
    u = rng.random(len(groups))[ix.ravel()]
    if not leaf:
        u[len(u)//2:] = 1 - u[len(u)//2:]
    null = (u < p).astype(float)
    null_trace = {} if unit_trace is not None else None
    null_pred, control = mlp(x, z, null, train, n_pov, trace=null_trace)
    if unit_trace is not None:
        names = [*diff, *("phase_" + k for k in phase), "constant"] if leaf else ["z", *columns]
        unit_trace.update(names=np.asarray(names), z=z, y=y, ids=ids, arm=arm, train=train,
                          rounds=np.array([f["round"] for _, f in rows] * (1 if leaf else 2)),
                          preds=preds, null=null, null_pred=null_pred,
                          null_u=null_trace["u"], null_out=null_trace["out"])
    results = {}
    for cohort in sorted(set(arm)):
        idx = arm == cohort
        metrics = dict(games=int(np.unique(ids[idx]).size), rows=int(idx.sum()),
                       bce=float(loss(z[idx], y[idx]).mean()), slope=slope(z[idx], y[idx]))
        if cohort != "ps-human":
            for name, prediction in [("nn", preds), ("temp", temp)]:
                metrics[name] = estimate(loss(prediction[idx], y[idx]) - loss(z[idx], y[idx]), ids[idx])
            metrics["null"] = estimate(loss(null_pred[idx], null[idx]) - loss(z[idx], null[idx]), ids[idx])
            metrics["tails"] = tails(preds[idx] - z[idx], y[idx] - p[idx], ids[idx])
        metrics["phase"] = {}
        for label, subset in masks.items():
            m = idx & subset
            if m.any():
                metrics["phase"][label] = dict(slope=slope(z[m], y[m]),
                    score=estimate((y[m] - p[m])*z[m], ids[m]))
        cols = {k: v[idx] for k, v in columns.items()}
        metrics["scores"] = score_features(z[idx], y[idx], ids[idx], cols)
        metrics["null_scores"] = score_features(z[idx], null[idx], ids[idx], cols)
        if leaf:
            sensitivity = [(g["id"], f["seed_effect"]) for g, f in rows
                           if g["arm"] == cohort and f.get("seed_effect") is not None]
            if sensitivity:
                game_ids, flags = zip(*sensitivity)
                metrics["seed_effect"] = {}
                for key in flags[0]:
                    vals = np.array([f[key] for f in flags])
                    metrics["seed_effect"][key] = dict(
                        estimate(vals, np.asarray(game_ids, dtype=np.uint64)), identical=int((vals == 0).sum()))
            metrics["events"] = {
                key: event_errors(cols[key], y[idx] - p[idx], ids[idx])
                for key in ("seeded", "confused", "slp_active", "fainted_active", "spikes")
            }
            if cohort == "ps-human":
                metrics["train_bce"] = float(loss(preds[idx], y[idx]).mean())
                metrics["crossfit"] = human_crossfit(
                    games, ids[idx], x[idx], z[idx], y[idx], null[idx], cols, n_pov)
            else:
                metrics["first_ko"] = first_ko(rows, idx, y, p, preds)
                metrics["null_first_ko"] = first_ko(rows, idx, null, p, null_pred)
                metrics["directions"] = directions(z[idx], y[idx], ids[idx], cols, parts[idx], n_pov)
                metrics["null_directions"] = directions(
                    z[idx], null[idx], ids[idx], cols, control[idx], n_pov)
                # Isolate the adjudication effect at fixed support AND fixed fit.
                if not (through80 or draw80):
                    long_game = np.array([g["turn"] > 80 for g, _ in rows])
                    early = idx & (turn <= 80)
                    if (long_game & early).any():
                        inputs = {k: v[early] for k, v in columns.items()}
                        labels = np.where(long_game, .5, y)
                        metrics["fixed_nn_80"] = {
                            name: directions(z[early], result[early], ids[early], inputs,
                                             parts[early], n_pov)
                            for name, result in [("terminal", y), ("draw", labels)]
                        }
            metrics["scale_only_scores"] = score_features(z[idx], y[idx], ids[idx], cols,
                                                         material=False)
        else:
            metrics["mirror"] = mirror[cohort]
        results[cohort] = metrics
    if leaf:
        # Descriptive, post-hoc mixture of validation cohorts. Individual
        # cohorts above retain their own population and ruleset.
        results["held_out_ko"] = dict(first_ko=first_ko(rows, ~train, y, p, preds),
                                      null_first_ko=first_ko(rows, ~train, null, p, null_pred))
    return results


def validate(data):
    arms = {g["arm"] for g in data}
    if not {"ps-human", "ps-v5"} <= arms <= {"ps-human", "ps-v5", "castle-v5", "ps-leech"}:
        raise ValueError("expected ps-human, ps-v5 and optionally castle-v5 and ps-leech")
    if len({g["id"] for g in data}) != len(data):
        raise ValueError("duplicate game ID")
    if any(len(g["seeds"]) != 2 for g in data) or len({s for g in data for s in g["seeds"]}) != 2 * len(data):
        raise ValueError("expected distinct player seeds")
    if any(isinstance(g["y"], bool) or g["y"] not in (0, .5, 1) for g in data):
        raise ValueError("unresolved games")
    if len({(g["preview"], g["cap"], g["c"], g["prior_n"]) for g in data}) != 1:
        raise ValueError("mixed search settings")
    if len({g["epoch"] for g in data if g["arm"].startswith("ps-")}) != 1:
        raise ValueError("mixed PS policies")
    for g in data:
        rules = "castle-free" if g["arm"] == "castle-v5" else "gen2stadium2"
        if g["rules"] != rules or g["dev"] != (g["arm"] == "ps-human"):
            raise ValueError(f"inconsistent cohort for game {g['id']}")
    train = {tuple(sorted(s)) for g in data if g["dev"] for s in g["shells"]}
    hold = {tuple(sorted(s)) for g in data if not g["dev"] for s in g["shells"]}
    if not train.isdisjoint(hold):
        raise ValueError("six-species roster overlap between fit and evaluation")
    initial = {tuple(sorted(s)) for g in data if g["arm"] != "ps-leech" for s in g["shells"]}
    if any(tuple(sorted(s)) in initial for g in data if g["arm"] == "ps-leech" for s in g["shells"]):
        raise ValueError("targeted validation roster already seen in initial sample")
    info = {}
    for cohort in sorted(arms):
        games = [g for g in data if g["arm"] == cohort]
        if len({g["epoch"] for g in games}) != 1:
            raise ValueError(f"mixed policies for {cohort}")
        keys = ("epoch", "rules", "preview", "cap", "c", "prior_n")
        info[cohort] = dict(games=len(games), conditions={k: games[0][k] for k in keys},
                            after80=sum(g["turn"] > 80 for g in games),
                            unsupported=sum(g["unsupported"] for g in games),
                            shells=len({tuple(sorted(s)) for g in games for s in g["shells"]}))
    return info


def main():
    data = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    info = validate(data)
    results = {"info": info, "leaf": probe(data, "v"), "root": probe(data, "q")}
    if any(g["turn"] > 80 for g in data):
        # Counterfactual scoring only. The agents did not plan for a draw.
        for name, kind in [("leaf", "v"), ("root", "q")]:
            results["pre80_" + name] = probe(data, kind, through80=True)
            results["draw80_" + name] = probe(data, kind, draw80=True)
    Path(sys.argv[2]).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"games": len(data), "report": sys.argv[2]}))


if __name__ == "__main__":
    main()
