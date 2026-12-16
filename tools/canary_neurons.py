"""Inspect the fitted Gen 2 canary and frozen CF-V_net on the same replays.

Run the leaf_canary Rust example with --trace-leaf on each replay shard.
Concatenate the JSONL files, then run this script with INPUT.jsonl OUTPUT_DIR.
The NPZ contains private board inputs and activations, for diagnostics only.
Indices are zero-based, using the original uncompressed production weights.
"""
import json
import sys
from pathlib import Path

import leaf_canary as lc
import numpy as np


def differences(rows, key):
    return np.array([int(f["sides"][0][key]) - int(f["sides"][1][key]) for _, f in rows])


def ranking(vec, names=None, count=6):
    return {str(i if names is None else names[i]): float(vec[i])
            for i in np.argsort(-abs(vec))[:count] if abs(vec[i]) > 1.e-10}


def signed(values, sides):
    """Per-column means from the perspective of the side with the event."""
    if not len(sides) or sides.shape != (len(values),) or not np.all(abs(sides) == 1):
        raise ValueError("expected a side (+1 or -1) for each event")
    return np.mean(values.T * sides, axis=-1)


def peaks(rows, values, mask, inputs, weights, names):
    """Keep at most one extreme activation per game."""
    if not np.isfinite(values).all():
        raise ValueError("non-finite unit activation")
    examples = []
    used = set()
    for i in np.argsort(-abs(values)):
        game, frame = rows[i]
        if not mask[i] or game["id"] in used:
            continue
        used.add(game["id"])
        examples.append(dict(id=game["id"], turn=frame["turn"], round=frame["round"],
                             activation=float(values[i]), leaf=frame["v"], result=game["y"],
                             inputs=ranking(inputs[i] * weights, names)))
        if len(examples) == 5:
            break
    return examples


def canary(rows, fit, events):
    h = np.tanh(fit["u"])
    effect = h * fit["gate"] * fit["out"]
    null_effect = np.tanh(fit["null_u"]) * fit["gate"] * fit["null_out"]
    skips = fit["linear"] * fit["beta"]
    pred, z, y, ids = (fit[k] for k in ("preds", "z", "y", "ids"))
    discrepancy = np.max(abs(pred - z - skips.sum(1) - effect.sum(1)))
    if not np.isfinite(discrepancy) or discrepancy > 1.e-10:
        raise ValueError("canary trace does not reconstruct the trained model")
    valid = ~fit["train"]
    if not valid.any():
        raise ValueError("need held-out canary positions")
    # For a zero-bias tanh unit, the integrated gradient along the ray from
    # zero is w * tanh(u)/u. Apply it per position before averaging drivers.
    slope = np.divide(h, fit["u"], out=np.ones_like(h), where=fit["u"] != 0.)
    supported = fit["x"][fit["train"]].any(0)
    groups = {"held_out": valid, **{a: fit["arm"] == a for a in np.unique(fit["arm"])}}
    spectrum = np.linalg.svd(effect[valid, :4], compute_uv=False)**2
    report = dict(reconstruction_max=float(discrepancy),
                  pov_energy=(spectrum / spectrum.sum()).tolist() if spectrum.sum() else None,
                  units={}, conditions={}, ablation={}, input_changes={})
    if np.all(effect[valid].std(0) > 0):
        report["correlations"] = np.corrcoef(effect[valid].T).tolist()
    for i in range(h.shape[1]):
        unit = dict(out=float(fit["out"][i]), weights=ranking(fit["w"][:, i] * supported, fit["names"]),
                    peaks=peaks(rows, h[:, i], valid, fit["x"], fit["w"][:, i], fit["names"]))
        for key, use in groups.items():
            delta = effect[use, i]
            err = y[use] - lc.sigmoid(z[use])
            null_err = fit["null"][use] - lc.sigmoid(z[use])
            unit[key] = dict(sd=float(h[use, i].std()), mean_abs_logit=float(abs(delta).mean()),
                             positive=float(np.mean(delta > 0)),
                             alignment=lc.estimate(delta * err, ids[use]),
                             null_alignment=lc.estimate(null_effect[use, i] * null_err, ids[use]),
                             tails=lc.tails(delta, err, ids[use]))
        report["units"][i] = unit
    blocks = {str(i): v for i, v in enumerate(effect.T)}
    blocks.update(hidden=effect.sum(1), pov=effect[:, :4].sum(1), phase=effect[:, 4:].sum(1),
                  linear=skips.sum(1))
    for name, delta in blocks.items():
        # Positive means switching this path off hurts held-out log loss.
        change = lc.loss(pred - delta, y) - lc.loss(pred, y)
        report["ablation"][name] = {k: lc.estimate(change[m], ids[m]) for k, m in groups.items()}
    for label, sign in events.items():
        if label in fit["names"]:
            # Remove only this observed difference, keeping the baseline logit
            # and every other input fixed. This measures model sensitivity.
            col = list(fit["names"]).index(label)
            use = valid & (sign != 0)
            if use.any():
                s = sign[use]
                alt = fit["u"][use] - fit["x"][use, col, None] * fit["w"][col]
                delta = (h[use] - np.tanh(alt)) * fit["gate"][use] * fit["out"]
                aligned = s[:, None] * delta
                report["input_changes"][label] = dict(
                    rows=len(s), games=len(np.unique(ids[use])),
                    mean_logit=aligned.mean(0).tolist(), down=(aligned < 0).sum(0).tolist(),
                    up=(aligned > 0).sum(0).tolist(), skip=float((skips[use, col] * s).mean()))
        report["conditions"][label] = {}
        for key, use in groups.items():
            ii = use & (sign != 0)
            if not ii.any():
                continue
            s = sign[ii]
            terms = np.column_stack([effect[ii], skips[ii].sum(1)])
            probs = lc.sigmoid(pred[ii, None]) - lc.sigmoid(pred[ii, None] - terms)
            pov = terms[:, :4] * s[:, None]
            factors = slope[ii, :4] * fit["out"][:4] * fit["gate"][ii, :4]
            drivers = (fit["x"][ii].T @ (s[:, None] * factors)) * fit["w"][:, :4] / len(s)
            if not np.allclose(drivers.sum(0), pov.mean(0), rtol=0, atol=1.e-10):
                raise ValueError("unit input attribution mismatch")
            report["conditions"][label][key] = dict(
                games=len(np.unique(ids[ii])), rows=int(ii.sum()),
                drivers=[ranking(d, fit["names"]) for d in drivers.T],
                pov_all_down=int((pov < 0).all(1).sum()), pov_all_up=int((pov > 0).all(1).sum()),
                mean_logit_units_then_skip=signed(terms, s).tolist(),
                mean_probability_on_minus_off=signed(probs, s).tolist(),
                fraction_down=np.mean(terms * s[:, None] < 0, axis=0).tolist())
    fit.update(activation=h, logit_effect=effect)
    return report


def relu_pair(shared, diff):
    return np.maximum(np.stack((shared + diff, shared - diff)), 0.)


def output(shared, diff, weights):
    pair = relu_pair(shared, diff)
    return (pair[0] - pair[1]) * weights["out"]


def paths(x, k, side, w, cases=None):
    """Exact raw logit with a channel present minus the logit with it zeroed.

    Split each H2 ReLU change across H1 via its endpoint secant. Each incoming
    preactivation difference gets the same multiplier, so the routes telescope.
    No state transition is implied by this off-manifold intervention.
    """
    x = np.asarray(x, dtype=np.float64)
    before = x.copy()
    before[:, :, k] = 0.

    def layers(inp):
        h = relu_pair((inp[0] + inp[1]) @ w["p1"] + w["b1"], (inp[0] - inp[1]) @ w["m1"])
        a = (h[0] + h[1]) @ w["p2"] + w["b2"]
        b = (h[0] - h[1]) @ w["m2"]
        return h, np.stack((a + b, a - b))

    h, pre = layers(x)
    h0, pre0 = layers(before)
    dh = (h - h0) * side[None, :, None]
    change = np.maximum(pre, 0) - np.maximum(pre0, 0)
    slope = np.divide(change, pre - pre0, out=np.zeros_like(change), where=pre != pre0)
    routes = ((dh[0] + dh[1]).T @ (slope[0] - slope[1]) * w["p2"]
              + (dh[0] - dh[1]).T @ (slope[0] + slope[1]) * w["m2"]) * w["out"] / len(side)
    actual = signed((change[0] - change[1]) * w["out"], side)
    if not np.allclose(routes.sum(0), actual, rtol=0, atol=1.e-9):
        raise ValueError("path decomposition mismatch")
    linear = (x[0, :, k] - x[1, :, k]) * side * w["lin"][k]
    result = dict(rows=len(side), linear=float(linear.mean()), residual=float(actual.sum()),
                  h2=actual.tolist(), h1_to_h2=routes.tolist())
    if cases is not None:
        if h.shape[2] <= 28 or pre.shape[2] <= 8:
            raise ValueError("missing hidden units for the CF-V_net flag interventions")
        contributions = (change[0] - change[1]) * w["out"] * side[:, None]
        net = linear + contributions.sum(1)
        nodes = [f["network"] for _, f in cases]
        delta = np.array([n["z"] - n["clear"]["z"] for n in nodes]) * side
        if not np.allclose(delta, net, atol=2.e-5, rtol=0):
            raise ValueError("flag ablation did not match engine")
        gains = np.array([f["v"] - f["network"]["clear"]["p"] for _, f in cases]) * side
        # The two paths were selected after inspection. This is an attribution
        # check on fixed states, not a validation of a new playing policy.
        result["positive_raw"] = int((delta > 0).sum())
        result["positive_raw_without"] = {
            str(j): int((net - contributions[:, j] > 0).sum()) for j in range(len(actual))}
        result["positive_raw_without_0_8"] = int((net - contributions[:, [0, 8]].sum(1) > 0).sum())
        # Patch only the response of H1[17,28] to this flag at the inputs of
        # H2[2]. Keep every other edge intact, including the linear penalty.
        # Re-apply the ReLU since patching may change which side is active.
        j = [17, 28]
        step = h[:, :, j] - h0[:, :, j]
        shared = step.sum(0) @ w["p2"][j, 2]
        diff = (step[0] - step[1]) @ w["m2"][j, 2]
        patched = np.maximum(pre[:, :, 2] - np.stack([shared + diff, shared - diff]), 0.)
        err = np.maximum(pre[:, :, 2], 0.) - patched
        alt = net - side * (err[0] - err[1]) * w["out"][2]
        result["patch_h1_17_28_into_h2_2"] = dict(
            positive=int((alt > 0).sum()), resolved=int(((net > 0) & (alt <= 0)).sum()),
            new=int(((net <= 0) & (alt > 0)).sum()))
        # A large contribution common to all states can mask which units
        # distinguish reversals. Orient the activations by the afflicted side.
        own = (side < 0).astype(int)
        idx = np.arange(len(side))
        arm = np.array([g["arm"] for g, _ in cases])
        turns = np.array([f["turn"] for _, f in cases])
        ids = np.array([g["id"] for g, _ in cases], dtype=np.uint64)
        result["by_group"] = {}
        for label, use in {"through80": turns <= 80, "after80": turns > 80,
                           **{a: arm == a for a in np.unique(arm)}}.items():
            flipped = use & (gains > 0)
            result["by_group"][label] = dict(
                rows=int(use.sum()), games=len(np.unique(ids[use])),
                positive=int(flipped.sum()), positive_games=len(np.unique(ids[flipped])))
        for label, use in [("reversed", gains > 0), ("other", gains <= 0)]:
            if not use.any():
                continue
            result[label] = dict(
                rows=int(use.sum()), games=len(np.unique(ids[use])),
                own_active=(pre[own, idx][use] > 0).sum(0).tolist(),
                opp_active=(pre[1-own, idx][use] > 0).sum(0).tolist(),
                opp_active_cleared=(pre0[1-own, idx][use] > 0).sum(0).tolist(),
                h2=contributions[use].mean(0).tolist(),
                h1_to_h2=paths(x[:, use], k, side[use], w)["h1_to_h2"])
        examples = []
        for i in np.argsort(-gains):
            if gains[i] <= 0:
                break
            g, f = cases[i]
            cleared = nodes[i]["clear"]
            examples.append(dict(
                id=g["id"], turn=f["turn"], round=f["round"], species=cleared["species"],
                with_flag=float(.5 + side[i] * (f["v"] - .5)),
                cleared=float(.5 + side[i] * (cleared["p"] - .5)),
                logit_change=float(net[i]), h2=contributions[i].tolist()))
        result["positive_leaf"] = examples
        if examples:
            i = int(np.argmax(gains))
            result["peak_routes"] = paths(x[:, i:i+1], k, side[i:i+1], w)["h1_to_h2"]
    return result


def production(rows, w, events):
    """Use direct evaluations from actual played positions. Skip a KO's next
    frame if that frame itself requests another switch and evaluates children.
    """
    nodes = [f["network"] for _, f in rows]
    x = np.array([entry["x"] for entry in nodes]).transpose(1, 0, 2)
    xs, xd = x[0] + x[1], x[0] - x[1]
    h1 = relu_pair(xs @ w["p1"] + w["b1"], xd @ w["m1"])
    sums, diffs = h1[0] + h1[1], h1[0] - h1[1]
    a, b = sums @ w["p2"] + w["b2"], diffs @ w["m2"]
    h2 = relu_pair(a, b)
    c = (h2[0] - h2[1]) * w["out"]
    linear = xd @ w["lin"]
    raw = linear + c.sum(1)
    ref = np.array([entry["z"] for entry in nodes])
    error = float(np.max(abs(raw - ref)))
    if not np.isfinite(error) or error > 2.e-5:
        raise ValueError(f"reconstructed logit disagrees with engine by {error}")
    valid = np.array([not g["dev"] for g, _ in rows])
    ids = np.array([g["id"] for g, _ in rows], dtype=np.uint64)
    y = np.array([g["y"] for g, _ in rows])
    report = dict(engine_max_logit_error=error, rows=len(raw), held_out=int(valid.sum()),
                  first_layer={}, second_layer={}, conditions={}, interventions={})
    arm = np.array([g["arm"] for g, _ in rows])
    if not valid.any():
        raise ValueError("need held-out direct leaf positions")
    if c.shape[1] > 8:
        change = lc.loss(raw - c[:, [0, 8]].sum(1), y) - lc.loss(raw, y)
        report["h2_0_8_off_minus_on"] = {
            name: lc.estimate(change[arm == name], ids[arm == name]) for name in np.unique(arm)}
    # Zero both sides together. Equalizing only the pair preserves its shared
    # activation and isolates the signal transmitted by the side difference.
    off = np.empty_like(diffs)
    equal = np.empty_like(diffs)
    for j in range(diffs.shape[1]):
        shared = a - sums[:, j, None] * w["p2"][j]
        diff = b - diffs[:, j, None] * w["m2"][j]
        off[:, j] = (c - output(shared, diff, w)).sum(1)
        equal[:, j] = (c - output(a, diff, w)).sum(1)
    for layer, deltas, key in [(h1, off, "first_layer"), (h2, c, "second_layer")]:
        for j, delta in enumerate(deltas.T):
            loss_change = lc.loss(raw - delta, y) - lc.loss(raw, y)
            report[key][j] = dict(firing=float((layer[:, valid, j] > 0).mean()),
                                  mean_abs_logit=float(abs(delta[valid]).mean()),
                                  off_minus_on=lc.estimate(loss_change[valid], ids[valid]))
    for name, sign in events.items():
        use = valid & (sign != 0)
        if not use.any():
            continue
        s = sign[use]
        effects = {}
        for label, block in [("h1_off", off), ("h1_equalized", equal), ("h2_off", c)]:
            drop = lc.sigmoid(raw[use, None]) - lc.sigmoid(raw[use, None] - block[use])
            effects[label] = dict(on_minus_off_logit=signed(block[use], s).tolist(),
                                  on_minus_off_probability=signed(drop, s).tolist())
        report["conditions"][name] = dict(
            games=len(np.unique(ids[use])), rows=len(s), linear=float((linear[use] * s).mean()),
            residual=float((c[use].sum(1) * s).mean()), effects=effects)
        if name in ("seeded", "confused", "slp_active"):
            channel = 3 if name == "slp_active" else 27
            if channel >= xd.shape[1]:
                raise ValueError(f"missing CF-V_net input {channel}")
            ii = use & (sign * xd[:, channel] > 0)
            cases = None
            if channel == 27:
                ii &= np.array(["clear" in n for n in nodes])
                cases = [rows[i] for i in np.flatnonzero(ii)]
            if ii.any():
                report["interventions"][name] = dict(
                    input=channel, games=len(np.unique(ids[ii])),
                    **paths(x[:, ii], channel, sign[ii], w, cases))
    archive = dict(ids=ids, rounds=np.array([f["round"] for _, f in rows]), valid=valid, y=y,
                   x=x, h1=h1, h2=h2, linear=linear, z=raw, h1_off=off, h1_equal=equal, h2_off=c)
    return report, archive


def main(source, dest):
    games = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    lc.validate(games)
    weights = [g["weights"] for g in games if "weights" in g]
    if not weights or any(v != weights[0] for v in weights):
        raise ValueError("need one consistent set of weights from --trace-leaf")
    w = {k: np.asarray(v, dtype=np.float64) for k, v in weights[0].items()}
    if not all(np.isfinite(a).all() for a in w.values()):
        raise ValueError("non-finite production weights")
    fit = {}
    lc.probe(games, "v", unit_trace=fit)
    rows = [(g, f) for g in games for f in g["frames"] if f["v"] is not None]
    direct = np.array([isinstance(f.get("network"), dict) for _, f in rows])
    if not direct.any():
        raise ValueError("no direct leaf traces")
    if not np.array_equal(direct, [not f["switch"] for _, f in rows]):
        raise ValueError("incomplete network trace")
    events = {k: np.sign(differences(rows, k)) for k in
              ("eva", "spikes", "seeded", "confused", "slp_active")}
    events["seeded_asleep"] = events["seeded"] * (events["seeded"] == events["slp_active"])
    before = np.zeros(len(rows))
    after = np.zeros(len(rows))
    seen = set()
    for i, (g, f) in enumerate(rows):
        if g["id"] in seen or not f["switch"] or sum(s["alive"] for s in f["sides"]) != 5:
            continue
        side = int(f["sides"][0]["fainted_active"]) - int(f["sides"][1]["fainted_active"])
        if not side:
            continue
        seen.add(g["id"])
        if i + 1 < len(rows) and rows[i + 1][0] is g and rows[i + 1][1]["round"] == f["round"] + 1:
            before[i] = side
            after[i + 1] = side
    events.update(first_ko=before, next=after)
    c = canary(rows, fit, events)
    v, archive = production([row for row, use in zip(rows, direct) if use], w,
                            {k: s[direct] for k, s in events.items()})
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "canary.npz", **fit, **events)
    np.savez_compressed(dest / "leaf.npz", **archive, **w)
    report = dict(canary=c, production=v)
    (dest / "units.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(canary_rows=len(rows), leaf_rows=v["rows"], output=str(dest))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
