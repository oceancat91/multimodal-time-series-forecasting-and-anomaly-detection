"""Experiment 002: attach the same delayed MAE calibration to every online proposal."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import experiment as ex
import model as m

BASES = ["last", "seasonal", "ridge", "raw_numeric", "numeric"]
CHECKS = ["raw_full", "amount", "text", "unweighted", "mass", "rotated", "delayed"]


def correct(y, base, proposal, h, day):
    """A weighted median of past zero crossings solves the clipped MAE problem."""
    start = 21 * day
    width = 14 * day
    alpha = np.zeros_like(base)
    delta = proposal - base
    if len(y) <= start + h:
        return base.copy()

    def past(x):
        # For a forecast at t the rightmost row is t-h, with outcome known at t.
        padded = np.pad(x, ((width - 1, 0), (0, 0)))
        return np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)

    d = past(delta[start:-h])
    err = past(y[start + h :] - base[start:-h])
    z = np.divide(err, d, out=np.zeros_like(err), where=d != 0)
    z = np.clip(z, 0, 1)
    order = np.argsort(z, axis=2, kind="stable")
    cumulative = np.cumsum(np.take_along_axis(np.abs(d), order, axis=2), axis=2)
    mid = (cumulative < cumulative[:, :, -1:] * 0.5).sum(axis=2, keepdims=True)
    pick = np.take_along_axis(order, mid, axis=2)
    alpha[start + h :] = np.where(
        cumulative[:, :, -1] > 0, np.take_along_axis(z, pick, axis=2)[..., 0], 0.0
    )
    return base + alpha * delta


def predict(counts, text, lengths, clock, day, horizons):
    y = np.log1p(counts)
    _, x, _ = m.numeric(y, clock, day, 1)
    numeric_z = m.surprise(y, x, day)
    amt = np.stack([lengths > 0, np.log1p(lengths), np.log1p(lengths / (1 + counts))], axis=-1)

    def context(raw, control):
        e, sem = m.semantics(raw, day)
        z = m.surprise(y, np.concatenate([x, amt, sem], axis=2), day)
        modes = {"delayed" if control else "full": "aligned"}
        if not control:
            modes["unweighted"] = "uniform"
            if y.shape[1] > 1:
                modes.update(rotated="rotated", mass="mass")
        links = {arm: m.alignment(e, z[..., 0], mode) for arm, mode in modes.items()}
        return sem, m.analogues(e, day), z, links

    views = [context(text, False), context(m.lag(text, 7 * day), True)]
    rolling = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(counts, ((day - 1, 0), (0, 0))), day, axis=0
        ),
        axis=2,
    )
    pred = {}
    for h in horizons:
        _, design, _ = m.numeric(y, clock, day, h)
        base = np.expm1(m.adaptive(design, y, h, 7 * day))
        values = {
            "last": counts,
            "seasonal": m.lag(counts, day - h),
            "rolling": rolling,
            "ridge": base,
        }
        cols = [design, numeric_z]
        proposals = {"numeric": cols, "amount": [*cols, amt]}
        for i, (sem, mem, z, links) in enumerate(views):
            features = [*cols, amt, sem, m.retrieved(mem, y, h)]
            if i == 0:
                proposals["text"] = features
                proposals["feedback"] = [*features, z]
            for arm, link in links.items():
                proposals[arm] = [*features, z, link]
        for key, blocks in proposals.items():
            raw = np.expm1(m.adaptive(np.concatenate(blocks, axis=2), y, h, 7 * day))
            values["raw_" + key] = raw
            values[key] = correct(counts, base, raw, h, day)
        for key, forecast in values.items():
            pred.setdefault(key, []).append(forecast)
    return {key: np.stack(values, axis=2) for key, values in pred.items()}


def decompose(z, scale):
    # MAE gain relative to the plain online predictor.
    ridge = z["pred"][z["arms"].tolist().index("ridge")]
    err = z["truth"] - ridge

    def macro(v):
        return float((v / scale[:, None]).mean())

    output = {}
    for arm, pred in zip(z["arms"], z["pred"]):
        d = pred - ridge
        aligned = err * d > 0
        wrong = np.where(aligned, 0, np.abs(d))
        excess = np.where(aligned, np.maximum(0, np.abs(d) - np.abs(err)), 0)
        g = np.abs(d) - 2 * (wrong + excess)
        np.testing.assert_allclose(g, abs(err) - abs(err - d), atol=1e-8)
        output[arm] = {
            "movement": macro(abs(d)),
            "wrong_direction": macro(wrong),
            "overshoot": macro(excess),
            "net": macro(g),
        }
    return output


def run(name, source, dest):
    with np.load(source, allow_pickle=False) as raw:
        data = dict(raw)
    ts = data["times"].astype("datetime64[h]")
    y = data["counts"]
    day, h, a, b = ex.plan(name, ts)
    out = predict(y, data["text"], data["lengths"], ts.astype(np.int64) * day // 24, day, h)
    arms = list(out)
    sources = data["sources"]
    dest.mkdir(parents=True, exist_ok=True)
    stream = {
        "pred": np.stack(list(out.values())),
        "counts": y,
        "labels": data["labels"],
        "sources": sources,
        "times": ts,
        "arms": np.asarray(arms),
        "horizons": np.asarray(h),
    }
    np.savez_compressed(dest / "stream.npz", **stream)
    scale = np.maximum(1, np.abs(y[day:a] - y[: a - day]).mean(0))
    block = day * (2 if name == "bgl" else 7)
    for phase, left, right in (("dev", a, b), ("test", b, len(y))):
        z = ex.window(out, 0, data["labels"], y, day, h, left, right, sources)
        if phase == "dev":
            threshold = ex.calibrate(z)
        z["threshold"] = threshold
        loss = ex.losses(z, scale)
        scores = dict(zip(arms, loss.mean(1).tolist()))
        metrics = ex.evaluate(z)
        if phase == "dev":
            best = min(BASES, key=scores.get)
        gains = {str(k): ex.paired(loss, arms, k) for k in (block // 2, block, 2 * block)}
        summary = {
            "dataset": name,
            "phase": phase,
            "macro_mase": scores,
            "scale": scale.tolist(),
            "numeric_selection": best,
            "gain_over": gains,
            "block": block,
            "sources": sources.tolist(),
            "evaluation_first": str(ts[left]),
            "evaluation_last": str(ts[right - day - 1]),
            "evaluation_origins": right - day - left,
            "decomposition": decompose(z, scale),
            "input_digest": ex.digest(data),
            "stream_digest": ex.digest(stream),
            "artifact_digest": ex.digest(z),
        }
        if name == "earlier" and phase == "test":
            group = gains[str(block)]
            wins = sum(
                int(sum(metrics["full"][s]["mae"]) < sum(metrics[best][s]["mae"])) for s in sources
            )
            passed = (
                wins == 3
                and group[best]["percent"] >= 2
                and all(group[key]["ci95"][0] > 0 for key in [best, *CHECKS])
            )
            summary["forecast_gate"] = {"passed": passed, "wins_vs_selected": wins, "required": 3}
        folder = dest / phase
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "artifact.npz", **z)
        ex.save(folder / "metrics.json", metrics)
        ex.save(folder / "report.json", summary)
        print(
            name,
            phase,
            best,
            {
                k: round(scores[k], 6)
                for k in [
                    "ridge",
                    "raw_numeric",
                    "numeric",
                    "amount",
                    "text",
                    "raw_full",
                    "full",
                    "unweighted",
                    "delayed",
                ]
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["social", "news", "bgl", "earlier"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".local/002"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.name, args.source or Path(".local") / (args.name + ".npz"), args.root / args.name)
