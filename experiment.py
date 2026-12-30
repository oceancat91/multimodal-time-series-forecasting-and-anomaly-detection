"""Frozen chronological evaluation, paired resampling and provenance."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from model import forecast

NUMERIC = ["last", "seasonal", "rolling", "ridge", "numeric", "numeric_feedback"]
SEED = 20261230


def plan(name, times):
    n = len(times)
    if name == "social":
        a, b = times.searchsorted(np.array(["2026-05-16", "2026-07-01"], dtype="datetime64[h]"))
    else:
        a, b = int(n * 0.6), int(n * 0.75)
    day = 24 if name == "bgl" else 12
    if not np.all(np.diff(times) == np.timedelta64(24 // day, "h")):
        raise ValueError("irregular bin spacing")
    h = [1, day // 4, day]
    if not 22 * day < a < b < n - day:
        raise ValueError("split too short")
    return day, h, int(a), int(b)


def digest(data):
    d = hashlib.sha256()
    for k, v in sorted(data.items()):
        v = np.asarray(v)
        d.update(str((k, v.shape, str(v.dtype))).encode())
        d.update(v.tobytes())
    return d.hexdigest()


def detection(lab, score, th):
    if np.all(lab == -1):
        return None
    if not np.isin(lab, [0, 1]).all():
        raise ValueError("invalid labels")
    fire = score > th
    boundaries = np.diff(np.r_[0, lab, 0].astype(int))
    left, right = np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)
    delays = [int(np.argmax(fire[i:j])) for i, j in zip(left, right) if fire[i:j].any()]
    return {
        "ap": float(average_precision_score(lab, score)) if lab.any() else 0.0,
        "neg": int((lab == 0).sum()),
        "fp": int((fire & (lab == 0)).sum()),
        "events": len(left),
        "hits": len(delays),
        "delays": delays,
    }


def evaluate(z):
    return {
        arm: {
            s: {
                "mae": np.mean(np.abs(z["pred"][i, :, j] - z["truth"][:, j]), axis=0).tolist(),
                "detection": detection(
                    z["labels"][:, j], z["alarm"][i, :, j], z["threshold"][i, j]
                ),
            }
            for j, s in enumerate(z["sources"])
        }
        for i, arm in enumerate(z["arms"])
    }


def losses(z, scale):
    raw = np.abs(z["pred"] - z["truth"][None])
    return (raw.mean(-1) / scale).mean(-1)


def paired(loss, arms, block):
    # Circular moving blocks, shared between arms and all sources at a given origin.
    n = loss.shape[1]
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n, (2000, (n + block - 1) // block))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(2000, -1)[:, :n]
    full = loss[arms.index("full")]
    out = {}
    for i, name in enumerate(arms):
        if name == "full":
            continue

        def gain(x, y):
            return 100 * (1 - x / np.maximum(y, 1e-12))

        dist = gain(full[idx].mean(1), loss[i, idx].mean(1))
        out[name] = {
            "percent": float(gain(full.mean(), loss[i].mean())),
            "ci95": np.quantile(dist, [0.025, 0.975]).tolist(),
        }
    return out


def window(out, origin, labels, counts, day, horizons, start, stop, sources):
    t = np.arange(start, stop - day)
    pred = np.stack(list(out.values()))
    actual = np.log1p(counts[t])
    score = np.abs(actual[None] - np.log1p(pred[..., 0][:, t - 1 - origin, :]))
    # A robust detector uses a trailing window ending strictly before the detected bin.
    y = np.log1p(counts)
    trailing = np.lib.stride_tricks.sliding_window_view(y, day, axis=0)[t - day]
    median = np.median(trailing, axis=-1)
    mad = np.median(np.abs(trailing - median[:, :, None]), axis=-1)
    score[list(out).index("rolling")] = np.abs(actual - median) / (0.1 + 1.4826 * mad)
    truth = np.stack([counts[t + h] for h in horizons], axis=-1)
    return {
        "arms": np.asarray(list(out)),
        "horizons": np.asarray(horizons),
        "sources": sources,
        "truth": truth,
        "pred": pred[:, t - origin],
        "labels": labels[t],
        "alarm": score,
        "origin": t,
        "previous": pred[:, start - 1 - origin, :, 0],
    }


def calibrate(val):
    thresholds = np.zeros((len(val["arms"]), len(val["sources"])))
    for j, lab in enumerate(val["labels"].T):
        if not np.all(lab == -1):
            if not np.any(lab == 0):
                raise ValueError("no calibration negatives")
            thresholds[:, j] = np.quantile(
                val["alarm"][:, :, j][:, lab == 0], 0.99, axis=1, method="higher"
            )
    return thresholds


def decide(report, metrics, comparisons, detector, primary, bs):
    by_source = lambda name: np.array([np.mean(v["mae"]) for v in metrics[name].values()])
    wins = int((by_source("full") < by_source("numeric")).sum())
    checks = {
        primary,
        "numeric",
        "amount",
        "text",
        "unweighted",
        "delayed",
        "rotated",
        "mass",
        "feedback",
    }
    if "rotated" in metrics:
        report["forecast_gate"] = {
            "wins_vs_numeric": wins,
            "required": len(metrics["full"]) - 1,
            "passed": (
                wins >= len(metrics["full"]) - 1
                and comparisons[primary]["percent"] >= 2.0
                and all(comparisons[k]["ci95"][0] > 0 for k in checks)
            ),
        }
    if detector is not None:

        def stats(arm):
            z = metrics[arm][bs]["detection"]
            if not z["neg"] or not z["events"]:
                raise ValueError("empty held-out class")
            return z["hits"] / z["events"], z["fp"] / z["neg"]

        r, f = stats("full")
        report["detection_gate"] = {
            "recall": r,
            "false_alarm_rate": f,
            "passed": f <= 0.01
            and all(r > stats(k)[0] and f <= stats(k)[1] for k in (detector, "numeric")),
        }


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )


def run(name, src, dest, phase):
    with np.load(src, allow_pickle=False) as f:
        times = f["times"].astype("datetime64[h]")
        day, h, a, b = plan(name, times)
        end = b if phase == "dev" else len(times)
        x = {key: f[key][:end] for key in ["counts", "text", "labels", "lengths", "times"]}
        sources = f["sources"].astype(str)
    y = x["counts"]
    if (y < 0).any() or y.shape != (end, len(sources)) or x["text"].shape[:2] != y.shape:
        raise ValueError("invalid panel")
    train = np.arange(21 * day, a - day)
    issue = np.arange(a - 1, end - day)
    clock = times[:end].astype(np.int64) * day // 24
    out = forecast(y, x["text"], x["lengths"], clock, day, h, train, issue)
    trail = np.lib.stride_tricks.sliding_window_view(y, day, axis=0)[issue - day + 1]
    out["rolling"] = np.repeat(np.median(trail, axis=-1)[:, :, None], len(h), axis=2)

    def pick(lo, hi):
        return window(out, a - 1, x["labels"], y, day, h, lo, hi, sources)

    val = pick(a, b)
    val["threshold"] = calibrate(val)
    scale = np.maximum(np.abs(y[day:a] - y[: a - day]).mean(0), 1)
    arms = list(out)
    dev_losses = dict(zip(arms, losses(val, scale).mean(1).tolist()))
    primary = min(NUMERIC, key=dev_losses.get)
    detector = None
    validation = evaluate(val)
    if name == "bgl":
        detector = max(NUMERIC, key=lambda k: validation[k][sources[0]]["detection"]["ap"])
    z = val if phase == "dev" else pick(b, end)
    z["threshold"] = val["threshold"]
    metrics = evaluate(z)
    loss = losses(z, scale)
    block = day * (2 if name == "bgl" else 7)
    comp = {str(l): paired(loss, arms, l) for l in (block // 2, block, block * 2)}
    report = {
        "dataset": name,
        "phase": phase,
        "train_origins": len(train),
        "calibration_first": str(times[a]),
        "evaluation_start": str(times[z["origin"][0]]),
        "evaluation_last": str(times[z["origin"][-1]]),
        "last_target": str(times[end - 1]),
        "evaluation_origins": len(z["origin"]),
        "horizons": h,
        "sources": sources.tolist(),
        "scale": scale.tolist(),
        "count_by_source": y.sum(0).tolist(),
        "empty_bins_by_source": (y == 0).sum(0).tolist(),
        "input_digest": digest(dict(x, sources=sources)),
        "artifact_digest": digest(z),
        "calibration_digest": digest(val),
        "numeric_selection": primary,
        "detector_selection": detector,
        "calibration_mase": dev_losses,
        "macro_mase": dict(zip(arms, loss.mean(1).tolist())),
        "block": block,
        "gain_over": comp,
        "thresholds": z["threshold"].tolist(),
        "arm_order": arms,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "system": sys.platform,
            "seed": SEED,
        },
    }
    if phase == "test":
        decide(report, metrics, comp[str(block)], detector, primary, sources[0])
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "artifact.npz", **z)
    save(dest / "metrics.json", metrics)
    save(dest / "report.json", report)
    print(name, phase, primary, detector, report["artifact_digest"])
    print({k: round(v, 5) for k, v in report["macro_mase"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["social", "bgl", "news"])
    p.add_argument("phase", choices=["dev", "test"])
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(
            args.dataset,
            args.source or Path(".local") / (args.dataset + ".npz"),
            args.out or Path(".local") / args.dataset / args.phase,
            args.phase,
        )
