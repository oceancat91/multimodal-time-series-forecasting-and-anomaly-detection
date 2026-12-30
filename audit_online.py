"""Verify the delayed MAE correction by one-sided derivatives, then rescore 002."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_report import calibrate, check_window, compare, paired
from independent import verify

BASE = ["last", "seasonal", "ridge", "raw_numeric", "numeric"]
CONTROLS = {"raw_full", "amount", "text", "unweighted", "mass", "rotated", "delayed"}
STREAMS = {"bgl": 1, "social": 5, "news": 4, "earlier": 3}


def check_correction(base, raw, issued, counts, h, day):
    """Check every source at one horizon, including the lower endpoint of flat minima.

    Each matured pair contributes |r - a*d|. The right derivative crosses zero
    at the lower optimum. Test signs on both sides of the *reported forecast*
    allowing for floating point rounding. No sorting or fitting is involved.
    """
    burn = 21 * day
    start = burn + h
    width = 14 * day
    compare(issued[:start], base[:start], "pre-maturity")
    d = raw - base
    distance = issued[start:] - base[start:]
    step = d[start:]
    tol = 1e-10 + 1e-11 * np.abs(issued[start:])
    if np.any((distance < np.minimum(0, step) - tol) | (distance > np.maximum(0, step) + tol)):
        raise ValueError("correction left the convex hull")
    # If the current proposal equals the baseline, any coefficient gives the same output.
    lower = np.sign(step) * distance - tol
    upper = lower + 2 * tol
    magnitude = np.abs(step)

    def past(x):
        padded = np.pad(x, ((width - 1, 0), (0, 0)))
        return np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)

    historical = d[burn:-h]
    weights = past(abs(historical))
    signed = past((counts[start:] - base[burn:-h]) * np.sign(historical))
    # The past window ending at issue t contains the response of issue t-h.
    low = np.divide(lower, magnitude, out=np.zeros_like(distance), where=magnitude != 0)
    high = np.divide(upper, magnitude, out=np.zeros_like(distance), where=magnitude != 0)
    left = np.where(signed < low[..., None] * weights, weights, -weights).sum(axis=-1)
    right = np.where(signed <= high[..., None] * weights, weights, -weights).sum(axis=-1)
    bad = ((lower > 0) & (left >= 0)) | ((upper < magnitude) & (right < 0))
    if bad.any():
        t, s = np.argwhere(bad)[0]
        raise ValueError(f"not the lower MAE minimizer at t={t + start}, source={s}, horizon={h}")
    return issued.size


def check_stream(stream, day):
    arms = stream["arms"].tolist()
    y = stream["counts"]
    pred = stream["pred"]
    expected = {"full", "numeric", "feedback", "amount", "text", "unweighted", "delayed"}
    if y.shape[1] > 1:
        expected.update(("mass", "rotated"))
    required = expected | {"raw_" + a for a in expected} | {"ridge", "last", "rolling", "seasonal"}
    if set(arms) != required or len(arms) != len(required):
        raise ValueError("wrong arm set")
    if pred.shape != (len(arms), *y.shape, 3) or not np.isfinite(pred).all() or np.any(pred < 0):
        raise ValueError("invalid predictions")
    horizons = [1, day // 4, day]
    np.testing.assert_array_equal(stream["horizons"], horizons)
    base = pred[arms.index("ridge")]
    total = 0
    for arm in sorted(expected):
        raw = pred[arms.index("raw_" + arm)]
        issued = pred[arms.index(arm)]
        for k, h in enumerate(horizons):
            try:
                total += check_correction(base[:, :, k], raw[:, :, k], issued[:, :, k], y, h, day)
            except (ValueError, AssertionError) as error:
                raise ValueError(f"{arm}: {error}") from error
    return int(total)


def decision(arms, errors, best, gains):
    wins = int(
        (
            errors[arms.index("full")].mean(axis=(0, 2))
            < errors[arms.index(best)].mean(axis=(0, 2))
        ).sum()
    )
    ok = (
        wins == 3
        and gains[best]["percent"] >= 2
        and all(gains[k]["ci95"][0] > 0 for k in CONTROLS | {best})
    )
    return {"wins_vs_selected": wins, "required": 3, "passed": bool(ok)}


def audit(dataset, root):
    folder = root / dataset
    with np.load(folder / "stream.npz", allow_pickle=False) as f:
        stream = dict(f)
    y = stream["counts"]
    sources = stream["sources"]
    arms = stream["arms"].tolist()
    ts = stream["times"].astype("datetime64[h]")
    day, block = (24, 48) if dataset == "bgl" else (12, 84)
    if y.shape != (len(ts), STREAMS[dataset]) or len(sources) != y.shape[1] or (y < 0).any():
        raise ValueError("invalid count panel")
    np.testing.assert_array_equal(np.diff(ts), np.timedelta64(24 // day, "h"))
    if dataset == "earlier":
        np.testing.assert_array_equal(
            ts, np.arange("2025-07-01", "2026-01-01", np.timedelta64(2, "h"), dtype="datetime64[h]")
        )
        if set(sources) != {"bilibili", "weibo", "xhs"}:
            raise ValueError("wrong earlier cohort")
    checks = {"dataset": dataset, "correction_checks": check_stream(stream, day)}
    n = len(y)
    a, b = 3 * n // 5, 3 * n // 4
    if dataset == "social":
        a, b = [
            int(np.flatnonzero(ts == np.datetime64(date))[0])
            for date in ("2026-05-16", "2026-07-01")
        ]
    scale = np.maximum(1, abs(y[day:a] - y[: a - day]).mean(0))
    for phase, start, stop in (("dev", a, b), ("test", b, n)):
        path = folder / phase
        checks[phase] = verify(path / "artifact.npz", path / "metrics.json")
        with np.load(path / "artifact.npz", allow_pickle=False) as f:
            z = dict(f)
        report = json.loads((path / "report.json").read_text(encoding="utf8"))
        origins = np.arange(start, stop - day)
        np.testing.assert_array_equal(z["sources"], sources)
        np.testing.assert_array_equal(z["arms"], arms)
        np.testing.assert_array_equal(z["pred"], stream["pred"][:, origins])
        np.testing.assert_array_equal(z["previous"], stream["pred"][:, start - 1, :, 0])
        alarm = check_window(z, y, stream["labels"], origins, day)
        errors = abs(z["pred"] - z["truth"])
        loss = (errors / scale[:, None]).mean(axis=(2, 3))
        scores = dict(zip(arms, loss.mean(1)))
        if phase == "dev":
            thresholds = calibrate(alarm, z["labels"])
            selected = min(BASE, key=scores.get)
        compare(z["threshold"], thresholds, "thresholds")
        compare(report["numeric_selection"], selected, "numeric_selection")
        compare(report["macro_mase"], scores, "macro_mase")
        compare(report["block"], block, "block")
        sizes = set(map(int, report["gain_over"]))
        if block not in sizes or not sizes <= {block // 2, block, block * 2}:
            raise ValueError("invalid bootstrap block sizes")
        intervals = {str(k): paired(arms, loss, k) for k in sorted(sizes)}
        compare(report["gain_over"], intervals, "gain_over")
        if phase == "test" and dataset == "earlier":
            compare(
                report["forecast_gate"],
                decision(arms, errors, selected, intervals[str(block)]),
                "gate",
            )
            checks["gate_verified"] = True
        checks[phase].update(
            alarm_checks=int(alarm.size), bootstrap_comparisons=len(sizes) * (len(arms) - 1)
        )
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=STREAMS)
    p.add_argument("--root", type=Path, default=Path(".local/002"))
    args = p.parse_args()
    print(json.dumps(audit(args.dataset, args.root), sort_keys=True))
