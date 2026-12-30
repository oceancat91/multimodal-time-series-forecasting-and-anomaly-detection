"""Independently verify time alignment, calibration, paired intervals and decision gates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from independent import recompute, verify

BASE = ["last", "seasonal", "rolling", "ridge", "numeric", "numeric_feedback"]
CONTROLS = {"numeric", "amount", "text", "feedback", "unweighted", "delayed", "rotated", "mass"}
SEED = 20261230


def fingerprint(arrays):
    sha = hashlib.sha256()
    for name in sorted(arrays):
        a = arrays[name]
        sha.update(repr((name, a.shape, str(a.dtype))).encode())
        sha.update(a.tobytes())
    return sha.hexdigest()


def compare(actual, expected, key="report"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{key} wrong fields: {actual.keys() ^ expected.keys()}")
        for field, val in expected.items():
            compare(actual[field], val, key + "." + field)
    elif (
        isinstance(expected, (str, bool))
        or expected is None
        or (isinstance(expected, list) and expected and isinstance(expected[0], str))
    ):
        if actual != expected:
            raise ValueError(f"{key}: {actual!r} vs {expected!r}")
    else:
        np.testing.assert_allclose(
            actual, expected, rtol=1e-11, atol=1e-10, equal_nan=False, err_msg=key
        )


def paired(arms, loss, block):
    """Multiply by bootstrap frequencies instead of materializing repeated loss samples."""
    n = loss.shape[1]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(n, size=(2000, -(-n // block)))
    frequencies = np.empty((2000, n))
    off = np.arange(n) % block
    for i, row in enumerate(draws):
        positions = (np.repeat(row, block)[:n] + off) % n
        frequencies[i] = np.bincount(positions, minlength=n)
    values = np.column_stack((loss.mean(axis=1), loss @ frequencies.T / n))
    gain = 100 * (1 - values[arms.index("full")] / np.maximum(values, 1e-12))
    return {
        arm: dict(percent=x[0], ci95=np.percentile(x[1:], [2.5, 97.5]))
        for arm, x in zip(arms, gain)
        if arm != "full"
    }


def check_window(z, counts, labels, origins, day):
    h = [1, day // 4, day]
    np.testing.assert_array_equal(z["origin"], origins)
    np.testing.assert_array_equal(z["horizons"], h)
    np.testing.assert_array_equal(z["labels"], labels[origins])
    np.testing.assert_array_equal(z["truth"], counts[origins[:, None] + h].transpose(0, 2, 1))
    forecast = z["pred"]
    if np.min(forecast) < 0 or np.min(z["previous"]) < 0:
        raise ValueError("negative forecast")
    before = np.concatenate([z["previous"][:, None], forecast[:, :-1, :, 0]], axis=1)
    ln = np.log1p(counts)
    alarm = abs(np.log1p(before) - ln[origins])
    past = ln[origins[:, None] - np.arange(1, day + 1)]
    center = np.median(past, axis=1)
    mad = np.median(abs(past - center[:, None]), axis=1)
    alarm[z["arms"].tolist().index("rolling")] = abs(ln[origins] - center) / (0.1 + 1.4826 * mad)
    compare(z["alarm"], alarm, "alarm")
    return alarm


def calibrate(alarm, labels):
    thresholds = np.zeros((len(alarm), labels.shape[1]))
    for j, col in enumerate(labels.T):
        if (col == -1).all():
            continue
        normal = np.sort(alarm[:, col == 0, j], axis=1)
        thresholds[:, j] = normal[:, int(np.ceil((normal.shape[1] - 1) * 0.99))]
    return thresholds


def gate(metrics, gains, best, detector):
    if detector is None:
        wins = sum(
            np.mean(row["mae"]) < np.mean(metrics["numeric"][key]["mae"])
            for key, row in metrics["full"].items()
        )
        required = len(metrics["full"]) - 1
        passed = (
            wins >= required
            and gains[best]["percent"] >= 2
            and min(gains[k]["ci95"][0] for k in CONTROLS | {best}) > 0
        )
        return dict(
            forecast_gate=dict(wins_vs_numeric=int(wins), required=required, passed=bool(passed))
        )

    def rates(arm):
        d = metrics[arm]["bgl"]["detection"]
        return d["hits"] / d["events"], d["fp"] / d["neg"]

    r, f = rates("full")
    passed = f <= 0.01 and all(r > r0 and f <= f0 for r0, f0 in [rates("numeric"), rates(detector)])
    return dict(detection_gate=dict(recall=r, false_alarm_rate=f, passed=passed))


def audit(dataset, data, runs):
    with np.load(data, allow_pickle=False) as archive:
        panel = {key: archive[key] for key in ("counts", "labels", "times", "text", "lengths")}
        sources = archive["sources"].astype(str)
    counts, ts = panel["counts"], panel["times"].astype("datetime64[h]")
    n = len(ts)
    a, b = (3 * n // 5, 3 * n // 4)
    if dataset == "social":
        a, b = [
            int(np.flatnonzero(ts == np.datetime64(date))[0])
            for date in ("2026-05-16", "2026-07-01")
        ]
    single = dataset == "bgl"
    day, block = (24, 48) if single else (12, 84)
    if (
        not np.all(np.diff(ts) == np.timedelta64(24 // day, "h"))
        or len(sources) != {"bgl": 1, "news": 4, "social": 5}[dataset]
    ):
        raise ValueError("invalid input calendar or number of streams")
    scale = np.clip(np.abs(counts[:a][day:] - counts[: a - day]).mean(0), 1, None)
    details = {}
    for phase, start, stop in (("dev", a, b), ("test", b, n)):
        root = runs / phase
        details[phase] = verify(root / "artifact.npz", root / "metrics.json")
        with np.load(root / "artifact.npz", allow_pickle=False) as f:
            z = dict(f)
        report = json.loads((root / "report.json").read_text(encoding="utf8"))
        compare(report.pop("runtime")["seed"], SEED, "seed")
        origins = np.arange(start, stop - day)
        np.testing.assert_array_equal(z["sources"], sources)
        arms = z["arms"].tolist()
        expected = set(BASE) | CONTROLS | {"full"}
        if single:
            expected -= {"rotated", "mass"}
        if set(arms) != expected:
            raise ValueError(f"missing or unexpected arms: {set(arms) ^ expected}")
        alarm = check_window(z, counts, panel["labels"], origins, day)
        metrics = recompute(z)
        losses = (abs(z["truth"] - z["pred"]) / scale[:, None]).mean(axis=(2, 3))
        scores = dict(zip(arms, losses.mean(axis=1)))
        artifact = fingerprint(z)
        if phase == "dev":
            calibration = artifact
            thresholds = calibrate(alarm, z["labels"])
            chosen = min(BASE, key=scores.get)
            detector = (
                max(BASE, key=lambda arm: metrics[arm]["bgl"]["detection"]["ap"])
                if single
                else None
            )
            dev_scores = scores
            dev_arms = arms
        compare(arms, dev_arms, "arm order")
        compare(z["threshold"], thresholds, "calibration thresholds")
        intervals = {str(k): paired(arms, losses, k) for k in (block // 2, block, block * 2)}
        decision = {} if phase == "dev" else gate(metrics, intervals[str(block)], chosen, detector)
        inputs = {k: x[:stop] for k, x in panel.items()}
        compare(
            report,
            dict(
                dataset=dataset,
                phase=phase,
                train_origins=a - 22 * day,
                calibration_first=str(ts[a]),
                evaluation_start=str(ts[start]),
                evaluation_last=str(ts[stop - day - 1]),
                last_target=str(ts[stop - 1]),
                evaluation_origins=len(origins),
                horizons=[1, day // 4, day],
                sources=sources.tolist(),
                scale=scale,
                count_by_source=counts[:stop].sum(0),
                empty_bins_by_source=(counts[:stop] == 0).sum(0),
                input_digest=fingerprint(dict(inputs, sources=sources)),
                artifact_digest=artifact,
                calibration_digest=calibration,
                numeric_selection=chosen,
                detector_selection=detector,
                calibration_mase=dev_scores,
                macro_mase=scores,
                block=block,
                gain_over=intervals,
                thresholds=thresholds,
                arm_order=arms,
                **decision,
            ),
        )
        details[phase].update(alarm_checks=alarm.size, bootstrap_comparisons=3 * (len(arms) - 1))
    return dict(dataset=dataset, checked=details, gate_verified=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["social", "news", "bgl"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.dataset, args.data, args.runs), sort_keys=True))
