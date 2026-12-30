"""Recompute and check a score report from a saved prediction archive using NumPy alone."""

import argparse
import json
import math
from itertools import groupby
from pathlib import Path

import numpy as np


def average_precision(positive, score):
    """Precision at each distinct score, weighted by that group's recall gain."""
    count = int(positive.sum())
    if not count:
        return 0.0
    _, group = np.unique(score, return_inverse=True)
    totals = np.bincount(group)[::-1]
    positives = np.bincount(group[positive], minlength=len(totals))[::-1]
    precision = positives.cumsum() / totals.cumsum()
    return math.fsum(positives * precision) / count


def detection(labels, score, threshold):
    if np.all(labels == -1):
        return None
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("A label column must be entirely binary or entirely -1")
    positive = labels == 1
    fire = score > threshold
    delays = []
    events = 0
    for active, block in groupby(zip(positive, fire, strict=True), key=lambda row: row[0]):
        if active:
            events += 1
            for offset, (_, fired) in enumerate(block):
                if fired:
                    delays.append(offset)
                    break
    return {
        "ap": average_precision(positive, score),
        "fp": int((fire & ~positive).sum()),
        "neg": int((~positive).sum()),
        "events": events,
        "hits": len(delays),
        "delays": delays,
    }


def _vector(values, name, kinds):
    x = values[name]
    if x.ndim != 1 or not x.size or x.dtype.kind not in kinds or len(np.unique(x)) != len(x):
        raise ValueError(f"Invalid or duplicate {name}")
    if x.dtype.kind in "US":
        x = x.astype(str)
        if np.any(np.char.strip(x) == ""):
            raise ValueError(f"Empty {name}")
    elif np.min(x) < 1:
        raise ValueError(f"Nonpositive {name}")
    return x.tolist()


def _array(values, name, shape):
    x = values[name]
    if x.shape != shape or x.dtype.kind not in "bifu" or not np.isfinite(x).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return x.astype(np.float64, copy=False)


def recompute(values):
    arms = _vector(values, "arms", "US")
    sources = _vector(values, "sources", "US")
    horizons = _vector(values, "horizons", "iu")
    a, s, h = len(arms), len(sources), len(horizons)
    shape = values["truth"].shape
    if len(shape) != 3 or not shape[0]:
        raise ValueError("Expected truth with shape (time, source, horizon)")
    t = shape[0]
    truth = _array(values, "truth", (t, s, h))
    pred = _array(values, "pred", (a, t, s, h))
    alarm = _array(values, "alarm", (a, t, s))
    threshold = _array(values, "threshold", (a, s))
    labels = _array(values, "labels", (t, s))
    result = {}
    for i, arm in enumerate(arms):
        result[arm] = {}
        for j, source in enumerate(sources):
            errors = abs(pred[i, :, j, :] - truth[:, j, :])
            result[arm][source] = {
                "mae": [math.fsum(column) / t for column in errors.T],
                "detection": detection(labels[:, j], alarm[i, :, j], threshold[i, j]),
            }
    return result


def _compare(expected, recorded, path="metrics"):
    if isinstance(expected, dict):
        if not isinstance(recorded, dict) or recorded.keys() != expected.keys():
            raise ValueError(f"Incorrect keys at {path}")
        for key, item in expected.items():
            yield from _compare(item, recorded[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(recorded, list) or len(expected) != len(recorded):
            raise ValueError(f"Incorrect list length at {path}")
        for i, item in enumerate(expected):
            yield from _compare(item, recorded[i], f"{path}[{i}]")
    elif expected is None:
        if recorded is not None:
            raise ValueError(f"Expected null at {path}")
    else:
        if type(recorded) not in (int, float) or not math.isfinite(recorded):
            raise ValueError(f"Expected a finite number at {path}")
        if isinstance(expected, int):
            match = recorded == expected
        else:
            match = math.isclose(expected, recorded, rel_tol=1e-12, abs_tol=1e-12)
        if not match:
            raise ValueError(f"{path} expected {expected}, found {recorded}")
        yield abs(expected - recorded)


def verify(archive, report):
    with np.load(archive, allow_pickle=False) as values:
        expected = recompute(values)
    recorded = json.loads(Path(report).read_text(encoding="utf8"))
    differences = list(_compare(expected, recorded))
    return {"numeric_checks": len(differences), "max_abs_error": max(differences)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.report)))


if __name__ == "__main__":
    main()
