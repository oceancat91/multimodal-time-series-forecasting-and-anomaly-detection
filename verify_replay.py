"""Check the named arrays and JSON from a second clean run against the first run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_report import audit


def same_arrays(a, b):
    with np.load(a, allow_pickle=False) as first, np.load(b, allow_pickle=False) as other:
        if set(first.files) != set(other.files):
            raise ValueError("Array names differ")
        for field in first.files:
            x, y = first[field], other[field]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                raise ValueError(f"Array mismatch in {a.name} {field}")
        return len(first.files)


def verify(name, primary, replay):
    if primary.resolve() == replay.resolve():
        raise ValueError("Use a separate replay directory")
    f = name + ".npz"
    identical = same_arrays(primary / f, replay / f)
    checks = []
    for root in (primary, replay):
        checks.append(audit(name, root / f, root / name))
    if checks[0] != checks[1]:
        raise ValueError("Audit mismatch")
    matches = {}
    for phase in ("dev", "test"):
        a, b = [root / name / phase for root in (primary, replay)]
        identical += same_arrays(a / "artifact.npz", b / "artifact.npz")
        for path in ["metrics.json", "report.json"]:
            payload = (a / path).read_bytes()
            if payload != (b / path).read_bytes():
                raise ValueError(f"Report mismatch in {name}/{phase}/{path}")
            matches[phase + "/" + path] = hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()
    return {"identical_arrays": identical, "identical_json_sha256": matches, "audit": checks[0]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["social", "news", "bgl"])
    p.add_argument("replay", type=Path, help="Second run's .local directory")
    p.add_argument("--primary", type=Path, default=Path(".local"))
    a = p.parse_args()
    print(json.dumps(verify(a.name, a.primary, a.replay), indent=2, sort_keys=True))
