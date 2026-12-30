"""Compare two runs of 002, validate decomposition and export aggregate reports."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_online import audit
from audit_report import compare, fingerprint
from verify_replay import same_arrays


def diagnostics(folder, expected_input):
    with np.load(folder / "stream.npz", allow_pickle=False) as f:
        stream = dict(f)
    with np.load(expected_input, allow_pickle=False) as f:
        data = dict(f)
    for key in ("times", "sources", "counts", "labels"):
        np.testing.assert_array_equal(stream[key], data[key])
    signature = fingerprint(data)
    stream_id = fingerprint(stream)
    for phase in ("dev", "test"):
        report = json.loads((folder / phase / "report.json").read_text(encoding="utf8"))
        with np.load(folder / phase / "artifact.npz", allow_pickle=False) as f:
            z = dict(f)
        compare(report["input_digest"], signature)
        compare(report["stream_digest"], stream_id)
        compare(report["artifact_digest"], fingerprint(z))
        scale = np.asarray(report["scale"])[:, None]
        reference = z["pred"][z["arms"].tolist().index("ridge")]
        actual = z["truth"]
        for k, v in zip(z["arms"], z["pred"]):
            m = abs(v - reference)
            toward = ((reference < actual) & (v > reference)) | (
                (reference > actual) & (v < reference)
            )
            passed = ((reference < actual) & (actual < v)) | ((reference > actual) & (actual > v))
            error = abs(actual - v)
            compare(
                report["decomposition"][k],
                {
                    "movement": (m / scale).mean(),
                    "wrong_direction": ((~toward) * m / scale).mean(),
                    "overshoot": (passed * error / scale).mean(),
                    "net": ((abs(actual - reference) - error) / scale).mean(),
                },
            )


def collect(name, primary, second, inputs, out):
    if primary.resolve() == second.resolve():
        raise ValueError("Use two runs")
    a, b = primary / name, second / name
    identical = same_arrays(a / "stream.npz", b / "stream.npz")
    checks = audit(name, primary)
    compare(audit(name, second), checks)
    diagnostics(a, inputs / (name + ".npz"))
    blobs = {}
    for phase in ("dev", "test"):
        identical += same_arrays(a / phase / "artifact.npz", b / phase / "artifact.npz")
        for fname in ("metrics.json", "report.json"):
            path = Path(phase) / fname
            raw = (a / path).read_bytes()
            if raw != (b / path).read_bytes():
                raise ValueError(f"Replay mismatch {name}/{path}")
            blobs[path] = raw.replace(b"\r\n", b"\n")
    result = {
        "audit": checks,
        "identical_arrays": identical,
        "identical_json_sha256": {
            p.as_posix(): hashlib.sha256(v).hexdigest() for p, v in blobs.items()
        },
    }
    for p, payload in blobs.items():
        (out / name / p).parent.mkdir(parents=True, exist_ok=True)
        (out / name / p).write_bytes(payload)
    (out / name / "replication.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
    )
    print(name, identical, "identical arrays", checks["correction_checks"], "correction checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("second", type=Path, help="Path to the second .local/002 directory")
    p.add_argument("--primary", type=Path, default=Path(".local/002"))
    p.add_argument("--inputs", type=Path, default=Path(".local"))
    p.add_argument("--dest", type=Path, default=Path("results/002"))
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["social", "news", "bgl", "earlier"],
        choices=["social", "news", "bgl", "earlier"],
    )
    args = p.parse_args()
    for name in args.datasets:
        collect(name, args.primary, args.second, args.inputs, args.dest)
