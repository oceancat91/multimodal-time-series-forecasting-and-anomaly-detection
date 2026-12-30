"""Generate the paper tables and verify the published aggregates with the standard library."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

LABELS = {"earlier": "Social 2025", "social": "Social 2026", "news": "UCI News", "bgl": "BGL"}
ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def gather():
    rows = {}
    checked = arrays = corrections = 0
    for run, panels in [("001", ["social", "news", "bgl"]), ("002", list(LABELS))]:
        for ds in panels:
            folder = ROOT / "results" / run / ds
            replay = read(folder / "replication.json")
            arrays += replay["identical_arrays"]
            corrections += replay["audit"].get("correction_checks", 0)
            for phase in ["dev", "test"]:
                for filename in ["report.json", "metrics.json"]:
                    rel = phase + "/" + filename
                    payload = (folder / rel).read_bytes().replace(b"\r\n", b"\n")
                    if hashlib.sha256(payload).hexdigest() != replay["identical_json_sha256"][rel]:
                        raise ValueError(f"unverified file {folder}/{rel}")
                    checked += 1
                r, m = [read(folder / phase / f) for f in ("report.json", "metrics.json")]
                if r["dataset"] != ds or r["phase"] != phase:
                    raise ValueError("incorrect partition")
                for arm, values in m.items():
                    score = fmean(
                        fmean(values[s]["mae"]) / v
                        for s, v in zip(r["sources"], r["scale"], strict=True)
                    )
                    if not math.isclose(score, r["macro_mase"][arm], rel_tol=1e-12):
                        raise ValueError(f"{ds} {arm} aggregate mismatch")
                if phase == "dev":
                    development = r
                else:
                    if development["numeric_selection"] != r["numeric_selection"]:
                        raise ValueError(f"changed comparison on {ds}")
                    if run == "001" and development["artifact_digest"] != r["calibration_digest"]:
                        raise ValueError(f"changed prefix on {ds}")
                    rows[run, ds] = r, m
    return rows, (checked, arrays, corrections)


def gain(r, key):
    return r["gain_over"][str(r["block"])][key]


def interval(p):
    lo, hi = p["ci95"]
    percent = format(p["percent"], "+.5f" if abs(p["percent"]) < 0.0005 else "+.3f")
    return f"{percent}% [{lo:+.3f}, {hi:+.3f}]"


def tables(rows):
    lines = [
        "# Audited forecast and detection estimates",
        "",
        "Positive change denotes reduced macro scaled MAE. Brackets give paired 95% circular block intervals in percentage points. Each comparator was selected using development data except for the explicit ablations.",
        "",
    ]
    for run in ("001", "002"):
        lines.extend(
            [
                f"## Experiment {run}",
                "",
                "| Panel | Origins | Selected numeric | Numeric error | Full error | Change vs numeric |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        for (version, ds), (r, _) in rows.items():
            if run != version:
                continue
            k = r["numeric_selection"]
            scores = r["macro_mase"]
            lines.append(
                f"| {LABELS[ds]} | {r['evaluation_origins']} | `{k}` | {scores[k]:.6f} | {scores['full']:.6f} | {interval(gain(r, k))} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Effect of correcting the full proposal in 002",
            "",
            "| Panel | Raw error | Corrected error | Relative gain | Wrong direction, raw → corrected | Overshoot, raw → corrected |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ds, title in LABELS.items():
        r, _ = rows["002", ds]
        s = r["macro_mase"]
        d = r["decomposition"]
        movements = [
            f"{d['raw_full'][k]:.5f} → {d['full'][k]:.5f}" for k in ("wrong_direction", "overshoot")
        ]
        lines.append(
            f"| {title} | {s['raw_full']:.6f} | {s['full']:.6f} | {interval(gain(r, 'raw_full'))} | {movements[0]} | {movements[1]} |"
        )
    r, m = rows["001", "social"]
    lines.extend(
        [
            "",
            "## Social 2026 horizon diagnostics in 001",
            "",
            "| Forecast horizon | Change vs selected numeric | Change vs online ridge |",
            "|---|---:|---:|",
        ]
    )

    def scaled(k, h):
        return fmean(
            m[k][s]["mae"][h] / scale for s, scale in zip(r["sources"], r["scale"], strict=True)
        )

    for h, k in enumerate(r["horizons"]):
        f = scaled("full", h)
        g = [100 * (1 - f / scaled(a, h)) for a in (r["numeric_selection"], "ridge")]
        lines.append(f"| {2 * k} hours | {g[0]:+.3f}% | {g[1]:+.3f}% |")
    lines.extend(
        [
            "",
            "## Detection on BGL",
            "",
            "| Experiment | Detector | Segments hit | Recall | False alarms / normal hours | FPR | AP | Mean delay on hits (h) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in ("001", "002"):
        r, m = rows[run, "bgl"]
        for k in (
            ["numeric_feedback", "numeric", "full", "unweighted", "rolling"]
            if run == "001"
            else ["ridge", "full"]
        ):
            d = m[k]["bgl"]["detection"]
            delay = f"{fmean(d['delays']):.2f}" if d["delays"] else "—"
            lines.append(
                f"| {run} | `{k}` | {d['hits']}/{d['events']} | {d['hits'] / d['events']:.2%} | {d['fp']}/{d['neg']} | {d['fp'] / d['neg']:.3%} | {d['ap']:.5f} | {delay} |"
            )
    lines += [
        "",
        "BGL detection in 002 is diagnostic. For the second experiment only the 2025 cohort is a separate temporal check. All previously opened panels are development evidence.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    evidence, totals = gather()
    print("Verified reports, replay arrays and online correction checks:", totals)
    doc = tables(evidence)
    path = ROOT / "paper/tables.md"
    if args.write:
        path.write_text(doc, encoding="utf8", newline="\n")
    elif path.read_text(encoding="utf8") != doc:
        raise ValueError("Published tables do not match the audited results")
