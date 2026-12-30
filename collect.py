"""Export an audited allowlist of aggregate files. Does not export predictions or features."""

import argparse
import json
from pathlib import Path

from verify_replay import verify


def publish(name, primary, replay, dest):
    check = verify(name, primary, replay)
    folder = dest / name
    folder.mkdir(parents=True, exist_ok=True)
    for rel in check["identical_json_sha256"]:
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((primary / name / rel).read_bytes().replace(b"\r\n", b"\n"))
    (folder / "replication.json").write_text(
        json.dumps(check, sort_keys=True, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(name, check["identical_arrays"], "identical arrays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("--primary", type=Path, default=Path(".local"))
    parser.add_argument("--dest", type=Path, default=Path("results/001"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["social", "news", "bgl"],
        choices=["social", "news", "bgl"],
    )
    args = parser.parse_args()
    for ds in args.datasets:
        publish(ds, args.primary, args.replay, args.dest)
