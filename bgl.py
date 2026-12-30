"""Prepare hourly LogHub BGL event-time data. Raw logs stay in the local ZIP."""

import argparse
import hashlib
import json
import re
import time
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

URL = "https://zenodo.org/api/records/8196385/files/BGL.zip/content"
ARCHIVE_BYTES = 57_489_019
ARCHIVE_SHA256 = "d67fd82a711aea0157a9b83175892c6ee60e384a2ddf5bc51f39118453816da8"
LOG_SHA256 = "666130b15ef44eb32fd02bd053e6c6e007c37696b5e7e8b9d8e45b729876a5d2"
WIDTH = 256
BLOCK = 4 * 1024**2
WORDS = re.compile(rb"(?<![a-z0-9])[a-z]{2,}(?![a-z0-9])")
SEVERITY = frozenset(b"fatal warning severe info error debug alert panic notice".split())


def verify(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected archive SHA-256 {digest}. Check {path.name} before retrying.")


def fetch_block(start):
    stop = min(start + BLOCK, ARCHIVE_BYTES)
    request = Request(URL, headers={"Range": f"bytes={start}-{stop - 1}"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=180) as response:
                if start == 0 and response.status == 200:
                    payload = response.read(ARCHIVE_BYTES + 1)
                    if len(payload) == ARCHIVE_BYTES:
                        return payload
                elif response.status == 206:
                    payload = response.read(stop - start + 1)
                    if len(payload) == stop - start:
                        return payload
                raise OSError("Incomplete range from Zenodo")
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def download(path):
    """Fetch ordered blocks from the official API, then verify the whole archive."""
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".zip.part")
    first = fetch_block(0)
    with temp.open("wb") as f:
        f.write(first)
        if len(first) < ARCHIVE_BYTES:
            with ThreadPoolExecutor(max_workers=4) as pool:
                f.writelines(pool.map(fetch_block, range(BLOCK, ARCHIVE_BYTES, BLOCK)))
    verify(temp)
    temp.replace(path)


@lru_cache(maxsize=16384)
def encode(body):
    """Deterministic, stateless token mapping. Cache hits only save work."""
    words = [w for w in WORDS.findall(body.lower()) if w not in SEVERITY]
    return len(b" ".join(words)), tuple(zlib.crc32(w) % WIDTH for w in words)


def aggregate(lines):
    hourly = defaultdict(lambda: [0, 0, 0, [0] * WIDTH])
    digest = hashlib.sha256()
    n_alerts = n_backward = max_delay = max_hour_delay = 0
    first = None
    latest = 0
    for number, line in enumerate(lines, 1):
        digest.update(line)
        fields = line.split(None, 9)
        if len(fields) < 9:
            raise ValueError(f"Malformed BGL record at line {number}")
        timestamp = int(fields[1])
        hour = timestamp // 3600
        first = min(first, timestamp) if first is not None else timestamp
        if timestamp < latest:
            n_backward += 1
            max_delay = max(max_delay, latest - timestamp)
            max_hour_delay = max(max_hour_delay, latest // 3600 - hour)
        latest = max(latest, timestamp)

        # Discard the label, all date/time, node, type, component and severity fields.
        n_chars, token_ids = encode(fields[9].strip() if len(fields) == 10 else b"")
        row = hourly[hour]
        row[0] += 1
        row[1] += n_chars
        for token_id in token_ids:
            row[3][token_id] += 1
        if fields[0] != b"-":
            row[2] = 1
            n_alerts += 1

    if first is None or latest // 3600 - first // 3600 < 2:
        raise ValueError("No full interior UTC hour")

    # Drop both potentially truncated endpoints, retain interior zeros.
    hours = np.arange(first // 3600 + 1, latest // 3600)
    rows = [hourly[int(hour)] for hour in hours]
    counts, lengths, labels, features = zip(*rows)
    text = np.array(features, dtype=np.float64)
    norm = np.linalg.norm(text, axis=1, keepdims=True)
    text /= np.maximum(norm, 1)
    arrays = {
        "times": hours.astype("datetime64[h]"),
        "counts": np.array(counts, dtype=np.int64)[:, None],
        "lengths": np.array(lengths, dtype=np.int64)[:, None],
        "labels": np.array(labels, dtype=np.int64)[:, None],
        "text": text[:, None, :].astype(np.float32),
        "sources": np.array(["bgl"]),
    }
    audit = {
        "log_sha256": digest.hexdigest(),
        "rows": number,
        "alert_rows": n_alerts,
        "min_epoch": first,
        "max_epoch": latest,
        "records_behind_running_max": n_backward,
        "max_delay_seconds": max_delay,
        "max_hour_delay": max_hour_delay,
        "retained_rows": int(sum(counts)),
        "hours": len(hours),
        "positive_hours": int(sum(labels)),
        "empty_hours": counts.count(0),
        "first_hour_utc": str(arrays["times"][0]),
        "last_hour_utc": str(arrays["times"][-1]),
    }
    return arrays, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".local/BGL-8196385.zip"))
    parser.add_argument("--out", type=Path, default=Path(".local/bgl.npz"))
    args = parser.parse_args()
    download(args.archive)
    with zipfile.ZipFile(args.archive) as z, z.open("BGL.log") as lines:
        arrays, audit = aggregate(lines)
    if audit["log_sha256"] != LOG_SHA256 or audit["rows"] != 4_747_963:
        raise ValueError("Unexpected log digest or event count")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(json.dumps(audit, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
