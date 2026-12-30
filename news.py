"""Replay UCI 432 by publication date. See NEWS.md for the observation assumptions."""

import argparse
import hashlib
import json
import shutil
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer

URL = (
    "https://archive.ics.uci.edu/static/public/432/"
    "news+popularity+in+multiple+social+media+platforms.zip"
)
SHA256 = "5b8a7a10c8942a611da33d0fd4df7cb100f9f1b47d49a73fd13b142624f66f81"
TOPICS = ("economy", "microsoft", "obama", "palestine")
COLUMNS = ("PublishDate", "Topic", "Title", "Headline")
START = "2015-11-11"
STOP = "2016-07-07"
WIDTH = 2048


def verify(path):
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != SHA256:
        raise ValueError(f"Unexpected UCI archive SHA-256 {actual}")


def download(path):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".zip.part")
    for attempt in range(3):
        try:
            with urlopen(URL, timeout=180) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            verify(temp)
            temp.replace(path)
            return
        except (OSError, IncompleteRead, ValueError):
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def aggregate(frame, start=START, stop=STOP):
    """Create a fixed grid. Every article contributes to a single topic and time bin."""
    clock = pd.to_datetime(frame["PublishDate"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    if clock.isna().any():
        raise ValueError("Missing publication timestamp")
    grid = pd.date_range(start, stop, freq="2h", inclusive="left")
    keep = (clock >= start) & (clock < stop)
    rows = frame.loc[keep, list(COLUMNS)]
    t = grid.get_indexer(clock[keep].dt.floor("2h"))
    s = pd.Index(TOPICS).get_indexer(rows["Topic"])
    if (t < 0).any() or (s < 0).any():
        raise ValueError("Unknown news topic or invalid time bin")
    shape = (len(grid), len(TOPICS))
    group = np.ravel_multi_index((t, s), shape)
    size = len(grid) * len(TOPICS)
    counts = np.bincount(group, minlength=size).astype(np.int64).reshape(shape)
    docs = (rows["Title"].fillna("") + " " + rows["Headline"].fillna("")).str.strip()
    lengths = np.zeros(size, dtype=np.int64)
    np.add.at(lengths, group, docs.str.len().to_numpy(dtype=np.int64))

    encode = HashingVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        alternate_sign=False,
        binary=True,
        norm=None,
        n_features=WIDTH,
        dtype=np.float32,
    )
    vectors = np.zeros((size, WIDTH), dtype=np.float32)
    for offset in range(0, len(docs), 8192):
        # Binary hashing caps repetitions per article. No corpus-level fit or IDF.
        batch = docs.iloc[offset : offset + 8192]
        keys, inverse = np.unique(group[offset : offset + len(batch)], return_inverse=True)
        incidence = csr_matrix(
            (np.ones(len(batch), dtype=np.float32), (inverse, np.arange(len(batch)))),
            shape=(len(keys), len(batch)),
        )
        vectors[keys] += (incidence @ encode.transform(batch)).toarray()
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)
    return {
        "times": grid.to_numpy(dtype="datetime64[h]"),
        "counts": counts,
        "lengths": lengths.reshape(shape),
        "labels": -np.ones_like(counts),
        "text": vectors.reshape(*shape, WIDTH),
        "sources": np.asarray(TOPICS),
    }


def prepare(archive, out):
    download(archive)
    with ZipFile(archive) as z, z.open("Data/News_Final.csv") as f:
        frame = pd.read_csv(f, usecols=list(COLUMNS), encoding="utf-8", keep_default_na=False)
    data = aggregate(frame)
    if len(frame) != 93239 or data["counts"].sum(axis=0).tolist() != [33348, 21245, 28555, 8599]:
        raise ValueError("Unexpected UCI row counts")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    print(
        json.dumps(
            {
                "archive_sha256": SHA256,
                "rows": len(frame),
                "bins": len(data["times"]),
                "kept": int(data["counts"].sum()),
                "topics": TOPICS,
                "counts": data["counts"].sum(axis=0).tolist(),
                "empty_bins": (data["counts"] == 0).sum(axis=0).tolist(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".local/uci432.zip"))
    parser.add_argument("--out", type=Path, default=Path(".local/news.npz"))
    opts = parser.parse_args()
    prepare(opts.archive, opts.out)
