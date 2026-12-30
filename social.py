"""Reconstruct historical content and counts from the restricted Social Sense archive."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

PLATFORMS = ("bilibili", "douyin", "kuaishou", "weibo", "xhs")
EXPECTED = "42d5d51e1ede29e839d0ec7f7def6f658a36faaa0de5231687e5703bb4b2ffc7"
START = "2026-01-01"
STOP = "2026-08-19"  # exclusive, common complete dates
WIDTH = 2048


def prepare(path, out):
    with path.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    if digest != EXPECTED:
        raise ValueError(f"Archive mismatch: {digest}")
    frame = pd.read_csv(path, usecols=["platform", "publish_time", "text"], low_memory=False)
    stamp = (
        pd.to_datetime(frame.publish_time, utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
    )
    idx = pd.date_range(START, STOP, freq="2h", inclusive="left")
    active = (stamp >= START) & (stamp < STOP)
    frame = frame.loc[active].copy()
    frame["bin"] = idx.get_indexer(stamp[active].dt.floor("2h"))
    frame["source"] = pd.Index(PLATFORMS).get_indexer(frame.platform)
    if not (frame[["bin", "source"]] >= 0).all().all():
        raise ValueError("unknown source or time")
    shape = (len(idx), len(PLATFORMS))
    counts = np.zeros(shape, dtype=np.int64)
    lengths = np.zeros_like(counts)
    text = np.zeros((*shape, WIDTH), np.float32)
    # Within-record n-grams only. No learned vocabulary, IDF, likes, handles or time-sorted ranking.
    encode = HashingVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        n_features=WIDTH,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
        lowercase=True,
    )
    doc = frame.text.fillna("").str.replace(r"https?://\S+|@[\w\-]+", " ", regex=True).str.strip()
    for (t, s), records in doc.groupby([frame.bin, frame.source], sort=False):
        counts[t, s] = len(records)
        lengths[t, s] = records.str.len().sum()
        # Limit the contribution of any one repetitive post.
        matrix = encode.transform(records.str.slice(0, 384))
        matrix.data.fill(1)
        v = np.asarray(matrix.sum(axis=0)).ravel()
        text[t, s] = v / max(np.linalg.norm(v), 1e-8)
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out,
        times=idx.to_numpy(dtype="datetime64[h]"),
        counts=counts,
        lengths=lengths,
        text=text,
        labels=-np.ones_like(counts),
        sources=PLATFORMS,
    )
    print(f"sha256={digest} bins={len(idx)} archived_records={counts.sum(axis=0).tolist()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path(".local/social.npz"))
    args = p.parse_args()
    prepare(args.archive, args.out)
