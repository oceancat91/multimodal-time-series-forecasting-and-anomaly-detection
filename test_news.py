"""Tests of the UCI publication-clock data transform."""

import hashlib
import io

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

import news


def fixture():
    return pd.DataFrame(
        [
            ("2015-11-10 23:59:59", "economy", "outside", ""),
            ("2015-11-11 00:00:00", "economy", "Alpha alpha", "Beta"),
            ("2015-11-11 01:59:59", "economy", "Gamma", ""),
            ("2015-11-11 02:00:00", "microsoft", "", ""),
            ("2015-11-11 06:00:00", "palestine", "Story", "Update"),
            ("2015-11-12 00:00:00", "obama", "outside", ""),
        ],
        columns=news.COLUMNS,
    )


def run(rows):
    return news.aggregate(rows, "2015-11-11", "2015-11-12")


def test_bin_edges_zeros_and_document_hashing():
    panel = run(fixture())
    assert panel["times"].dtype == np.dtype("datetime64[h]")
    assert panel["text"].dtype == np.float32
    assert panel["text"].shape == (12, 4, 2048)
    assert panel["sources"].tolist() == list(news.TOPICS)
    assert np.all(panel["labels"] == -1)
    assert panel["counts"].sum() == 4
    assert panel["counts"][:4].tolist() == [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
    assert panel["lengths"][0, 0] == len("Alpha alpha Beta") + len("Gamma")
    assert panel["lengths"][1, 1] == 0
    assert np.all(panel["text"][1:3] == 0)
    encode = HashingVectorizer(n_features=2048, ngram_range=(1, 2), norm=None, alternate_sign=False)
    expected = (encode.transform(["Alpha alpha Beta", "Gamma"]).toarray() > 0).sum(0)
    np.testing.assert_allclose(panel["text"][0, 0], expected / np.linalg.norm(expected))


def test_future_content_and_social_feedback_do_not_modify_prefix():
    raw = fixture()
    original = run(raw)
    raw["Facebook"] = 1000
    raw["SentimentTitle"] = -100
    raw["TS144"] = 123456
    raw.loc[4, "Headline"] = "A changed later story"
    revised = run(raw.sample(frac=1.0, random_state=7))
    for k in ("text", "lengths", "counts", "labels", "times"):
        np.testing.assert_array_equal(original[k][:3], revised[k][:3])
    assert not np.array_equal(original["text"][3], revised["text"][3])


def test_batch_boundary_and_empty_windows():
    raw = fixture().iloc[[1]]
    one = run(raw)
    many = run(pd.concat([raw] * 8193, ignore_index=True))
    assert many["counts"][0, 0] == 8193
    np.testing.assert_allclose(one["text"], many["text"])
    empty = run(fixture().iloc[[0, 5]])
    for k in ("text", "lengths", "counts"):
        assert not empty[k].any()


@pytest.mark.parametrize(
    ("key", "value"), [("Topic", "unknown"), ("PublishDate", "not a date"), ("PublishDate", None)]
)
def test_corrupt_source_or_timestamp_rejected(key, value):
    frame = fixture()
    frame.loc[2, key] = value
    with pytest.raises(ValueError):
        run(frame)


def test_archive_verification_and_cache(tmp_path, monkeypatch):
    path = tmp_path / "archive.zip"
    payload = b"sample"
    monkeypatch.setattr(news, "urlopen", lambda url, timeout: io.BytesIO(payload))
    monkeypatch.setattr(news, "SHA256", hashlib.sha256(payload).hexdigest())
    news.download(path)
    assert path.read_bytes() == payload
    monkeypatch.setattr(news, "urlopen", lambda *args, **kwargs: pytest.fail("cache bypassed"))
    news.download(path)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        news.download(path)
