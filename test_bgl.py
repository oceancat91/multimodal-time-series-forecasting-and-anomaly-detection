"""Leakage and calendar checks independent of the full BGL download."""

import hashlib

import numpy as np
import pytest

import bgl


def line(hour, body=b"compute event", alert=b"-", severity=b"INFO", node=b"N9"):
    fields = [
        alert,
        str(3600 * hour + 3).encode(),
        b"date",
        node,
        b"time",
        node,
        b"type",
        b"component",
        severity,
        body,
    ]
    return b" ".join(fields) + b"\n"


def test_hourly_boundaries_gaps_labels_and_text():
    records = [line(0), line(1), line(1, alert=b"ALERT"), line(3, body=b""), line(4)]
    data, audit = bgl.aggregate(records)
    np.testing.assert_array_equal(data["times"], np.arange(1, 4).astype("datetime64[h]"))
    assert data["counts"].tolist() == [[2], [0], [1]]
    assert data["labels"].tolist() == [[1], [0], [0]]
    assert data["lengths"].tolist() == [[26], [0], [0]]
    assert audit["rows"] == 5 and audit["alert_rows"] == 1
    assert audit["empty_hours"] == 1
    assert data["text"].shape == (3, 1, 256)
    np.testing.assert_allclose(np.linalg.norm(data["text"], axis=2), [[1], [0], [0]])
    assert audit["log_sha256"] == hashlib.sha256(b"".join(records)).hexdigest()


def test_label_header_and_future_records_do_not_change_features():
    normal = [line(0), line(1), line(2), line(3)]
    changed = [
        line(0),
        line(1, alert=b"A", severity=b"FATAL", node=b"other"),
        line(2, body=b"different text"),
        line(2),
        line(3),
    ]
    x, _ = bgl.aggregate(normal)
    y, _ = bgl.aggregate(changed)
    assert x["labels"][0, 0] != y["labels"][0, 0]
    for name in ("times", "counts", "lengths", "text"):
        np.testing.assert_array_equal(x[name][0], y[name][0])
    assert not np.array_equal(x["text"][1], y["text"][1])
    assert bgl.encode(b"ERROR n54 4590 15:40 repeated") == bgl.encode(b"repeated")


def test_malformed_or_short_data_fail():
    with pytest.raises(ValueError, match="Malformed"):
        bgl.aggregate([b"missing fields\n"])
    with pytest.raises(ValueError, match="No full"):
        bgl.aggregate([line(0), line(1)])


def test_archive_integrity(tmp_path, monkeypatch):
    path = tmp_path / "archive.zip"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        bgl.download(path)
    monkeypatch.setattr(bgl, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    bgl.download(path)


def test_fetch_order_and_single_block_responses(tmp_path, monkeypatch):
    import io

    payload = b"abcdefghijklm"
    monkeypatch.setattr(bgl, "ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(bgl, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(bgl, "BLOCK", 5)

    for status in [206, 200]:

        def respond(req, timeout):
            lo, hi = map(int, req.headers["Range"].split("=")[1].split("-"))
            response = io.BytesIO(payload[lo : hi + 1] if status == 206 else payload)
            response.status = status
            return response

        monkeypatch.setattr(bgl, "urlopen", respond)
        path = tmp_path / f"data-{status}.zip"
        bgl.download(path)
        assert path.read_bytes() == payload
