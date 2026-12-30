"""Hand-calculated checks for the independent score reconstruction."""

import json

import numpy as np
import pytest

from independent import detection, recompute, verify


def fixture_data():
    truth = np.arange(28, dtype=np.uint64).reshape(7, 2, 2)
    return {
        "arms": np.array(["joint"]),
        "horizons": np.array([1, 6]),
        "sources": np.array(["labeled", "unlabeled"]),
        "truth": truth,
        "pred": np.array([truth + [[1, 2], [3, 4]]]),
        "alarm": np.array([[[s, 0] for s in [0.6, 0.9, 0.9, 0.6, 0.1, 0.5, 0.4]]]),
        "labels": np.array([[y, -1] for y in [1, 1, 0, 1, 0, 1, 1]]),
        "threshold": np.array([[0.6, 0]]),
    }


def test_archive_roundtrip_and_tied_scores(tmp_path):
    # Tied scores contribute their entire group before computing precision.
    # AP = (1/2 + 2*3/4 + 4/5 + 5/6) / 5. Equality to the cutoff is silent.
    detection_report = {
        "ap": 109 / 150,
        "neg": 2,
        "events": 3,
        "hits": 1,
        "delays": [1],
        "fp": 1,
    }
    report = {
        "joint": {
            "labeled": {"mae": [1, 2], "detection": detection_report},
            "unlabeled": {"mae": [3, 4], "detection": None},
        }
    }
    archive, metrics = tmp_path / "toy.npz", tmp_path / "metrics.json"
    np.savez_compressed(archive, **fixture_data())
    metrics.write_text(json.dumps(report), encoding="utf8")
    checked = verify(archive, metrics)
    assert checked["numeric_checks"] == 10
    assert checked["max_abs_error"] < 1e-15
    for key, value in [("ap", 0.99), ("fp", True), ("delays", [0]), ("hits", 2), ("extra", 1)]:
        bad = json.loads(json.dumps(report))
        bad["joint"]["labeled"]["detection"][key] = value
        metrics.write_text(json.dumps(bad), encoding="utf8")
        with pytest.raises(ValueError, match="labeled.detection"):
            verify(archive, metrics)


def test_degenerate_prevalence_and_chronological_delays():
    scores = np.array([1, 1, 0, 0, 2, 2])
    empty = detection(np.zeros(6), scores, 1)
    assert empty == {"ap": 0, "neg": 6, "events": 0, "hits": 0, "delays": [], "fp": 2}
    full = detection(np.ones(6), scores, 1)
    assert full == {"ap": 1, "neg": 0, "events": 1, "hits": 1, "delays": [4], "fp": 0}
    partial = detection(np.array([1, 1, 0, 1, 1, 1]), scores, 0)
    assert partial["delays"] == [0, 1]


@pytest.mark.parametrize(
    "name,values",
    [
        ("sources", ["same", "same"]),
        ("horizons", [0, 6]),
        ("arms", [" "]),
        ("threshold", [[np.inf, 0]]),
        ("pred", np.zeros((1, 7, 2, 1))),
        ("labels", [[1, -1]] * 6 + [[1, 0]]),
        ("truth", np.empty((0, 2, 2))),
    ],
)
def test_bad_archive(name, values):
    archive = fixture_data()
    archive[name] = np.asarray(values)
    with pytest.raises(ValueError):
        recompute(archive)


def test_random_ties_against_sklearn_and_padded_event_boundaries():
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(871)
    for _ in range(500):
        n = rng.integers(2, 250)
        y = rng.integers(0, 2, size=n)
        score = rng.integers(0, 8, size=n)
        cutoff = rng.integers(0, 8)
        result = detection(y, score, cutoff)
        reference = average_precision_score(y, score) if y.any() else 0
        assert abs(result["ap"] - reference) < 1e-12

        boundaries = np.diff(np.r_[0, y, 0])
        starts = np.flatnonzero(boundaries == 1)
        stops = np.flatnonzero(boundaries == -1)
        expected = []
        for start, stop in zip(starts, stops, strict=True):
            fired = np.flatnonzero(score[start:stop] > cutoff)
            if fired.size:
                expected.append(int(fired[0]))
        assert result["events"] == len(starts)
        assert result["delays"] == expected
