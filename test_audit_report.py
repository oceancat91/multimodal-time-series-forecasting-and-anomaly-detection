"""Small, independent checks with no real data."""

import numpy as np
import pytest

from audit_report import CONTROLS, SEED, calibrate, check_window, gate, paired


def test_origin_alignment_and_first_score():
    y = np.arange(24)[:, None]
    t = np.arange(5, 12)
    day = 4
    truth = np.stack([y[t + 1], y[t + 1], y[t + 4]], axis=2)
    labels = y % 2
    alarm = np.zeros((2, len(t), 1))
    for i, idx in enumerate(t):
        values = np.log1p(y[idx - 4 : idx, 0])
        mu = np.median(values)
        alarm[1, i, 0] = (np.log1p(idx) - mu) / (0.1 + 1.4826 * np.median(abs(values - mu)))
    z = dict(
        pred=np.tile(truth[None], (2, 1, 1, 1)),
        origin=t,
        labels=labels[t],
        truth=truth,
        horizons=[1, 1, 4],
        previous=np.array([[5], [5]]),
        arms=np.array(["full", "rolling"]),
        alarm=alarm,
    )
    check_window(z, y, labels, t, day)
    z["previous"][0, 0] = 12
    with pytest.raises(AssertionError):
        check_window(z, y, labels, t, day)


def test_threshold_skips_positives_and_unlabelled():
    scores = np.tile(np.arange(103)[:, None], (1, 2))[None]
    labels = np.full((103, 2), -1)
    labels[:, 0] = np.arange(103) >= 101
    np.testing.assert_array_equal(calibrate(scores, labels), [[99, 0]])


@pytest.mark.parametrize("width", [4, 7, 32])
def test_weights_match_draws_including_partial_blocks(width):
    x = np.linspace(0.2, 4, 23)
    loss = np.stack((x, x[::-1]))
    result = paired(["full", "numeric"], loss, width)["numeric"]
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, len(x), size=(2000, (len(x) + width - 1) // width))
    idx = ((starts[:, :, None] + np.arange(width)) % len(x)).reshape(2000, -1)[:, : len(x)]
    samples = 100 * (1 - x[idx].mean(1) / x[::-1][idx].mean(1))
    np.testing.assert_allclose(result["ci95"], np.quantile(samples, [0.025, 0.975]), atol=1e-10)
    assert abs(result["percent"]) < 1e-10


def test_gates_are_conjunctive_and_strict():
    def errors(v):
        return {str(i): dict(mae=[n]) for i, n in enumerate(v)}

    metrics = dict(full=errors([1, 1, 1, 3]), numeric=errors([2] * 4))
    gains = {k: dict(percent=2.0, ci95=[0.1, 4.0]) for k in CONTROLS | {"ridge"}}
    assert gate(metrics, gains, "ridge", None)["forecast_gate"]["passed"]
    gains["mass"]["ci95"][0] = 0
    assert not gate(metrics, gains, "ridge", None)["forecast_gate"]["passed"]

    def labeled(hits):
        return dict(bgl=dict(detection=dict(events=4, hits=hits, fp=1, neg=100)))

    rows = dict(numeric=labeled(1), full=labeled(3), ridge=labeled(2))
    assert gate(rows, {}, None, "ridge")["detection_gate"]["passed"]
    rows["ridge"] = labeled(3)
    assert not gate(rows, {}, None, "ridge")["detection_gate"]["passed"]
