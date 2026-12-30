"""Regression tests of forecast issuance, delay controls and evaluation timing."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

import experiment as exp
import model


def test_calendar_and_matured_analogues():
    t = np.arange("2026-01-01", "2026-08-19", np.timedelta64(2, "h"), dtype="datetime64[h]")
    d, h, a, b = exp.plan("social", t)
    assert (d, h, a, b) == (12, [1, 3, 12], 1620, 2172)
    assert a - 1 == max(np.arange(21 * d, a - d)) + max(h)
    assert b - 1 == max(np.arange(a, b - d)) + max(h)
    with pytest.raises(ValueError):
        exp.plan("social", np.delete(t, 600))
    rng = np.random.default_rng(40)
    e = model.normalize(rng.random((300, 4, 12)))
    indices, _ = model.analogues(e, 12)
    origins = np.arange(300)[:, None, None]
    assert np.all(indices[84:] + 12 <= origins[84:])
    assert np.all(indices[84:] + 84 >= origins[84:])


def test_self_never_returns_through_rotation():
    rng = np.random.default_rng(11)
    e = model.normalize(rng.random((64, 5, 20)))
    for shift in (0, 1, 3):
        w = model.neighbor_weights(e, shift, "aligned")
        other = model.neighbor_weights(e, shift, "rotated")
        assert not np.allclose(w, other)
        np.testing.assert_array_equal(np.sort(w, axis=2), np.sort(other, axis=2))
        for mode in ("rotated", "mass", "aligned", "uniform"):
            u = model.neighbor_weights(e, shift, mode)
            assert np.all(np.diagonal(u, axis1=1, axis2=2) == 0)
        np.testing.assert_allclose(w.sum(-1), model.neighbor_weights(e, shift, "mass").sum(-1))
    z = np.ones((64, 5))
    np.testing.assert_allclose(model.alignment(e, z, "mass"), model.alignment(e, z))
    assert np.count_nonzero(model.alignment(np.zeros_like(e), z)) == 0


def test_ridge_only_learns_from_observed_pairs():
    rng = np.random.default_rng(331)
    x = rng.normal(size=(52, 3, 6))
    y = rng.random((52, 3))
    for h in (1, 4, 12):
        prediction = model.adaptive(x, y, h, 0, decay=1)
        for t in (h, 28, 51):
            for j in range(3):
                u = x[: t - h + 1, j]
                target = y[h : t + 1, j]
                coef = np.linalg.solve(4 * np.eye(u.shape[1]) + u.T @ u, u.T @ target)
                np.testing.assert_allclose(
                    prediction[t, j], np.clip(x[t, j] @ coef, 0, 20), atol=1e-12
                )


def test_prediction_prefix_invariance_across_all_arms():
    rng = np.random.default_rng(449)
    n, s, cut = 178, 4, 154
    counts = rng.poisson(4, (n, s))
    vectors = model.normalize(rng.random((n, s, 16), dtype=np.float32))
    lengths = counts * 3

    def run():
        with threadpool_limits(limits=1):
            return model.forecast(
                counts,
                vectors,
                lengths,
                np.arange(n),
                4,
                [1, 4],
                np.arange(84, 120),
                np.arange(124, cut + 1),
            )

    first = run()
    counts[cut + 1 :] = 999
    vectors[cut + 1 :] = 0
    lengths[cut + 1 :] = 1
    changed = run()
    for k in first:
        np.testing.assert_array_equal(first[k], changed[k], err_msg=k)


def test_alarm_uses_previous_forecast():
    n = 160
    counts = np.arange(n)[:, None]
    labels = np.zeros_like(counts)
    out = {"perfect": (counts + 1)[:, :, None], "rolling": counts[:, :, None]}
    z = exp.window(out, 0, labels, counts, 12, [1], 50, 130, ["test"])
    assert z["alarm"][0].max() == 0
    assert z["previous"][0, 0] == 50
    np.testing.assert_array_equal(z["truth"], z["pred"][0])
    z["labels"][3] = 1
    z["alarm"][0, 3] = 100
    assert exp.calibrate(z)[0, 0] == 0


def test_paired_resampling_uses_same_origins():
    x = np.linspace(1, 10, 250)
    arms = ["numeric", "full"]
    gain = exp.paired(np.stack([x, x * 0.9]), arms, 33)["numeric"]
    np.testing.assert_allclose([gain["percent"], *gain["ci95"]], 10, atol=1e-10)
