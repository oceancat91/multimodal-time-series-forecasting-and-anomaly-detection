import numpy as np
from threadpoolctl import threadpool_limits

from online import correct, decompose, predict


def test_exact_scalar_solution_and_ties():
    day = 3
    rng = np.random.default_rng(812)
    y, base, prop = rng.integers(0, 13, size=(3, 180, 2)).astype(float)
    for h in (1, 3):
        result = correct(y, base, prop, h, day)
        for t in range(180):
            for s in range(2):
                i = np.arange(max(21 * day, t - h - 14 * day + 1), t - h + 1)
                d = prop[i, s] - base[i, s]
                e = y[i + h, s] - base[i, s]
                mask = d != 0
                choices = np.unique(np.clip(np.r_[0.0, 1.0, e[mask] / d[mask]], 0, 1))
                cost = abs(e[:, None] - d[:, None] * choices).sum(0)
                alpha = choices[np.flatnonzero(cost <= np.min(cost) + 1e-10)[0]]
                np.testing.assert_allclose(
                    result[t, s], base[t, s] + alpha * (prop[t, s] - base[t, s]), atol=1e-9
                )


def test_all_arms_ignore_the_future():
    rng = np.random.default_rng(91)
    y = rng.poisson(5, (180, 3))
    t = rng.random((180, 3, 24), dtype=np.float32)

    def run():
        with threadpool_limits(limits=1):
            return predict(y, t, 3 * y, np.arange(len(y)), 4, [1, 4])

    initial = run()
    y[150:] = 999
    t[150:] = 0
    changed = run()
    for k in initial:
        np.testing.assert_array_equal(initial[k][:150], changed[k][:150], err_msg=k)


def test_zero_error_is_charged_as_wrong_direction():
    z = {
        "arms": np.array(["ridge", "full"]),
        "truth": np.array([[[1.0, 4.0, 5.0]]]),
        "pred": np.array([[[[1.0, 1.0, 1.0]]], [[[2.0, 5.0, 0.0]]]]),
    }
    g = decompose(z, np.ones(1))["full"]
    assert g["movement"] == 2 and g["wrong_direction"] == 2 / 3 and g["overshoot"] == 1 / 3
    assert g["net"] == 0
