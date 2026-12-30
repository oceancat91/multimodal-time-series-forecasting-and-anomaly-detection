"""Synthetic verification of delayed online correction and the independent gate."""

import numpy as np
import pytest

from audit_online import CONTROLS, check_correction, decision


def brute_force(base, raw, y, h, day):
    """Only endpoints and empirical kinks can be the leftmost absolute-loss optimum."""
    out = base.copy()
    for t in range(21 * day + h, len(y)):
        past = slice(max(21 * day, t - h - 14 * day + 1), t - h + 1)
        for s in range(y.shape[1]):
            d = raw[past, s] - base[past, s]
            r = y[past.start + h : t + 1, s] - base[past, s]
            k = d != 0
            a = np.unique(np.clip(np.r_[0.0, 1.0, r[k] / d[k]], 0, 1))
            loss = abs(r - a[:, None] * d).sum(1)
            m = a[np.flatnonzero(loss <= loss.min() + 1e-10)[0]]
            out[t, s] += m * (raw[t, s] - base[t, s])
    return out


@pytest.mark.parametrize("h", [1, 3, 4])
def test_mature_and_expired_observations(h):
    rng = np.random.default_rng(44831)
    base = rng.integers(3, 10, (300, 3)).astype(float)
    raw = base + rng.integers(-3, 4, base.shape)
    y = rng.integers(1, 13, base.shape)
    issued = brute_force(base, raw, y, h, 4)
    assert check_correction(base, raw, issued, y, h, 4) == issued.size
    issued[150, 0] = raw[150, 0] + 10
    with pytest.raises(ValueError, match="convex hull"):
        check_correction(base, raw, issued, y, h, 4)


def test_tie_and_no_history():
    base = np.full((80, 1), 4.0)
    raw = base.copy()
    raw[24:] = 8.0
    y = base.copy()
    y[25] = 8.0
    issued = brute_force(base, raw, y, 1, 1)
    assert issued[24] == 4 and issued[25] == 8 and issued[26] == 4
    check_correction(base, raw, issued, y, 1, 1)
    for index in (24, 25, 26):
        wrong = issued.copy()
        wrong[index] = 6.0
        with pytest.raises(ValueError, match="minimizer"):
            check_correction(base, raw, wrong, y, 1, 1)


def test_matched_gate_uses_all_controls():
    gains = {k: {"percent": 2.0, "ci95": [0.1, 10]} for k in CONTROLS | {"ridge"}}
    errors = np.ones((2, 25, 3, 3))
    errors[1] *= 2
    assert decision(["full", "ridge"], errors, "ridge", gains)["passed"]
    gains["mass"]["ci95"][0] = 0.0
    assert not decision(["full", "ridge"], errors, "ridge", gains)["passed"]
    gains["mass"]["ci95"][0] = 0.1
    errors[0, :, 1, :] = 2
    assert decision(["full", "ridge"], errors, "ridge", gains)["wins_vs_selected"] == 2
