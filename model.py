"""Causal count forecasters. The timestamp of every feature is the bin that just closed."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def lag(x, h):
    if h == 0:
        return x
    if h < 0:
        raise ValueError("negative lag")
    y = np.zeros_like(x)
    y[h:] = x[:-h]
    return y


def avg(x, k):
    c = np.cumsum(x, axis=0, dtype=np.float64)
    return ((c - lag(c, k)) / k).astype(x.dtype)


def cos(x, y):
    return np.einsum("tsf,tsf->ts", x, y)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def numeric(y, clock, day, h):
    """One row per source at t, all features observable at the bin close."""
    n, s = y.shape
    azimuth = (clock + h) * 2 * np.pi / day
    daily = np.stack([lag(y, day * j - h) for j in range(1, 8)], axis=-1)
    anchor = np.median(daily, axis=-1)
    shared = [
        np.broadcast_to(v[:, None], y.shape)
        for v in (np.sin(azimuth), np.cos(azimuth), np.sin(azimuth / 7), np.cos(azimuth / 7))
    ]
    local = [lag(y, l) for l in (0, 1, 2, 3, day - 1, day, day + 1, 7 * day)]
    for k in (3, day, 7 * day):
        m = avg(y, k)
        local += [m, np.sqrt(np.maximum(avg(y * y, k) - m * m, 0)), y - m]
    local += [
        anchor,
        daily[..., 0],
        daily[..., -1],
        daily.mean(-1),
        daily.std(-1),
        y - lag(y, day),
        avg(y - lag(y, day), 3),
        avg((y == 0).astype(float), day),
    ]
    # A compact online design, independently fitted for each stream.
    design = np.stack(
        [
            np.ones_like(y),
            y,
            lag(y, 1),
            avg(y, 3),
            avg(y, day),
            lag(y, day),
            anchor,
            daily[..., 0],
            *shared,
        ],
        axis=-1,
    )
    onehot = np.broadcast_to(np.eye(s)[None], (n, s, s))
    cross = np.concatenate([y, y - lag(y, day), avg(y, 3)], axis=1)
    features = np.concatenate(
        [
            np.stack(local + shared, axis=-1),
            onehot,
            np.broadcast_to(cross[:, None, :], (n, s, 3 * s)),
        ],
        axis=-1,
    )
    return features, design, anchor


def adaptive(x, y, h, start, decay=0.997):
    """Discounted ridge. A pair (t-h, t) enters immediately before predicting t+h."""
    n, s, d = x.shape
    p = np.broadcast_to(np.eye(d) / 4, (s, d, d)).copy()
    coef = np.zeros((s, d))
    out = np.zeros_like(y)
    for t in range(start, n):
        if t >= start + h:
            u = x[t - h]
            pu = np.einsum("sij,sj->si", p, u)
            g = pu / (decay + (u * pu).sum(-1, keepdims=True))
            coef += g * (y[t] - (coef * u).sum(-1))[:, None]
            p = (p - g[:, :, None] * pu[:, None, :]) / decay
            p = (p + p.transpose(0, 2, 1)) * 0.5
        out[t] = (x[t] * coef).sum(-1)
    return np.clip(out, 0, 20)


def surprise(y, x, day):
    e = y - lag(adaptive(x, y, 1, 7 * day), 1)
    # The innovation is signed. Estimate its scale strictly before seeing y_t.
    z = np.clip(e / (0.2 + lag(avg(np.abs(e), 7 * day), 1)), -6, 6)
    return np.stack(
        [
            z,
            abs(z),
            avg(z, 3),
            avg(abs(z), day),
            np.broadcast_to(z.mean(1, keepdims=True), z.shape),
            np.broadcast_to(abs(z).max(1, keepdims=True), z.shape),
        ],
        axis=-1,
    )


def semantics(raw, day):
    """Subtract a prior week of background before comparing nonnegative directions."""
    stripped = np.maximum(raw - lag(avg(raw, 7 * day), 1), 0)
    e = normalize(stripped)
    fields = [np.linalg.norm(stripped, axis=-1)]
    for l in (1, 3, day, day * 7):
        fields.append(cos(e, lag(e, l)))
    for l in (0, 1, 3):
        a = np.einsum("tif,tjf->tij", e, lag(e, l))
        if a.shape[1] > 1:
            a[:, np.arange(a.shape[1]), np.arange(a.shape[1])] = 0
        fields.extend([a.max(-1), a.mean(-1)])
    return e, np.stack(fields, axis=-1)


def analogues(e, day):
    """Store only the best four matches whose longest response has already matured."""
    n, s, _ = e.shape
    candidates = np.arange(day, 7 * day + 1)
    sims = np.empty((n, s, len(candidates)), np.float32)
    for j, d in enumerate(candidates):
        sims[:d, :, j] = 0
        sims[d:, :, j] = cos(e[d:], e[:-d])
    top = np.argpartition(-sims, kth=3, axis=-1)[..., :4]
    weight = np.take_along_axis(sims, top, axis=-1) ** 4
    age = candidates[top]
    prior = np.maximum(np.arange(n)[:, None, None] - age, 0)
    return prior, weight


def retrieved(memory, y, h):
    prior, w = memory
    p = np.arange(y.shape[1])[None, :, None]
    now = np.arange(len(y))[:, None, None]
    # For early empty slots a zero weight must not trigger a future read.
    response = y[np.minimum(prior + h, now), p] - y[prior, p]
    return np.stack([w.max(-1), (response * w).sum(-1) / (1e-4 + w.sum(-1))], axis=-1)


def neighbor_weights(e, l, mode):
    """Weight each target's eligible peers. Keep self out of all permutations."""
    s = e.shape[1]
    mask = (~np.eye(s, dtype=bool)) if s > 1 else np.ones((1, 1), bool)
    if mode == "uniform":
        return (mask / mask.sum(axis=1, keepdims=True))[None]
    sim = np.einsum("tif,tjf->tij", e, lag(e, l)) ** 2
    sim *= mask[None]
    weights = sim / (0.1 + sim.sum(-1, keepdims=True))
    if mode == "rotated":
        for i in range(s):
            peers = np.flatnonzero(mask[i])
            weights[:, i, peers] = weights[:, i, np.roll(peers, 1)]
    elif mode == "mass":
        weights = weights.sum(-1, keepdims=True) * (mask / mask.sum(axis=1, keepdims=True))[None]
    elif mode != "aligned":
        raise ValueError(mode)
    return weights


def alignment(e, z, mode="aligned"):
    """Transfer source surprises to a target along observed lexical overlap."""
    fields = []
    for l in (0, 1, 3):
        if z.shape[1] == 1 and l == 0:
            continue
        weights = neighbor_weights(e, l, mode)
        v = lag(z, l)[:, None, :]
        fields.extend([(weights * v).sum(-1), (weights * abs(v)).sum(-1)])
    return np.stack(fields, axis=-1)


def tree(x, y, anchor, h, train, origins):
    fitted = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.07,
        max_leaf_nodes=15,
        max_iter=85,
        l2_regularization=2,
        min_samples_leaf=24,
        early_stopping=False,
        random_state=20261230,
    )

    def select(index):
        return x[index].reshape(-1, x.shape[-1])

    fitted.fit(select(train), (y[train + h] - anchor[train]).ravel())
    response = fitted.predict(select(origins)).reshape(len(origins), -1)
    return np.clip(anchor[origins] + response, 0, 20)


def forecast(counts, text, lengths, clock, day, horizons, train, origins):
    """Return forecasts in count units. The routine has no access to anomaly labels."""
    y = np.log1p(counts)
    amt = np.stack([lengths > 0, np.log1p(lengths), np.log1p(lengths / (1 + counts))], axis=-1)
    _, design, _ = numeric(y, clock, day, 1)
    fb = surprise(y, design, day)

    def signals(raw, control=False):
        e, sem = semantics(raw, day)
        mem = analogues(e, day)
        z = surprise(y, np.concatenate([design, amt, sem], axis=-1), day)
        modes = ["aligned"]
        if not control:
            modes += ["uniform"]
            if y.shape[1] > 1:
                modes += ["rotated", "mass"]
        return sem, mem, z, {m: alignment(e, z[..., 0], m) for m in modes}

    real = signals(text)
    old = signals(lag(text, day * 7), control=True)
    forecasts = {}
    for h in horizons:
        base, design, anchor = numeric(y, clock, day, h)
        reports = {
            "last": y[origins],
            "seasonal": lag(y, day - h)[origins],
            "ridge": adaptive(design, y, h, day * 7)[origins],
        }
        blocks = {"numeric": [base], "amount": [base, amt], "numeric_feedback": [base, fb]}
        for shifted, (sem, mem, z, links) in enumerate([real, old]):
            common = [base, amt, sem, retrieved(mem, y, h)]
            if shifted:
                blocks["delayed"] = common + [z, links["aligned"]]
                continue
            blocks.update(
                text=common,
                feedback=common + [z],
                unweighted=common + [z, links["uniform"]],
                full=common + [z, links["aligned"]],
            )
            if "rotated" in links:
                for mode in ("rotated", "mass"):
                    blocks[mode] = common + [z, links[mode]]
        for arm, v in blocks.items():
            reports[arm] = tree(np.concatenate(v, axis=-1), y, anchor, h, train, origins)
        for arm, report in reports.items():
            forecasts.setdefault(arm, []).append(np.expm1(report))
    return {arm: np.stack(rows, axis=-1) for arm, rows in forecasts.items()}
