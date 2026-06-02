"""
Four active learning query strategies.

Each function signature:
    fn(model, X_pool, X_labeled, y_labeled, scaler, k, rng) -> list[int]

where the returned indices are positions inside X_pool.
"""

import numpy as np


# ── helpers ────────────────────────────────────────────────────────────────────

def _pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Efficient ||a - b||² for all pairs (A: m×d, B: n×d) → m×n matrix."""
    AA = np.sum(A * A, axis=1)[:, None]
    BB = np.sum(B * B, axis=1)[None, :]
    AB = A @ B.T
    return np.maximum(AA + BB - 2.0 * AB, 0.0)


# ── strategies ─────────────────────────────────────────────────────────────────

def query_random(model, X_pool, X_labeled, y_labeled, scaler, k, rng):
    """Uniform random selection — baseline."""
    return list(rng.choice(len(X_pool), size=k, replace=False))


def query_uncertainty(model, X_pool, X_labeled, y_labeled, scaler, k, rng):
    """Select k points with the highest posterior standard deviation."""
    _, std = model.predict(X_pool, return_std=True)
    return list(np.argsort(std)[::-1][:k])


def query_greedy_x(model, X_pool, X_labeled, y_labeled, scaler, k, rng):
    """
    Greedy max-min distance in feature space.
    Sequentially pick the pool point farthest from the current labeled set.
    """
    selected  = []
    remaining = list(range(len(X_pool)))
    current   = X_labeled.copy()

    for _ in range(k):
        d2     = _pairwise_sq_dists(X_pool[remaining], current)
        min_d2 = d2.min(axis=1)
        best_i = int(np.argmax(min_d2))
        best   = remaining[best_i]

        selected.append(best)
        remaining.pop(best_i)
        current = np.vstack([current, X_pool[best]])

    return selected


def query_greedy_y(model, X_pool, X_labeled, y_labeled, scaler, k, rng):
    """
    Select k points whose predicted value deviates most from the labeled mean.
    Encourages exploration of under-represented output regions.
    Running mean is updated after each pick.
    """
    y_pred   = model.predict(X_pool)
    selected = []
    used     = np.zeros(len(X_pool), dtype=bool)
    mu       = float(np.mean(y_labeled)) if len(y_labeled) > 0 else float(np.mean(y_pred))

    for _ in range(k):
        dist       = np.abs(y_pred - mu)
        dist[used] = -np.inf
        j          = int(np.argmax(dist))
        selected.append(j)
        used[j]    = True
        mu = (mu * (len(y_labeled) + len(selected) - 1) + y_pred[j]) / \
             (len(y_labeled) + len(selected))

    return selected


STRATEGY_FNS = {
    "uncertainty": query_uncertainty,
    "greedy_x":    query_greedy_x,
    "greedy_y":    query_greedy_y,
    "random":      query_random,
}