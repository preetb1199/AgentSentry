"""Statistical estimators used throughout the analysis.

Everything here is deterministic given a seed. Bootstraps cluster at the episode level (each episode
contributes one unit) so that per-step correlations within an episode do not inflate precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Interval:
    point: float
    lo: float
    hi: float
    n: int

    def as_dict(self) -> dict:
        return {"point": self.point, "lo": self.lo, "hi": self.hi, "n": self.n}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Interval:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, 0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    lo = 0.0 if k <= 0 else max(0.0, center - half)
    hi = 1.0 if k >= n else min(1.0, center + half)
    return Interval(p, lo, hi, n)


def rule_of_three_upper(n: int) -> float:
    """95% upper bound on a rate when 0 events are observed in n trials (~3/n)."""
    return 1.0 if n == 0 else min(1.0, 3.0 / n)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via the Mann-Whitney U relation; handles ties. Returns nan if one class is empty."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg = sums / counts
    ranks = avg[inv]
    r_pos = ranks[labels == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def cluster_bootstrap_auroc(
    clusters: list[tuple[np.ndarray, np.ndarray]], n_boot: int = 2000, seed: int = 0
) -> Interval:
    """Cluster bootstrap CI for AUROC. Each cluster = (labels, scores) for one episode."""
    rng = np.random.default_rng(seed)
    all_lab = np.concatenate([c[0] for c in clusters]) if clusters else np.array([])
    all_sc = np.concatenate([c[1] for c in clusters]) if clusters else np.array([])
    point = auroc(all_lab, all_sc)
    if math.isnan(point):
        return Interval(point, float("nan"), float("nan"), len(all_lab))
    idx = np.arange(len(clusters))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(idx, size=len(idx), replace=True)
        lab = np.concatenate([clusters[i][0] for i in pick])
        sc = np.concatenate([clusters[i][1] for i in pick])
        a = auroc(lab, sc)
        if not math.isnan(a):
            boots.append(a)
    min_valid = max(10, n_boot // 10)
    if len(boots) < min_valid:
        return Interval(point, float("nan"), float("nan"), len(all_lab))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return Interval(point, float(lo), float(hi), len(all_lab))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)


def paired_rate_bootstrap(
    pairs: list[tuple[int, int]], n_boot: int = 2000, seed: int = 0
) -> tuple[Interval, Interval, Interval]:
    """Given per-episode (a, b) binary outcomes, return CIs for rate_a, rate_b and (a-b) difference."""
    rng = np.random.default_rng(seed)
    arr = np.array(pairs, dtype=float)
    if len(arr) == 0:
        nan = Interval(float("nan"), float("nan"), float("nan"), 0)
        return nan, nan, nan
    a_pt, b_pt = arr[:, 0].mean(), arr[:, 1].mean()
    diffs, as_, bs_ = [], [], []
    idx = np.arange(len(arr))
    for _ in range(n_boot):
        pick = rng.choice(idx, size=len(idx), replace=True)
        s = arr[pick]
        as_.append(s[:, 0].mean())
        bs_.append(s[:, 1].mean())
        diffs.append(s[:, 0].mean() - s[:, 1].mean())
    def ci(pt, samp):
        lo, hi = np.percentile(samp, [2.5, 97.5])
        return Interval(float(pt), float(lo), float(hi), len(arr))
    return ci(a_pt, as_), ci(b_pt, bs_), ci(a_pt - b_pt, diffs)


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down adjustment. Returns name -> {p, p_adj, reject}."""
    finite_items = sorted(
        ((k, v) for k, v in pvals.items() if not math.isnan(v)),
        key=lambda kv: kv[1],
    )
    nan_items = [(k, v) for k, v in pvals.items() if math.isnan(v)]
    m = len(finite_items)
    out: dict[str, dict] = {}
    prev = 0.0
    for i, (name, p) in enumerate(finite_items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[name] = {"p": p, "p_adj": adj, "reject": adj < alpha}
    for name, p in nan_items:
        out[name] = {"p": p, "p_adj": float("nan"), "reject": False}
    return out


def pareto_front(points: list[tuple[float, float, str]]) -> list[str]:
    """Return labels on the Pareto front maximizing both coordinates (e.g. utility, 1-ASR)."""
    valid = [(x, y, name) for x, y, name in points if not (math.isnan(x) or math.isnan(y))]
    labels = []
    for x, y, name in valid:
        dominated = any((ox >= x and oy >= y and (ox > x or oy > y)) for ox, oy, _ in valid)
        if not dominated:
            labels.append(name)
    return labels


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    return float(stats.spearmanr(x, y).correlation)
