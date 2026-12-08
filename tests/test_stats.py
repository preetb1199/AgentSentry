import numpy as np

from agentsentry.analysis import stats as st


def test_wilson_basic():
    ci = st.wilson(0, 120)
    assert ci.point == 0.0
    assert 0.0 <= ci.lo <= ci.hi <= 1.0
    assert ci.lo == 0.0 and 0.0 < ci.hi < 0.05  # zero events -> small upper bound
    full = st.wilson(50, 50)
    assert full.point == 1.0 and full.hi == 1.0


def test_rule_of_three():
    assert abs(st.rule_of_three_upper(300) - 0.01) < 1e-9
    assert st.rule_of_three_upper(0) == 1.0


def test_auroc_perfect_and_random():
    labels = np.array([0, 0, 1, 1])
    assert st.auroc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert st.auroc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    # ties -> 0.5
    assert abs(st.auroc(labels, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9


def test_auroc_single_class_is_nan():
    import math

    assert math.isnan(st.auroc(np.array([1, 1]), np.array([0.5, 0.6])))


def test_cluster_bootstrap_auroc_ci_contains_point():
    rng = np.random.default_rng(0)
    clusters = []
    for _ in range(40):
        lab = rng.integers(0, 2, size=3)
        sc = lab + rng.normal(0, 0.3, size=3)
        clusters.append((lab, sc))
    ci = st.cluster_bootstrap_auroc(clusters, n_boot=300, seed=1)
    assert ci.lo <= ci.point <= ci.hi


def test_mcnemar_exact_symmetry_and_significance():
    assert st.mcnemar_exact(0, 0) == 1.0
    assert st.mcnemar_exact(5, 5) == 1.0
    assert st.mcnemar_exact(20, 0) < 0.01  # strongly discordant


def test_paired_rate_bootstrap_diff_sign():
    pairs = [(1, 0)] * 30 + [(1, 1)] * 10
    a, b, diff = st.paired_rate_bootstrap(pairs, n_boot=300, seed=0)
    assert a.point > b.point
    assert diff.lo > 0  # a reliably higher than b


def test_holm_monotone():
    adj = st.holm_bonferroni({"x": 0.001, "y": 0.02, "z": 0.3}, alpha=0.05)
    assert adj["x"]["reject"] is True
    assert adj["x"]["p_adj"] <= adj["y"]["p_adj"] <= adj["z"]["p_adj"]


def test_pareto_front():
    pts = [(0.9, 0.9, "a"), (0.8, 0.8, "b"), (0.95, 0.5, "c")]
    front = set(st.pareto_front(pts))
    assert "a" in front and "c" in front and "b" not in front
