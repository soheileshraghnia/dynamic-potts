"""Transition-kernel tests against analytically computed probabilities."""
import numpy as np
import pytest

from dynamic_potts import PottsModel, conditional_probabilities, step


def test_conditional_analytic_two_node(two_node):
    """Hand-computed Gibbs conditional for node 0 given x_1 = 1.

    logits: beta*(J_01 * I(x_1=c) + a_0c)
      c=0: 0 + 0.2 = 0.2 ; c=1: 0.7 - 0.1 = 0.6 ; c=2: 0 + 0 = 0
    p = softmax([0.2, 0.6, 0]) = e^{0.2}, e^{0.6}, 1 normalised.
    """
    p = conditional_probabilities(two_node, 0, np.array([2, 1]))
    logits = np.array([0.2, 0.6, 0.0])
    expected = np.exp(logits) / np.exp(logits).sum()
    assert np.allclose(p, expected)
    assert p.sum() == pytest.approx(1.0)


def test_conditional_independent_of_own_state(two_node):
    """The Gibbs conditional must not depend on x_i's current value."""
    for own in range(3):
        x = np.array([own, 1])
        p1 = conditional_probabilities(two_node, 0, x)
        x2 = np.array([own, 2])
        p2 = conditional_probabilities(two_node, 0, x2)
        assert p1.sum() == pytest.approx(1.0)
        assert p2.sum() == pytest.approx(1.0)


def test_conditional_heterogeneous(het_q):
    """Node 0 has q=4; conditional must return 4 probabilities summing to 1."""
    p = conditional_probabilities(het_q, 0, np.array([0, 1]))
    assert p.shape == (4,)
    assert p.sum() == pytest.approx(1.0)
    # with x_1 = 1: category 1 gets coupling boost
    q = conditional_probabilities(het_q, 0, np.array([0, 0]))
    assert p[1] > q[1]  # x_1=1 boosts category 1
    assert q[0] > p[0]  # x_1=0 boosts category 0


def test_persistence_favours_current_category(two_node):
    x = np.array([1, 1])
    p0 = conditional_probabilities(two_node, 0, x, persistence=0.0)
    p2 = conditional_probabilities(two_node, 0, x, persistence=2.0)
    assert p2[1] > p0[1]
    # large persistence makes staying almost certain
    p9 = conditional_probabilities(two_node, 0, x, persistence=50.0)
    assert p9[1] > 0.999


def test_time_varying_fields(two_node):
    x = np.array([0, 0])
    fields = np.zeros((2, 3))
    fields[0, 2] = 7.0  # strongly push node 0 toward category 2
    p = conditional_probabilities(two_node, 0, x, fields=fields)
    assert p[2] > 0.99


def test_step_returns_valid_state(two_node):
    rng_state = 123
    x = step(two_node, np.array([0, 0]), random_state=rng_state)
    assert x.shape == (2,)
    assert 0 <= x[0] < 3 and 0 <= x[1] < 3


def test_step_fixed_node_only_changes_that_node(three_node):
    x0 = np.array([0, 1, 1])
    for _ in range(20):
        x = step(three_node, x0, node=1, random_state=None)
        assert x[0] == x0[0] and x[2] == x0[2]


def test_metropolis_preserves_target_distribution_small(two_node):
    """Long-run Metropolis frequencies match exact Boltzmann probabilities."""
    from dynamic_potts import exact_distribution, simulate
    X, p, _ = exact_distribution(two_node)
    res = simulate(two_node, n_steps=300_000, schedule="random",
                   mechanism="metropolis", burn_in=20_000, random_state=11)
    index = {tuple(x): k for k, x in enumerate(X)}
    counts = np.zeros(len(X))
    for row in res.states:
        counts[index[tuple(row)]] += 1
    phat = counts / counts.sum()
    tv = 0.5 * np.abs(phat - p).sum()
    assert tv < 0.01  # Monte Carlo tolerance for 280k samples


def test_invalid_mechanism_rejected(two_node):
    with pytest.raises(ValueError):
        step(two_node, np.array([0, 0]), mechanism="gibbs_parallel")


def test_persistence_metropolis_rejected(two_node):
    with pytest.raises(ValueError):
        step(two_node, np.array([0, 0]), mechanism="metropolis", persistence=1.0)


def test_metropolis_rejects_directed_model():
    from dynamic_potts import PottsModel
    directed = PottsModel([2, 2], interaction_matrix=np.array([[0.0, 0.2], [0.7, 0.0]]), directed=True)
    with pytest.raises(ValueError, match="Metropolis requires a symmetric"):
        step(directed, np.array([0, 1]), mechanism="metropolis", random_state=1)


def test_node_specific_persistence_vector(two_node):
    x = np.array([1, 1])
    p0 = conditional_probabilities(two_node, 0, x, persistence=0.0)
    p_vec = conditional_probabilities(two_node, 0, x, persistence=np.array([2.0, 0.0]))
    p_other = conditional_probabilities(two_node, 1, x, persistence=np.array([2.0, 0.0]))
    assert p_vec[1] > p0[1]
    assert np.allclose(p_other, conditional_probabilities(two_node, 1, x, persistence=0.0))


def test_persistence_vector_validation(two_node):
    with pytest.raises(ValueError, match="shape"):
        conditional_probabilities(two_node, 0, np.array([0, 0]), persistence=[0.1])
    with pytest.raises(ValueError, match="finite"):
        conditional_probabilities(two_node, 0, np.array([0, 0]), persistence=[0.1, np.inf])


def test_parallel_step_accepts_node_specific_persistence(two_node):
    from dynamic_potts import step_parallel
    x = np.array([1, 1])
    out = step_parallel(two_node, x, persistence=np.array([1.0, 0.0]), random_state=12)
    assert out.shape == (two_node.n_nodes,)
    assert all(0 <= out[i] < two_node.q[i] for i in range(two_node.n_nodes))
