"""Edge cases and robustness."""
import numpy as np
import pytest

from dynamic_potts.exceptions import ModelError
from dynamic_potts import (Node, PottsModel, exact_distribution, simulate,
                           step)


def test_single_node_network():
    m = PottsModel([Node("only", 3)], interaction_matrix=np.zeros((1, 1)))
    X, p, _ = exact_distribution(m)
    assert p.shape == (3,)
    assert p.sum() == pytest.approx(1.0)
    res = simulate(m, n_steps=500, random_state=0)
    assert res.states.shape == (500, 1)


def test_isolated_nodes_two_node():
    m = PottsModel([2, 2], interaction_matrix=np.zeros((2, 2)))
    X, p, _ = exact_distribution(m)
    assert np.allclose(p, 0.25)


def test_disconnected_graph_still_ergodic(three_node):
    m = PottsModel([2, 2, 2],
                   interaction_matrix=np.diag([0, 0, 0]))
    res = simulate(m, n_steps=10_000, random_state=1)
    assert res.states.shape == (10_000, 3)


def test_zero_interactions_with_fields():
    a = np.array([[1.0, 0.0, -1.0], [0.5, -0.5, 0.0]])
    m = PottsModel([3, 3], interaction_matrix=np.zeros((2, 2)),
                   external_fields=a, beta=1.0)
    X, p, _ = exact_distribution(m)
    p0 = p[X[:, 0] == 0].sum()
    z0 = np.exp(1.0) + 1.0 + np.exp(-1.0)
    assert p0 == pytest.approx(np.exp(1.0) / z0)


def test_strong_coupling_lockstep():
    J = np.array([[0.0, 5.0], [5.0, 0.0]])
    m = PottsModel([3, 3], interaction_matrix=J, beta=2.0)
    res = simulate(m, n_steps=50_000, burn_in=5_000, random_state=4)
    agree = np.mean(res.states[:, 0] == res.states[:, 1])
    assert agree > 0.95


def test_heterogeneous_categories_simulation():
    m = PottsModel([4, 2, 5],
                   interaction_matrix=0.4 * (np.ones((3, 3)) - np.eye(3)))
    res = simulate(m, n_steps=5_000, random_state=6)
    assert res.states.shape == (5_000, 3)
    assert res.states[:, 0].max() < 4
    assert res.states[:, 1].max() < 2
    assert res.states[:, 2].max() < 5


def test_invalid_matrix_shape():
    with pytest.raises(ValueError):
        PottsModel([2, 2], interaction_matrix=np.zeros((3, 3)))


def test_invalid_beta():
    with pytest.raises(ValueError):
        PottsModel([2], interaction_matrix=np.zeros((1, 1)), beta=-1.0)


def test_invalid_fields_shape():
    with pytest.raises(ValueError):
        PottsModel([2, 2], interaction_matrix=np.zeros((2, 2)),
                   external_fields=np.zeros((3, 2)))


def test_invalid_state_in_step():
    m = PottsModel([2, 2], interaction_matrix=np.eye(2) * 0)
    with pytest.raises(ValueError):
        step(m, np.array([0, 7]), node=0, random_state=0)


def test_empty_nodes_rejected():
    with pytest.raises(Exception):
        PottsModel([], interaction_matrix=np.zeros((0, 0)))


def test_node_label_validation():
    with pytest.raises(ModelError):
        Node("x", 3, category_labels=["only-two"])
    with pytest.raises(ModelError):
        Node("x", 1)  # at least two categories


def test_burn_in_validation(two_node):
    with pytest.raises(ValueError):
        simulate(two_node, n_steps=100, burn_in=200)


def test_adjacency_mask():
    J = 0.5 * (np.ones((3, 3)) - np.eye(3))
    adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    m = PottsModel([2, 2, 2], interaction_matrix=J, adjacency=adj)
    assert m.J[0, 2] == 0.0
    assert m.J[0, 1] == 0.5
    assert m.n_edges == 2


def test_simulate_accepts_node_specific_persistence(two_node):
    res = simulate(two_node, n_steps=300, persistence=np.array([0.0, 1.5]), random_state=4)
    assert res.states.shape == (300, 2)
    assert res.metadata["persistence"] == [0.0, 1.5]
    assert res.to_dict()["persistence"] == [0.0, 1.5]


def test_simulate_panel_preserves_node_specific_persistence(two_node):
    from dynamic_potts.data import simulate_panel
    out = simulate_panel(two_node, n_occasions=8, sweeps_per_occasion=1,
                         burn_in=10, persistence=np.array([0.0, 1.0]), seed=17)
    assert out["panel"].shape == (8, 2)
    assert out["info"]["persistence"] == [0.0, 1.0]
