"""Energy-function tests against hand-computed values.

The reference energy is
    H(x) = -sum_{i<j} J_ij I(x_i = x_j) - sum_i a_{i, x_i}.
Every expected number below was computed by hand from this definition.
"""
import numpy as np
import pytest

from dynamic_potts import PottsModel, energy, exact_distribution, local_energy


def test_manual_energy_two_node(two_node):
    # J01 = 0.7, a = [[0.2, -0.1, 0], [-0.3, 0, 0.4]]
    # x = (0, 0): match -> -(0.7) - (0.2 + -0.3) = -0.7 + 0.1 = -0.6
    assert energy(two_node, np.array([0, 0])) == pytest.approx(-0.6)
    # x = (1, 1): -(0.7) - (-0.1 + 0) = -0.7 + 0.1 = -0.6
    assert energy(two_node, np.array([1, 1])) == pytest.approx(-0.6)
    # x = (2, 2): -(0.7) - (0 + 0.4) = -1.1
    assert energy(two_node, np.array([2, 2])) == pytest.approx(-1.1)
    # x = (0, 1): no match, fields 0.2 + 0 = 0.2 -> H = -0.2
    assert energy(two_node, np.array([0, 1])) == pytest.approx(-0.2)
    # x = (0, 2): - (0.2 + 0.4) = -0.6
    assert energy(two_node, np.array([0, 2])) == pytest.approx(-0.6)
    # x = (2, 0): - (0 + -0.3) = 0.3
    assert energy(two_node, np.array([2, 0])) == pytest.approx(0.3)


def test_manual_energy_heterogeneous(het_q):
    # J01 = 0.9; q = (4, 2); a = 0
    assert energy(het_q, np.array([0, 0])) == pytest.approx(-0.9)
    assert energy(het_q, np.array([1, 1])) == pytest.approx(-0.9)
    assert energy(het_q, np.array([2, 0])) == pytest.approx(0.0)
    assert energy(het_q, np.array([3, 1])) == pytest.approx(0.0)


def test_energy_vectorised_matches_scalar(three_node):
    X = np.array([
        [0, 0, 0],
        [0, 1, 1],
        [1, 2, 1],
        [1, 1, 0],
    ])
    vec = energy(three_node, X)
    for k, x in enumerate(X):
        assert vec[k] == pytest.approx(energy(three_node, x))


def test_local_energy_is_global_difference(two_node):
    """H_i(c) - H_i(d) must equal H(x with x_i=c) - H(x with x_i=d)."""
    x = np.array([0, 1])
    base = np.array([2, 1])  # slot to vary
    for c in range(3):
        for d in range(3):
            xc, xd = base.copy(), base.copy()
            xc[0], xd[0] = c, d
            diff_global = energy(two_node, xc) - energy(two_node, xd)
            diff_local = local_energy(two_node, 0, c, x) - local_energy(two_node, 0, d, x)
            assert diff_global == pytest.approx(diff_local)


def test_partition_function_two_node(two_node):
    """Z = sum_x exp(-beta H(x)) computed by hand for the two-node model.

    Configurations (i, j) with beta = 1:
      (0,0): -0.6 ; (0,1): 0.2 ; (0,2): -0.6
      (1,0): -(-0.1-0.3)= 0.4 ; (1,1): -0.6 ; (1,2): 0.1-0.4-0 = -0.3
      (2,0): 0.3 ; (2,1): -0.4 ; (2,2): -1.1
    Z = e^{0.6}+e^{-0.2}+e^{0.6}+e^{-0.4}+e^{0.6}+e^{0.3}+e^{-0.3}+e^{0.4}+e^{1.1}
    """
    expected_H = np.array([-0.6, -0.2, -0.6, 0.4, -0.6, -0.3, 0.3, 0.0, -1.1])
    X, p, Z = exact_distribution(two_node)
    H = np.array([energy(two_node, x) for x in X])
    assert np.allclose(np.sort(H), np.sort(expected_H))
    assert Z == pytest.approx(np.exp(-expected_H).sum())
    assert p.sum() == pytest.approx(1.0)


def test_directed_model_requires_symmetrization_for_exact():
    J = np.array([[0.0, 0.5], [0.9, 0.0]])
    m = PottsModel([2, 2], interaction_matrix=J, directed=True)
    with pytest.raises(ValueError):
        exact_distribution(m)
    sym = m.symmetrized()
    assert sym.J[0, 1] == pytest.approx(0.7)


def test_symmetric_matrix_enforced():
    J = np.array([[0.0, 0.5], [0.9, 0.0]])
    with pytest.raises(ValueError):
        PottsModel([2, 2], interaction_matrix=J)
