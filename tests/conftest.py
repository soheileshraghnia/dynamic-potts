"""Shared fixtures."""
import numpy as np
import pytest

from dynamic_potts import PottsModel


@pytest.fixture
def two_node():
    """Symmetric two-node, three-category Potts model with fields."""
    J = np.array([[0.0, 0.7], [0.7, 0.0]])
    a = np.array([[0.2, -0.1, 0.0], [-0.3, 0.0, 0.4]])
    return PottsModel([3, 3], interaction_matrix=J, external_fields=a, beta=1.0)


@pytest.fixture
def three_node():
    """Chain 0-1-2 with q = (2, 3, 2) (heterogeneous categories)."""
    J = np.array([
        [0.0, 0.5, 0.0],
        [0.5, 0.0, 0.6],
        [0.0, 0.6, 0.0],
    ])
    return PottsModel([2, 3, 2], interaction_matrix=J, beta=1.2)


@pytest.fixture
def het_q():
    """One q=4 node coupled to one q=2 node."""
    J = np.array([[0.0, 0.9], [0.9, 0.0]])
    return PottsModel([4, 2], interaction_matrix=J, beta=0.8)
