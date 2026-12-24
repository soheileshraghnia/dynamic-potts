"""Synthetic recovery smoke tests for the six-process CPTSD-shaped topology.

These tests check software behavior under known artificial generating models.
They are not empirical validation or parameter recovery for CPTSD participants.
"""
import numpy as np
import pytest

from dynamic_potts import (
    PottsModel, exact_distribution, fit_pseudo_likelihood,
    fit_transition_pseudo_likelihood, simulate,
)


def cptsd_model(beta=1.0, fields=None):
    J = np.zeros((6, 6), dtype=float)
    edges = [
        (0, 2, 0.8), (0, 5, 0.7), (2, 5, 0.8),
        (1, 3, 0.8), (1, 4, 0.7), (3, 4, 0.7),
        (0, 1, 0.3), (2, 4, 0.25), (3, 5, 0.25), (0, 3, 0.2),
    ]
    for i, j, w in edges:
        J[i, j] = J[j, i] = w
    return PottsModel([3] * 6, interaction_matrix=J,
                      external_fields=fields, beta=beta)


def _upper_edge_mask(J):
    return np.triu(J != 0, 1)


def test_cptsd_shaped_equilibrium_pseudolikelihood_recovers_known_couplings():
    fields = np.array([
        [0.20, -0.10, 0.00], [0.00, 0.12, -0.08], [-0.10, 0.22, 0.00],
        [0.10, 0.00, -0.12], [0.00, 0.15, -0.05], [0.12, -0.08, 0.00],
    ])
    model = cptsd_model(beta=1.2, fields=fields)
    X, p, _ = exact_distribution(model)
    rng = np.random.default_rng(20261028)
    data = X[rng.choice(len(X), size=8_000, p=p)]

    fit = fit_pseudo_likelihood(model, data)
    edge_mask = _upper_edge_mask(model.J)
    truth = model.kappa[edge_mask]
    estimate = fit.kappa[edge_mask]

    assert fit.converged
    assert np.all(np.isfinite(estimate))
    assert np.mean(np.abs(estimate - truth)) < 0.08
    assert np.max(np.abs(estimate - truth)) < 0.20


def test_cptsd_shaped_transition_pseudolikelihood_recovers_synchronous_rho():
    model = cptsd_model(beta=1.0, fields=np.zeros((6, 3)))
    rho_true = 0.45
    panel = simulate(model, n_steps=8_000, schedule="parallel",
                     persistence=rho_true, random_state=109).states
    fit = fit_transition_pseudo_likelihood(model, panel, fit_rho=True)
    edge_mask = _upper_edge_mask(model.J)

    assert fit.converged
    assert panel.shape == (8_000, 6)
    assert np.all(np.isfinite(fit.rho))
    assert np.mean(np.abs(fit.rho - rho_true)) < 0.15
    assert np.mean(np.abs(fit.kappa[edge_mask] - model.kappa[edge_mask])) < 0.12
