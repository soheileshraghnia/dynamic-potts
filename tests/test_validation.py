"""Simulation semantics, Monte Carlo validation vs exact enumeration, and estimators."""
import numpy as np
import pytest

from dynamic_potts import (PottsModel, exact_distribution, fit_pseudo_likelihood,
                           fit_transition_pseudo_likelihood, lag_one_statistics,
                           simulate, simulate_vs_exact)


def test_simulation_shapes_and_recording(two_node):
    res = simulate(two_node, n_steps=1_000, burn_in=100, record_every=10,
                   random_state=42)
    assert res.states.shape == (90, 2)
    assert res.energies.shape == (90,)
    assert res.n_recorded == 90
    assert res.metadata["schedule_unit"] == "node update"


def test_reproducibility(two_node):
    r1 = simulate(two_node, n_steps=2_000, random_state=99)
    r2 = simulate(two_node, n_steps=2_000, random_state=99)
    assert np.array_equal(r1.states, r2.states)
    r3 = simulate(two_node, n_steps=2_000, random_state=100)
    assert not np.array_equal(r1.states, r3.states)


def test_initial_state_validation(two_node):
    with pytest.raises(ValueError):
        simulate(two_node, initial_state=[0, 5])
    with pytest.raises(ValueError):
        simulate(two_node, initial_state=[0])


def test_long_run_matches_exact(two_node):
    # Thinning changes only the retained diagnostic sample, not chain length.
    out = simulate_vs_exact(two_node, n_steps=300_000, burn_in=30_000,
                            seed=7, record_every=5)
    assert out["tv"] < 0.01, out["tv"]


def test_long_run_matches_exact_heterogeneous(three_node):
    out = simulate_vs_exact(three_node, n_steps=250_000, burn_in=25_000,
                            seed=8, record_every=5)
    assert out["tv"] < 0.015, out["tv"]


def test_sweep_and_random_agree_on_occupancy(two_node):
    X, p, _ = exact_distribution(two_node)
    for schedule in ("random", "sequential", "random_permutation"):
        # Record every second schedule unit to keep the statistical check
        # independent of large trajectory-storage/energy-vectorisation costs.
        # The 60,000-unit chain still yields 27,000 configurations per schedule.
        res = simulate(two_node, n_steps=60_000, burn_in=6_000,
                       record_every=2, schedule=schedule, random_state=17)
        index = {tuple(x): k for k, x in enumerate(X)}
        counts = np.zeros(len(X))
        for row in res.states:
            counts[index[tuple(row)]] += 1
        phat = counts / counts.sum()
        assert 0.5 * np.abs(phat - p).sum() < 0.015


def test_pseudo_likelihood_recovery_equilibrium():
    """Besag PL recovers kappa = beta*J and h = beta*a from static samples."""
    rng = np.random.default_rng(2024)
    J = np.array([[0.0, 0.55], [0.55, 0.0]])
    a = np.array([[0.3, -0.2, 0.0], [-0.1, 0.25, -0.05]])
    beta = 1.3
    m = PottsModel([3, 3], interaction_matrix=J, external_fields=a, beta=beta)
    X, p, _ = exact_distribution(m)
    data = X[rng.choice(len(X), size=6_000, p=p)]
    fit = fit_pseudo_likelihood(m, data)
    assert fit.converged
    assert fit.kappa[0, 1] == pytest.approx(beta * J[0, 1], abs=0.12)
    # fields identified up to per-node constant -> compare contrasts
    h0_contrast = fit.h[0, 0] - fit.h[0, 1]
    true_contrast = beta * (a[0, 0] - a[0, 1])
    assert h0_contrast == pytest.approx(true_contrast, abs=0.25)


def test_transition_pl_recovery_with_persistence():
    """Dynamic PL recovers coupling, fields, and rho when the interval
    assumption holds exactly (one synchronous re-evaluation per occasion,
    i.e. data generated with schedule='parallel')."""
    J = np.array([[0.0, 0.6], [0.6, 0.0]])
    a = np.array([[0.2, -0.1, 0.0], [0.0, 0.15, -0.2]])
    m = PottsModel([3, 3], interaction_matrix=J, external_fields=a, beta=1.0)
    rho = 0.8
    res = simulate(m, n_steps=20_000, schedule="parallel", persistence=rho,
                   random_state=5)
    fit = fit_transition_pseudo_likelihood(m, res.states, fit_rho=True)
    assert fit.converged
    assert fit.kappa[0, 1] == pytest.approx(0.6, abs=0.12)
    assert np.mean(fit.rho) == pytest.approx(rho, abs=0.2)


def test_transition_pl_rho_inflated_for_async_data():
    """When data come from the asynchronous chain (one random node update
    per interval), the unmodelled 'not selected' staying mass biases rho
    upward — documenting the interval assumption matters."""
    J = np.array([[0.0, 0.6], [0.6, 0.0]])
    m = PottsModel([3, 3], interaction_matrix=J, beta=1.0)
    res = simulate(m, n_steps=60_000, persistence=0.0, random_state=6)
    fit = fit_transition_pseudo_likelihood(m, res.states, fit_rho=True)
    assert np.mean(fit.rho) > 0.5  # inflated: staying mass from non-updated nodes


def test_lag_one_statistics_run():
    m = PottsModel([2, 2], interaction_matrix=np.array([[0.0, 0.5], [0.5, 0.0]]))
    res = simulate(m, n_steps=20_000, random_state=2)
    stats = lag_one_statistics(res.states)
    assert len(stats["stay_prob"]) == 2
    assert all(0 <= s <= 1 for s in stats["stay_prob"])


def test_persistence_increases_dwell_time():
    m = PottsModel([3], interaction_matrix=np.zeros((1, 1)), beta=1.0)
    # Thinning reduces trajectory storage; persistence remains visible even
    # over five-update lags and this keeps the suite fast on modest hardware.
    r0 = simulate(m, n_steps=100_000, record_every=5, random_state=3)
    r1 = simulate(m, n_steps=100_000, persistence=2.0, record_every=5, random_state=3)
    s0 = lag_one_statistics(r0.states)["stay_prob"][0]
    s1 = lag_one_statistics(r1.states)["stay_prob"][0]
    assert s1 > s0


def test_pseudo_likelihood_supports_heterogeneous_category_counts():
    """Feature construction uses equality indicators, not neighbour-state indices."""
    rng = np.random.default_rng(321)
    J = np.array([[0.0, 0.5], [0.5, 0.0]])
    model = PottsModel([2, 4], interaction_matrix=J, beta=0.8)
    X, p, _ = exact_distribution(model)
    data = X[rng.choice(len(X), size=2500, p=p)]
    fit = fit_pseudo_likelihood(model, data)
    assert fit.converged
    assert fit.kappa.shape == (2, 2)
    assert fit.h.shape == (2, 4)
    assert fit.h[0, 1] == pytest.approx(0.0)  # node 0's reference category
    assert fit.h[1, 3] == pytest.approx(0.0)  # node 1's reference category

    panel = simulate(model, n_steps=3000, schedule="parallel", random_state=19).states
    trans_fit = fit_transition_pseudo_likelihood(model, panel, fit_rho=True)
    assert trans_fit.converged
    assert trans_fit.rho.shape == (2,)


def test_estimators_reject_missing_or_invalid_category_codes(two_node):
    bad_data = np.array([[0, 0], [1, -1], [2, 2]])
    with pytest.raises(ValueError, match="invalid category|Missing data"):
        fit_pseudo_likelihood(two_node, bad_data)
    bad_panel = np.array([[0, 0], [1, 3]])
    with pytest.raises(ValueError, match="invalid category"):
        fit_transition_pseudo_likelihood(two_node, bad_panel)

def test_penalized_fit_does_not_report_standard_aic(two_node):
    data = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [1, 2], [2, 0]])
    fit = fit_pseudo_likelihood(two_node, data, l2=0.1)
    assert np.isnan(fit.aic)
