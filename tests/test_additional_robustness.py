"""Additional edge-case checks added during the 2026-10-28 code audit."""
import numpy as np
import pytest

from dynamic_potts import (
    ModelError, Node, PottsModel, critical_beta_mf, exact_distribution,
    mean_field_potts, saddle_node_beta_mf, simulate, spinodal_beta_mf,
    step_parallel,
)
from dynamic_potts.data import insert_missingness, simulate_panel
from dynamic_potts.diagnostics import transition_counts, tv_distance_stationary
from dynamic_potts.energy import configurations, local_logits
from dynamic_potts.transitions import conditional_probabilities


def _model():
    return PottsModel([3, 3], np.array([[0.0, 0.5], [0.5, 0.0]]))


def test_public_conditionals_reject_fractional_states():
    m = _model()
    with pytest.raises(ValueError, match="integer category codes"):
        conditional_probabilities(m, 0, np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="integer category codes"):
        step_parallel(m, np.array([0.5, 1.0]), random_state=2)


def test_public_conditionals_reject_nonfinite_persistence():
    m = _model()
    with pytest.raises(ValueError, match="persistence must be a finite"):
        conditional_probabilities(m, 0, np.array([0, 1]), persistence=np.nan)


def test_local_logits_reject_malformed_context_fields():
    m = _model()
    with pytest.raises(ValueError, match="fields must be finite"):
        local_logits(m, 0, np.array([0, 1]), fields=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="fields must be finite"):
        local_logits(m, 0, np.array([0, 1]), fields=np.full((2, 3), np.nan))


@pytest.mark.parametrize("bad", [
    np.array([[0, 0], [-1, 1]]),
    np.array([[0, 0], [0.5, 1.0]]),
    np.array([[0, 0], [np.nan, 1]]),
])
def test_transition_counts_reject_invalid_state_codes(bad):
    with pytest.raises(ValueError, match="nonnegative integer"):
        transition_counts(bad)


def test_transition_counts_rejects_too_small_qmax():
    with pytest.raises(ValueError, match="q_max"):
        transition_counts(np.array([[0, 1], [1, 2]]), q_max=2)


def test_exact_enumeration_checks_space_before_allocating():
    m = PottsModel([3] * 20, np.zeros((20, 20)))
    with pytest.raises(ValueError, match="State space too large to enumerate"):
        configurations(m)
    with pytest.raises(ValueError, match="State space too large to enumerate"):
        exact_distribution(m)


def test_exact_probabilities_stay_normalized_if_partition_function_overflows():
    m = PottsModel([2, 2], np.array([[0.0, 350.0], [350.0, 0.0]]), beta=3.0)
    X, p, Z = exact_distribution(m)
    assert np.isinf(Z)
    assert np.all(np.isfinite(p))
    assert p.sum() == pytest.approx(1.0)
    assert p[np.where((X == np.array([0, 0])).all(axis=1))[0][0]] == pytest.approx(0.5)
    assert p[np.where((X == np.array([1, 1])).all(axis=1))[0][0]] == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [
    {"n_steps": 10.5},
    {"n_steps": 10, "burn_in": 1.5},
    {"n_steps": 10, "record_every": 0},
    {"n_steps": 10, "record_every": 2.5},
])
def test_simulation_rejects_invalid_integer_controls(kwargs):
    m = _model()
    with pytest.raises(ValueError):
        simulate(m, random_state=1, **kwargs)


def test_node_category_count_rejects_fractional_value():
    with pytest.raises(ValueError, match="positive integer"):
        Node("bad", 2.5)


def test_stationary_mc_diagnostic_rejects_empty_run():
    with pytest.raises(ValueError, match="max_iter must be a positive integer"):
        tv_distance_stationary(_model(), max_iter=0, seed=1)


def test_step_and_local_energy_reject_fractional_indices():
    from dynamic_potts import local_energy, step
    from dynamic_potts.energy import local_logits
    m = _model()
    with pytest.raises(ValueError, match="node must be an integer"):
        step(m, np.array([0, 1]), node=0.5, random_state=1)
    with pytest.raises(ValueError, match="node must be an integer"):
        local_logits(m, 0.5, np.array([0, 1]))
    with pytest.raises(ValueError, match="category must be an integer"):
        local_energy(m, 0, 1.5, np.array([0, 1]))


@pytest.mark.parametrize("bad_q", [2.5, np.nan, True])
def test_mean_field_helpers_reject_invalid_category_counts(bad_q):
    for fn in (critical_beta_mf, spinodal_beta_mf, saddle_node_beta_mf):
        with pytest.raises(ValueError):
            fn(bad_q)
    with pytest.raises(ValueError):
        mean_field_potts(1.0, bad_q)


def test_mean_field_potts_rejects_invalid_numeric_controls():
    with pytest.raises(ValueError, match="beta"):
        mean_field_potts(np.nan, 3)
    with pytest.raises(ValueError, match="beta"):
        mean_field_potts(-0.1, 3)
    with pytest.raises(ValueError, match="n_iter"):
        mean_field_potts(1.0, 3, n_iter=4.5)
    with pytest.raises(ValueError, match="tol"):
        mean_field_potts(1.0, 3, tol=0.0)


def test_model_rejects_nonfinite_identified_products():
    J = np.array([[0.0, 1e308], [1e308, 0.0]])
    with pytest.raises(ModelError, match="identified products"):
        PottsModel([2, 2], interaction_matrix=J, beta=2.0)


def test_exact_distribution_rejects_energy_overflow_not_nan_probabilities():
    J = np.full((3, 3), 1e308)
    np.fill_diagonal(J, 0.0)
    model = PottsModel([2, 2, 2], interaction_matrix=J, beta=1.0)
    with pytest.raises(ValueError, match="Energy/log weights overflowed"):
        exact_distribution(model)


def test_simulate_panel_rejects_invalid_design_counts():
    m = _model()
    for kwargs in (
        {"n_occasions": 4.5},
        {"n_occasions": 0},
        {"sweeps_per_occasion": 0},
        {"sweeps_per_occasion": 1.2},
        {"burn_in": -1},
        {"burn_in": 1.5},
    ):
        with pytest.raises(ValueError):
            simulate_panel(m, **kwargs)


@pytest.mark.parametrize("bad_rate", [-0.1, 1.01, np.nan, True])
def test_insert_missingness_rejects_invalid_rates(bad_rate):
    with pytest.raises(ValueError, match="rate"):
        insert_missingness(np.array([[0, 1], [1, 0]]), rate=bad_rate, seed=1)


def test_insert_missingness_rejects_fractional_or_nonmatrix_panels():
    with pytest.raises(ValueError, match="2-D array"):
        insert_missingness(np.array([0, 1]), seed=1)
    with pytest.raises(ValueError, match="integer category codes"):
        insert_missingness(np.array([[0.5, 1.0]]), seed=1)


def test_ema_panel_and_missingness_helpers_run_on_valid_synthetic_data():
    m = _model()
    out = simulate_panel(m, n_occasions=12, sweeps_per_occasion=2,
                         burn_in=20, seed=33)
    panel = out["panel"]
    assert panel.shape == (12, 2)
    assert np.all((panel >= 0) & (panel < 3))
    masked1 = insert_missingness(panel, rate=0.25, seed=44)
    masked2 = insert_missingness(panel, rate=0.25, seed=44)
    assert np.array_equal(masked1, masked2)
    assert masked1.shape == panel.shape
    assert np.all((masked1 == -1) | ((masked1 >= 0) & (masked1 < 3)))
