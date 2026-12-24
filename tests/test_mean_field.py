"""Mean-field checks: analytic phase-transition facts for the Potts model."""
import numpy as np
import pytest

from dynamic_potts import critical_beta_mf, mean_field_potts, spinodal_beta_mf, saddle_node_beta_mf


def test_disordered_solution_below_transition():
    """For beta < beta_c the only stable MF solution is z = 1/q."""
    for q in (2, 3, 4):
        beta = critical_beta_mf(q) * 0.8
        sols = mean_field_potts(beta, q)
        assert len(sols) == 1, (q, sols)
        assert sols[0] == pytest.approx(1.0 / q, abs=1e-4)


def test_q2_continuous_transition():
    """q=2: above beta_c = 2 the symmetric fixed point 1/2 is UNSTABLE and
    two stable ordered branches appear, symmetric around 1/2 (pitchfork)."""
    beta = 2.2
    sols = mean_field_potts(beta, 2)
    assert len(sols) == 2, sols
    # symmetric around 1/2
    assert sols[0] + sols[1] == pytest.approx(1.0, abs=1e-4)
    # both far from 1/2 (the bifurcation has opened)
    assert all(abs(s - 0.5) > 0.1 for s in sols)
    # below the transition only the disordered solution survives
    sols_below = mean_field_potts(1.8, 2)
    assert len(sols_below) == 1
    assert sols_below[0] == pytest.approx(0.5, abs=1e-4)


def test_q3_first_order_with_bistability():
    """q=3: between beta_c = 4 ln 2 and the spinodal beta = 3 the disordered
    solution 1/3 AND a high (reference-dominant) ordered solution coexist —
    the mean-field signature of a first-order transition and hysteresis."""
    beta_mid = 0.5 * (critical_beta_mf(3) + spinodal_beta_mf(3))
    sols = mean_field_potts(beta_mid, 3)
    assert len(sols) == 2, sols
    assert any(abs(s - 1.0 / 3) < 1e-3 for s in sols)   # disordered survives
    assert any(s > 0.6 for s in sols)                    # ordered branch present
    # the ordered branch sits far from 1/3: the jump is discontinuous
    ordered = [s for s in sols if abs(s - 1.0 / 3) > 0.02]
    assert max(ordered) - 1.0 / 3 > 0.3


def test_critical_beta_formula_values():
    assert critical_beta_mf(2) == pytest.approx(2.0)
    assert critical_beta_mf(3) == pytest.approx(4.0 * np.log(2.0))
    assert critical_beta_mf(4) == pytest.approx(2 * 3 * np.log(3) / 2)
    assert spinodal_beta_mf(3) == 3.0


def test_q3_ordered_branch_jump():
    """Just above beta_c the ordered branch sits far from 1/3 (jump)."""
    beta = critical_beta_mf(3) * 1.02
    sols = mean_field_potts(beta, 3)
    ordered = [s for s in sols if abs(s - 1.0 / 3) > 0.02]
    assert ordered, sols
    # the jump is substantial (first order)
    assert max(abs(s - 1.0 / 3) for s in ordered) > 0.1


def test_q3_saddle_node_reference_value():
    assert saddle_node_beta_mf(3) == pytest.approx(2.7456436, abs=1e-6)
    assert saddle_node_beta_mf(4) == pytest.approx(3.2187411, abs=1e-6)
    with pytest.raises(ValueError, match="q >= 3"):
        saddle_node_beta_mf(2)
