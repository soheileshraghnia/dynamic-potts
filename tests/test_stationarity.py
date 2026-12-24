"""Stationarity and detailed-balance tests (the mathematical heart of the package).

Claims verified here:
  1. random-order asynchronous Gibbs: Boltzmann is stationary AND
     detailed balance holds (pi(x)K(x,y) = pi(y)K(y,x));
  2. Metropolis mixture kernel: same properties;
  3. the parallel (synchronous) kernel does NOT preserve the Boltzmann
     distribution (total-variation distance bounded away from zero);
  4. fixed-order sweeps preserve stationarity but generally fail detailed
     balance; uniform random-permutation sweeps preserve stationarity and
     satisfy detailed balance;
  5. the persistence extension changes the stationary law.
"""
import numpy as np
import pytest

from dynamic_potts import (PottsModel, check_detailed_balance,
                           check_stationarity, exact_distribution, simulate,
                           tv_distance_stationary)


def test_random_gibbs_stationary_and_db(two_node):
    st = check_stationarity(two_node, mechanism="single_site_gibbs")
    assert st["passed"], st
    db = check_detailed_balance(two_node, mechanism="single_site_gibbs")
    assert db["passed"], db


def test_metropolis_stationary_and_db(two_node):
    st = check_stationarity(two_node, mechanism="metropolis")
    assert st["passed"], st
    db = check_detailed_balance(two_node, mechanism="metropolis")
    assert db["passed"], db


def test_stationarity_heterogeneous(three_node):
    st = check_stationarity(three_node)
    assert st["passed"], st


def test_parallel_kernel_breaks_boltzmann():
    """Strong coupling makes the synchronous discrepancy visible."""
    J = 0.9 * (np.ones((3, 3)) - np.eye(3))
    m = PottsModel([2, 2, 2], interaction_matrix=J, beta=2.2)
    tv = tv_distance_stationary(m, max_iter=40_000, seed=5)
    assert tv > 0.05, f"parallel kernel unexpectedly close to Boltzmann (TV={tv:.4f})"


def test_sweep_schedule_stationary_frequencies(three_node):
    """Sweeps keep the Boltzmann occupancy (even though DB fails)."""
    X, p, _ = exact_distribution(three_node)
    for schedule in ("sequential", "random_permutation"):
        res = simulate(three_node, n_steps=60_000, schedule=schedule,
                       burn_in=5_000, random_state=3)
        index = {tuple(x): k for k, x in enumerate(X)}
        counts = np.zeros(len(X))
        for row in res.states:
            counts[index[tuple(row)]] += 1
        phat = counts / counts.sum()
        tv = 0.5 * np.abs(phat - p).sum()
        assert tv < 0.02, (schedule, tv)


def test_sweep_detailed_balance_fails_but_stationarity_holds(two_node):
    """Sweep kernel: pi stationary (via composition) but asymmetric flows.

    We verify stationarity by direct matrix power of the sweep kernel.
    """
    from dynamic_potts import gibbs_transition_matrix
    from dynamic_potts.simulation import sweep as do_sweep
    from dynamic_potts.utils import make_rng

    X, p, _ = exact_distribution(two_node)
    M = len(X)
    K = np.zeros((M, M))
    rng = make_rng(0)
    # build sweep kernel by Monte Carlo over order (fixed order 0 then 1)
    for s, x in enumerate(X):
        # deterministic enumeration of the two-step product kernel
        p1 = np.zeros(M)
        from dynamic_potts import conditional_probabilities
        for c0 in range(two_node.q[0]):
            y = x.copy(); y[0] = c0
            pc0 = conditional_probabilities(two_node, 0, x)[c0]
            for c1 in range(two_node.q[1]):
                z = y.copy(); z[1] = c1
                idx = int(np.ravel_multi_index(tuple(z), tuple(two_node.q)))
                p1[idx] += pc0 * conditional_probabilities(two_node, 1, y)[c1]
        K[s] = p1
    piK = p @ K
    assert np.max(np.abs(piK - p)) < 1e-10
    # detailed balance should FAIL somewhere for sweeps
    F = p[:, None] * K
    assert np.abs(F - F.T).max() > 1e-6


def test_persistence_changes_stationary_law(two_node):
    """rho > 0 must shift long-run frequencies away from Boltzmann."""
    X, p, _ = exact_distribution(two_node)
    res0 = simulate(two_node, n_steps=100_000, burn_in=10_000, record_every=3, random_state=1)
    resp = simulate(two_node, n_steps=100_000, burn_in=10_000,
                    record_every=3, persistence=1.5, random_state=1)
    index = {tuple(x): k for k, x in enumerate(X)}
    for res in (res0, resp):
        pass  # shapes checked implicitly below
    c0 = np.zeros(len(X)); cp = np.zeros(len(X))
    for row in res0.states:
        c0[index[tuple(row)]] += 1
    for row in resp.states:
        cp[index[tuple(row)]] += 1
    p0 = c0 / c0.sum(); pp = cp / cp.sum()
    assert 0.5 * np.abs(p0 - p).sum() < 0.01
    assert 0.5 * np.abs(pp - p).sum() > 0.01  # shifted away from Boltzmann


def test_zero_coupling_uniform_fields_gives_independent_categories():
    m = PottsModel([2, 2], interaction_matrix=np.zeros((2, 2)))
    X, p, _ = exact_distribution(m)
    assert np.allclose(p, 1.0 / 4.0)


def test_random_permutation_sweep_detailed_balance_holds(two_node):
    """Uniform random mixture over every order is reversible.

    A fixed sequential sweep is not generally reversible; averaging each
    order with its reverse restores detailed balance for this Gibbs model.
    """
    from itertools import permutations
    from dynamic_potts import conditional_probabilities, exact_distribution

    X, p, _ = exact_distribution(two_node)
    M, N = X.shape
    kernels = []
    for order in permutations(range(N)):
        K = np.zeros((M, M))
        index = {tuple(x): k for k, x in enumerate(X)}
        for s, x in enumerate(X):
            partial = {tuple(x): 1.0}
            for i in order:
                nxt = {}
                for y_tuple, mass in partial.items():
                    y = np.asarray(y_tuple, dtype=int)
                    probs = conditional_probabilities(two_node, i, y)
                    for c, pc in enumerate(probs):
                        z = y.copy(); z[i] = c
                        key = tuple(z)
                        nxt[key] = nxt.get(key, 0.0) + mass * float(pc)
                partial = nxt
            for key, mass in partial.items():
                K[s, index[key]] += mass
        kernels.append(K)
    Kmix = np.mean(kernels, axis=0)
    flows = p[:, None] * Kmix
    assert np.max(np.abs(p @ Kmix - p)) < 1e-10
    assert np.max(np.abs(flows - flows.T)) < 1e-10
