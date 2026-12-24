"""Diagnostics: transition matrices, stationarity, exact checks, summaries.

Mathematical checks implemented here are the computational evidence for
the claims made in the manuscript:

* :func:`gibbs_transition_matrix` builds the exact transition matrix of
  the random-order asynchronous Gibbs chain for a small state space;
* :func:`check_stationarity` verifies ``pi^T K = pi^T`` against the exact
  Boltzmann distribution;
* :func:`check_detailed_balance` verifies ``pi(x) K(x,y) = pi(y) K(y,x)``
  for the mechanisms that claim it (random-order Gibbs, Metropolis);
* :func:`tv_distance_stationary` quantifies how far the *parallel* kernel
  is from preserving the Boltzmann distribution;
* :func:`simulate_vs_exact` compares long-run simulated frequencies with
  exact probabilities (Monte Carlo validation);
* :func:`mean_field_potts` solves the Nicolao–Ostilli mean-field equation
  used by Finnemann et al. (2026) and locates the phase transition.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from .energy import configurations, energy, exact_distribution
from .model import PottsModel
from .transitions import conditional_probabilities
from .utils import logsumexp, make_rng, validate_positive_int

__all__ = [
    "gibbs_transition_matrix",
    "check_stationarity",
    "check_detailed_balance",
    "tv_distance_stationary",
    "simulate_vs_exact",
    "mean_field_potts",
    "critical_beta_mf",
    "spinodal_beta_mf",
    "saddle_node_beta_mf",
    "transition_counts",
    "lag_one_statistics",
]


def _config_index(model: PottsModel) -> Tuple[np.ndarray, Dict[tuple, int]]:
    X = configurations(model)
    index = {tuple(x): k for k, x in enumerate(X)}
    return X, index


def gibbs_transition_matrix(
    model: PottsModel, mechanism: str = "single_site_gibbs"
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact transition matrix ``K`` of the asynchronous chain.

    For ``'single_site_gibbs'`` the row ``K[x, y]`` is
    ``1/N * sum_i P(X_i = y_i | x_-i) * I(y_-i = x_-i)`` — the random-order
    mixture kernel.  For ``'metropolis'`` it is the corresponding mixture
    of single-site Metropolis kernels.  Only for small state spaces.

    Returns
    -------
    X : (M, N) configurations
    K : (M, M) transition matrix
    """
    X, _ = _config_index(model)
    M, N = X.shape
    K = np.zeros((M, M))
    for s, x in enumerate(X):
        for i in range(N):
            if mechanism == "single_site_gibbs":
                p = conditional_probabilities(model, i, x)
                for c in range(model.q[i]):
                    y = x.copy(); y[i] = c
                    t = tuple(y)
                    j = _index_of(model, X, t)
                    K[s, j] += p[c] / N
            elif mechanism == "metropolis":
                for c in range(model.q[i]):
                    if c == x[i]:
                        # self-transition gets the proposal-rejection mass
                        y = x.copy()
                        j = _index_of(model, X, tuple(y))
                        K[s, j] += (1.0 / model.q[i]) / N
                        continue
                    y = x.copy(); y[i] = c
                    j = _index_of(model, X, tuple(y))
                    match_old = (x == x[i]).astype(float); match_old[i] = 0.0
                    match_new = (x == c).astype(float); match_new[i] = 0.0
                    dH = -(model.J[i] @ (match_new - match_old)) - (model.a[i, c] - model.a[i, x[i]])
                    acc = min(1.0, float(np.exp(-model.beta * dH)))
                    K[s, j] += (1.0 / model.q[i]) * acc / N
                    # rejected proposals add to self-transition
                    K[s, s] += (1.0 / model.q[i]) * (1.0 - acc) / N
            else:
                raise ValueError("mechanism must be 'single_site_gibbs' or 'metropolis'.")
    return X, K


def _index_of(model: PottsModel, X: np.ndarray, key: tuple) -> int:
    # row-major enumeration: direct computation of the flat index
    idx = 0
    for i in range(model.n_nodes):
        stride = int(np.prod(model.q[i + 1:])) if i + 1 < model.n_nodes else 1
        idx += int(key[i]) * stride
    return idx


def check_stationarity(model: PottsModel, mechanism: str = "single_site_gibbs",
                       tol: float = 1e-10) -> Dict[str, float]:
    """Verify ``pi^T K = pi^T`` for the asynchronous chain.

    Returns a dict with the maximum absolute deviation ``max_abs_dev``
    and the total-variation distance ``tv`` between ``pi^T K`` and ``pi``.
    """
    X, p, _ = exact_distribution(model)
    _, K = gibbs_transition_matrix(model, mechanism=mechanism)
    piK = p @ K
    dev = float(np.max(np.abs(piK - p)))
    tv = float(0.5 * np.abs(piK - p).sum())
    return {"max_abs_dev": dev, "tv": tv, "passed": dev < tol}


def check_detailed_balance(model: PottsModel, mechanism: str = "single_site_gibbs",
                           tol: float = 1e-10) -> Dict[str, float]:
    """Verify detailed balance ``pi(x)K(x,y) = pi(y)K(y,x)`` pairwise."""
    X, p, _ = exact_distribution(model)
    _, K = gibbs_transition_matrix(model, mechanism=mechanism)
    F = p[:, None] * K
    asym = np.abs(F - F.T)
    return {"max_asymmetry": float(asym.max()), "passed": float(asym.max()) < tol}


def tv_distance_stationary(model: PottsModel, max_iter: int = 2000, seed=None) -> float:
    """Total-variation distance between the parallel-kernel's empirical law
    and the exact Boltzmann distribution (small networks).

    Runs the synchronous chain, estimates its occupancy distribution, and
    returns ``TV(pi_parallel_hat, pi_boltzmann)``.  Values bounded away
    from zero demonstrate that synchronous updating does *not* preserve
    the Boltzmann distribution.
    """
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    rng = make_rng(seed)
    X, p, _ = exact_distribution(model)
    index = {tuple(x): k for k, x in enumerate(X)}
    x = X[rng.integers(len(X))].copy()
    counts = np.zeros(len(X))
    from .transitions import step_parallel

    for t in range(max_iter):
        x = step_parallel(model, x, random_state=rng)
        counts[index[tuple(x)]] += 1
    phat = counts / counts.sum()
    return float(0.5 * np.abs(phat - p).sum())


def simulate_vs_exact(
    model: PottsModel,
    n_steps: int = 400_000,
    burn_in: int = 50_000,
    seed=None,
    schedule: str = "random",
    record_every: int = 1,
) -> Dict[str, float]:
    """Long-run simulated occupancy vs exact Boltzmann probabilities.

    ``record_every`` can thin the retained configurations to reduce memory and
    post-processing cost; thinning does not change the number of transition
    updates performed. Returns the total-variation distance between retained
    configuration frequencies and exact probabilities. Monte Carlo uncertainty
    depends on both chain length and the effective number of retained samples.
    """
    from .simulation import simulate

    X, p, _ = exact_distribution(model)
    res = simulate(model, n_steps=n_steps, schedule=schedule,
                   burn_in=burn_in, record_every=record_every,
                   random_state=seed)
    index = {tuple(x): k for k, x in enumerate(X)}
    counts = np.zeros(len(X))
    for row in res.states:
        counts[index[tuple(row)]] += 1
    phat = counts / max(counts.sum(), 1)
    tv = float(0.5 * np.abs(phat - p).sum())
    return {"tv": tv, "exact": p, "simulated": phat, "n_recorded": int(counts.sum())}


def mean_field_potts(beta: float, q: int, n_iter: int = 10_000, tol: float = 1e-12):
    """Solve the Nicolao–Ostilli mean-field self-consistency equation.

    With zero external fields and a fully connected graph, the
    probability ``z1`` that an element occupies a reference category
    satisfies (Finnemann et al., 2026, Appendix):

    .. math::

        z_1 = \\frac{e^{\\beta z_1}}
                   {e^{\\beta z_1} + (q-1)\\,e^{\\beta (1-z_1)/(q-1)}}.

    Returns all stable fixed points found by iteration from a grid of
    starting values.
    """
    raw_beta = np.asarray(beta)
    if (raw_beta.ndim != 0 or not np.issubdtype(raw_beta.dtype, np.number)
            or not np.isfinite(raw_beta) or isinstance(beta, (bool, np.bool_))):
        raise ValueError("beta must be a finite nonnegative scalar.")
    beta = float(raw_beta)
    if beta < 0:
        raise ValueError("beta must be a finite nonnegative scalar.")
    q = validate_positive_int(q, "q")
    if q < 2:
        raise ValueError("q must be >= 2.")
    n_iter = validate_positive_int(n_iter, "n_iter")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")

    def f(z: float) -> float:
        num = np.exp(beta * z)
        den = num + (q - 1) * np.exp(beta * (1 - z) / (q - 1))
        return num / den

    starts = np.linspace(1e-6, 1 - 1e-6, 41)
    solutions = []
    for z0 in starts:
        z = z0
        for _ in range(n_iter):
            z_new = f(z)
            if abs(z_new - z) < tol:
                break
            z = z_new
        if abs(f(z) - z) < 1e-9:
            # stability: |f'(z)| < 1
            eps = 1e-7
            deriv = (f(z + eps) - f(z - eps)) / (2 * eps)
            if abs(deriv) < 1.0 - 1e-9:
                zr = round(z, 10)
                if all(abs(zr - s) > 1e-6 for s in solutions):
                    solutions.append(zr)
    return sorted(solutions)


def critical_beta_mf(q: int) -> float:
    """Mean-field critical ``beta`` of the q-state Potts model.

    ``beta_c = 2`` for ``q = 2`` (continuous, Ising-like transition) and
    ``beta_c = 2(q-1) ln(q-1) / (q-2)`` for ``q >= 3`` (first-order
    transition with hysteresis); the formula's ``q -> 2`` limit is 2.
    """
    q = validate_positive_int(q, "q")
    if q < 2:
        raise ValueError("q must be >= 2.")
    if q == 2:
        return 2.0
    if q > 2:
        return float(2.0 * (q - 1) * np.log(q - 1) / (q - 2))
    raise ValueError("q must be >= 2.")


def spinodal_beta_mf(q: int) -> float:
    """Mean-field spinodal ``beta = q`` above which the disordered solution
    ``z = 1/q`` loses local stability (``f'(1/q) = beta/q``)."""
    q = validate_positive_int(q, "q")
    if q < 2:
        raise ValueError("q must be >= 2.")
    return float(q)


def saddle_node_beta_mf(q: int) -> float:
    """First-order Potts mean-field saddle-node alignment for ``q >= 3``.

    At the non-disordered tangent fixed point, ``z = f(z; beta)`` and
    ``df/dz = 1``. Eliminating beta yields

    ``(q*z - 1)/(q*z*(1-z)) = log((q-1)*z/(1-z))``.

    The nontrivial root is bracketed strictly above the disordered solution
    ``z=1/q``; the corresponding beta is ``(q-1)/(q*z*(1-z))``. This is an
    analytic mean-field reference, not a finite-network transition estimate.
    """
    q = validate_positive_int(q, "q")
    if q < 3:
        raise ValueError("A first-order saddle-node exists only for q >= 3.")

    def tangent_equation(z: float) -> float:
        return ((q * z - 1.0) / (q * z * (1.0 - z))
                - np.log((q - 1.0) * z / (1.0 - z)))

    z_lo = 1.0 / q + 1e-6
    z_hi = 1.0 - 1e-6
    z_star = float(brentq(tangent_equation, z_lo, z_hi, xtol=1e-14, rtol=1e-14))
    return float((q - 1.0) / (q * z_star * (1.0 - z_star)))


def transition_counts(states: np.ndarray, q_max: Optional[int] = None) -> np.ndarray:
    """Per-node empirical lag-one transition count matrices.

    Parameters
    ----------
    states : (T, N) int array of recorded configurations.
    q_max : int, optional

    Returns
    -------
    (N, q_max, q_max) array of counts ``C[i, c, d]`` = number of recorded
    transitions ``x_i,t = c -> x_i,t+1 = d``.
    """
    raw = np.asarray(states)
    if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] < 1:
        raise ValueError("states must be a (T, N) matrix with T >= 2 and N >= 1.")
    if (not np.issubdtype(raw.dtype, np.number) or not np.all(np.isfinite(raw))
            or np.any(raw != np.floor(raw)) or np.any(raw < 0)):
        raise ValueError("states must contain finite nonnegative integer category codes.")
    X = raw.astype(int, copy=False)
    N = X.shape[1]
    inferred_q = int(X.max()) + 1
    if q_max is None:
        q_max = inferred_q
    elif (isinstance(q_max, (bool, np.bool_)) or not isinstance(q_max, (int, np.integer))
          or q_max < inferred_q):
        raise ValueError(f"q_max must be an integer >= max(states)+1 ({inferred_q}).")
    C = np.zeros((N, q_max, q_max))
    for t in range(X.shape[0] - 1):
        for i in range(N):
            C[i, X[t, i], X[t + 1, i]] += 1
    return C


def lag_one_statistics(states: np.ndarray) -> Dict[str, object]:
    """Per-node lag-one persistence (stay probability) and entropy rate.

    ``stay_prob[i]`` is the empirical probability that node ``i`` occupies
    the same category at consecutive recorded time points; it is the
    observable counterpart of the persistence mechanism and of critical
    slowing down near regime boundaries.
    """
    C = transition_counts(states)
    N = C.shape[0]
    stay = np.zeros(N)
    rates = np.zeros(N)
    for i in range(N):
        row = C[i].sum(axis=1)
        active = row > 0
        if active.any():
            stay[i] = np.trace(C[i][np.ix_(active, active)]) / row[active].sum()
            P = C[i][np.ix_(active, active)] / row[active][:, None]
            ent = -(P * np.log(np.where(P > 0, P, 1))).sum(axis=1)
            rates[i] = float((ent * (row[active] / row[active].sum())).sum())
    return {"stay_prob": stay.tolist(), "entropy_rate": rates.tolist()}
