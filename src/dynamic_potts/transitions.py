"""Temporal transition mechanisms for the categorical network model.

An energy function fixes an *equilibrium distribution*; it does not by
itself define a temporal process.  This module implements explicit
transition kernels:

``single_site_gibbs``
    Asynchronous Gibbs update.  A node ``i`` is selected and redrawn from
    its conditional distribution given the current states of all other
    nodes.  With *random-order* node selection this kernel satisfies
    detailed balance with respect to the Boltzmann distribution and the
    chain is ergodic for finite ``beta`` (every conditional is positive).

``sequential`` sweep
    A fixed-order composition of single-site Gibbs updates preserves the
    Boltzmann distribution but generally does *not* satisfy detailed balance.

``random_permutation`` sweep
    A uniform mixture over all node orders preserves the Boltzmann distribution
    and satisfies detailed balance, because every order and its reverse have
    equal weight.

``parallel`` (synchronous update)
    All nodes are updated simultaneously from the same previous
    configuration.  This kernel in general does **not** preserve the
    Boltzmann distribution; it is provided for comparison and for
    non-equilibrium theorising, and :mod:`dynamic_potts.diagnostics` can
    quantify the discrepancy.

``metropolis``
    A single-site Metropolis-Hastings update: propose a uniformly random
    category, accept with probability ``min(1, exp(-beta * dH))``.  Also
    preserves the Boltzmann distribution (detailed balance holds).

Persistence extension
---------------------
The optional persistence (inertia) mechanism adds ``rho_i * I(c = x_i)``
to the logits of the conditional, favouring remaining in the current
category.  **This changes the stationary distribution** (the process is a
different Markov chain, generally with a non-Boltzmann equilibrium); it is
provided for psychological applications in which momentary states have
dwell times beyond what the interaction structure implies, and it must be
reported as a non-equilibrium-preserving extension.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .energy import energy, local_logits
from .model import PottsModel
from .utils import make_rng, sample_categorical, softmax

__all__ = [
    "SUPPORTED_MECHANISMS",
    "conditional_probabilities",
    "step",
    "step_parallel",
    "step_metropolis",
]

SUPPORTED_MECHANISMS = (
    "single_site_gibbs",
    "metropolis",
    "parallel",
)

def _validated_state_vector(model: PottsModel, states, name: str = "states") -> np.ndarray:
    """Return a validated integer state vector without silently truncating."""
    raw = np.asarray(states)
    if (raw.shape != (model.n_nodes,) or not np.issubdtype(raw.dtype, np.number)
            or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw))):
        raise ValueError(
            f"{name} must be a ({model.n_nodes},) vector of finite integer category codes."
        )
    x = raw.astype(int, copy=True)
    for k, value in enumerate(x):
        if not 0 <= value < model.q[k]:
            raise ValueError(f"State {value} of node {k} is not in [0, {model.q[k]}).")
    return x


def _validate_persistence(persistence, n_nodes: int):
    """Validate scalar or node-specific persistence and return a safe value.

    A scalar is broadcast to every node; an array must have shape ``(N,)``.
    Returning a float for scalar input preserves the fast path and backwards
    compatibility of the public API.
    """
    if persistence is None:
        return None
    raw_persistence = np.asarray(persistence)
    if np.issubdtype(raw_persistence.dtype, np.bool_):
        raise ValueError("persistence must be a finite real scalar, an (N,) vector, or None.")
    try:
        arr = np.asarray(persistence, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("persistence must be a finite real scalar, an (N,) vector, or None.") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("persistence must be a finite scalar or vector; all values must be finite.")
    if arr.ndim == 0:
        return float(arr)
    if arr.shape != (n_nodes,):
        raise ValueError(f"persistence vector must have shape ({n_nodes},).")
    return arr.copy()


def _persistence_for_node(persistence, node: int):
    if persistence is None:
        return None
    if np.ndim(persistence) == 0:
        return float(persistence)
    return float(persistence[node])



def conditional_probabilities(
    model: PottsModel,
    node: int,
    states: np.ndarray,
    persistence=None,
    fields: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Single-site Gibbs conditional ``P(X_i = c | x_-i)``.

    Parameters
    ----------
    model, node, states
        Model, node index, and the *current full* configuration (the entry
        of ``node`` is ignored).
    persistence : float or (N,) array_like, optional
        A scalar is shared across nodes; a vector supplies node-specific
        ``rho_i`` values. The selected node receives ``rho_i * I(c = current
        state)`` in its logits. Nonzero values generally change the stationary
        distribution of the resulting process; see module docstring.
    fields : (N, q_max) array, optional
        Override of the external fields (time-varying contexts).

    Returns
    -------
    (q_i,) probability vector.
    """
    raw_node = np.asarray(node)
    if raw_node.ndim != 0 or not np.issubdtype(raw_node.dtype, np.number) or not np.isfinite(raw_node) or float(raw_node) != np.floor(float(raw_node)):
        raise ValueError("node must be an integer index.")
    i = int(raw_node)
    if not 0 <= i < model.n_nodes:
        raise ValueError(f"node index {i} out of range.")
    x = _validated_state_vector(model, states)
    persistence = _validate_persistence(persistence, model.n_nodes)
    if fields is not None:
        fields = np.asarray(fields, dtype=float)
        if fields.shape != model.a.shape or not np.all(np.isfinite(fields)):
            raise ValueError(f"fields must be finite and have shape {model.a.shape}.")
    return _conditional_probabilities_unchecked(model, i, x, persistence, fields)




def _conditional_probabilities_unchecked(
    model: PottsModel, node: int, states: np.ndarray,
    persistence=None, fields: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast Gibbs conditional for an already-validated internal state vector.

    Uses weighted category counts; unlike indexing a target-node category
    array by neighbour states, this correctly supports heterogeneous q_i.
    """
    i = int(node)
    q_i = model.q[i]
    weights = model.J[i].copy()
    weights[i] = 0.0  # the node's own state must not enter its conditional
    matched_weight = np.bincount(
        np.asarray(states, dtype=int), weights=weights, minlength=q_i
    )[:q_i]
    a = model.a if fields is None else np.asarray(fields, dtype=float)
    logits = model.beta * (matched_weight + a[i, :q_i])
    rho_i = _persistence_for_node(persistence, i)
    if rho_i is not None and 0 <= int(states[i]) < q_i:
        logits = logits + rho_i * (np.arange(q_i) == int(states[i]))
    return softmax(logits)


def _gibbs_update_inplace(
    model: PottsModel, states: np.ndarray, node: int, rng: np.random.Generator,
    persistence=None, fields: Optional[np.ndarray] = None,
) -> None:
    """Update one validated state vector in place (private simulation fast path)."""
    p = _conditional_probabilities_unchecked(model, node, states, persistence, fields)
    states[node] = sample_categorical(rng, p)


def _gibbs_update(model: PottsModel, x: np.ndarray, i: int,
                  rng: np.random.Generator, persistence,
                  fields: Optional[np.ndarray]) -> np.ndarray:
    p = conditional_probabilities(model, i, x, persistence=persistence, fields=fields)
    x = x.copy()
    x[i] = sample_categorical(rng, p)
    return x


def step(
    model: PottsModel,
    states: np.ndarray,
    mechanism: str = "single_site_gibbs",
    node: Optional[int] = None,
    random_state=None,
    persistence=None,
    fields: Optional[np.ndarray] = None,
) -> np.ndarray:
    """One asynchronous update step (one *node* update, not one sweep).

    Parameters
    ----------
    model : PottsModel
    states : (N,) int array
        Current configuration.
    mechanism : {'single_site_gibbs', 'metropolis'}
        Transition rule for the selected node.
    node : int, optional
        Which node to update.  If None, a node is drawn uniformly at
        random (the random-order asynchronous schedule that satisfies
        detailed balance).
    random_state : RNG seed, optional
    persistence : float or (N,) array_like, optional
        Scalar or node-specific persistence passed to the Gibbs conditional.
    fields : (N, q_max) array, optional
        Time-varying external fields.

    Returns
    -------
    (N,) int array
        The next configuration (a copy; the input is not modified).
    """
    if mechanism not in ("single_site_gibbs", "metropolis"):
        raise ValueError(
            f"Unknown mechanism {mechanism!r}; asynchronous step supports "
            "'single_site_gibbs' or 'metropolis'. Use step_parallel for synchronous updates."
        )
    rng = make_rng(random_state)
    x = _validated_state_vector(model, states)
    persistence = _validate_persistence(persistence, model.n_nodes)
    if node is None:
        i = int(rng.integers(model.n_nodes))
    else:
        raw_node = np.asarray(node)
        if (raw_node.ndim != 0 or not np.issubdtype(raw_node.dtype, np.number)
                or not np.isfinite(raw_node) or float(raw_node) != np.floor(float(raw_node))):
            raise ValueError("node must be an integer index.")
        i = int(raw_node)
        if not 0 <= i < model.n_nodes:
            raise ValueError(f"node index {i} out of range.")

    if mechanism == "single_site_gibbs":
        return _gibbs_update(model, x, i, rng, persistence, fields)

    if model.directed:
        raise ValueError(
            "Metropolis requires a symmetric interaction matrix and a coherent energy; "
            "directed models are supported only as non-equilibrium Gibbs dynamics."
        )

    if persistence is not None and np.any(np.asarray(persistence) != 0.0):
        raise ValueError(
            "The persistence extension is only defined for the 'single_site_gibbs' "
            "mechanism; combining it with Metropolis acceptance ratios has no "
            "coherent target distribution."
        )

    # Metropolis single-site update
    if x[i] < 0 or x[i] >= model.q[i]:
        raise ValueError(f"Current state {x[i]} of node {i} is not admissible.")
    proposal = int(rng.integers(model.q[i]))
    if proposal == x[i]:
        return x
    a_use = model.a if fields is None else np.asarray(fields, dtype=float)
    # delta H for moving node i from x[i] to proposal, all else fixed
    match_old = (x == x[i]).astype(float); match_old[i] = 0.0
    match_new = (x == proposal).astype(float); match_new[i] = 0.0
    dH = -(model.J[i] @ (match_new - match_old)) - (a_use[i, proposal] - a_use[i, x[i]])
    log_acc = -model.beta * dH
    if np.log(rng.random()) < log_acc:
        x[i] = proposal
    return x


def step_parallel(
    model: PottsModel,
    states: np.ndarray,
    random_state=None,
    persistence=None,
    fields: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Synchronous (parallel) update of *all* nodes from the same configuration.

    .. warning::
       The parallel kernel does **not** preserve the Boltzmann
       distribution in general.  It is included for explicit comparison
       with asynchronous dynamics and for non-equilibrium theorising, and
       the discrepancy is measurable with
       :func:`dynamic_potts.diagnostics.tv_distance_stationary`.
    """
    rng = make_rng(random_state)
    x = _validated_state_vector(model, states)
    persistence = _validate_persistence(persistence, model.n_nodes)
    if fields is not None:
        fields = np.asarray(fields, dtype=float)
        if fields.shape != model.a.shape or not np.all(np.isfinite(fields)):
            raise ValueError(f"fields must be finite and have shape {model.a.shape}.")
    new = x.copy()
    for i in range(model.n_nodes):
        p = conditional_probabilities(model, i, x, persistence=persistence, fields=fields)
        new[i] = sample_categorical(rng, p)
    return new


def step_metropolis(model: PottsModel, states: np.ndarray, random_state=None,
                    node: Optional[int] = None) -> np.ndarray:
    """Convenience alias for :func:`step` with ``mechanism='metropolis'``."""
    return step(model, states, mechanism="metropolis", node=node, random_state=random_state)
