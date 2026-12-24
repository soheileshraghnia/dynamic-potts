"""Energy function, local (conditional) energies, and exact enumeration.

This module implements, exactly and vectorised:

* the global Potts energy ``H(x)`` of one or many configurations;
* the *local* energy ``H_i(c; x_-i)`` of assigning category ``c`` to node
  ``i`` given the rest of the configuration;
* exact enumeration for small networks: all configurations, the partition
  function ``Z``, and exact equilibrium probabilities.

Everything here is static (equilibrium) mathematics.  Temporal behaviour
lives in :mod:`dynamic_potts.transitions`.
"""
from __future__ import annotations

from typing import Optional, Tuple
from math import prod

import numpy as np

from .model import PottsModel
from .utils import logsumexp

__all__ = ["energy", "local_energy", "local_logits", "configurations", "exact_distribution"]

MAX_EXACT_CONFIGURATIONS = 2_000_000


def energy(model: PottsModel, states: np.ndarray) -> np.ndarray:
    """Potts energy of one or many configurations.

    Parameters
    ----------
    model : PottsModel
    states : (N,) or (M, N) int array
        Category indices in ``[0, q_i)`` per node.

    Returns
    -------
    float or (M,) array
        ``H(x) = -sum_{i<j} J_ij I(x_i = x_j) - sum_i a_{i, x_i}``.
    """
    if model.directed:
        raise ValueError(
            "A directed interaction matrix has no Potts Hamiltonian under this definition; "
            "call model.symmetrized() before computing energy."
        )
    raw = np.asarray(states)
    was_vector = raw.ndim == 1
    if raw.ndim not in (1, 2) or raw.shape[-1] != model.n_nodes:
        raise ValueError(f"states must have shape (N,) or (M, {model.n_nodes}).")
    if not np.issubdtype(raw.dtype, np.number) or not np.all(np.isfinite(raw)):
        raise ValueError("states must contain finite integer category codes.")
    if np.any(raw != np.floor(raw)):
        raise ValueError("states must contain integer category codes.")
    X = raw[None, :] if was_vector else raw
    X = X.astype(int, copy=False)
    for i, q_i in enumerate(model.q):
        if np.any((X[:, i] < 0) | (X[:, i] >= q_i)):
            raise ValueError(f"states contains a category outside [0, {q_i}) for node {i}.")
    # matching indicator: (M, N, N) — match[m, i, j] = I(x_mi == x_mj)
    match = (X[:, :, None] == X[:, None, :]).astype(float)
    # interaction term: sum over i<j of J_ij I(match)
    pair = 0.5 * np.einsum("mij,ij->m", match, model.J)
    # field term: a[i, x_mi] for each configuration m and node i
    fields = np.take_along_axis(model.a[None, :, :], X[:, :, None], axis=2)
    fields = fields.squeeze(-1).sum(axis=1)
    H = -pair - fields
    return H[0] if was_vector else H


def local_energy(model: PottsModel, node: int, category: int, others: np.ndarray) -> float:
    """Local energy ``H_i(c; x_-i)`` of node ``node`` taking category ``c``.

    Only the terms of the global energy that involve node ``i`` are kept:

    .. math::

        H_i(c; \\mathbf{x}_{-i}) =
            -\\sum_{j} J_{ij}\\, \\mathbb{I}(x_j = c) \\; - \\; a_{ic}.

    Terms not involving ``i`` cancel in the conditional probability.
    """
    if model.directed:
        raise ValueError(
            "Local energy requires symmetric interactions; use local_logits for directed dynamics."
        )
    raw_node = np.asarray(node)
    raw_category = np.asarray(category)
    if (raw_node.ndim != 0 or not np.issubdtype(raw_node.dtype, np.number)
            or not np.isfinite(raw_node) or float(raw_node) != np.floor(float(raw_node))):
        raise ValueError("node must be an integer index.")
    if (raw_category.ndim != 0 or not np.issubdtype(raw_category.dtype, np.number)
            or not np.isfinite(raw_category) or float(raw_category) != np.floor(float(raw_category))):
        raise ValueError("category must be an integer code.")
    i = int(raw_node)
    c = int(raw_category)
    if not 0 <= i < model.n_nodes:
        raise ValueError(f"node index {i} out of range.")
    if not 0 <= c < model.q[i]:
        raise ValueError(f"Category {c} out of range for node {i} (q={model.q[i]}).")
    raw = np.asarray(others)
    if raw.shape != (model.n_nodes,) or not np.issubdtype(raw.dtype, np.number) or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw)):
        raise ValueError("others must be a full (N,) vector of integer category codes; node i's entry is ignored.")
    oth = raw.astype(int, copy=False)
    for k, v in enumerate(oth):
        if k != i and not 0 <= v < model.q[k]:
            raise ValueError(f"State {v} of node {k} is not in [0, {model.q[k]}).")
    match = (oth == c).astype(float)
    return float(-(model.J[i] @ match) - model.a[i, c])


def local_logits(model: PottsModel, node: int, others: np.ndarray,
                 fields: Optional[np.ndarray] = None) -> np.ndarray:
    """Category logits ``beta * (sum_j J_ij I(x_j = c) + a_ic)`` for one node.

    These are the (unnormalised) log-probabilities of the single-site Gibbs
    conditional; exponentiating and normalising gives
    ``P(X_i = c | x_-i)``.  ``fields`` optionally overrides the model's
    ``a`` matrix (e.g. time-varying contextual fields).
    """
    raw_node = np.asarray(node)
    if (raw_node.ndim != 0 or not np.issubdtype(raw_node.dtype, np.number)
            or not np.isfinite(raw_node) or float(raw_node) != np.floor(float(raw_node))):
        raise ValueError("node must be an integer index.")
    i = int(raw_node)
    if not 0 <= i < model.n_nodes:
        raise ValueError(f"node index {i} out of range.")
    raw = np.asarray(others)
    if raw.shape != (model.n_nodes,) or not np.issubdtype(raw.dtype, np.number) or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw)):
        raise ValueError("others must be a full (N,) vector of integer category codes.")
    oth = raw.astype(int, copy=False)
    # validate every node's state (the updated node's own entry is ignored,
    # but all *other* entries enter the match indicators and must be valid)
    for k, v in enumerate(oth):
        if k != i and not 0 <= v < model.q[k]:
            raise ValueError(f"State {v} of node {k} is not in [0, {model.q[k]}).")
    if fields is None:
        a = model.a
    else:
        a = np.asarray(fields, dtype=float)
        if a.shape != model.a.shape or not np.all(np.isfinite(a)):
            raise ValueError(f"fields must be finite and have shape {model.a.shape}.")
    cats = np.arange(model.q[i])
    match = (oth[None, :] == cats[:, None])  # (q_i, N)
    return model.beta * ((model.J[i][None, :] * match).sum(axis=1) + a[i, : model.q[i]])


def configurations(model: PottsModel) -> np.ndarray:
    """All configurations as an ``(prod(q_i), N)`` int array (row-major).

    To prevent accidental allocation of an enormous state-space array, this
    exact-enumeration helper refuses spaces larger than
    ``MAX_EXACT_CONFIGURATIONS``. The limit is checked before allocation.
    """
    n_configurations = prod(int(q) for q in model.q)
    if n_configurations > MAX_EXACT_CONFIGURATIONS:
        raise ValueError(
            f"State space too large to enumerate ({n_configurations} configurations; "
            f"limit is {MAX_EXACT_CONFIGURATIONS})."
        )
    grids = np.indices(tuple(model.q)).reshape(model.n_nodes, -1).T
    return np.asarray(grids, dtype=int)


def exact_distribution(model: PottsModel) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact equilibrium distribution by full enumeration.

    Returns
    -------
    X : (M, N) int array
        All configurations.
    p : (M,) array
        Exact Boltzmann probabilities ``exp(-beta H(x)) / Z``.
    Z : float
        The partition function.

    Notes
    -----
    Complexity is ``O(prod(q_i) * (N^2 + N))`` — only for tiny networks
    (e.g. ``N <= 8`` with small ``q``). Raises before allocation for spaces
    beyond 2e6 configurations. Probabilities are normalized in log space;
    if the true partition function exceeds the float64 range, the returned
    ``Z`` is ``inf`` while the normalized probability vector remains valid.
    """
    if model.directed:
        raise ValueError(
            "Exact enumeration requires a symmetric model; call model.symmetrized() "
            "for the reference equilibrium of a directed model."
        )
    X = configurations(model)  # checks the state-space size before allocation
    with np.errstate(over="ignore", invalid="ignore"):
        H = energy(model, X)
        log_w = -model.beta * H
    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(log_w)):
        raise ValueError(
            "Energy/log weights overflowed floating-point range; rescale beta, "
            "couplings, or fields before exact enumeration."
        )
    log_Z = float(logsumexp(log_w))
    # Normalise in log space so probabilities remain valid even if the true
    # partition function exceeds the finite float64 range. In that case Z is
    # represented as +inf; the normalized probabilities are still computed
    # from finite log weights and log_Z.
    with np.errstate(over="ignore"):
        Z = float(np.exp(log_Z))
    p = np.exp(log_w - log_Z)
    return X, p, Z
