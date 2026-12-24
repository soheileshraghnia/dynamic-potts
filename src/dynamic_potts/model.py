"""Core model specification: the categorical (Potts) network model.

The model follows the Potts probabilistic network model (PNM) family
(Finnemann, Waldorp, Borsboom, Marsman, & van der Maas, 2026, Equation 11;
Potts, 1952).  Nodes take *nominal* categorical states
``x_i in {0, 1, ..., q_i - 1}``; interactions are *category matching*
terms ``J_ij * I(x_i = x_j)`` and each node-category pair carries an
external-field parameter ``a_ic``.  This module defines the static
(equilibrium) part of the model; :mod:`dynamic_potts.transitions` defines
temporal transition mechanisms, and :mod:`dynamic_potts.simulation` runs
full simulations.

Sign convention
---------------
``H(x) = -sum_{(i,j) in E} J_ij I(x_i = x_j) - sum_i sum_c a_ic I(x_i = c)``.
Positive ``J_ij`` *lowers* the energy when connected nodes occupy the same
category (favours matching); positive ``a_ic`` favours category ``c`` for
node ``i``.  Lower energy means higher probability under the Boltzmann
distribution.  This convention is used everywhere in the package.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .exceptions import ModelError
from .utils import as_square_matrix, validate_positive_int
__all__ = ["PottsModel", "Node"]


@dataclass
class Node:
    """One network element with a nominal categorical state space.

    Parameters
    ----------
    name : str
        Node label.
    n_categories : int
        Number ``q_i`` of nominal categories (>= 2).
    category_labels : sequence of str, optional
        Human-readable label per category.
    description, construct, measurement : str, optional
        Documentation carried into reports: what the node represents
        psychologically and how its state would be measured.
    """

    name: str
    n_categories: int
    category_labels: Optional[Sequence[str]] = None
    description: str = ""
    construct: str = ""
    measurement: str = ""

    def __post_init__(self) -> None:
        self.n_categories = validate_positive_int(self.n_categories, "n_categories")
        if self.n_categories < 2:
            raise ModelError("A Potts node needs at least two categories.")
        if self.category_labels is not None:
            if len(self.category_labels) != self.n_categories:
                raise ModelError(
                    f"Node {self.name!r}: {self.n_categories} categories but "
                    f"{len(self.category_labels)} labels given."
                )
            self.category_labels = [str(lab) for lab in self.category_labels]
        else:
            self.category_labels = [f"c{c}" for c in range(self.n_categories)]

    @property
    def q(self) -> int:
        return self.n_categories

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        labs = ", ".join(self.category_labels)
        return f"Node({self.name}: q={self.q} [{labs}])"


class PottsModel:
    """A categorical (Potts) network model.

    Parameters
    ----------
    nodes : sequence of Node or of int
        Either :class:`Node` objects (heterogeneous ``q_i`` allowed) or
        plain integers giving each node's number of categories.
    interaction_matrix : (N, N) array_like
        ``J`` with ``J[i, j]`` the coupling between nodes ``i`` and ``j``
        (category-matching strength).  Symmetric by default; pass
        ``directed=True`` for asymmetric influence (non-equilibrium use).
    adjacency : (N, N) array_like, optional
        0/1 mask of allowed edges.  ``J`` is multiplied elementwise by the
        adjacency.  If omitted, all pairs interact according to ``J``.
    external_fields : array_like, optional
        ``a`` with shape broadcastable to ``(N, q_max)``; ``a[i, c]`` is the
        field on node ``i`` category ``c``.  Categories beyond ``q_i`` are
        ignored for node ``i``.  Defaults to zero.
    beta : float, optional
        Inverse temperature / global alignment parameter ``beta >= 0``.
        Only the products ``beta * J`` and ``beta * a`` shape probabilities.
    directed : bool, optional
        If True, ``interaction_matrix`` need not be symmetric.  Directed
        couplings break detailed balance; the equilibrium distribution is
        then defined by the symmetrized energy only when ``J`` is
        symmetrized explicitly — see :meth:`symmetrized`.

    Notes
    -----
    The energy of a configuration ``x`` is

    .. math::

        H(\\mathbf{x}) = -\\sum_{i<j} J_{ij}\\, \\mathbb{I}(x_i = x_j)
                         - \\sum_i \\sum_{c=0}^{q_i-1} a_{ic}\\,
                           \\mathbb{I}(x_i = c).

    The equilibrium (Boltzmann) distribution over the (huge) configuration
    space is ``pi(x) = exp(-beta H(x)) / Z``.  *The energy defines the
    equilibrium distribution only*; temporal behaviour requires a separate
    transition mechanism (:mod:`dynamic_potts.transitions`).
    """

    def __init__(
        self,
        nodes: Sequence[Union[Node, int]],
        interaction_matrix: Sequence[Sequence[float]],
        adjacency: Optional[Sequence[Sequence[float]]] = None,
        external_fields: Optional[Sequence[Sequence[float]]] = None,
        beta: float = 1.0,
        directed: bool = False,
    ):
        # --- nodes -------------------------------------------------------
        if len(nodes) == 0:
            raise ModelError("A PottsModel needs at least one node.")
        self.nodes: List[Node] = []
        for k, nd in enumerate(nodes):
            if isinstance(nd, Node):
                self.nodes.append(nd)
            elif isinstance(nd, (int, np.integer)):
                self.nodes.append(Node(f"v{k}", int(nd)))
            else:
                raise ModelError(f"nodes[{k}] must be a Node or an int, got {type(nd)!r}.")
        self.n_nodes: int = len(self.nodes)
        self.q: np.ndarray = np.array([nd.q for nd in self.nodes], dtype=int)
        self.q_max: int = int(self.q.max())
        self._index: Dict[str, int] = {nd.name: i for i, nd in enumerate(self.nodes)}
        if len(self._index) != self.n_nodes:
            raise ModelError("Node names must be unique.")

        # --- interaction matrix and adjacency ----------------------------
        self.directed = bool(directed)
        self.J: np.ndarray = as_square_matrix(
            interaction_matrix, self.n_nodes, "interaction_matrix", symmetric=not self.directed
        )
        if adjacency is not None:
            adj = as_square_matrix(adjacency, self.n_nodes, "adjacency", symmetric=not self.directed)
            if not np.all(np.isin(adj, (0.0, 1.0))):
                raise ModelError("adjacency must be a 0/1 mask.")
            self.J = self.J * adj
        np.fill_diagonal(self.J, 0.0)

        # --- external fields ---------------------------------------------
        if external_fields is None:
            self.a = np.zeros((self.n_nodes, self.q_max))
        else:
            arr = np.asarray(external_fields, dtype=float)
            if arr.ndim == 1:
                if arr.shape[0] == self.n_nodes:
                    arr = np.repeat(arr[:, None], self.q_max, axis=1)
                else:
                    raise ModelError("external_fields must be (N,) or (N, q_max) shaped.")
            if arr.ndim != 2 or arr.shape[0] != self.n_nodes:
                raise ModelError(
                    f"external_fields must have shape ({self.n_nodes}, {self.q_max}) or broadcast to it."
                )
            if arr.shape[1] < self.q_max:
                arr = np.hstack([arr, np.zeros((self.n_nodes, self.q_max - arr.shape[1]))])
            self.a = arr[:, : self.q_max].copy()
        if not np.all(np.isfinite(self.a)):
            raise ModelError("external_fields must be finite.")

        # --- beta ---------------------------------------------------------
        self.beta = float(beta)
        if not np.isfinite(self.beta) or self.beta < 0:
            raise ModelError("beta must be a finite, nonnegative number.")

        # Derived quantities -------------------------------------------------
        with np.errstate(over="ignore", invalid="ignore"):
            self.kappa: np.ndarray = self.beta * self.J  # identified coupling beta*J
            self.h: np.ndarray = self.beta * self.a      # identified fields beta*a
        if not np.all(np.isfinite(self.kappa)) or not np.all(np.isfinite(self.h)):
            raise ModelError(
                "The identified products beta*J and beta*a must remain finite; "
                "rescale the parameters before constructing the model."
            )

        self._cat_mask = np.zeros((self.n_nodes, self.q_max), dtype=bool)
        for i in range(self.n_nodes):
            self._cat_mask[i, : self.q[i]] = True

    # ------------------------------------------------------------------ API
    @property
    def n_edges(self) -> int:
        """Number of nonzero (undirected pairs of) couplings."""
        upper = np.triu(np.abs(self.J), 1)
        return int(np.count_nonzero(upper))

    def index(self, name: str) -> int:
        try:
            return self._index[name]
        except KeyError:
            raise ModelError(f"Unknown node {name!r}.") from None

    def symmetrized(self) -> "PottsModel":
        """Return a copy whose coupling is the symmetrized ``(J + J^T)/2``.

        Directed models have no well-defined Boltzmann distribution over the
        asymmetric energy; the symmetrized copy defines the reference
        equilibrium used by exact-enumeration diagnostics.
        """
        if not self.directed:
            return self
        new = PottsModel(
            nodes=self.nodes,
            interaction_matrix=0.5 * (self.J + self.J.T),
            external_fields=self.a,
            beta=self.beta,
            directed=False,
        )
        return new

    def copy(self) -> "PottsModel":
        return PottsModel(
            nodes=[Node(nd.name, nd.q, list(nd.category_labels), nd.description,
                        nd.construct, nd.measurement) for nd in self.nodes],
            interaction_matrix=self.J.copy(),
            external_fields=self.a.copy(),
            beta=self.beta,
            directed=self.directed,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        kind = "directed" if self.directed else "symmetric"
        return (
            f"PottsModel(N={self.n_nodes}, q={list(self.q)}, beta={self.beta}, {kind})"
        )
