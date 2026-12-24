"""Visualisation helpers: trajectories, frequencies, networks, hysteresis.

All functions return a matplotlib Figure and never modify global state;
callers can save with ``fig.savefig(...)``.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # matplotlib is an optional dependency for headless simulation use
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    HAS_MPL = True
except Exception:  # pragma: no cover
    HAS_MPL = False

from .model import PottsModel
from .simulation import SimulationResult

__all__ = [
    "plot_trajectories",
    "plot_category_frequencies",
    "plot_network_states",
    "plot_field_sweep",
    "MODEL_COLORS",
]

# A soft categorical palette (colorblind-friendly).
MODEL_COLORS = ["#4C9A2A", "#D1632C", "#3B67C4", "#8E5BA8", "#C29A3B", "#3AA6A0"]


def _require_mpl():
    if not HAS_MPL:  # pragma: no cover
        raise ImportError("matplotlib is required for visualisation; pip install matplotlib.")


def plot_trajectories(result: SimulationResult, node_names: Optional[Sequence[str]] = None,
                      max_points: int = 600, title: str = ""):
    """Category trajectories over recorded time points (one panel per node)."""
    _require_mpl()
    N = result.n_nodes
    names = node_names or [f"v{i}" for i in range(N)]
    thin = max(1, result.n_recorded // max_points)
    fig, axes = plt.subplots(N, 1, figsize=(7.0, 1.15 * N + 0.4), sharex=True,
                             gridspec_kw={"hspace": 0.12})
    if N == 1:
        axes = [axes]
    q_max = int(result.states.max()) + 1
    cmap = ListedColormap(MODEL_COLORS[:q_max])
    for i, ax in enumerate(axes):
        ax.imshow(result.states[::thin, i][None, :], aspect="auto", cmap=cmap,
                  vmin=-0.5, vmax=q_max - 0.5,
                  extent=[0, result.n_recorded * thin, 0, 1])
        ax.set_yticks([])
        ax.set_ylabel(names[i], rotation=0, ha="right", va="center", fontsize=9)
        ax.set_xlim(0, result.n_recorded * thin)
    axes[-1].set_xlabel(f"recorded time point (record_every={result.record_every})")
    if title:
        fig.suptitle(title, y=0.995, fontsize=10)
    fig.tight_layout()
    return fig


def plot_category_frequencies(result: SimulationResult, node_names: Optional[Sequence[str]] = None,
                              category_names: Optional[Sequence[str]] = None, title: str = ""):
    """Stacked bars of empirical category occupancy per node."""
    _require_mpl()
    freq = result.category_frequencies()
    q_max = freq.shape[1]
    names = list(node_names) if node_names else [f"v{i}" for i in range(result.n_nodes)]
    cats = list(category_names) if category_names else [f"c{c}" for c in range(q_max)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bottom = np.zeros(len(names))
    x = np.arange(len(names))
    for c in range(q_max):
        vals = freq[:, c]
        ax.bar(x, vals, bottom=bottom, color=MODEL_COLORS[c % len(MODEL_COLORS)],
               label=cats[c], width=0.62)
        bottom += vals
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("occupancy")
    ax.set_ylim(0, 1)
    ax.legend(ncol=min(q_max, 5), fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.18))
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_network_states(model: PottsModel, state: Sequence[int],
                        node_names: Optional[Sequence[str]] = None,
                        category_names: Optional[Sequence[str]] = None,
                        title: str = "", seed: int = 7):
    """Spring-embedding network snapshot with categories as node colors."""
    _require_mpl()
    try:
        import networkx as nx  # optional
    except Exception:  # pragma: no cover
        raise ImportError("plot_network_states requires networkx.")
    G = nx.Graph()
    for i in range(model.n_nodes):
        G.add_node(i)
    for i in range(model.n_nodes):
        for j in range(i + 1, model.n_nodes):
            if model.J[i, j] != 0:
                G.add_edge(i, j, weight=float(model.J[i, j]))
    pos = nx.spring_layout(G, seed=seed)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    q_max = int(max(model.q))
    cmap = {c: MODEL_COLORS[c % len(MODEL_COLORS)] for c in range(q_max)}
    colors = [cmap[int(state[i])] for i in range(model.n_nodes)]
    widths = [1.0 + 3.0 * abs(float(d.get("weight", 1.0))) for (_, _, d) in G.edges(data=True)]
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color="#8a8a8a", alpha=0.75)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=900,
                           edgecolors="white", linewidths=1.6)
    names = node_names or [nd.name for nd in model.nodes]
    for i, nd in enumerate(model.nodes):
        label = names[i] if len(names[i]) <= 3 else names[i][:3]
        ax.text(*pos[i], label, fontsize=8, ha="center", va="center", color="white",
                weight="bold")
    cats = list(category_names) if category_names else [f"c{c}" for c in range(q_max)]
    handles = [Patch(facecolor=cmap[c], label=cats[c]) for c in range(q_max)]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.12), ncol=min(q_max, 4))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_field_sweep(betas: Sequence[float], alignment: Sequence[float],
                     beta_theory: Optional[float] = None, beta_spinodal: Optional[float] = None,
                     xlabel: str = "alignment  β", ylabel: str = "mode dominance",
                     title: str = ""):
    """Line plot of an order parameter across a parameter sweep.

    Used for hysteresis demonstrations: pass two series (up-sweep and
    down-sweep) via two calls, or overlay manually.
    """
    _require_mpl()
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(betas, alignment, "o-", ms=3.4, lw=1.4, color="#3B67C4")
    if beta_theory is not None:
        ax.axvline(beta_theory, color="#D1632C", ls="--", lw=1.2,
                   label=f"β_c = {beta_theory:.3f} (MF)")
    if beta_spinodal is not None:
        ax.axvline(beta_spinodal, color="#4C9A2A", ls=":", lw=1.4,
                   label=f"spinodal = {beta_spinodal:.2f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if beta_theory is not None or beta_spinodal is not None:
        ax.legend(fontsize=8, frameon=False)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig
