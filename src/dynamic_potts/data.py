"""Data utilities: EMA-style panel data with subsampling, missingness, irregularity.

These helpers connect the *latent* simulation time (node updates or
sweeps) to *observed* intensive-longitudinal data.  The mapping between
simulation units and measurement occasions is an assumption of the
analysis, not a property of the model; the helpers below make the
assumption explicit and reproducible.
"""
from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np

from .model import PottsModel
from .simulation import simulate
from .utils import make_rng, validate_nonnegative_int, validate_positive_int

__all__ = ["simulate_panel", "insert_missingness"]


def simulate_panel(
    model: PottsModel,
    n_occasions: int = 120,
    sweeps_per_occasion: int = 1,
    burn_in: int = 500,
    persistence=None,
    fields_schedule=None,
    seed=None,
) -> Dict[str, object]:
    """Simulate an EMA-like observed panel from the dynamic Potts process.

    The latent process runs with schedule ``'random'`` (node updates).
    Every ``interval_updates = sweeps_per_occasion * N`` node updates, the
    current configuration is recorded as one *observed occasion*.  The
    occasion-to-occasion process therefore corresponds to a random number
    of updates per node (mean ``sweeps_per_occasion``), which is the
    closest observable analogue of the transition pseudo-likelihood's
    one-interval-per-opportunity assumption.

    Returns
    -------
    dict with keys
        ``panel`` : (n_occasions, N) int array of observed states
        ``states`` : full recorded latent series (pre-burn-in removed)
        ``info``  : run metadata
    """
    n_occasions = validate_positive_int(n_occasions, "n_occasions")
    sweeps_per_occasion = validate_positive_int(sweeps_per_occasion, "sweeps_per_occasion")
    burn_in = validate_nonnegative_int(burn_in, "burn_in")
    rng = make_rng(seed)
    N = model.n_nodes
    interval = sweeps_per_occasion * N
    total = burn_in + interval * n_occasions
    res = simulate(model, n_steps=total, schedule="random",
                   burn_in=burn_in, record_every=interval,
                   persistence=persistence, fields_schedule=fields_schedule,
                   random_state=rng)
    panel = res.states[:n_occasions]
    return {
        "panel": panel,
        "states": res.states,
        "info": {
            "n_occasions": int(n_occasions),
            "sweeps_per_occasion": int(sweeps_per_occasion),
            "interval_updates": interval,
            "burn_in": int(burn_in),
            "persistence": (np.asarray(persistence, dtype=float).tolist() if persistence is not None and np.ndim(persistence) > 0 else persistence),
        },
    }


def insert_missingness(panel: np.ndarray, rate: float = 0.15, seed=None) -> np.ndarray:
    """Replace a fraction of occasion-node entries with ``-1`` (missing).

    Missing codes are ``-1``. Current estimators reject incomplete panels;
    users must apply and report an explicit missing-data procedure before fitting.
    The function only creates *item-level* missingness with
    independent probability ``rate``; informative missingness (e.g.,
        avoidance-driven nonresponse) must be simulated by the user.
    """
    raw_rate = np.asarray(rate)
    if (raw_rate.ndim != 0 or not np.issubdtype(raw_rate.dtype, np.number)
            or not np.isfinite(raw_rate) or isinstance(rate, (bool, np.bool_))
            or not 0.0 <= float(raw_rate) <= 1.0):
        raise ValueError("rate must be a finite scalar between 0 and 1.")
    raw = np.asarray(panel)
    if (raw.ndim != 2 or not np.issubdtype(raw.dtype, np.number)
            or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw))
            or np.any(raw < -1)):
        raise ValueError("panel must be a 2-D array of integer category codes; -1 is allowed for missing.")
    rng = make_rng(seed)
    out = raw.astype(int, copy=True)
    mask = rng.random(out.shape) < float(raw_rate)
    out[mask] = -1
    return out
