"""dynamic_potts: dynamic Potts (categorical) probabilistic network modeling.

A general-purpose Python package for specifying, simulating, verifying,
and estimating categorical-state network models with an explicit dynamic
extension, following the Potts probabilistic network model family
(Finnemann, Waldorp, Borsboom, Marsman, & van der Maas, 2026,
Equation 11; Potts, 1952).

The framework in one paragraph
------------------------------
Each of ``N`` nodes carries a *nominal* categorical state
``x_i in {0, ..., q_i - 1}``.  An energy function

    H(x) = -sum_{i<j} J_ij I(x_i = x_j) - sum_i sum_c a_ic I(x_i = c)

defines an equilibrium (Boltzmann) distribution over configurations.
Temporal behaviour is a separate modelling step: nodes are updated
asynchronously (single-site Gibbs or Metropolis), by sweeps, or
synchronously, with an optional persistence (inertia) extension and
time-varying contextual fields.  Random-order asynchronous Gibbs
preserves the Boltzmann distribution (detailed balance); synchronous
updating does not — and the package says so, tests it, and lets you
measure it.

The package is domain-general: any phenomenon whose elements take
nominal states and whose theory implies category-matching interactions
(mode synchronization) can be modelled.  Clinical, social, and
organisational examples ship with the repository.

Quick start
-----------
>>> import numpy as np
>>> from dynamic_potts import PottsModel, simulate, exact_distribution
>>> J = np.array([[0.0, 0.8], [0.8, 0.0]])
>>> model = PottsModel([2, 2], interaction_matrix=J, beta=1.0)
>>> res = simulate(model, n_steps=4000, burn_in=500, random_state=42)
>>> res.states.shape
(3500, 2)
"""
__version__ = "0.2.2"

from .exceptions import (DynamicPottsError, EstimationError, ModelError,
                         ScheduleError, SeedError, StateError)
from .model import Node, PottsModel
from .energy import (configurations, energy, exact_distribution, local_energy,
                     local_logits)
from .transitions import (SUPPORTED_MECHANISMS, conditional_probabilities, step,
                          step_metropolis, step_parallel)
from .simulation import SimulationResult, simulate, sweep
from .diagnostics import (check_detailed_balance, check_stationarity,
                          critical_beta_mf, gibbs_transition_matrix,
                          lag_one_statistics, mean_field_potts,
                          simulate_vs_exact, spinodal_beta_mf, saddle_node_beta_mf,
                          transition_counts, tv_distance_stationary)
from .inference import FitResult, fit_pseudo_likelihood, fit_transition_pseudo_likelihood
from .data import insert_missingness, simulate_panel
from .utils import environment_report, make_rng

__all__ = [
    "__version__",
    # model
    "Node", "PottsModel",
    # energy / exact
    "energy", "local_energy", "local_logits", "configurations", "exact_distribution",
    # transitions
    "conditional_probabilities", "step", "step_metropolis", "step_parallel",
    "SUPPORTED_MECHANISMS",
    # simulation
    "simulate", "sweep", "SimulationResult",
    # diagnostics
    "gibbs_transition_matrix", "check_stationarity", "check_detailed_balance",
    "tv_distance_stationary", "simulate_vs_exact", "mean_field_potts",
    "critical_beta_mf", "spinodal_beta_mf", "saddle_node_beta_mf", "transition_counts", "lag_one_statistics",
    # inference
    "FitResult", "fit_pseudo_likelihood", "fit_transition_pseudo_likelihood",
    # data
    "simulate_panel", "insert_missingness",
    # utils
    "make_rng", "environment_report",
    # errors
    "DynamicPottsError", "ModelError", "StateError", "ScheduleError", "SeedError",
    "EstimationError",
]

try:  # visualisation is optional
    from .visualization import (MODEL_COLORS, plot_category_frequencies,
                                 plot_field_sweep, plot_network_states,
                                 plot_trajectories)
    __all__ += ["plot_trajectories", "plot_category_frequencies",
                "plot_network_states", "plot_field_sweep", "MODEL_COLORS"]
except Exception:  # pragma: no cover
    pass
