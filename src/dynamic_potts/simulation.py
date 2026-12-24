"""Full simulation runs: update schedules, burn-in, recording, metadata.

Semantics
---------
* A **node update** (or *step*) is one asynchronous transition in which a
  single node is redrawn (``step``).
* A **sweep** is one pass of node updates covering every node exactly
  once — either in a fixed order (``'sequential'``) or in a freshly drawn
  random permutation (``'random_permutation'``).
* A **recorded time point** is one saved configuration.  With
  ``schedule='random'`` (default) a time point is one node update.  With
  sweep-based schedules a time point is one full sweep, which makes the
  recorded series comparable to one "occasion" per sweep.

Schedules
---------
``'random'``
    Random-order asynchronous single-site Gibbs (or Metropolis).  The
    mixture kernel satisfies detailed balance and the Boltzmann
    distribution is stationary and the chain ergodic for finite beta.
``'sequential'``
    Fixed-order sweeps (node 0, 1, ..., N-1).  Preserves the Boltzmann
    stationary law; detailed balance generally fails.
``'random_permutation'``
    Each sweep draws a uniformly random permutation. It preserves the
    Boltzmann stationary law and satisfies detailed balance because every
    order and its reverse occur with equal probability. This differs from a
    fixed-order sequential sweep, which is generally non-reversible.
``'parallel'``
    Synchronous update of all nodes.  Does *not* preserve the Boltzmann
    distribution; intended for explicit comparison.

Time-varying contextual fields
------------------------------
``fields_schedule`` accepts either a single (N, q_max) array (constant
fields) or a sequence of such arrays, one per simulation step/sweep,
making the process time-inhomogeneous (context-driven, non-stationary).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from .model import PottsModel
from .transitions import step, step_parallel, _gibbs_update_inplace, _validate_persistence
from .utils import make_rng

__all__ = ["SimulationResult", "simulate", "sweep"]

FieldSpec = Union[np.ndarray, Sequence[np.ndarray], None]


@dataclass
class SimulationResult:
    """Container for simulation output.

    Attributes
    ----------
    states : (T, N) int array
        Recorded configurations (after burn-in, thinned by ``record_every``).
    energies : (T,) array
        Energy ``H(x_t)`` of each recorded configuration for symmetric models
        (with baseline fields, ignoring overrides). Values are NaN for directed
        models because no common Potts Hamiltonian is defined for them.
    update_indices : list of (int, int) or None
        For asynchronous schedules: ``(record_index, node)`` of each update,
        allowing exact reconstruction of the update history.
    schedule, mechanism : str
        What was run.
    n_steps, burn_in, record_every : int
        Run parameters (``n_steps`` counts the *unit* of the schedule:
        node updates for ``'random'``, sweeps for sweep schedules).
    persistence : float, (N,) array, or None
        Shared scalar or node-specific persistence parameter(s) actually used.
    metadata : dict
        Model summary and random-state information for reproducibility.
    """

    states: np.ndarray
    energies: np.ndarray
    update_indices: Optional[List[tuple]]
    schedule: str
    mechanism: str
    n_steps: int
    burn_in: int
    record_every: int
    persistence: Optional[Union[float, np.ndarray]]
    metadata: dict = field(default_factory=dict)

    # convenience -----------------------------------------------------------
    @property
    def n_recorded(self) -> int:
        return int(self.states.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.states.shape[1])

    def category_frequencies(self) -> np.ndarray:
        """Empirical (N, q_max) frequency of each category per node."""
        q_max = int(self.states.max()) + 1
        freq = np.zeros((self.n_nodes, q_max))
        for i in range(self.n_nodes):
            counts = np.bincount(self.states[:, i], minlength=q_max)
            freq[i] = counts / self.n_recorded
        return freq

    def dwell_times(self) -> List[List[int]]:
        """Run lengths of equal states per node (in recorded time points)."""
        out: List[List[int]] = []
        for i in range(self.n_nodes):
            runs: List[int] = []
            prev, run = None, 0
            for v in self.states[:, i]:
                if v == prev:
                    run += 1
                else:
                    if prev is not None:
                        runs.append(run)
                    prev, run = v, 1
            if prev is not None:
                runs.append(run)
            out.append(runs)
        return out

    def to_dict(self) -> dict:
        return {
            "schedule": self.schedule,
            "mechanism": self.mechanism,
            "n_steps": self.n_steps,
            "burn_in": self.burn_in,
            "record_every": self.record_every,
            "persistence": (self.persistence.tolist() if isinstance(self.persistence, np.ndarray) else self.persistence),
            "n_recorded": self.n_recorded,
            "metadata": self.metadata,
        }


def _normalise_fields_schedule(fields_schedule: FieldSpec, model: PottsModel):
    """Validate and normalise contextual fields once, not at every time step."""
    if fields_schedule is None:
        return None
    if isinstance(fields_schedule, np.ndarray) and fields_schedule.ndim == 2:
        fields = np.asarray(fields_schedule, dtype=float)
        if fields.shape != model.a.shape or not np.all(np.isfinite(fields)):
            raise ValueError(f"fields_schedule must be finite with shape {model.a.shape}.")
        return fields
    seq = list(fields_schedule)
    if len(seq) == 0:
        return None
    out = []
    for index, field_array in enumerate(seq):
        arr = np.asarray(field_array, dtype=float)
        if arr.shape != model.a.shape or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"fields_schedule[{index}] must be finite with shape {model.a.shape}."
            )
        out.append(arr)
    return out


def _field_at(fields_schedule, t: int) -> Optional[np.ndarray]:
    if fields_schedule is None:
        return None
    if isinstance(fields_schedule, np.ndarray):
        return fields_schedule
    if len(fields_schedule) == 1:
        return fields_schedule[0]
    return fields_schedule[min(t, len(fields_schedule) - 1)]


def sweep(model: PottsModel, states: np.ndarray, rng: np.random.Generator,
          order: Optional[Sequence[int]] = None, mechanism: str = "single_site_gibbs",
          persistence=None, fields: Optional[np.ndarray] = None) -> np.ndarray:
    """One sweep: update every node once in the given (or a random) order."""
    x = np.asarray(states, dtype=int).copy()
    order = list(range(model.n_nodes)) if order is None else list(order)
    persistence = _validate_persistence(persistence, model.n_nodes)
    if mechanism == "single_site_gibbs":
        for i in order:
            _gibbs_update_inplace(model, x, i, rng, persistence=persistence, fields=fields)
        return x
    # Metropolis remains on the public validated transition path.
    for i in order:
        x = step(model, x, mechanism=mechanism, node=i, random_state=rng,
                 persistence=persistence, fields=fields)
    return x


def simulate(
    model: PottsModel,
    initial_state: Optional[Sequence[int]] = None,
    n_steps: int = 10_000,
    schedule: str = "random",
    mechanism: str = "single_site_gibbs",
    burn_in: int = 0,
    record_every: int = 1,
    persistence=None,
    fields_schedule: FieldSpec = None,
    random_state=None,
    return_update_history: bool = False,
) -> SimulationResult:
    """Simulate the dynamic categorical network.

    Parameters
    ----------
    model : PottsModel
    initial_state : (N,) int array, optional
        Starting configuration; drawn uniformly at random if omitted.
    n_steps : int
        Number of schedule units (node updates for ``'random'``; sweeps for
        sweep schedules and ``'parallel'``).
    schedule : {'random', 'sequential', 'random_permutation', 'parallel'}
    mechanism : {'single_site_gibbs', 'metropolis'}
        Ignored (and must be 'single_site_gibbs') for schedule='parallel'.
    burn_in : int
        Schedule units discarded before recording.
    record_every : int
        Thinning: record every ``record_every``-th unit.
    persistence : float or (N,) array_like, optional
        Shared scalar or node-specific persistence parameters (Gibbs only). Changes the stationary law;
        see :mod:`dynamic_potts.transitions`.
    fields_schedule : array or sequence of arrays, optional
        Constant or per-unit external fields (contextual driving).
    random_state : RNG seed, optional
    return_update_history : bool
        Record which node was updated when (asynchronous schedules only).

    Returns
    -------
    SimulationResult
    """
    rng = make_rng(random_state)
    persistence = _validate_persistence(persistence, model.n_nodes)

    def _integer_argument(value, name, minimum):
        raw = np.asarray(value)
        if (raw.ndim != 0 or not np.issubdtype(raw.dtype, np.number)
                or not np.isfinite(raw) or float(raw) != np.floor(float(raw))):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        parsed = int(raw)
        if parsed < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        return parsed

    n_steps = _integer_argument(n_steps, "n_steps", 1)
    burn_in = _integer_argument(burn_in, "burn_in", 0)
    record_every = _integer_argument(record_every, "record_every", 1)
    if burn_in >= n_steps:
        raise ValueError("burn_in must be smaller than n_steps.")

    if initial_state is None:
        x = np.array([int(rng.integers(q)) for q in model.q], dtype=int)
    else:
        raw_initial = np.asarray(initial_state)
        if raw_initial.shape != (model.n_nodes,) or not np.issubdtype(raw_initial.dtype, np.number) or not np.all(np.isfinite(raw_initial)) or np.any(raw_initial != np.floor(raw_initial)):
            raise ValueError(f"initial_state must be a ({model.n_nodes},) vector of finite integer category codes.")
        x = raw_initial.astype(int, copy=True)
        for i, v in enumerate(x):
            if not 0 <= v < model.q[i]:
                raise ValueError(f"initial_state[{i}]={v} not in [0, {model.q[i]}).")

    if schedule not in ("random", "sequential", "random_permutation", "parallel"):
        raise ValueError(
            f"Unknown schedule {schedule!r}; choose from 'random', 'sequential', "
            "'random_permutation', 'parallel'."
        )
    if schedule == "parallel" and mechanism != "single_site_gibbs":
        raise ValueError("schedule='parallel' uses the synchronous Gibbs rule only.")

    fields_schedule = _normalise_fields_schedule(fields_schedule, model)
    # Preallocate the trajectory. Appending one copied ndarray per observation
    # created substantial Python and memory overhead in long verification runs.
    n_record_expected = max(0, (n_steps - burn_in) // record_every)
    recorded = np.empty((n_record_expected, model.n_nodes), dtype=int)
    update_history: List[tuple] = []
    total_units = n_steps
    record_counter = 0
    rec_index = 0

    for t in range(total_units):
        flds = _field_at(fields_schedule, t)
        if schedule == "random":
            i = int(rng.integers(model.n_nodes))
            if mechanism == "single_site_gibbs":
                _gibbs_update_inplace(model, x, i, rng, persistence=persistence, fields=flds)
            else:
                x = step(model, x, mechanism=mechanism, node=i, random_state=rng,
                         persistence=persistence, fields=flds)
            if return_update_history:
                update_history.append((rec_index, i))
        elif schedule == "parallel":
            x = step_parallel(model, x, random_state=rng,
                              persistence=persistence, fields=flds)
        else:
            order = None if schedule == "random_permutation" else list(range(model.n_nodes))
            if schedule == "random_permutation":
                order = list(rng.permutation(model.n_nodes))
            x = sweep(model, x, rng, order=order, mechanism=mechanism,
                      persistence=persistence, fields=flds)
            if return_update_history:
                update_history.append((rec_index, -1))

        if t >= burn_in:
            record_counter += 1
            if record_counter % record_every == 0:
                recorded[rec_index] = x
                rec_index += 1

    states_arr = recorded[:rec_index]
    # energies with baseline (constant) fields for comparability
    from .energy import energy as _energy

    if states_arr.shape[0] > 0:
        energies = np.full(states_arr.shape[0], np.nan, dtype=float) if model.directed else np.asarray(_energy(model, states_arr), dtype=float)
    else:
        energies = np.zeros(0)

    meta = {
        "model": {
            "n_nodes": model.n_nodes,
            "q": model.q.tolist(),
            "beta": model.beta,
            "directed": model.directed,
            "n_edges": model.n_edges,
        },
        "seed_info": "user-provided random_state; identical seeds and settings reproduce results",
        "schedule_unit": "node update" if schedule == "random" else "sweep",
        "persistence": (persistence.tolist() if isinstance(persistence, np.ndarray) else persistence),
        "time_varying_fields": fields_schedule is not None and not (
            isinstance(fields_schedule, np.ndarray) and fields_schedule.ndim == 2
        ),
    }

    return SimulationResult(
        states=states_arr,
        energies=energies,
        update_indices=update_history if return_update_history else None,
        schedule=schedule,
        mechanism=mechanism,
        n_steps=n_steps,
        burn_in=burn_in,
        record_every=record_every,
        persistence=(None if persistence is None else (persistence.copy() if isinstance(persistence, np.ndarray) else float(persistence))),
        metadata=meta,
    )
