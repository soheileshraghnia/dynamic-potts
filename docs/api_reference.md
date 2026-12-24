# API reference

## Model construction

- `Node(name, n_categories, category_labels=None, ...)` — one element with a nominal state space.
- `PottsModel(nodes, interaction_matrix, adjacency=None, external_fields=None, beta=1.0, directed=False)` — the categorical network model.

## Energy and exact mathematics

- `energy(model, states)` — global energy (vectorised).
- `local_energy(model, node, category, others)` — `H_i(c; x_-i)`.
- `local_logits(model, node, others, fields=None)` — conditional logits.
- `configurations(model)` — full enumeration grid.
- `exact_distribution(model)` — `(X, p, Z)`.

## Transitions

- `conditional_probabilities(model, node, states, persistence=None, fields=None)` — Gibbs conditional; persistence may be a shared scalar or an `(N,)` vector.
- `step(model, states, mechanism='single_site_gibbs', node=None, ...)` — one node update (Gibbs or Metropolis).
- `step_parallel(model, states, ...)` — synchronous update of all nodes.
- `step_metropolis(model, states, ...)` — alias.

## Simulation

- `simulate(model, initial_state=None, n_steps=10000, schedule='random', mechanism='single_site_gibbs', burn_in=0, record_every=1, persistence=None, fields_schedule=None, random_state=None, return_update_history=False)` → `SimulationResult`; persistence may be scalar or node-specific.
- `SimulationResult` — `.states`, `.energies`, `.category_frequencies()`, `.dwell_times()`, `.to_dict()`.
- `sweep(model, states, rng, order=None, ...)` — one sweep.

## Diagnostics

- `gibbs_transition_matrix(model, mechanism)` — exact kernel (small spaces).
- `check_stationarity(model, mechanism)` — `π^T K = π^T`.
- `check_detailed_balance(model, mechanism)` — pairwise balance.
- `tv_distance_stationary(model, ...)` — parallel-kernel discrepancy.
- `simulate_vs_exact(model, ...)` — long-run frequencies vs exact π.
- `mean_field_potts(beta, q)` — stable MF solutions.
- `critical_beta_mf(q)` — `β_c`; `spinodal_beta_mf(q)` — `q`.
- `transition_counts(states)`; `lag_one_statistics(states)`.

## Inference

- `fit_pseudo_likelihood(model_template, data, l2=0.0)` — Besag equilibrium PL.
- `fit_transition_pseudo_likelihood(model_template, panel, l2=0.0, fit_rho=True)` — dynamic PL with persistence.
- `FitResult` — `.kappa`, `.h`, `.rho`, `.nll`, `.pseudo_aic` (backwards-compatible alias `.aic`), `.summary()`. The criterion is based on pseudo-likelihood, not the full joint likelihood.

## Data

- `simulate_panel(model, n_occasions, sweeps_per_occasion, ...)` — EMA-like panel using random asynchronous updates with replacement; `N × sweeps_per_occasion` updates per interval is sweep-equivalent exposure, not an exact sweep.
- `insert_missingness(panel, rate, seed)` — item-level missing codes (−1).

## Visualisation

- `plot_trajectories(result, ...)`; `plot_category_frequencies(result, ...)`;
  `plot_network_states(model, state, ...)`; `plot_field_sweep(...)`.
